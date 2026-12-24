"""Generate gradient candidates with a certified row-top-k sparse assignment."""
import math

import numpy as np
import torch
from scipy.sparse import csr_matrix

from asm import sinkhorn, stage_time, support_lap, uot


TOPK_EPSILON = 0.005
LAMBDA_RHO = 0.5
LAMBDA_ZERO_THRESHOLD = 0.5


def _support_size(matrix, maxima, upper, scale, guard):
    """Bound the necessary row support with a feasible greedy witness."""
    n, m = matrix.shape
    used = np.zeros(m, dtype=bool)
    witness = np.empty(n, dtype=np.int64)
    for i, row in enumerate(matrix):
        witness[i] = np.argmax(np.where(used, -np.inf, row))
        used[witness[i]] = True
    witness_score = math.fsum(matrix[np.arange(n), witness])
    threshold = max(0., upper - witness_score - TOPK_EPSILON * scale + 4 * guard)
    columns = np.arange(m)
    k = 1
    for row, chosen, maximum in zip(matrix, witness, maxima):
        score = row[chosen]
        # For equal scores the smaller column has priority.
        rank = 1 + np.count_nonzero(row > score)
        rank += np.count_nonzero((row == score) & (columns < chosen))
        near_max = np.count_nonzero(maximum - row.astype(np.float64) < threshold)
        k = max(k, rank, near_max)
    return min(n, k)


def _restricted_lap(matrix, minima, maxima, k):
    n, m = matrix.shape
    column_indices = torch.arange(m, dtype=torch.int32, device=matrix.device)
    if k == m:
        cols = column_indices.expand(n, m)
        omission_loss = math.inf
    else:
        values = matrix.topk(k + 1, dim=1, sorted=False).values
        tail = values.topk(2, dim=1, largest=False).values
        del values
        cutoff = tail[:, 1:2]
        tied_or_lower = torch.where(matrix == cutoff, column_indices + m, column_indices + 2 * m)
        priority = torch.where(matrix > cutoff, column_indices, tied_or_lower)
        del tied_or_lower
        cols = priority.topk(k, dim=1, largest=False, sorted=False).indices.sort(dim=1).values
        del priority
        omission_loss = float((maxima - tail[:, 0].double()).amin())

    weights = matrix.gather(1, cols.long()).double() - minima[:, None] + 1.
    graph = csr_matrix((weights.cpu().numpy().ravel(), cols.int().cpu().numpy().ravel(),
                        np.arange(n + 1) * k), shape=(n, m))
    return support_lap(graph), omission_loss


def _certified_lap(matrix):
    n, m = matrix.shape
    if not 0 < n <= m or not torch.isfinite(matrix).all():
        raise ValueError("Candidate LAP requires finite scores and 0 < source size <= target size")
    maxima = matrix.amax(dim=1).double()
    minima = matrix.amin(dim=1).double()
    row_max, row_min = torch.stack((maxima, minima)).cpu().numpy()
    upper = math.fsum(row_max)
    scale = math.fsum(row_max - row_min)
    magnitude = max(1., np.abs(row_max).max(), np.abs(row_min).max())
    guard = 64 * np.finfo(float).eps * (n + m) * magnitude
    k = _support_size(matrix.contiguous().cpu().numpy(), row_max, upper, scale, guard)
    rows = torch.arange(n, device=matrix.device)
    while True:
        labels, omission_loss = _restricted_lap(matrix, minima, maxima, k)
        if labels is not None:
            value = float(matrix[rows, torch.as_tensor(labels, device=matrix.device)].double().sum())
            gap = 0. if k == n else max(0., upper - value - omission_loss + guard)
            certificate = gap / scale if scale else 0.
            if certificate <= TOPK_EPSILON:
                return labels, k, certificate
        if k == n:
            raise ValueError(f"Candidate LAP could not match all {n} rows on the expanded support")
        # Every row's n best columns suffice for an exact optimum, even when m > n.
        k = n


def corrected_assignment(gradient, slack, uot_weight):
    """Halve the slack weight until the uncorrected gradient accepts the candidate."""
    n, m = gradient.shape
    maxima = gradient.amax(dim=1).double()
    minima = gradient.amin(dim=1).double()
    upper, scale, magnitude = torch.stack((
        maxima.sum(), (maxima - minima).sum(),
        torch.maximum(maxima.abs().max(), minima.abs().max())
    )).tolist()
    upper += float(64 * np.finfo(float).eps * (n + m) * max(1., magnitude))
    rows = torch.arange(n, device=gradient.device)
    for trial in range(14):
        weight = uot_weight / 2**trial if trial < 13 else 0.
        if weight < LAMBDA_ZERO_THRESHOLD:
            weight = 0.
        matrix = gradient - weight * slack if weight else gradient
        labels, k, m_certificate = _certified_lap(matrix)
        value = float(gradient[rows, torch.as_tensor(labels, device=gradient.device)].double().sum())
        d_certificate = max(0., upper - value) / scale if scale else 0.
        accepted = d_certificate <= LAMBDA_RHO
        if accepted or weight == 0:
            return labels, dict(k=k, lambda_mrot=weight, lambda_trials=trial + 1,
                                normalized_M_certificate=m_certificate,
                                normalized_D_certificate=d_certificate, rho_certified=accepted)


@torch.no_grad()
def generate_candidate(source, target, K, current, *, objective, sequence_weight,
                       uot_weight, mix_weight, state):
    """One random draw, two Sinkhorn scalings and one corrected gradient LAP."""
    n, m = K.shape
    permutation = K.new_zeros((n, m))
    labels = torch.as_tensor(current, dtype=torch.long, device=K.device)
    matched = labels >= 0
    rows = torch.arange(n, device=K.device)[matched]
    permutation[rows, labels[matched]] = 1.
    # On rectangular inputs only EC balances the two Sinkhorn marginal masses.
    balanced = objective == "EC"
    random = torch.rand((n, m), dtype=K.dtype, device=K.device)
    random = sinkhorn(random, 50, balanced=balanced)
    mixed = mix_weight * permutation + (1 - mix_weight) * random
    del permutation, random
    soft = sinkhorn(mixed, 100, balanced=balanced)
    del mixed
    gradient = source @ soft @ target + sequence_weight * K
    del soft
    with stage_time(state, "candidate_uot_s", K.device):
        _, _, _, slack = uot(gradient)
    with stage_time(state, "candidate_lap_s", K.device):
        proposal, diagnostics = corrected_assignment(gradient, slack, uot_weight)
    if (proposal.shape != (n,) or (proposal < 0).any() or (proposal >= m).any()
            or np.unique(proposal).size != n):
        raise ValueError("Candidate LAP returned an invalid full source-to-target assignment")
    state.update(diagnostics)
    return proposal
