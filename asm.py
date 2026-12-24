"""ASM-KKT initialization, transport scaling and linear assignment primitives."""
import math
from contextlib import contextmanager
from time import perf_counter

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching


# Zero selects the full-matrix dense LAP in initial_lap.
INITIAL_TOP_K = 0
ASM_MAX_ITERATIONS = 50
ASM_TOLERANCE = 0.1
SOFTASSIGN_MAX_OUTER = 50
SOFTASSIGN_TOLERANCE = 0.001
UOT_MAX_ITERATIONS = 100
UOT_EPSILON = 0.01
UOT_TAU = 1.0
UOT_TOLERANCE = 0.1


@contextmanager
def stage_time(timings, name, device):
    """Accumulate wall-clock time through completion of the GPU operation."""
    if timings is None:
        yield
        return
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    yield
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    timings[name] = timings.get(name, 0.0) + (perf_counter() - start)


def marginals(matrix, balanced=True):
    n, m = matrix.shape
    row = matrix.new_ones(n)
    col = matrix.new_ones(m)
    if balanced and n < m:
        col *= n / m
    elif balanced and n > m:
        row *= m / n
    return row, col


def sinkhorn(matrix, iterations, *, balanced):
    row, col = marginals(matrix, balanced)
    u = torch.ones_like(row)
    v = torch.ones_like(col)
    for i in range(iterations):
        u_new = row / (matrix @ v).clamp(min=1e-9)
        v = col / (matrix.T @ u_new).clamp(min=1e-9)
        if i % 5 == 1 and (u - u_new).abs().max().item() < 0.05:
            u = u_new
            break
        u = u_new
    return torch.outer(u, v) * matrix


def _column_exp_sum(cost, u, eps):
    exponent = (u[:, None] - cost) / eps
    maximum = exponent.max(dim=0).values
    exponent.sub_(maximum[None, :]).exp_()
    return maximum, exponent.sum(dim=0)


def uot(benefit, warm=None):
    """Compute the KKT slack in benefit units and the duals for the next ASM step."""
    n, m = benefit.shape
    largest = benefit.max()
    span = largest - benefit.min()
    if span < 1e-12:
        return (benefit.new_zeros(n), benefit.new_zeros(m), benefit.new_zeros(()),
                torch.zeros_like(benefit))
    cost = (largest - benefit) / span
    row, col = marginals(cost)
    eps, tau = UOT_EPSILON, UOT_TAU
    if warm is None:
        u, v, zeta = cost.new_ones(n) / n, cost.new_ones(m) / m, cost.new_zeros(())
    else:
        u, v, zeta = warm

    maximum, exp_sum = _column_exp_sum(cost, u, eps)
    for _ in range(UOT_MAX_ITERATIONS):
        prev_u, prev_v = u, v
        den = (torch.exp(maximum) * exp_sum).clamp(min=1e-30)
        term = -cost / eps - torch.log(den)[None, :]
        term.clamp_(-80., 80.).exp_()
        new_col = col * torch.exp((-v / tau).clamp(-80., 80.))
        row_sum = (term * new_col[None, :]).sum(dim=1).clamp(min=1e-30)
        del term
        u = (tau * eps / (tau + eps)) * (
            torch.log(row * torch.exp((-zeta / tau).clamp(-80., 80.))) - torch.log(row_sum)
        )
        maximum, exp_sum = _column_exp_sum(cost, u, eps)
        v = -eps * (maximum + torch.log(exp_sum.clamp(min=1e-30)))
        if (torch.linalg.norm(prev_u - u) <= UOT_TOLERANCE
                and torch.linalg.norm(prev_v - v) <= UOT_TOLERANCE):
            break

    src_mass = (row * torch.exp((-u / tau).clamp(-80., 80.))).sum()
    tgt_mass = (col * torch.exp((-v / tau).clamp(-80., 80.))).sum()
    zeta = (tau / 2) * torch.log((src_mass / tgt_mass.clamp(min=1e-30)).clamp(min=1e-30))
    u, v = u.clamp(-500., 500.), v.clamp(-500., 500.)
    slack = (cost - u[:, None] - v[None, :]).clamp(min=0.) * span
    return u, v, zeta, slack


@torch.compile(fullgraph=True)
def _softassign_residual_parts(u_new, v_new, u, v):
    # The four divisions round to float32 before the two sum reductions.
    un = (u_new.double() / u_new.max().clamp(min=1e-30).double()).to(u_new.dtype)
    up = (u.double() / u.max().clamp(min=1e-30).double()).to(u.dtype)
    vn = (v_new.double() / v_new.max().clamp(min=1e-30).double()).to(v_new.dtype)
    vp = (v.double() / v.max().clamp(min=1e-30).double()).to(v.dtype)
    return (un - up).abs(), (vn - vp).abs()


@torch.compile(fullgraph=True)
def _softassign_update(Q, v, u, P):
    Q.mul_(v.unsqueeze(0))
    Q.mul_(u.unsqueeze(1))
    P.sub_(Q).abs_()
    return P.sum(dim=0).max()


def softassign(matrix, row, col, previous):
    n, m = matrix.shape
    minimum = matrix.min()
    span = matrix.max() - minimum
    scaled = (matrix - minimum) / span if span > 1e-12 else torch.zeros_like(matrix)
    kernel = torch.exp(scaled * min(80., math.log(max(n, 2)))).clamp_(min=1e-30)
    del scaled
    p = matrix.new_full((n, m), 1. / max(n, m)) if previous is None else previous
    u, v = torch.ones_like(row), torch.ones_like(col)
    for _ in range(SOFTASSIGN_MAX_OUTER):
        q = kernel * p
        for step in range(1, 201):
            u_new = row / (q @ v).clamp(min=1e-30)
            v_new = col / (q.T @ u_new).clamp(min=1e-30)
            if step % 3 == 0:
                du, dv = _softassign_residual_parts(u_new, v_new, u, v)
                if not (du.sum() + dv.sum()).item() > 0.2:
                    u, v = u_new, v_new
                    break
            u, v = u_new, v_new
        change = _softassign_update(q, v, u, p).item()
        p = q
        if not change > SOFTASSIGN_TOLERANCE:
            break
    return p


def support_lap(graph, dense_support=False):
    """Return a full assignment on the supplied CSR edges, or None if infeasible."""
    try:
        if dense_support:
            edges = graph.tocoo(copy=False)
            weights = np.full(graph.shape, -np.inf, dtype=np.float64)
            weights[edges.row, edges.col] = edges.data
            rows, columns = linear_sum_assignment(weights, maximize=True)
        else:
            rows, columns = min_weight_full_bipartite_matching(graph, maximize=True)
    except ValueError as exc:
        if "full matching" in str(exc) or "infeasible" in str(exc):
            return None
        raise
    labels = np.full(graph.shape[0], -1, dtype=np.int64)
    labels[rows] = columns
    return labels


def _initial_support(matrix, k, union, dense_support):
    n, m = matrix.shape
    rows = torch.arange(n, device=matrix.device)[:, None]
    cols = matrix.topk(k, dim=1, sorted=False).indices
    flat = (rows * m + cols).reshape(-1)
    if union:
        cols = torch.arange(m, device=matrix.device)[None, :]
        rows = matrix.topk(min(k, n - 1), dim=0, sorted=False).indices
        flat = torch.unique(torch.cat((flat, (rows * m + cols).reshape(-1))), sorted=True)
    rows = torch.div(flat, m, rounding_mode="floor")
    cols = flat.remainder(m)
    weights = matrix[rows, cols].double()
    smallest = weights.min()
    weights = torch.where(smallest <= 0, weights - smallest + 1e-9, weights)
    graph = csr_matrix((weights.cpu().numpy(), (rows.cpu().numpy(), cols.cpu().numpy())),
                       shape=(n, m))
    return support_lap(graph, dense_support)


def initial_lap(matrix, top_k=INITIAL_TOP_K, dense_support=False):
    """Use top-k support expansion when requested, otherwise solve the full matrix."""
    n, m = matrix.shape
    if 0 < n <= m and top_k > 0:
        for k in (top_k, min(2 * top_k, m - 1), min(4 * top_k, m - 1), min(8 * top_k, m - 1)):
            if k >= m or k <= 0:
                break
            labels = _initial_support(matrix, k, False, dense_support)
            if labels is not None:
                return labels
        for multiple in (1, 2, 4, 8):
            k = max(top_k, 512) * multiple
            if k >= min(n, m):
                break
            labels = _initial_support(matrix, k, True, dense_support)
            if labels is not None:
                return labels
    rows, cols = linear_sum_assignment(-matrix.cpu().numpy())
    labels = np.full(n, -1, dtype=np.int64)
    labels[rows] = cols
    return labels


def _ec_step(previous, gradient, proposal, source, target, K, weight):
    direction = proposal - previous
    linear = torch.sum(gradient * direction)
    if weight != 0:
        linear = linear + weight * torch.sum(K * direction)
    quadratic = 0.5 * torch.sum(direction * (source @ direction @ target))
    b, a = torch.stack((linear, quadratic)).tolist()
    choices = [(0., 0.), (1., b + a)]
    if a < 0:
        x = -b / (2 * a)
        if 0 < x < 1:
            choices.append((x, b * x + a * x**2))
    return max(choices, key=lambda item: item[1])[0]


def _ratio_step(previous, gradient, proposal, source, target, K, weight, has_sequence):
    # Preserve the trace evaluation order used in the ICS and S³ line searches.
    term1 = torch.sum(previous.T * gradient.T)
    term2 = torch.sum(gradient * proposal)
    term4 = torch.sum(proposal * (source @ proposal @ target))
    difference = term1 - term2 - term2
    feature = 0
    if has_sequence:
        feature = torch.sum(proposal.T * K.T) - torch.sum(previous.T * K.T)
    quadratic = 0.5 * (difference + term4)
    linear = 0.5 * (-difference - term1 + 2 * weight * feature)
    a, b = torch.stack((quadratic, linear)).tolist()
    choices = [0., 1.]
    if a < -1e-12:
        x = -b / (2 * a)
        if 0 <= x <= 1:
            choices.append(x)
    return max(choices, key=lambda x: a * x * x + b * x)


@torch.no_grad()
def initialize(source, target, K, *, objective, sequence_weight, kkt_weight,
               dense_support=False, timings=None):
    """Align from a uniform soft match using the objective's fixed source matrix."""
    n, m = K.shape
    matrix = K.new_ones((n, m)) / m
    row, col = marginals(matrix)
    sequence_max = K.max().item()
    weight = sequence_weight
    previous_soft = duals = None
    tolerance = float(np.float32(ASM_TOLERANCE))
    for iteration in range(1, ASM_MAX_ITERATIONS + 1):
        previous = matrix.clone()
        gradient = source @ matrix @ target
        if objective == "EC" and iteration == 1 and sequence_weight and sequence_max > 1e-12:
            topo_scale = gradient.abs().max().item()
            if topo_scale > 1e-12:
                weight = sequence_weight * (topo_scale / sequence_max)
        benefit = gradient + weight * K
        with stage_time(timings, "asm_uot_s", K.device):
            u, v, zeta, slack = uot(benefit, duals)
        duals = u, v, zeta
        benefit.sub_(slack, alpha=kkt_weight)
        del slack
        if n == m:
            row_target, col_target = row, col
        else:
            row_target = row * torch.exp((-(u + zeta) / UOT_TAU).clamp(-500., 500.))
            col_target = col * torch.exp((-(v - zeta) / UOT_TAU).clamp(-500., 500.))
        with stage_time(timings, "asm_softassign_s", K.device):
            proposal = softassign(benefit, row_target, col_target, previous_soft)
        del benefit
        previous_soft = proposal
        if objective == "EC":
            step = _ec_step(previous, gradient, proposal, source, target, K, weight)
        else:
            step = _ratio_step(previous, gradient, proposal, source, target, K, weight,
                               sequence_max != 0)
        matrix.mul_(1 - step).add_(proposal, alpha=step)
        del gradient
        change = torch.linalg.norm(previous - matrix, ord="fro") / torch.linalg.norm(matrix, ord="fro")
        del previous
        if change.item() < tolerance:
            break
    del previous_soft, proposal
    if timings is not None:
        timings.update(asm_iterations=iteration, asm_effective_sequence_weight=weight)
    with stage_time(timings, "asm_lap_s", K.device):
        return initial_lap(matrix, dense_support=dense_support)
