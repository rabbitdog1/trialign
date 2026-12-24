"""Fuse two injective partial alignments by a per-source-node QPBO move."""
import ctypes
from time import perf_counter

import numpy as np
import thinqpbo
import torch

from candidates import generate_candidate
from ppi import acceptance_score, metrics, surrogate_score


# The archived paper batch used glibc's default C rand() stream. Seed 1 is
# equivalent to that default, and one process-wide stream preserves the saved
# batch outputs while making a fresh process reproducible.
QPBO_RNG_SEED = 1
_libc = ctypes.CDLL(None)
_libc.srand.argtypes = [ctypes.c_uint]
_libc.srand.restype = None
_libc.srand(QPBO_RNG_SEED)


def is_feasible(labels, n1, n2):
    labels = np.asarray(labels)
    if labels.shape != (n1,) or not np.issubdtype(labels.dtype, np.integer):
        return False
    if np.any(labels < -1) or np.any(labels >= n2):
        return False
    real = labels[labels >= 0]
    return len(np.unique(real)) == len(real)


def _checked_mapping(labels, shape):
    labels = np.asarray(labels)
    if not is_feasible(labels, *shape):
        raise ValueError(f"Expected {shape[0]} injective target labels in [-1, {shape[1] - 1}]")
    return labels


def _energy(problem, p, q, objective, sequence_weight, mu):
    n1, n2 = problem.K.shape
    a1, a2 = problem.A1, problem.A2
    unary = np.zeros((2, n1), dtype=np.float64)
    inverse = np.full((2, n2), -1, dtype=np.int64)
    for z, labels in enumerate((p, q)):
        rows = np.flatnonzero(labels >= 0)
        cols = labels[rows]
        unary[z, rows] -= sequence_weight * problem.K[rows, cols]
        inverse[z, cols] = rows

    def edge_energy(i, j, li, lj):
        if li < 0 or lj < 0:
            return 0.0
        return -0.5 * (a1[i, j] * a2[li, lj] + a1[j, i] * a2[lj, li])

    # QPBO's tie resolution depends on edge insertion order. EC also inserts
    # source edges whose four entries are zero. The ratio objectives skip them.
    tables = {}
    for i, j in problem.edges:
        table = [edge_energy(i, j, x[i], y[j]) for x in (p, q) for y in (p, q)]
        if objective == "EC" or any(table):
            tables[i, j] = table

    def add_penalty(i, j, zi, zj, cost):
        if i > j:
            i, j, zi, zj = j, i, zj, zi
        table = tables.setdefault((i, j), [0.0, 0.0, 0.0, 0.0])
        table[2 * zi + zj] += cost

    if objective != "EC" and mu > 0:
        # (i, None) means that both proposals give target u to source i.
        owners = []
        for ip, iq in inverse.T:
            if ip == iq and ip >= 0:
                owners.append(((ip, None),))
            else:
                owners.append([(i, z) for z, i in enumerate((ip, iq)) if i >= 0])
        for u, v in problem.target_edges:
            if not owners[u] or not owners[v]:
                continue
            penalty = mu * (0.5 * (a2[u, v] + a2[v, u])) if objective == "ICS" else mu
            if penalty == 0:
                continue
            for i, zi in owners[u]:
                for j, zj in owners[v]:
                    if i == j or (zi is None and zj is None):
                        continue
                    if objective == "S3" and (a1[i, j] != 0 or a1[j, i] != 0):
                        continue
                    if zi is None:
                        unary[zj, j] += penalty
                    elif zj is None:
                        unary[zi, i] += penalty
                    else:
                        add_penalty(i, j, zi, zj, penalty)

    bound = float(np.abs(unary[0]).sum() + np.abs(unary[1]).sum())
    # Preserve the scalar reduction order of each objective for large costs.
    magnitudes = (sum(map(abs, table)) for table in tables.values())
    if objective == "EC":
        bound += sum(magnitudes)
    else:
        for magnitude in magnitudes:
            bound += magnitude
    conflict_cost = max(1e7, 1.0 + bound)
    for ip, iq in inverse.T:
        if ip >= 0 and iq >= 0 and ip != iq:
            add_penalty(ip, iq, 0, 1, conflict_cost)
    return unary, tables


def _qpbo_proposal(problem, p, q, objective, sequence_weight, mu):
    unary, tables = _energy(problem, p, q, objective, sequence_weight, mu)
    g = thinqpbo.QPBODouble()
    g.add_node(len(p))
    for i, (e0, e1) in enumerate(unary.T):
        g.add_unary_term(i, float(e0), float(e1))
    for (i, j), table in tables.items():
        g.add_pairwise_term(i, j, *map(float, table))
    g.solve()
    g.compute_weak_persistencies()

    # Ratio objectives stop QPBO-I on energy convergence, EC uses its flag.
    energy = g.compute_twice_energy() if objective != "EC" else None
    for _ in range(20):
        changed = g.improve()
        if objective == "EC":
            if changed is False or changed is None:
                break
        else:
            next_energy = g.compute_twice_energy()
            if next_energy >= energy - 1e-9:
                break
            energy = next_energy

    take_candidate = np.fromiter((g.get_label(i) == 1 for i in range(len(p))), bool, len(p))
    return np.where(take_candidate, q, p)  # QPBO unlabelled nodes keep p.


def _proxy_filter(problem, current, candidate, fused, objective, sequence_weight, mu):
    # max retains the first item on a tie: feasible fusion, candidate, current.
    choices = [(candidate, "candidate"), (current, "current")]
    if is_feasible(fused, *problem.K.shape):
        choices.insert(0, (fused, "fusion"))
    selected, source = max(
        choices,
        key=lambda item: surrogate_score(problem, item[0], objective, sequence_weight, mu),
    )
    return selected, source


def _fuse_valid(problem, p, q, objective, sequence_weight, mu):
    fused = _qpbo_proposal(problem, p, q, objective, sequence_weight, mu)
    selected, _ = _proxy_filter(problem, p, q, fused, objective, sequence_weight, mu)
    return selected


def fuse_pair_stages(problem, current, candidate, *, objective, sequence_weight, mu=None):
    """Return the raw QPBO proposal, proxy-selected mapping, source and proxy mu."""
    p = _checked_mapping(current, problem.K.shape)
    q = _checked_mapping(candidate, problem.K.shape)
    if objective not in ("EC", "ICS", "S3"):
        raise ValueError(f"Unknown alignment objective {objective!r}")
    if mu is None:
        mu = 0.0 if objective == "EC" else float(acceptance_score(problem, p, objective, sequence_weight))
    fused = _qpbo_proposal(problem, p, q, objective, sequence_weight, mu)
    selected, source = _proxy_filter(problem, p, q, fused, objective, sequence_weight, mu)
    return fused, selected, source, mu


def fuse_pair(problem, current, candidate, *, objective, sequence_weight, mu=None):
    """Choose between two input proposals and their feasible QPBO fusion.

    By default the ratio objectives use the current proposal's metric for mu.
    """
    p = _checked_mapping(current, problem.K.shape)
    q = _checked_mapping(candidate, problem.K.shape)
    if objective not in ("EC", "ICS", "S3"):
        raise ValueError(f"Unknown alignment objective {objective!r}")
    if mu is None:
        mu = 0.0 if objective == "EC" else float(acceptance_score(problem, p, objective, sequence_weight))
    return _fuse_valid(problem, p, q, objective, sequence_weight, mu)


def refine_alignment(problem, initial, source, target, K, *, objective, sequence_weight,
                     uot_weight, mix_weight, mix_schedule=None, max_iterations=1,
                     num_candidates=10, trace=None):
    """Return the first global best and per-candidate timing and LAP diagnostics.

    trace(step, stage, labels) receives the candidate, the QPBO gate's result
    and the accepted current mapping in that order. Steps are one-based.
    With neither a fixed weight nor an iteration schedule, alternate by global step.
    """
    current = _checked_mapping(initial, problem.K.shape)
    if max_iterations < 0 or num_candidates < 0:
        raise ValueError("Iteration and candidate counts must be nonnegative")
    if mix_schedule is None:
        schedule = [None if mix_weight is None else float(mix_weight)] * max_iterations
    else:
        schedule = [float(value) for value in mix_schedule]
        if len(schedule) != max_iterations:
            raise ValueError("mix_schedule must contain one value per iteration")
        if any(not np.isfinite(value) or not 0 <= value <= 1 for value in schedule):
            raise ValueError("mix_schedule values must be finite and in [0, 1]")
    current_score = acceptance_score(problem, current, objective, sequence_weight)
    best, best_score = current, current_score
    state = {"candidate_uot_s": 0.0, "candidate_lap_s": 0.0}
    records, rounds = [], []
    for iteration, round_mix_weight in enumerate(schedule, start=1):
        round_started = perf_counter()
        first_step = (iteration - 1) * num_candidates + 1
        for candidate_index in range(num_candidates):
            step = first_step + candidate_index
            weight = round_mix_weight
            if weight is None:
                weight = 0.65 if step % 2 else 0.35
            if source.is_cuda:
                torch.cuda.synchronize(source.device)
            start = perf_counter()
            try:
                candidate = generate_candidate(source, target, K, current, objective=objective,
                                               sequence_weight=sequence_weight, uot_weight=uot_weight,
                                               mix_weight=weight, state=state)
                if source.is_cuda:
                    torch.cuda.synchronize(source.device)
            except Exception as exc:
                raise RuntimeError(f"Candidate {step}, gradient/UOT/LAP stage: {exc}") from exc
            candidate_s = perf_counter() - start
            candidate_score = acceptance_score(problem, candidate, objective, sequence_weight)
            mu = 0.0 if objective == "EC" else float(current_score)
            start = perf_counter()
            try:
                fused = _fuse_valid(problem, current, candidate, objective, sequence_weight, mu)
            except Exception as exc:
                raise RuntimeError(f"Candidate {step}, QPBO stage: {exc}") from exc
            qpbo_s = perf_counter() - start
            fused_score = acceptance_score(problem, fused, objective, sequence_weight)
            if fused_score >= max(current_score, candidate_score):
                current, current_score = fused, fused_score
            elif candidate_score >= current_score:
                current, current_score = candidate, candidate_score
            if current_score > best_score:
                best, best_score = current, current_score
            records.append({
                "iteration": iteration, "step": step, "mix_weight": weight,
                "uot_weight": uot_weight, "mu": mu, "candidate_s": candidate_s, "qpbo_s": qpbo_s,
                "candidate_score": float(candidate_score), "fused_score": float(fused_score),
                "current_score": float(current_score), "best_score": float(best_score),
                **{key: state[key] for key in ("k", "lambda_mrot", "lambda_trials",
                   "normalized_M_certificate", "normalized_D_certificate", "rho_certified")},
            })
            if trace is not None:
                trace(step, "candidate", candidate)
                trace(step, "fused", fused)
                trace(step, "current", current)
        round_metrics = metrics(problem, current)
        weights = [row["mix_weight"] for row in records[first_step - 1:]]
        rounds.append({
            "iteration": iteration, "mix_weight": weights[0] if len(set(weights)) == 1 else round_mix_weight,
            "candidate_mix_weights": weights,
            "score": round_metrics[objective], "current_acceptance_score": float(current_score),
            "best_acceptance_score": float(best_score),
            "candidate_count": num_candidates, "round_s": perf_counter() - round_started,
            **{f"{name}_score": value for name, value in round_metrics.items()},
        })

    return best, {
        "candidate_count": len(records), "candidates": records, "rounds": rounds,
        "candidate_s": sum(row["candidate_s"] for row in records),
        "qpbo_s": sum(row["qpbo_s"] for row in records),
        "candidate_uot_s": state["candidate_uot_s"], "candidate_lap_s": state["candidate_lap_s"],
    }
