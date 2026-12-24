"""FBA paper experiments. Run python run_experiment.py --help from WSL."""

import argparse
import json
import math
import tempfile
from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import torch

import asm
import candidates
import ppi
from fusion import QPBO_RNG_SEED, refine_alignment


EXPERIMENTS = json.loads(Path(__file__).with_name("experiments.json").read_text(encoding="utf-8"))
PRESETS = EXPERIMENTS["presets"]


def _config(pair, preset, objective, noise_level, seed, sequence_weight, init_kkt_weight,
            candidate_uot_weight, mix_weight):
    settings = PRESETS[preset]
    noisy = settings["data"] == "noise"
    if noisy:
        if pair is None and noise_level is None:
            raise ValueError("Select a noise_level or a pair such as Y0-Y20")
        allowed = {f"Y0-Y{x}": x for x in EXPERIMENTS["noise_levels"]}
        if pair is None:
            pair = f"Y0-Y{noise_level}"
        if pair not in allowed or (noise_level is not None and noise_level != allowed[pair]):
            raise ValueError(f"Unsupported noise pair or conflicting noise level: {pair}, {noise_level}")
        noise_level = allowed[pair]
    elif pair not in EXPERIMENTS["real_pairs"] or noise_level is not None:
        raise ValueError(f"Select one of the 15 real pairs for {preset}: {pair!r}")
    objective = objective.upper() if objective is not None else settings["objectives"][0]
    if objective not in settings["objectives"]:
        raise ValueError(f"Objective {objective} is unavailable for preset {preset}")
    sequence_weight = settings["sequence_weights"][0] if sequence_weight is None else sequence_weight
    init_kkt_weight = settings["init_kkt_weights"][0] if init_kkt_weight is None else init_kkt_weight
    if noisy and sequence_weight != 0:
        raise ValueError("Noise experiments use all-zero sequence scores and sequence_weight=0")
    if not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if (mix_weight is not None and not 0 <= mix_weight <= 1) or not all(
            math.isfinite(x) and x >= 0 for x in (init_kkt_weight, candidate_uot_weight, sequence_weight)):
        raise ValueError("Weights must be finite and nonnegative, with 0 <= mix_weight <= 1")
    return dict(pair=pair, preset=preset, objective=objective, noise_level=noise_level, seed=int(seed),
                qpbo_rng_seed=QPBO_RNG_SEED, qpbo_rng_scope="process",
                sequence_weight=sequence_weight, init_kkt_weight=init_kkt_weight,
                candidate_uot_weight=candidate_uot_weight, mix_weight=mix_weight, go=settings["go"])


def align_pair(pair=None, *, preset="real", objective=None, noise_level=None, seed=42,
               sequence_weight=None, init_kkt_weight=None, candidate_uot_weight=3.,
               mix_weight=None, mix_schedule=None, max_iterations=1, num_candidates=10,
               trace=None):
    """Solve one pair. Return config, node orders, initial/final labels, metrics and seconds.

    For example: align_pair("RN-SP", objective="ICS") or align_pair(preset="noise", noise_level=20).
    A noise-scan call runs one KKT weight. The command line enumerates preset grids.
    Every preset alternates 0.65/0.35 per candidate by default. A fixed
    mix_weight overrides this default, and an explicit per-iteration
    mix_schedule takes precedence over both.
    The optional trace(step, stage, labels) receives read-only-by-convention stage outputs.
    """
    config = _config(pair, preset, objective, noise_level, seed, sequence_weight,
                     init_kkt_weight, candidate_uot_weight, mix_weight)
    if max_iterations < 0 or num_candidates < 0:
        raise ValueError("Iteration and candidate counts must be nonnegative")
    if mix_schedule is not None:
        mix_schedule = [float(value) for value in mix_schedule]
        if len(mix_schedule) != max_iterations:
            raise ValueError("mix_schedule must contain one value per iteration")
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in mix_schedule):
            raise ValueError("mix_schedule values must be finite and in [0, 1]")
    config.update(mix_schedule=mix_schedule, fusion_iterations=max_iterations,
                  candidates_per_iteration=num_candidates)
    pair, objective, noise_level = config["pair"], config["objective"], config["noise_level"]
    sequence_weight = config["sequence_weight"]
    noisy = noise_level is not None
    device = torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError(f"{pair}/{objective}: CUDA is required by the FBA experiment presets")
    torch.manual_seed(seed)
    np.random.seed(seed)
    source_path, target_path, scores_path = ppi.input_paths(pair, noise_level)
    timings = {}
    stage = "load"
    try:
        with asm.stage_time(timings, "load_s", device):
            source_graph, source_nodes, A1 = ppi.read_network(source_path, reverse=noisy)
            target_graph, target_nodes, A2 = ppi.read_network(target_path, reverse=noisy)
        stage = "prepare"
        with asm.stage_time(timings, "prepare_s", device):
            if noisy:
                scores = np.zeros((len(source_nodes), len(target_nodes)), dtype=np.float32)
            else:
                raw = ppi.read_sequence_scores(scores_path, source_nodes, target_nodes)
                K = ppi.normalize_sequence(raw, device)
                del raw
                scores = K.cpu().numpy()
            problem = ppi.Problem(A1, A2, scores)
            kernel_source = ppi.source_matrix(A1, objective)
        stage = "GPU upload"
        with asm.stage_time(timings, "upload_s", device):
            source = torch.as_tensor(kernel_source, device=device)
            target = torch.as_tensor(A2, device=device)
            if noisy:
                K = torch.as_tensor(scores, device=device)
        del kernel_source
        stage = "ASM-KKT initialization"
        with asm.stage_time(timings, "asm_s", device):
            initial = asm.initialize(source, target, K, objective=objective,
                                     sequence_weight=sequence_weight, kkt_weight=config["init_kkt_weight"],
                                     dense_support=noisy, timings=timings)
        stage = "Fusion Moves"
        with asm.stage_time(timings, "fusion_s", device):
            final, info = refine_alignment(problem, initial, source, target, K, objective=objective,
                                           sequence_weight=sequence_weight, uot_weight=candidate_uot_weight,
                                           mix_weight=config["mix_weight"], mix_schedule=mix_schedule,
                                           max_iterations=max_iterations, num_candidates=num_candidates,
                                           trace=trace)
        del source, target, K
        stage = "evaluation"
        with asm.stage_time(timings, "evaluation_s", device):
            truth = None
            if noisy:
                target_id = {node: i for i, node in enumerate(target_nodes)}
                truth = np.array([target_id.get(node, -1) for node in source_nodes], dtype=np.int64)
            initial_metrics = ppi.metrics(problem, initial, truth)
            final_metrics = ppi.metrics(problem, final, truth)
        timings["go_s"] = 0.
        if config["go"]:
            stage = "GO"
            with asm.stage_time(timings, "go_s", device):
                args = pair, (source_graph, target_graph), (source_nodes, target_nodes)
                initial_metrics.update(ppi.go_metrics(*args, initial))
                final_metrics.update(ppi.go_metrics(*args, final))
    except Exception as exc:
        raise RuntimeError(f"{pair}/{objective} during {stage}: {exc}") from exc

    config.update(
        candidate_mix_weights=[row["mix_weight"] for row in info["candidates"]],
        source_path=str(source_path.relative_to(ppi.ROOT)), target_path=str(target_path.relative_to(ppi.ROOT)),
        sequence_path=str(scores_path.relative_to(ppi.ROOT)) if scores_path else None,
        node_order="reverse LEDA" if noisy else "LEDA", precision="float32",
        source_nodes=len(source_nodes), target_nodes=len(target_nodes),
        source_edges=source_graph.number_of_edges(), target_edges=target_graph.number_of_edges(),
        sequence_top_k=None if noisy else ppi.SEQUENCE_TOP_K, sequence_cap_quantile=None if noisy else ppi.CAP_QUANTILE,
        asm_top_k=asm.INITIAL_TOP_K, asm_support_solver="linear_sum_assignment",
        asm_max_iterations=asm.ASM_MAX_ITERATIONS, asm_tolerance=asm.ASM_TOLERANCE,
        asm_iterations=timings.pop("asm_iterations"), asm_effective_sequence_weight=timings.pop("asm_effective_sequence_weight"),
        fixed_mu=ppi.FIXED_MU[objective], softassign_max_outer=asm.SOFTASSIGN_MAX_OUTER,
        softassign_tolerance=asm.SOFTASSIGN_TOLERANCE, uot_tau=asm.UOT_TAU, uot_epsilon=asm.UOT_EPSILON,
        uot_max_iterations=asm.UOT_MAX_ITERATIONS, uot_tolerance=asm.UOT_TOLERANCE,
        candidate_lap="adaptive row top-k, sparse", candidate_epsilon=candidates.TOPK_EPSILON,
        candidate_rho=candidates.LAMBDA_RHO, candidate_lambda_cutoff=candidates.LAMBDA_ZERO_THRESHOLD,
        device=str(device),
        gpu=torch.cuda.get_device_name(device), torch_version=str(torch.__version__),
        numpy_version=np.__version__, scipy_version=scipy.__version__, cuda_version=torch.version.cuda,
        cuda_matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32)
    timings.update({name: value for name, value in info.items() if name.endswith("_s")})
    timings["solve_s"] = timings["asm_s"] + timings["fusion_s"]
    timings["total_s"] = sum(timings[k] for k in ("load_s", "prepare_s", "upload_s", "asm_s",
                                                   "fusion_s", "evaluation_s", "go_s"))
    return dict(config=config, initial_metrics=initial_metrics, final_metrics=final_metrics,
                timings=timings, rounds=info["rounds"], candidates=info["candidates"], candidate_count=info["candidate_count"],
                source_nodes=source_nodes, target_nodes=target_nodes, initial=initial, final=final)


def _write_case(path, result, traces):
    path.mkdir()
    nodes, targets = result["source_nodes"], result["target_nodes"]
    first, last = result["initial"], result["final"]
    table = pd.DataFrame(dict(source_id=np.arange(len(nodes)), source=nodes, initial_label=first,
                              initial_target=[targets[j] if j >= 0 else "" for j in first],
                              final_label=last, final_target=[targets[j] if j >= 0 else "" for j in last]))
    table.to_csv(path / "mapping.tsv", sep="\t", index=False)
    if traces is not None:
        # The current proposal on entry is the preceding step's accepted mapping.
        snapshots = {"current_1": first}
        for (step, stage), labels in traces.items():
            if stage == "current":
                snapshots[f"current_{step + 1}"] = labels
            else:
                snapshots[f"{stage}_{step}"] = labels
        np.savez_compressed(path / "trace.npz", initial=first, final=last,
                            source_nodes=nodes, target_nodes=targets, **snapshots)
    summary = {key: result[key] for key in ("config", "timings", "rounds", "candidates", "candidate_count")}
    for key in ("initial_metrics", "final_metrics"):
        summary[key] = {k: float(v) if math.isfinite(v) else None for k, v in result[key].items()}
    (path / "result.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False,
                                                  allow_nan=False) + "\n", encoding="utf-8")
    return summary


def _workbook(run_dir, completed):
    metrics, configs, timings, rounds, proposals = [], [], [], [], []
    for case, result in completed:
        cfg = result["config"]
        key = {"case": case, "pair": cfg["pair"], "objective": cfg["objective"]}
        row = dict(key, sequence_weight=cfg["sequence_weight"], init_kkt_weight=cfg["init_kkt_weight"],
                   candidate_uot_weight=cfg["candidate_uot_weight"], mix_weight=cfg["mix_weight"],
                   candidate_mix_weights=cfg["candidate_mix_weights"],
                   seed=cfg["seed"], candidates=result["candidate_count"], mapping=f"{case}/mapping.tsv")
        for stage in ("initial", "final"):
            row.update({f"{metric}_{stage}": value for metric, value in result[f"{stage}_metrics"].items()})
        metrics.append(row)
        configs.append(dict(case=case, **cfg))
        timings.append(dict(key, **result["timings"]))
        rounds.extend(dict(key, **entry) for entry in result["rounds"])
        proposals.extend(dict(key, **entry) for entry in result["candidates"])
    temporary = run_dir / ".results.xlsx"
    with pd.ExcelWriter(temporary, engine="openpyxl") as writer:
        for sheet, rows in (("metrics", metrics), ("timings_s", timings), ("config", configs),
                            ("rounds", rounds), ("candidates", proposals)):
            pd.DataFrame(rows).to_excel(writer, sheet_name=sheet, index=False, freeze_panes=(1, 3))
            writer.sheets[sheet].auto_filter.ref = writer.sheets[sheet].dimensions
    temporary.replace(run_dir / "results.xlsx")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, default="real")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--pair", nargs="+", help="One or more ordered pairs, e.g. RN-SP SP-CE")
    group.add_argument("--noise-level", type=int, nargs="+", choices=EXPERIMENTS["noise_levels"])
    parser.add_argument("--objective", nargs="+", choices=ppi.FIXED_MU)
    parser.add_argument("--seed", type=int, default=42,
                        help="Reset NumPy and PyTorch before every alignment; QPBO uses its process stream")
    parser.add_argument("--sequence-weight", type=float, nargs="+")
    parser.add_argument("--init-kkt-weight", type=float, nargs="+")
    parser.add_argument("--candidate-uot-weight", type=float, default=3.)
    parser.add_argument("--mix-weight", type=float, nargs="+", default=[None],
                        help="Fixed weight(s) for separate runs. By default, every preset alternates "
                             "0.65 and 0.35 per candidate, starting with 0.65.")
    parser.add_argument("--output-dir", type=Path, default=ppi.ROOT / "results/fba_refactor",
                        help="Parent folder for a fresh batch and its results.xlsx")
    parser.add_argument("--trace", action="store_true", help="Also save all candidate and fused maps in trace.npz")
    args = parser.parse_args()
    settings = PRESETS[args.preset]
    pairs = args.pair or EXPERIMENTS["real_pairs"]
    if settings["data"] == "noise":
        pairs = args.pair or [f"Y0-Y{x}" for x in (args.noise_level or EXPERIMENTS["noise_levels"])]
    elif args.noise_level:
        parser.error("--noise-level requires a noise preset")
    grid = product(pairs, args.objective or settings["objectives"],
                   args.sequence_weight or settings["sequence_weights"],
                   args.init_kkt_weight or settings["init_kkt_weights"], args.mix_weight)
    try:
        jobs = [_config(pair, args.preset, obj, None, args.seed, seq, kkt, args.candidate_uot_weight, mix)
                for pair, obj, seq, kkt, mix in grid]
    except ValueError as exc:
        parser.error(str(exc))

    args.output_dir.mkdir(exist_ok=True, parents=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(tempfile.mkdtemp(prefix=f"{args.preset}-{stamp}-", dir=args.output_dir)).resolve()
    print(f"Batch: {run_dir}", flush=True)
    completed = []
    for number, cfg in enumerate(jobs, 1):
        case = f"{number:03}-{cfg['pair']}-{cfg['objective']}"
        print(f"[{number}/{len(jobs)}] {case}  sequence={cfg['sequence_weight']}  KKT={cfg['init_kkt_weight']}", flush=True)
        traces = {} if args.trace else None
        def capture(step, stage, labels):
            traces[step, stage] = labels.copy()
        result = align_pair(cfg["pair"], preset=args.preset, objective=cfg["objective"], seed=args.seed,
                            sequence_weight=cfg["sequence_weight"], init_kkt_weight=cfg["init_kkt_weight"],
                            candidate_uot_weight=cfg["candidate_uot_weight"], mix_weight=cfg["mix_weight"],
                            trace=capture if args.trace else None)
        summary = _write_case(run_dir / case, result, traces)
        completed.append((case, summary))
        _workbook(run_dir, completed)
        print(f"  {summary['candidate_count']} candidates, solve {summary['timings']['solve_s']:.3f} s", flush=True)
    print(run_dir / "results.xlsx", flush=True)


if __name__ == "__main__":
    main()
