#!/usr/bin/env python3
"""Run the paper's synthetic multi-seed bilevel convergence audit.

The audit compares F2CSA, SSIGD, and DS-BLO on the released strongly convex
box-constrained problem family. It writes per-seed traces and aggregate CSV/JSON
summaries that support the convergence discussion in the manuscript.
"""

import argparse
import csv
import json
import os
import random
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
import torch

from algorithm2 import F2CSAAlgorithm2Working
from dsblo import DSBLOOptII
from problem import StronglyConvexBilevelProblem
from ssigd import CorrectSSIGD


def set_all_seeds(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds for a reproducible run."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)


def parse_seeds(raw: str | list[str]) -> list[int]:
    """Parse space- or comma-separated seed values into integers.

    Args:
        raw: One string or a list of strings containing seed tokens.

    Returns:
        Parsed integer seed list.
    """
    items = [raw] if isinstance(raw, str) else raw
    tokens: list[str] = []
    for item in items:
        tokens.extend(str(item).replace(",", " ").split())
    return [int(token) for token in tokens]


def sample_series(values: list[float], step: int) -> list[tuple[int, float]]:
    """Downsample a loss trajectory while always retaining the final point.

    Args:
        values: Full trajectory values.
        step: Sampling interval in trajectory indices.

    Returns:
        ``(index, value)`` pairs for the sampled trajectory.
    """
    if not values:
        return []
    sampled: list[tuple[int, float]] = []
    for index in range(0, len(values), max(1, step)):
        sampled.append((index, float(values[index])))
    if sampled[-1][0] != len(values) - 1:
        sampled.append((len(values) - 1, float(values[-1])))
    return sampled


def summarize_algorithm(values: list[float], returned_final_ul_loss: float | None = None) -> dict[str, float]:
    """Summarize final, best, and selection-gap metrics for one trajectory.

    Args:
        values: Recorded upper-level loss trajectory.
        returned_final_ul_loss: Optional selected-output loss when an algorithm
            returns a point other than its last iterate.

    Returns:
        Flat dictionary of final, raw-final, best, gap, and count metrics.
    """
    raw_final = float(values[-1])
    best = float(min(values))
    returned = raw_final if returned_final_ul_loss is None else float(returned_final_ul_loss)
    selection_gap_abs = float(returned - best)
    selection_gap_rel = float(selection_gap_abs / max(1.0, abs(best)))
    return {
        "final_ul_loss": returned,
        "raw_final_ul_loss": raw_final,
        "returned_ul_loss": returned,
        "best_ul_loss": best,
        "selection_gap_abs": selection_gap_abs,
        "selection_gap_rel": selection_gap_rel,
        "iterations_recorded": int(len(values)),
    }


def run_one_seed(
    seed: int,
    dim: int,
    constraints: int,
    iterations: int,
    noise_std: float,
    sample_every: int,
    out_dir: Path,
    f2csa_alpha: float,
    f2csa_D: float,
    f2csa_eta: float,
    f2csa_Ng: int,
    f2csa_warm_ll: bool,
) -> dict:
    """Run SSIGD, DS-BLO, and F2CSA once on a shared seeded instance.

    Args:
        seed: Random seed for problem generation and algorithm stochasticity.
        dim: Upper- and lower-level dimension.
        constraints: Legacy compatibility argument for problem construction.
        iterations: Outer iteration budget for each algorithm.
        noise_std: Standard deviation of stochastic matrix perturbations.
        sample_every: Interval for per-algorithm CSV logging and summaries.
        out_dir: Directory receiving per-seed metric files.
        f2csa_alpha: F2CSA penalty scale.
        f2csa_D: F2CSA clipping radius.
        f2csa_eta: F2CSA outer step size.
        f2csa_Ng: F2CSA nominal hypergradient batch size.
        f2csa_warm_ll: Whether F2CSA warm-starts the penalty minimizer.

    Returns:
        Nested dictionary containing comparable metrics for all algorithms.
    """
    set_all_seeds(seed)
    problem = StronglyConvexBilevelProblem(
        dim=dim,
        num_constraints=constraints,
        noise_std=noise_std,
        strong_convex=True,
    )
    x0 = torch.randn(dim, dtype=torch.float64)

    y0_star, _, y0_info = problem.solve_lower_level(x0, solver="pgd")
    init_ul = float(problem.upper_objective(x0, y0_star).item())

    seed_dir = out_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    for existing_name in ("ssigd_iter_metrics.csv", "dsblo_iter_metrics.csv", "f2csa2_iter_metrics.csv"):
        existing_path = seed_dir / existing_name
        if existing_path.exists():
            existing_path.unlink()

    ssigd = CorrectSSIGD(problem)
    _, ssigd_losses, ssigd_grad_norms = ssigd.solve(
        T=iterations,
        beta=0.0001,
        x0=x0,
        diminishing=True,
        mu_F=None,
        log_csv=str(seed_dir / "ssigd_iter_metrics.csv"),
        sample_every=sample_every,
        mu_scale=40.0,
        oscillation_detection=False,
        auto_switch=False,
    )

    dsblo = DSBLOOptII(problem)
    dsblo_result = dsblo.optimize(
        x0=x0,
        T=iterations,
        alpha=1.0,
        sigma=noise_std,
        grad_clip=5.0,
        eta_cap=1e-2,
        gamma1=0.01,
        gamma2=1.0,
        beta=0.8,
        adapt_eta=True,
        verbose=False,
        log_every=200,
        log_csv=str(seed_dir / "dsblo_iter_metrics.csv"),
        sample_every=sample_every,
    )

    algo2 = F2CSAAlgorithm2Working(problem)
    f2csa_result = algo2.optimize(
        x0=x0,
        T=iterations,
        D=f2csa_D,
        eta=f2csa_eta,
        delta=(f2csa_alpha ** 3),
        alpha=f2csa_alpha,
        N_g=f2csa_Ng,
        warm_ll=f2csa_warm_ll,
        log_csv=str(seed_dir / "f2csa2_iter_metrics.csv"),
        verbose=False,
    )

    return {
        "seed": seed,
        "initial_ul_loss": init_ul,
        "initial_ll_backend": y0_info.get("solver", "PGD"),
        "ssigd": {
            **summarize_algorithm(ssigd_losses),
            "final_grad_norm": float(ssigd_grad_norms[-1]),
            "sampled_ul_losses": sample_series(ssigd_losses, sample_every),
        },
        "dsblo": {
            **summarize_algorithm(dsblo_result["ul_losses"]),
            "final_grad_norm": float(dsblo_result["hypergrad_norms"][-1]),
            "sampled_ul_losses": sample_series(dsblo_result["ul_losses"], sample_every),
        },
        "f2csa": {
            **summarize_algorithm(
                f2csa_result["ul_losses"],
                returned_final_ul_loss=float(f2csa_result["final_ul_loss"]),
            ),
            "final_grad_norm": float(f2csa_result["hypergrad_norms"][-1]),
            "sampled_ul_losses": sample_series(f2csa_result["ul_losses"], sample_every),
            "early_stop_triggered": bool(f2csa_result["iterations"] < iterations),
        },
    }


def write_per_seed_summary(path: Path, runs: list[dict]) -> None:
    """Write one CSV row per seed with comparable final and best-loss metrics."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "seed",
                "initial_ul_loss",
                "initial_ll_backend",
                "ssigd_final_ul_loss",
                "ssigd_best_ul_loss",
                "ssigd_final_grad_norm",
                "ssigd_iterations_recorded",
                "dsblo_final_ul_loss",
                "dsblo_best_ul_loss",
                "dsblo_final_grad_norm",
                "dsblo_iterations_recorded",
                "f2csa_returned_ul_loss",
                "f2csa_raw_final_ul_loss",
                "f2csa_best_ul_loss",
                "f2csa_selection_gap_abs",
                "f2csa_selection_gap_rel",
                "f2csa_final_grad_norm",
                "f2csa_iterations_recorded",
                "f2csa_early_stop_triggered",
            ]
        )
        for run in runs:
            writer.writerow(
                [
                    run["seed"],
                    run["initial_ul_loss"],
                    run["initial_ll_backend"],
                    run["ssigd"]["final_ul_loss"],
                    run["ssigd"]["best_ul_loss"],
                    run["ssigd"]["final_grad_norm"],
                    run["ssigd"]["iterations_recorded"],
                    run["dsblo"]["final_ul_loss"],
                    run["dsblo"]["best_ul_loss"],
                    run["dsblo"]["final_grad_norm"],
                    run["dsblo"]["iterations_recorded"],
                    run["f2csa"]["final_ul_loss"],
                    run["f2csa"]["raw_final_ul_loss"],
                    run["f2csa"]["best_ul_loss"],
                    run["f2csa"]["selection_gap_abs"],
                    run["f2csa"]["selection_gap_rel"],
                    run["f2csa"]["final_grad_norm"],
                    run["f2csa"]["iterations_recorded"],
                    run["f2csa"]["early_stop_triggered"],
                ]
            )


def write_algorithm_summary(path: Path, runs: list[dict]) -> None:
    """Write algorithm-level means and population standard deviations."""
    algorithms = ["ssigd", "dsblo", "f2csa"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "algorithm",
                "num_seeds",
                "mean_final_ul_loss",
                "std_final_ul_loss",
                "mean_best_ul_loss",
                "std_best_ul_loss",
                "mean_raw_final_ul_loss",
                "std_raw_final_ul_loss",
                "mean_selection_gap_abs",
                "std_selection_gap_abs",
                "mean_selection_gap_rel",
                "std_selection_gap_rel",
                "mean_final_grad_norm",
                "std_final_grad_norm",
                "mean_iterations_recorded",
                "std_iterations_recorded",
            ]
        )
        for algorithm in algorithms:
            finals = [float(run[algorithm]["final_ul_loss"]) for run in runs]
            bests = [float(run[algorithm]["best_ul_loss"]) for run in runs]
            raw_finals = [float(run[algorithm]["raw_final_ul_loss"]) for run in runs]
            gap_abs = [float(run[algorithm]["selection_gap_abs"]) for run in runs]
            gap_rel = [float(run[algorithm]["selection_gap_rel"]) for run in runs]
            grads = [float(run[algorithm]["final_grad_norm"]) for run in runs]
            iters = [float(run[algorithm]["iterations_recorded"]) for run in runs]
            writer.writerow(
                [
                    algorithm.upper(),
                    len(runs),
                    mean(finals),
                    pstdev(finals) if len(finals) > 1 else 0.0,
                    mean(bests),
                    pstdev(bests) if len(bests) > 1 else 0.0,
                    mean(raw_finals),
                    pstdev(raw_finals) if len(raw_finals) > 1 else 0.0,
                    mean(gap_abs),
                    pstdev(gap_abs) if len(gap_abs) > 1 else 0.0,
                    mean(gap_rel),
                    pstdev(gap_rel) if len(gap_rel) > 1 else 0.0,
                    mean(grads),
                    pstdev(grads) if len(grads) > 1 else 0.0,
                    mean(iters),
                    pstdev(iters) if len(iters) > 1 else 0.0,
                ]
            )


def write_trajectory_summary(path: Path, runs: list[dict], sample_every: int) -> None:
    """Write sampled mean trajectories across seeds for plotting or review."""
    algorithms = ["ssigd", "dsblo", "f2csa"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["algorithm", "iter", "mean_ul_loss", "std_ul_loss", "min_ul_loss", "max_ul_loss", "num_seeds"])
        for algorithm in algorithms:
            common_max = min(len(run[algorithm]["sampled_ul_losses"]) for run in runs)
            for position in range(common_max):
                iter_value = int(runs[0][algorithm]["sampled_ul_losses"][position][0])
                values = [float(run[algorithm]["sampled_ul_losses"][position][1]) for run in runs]
                writer.writerow(
                    [
                        algorithm.upper(),
                        iter_value,
                        mean(values),
                        pstdev(values) if len(values) > 1 else 0.0,
                        min(values),
                        max(values),
                        len(values),
                    ]
                )


def build_protocol_manifest(
    seeds: list[int],
    dim: int,
    constraints: int,
    iterations: int,
    noise_std: float,
    sample_every: int,
    out_dir: Path,
    f2csa_alpha: float,
    f2csa_D: float,
    f2csa_eta: float,
    f2csa_Ng: int,
    f2csa_warm_ll: bool,
) -> dict:
    """Build a machine-readable manifest for the current audit protocol.

    Returns:
        JSON-serializable dictionary recording the problem family, seeds,
        algorithm knobs, backend notes, and claim boundary.
    """
    return {
        "status": "current_rerun_audit",
        "scope": "Current multi-seed convergence audit for the shared synthetic constrained bilevel comparison.",
        "output_dir": str(out_dir),
        "shared_problem_family": {
            "dim": dim,
            "constraints_argument": constraints,
            "effective_constraints_in_problem": f"box constraints with 2 * dim = {2 * dim}",
            "noise_std": noise_std,
        },
        "seeds": seeds,
        "outer_iterations_cap": iterations,
        "sampling_interval": sample_every,
        "backend_notes": {
            "initial_reference_line": "PGD lower-level solve in this audit script",
            "ssigd_ll_solver": "PGD via problem.solve_lower_level(..., solver='pgd')",
            "dsblo_ll_solver": "PGD via problem.solve_lower_level(..., solver='pgd')",
            "f2csa_ll_solver": "PGD via problem.solve_lower_level(..., solver='pgd') with recovered box duals",
        },
        "algorithm_knobs": {
            "SSIGD": {
                "beta": 0.0001,
                "diminishing": True,
                "mu_scale": 40.0,
                "oscillation_detection": False,
                "auto_switch": False,
            },
            "DSBLO": {
                "alpha": 1.0,
                "sigma": noise_std,
                "grad_clip": 5.0,
                "eta_cap": 1e-2,
                "gamma1": 0.01,
                "gamma2": 1.0,
                "beta": 0.8,
                "adapt_eta": True,
            },
            "F2CSA": {
                "alpha": f2csa_alpha,
                "D": f2csa_D,
                "eta": f2csa_eta,
                "delta": f2csa_alpha ** 3,
                "N_g": f2csa_Ng,
                "warm_ll": f2csa_warm_ll,
                "inner_delta_schedule": "alpha^5",
                "inner_penalty_box_qp_max_iter": 4000,
                "inner_penalty_grad_tol": "max(alpha^5, 1e-10)",
                "outer_early_stop_window": 50,
                "outer_early_stop_ul_tol": 1e-3,
                "outer_early_stop_hg_tol": 1e-2,
            },
        },
        "claim_boundary": {
            "intended_use": "qualitative current rerun audit and uncertainty summary on the released toy problem family",
            "not_claimed": [
                "state-of-the-art performance",
                "statistical superiority on benchmark datasets",
                "equal-compute fairness across methods",
                "exact archival hardware or software provenance of the exported paper PDFs",
            ],
        },
    }


def main() -> int:
    """Parse CLI arguments, run all seeds, and write audit artifacts."""
    parser = argparse.ArgumentParser(description="Run a current multi-seed convergence audit for SSIGD, DSBLO, and F2CSA.")
    parser.add_argument("--dim", type=int, default=50)
    parser.add_argument(
        "--constraints",
        type=int,
        default=10,
        help="Legacy compatibility flag; the released box benchmark always uses 2 * dim scalar inequalities.",
    )
    parser.add_argument("--T", type=int, default=80)
    parser.add_argument("--noise-std", type=float, default=0.01)
    parser.add_argument(
        "--seeds",
        nargs="+",
        default=["1234", "5678", "9012"],
        help="Seed list; accepts either space-separated values or comma-separated groups.",
    )
    parser.add_argument("--sample-every", type=int, default=20)
    parser.add_argument("--out-dir", type=str, default="logs/multiseed_convergence_audit_tuned80")
    parser.add_argument("--f2csa-alpha", type=float, default=0.1)
    parser.add_argument("--f2csa-D", type=float, default=0.2)
    parser.add_argument("--f2csa-eta", type=float, default=5e-4)
    parser.add_argument("--f2csa-Ng", type=int, default=1)
    parser.add_argument("--f2csa-warm-ll", action="store_true")
    args = parser.parse_args()

    seeds = parse_seeds(args.seeds)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    protocol_manifest = build_protocol_manifest(
        seeds=seeds,
        dim=args.dim,
        constraints=args.constraints,
        iterations=args.T,
        noise_std=args.noise_std,
        sample_every=args.sample_every,
        out_dir=out_dir.resolve(),
        f2csa_alpha=args.f2csa_alpha,
        f2csa_D=args.f2csa_D,
        f2csa_eta=args.f2csa_eta,
        f2csa_Ng=args.f2csa_Ng,
        f2csa_warm_ll=args.f2csa_warm_ll,
    )
    (out_dir / "protocol_manifest.json").write_text(json.dumps(protocol_manifest, indent=2), encoding="utf-8")

    runs: list[dict] = []
    for seed in seeds:
        print(f"[multiseed-audit] running seed {seed}")
        run = run_one_seed(
            seed=seed,
            dim=args.dim,
            constraints=args.constraints,
            iterations=args.T,
            noise_std=args.noise_std,
            sample_every=args.sample_every,
            out_dir=out_dir,
            f2csa_alpha=args.f2csa_alpha,
            f2csa_D=args.f2csa_D,
            f2csa_eta=args.f2csa_eta,
            f2csa_Ng=args.f2csa_Ng,
            f2csa_warm_ll=args.f2csa_warm_ll,
        )
        runs.append(run)
        print(
            "[multiseed-audit] seed {seed} finals: SSIGD={ssigd:.4f}, DSBLO={dsblo:.4f}, F2CSA={f2csa:.4f}".format(
                seed=seed,
                ssigd=run["ssigd"]["final_ul_loss"],
                dsblo=run["dsblo"]["final_ul_loss"],
                f2csa=run["f2csa"]["final_ul_loss"],
            )
        )

    write_per_seed_summary(out_dir / "per_seed_summary.csv", runs)
    write_algorithm_summary(out_dir / "algorithm_summary.csv", runs)
    write_trajectory_summary(out_dir / "trajectory_summary.csv", runs, args.sample_every)
    (out_dir / "full_results.json").write_text(json.dumps(runs, indent=2), encoding="utf-8")

    print(f"[multiseed-audit] wrote {out_dir / 'protocol_manifest.json'}")
    print(f"[multiseed-audit] wrote {out_dir / 'per_seed_summary.csv'}")
    print(f"[multiseed-audit] wrote {out_dir / 'algorithm_summary.csv'}")
    print(f"[multiseed-audit] wrote {out_dir / 'trajectory_summary.csv'}")
    print(f"[multiseed-audit] wrote {out_dir / 'full_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
