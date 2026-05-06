#!/usr/bin/env python3
"""
Benchmark per-iteration wall-clock cost for the three local experiment drivers.

The companion script run_scaling_benchmark.py expects this file to emit
timing_summary_dim<dim>.csv with at least the row
Algorithm=<name>, Step=iteration_start, Average_Time=<seconds>.
"""

from __future__ import annotations

import argparse
import csv
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from algorithm2 import F2CSAAlgorithm2Working
from dsblo import DSBLOOptII
from problem import StronglyConvexBilevelProblem
from ssigd import CorrectSSIGD


@dataclass
class TimingRecord:
    """Per-seed timing measurement for one algorithm and dimension.

    Attributes:
        algorithm: Name of the measured algorithm.
        seed: Random seed for the synthetic instance.
        dim: Problem dimension.
        iterations: Number of iterations included in the timed pass.
        total_seconds: Total wall-clock duration of the timed pass.
        per_iteration_seconds: Average wall-clock time per iteration.
    """

    algorithm: str
    seed: int
    dim: int
    iterations: int
    total_seconds: float
    per_iteration_seconds: float


def set_seed(seed: int) -> None:
    """Set all random seeds used by the synthetic timing run."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_problem(dim: int, constraints: int, noise_std: float) -> tuple[StronglyConvexBilevelProblem, torch.Tensor]:
    """Construct one seeded synthetic bilevel problem and initial point.

    Args:
        dim: Upper- and lower-level dimension.
        constraints: Legacy compatibility argument; the current problem uses
            ``2 * dim`` box inequalities.
        noise_std: Standard deviation for stochastic perturbations.

    Returns:
        Tuple of the problem instance and a random initial upper-level point.
    """
    problem = StronglyConvexBilevelProblem(
        dim=dim,
        num_constraints=constraints,
        noise_std=noise_std,
        strong_convex=True,
        device="cpu",
    )
    x0 = torch.randn(dim, dtype=torch.float64)
    return problem, x0


def run_f2csa(problem: StronglyConvexBilevelProblem, x0: torch.Tensor, iterations: int) -> TimingRecord:
    """Measure per-iteration time for the F2CSA clipped outer method.

    Args:
        problem: Synthetic bilevel problem instance.
        x0: Initial upper-level point.
        iterations: Number of timed outer iterations.

    Returns:
        Timing record for F2CSA.
    """
    algo = F2CSAAlgorithm2Working(problem)
    alpha = 0.1
    # Warm the solver path once so the timed pass better reflects steady-state
    # per-iteration cost instead of first-compile overhead.
    algo.optimize(
        x0=x0.clone(),
        T=1,
        D=0.03,
        eta=1e-5,
        delta=alpha**3,
        alpha=alpha,
        N_g=64,
        warm_ll=False,
        verbose=False,
    )
    start = time.perf_counter()
    result = algo.optimize(
        x0=x0.clone(),
        T=iterations,
        D=0.03,
        eta=1e-5,
        delta=alpha**3,
        alpha=alpha,
        N_g=64,
        warm_ll=False,
        verbose=False,
    )
    elapsed = time.perf_counter() - start
    ran = max(int(result.get("iterations", iterations)), 1)
    return TimingRecord(
        algorithm="F2CSA",
        seed=0,
        dim=problem.dim,
        iterations=ran,
        total_seconds=elapsed,
        per_iteration_seconds=elapsed / ran,
    )


def run_dsblo(problem: StronglyConvexBilevelProblem, x0: torch.Tensor, iterations: int, noise_std: float) -> TimingRecord:
    """Measure per-iteration time for the DS-BLO baseline.

    Args:
        problem: Synthetic bilevel problem instance.
        x0: Initial upper-level point.
        iterations: Number of timed outer iterations.
        noise_std: Perturbation scale passed to the DS-BLO driver.

    Returns:
        Timing record for DS-BLO.
    """
    algo = DSBLOOptII(problem)
    algo.optimize(
        x0=x0.clone(),
        T=1,
        alpha=1.0,
        sigma=noise_std,
        grad_clip=5.0,
        eta_cap=1e-2,
        gamma1=0.01,
        gamma2=1.0,
        beta=0.8,
        adapt_eta=True,
        verbose=False,
        log_every=1,
        log_csv=None,
        sample_every=1,
    )
    start = time.perf_counter()
    result = algo.optimize(
        x0=x0.clone(),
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
        log_every=max(1, iterations),
        log_csv=None,
        sample_every=max(1, iterations),
    )
    elapsed = time.perf_counter() - start
    ran = max(int(result.get("iterations", iterations)), 1)
    return TimingRecord(
        algorithm="DSBLO",
        seed=0,
        dim=problem.dim,
        iterations=ran,
        total_seconds=elapsed,
        per_iteration_seconds=elapsed / ran,
    )


def run_ssigd(problem: StronglyConvexBilevelProblem, x0: torch.Tensor, iterations: int) -> TimingRecord:
    """Measure per-iteration time for the SSIGD baseline.

    Args:
        problem: Synthetic bilevel problem instance.
        x0: Initial upper-level point.
        iterations: Number of timed outer iterations.

    Returns:
        Timing record for SSIGD.
    """
    algo = CorrectSSIGD(problem)
    algo.solve(
        T=1,
        beta=0.0001,
        x0=x0.clone(),
        diminishing=True,
        mu_F=None,
        log_csv=None,
        sample_every=1,
        mu_scale=40.0,
        oscillation_detection=False,
        auto_switch=False,
    )
    start = time.perf_counter()
    _, losses, _ = algo.solve(
        T=iterations,
        beta=0.0001,
        x0=x0.clone(),
        diminishing=True,
        mu_F=None,
        log_csv=None,
        sample_every=max(1, iterations),
        mu_scale=40.0,
        oscillation_detection=False,
        auto_switch=False,
    )
    elapsed = time.perf_counter() - start
    ran = max(len(losses), 1)
    return TimingRecord(
        algorithm="SSIGD",
        seed=0,
        dim=problem.dim,
        iterations=ran,
        total_seconds=elapsed,
        per_iteration_seconds=elapsed / ran,
    )


def aggregate(records: list[TimingRecord]) -> dict[str, tuple[float, float, int]]:
    """Aggregate per-seed timing records by algorithm.

    Args:
        records: Raw timing records from one or more seeds.

    Returns:
        Mapping from algorithm name to ``(mean, std, count)`` for per-iteration
        wall-clock time.
    """
    grouped: dict[str, list[float]] = {}
    for record in records:
        grouped.setdefault(record.algorithm, []).append(record.per_iteration_seconds)

    summary: dict[str, tuple[float, float, int]] = {}
    for algorithm, values in grouped.items():
        summary[algorithm] = (float(np.mean(values)), float(np.std(values)), len(values))
    return summary


def write_per_seed_csv(path: Path, records: list[TimingRecord]) -> None:
    """Write raw per-seed timing measurements to CSV."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "Algorithm",
                "Seed",
                "Dimension",
                "Iterations",
                "Total_Time",
                "Average_Time",
            ]
        )
        for record in records:
            writer.writerow(
                [
                    record.algorithm,
                    record.seed,
                    record.dim,
                    record.iterations,
                    f"{record.total_seconds:.6f}",
                    f"{record.per_iteration_seconds:.6f}",
                ]
            )


def write_summary_csv(path: Path, dim: int, iterations: int, summary: dict[str, tuple[float, float, int]]) -> None:
    """Write the summary CSV consumed by the scaling plot driver."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "Algorithm",
                "Step",
                "Average_Time",
                "Std_Time",
                "Num_Seeds",
                "Iterations",
                "Dimension",
            ]
        )
        for algorithm in ("F2CSA", "DSBLO", "SSIGD"):
            if algorithm not in summary:
                continue
            avg_time, std_time, num_seeds = summary[algorithm]
            writer.writerow(
                [
                    algorithm,
                    "iteration_start",
                    f"{avg_time:.6f}",
                    f"{std_time:.6f}",
                    num_seeds,
                    iterations,
                    dim,
                ]
            )


def main() -> int:
    """Run timing measurements for a single dimension and write CSV outputs."""
    parser = argparse.ArgumentParser(description="Benchmark per-iteration time for F2CSA, DSBLO, and SSIGD.")
    parser.add_argument("--dim", type=int, required=True, help="Problem dimension.")
    parser.add_argument(
        "--constraints",
        type=int,
        default=10,
        help="Legacy compatibility flag; the current box benchmark always uses 2 * dim scalar inequalities.",
    )
    parser.add_argument("--T", type=int, default=1, help="Number of algorithm iterations to run.")
    parser.add_argument("--noise-std", type=float, default=0.01, help="Problem noise standard deviation.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1234], help="Seeds used for averaging.")
    parser.add_argument("--output-dir", type=str, default="timing_analysis_output", help="Directory for CSV outputs.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_records: list[TimingRecord] = []
    for seed in args.seeds:
        set_seed(seed)
        problem, x0 = build_problem(args.dim, args.constraints, args.noise_std)

        f2csa_record = run_f2csa(problem, x0, args.T)
        f2csa_record.seed = seed
        all_records.append(f2csa_record)

        set_seed(seed)
        problem, x0 = build_problem(args.dim, args.constraints, args.noise_std)
        dsblo_record = run_dsblo(problem, x0, args.T, args.noise_std)
        dsblo_record.seed = seed
        all_records.append(dsblo_record)

        set_seed(seed)
        problem, x0 = build_problem(args.dim, args.constraints, args.noise_std)
        ssigd_record = run_ssigd(problem, x0, args.T)
        ssigd_record.seed = seed
        all_records.append(ssigd_record)

    summary = aggregate(all_records)

    per_seed_path = output_dir / f"timing_per_seed_dim{args.dim}.csv"
    summary_path = output_dir / f"timing_summary_dim{args.dim}.csv"
    write_per_seed_csv(per_seed_path, all_records)
    write_summary_csv(summary_path, args.dim, args.T, summary)

    print(f"Wrote {per_seed_path}")
    print(f"Wrote {summary_path}")
    for algorithm in ("F2CSA", "DSBLO", "SSIGD"):
        if algorithm not in summary:
            continue
        avg_time, std_time, num_seeds = summary[algorithm]
        print(
            f"{algorithm}: avg={avg_time:.6f}s std={std_time:.6f}s "
            f"across {num_seeds} seed(s)"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
