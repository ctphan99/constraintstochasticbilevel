#!/usr/bin/env python3
"""
Timing Analysis for DSBLO, F2CSA, and SSIGD Algorithms
Measures the time taken by each step in the algorithms to identify bottlenecks.
"""

import torch
import numpy as np
import time
import os
import csv
from typing import Dict, List, Optional
import argparse

from problem import StronglyConvexBilevelProblem
from dsblo import DSBLOOptII
from algorithm2 import F2CSAAlgorithm2Working
from ssigd import CorrectSSIGD


class TimingProfiler:
    """Profiler to measure timing of each step in algorithms"""
    
    def __init__(self, algorithm_name: str):
        self.algorithm_name = algorithm_name
        self.timings = []
        self.current_timing = {}
    
    def start_timer(self, step_name: str):
        """Start timing a step"""
        self.current_timing[step_name] = time.time()
    
    def end_timer(self, step_name: str):
        """End timing a step and record the duration"""
        if step_name in self.current_timing:
            duration = time.time() - self.current_timing[step_name]
            self.current_timing[f"{step_name}_duration"] = duration
            return duration
        return 0.0
    
    def record_iteration(self, iteration: int):
        """Record timing for current iteration"""
        timing_record = {
            'iteration': iteration,
            'algorithm': self.algorithm_name
        }
        timing_record.update(self.current_timing)
        self.timings.append(timing_record)
        self.current_timing = {}
    
    def get_summary(self) -> Dict:
        """Get summary statistics of all timings"""
        if not self.timings:
            return {}
        
        summary = {}
        for key in self.timings[0].keys():
            if key.endswith('_duration'):
                step_name = key.replace('_duration', '')
                durations = [t[key] for t in self.timings if key in t]
                if durations:
                    summary[step_name] = {
                        'total': sum(durations),
                        'average': np.mean(durations),
                        'min': min(durations),
                        'max': max(durations),
                        'std': np.std(durations)
                    }
        
        return summary


def profile_dsblo(problem: StronglyConvexBilevelProblem, x0: torch.Tensor, T: int = 1) -> TimingProfiler:
    """Profile DSBLO algorithm with detailed timing"""
    profiler = TimingProfiler("DSBLO")
    
    dsblo = DSBLOOptII(problem)
    
    # Initial setup
    profiler.start_timer("initialization")
    _, noise_lower_iter = problem._sample_instance_noise()
    profiler.end_timer("initialization")
    
    # Initial LL solve
    profiler.start_timer("initial_ll_solve")
    yhat = dsblo.solve_ll_perturbed(x0, torch.zeros_like(dsblo.q_0), noise_lower=noise_lower_iter)
    profiler.end_timer("initial_ll_solve")
    
    # Initial hypergradient computation (second-order: implicit-adjoint with CG)
    profiler.start_timer("initial_hypergradient")
    m = dsblo.grad_F(x0, yhat, noise_upper=None, noise_lower=noise_lower_iter)
    profiler.end_timer("initial_hypergradient")
    
    x = x0.clone().detach()
    
    for t in range(1, T + 1):
        profiler.start_timer("iteration_start")
        
        # Noise sampling
        profiler.start_timer("noise_sampling")
        _, noise_lower = problem._sample_instance_noise()
        profiler.end_timer("noise_sampling")
        
        # Step size computation
        profiler.start_timer("step_size_computation")
        grad_norm = torch.norm(m)
        eta = 1.0 / (1.0 * grad_norm + 1.0)
        eta = torch.clamp(torch.tensor(eta), min=1e-4, max=1e-2).item()
        profiler.end_timer("step_size_computation")
        
        # Parameter update
        profiler.start_timer("parameter_update")
        x_prev = x.clone()
        x = x - eta * m
        profiler.end_timer("parameter_update")
        
        # xbar sampling
        profiler.start_timer("xbar_sampling")
        xbar = torch.rand_like(x) * (x - x_prev) + x_prev
        profiler.end_timer("xbar_sampling")
        
        # q_t generation
        profiler.start_timer("q_generation")
        q_t = torch.randn(problem.dim, device=problem.device, dtype=problem.dtype)
        q_t = 1e-6 * (q_t / torch.norm(q_t))
        profiler.end_timer("q_generation")
        
        # Lower level solve
        profiler.start_timer("lower_level_solve")
        yhat = dsblo.solve_ll_perturbed(xbar, q_t, noise_lower=noise_lower)
        profiler.end_timer("lower_level_solve")
        
        # Hypergradient computation (second-order: implicit-adjoint with CG)
        profiler.start_timer("hypergradient_computation")
        g = dsblo.grad_F(xbar, yhat, noise_upper=None, noise_lower=noise_lower)
        profiler.end_timer("hypergradient_computation")
        
        # Gradient clipping
        profiler.start_timer("gradient_clipping")
        g_norm = torch.norm(g)
        if g_norm > 5.0:
            g = g / g_norm * 5.0
        profiler.end_timer("gradient_clipping")
        
        # Momentum update
        profiler.start_timer("momentum_update")
        m_before = m.clone()
        m = 0.8 * m + (1.0 - 0.8) * g
        m_norm = torch.norm(m)
        if m_norm > 5.0:
            m = m / m_norm * 5.0
        profiler.end_timer("momentum_update")
        
        profiler.end_timer("iteration_start")
        profiler.record_iteration(t)
    
    return profiler


def profile_f2csa(problem: StronglyConvexBilevelProblem, x0: torch.Tensor, T: int = 1) -> TimingProfiler:
    """Profile F2CSA Algorithm 2 with detailed timing"""
    profiler = TimingProfiler("F2CSA")
    
    algo2 = F2CSAAlgorithm2Working(problem)
    # Disable verbose output for benchmarking
    algo2.algorithm1.verbose = False
    
    # Initial setup
    profiler.start_timer("initialization")
    x = x0.clone().detach()
    Delta = torch.zeros_like(x)
    D = 0.03
    eta = 1e-5
    alpha = 0.1
    N_g = 64
    profiler.end_timer("initialization")
    
    for t in range(1, T + 1):
        profiler.start_timer("iteration_start")
        
        # Sample s_t
        profiler.start_timer("s_sampling")
        s_t = torch.rand(1, device=problem.device, dtype=problem.dtype).item()
        profiler.end_timer("s_sampling")
        
        # Update x_t and z_t
        profiler.start_timer("point_update")
        x_t = x + Delta
        z_t = x + s_t * Delta
        profiler.end_timer("point_update")
        
        # Hypergradient computation (first-order: PGD penalty minimization)
        profiler.start_timer("hypergradient_computation")
        _, nl_iter = problem._sample_instance_noise()
        oracle_result = algo2.algorithm1.oracle_sample(z_t, alpha, N_g, noise_lower=nl_iter)
        g_t = oracle_result[0] if isinstance(oracle_result, tuple) else oracle_result
        profiler.end_timer("hypergradient_computation")
        
        # Upper level loss computation
        profiler.start_timer("ul_loss_computation")
        y_star, _, _ = problem.solve_lower_level(x_t, solver='pgd')
        ul_loss_t = problem.upper_objective(x_t, y_star).item()
        profiler.end_timer("ul_loss_computation")
        
        # Direction update with clipping
        profiler.start_timer("direction_update")
        Delta = algo2.clip_D(Delta - eta * g_t, D)
        profiler.end_timer("direction_update")
        
        # Update x for next iteration
        x = x_t
        
        profiler.end_timer("iteration_start")
        profiler.record_iteration(t)
    
    return profiler


def profile_ssigd(problem: StronglyConvexBilevelProblem, x0: torch.Tensor, T: int = 1) -> TimingProfiler:
    """Profile SSIGD algorithm with detailed timing"""
    profiler = TimingProfiler("SSIGD")
    
    ssigd = CorrectSSIGD(problem)
    
    # Initial setup
    profiler.start_timer("initialization")
    x = x0.detach().to(device=problem.device, dtype=problem.dtype).clone()
    beta = 0.0001
    mu_F = torch.linalg.eigvals(problem.Q_upper).real.min().item()
    mu_F = max(mu_F, 1e-8) * 40.0
    profiler.end_timer("initialization")
    
    for r in range(1, T + 1):
        profiler.start_timer("iteration_start")
        
        # Noise sampling
        profiler.start_timer("noise_sampling")
        _, noise_lo_iter = problem._sample_instance_noise()
        profiler.end_timer("noise_sampling")
        
        # Lower level solve
        profiler.start_timer("lower_level_solve")
        y_hat = ssigd.solve_ll_with_q(x, ssigd.q, noise_lower=noise_lo_iter)
        profiler.end_timer("lower_level_solve")
        
        # Hypergradient computation (second-order: implicit-adjoint with CG)
        profiler.start_timer("hypergradient_computation")
        grad_est = ssigd.grad_F(x, y_hat, noise_upper=None, noise_lower=noise_lo_iter)
        profiler.end_timer("hypergradient_computation")
        
        # Step size computation
        profiler.start_timer("step_size_computation")
        lr_t = 1.0 / (mu_F * r)
        lr_t = min(lr_t, beta)
        lr_t = max(lr_t, 1e-6)
        profiler.end_timer("step_size_computation")
        
        # Parameter update
        profiler.start_timer("parameter_update")
        x = ssigd.proj_X(x - lr_t * grad_est)
        profiler.end_timer("parameter_update")
        
        # Tracking (UL loss computation)
        profiler.start_timer("ul_loss_computation")
        y_star = ssigd.solve_ll(x, noise_lower=noise_lo_iter)
        F = problem.upper_objective(x, y_star).item()
        profiler.end_timer("ul_loss_computation")
        
        profiler.end_timer("iteration_start")
        profiler.record_iteration(r)
    
    return profiler


def run_timing_analysis(dim: int = 1000, constraints: int = 10, T: int = 1, seeds: list = [1234], 
                       noise_std: float = 0.01, output_dir: str = "timing_analysis_output"):
    """Run comprehensive timing analysis for all algorithms across multiple seeds"""
    
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Running timing analysis for dimension {dim}, constraints {constraints}, T={T}")
    print(f"Testing {len(seeds)} seeds: {seeds}")
    print("=" * 80)
    
    # Store profilers for each seed
    all_seed_profilers = {seed: {} for seed in seeds}
    
    for seed in seeds:
        # Set seed for reproducibility
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        print(f"\n--- Seed {seed} ---")
        
        # Create problem instance (suppress output)
        import sys
        from io import StringIO
        old_stdout = sys.stdout
        sys.stdout = StringIO()
        try:
            problem = StronglyConvexBilevelProblem(
                dim=dim, 
                num_constraints=constraints, 
                noise_std=noise_std, 
                strong_convex=True
            )
        finally:
            sys.stdout = old_stdout
        
        # Generate shared initial point
        x0 = torch.randn(dim, dtype=torch.float64)
        
        # Profile each algorithm
        algorithms = {
            "DSBLO": lambda: profile_dsblo(problem, x0, T),
            "F2CSA": lambda: profile_f2csa(problem, x0, T),
            "SSIGD": lambda: profile_ssigd(problem, x0, T)
        }
        
        for name, profile_func in algorithms.items():
            try:
                profiler = profile_func()
                all_seed_profilers[seed][name] = profiler
                print(f"✅ {name} completed for seed {seed}")
            except Exception as e:
                print(f"❌ {name} failed for seed {seed}: {e}")
                continue
    
    # Aggregate results across seeds
    print("\n" + "=" * 80)
    print("AGGREGATING RESULTS ACROSS SEEDS")
    print("=" * 80)
    
    # Combine all profilers from all seeds
    all_profilers = {}
    for seed, seed_profilers in all_seed_profilers.items():
        for name, profiler in seed_profilers.items():
            if name not in all_profilers:
                all_profilers[name] = []
            all_profilers[name].append(profiler)
    
    # Analyze and save results (averaged across seeds)
    print("\n" + "=" * 80)
    print("TIMING ANALYSIS RESULTS (Averaged across seeds)")
    print("=" * 80)
    
    # Aggregate summaries across seeds - compute proper statistics across seeds
    aggregated_summaries = {}
    for name, profiler_list in all_profilers.items():
        # Get summaries from all seeds
        seed_summaries = [p.get_summary() for p in profiler_list]
        
        # Aggregate across seeds
        aggregated = {}
        if seed_summaries:
            # Get all step names
            all_steps = set()
            for summary in seed_summaries:
                all_steps.update(summary.keys())
            
            for step_name in all_steps:
                # Collect average times from all seeds (for cross-seed statistics)
                seed_averages = []
                seed_totals = []
                seed_mins = []
                seed_maxs = []
                
                for summary in seed_summaries:
                    if step_name in summary:
                        stats = summary[step_name]
                        seed_averages.append(stats['average'])
                        seed_totals.append(stats['total'])
                        seed_mins.append(stats['min'])
                        seed_maxs.append(stats['max'])
                
                if seed_averages:
                    # Compute proper statistics across seeds
                    aggregated[step_name] = {
                        'total': np.mean(seed_totals),  # Average total time across seeds
                        'average': np.mean(seed_averages),  # Average per-iteration time across seeds
                        'min': np.min(seed_mins),  # Minimum across all seeds
                        'max': np.max(seed_maxs),  # Maximum across all seeds
                        'std': np.std(seed_averages)  # Standard deviation of averages across seeds
                    }
        
        aggregated_summaries[name] = aggregated
    
    # Save detailed timings to CSV (first seed only for detailed view)
    detailed_csv = os.path.join(output_dir, f"timing_details_dim{dim}.csv")
    with open(detailed_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        
        # Write header
        if all_profilers:
            first_name = list(all_profilers.keys())[0]
            if all_profilers[first_name]:
                first_profiler = all_profilers[first_name][0]
                if first_profiler.timings:
                    header = list(first_profiler.timings[0].keys())
                    writer.writerow(header)
                    
                    # Write data from first seed
                    for profiler in all_profilers[first_name]:
                        for timing in profiler.timings:
                            row = [timing.get(key, '') for key in header]
                            writer.writerow(row)
    
    print(f"Detailed timings saved to: {detailed_csv}")
    
    # Generate summary (averaged across seeds)
    summary_csv = os.path.join(output_dir, f"timing_summary_dim{dim}.csv")
    with open(summary_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Algorithm', 'Step', 'Total_Time', 'Average_Time', 'Min_Time', 'Max_Time', 'Std_Time'])
        
        for name, summary in aggregated_summaries.items():
            for step_name, stats in summary.items():
                writer.writerow([
                    name, step_name, 
                    f"{stats['total']:.6f}",
                    f"{stats['average']:.6f}",
                    f"{stats['min']:.6f}",
                    f"{stats['max']:.6f}",
                    f"{stats['std']:.6f}"
                ])
    
    print(f"Summary (averaged across {len(seeds)} seeds) saved to: {summary_csv}")
    
    # Print summary to console
    print("\nTIMING SUMMARY (Averaged across seeds):")
    print("-" * 80)
    
    for name, summary in aggregated_summaries.items():
        print(f"\n{name}:")
        
        # Sort by total time (descending)
        sorted_steps = sorted(summary.items(), key=lambda x: x[1]['total'], reverse=True)
        
        for step_name, stats in sorted_steps:
            print(f"  {step_name:25s}: {stats['total']:8.4f}s total, {stats['average']:8.4f}s avg, {stats['std']:8.4f}s std")
    
    # Identify bottlenecks (using aggregated summaries)
    print("\n" + "=" * 80)
    print("BOTTLENECK ANALYSIS")
    print("=" * 80)
    
    all_steps = {}
    for name, summary in aggregated_summaries.items():
        for step_name, stats in summary.items():
            if step_name not in all_steps:
                all_steps[step_name] = []
            all_steps[step_name].append((name, stats['total']))
    
    # Find most expensive steps across all algorithms
    step_totals = {}
    for step_name, algorithm_times in all_steps.items():
        total_time = sum(time for _, time in algorithm_times)
        step_totals[step_name] = total_time
    
    sorted_steps = sorted(step_totals.items(), key=lambda x: x[1], reverse=True)
    
    print("Most expensive steps across all algorithms (averaged across seeds):")
    for step_name, total_time in sorted_steps[:10]:
        print(f"  {step_name:25s}: {total_time:8.4f}s total across all algorithms")
        for alg_name, time in all_steps[step_name]:
            print(f"    - {alg_name}: {time:8.4f}s")
    
    return aggregated_summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Timing analysis for bilevel optimization algorithms')
    parser.add_argument('--dim', type=int, default=1000, help='Problem dimension')
    parser.add_argument('--constraints', type=int, default=10, help='Number of constraints')
    parser.add_argument('--T', type=int, default=1, help='Number of iterations')
    parser.add_argument('--seeds', type=int, nargs='+', default=[1234, 5678, 9012], help='Random seeds (multiple for averaging)')
    parser.add_argument('--noise-std', type=float, default=0.01, help='Noise standard deviation')
    parser.add_argument('--output-dir', type=str, default='timing_analysis_output', help='Output directory')
    
    args = parser.parse_args()
    
    run_timing_analysis(
        dim=args.dim,
        constraints=args.constraints,
        T=args.T,
        seeds=args.seeds,
        noise_std=args.noise_std,
        output_dir=args.output_dir
    )

