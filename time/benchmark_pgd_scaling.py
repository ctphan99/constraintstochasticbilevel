#!/usr/bin/env python3
"""
PGD-Only Benchmark: Time per Iteration vs Dimension

Run 3 algorithms (F2CSA Algorithm 2, SSIGD, DSBLO) with T=2 iterations, using PGD solver only,
across dimensions [10, 50, 100, 200, 500, 1000, 1250, 1500, 1750, 2000, 2250, 2500, 2750, 3000, 3250, 3500, 3750, 4000],
with 5 different seeds, and plot average time per iteration vs dimension.
"""

import torch
import numpy as np
import time
import sys
import matplotlib.pyplot as plt
from problem import StronglyConvexBilevelProblem
from algorithm2 import F2CSAAlgorithm2Working
from ssigd import CorrectSSIGD
from dsblo import DSBLOOptII

# Configuration
DIMENSIONS = [500, 1000, 2000, 3000]  # Test 4 dimensions only
SEEDS = [1234, 5678, 9012, 3456, 7890]  # 5 seeds for averaging
T = 2  # 2 iterations per run
NOISE_STD = 0.01

def benchmark_algorithm(algo_name, problem, x0, T):
    """Run single algorithm and return time per iteration"""
    import warnings
    import sys
    from io import StringIO
    
    # Suppress all warnings and output
    warnings.filterwarnings('ignore')
    
    # Capture stdout and stderr to suppress verbose output
    old_stdout = sys.stdout
    old_stderr = sys.stderr
    sys.stdout = StringIO()
    sys.stderr = StringIO()
    
    try:
        start = time.time()
        
        if algo_name == 'F2CSA':
            algo = F2CSAAlgorithm2Working(problem)
            algo.optimize(x0, T=T, D=0.03, eta=1e-5, 
                         delta=0.1**3, alpha=0.1, N_g=10,
                         plot_name=None, save_warm_name=None, verbose=False)
        elif algo_name == 'SSIGD':
            algo = CorrectSSIGD(problem)
            algo.solve(T=T, beta=0.0001, x0=x0, diminishing=True)
        elif algo_name == 'DSBLO':
            algo = DSBLOOptII(problem)
            algo.optimize(x0, T=T, alpha=1.0, sigma=NOISE_STD,
                         grad_clip=5.0, eta_cap=1e-2, verbose=False)
        
        elapsed = time.time() - start
        return elapsed / T  # time per iteration
        
    except Exception as e:
        # Restore stdout/stderr before raising
        sys.stdout = old_stdout
        sys.stderr = old_stderr
        raise e
    finally:
        # Always restore stdout/stderr
        sys.stdout = old_stdout
        sys.stderr = old_stderr

def main():
    import warnings
    import os
    
    # Suppress all warnings globally
    warnings.filterwarnings('ignore')
    os.environ['PYTHONWARNINGS'] = 'ignore'
    
    print("PGD-Only Benchmark: Time per Iteration vs Dimension")
    print("=" * 60)
    print(f"Dimensions: {DIMENSIONS}")
    print(f"Seeds: {SEEDS}")
    print(f"Iterations per run: {T}")
    print(f"Noise std: {NOISE_STD}")
    print()
    
    # Initialize results storage
    results = {algo: {dim: [] for dim in DIMENSIONS} 
               for algo in ['F2CSA', 'SSIGD', 'DSBLO']}
    
    # Main benchmark loop
    for dim in DIMENSIONS:
        print(f"Testing dimension {dim}...")
        
        for seed in SEEDS:
            # Set seeds
            torch.manual_seed(seed)
            np.random.seed(seed)
            
            try:
                # Create problem (always uses PGD now) - suppress output
                from io import StringIO
                old_stdout = sys.stdout
                sys.stdout = StringIO()
                try:
                    problem = StronglyConvexBilevelProblem(
                        dim=dim, num_constraints=min(10, dim), noise_std=NOISE_STD,
                        strong_convex=True
                    )
                finally:
                    sys.stdout = old_stdout
                x0 = torch.randn(dim, dtype=torch.float64) * 0.1  # Smaller initial values
                
                for algo_name in ['F2CSA', 'SSIGD', 'DSBLO']:
                    try:
                        time_per_iter = benchmark_algorithm(algo_name, problem, x0, T)
                        results[algo_name][dim].append(time_per_iter)
                        print(f"  {algo_name}: {time_per_iter:.4f}s per iteration")
                    except Exception as e:
                        print(f"❌ CRITICAL ERROR: {algo_name} failed at dim={dim}, seed={seed}")
                        print(f"Error: {e}")
                        print("Stopping benchmark immediately...")
                        return  # Exit immediately on any error
                        
            except Exception as e:
                print(f"  Problem creation failed for dim={dim}, seed={seed}: {e}")
                # Add large times for all algorithms
                for algo_name in ['F2CSA', 'SSIGD', 'DSBLO']:
                    results[algo_name][dim].append(100.0)
        
        print()
    
    # Compute averages and plot
    print("Computing averages and generating plot...")
    
    avg_results = {algo: [np.mean(results[algo][dim]) 
                          for dim in DIMENSIONS]
                   for algo in ['F2CSA', 'SSIGD', 'DSBLO']}
    
    # Create plot
    plt.figure(figsize=(12, 8))
    
    colors = {'F2CSA': 'blue', 'SSIGD': 'red', 'DSBLO': 'green'}
    markers = {'F2CSA': 'o', 'SSIGD': 's', 'DSBLO': '^'}
    
    for algo in ['F2CSA', 'SSIGD', 'DSBLO']:
        plt.plot(DIMENSIONS, avg_results[algo], 
                 marker=markers[algo], label=algo, linewidth=2,
                 color=colors[algo], markersize=6)
    
    plt.xlabel('Dimension')
    plt.ylabel('Average Time per Iteration (seconds)')
    plt.title('PGD Solver: Time per Iteration vs Dimension')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.yscale('log')
    plt.xscale('log')
    
    # Save plot
    plt.savefig('pgd_benchmark_scaling.pdf', dpi=300, bbox_inches='tight')
    plt.savefig('pgd_benchmark_scaling.png', dpi=300, bbox_inches='tight')
    print("Saved plots to pgd_benchmark_scaling.pdf and pgd_benchmark_scaling.png")
    
    # Print summary results
    print("\nSummary Results (averaged across 5 seeds):")
    print("-" * 50)
    for algo in ['F2CSA', 'SSIGD', 'DSBLO']:
        print(f"{algo}:")
        for i, dim in enumerate(DIMENSIONS):
            avg_time = avg_results[algo][i]
            print(f"  dim={dim:4d}: {avg_time:.4f}s per iteration (avg of 5 seeds)")
        print()
    
    # Save results to CSV
    import csv
    with open('pgd_benchmark_results.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Dimension'] + [f'{algo}_avg_time' for algo in ['F2CSA', 'SSIGD', 'DSBLO']])
        for i, dim in enumerate(DIMENSIONS):
            row = [dim] + [avg_results[algo][i] for algo in ['F2CSA', 'SSIGD', 'DSBLO']]
            writer.writerow(row)
    
    print("Saved detailed results to pgd_benchmark_results.csv")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"❌ FATAL ERROR: {e}")
        print("Benchmark terminated due to critical error.")
        sys.exit(1)
