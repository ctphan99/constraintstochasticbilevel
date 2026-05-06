#!/usr/bin/env python3
"""
Run timing analysis across multiple dimensions and create scaling plot
"""

import subprocess
import sys
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import csv
from pathlib import Path

def run_timing_for_dimension(dim, seeds=[1234, 5678, 9012, 3456]):
    """Run timing analysis for a single dimension"""
    print(f"\n{'='*80}")
    print(f"Running timing analysis for dimension {dim}")
    print(f"{'='*80}")
    
    cmd = [
        sys.executable, 
        'timing_analysis.py',
        '--dim', str(dim),
        '--T', '1',
        '--seeds'] + [str(s) for s in seeds] + [
        '--output-dir', 'timing_analysis_output'
    ]
    
    result = subprocess.run(cmd, capture_output=True, text=True)
    
    if result.returncode != 0:
        print(f"ERROR: Failed to run timing analysis for dim={dim}")
        print(result.stderr)
        return None
    
    return result.stdout

def extract_timing_from_csv(csv_file, algorithm_name):
    """Extract iteration_start timing from CSV file"""
    try:
        with open(csv_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row['Algorithm'] == algorithm_name and row['Step'] == 'iteration_start':
                    return float(row['Average_Time'])
    except Exception as e:
        print(f"Error reading {csv_file}: {e}")
    return None

def collect_all_timings(dimensions, seeds=[1234, 5678, 9012, 3456, 7890, 2468, 1357, 8024]):
    """Run timing analysis for all dimensions and collect results"""
    results = {algo: [] for algo in ['F2CSA', 'DSBLO', 'SSIGD']}
    
    for dim in dimensions:
        print(f"\nProcessing dimension {dim}...")
        
        # Run timing analysis
        output = run_timing_for_dimension(dim, seeds)
        if output is None:
            continue
        
        # Extract timing from CSV
        csv_file = f'timing_analysis_output/timing_summary_dim{dim}.csv'
        if os.path.exists(csv_file):
            for algo in ['F2CSA', 'DSBLO', 'SSIGD']:
                timing = extract_timing_from_csv(csv_file, algo)
                if timing is not None:
                    results[algo].append({'dim': dim, 'time': timing})
                    print(f"  {algo}: {timing:.4f}s")
                else:
                    print(f"  WARNING: Could not extract timing for {algo} at dim={dim}")
        else:
            print(f"  WARNING: CSV file not found: {csv_file}")
    
    return results

def create_scaling_plot(results):
    """Create the scaling plot with specified formatting"""
    # Set plot formatting
    plt.rcParams.update({
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'font.size': 40,
        'axes.titlesize': 46,
        'axes.labelsize': 42,
        'legend.fontsize': 38,
        'xtick.labelsize': 40,
        'ytick.labelsize': 40,
    })
    
    # Prepare data
    colors = {'F2CSA': 'blue', 'SSIGD': 'red', 'DSBLO': 'green'}
    
    plt.figure(figsize=(20, 12))
    
    for algo in ['F2CSA', 'SSIGD', 'DSBLO']:
        if algo not in results or len(results[algo]) == 0:
            continue
        
        # Sort by dimension
        data = sorted(results[algo], key=lambda x: x['dim'])
        dimensions = [d['dim'] for d in data]
        timings = [d['time'] for d in data]
        
        plt.plot(dimensions, timings, 
                label=algo, linewidth=1.6, color=colors[algo])
    
    plt.title('Time Cost per Iter to Dimension', fontsize=46)
    plt.xlabel('Dimension', fontsize=42)
    plt.ylabel('Avg Time per Iter (s)', fontsize=42)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=38)
    
    plt.tight_layout()
    
    # Save plot
    output_file = 'timing_analysis_output/scaling_plot_dim100_4000.pdf'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    plt.savefig(output_file.replace('.pdf', '.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\nSaved scaling plot to {output_file}")
    
    # Print summary
    print("\nSummary:")
    for algo in ['F2CSA', 'SSIGD', 'DSBLO']:
        if algo in results and len(results[algo]) > 0:
            data = results[algo]
            times = [d['time'] for d in data]
            print(f"{algo}: min={min(times):.4f}s, max={max(times):.4f}s, avg={np.mean(times):.4f}s")

def main():
    """Run the dimension sweep and write the scaling plot used by the paper."""
    # Define dimensions to test (logarithmic spacing for efficiency)
    dimensions = [
        100, 200, 300, 400, 500,
        600, 700, 800, 900, 1000,
        1250, 1500, 1750, 2000,
        2500, 3000, 3500, 4000
    ]
    
    # Use 8 seeds for better averaging (reduces impact of outlier seeds)
    seeds = [1234, 5678, 9012, 3456, 7890, 2468, 1357, 8024]
    
    print("="*80)
    print("SCALING BENCHMARK: Dimension 100 to 4000")
    print("="*80)
    print(f"Dimensions to test: {len(dimensions)}")
    print(f"Seeds for averaging: {len(seeds)} seeds")
    print(f"Total runs: {len(dimensions)} dimensions × 3 algorithms × {len(seeds)} seeds = {len(dimensions) * 3 * len(seeds)}")
    print("="*80)
    
    # Collect all timings
    results = collect_all_timings(dimensions, seeds)
    
    # Create plot
    create_scaling_plot(results)
    
    # Save results to CSV
    output_csv = 'timing_analysis_output/scaling_results_dim100_4000.csv'
    with open(output_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['Dimension', 'F2CSA', 'DSBLO', 'SSIGD'])
        
        # Get all unique dimensions
        all_dims = set()
        for algo_data in results.values():
            for d in algo_data:
                all_dims.add(d['dim'])
        all_dims = sorted(all_dims)
        
        for dim in all_dims:
            row = [dim]
            for algo in ['F2CSA', 'DSBLO', 'SSIGD']:
                timing = next((d['time'] for d in results[algo] if d['dim'] == dim), None)
                row.append(timing if timing is not None else '')
            writer.writerow(row)
    
    print(f"Saved results to {output_csv}")

if __name__ == '__main__':
    main()

