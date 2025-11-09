#!/usr/bin/env python3
"""
Plot scaling analysis results with normal scale and full numbers
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Set plot formatting
plt.rcParams.update({
    'font.size': 40,
    'axes.titlesize': 46,
    'axes.labelsize': 42,
    'legend.fontsize': 38,
    'xtick.labelsize': 40,
    'ytick.labelsize': 40,
})

# Read the CSV file
df = pd.read_csv('scaling_analysis_results.csv')

# Extract data
dimensions = df['Dimension'].values
f2csa_times = df['F2CSA_Time'].values
dsblo_times = df['DSBLO_Time'].values
ssigd_times = df['SSIGD_Time'].values

# Create the plot
plt.figure(figsize=(20, 12))

# Plot each algorithm
plt.plot(dimensions, f2csa_times, label='F2CSA', linewidth=1.6, color='blue')
plt.plot(dimensions, dsblo_times, label='DSBLO', linewidth=1.6, color='green')
plt.plot(dimensions, ssigd_times, label='SSIGD', linewidth=1.6, color='red')

# Formatting
plt.title('Time Cost per Iter to Dimension', fontsize=46)
plt.xlabel('Dimension', fontsize=42)
plt.ylabel('Avg Time per Iter (s)', fontsize=42)
plt.grid(True, alpha=0.3)
plt.legend(fontsize=38)

# Use normal scale (not log)
plt.xscale('linear')
plt.yscale('linear')

# Format y-axis to show full numbers (not scientific notation)
plt.gca().yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x:.2f}'))

# Format x-axis to show full numbers
plt.gca().xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{int(x)}'))

plt.tight_layout()

# Save plot
plt.savefig('scaling_analysis_time_vs_dimension.pdf', dpi=300, bbox_inches='tight')
plt.savefig('scaling_analysis_time_vs_dimension.png', dpi=300, bbox_inches='tight')
plt.close()

print("Saved plots to:")
print("  - scaling_analysis_time_vs_dimension.pdf")
print("  - scaling_analysis_time_vs_dimension.png")

# Print summary
print("\nSummary Statistics:")
print(f"F2CSA: min={f2csa_times.min():.4f}s, max={f2csa_times.max():.4f}s, avg={f2csa_times.mean():.4f}s")
print(f"DSBLO: min={dsblo_times.min():.4f}s, max={dsblo_times.max():.4f}s, avg={dsblo_times.mean():.4f}s")
print(f"SSIGD: min={ssigd_times.min():.4f}s, max={ssigd_times.max():.4f}s, avg={ssigd_times.mean():.4f}s")

