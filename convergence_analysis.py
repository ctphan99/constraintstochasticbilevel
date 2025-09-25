#!/usr/bin/env python3
import torch
import numpy as np
import matplotlib.pyplot as plt
import os
import argparse
from typing import Optional

from problem import StronglyConvexBilevelProblem
from ssigd_stable_final import CorrectSSIGD
from dsblo_optII import DSBLOOptII
from f2csa_algorithm2_working import F2CSAAlgorithm2Working

def run_compare(
    dim: int = 50,
    constraints: int = 10,
    T: int = 10000,
    seed: int = 1234,
    noise_std: float = 0.01,
    out_dir: str = 'logs/three_algo_compare_pdf_big',
    f2csa_alpha: float = 0.1,
    f2csa_D: float = 0.03,
    f2csa_eta: float = 1e-5,
    f2csa_Ng: int = 64,
):
    os.makedirs(out_dir, exist_ok=True)

    # Make plot fonts and sizes bigger
    plt.rcParams.update({
        'font.size': 40,
        'axes.titlesize': 46,
        'axes.labelsize': 42,
        'legend.fontsize': 38,
        'xtick.labelsize': 40,
        'ytick.labelsize': 40,
    })
    # Shared seed for exact same x0
    torch.manual_seed(seed)
    try:
        import random
        random.seed(seed)
        np.random.seed(seed)
    except Exception:
        pass

    # Shared problem and x0
    problem = StronglyConvexBilevelProblem(dim=dim, num_constraints=constraints, noise_std=noise_std, strong_convex=True)
    x0 = torch.randn(dim, dtype=torch.float64)

    # Shared initial UL (deterministic y*)
    y0_star, _, _ = problem.solve_lower_level(x0, solver='gurobi')
    init_ul = problem.upper_objective(x0, y0_star).item()
    print(f"Shared initial UL (deterministic y*): {init_ul:.6f}")

    # SSIGD (implicit-adjoint)
    ssigd = CorrectSSIGD(problem)
    x_s, ssigd_ll, ssigd_gn = ssigd.solve(
        T=T, beta=0.0001, x0=x0, diminishing=True, mu_F=None,
        log_csv=os.path.join(out_dir, 'ssigd_iter_metrics.csv'), sample_every=50, mu_scale=40.0,
        oscillation_detection=False, auto_switch=False,
    )

    # DSBLO (implicit-adjoint), no noise decay
    dsblo = DSBLOOptII(problem)
    res_d = dsblo.optimize(
        x0=x0, T=T, alpha=1.0, sigma=noise_std,
        grad_clip=5.0, eta_cap=1e-2, gamma1=0.01, gamma2=1.0, beta=0.8,
        adapt_eta=True, verbose=False, log_every=200,
        log_csv=os.path.join(out_dir, 'dsblo_iter_metrics.csv'), sample_every=50,
    )
    dsblo_ll = res_d['ul_losses']

    # F2CSA Algorithm 2 Working (aligned GUROBI LL + deterministic UL)
    algo2 = F2CSAAlgorithm2Working(problem)
    res_f = algo2.optimize(
        x0=x0, T=T, D=f2csa_D, eta=f2csa_eta, delta=(f2csa_alpha ** 3), alpha=f2csa_alpha, N_g=f2csa_Ng,
        warm_ll=False,
        log_csv=os.path.join(out_dir, 'f2csa2_iter_metrics.csv')
    )
    f2csa_ll = res_f['ul_losses']

    # Align lengths (in case of slight differences)
    n = min(len(ssigd_ll), len(dsblo_ll), len(f2csa_ll))
    ssigd_ll = ssigd_ll[:n]
    dsblo_ll = dsblo_ll[:n]
    f2csa_ll = f2csa_ll[:n]

    # Plot all three with same UL metric (bigger figure)
    plt.figure(figsize=(20, 12))
    plt.plot(range(n), ssigd_ll, label='SSIGD', linewidth=1.6, color='red')
    plt.plot(range(n), dsblo_ll, label='DSBLO', linewidth=1.6, color='green')
    plt.plot(range(n), f2csa_ll, label='F2CSA', linewidth=1.6, color='blue')
    plt.axhline(init_ul, color='gray', linestyle='--', linewidth=1, label='Initial UL')
    plt.title('Loss vs Iteration')
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.grid(True, alpha=0.3)
    plt.legend()
    # Unique PDF filename (do not overwrite)
    base_name = f'compare3_dim{dim}_cons{constraints}_seed{seed}.pdf'
    out_plot = os.path.join(out_dir, base_name)
    if os.path.exists(out_plot):
        idx = 2
        while True:
            candidate = os.path.join(out_dir, f'compare3_dim{dim}_cons{constraints}_seed{seed}_v{idx}.pdf')
            if not os.path.exists(candidate):
                out_plot = candidate
                break
            idx += 1
    plt.tight_layout()
    plt.savefig(out_plot, dpi=300, bbox_inches='tight')
    print(f'Saved plot to {out_plot}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Compare SSIGD, DSBLO, and F2CSA Algorithm 2 (Working)')
    parser.add_argument('--dim', type=int, default=50)
    parser.add_argument('--constraints', type=int, default=10)
    parser.add_argument('--T', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--noise-std', type=float, default=0.01)
    parser.add_argument('--out-dir', type=str, default='logs/three_algo_compare_pdf_big')
    # F2CSA parameters
    parser.add_argument('--f2csa-alpha', type=float, default=0.1)
    parser.add_argument('--f2csa-D', type=float, default=0.03)
    parser.add_argument('--f2csa-eta', type=float, default=1e-5)
    parser.add_argument('--f2csa-Ng', type=int, default=64)
    args = parser.parse_args()

    run_compare(
        dim=args.dim,
        constraints=args.constraints,
        T=args.T,
        seed=args.seed,
        noise_std=args.noise_std,
        out_dir=args.out_dir,
        f2csa_alpha=args.f2csa_alpha,
        f2csa_D=args.f2csa_D,
        f2csa_eta=args.f2csa_eta,
        f2csa_Ng=args.f2csa_Ng,
    )


