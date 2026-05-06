#!/usr/bin/env python3
"""Clipped outer F2CSA driver for the paper's synthetic experiments.

Algorithm 2 repeatedly queries the F2CSA stochastic penalty oracle from
``algorithm1.py`` and applies the clipped update analyzed for Goldstein-style
stationarity in the manuscript.
"""

import torch
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.pyplot as plt
import argparse
import csv
from typing import Dict, Optional, Tuple
from problem import StronglyConvexBilevelProblem
from algorithm1 import F2CSAAlgorithm1Final
import warnings

warnings.filterwarnings('ignore')

class F2CSAAlgorithm2Working:
    """Clipped outer-loop implementation for the F2CSA synthetic experiments.

    This class is the main paper-facing F2CSA driver. It samples the interpolated
    query point ``z_t``, calls the Algorithm 1 penalty oracle, clips the
    direction update, and returns the selected output point and diagnostic
    trajectories.
    """
    
    def __init__(self, problem: StronglyConvexBilevelProblem, device: str = 'cpu', dtype=torch.float64):
        """Attach the problem and create the Algorithm 1 oracle helper.

        Args:
            problem: Synthetic constrained bilevel problem.
            device: Torch device used by the driver and oracle.
            dtype: Floating-point dtype used by the experiment.
        """
        self.problem = problem
        self.device = device
        self.dtype = dtype
        
        # Initialize Algorithm 1 for hypergradient computation
        self.algorithm1 = F2CSAAlgorithm1Final(problem, device=device, dtype=dtype)
        
        # Persistent cache for warm-start
        self.prev_y = None
        
        # Align LL noise handling to per-iteration passed value; no internal state
        self.noise_lower = None
        self.q_zero = torch.zeros_like(self.problem.c_lower, dtype=self.dtype, device=self.device)
        
    def clip_D(self, v: torch.Tensor, D: float) -> torch.Tensor:
        """
        Project a direction vector onto the radius-``D`` Euclidean ball.

        Args:
            v: Direction vector before clipping.
            D: Maximum allowed norm for the returned direction.

        Returns:
            ``v`` unchanged when ``||v|| <= D``; otherwise the rescaled vector
            with norm exactly ``D``.
        """
        v_norm = torch.norm(v)
        if v_norm <= D:
            return v
        else:
            return (D / v_norm) * v
    
    def optimize(self, x0: torch.Tensor, T: int, D: float, eta: float, 
                 delta: float, alpha: float, N_g: int = None, 
                 warm_ll: bool = False,
                 plot_name: str = None, save_warm_name: str = None,
                 log_csv: Optional[str] = None, verbose: bool = False) -> Dict:
        """
        Run the clipped F2CSA outer method used by the synthetic audit.

        Args:
            x0: Initial upper-level point.
            T: Outer iteration budget.
            D: Direction clipping radius.
            eta: Initial outer step size.
            delta: Goldstein-radius parameter used for output grouping.
            alpha: F2CSA penalty and accuracy scale.
            N_g: Nominal hypergradient minibatch size. If omitted, a bounded
                heuristic is selected from ``alpha``.
            warm_ll: Whether to warm-start the penalty solve with the previous
                oracle solution.
            plot_name: Optional path for a diagnostic trajectory plot.
            save_warm_name: Optional path for saving the selected output point.
            log_csv: Optional per-iteration CSV path.
            verbose: Whether to print progress diagnostics.

        Returns:
            Dictionary with the selected output point, final hypergradient,
            upper-level losses, hypergradient norms, histories, and iteration
            count.
        """
        # Set default N_g if not provided
        if N_g is None:
            # Balanced N_g for working implementation
            N_g = max(10, min(100, int(1.0 / (alpha**1.5))))
        
        # Initialize
        x = x0.clone().detach()
        Delta = torch.zeros_like(x)
        
        # Storage for results
        z_history = []
        x_history = []
        g_history = []
        Delta_history = []
        ul_losses = []
        hypergrad_norms = []
        
        # Main optimization loop
        current_eta = eta
        decay_every = max(50, T // 10)
        decay_factor = 0.95
        window = 50
        ul_tol = 1e-3
        hg_tol = 1e-2
        
        # Setup CSV logging if requested
        if log_csv is not None:
            try:
                with open(log_csv, mode='w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(["iter", "ul_loss", "hypergrad_norm", "x_norm", "Delta_norm"])
            except Exception:
                pass  # Silently fail for benchmarking

        for t in range(1, T + 1):
            # Sample s_t ~ Unif[0, 1]
            s_t = torch.rand(1, device=self.device, dtype=self.dtype).item()
            
            # Update x_t and z_t
            x_t = x + Delta
            z_t = x + s_t * Delta
            
            # Compute hypergradient using Algorithm 1 (WORKING version) with warm-start
            # Sample per-iteration lower noise and pass through
            _, nl_iter = self.problem._sample_instance_noise()
            if warm_ll and self.prev_y is not None:
                oracle_result = self.algorithm1.oracle_sample(z_t, alpha, N_g,
                                                             prev_y=self.prev_y, warm_ll=warm_ll,
                                                             noise_lower=nl_iter)
            else:
                oracle_result = self.algorithm1.oracle_sample(z_t, alpha, N_g,
                                                             noise_lower=nl_iter)
            
            # Extract hypergradient from oracle result (returns tuple: grad, y, lambda)
            g_t = oracle_result[0] if isinstance(oracle_result, tuple) else oracle_result
            
            # Normalize first gradient to reference norm for fair comparison
            if t == 1 and hasattr(self, 'reference_grad_norm'):
                current_norm = torch.norm(g_t).item()
                if current_norm > 1e-10:  # Avoid division by zero
                    g_t = g_t * (self.reference_grad_norm / current_norm)

            # Compute upper-level loss at x_t to monitor Algorithm 2 gap (f(x, y*))
            y_star, _, _ = self.problem.solve_lower_level(
                x_t, solver='pgd'
            )
            # Deterministic UL (no upper noise)
            ul_loss_t = self.problem.upper_objective(x_t, y_star).item()
            ul_losses.append(ul_loss_t)

            # Update direction with clipping
            Delta = self.clip_D(Delta - current_eta * g_t, D)
            
            # Decay step size periodically
            if t % decay_every == 0:
                current_eta = max(current_eta * decay_factor, eta * 0.2)
            
            # Early stopping: UL loss and hypergrad norm stabilization
            if len(ul_losses) >= window:
                ul_recent = ul_losses[-window:]
                hg_recent = hypergrad_norms[-window:]
                ul_span = max(ul_recent) - min(ul_recent)
                hg_span = max(hg_recent) - min(hg_recent)
                if ul_span < ul_tol and hg_span < hg_tol:
                    if verbose:
                        print(f"Early stop at iter {t}: UL loss and hypergrad stabilized (spans {ul_span:.3e}, {hg_span:.3e})")
                    T = t
                    break
            
            # Store history
            z_history.append(z_t.clone().detach())
            x_history.append(x_t.clone().detach())
            g_history.append(g_t.clone().detach())
            hypergrad_norms.append(torch.norm(g_t).item())
            Delta_history.append(Delta.clone().detach())

            # CSV logging
            if log_csv is not None:
                try:
                    with open(log_csv, mode='a', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            t,
                            ul_loss_t,
                            float(torch.norm(g_t).item()),
                            float(torch.norm(x_t).item()),
                            float(torch.norm(Delta).item())
                        ])
                except Exception:
                    pass  # Silently fail for benchmarking
            
            # Update x for next iteration
            x = x_t
            
            # Cache lower-level solution for warm-start (if enabled)
            if warm_ll:
                # Get the lower-level solution from the oracle result
                if isinstance(oracle_result, tuple) and len(oracle_result) >= 2:
                    self.prev_y = oracle_result[1].clone().detach()  # y_tilde
                    # Note: lambda_star is no longer cached as it's computed fresh each time
            
            # Print progress (only if verbose)
            if verbose and (t % max(1, T // 20) == 0 or t <= 10):
                g_norm = torch.norm(g_t).item()
                Delta_norm = torch.norm(Delta).item()
                print(f"Iteration {t:4d}/{T}: ||g_t|| = {g_norm:.6f}, ||Δ_t|| = {Delta_norm:.6f}, ul_loss = {ul_loss_t:.6f}")
        
        # Group iterations for Goldstein subdifferential (per spec): K = max(1, total_iters // M)
        total_iters = len(z_history)
        M = max(1, int(delta / D))
        K = max(1, total_iters // M)
        
        # Compute candidate points and their upper-level losses f(x, y*) for all K blocks
        candidates = []
        for k in range(1, K + 1):
            start_idx = (k - 1) * M
            end_idx = min(k * M, len(z_history))
            if start_idx < len(z_history):
                z_group = z_history[start_idx:end_idx]
                x_k = torch.stack(z_group).mean(dim=0)
                y_star_k, _, _ = self.problem.solve_lower_level(
                    x_k, solver='pgd'
                )
                ul_loss_k = self.problem.upper_objective(x_k, y_star_k).item()
                candidates.append((x_k, ul_loss_k))
        
        if candidates:
            # Choose the candidate with the smallest upper-level loss
            x_out, best_ul_loss = min(candidates, key=lambda t: t[1])
        else:
            x_out = x_history[-1] if x_history else x0
        
        # Compute final gradient norm
        final_oracle_result = self.algorithm1.oracle_sample(x_out, alpha, N_g)
        final_g = final_oracle_result[0] if isinstance(final_oracle_result, tuple) else final_oracle_result
        final_g_norm = torch.norm(final_g).item()
        
        # Compute final upper-level loss f(x, y*) as Algorithm 2 gap
        y_star, _, _ = self.problem.solve_lower_level(
            x_out, solver='pgd'
        )
        # Use fixed CRN if available
        if hasattr(self, 'crn_upper'):
            final_ul_loss = self.problem.upper_objective(x_out, y_star, self.crn_upper).item()
        else:
            final_ul_loss = self.problem.upper_objective(x_out, y_star).item()
        
        # Plot hypergradient norm and UL loss over iterations (only if plot_name provided)
        if plot_name is not None:
            try:
                fig, ax1 = plt.subplots(figsize=(10, 6))
                ax1.plot(hypergrad_norms, color='tab:blue', label='||∇F̃||')
                ax1.set_xlabel('Iteration')
                ax1.set_ylabel('Hypergradient norm', color='tab:blue')
                ax1.tick_params(axis='y', labelcolor='tab:blue')
                ax2 = ax1.twinx()
                ax2.plot(ul_losses, color='tab:orange', label='f(x, y*)')
                ax2.set_ylabel('UL loss f(x, y*)', color='tab:orange')
                ax2.tick_params(axis='y', labelcolor='tab:orange')
                plt.title('Algorithm 2: Hypergradient norm and UL loss over iterations')
                fig.tight_layout()
                plt.savefig(plot_name, dpi=200, bbox_inches='tight')
                plt.close(fig)
            except Exception:
                pass  # Silently fail for benchmarking
        
        # Save warm start for next runs (only if save_warm_name provided)
        if save_warm_name is not None:
            try:
                np.save(save_warm_name, x_out.detach().cpu().numpy())
            except Exception:
                pass  # Silently fail for benchmarking
        
        return {
            'x_out': x_out,
            'final_x': x_out,  # Add final_x for compatibility
            'final_gradient': final_g,
            'final_gradient_norm': final_g_norm,
            'final_ul_loss': final_ul_loss,
            'y_star': y_star,
            'x_history': x_history,
            'z_history': z_history,
            'g_history': g_history,
            'Delta_history': Delta_history,
            'hypergrad_norms': hypergrad_norms,
            'ul_losses': ul_losses,
            'converged': final_g_norm < 1e-3,
            'iterations': T
        }

if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='F2CSA Algorithm 2 with warm-start support')
    parser.add_argument('--T', type=int, default=5000, help='Number of iterations')
    parser.add_argument('--D', type=float, default=0.05, help='Clipping parameter')
    parser.add_argument('--eta', type=float, default=0.0001, help='Step size')
    parser.add_argument('--Ng', type=int, default=64, help='Number of gradient samples')
    parser.add_argument('--alpha', type=float, default=0.1, help='Alpha parameter')
    parser.add_argument('--warm-ll', action='store_true', help='Enable lower-level warm-start')
    parser.add_argument('--plot-name', type=str, default=None, help='Plot filename')
    parser.add_argument('--save-warm-name', type=str, default=None, help='Warm start save filename')
    parser.add_argument('--dim', type=int, default=5, help='Problem dimension')
    parser.add_argument('--constraints', type=int, default=3, help='Number of constraints')
    parser.add_argument('--log-csv', type=str, default=None, help='CSV file to log per-iteration metrics')
    parser.add_argument('--seed', type=int, default=1234, help='Random seed')
    
    args = parser.parse_args()
    
    # Set seed
    try:
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
    except Exception:
        pass

    # Initialize problem
    problem = StronglyConvexBilevelProblem(
        dim=args.dim, 
        num_constraints=args.constraints, 
        noise_std=0.1, 
        strong_convex=True
    )
    
    algorithm2 = F2CSAAlgorithm2Working(problem)
    
    # Parameters
    alpha = args.alpha
    delta = alpha**3
    
    # Warm start if available
    # Always initialize fresh x0 to avoid dimension mismatches with saved warm starts
    x0 = torch.randn(args.dim, dtype=torch.float64)
    print("Using fresh random x0 (warm start disabled for dimension safety).")
    
    print(f"Test point x0: {x0}")
    print(f"α = {alpha}")
    print(f"T = {args.T}, D = {args.D}, η = {args.eta}")
    print(f"δ = {delta:.6f}, N_g = {args.Ng}")
    print(f"Warm-LL: {args.warm_ll}")
    print()
    
    # Run Algorithm 2 optimization
    results = algorithm2.optimize(
        x0, args.T, args.D, args.eta, delta, alpha, args.Ng,
        warm_ll=args.warm_ll,
        plot_name=args.plot_name, save_warm_name=args.save_warm_name,
        log_csv=args.log_csv
    )
    
    # Check convergence
    hg_norms = results['hypergrad_norms']
    print(f"Gradient norms history (first 10): {[f'{g:.1f}' for g in hg_norms[:10]]}")
    print(f"Gradient norms history (last 10): {[f'{g:.1f}' for g in hg_norms[-10:]]}")
    
    # Check for stabilization
    if len(hg_norms) >= 10:
        last_10_norms = np.array(hg_norms[-10:])
        std_dev = np.std(last_10_norms)
        mean_norm = np.mean(last_10_norms)
        print(f"Last 10 gradient norms std dev: {std_dev:.4f}")
        print(f"Last 10 gradient norms range: {np.max(last_10_norms) - np.min(last_10_norms):.4f}")
        if std_dev < 2.0 and (np.max(last_10_norms) - np.min(last_10_norms)) < 5.0:
            print("Status: ✅ CONVERGED (based on heuristic)")
        else:
            print("Status: ❌ NOT CONVERGED (based on heuristic)")
    else:
        print("Not enough iterations to check stability.")





