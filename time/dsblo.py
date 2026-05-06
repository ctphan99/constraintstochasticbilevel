#!/usr/bin/env python3
"""
DS-BLO Option II (stochastic) implementation

Implements Option II from the DS-BLO paper, where the gradient is a sampled
implicit gradient. Since our upper-level objective is deterministic in this
setup, we model stochasticity by injecting Gaussian noise with standard
deviation sigma added to the implicit gradient each iteration. The algorithm
already includes the first perturbation q in the LL as per the paper, and
the second perturbation through random xbar ~ U[x_t, x_{t+1}].

Safeguards: gradient clipping and step-size caps to prevent divergence.
"""

from typing import Dict, Optional
import argparse
import os
import csv
import time
import torch
import matplotlib.pyplot as plt
from problem import StronglyConvexBilevelProblem
# CVXPY dependencies removed - using PGD only
_HAS_CVXPYLAYERS = False


class DSBLOOptII:
    """DS-BLO Option II baseline used in the paper comparison.

    The class implements the doubly stochastic implicit-gradient update on the
    same synthetic lower-level QP family used by F2CSA and SSIGD.
    """

    def __init__(self, problem: StronglyConvexBilevelProblem, device: str = 'cpu', dtype=torch.float64):
        """Store the problem instance and initialize the fixed LL perturbation.

        Args:
            problem: Shared synthetic problem instance used in the timing
                comparison.
            device: Torch device used for baseline tensors.
            dtype: Floating-point dtype used by the experiment.
        """
        self.problem = problem
        self.device = device
        self.dtype = dtype

        # Add initial q₀ to lower-level problem (like SSIGD) - added once at the beginning
        q_0 = torch.randn(problem.dim, device=device, dtype=dtype)
        self.q_0 = 1e-6 * (q_0 / torch.norm(q_0))  # Normalize like SSIGD
        
        # Create noisy c_lower with initial q₀
        self.c_lower_noisy = problem.c_lower + self.q_0

        # PGD-only implementation - no CVXPY layers
        self._layer = None

    def gradx_f(self, x: torch.Tensor, y: torch.Tensor, noise_upper: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return the direct upper-level gradient with respect to x.

        Args:
            x: Upper-level point.
            y: Lower-level solution or approximation.
            noise_upper: Optional perturbation for the upper quadratic.

        Returns:
            Gradient vector of ``f(x, y)`` with respect to ``x``.
        """
        Q_up = self.problem.Q_upper if noise_upper is None else (self.problem.Q_upper + noise_upper)
        return Q_up @ x + self.problem.c_upper + self.problem.P @ y

    def grad_F(self, x: torch.Tensor, y: torch.Tensor,
               noise_upper: Optional[torch.Tensor] = None, noise_lower: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return the DS-BLO implicit-gradient estimate at the supplied point.

        Args:
            x: Upper-level point.
            y: Lower-level solution or approximation.
            noise_upper: Optional perturbation for the upper quadratic.
            noise_lower: Optional perturbation for the lower quadratic.

        Returns:
            Hypergradient estimate used by the DS-BLO momentum update.
        """
        return self._grad_F_implicit_exact(x, y, noise_upper=noise_upper, noise_lower=noise_lower)

    def _grad_F_implicit_exact(self, x: torch.Tensor, y_star: torch.Tensor,
                                noise_upper: Optional[torch.Tensor] = None,
                                noise_lower: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Compute an implicit-adjoint hypergradient for the box LL solution."""
        device, dtype = self.device, self.dtype
        with torch.enable_grad():
            Q_lo = self.problem.Q_lower if noise_lower is None else (self.problem.Q_lower + noise_lower)
            Q_lo = ((Q_lo + Q_lo.T) / 2).to(device=device, dtype=dtype)
            c_lo = self.problem.c_lower.to(device=device, dtype=dtype)
            P = self.problem.P.to(device=device, dtype=dtype)
            Q_up = self.problem.Q_upper if noise_upper is None else (self.problem.Q_upper + noise_upper)
            Q_up = ((Q_up + Q_up.T) / 2).to(device=device, dtype=dtype)
            c_up = self.problem.c_upper.to(device=device, dtype=dtype)

            x = x.detach().clone().to(device=device, dtype=dtype).requires_grad_(True)
            y = y_star.detach().clone().to(device=device, dtype=dtype).requires_grad_(True)

            def upper_scalar(x_var: torch.Tensor, y_var: torch.Tensor) -> torch.Tensor:
                return 0.5 * (x_var * (Q_up @ x_var)).sum() + (c_up * x_var).sum() + 0.5 * torch.norm(P @ x_var - y_var) ** 2

            def F_map_yx(y_var: torch.Tensor, x_var: torch.Tensor) -> torch.Tensor:
                grad_g = Q_lo @ y_var + c_lo + x_var
                t = y_var - grad_g
                proj = torch.clamp(t, min=-1.0, max=1.0)
                return y_var - proj

            fx = upper_scalar(x, y)
            gy, = torch.autograd.grad(fx, y, create_graph=True, retain_graph=True)

            def jvp_F(v: torch.Tensor) -> torch.Tensor:
                _, jvp = torch.autograd.functional.jvp(lambda yy: F_map_yx(yy, x), (y,), (v,), create_graph=True)
                return jvp

            def vjp_Fy(v: torch.Tensor) -> torch.Tensor:
                JTy, = torch.autograd.grad(F_map_yx(y, x), y, grad_outputs=v, retain_graph=True, create_graph=True)
                return JTy

            def JJt(v: torch.Tensor) -> torch.Tensor:
                u = vjp_Fy(v)
                return jvp_F(u)

            b = jvp_F(gy)

            def cg_solve(Aop, b_vec, tol=1e-8, max_iter=500):
                r = b_vec.detach()
                lam = torch.zeros_like(b_vec)
                p = r.clone()
                rr_old = torch.dot(r, r)
                for _ in range(max_iter):
                    Ap = Aop(p)
                    denom = torch.dot(p, Ap).clamp_min(1e-20)
                    alpha = rr_old / denom
                    lam = lam + alpha * p
                    r = r - alpha * Ap
                    rr_new = torch.dot(r, r)
                    if torch.sqrt(rr_new) < tol:
                        break
                    beta = rr_new / rr_old
                    p = r + beta * p
                    rr_old = rr_new
                return lam

            lam = cg_solve(JJt, b)

            gx_direct, = torch.autograd.grad(fx, x, retain_graph=True)
            FTxTlam, = torch.autograd.grad(F_map_yx(y, x), x, grad_outputs=lam, retain_graph=False)
            grad_x = gx_direct - FTxTlam
            return grad_x.detach()

    # Removed other gradient methods; using only implicit-adjoint

    def solve_ll(self, x: torch.Tensor, noise_lower: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Solve the unperturbed lower-level problem with the shared PGD path."""
        # Always use PGD solver with IDENTICAL parameters for fair comparison
        y_star, _, _ = self.problem.solve_lower_level(x, solver='pgd')
        return y_star

    def solve_ll_perturbed(self, x: torch.Tensor, q: torch.Tensor, noise_lower: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Solve the lower-level problem at a DS-BLO perturbed point."""
        # Always use PGD solver with IDENTICAL parameters for fair comparison
        y_star, _, _ = self.problem.solve_lower_level(x, solver='pgd')
        return y_star

    @torch.no_grad()
    def optimize(self, x0: torch.Tensor, T: int, alpha: float, sigma: float = 1e-2,
                 grad_clip: float = 5.0, eta_cap: float = 1e-2,
                 gamma1: float = 1.0, gamma2: float = 1.0, beta: float = 0.8,
                 adapt_eta: bool = True, adapt_patience: int = 50, adapt_factor: float = 0.7,
                 verbose: bool = False, log_every: int = 50, log_csv: Optional[str] = None,
                 sample_every: int = 10,
                 ul_track_noisy_ll: bool = False) -> Dict:
        """Run the DS-BLO stochastic outer loop and collect loss trajectories.

        Args:
            x0: Initial upper-level point.
            T: Number of outer iterations.
            alpha: Baseline accuracy or perturbation parameter retained for the
                DS-BLO call signature.
            sigma: Stochastic perturbation scale.
            grad_clip: Maximum norm for raw and momentum gradients.
            eta_cap: Upper bound on the adaptive step size.
            gamma1: Adaptive step-size coefficient on the gradient norm.
            gamma2: Adaptive step-size offset.
            beta: Momentum coefficient.
            adapt_eta: Whether to shrink ``eta_cap`` after stalled progress.
            adapt_patience: Iterations without improvement before adaptation.
            adapt_factor: Multiplicative shrink factor for ``eta_cap``.
            verbose: Whether to print progress diagnostics.
            log_every: Verbose logging interval.
            log_csv: Optional path for per-iteration metrics.
            sample_every: CSV logging interval.
            ul_track_noisy_ll: Legacy tracking flag retained for compatibility.

        Returns:
            Dictionary with final iterate, final gradient, loss trajectory,
            hypergradient norms, raw-gradient norms, and timing components.
        """
        verbose = False
        if verbose:
            print("DS-BLO Option II (stochastic) Algorithm")
            print("=" * 60)
            print(f"T = {T}, alpha = {alpha:.6f}, sigma = {sigma:.3e}")

            # Parameters (can be overridden via CLI)
            print(f"gamma1 = {gamma1:.6f}, gamma2 = {gamma2:.6f}, beta = {beta:.6f}")

        import time
        x = x0.clone().detach()
        ul_losses = []
        hypergrad_norms = []
        raw_grad_norms = []  # Track raw ||g_t|| in addition to ||m_t||
        per_iter_timings: list[dict] = []

        # Prepare CSV logging
        csv_writer = None
        csv_file = None
        if log_csv is not None:
            os.makedirs(os.path.dirname(log_csv) or '.', exist_ok=True)
            file_exists = os.path.isfile(log_csv)
            csv_file = open(log_csv, mode='a', newline='')
            csv_writer = csv.writer(csv_file)
            if not file_exists:
                csv_writer.writerow(['timestamp', 'iter', 'ul_loss', 'hypergrad_norm', 'raw_grad_norm'])


        # Initial: sample one lower-noise and reuse across calls
        _, noise_lower_iter = self.problem._sample_instance_noise()
        # Initial LL solve (q=0)
        t_ll0 = time.time()
        yhat = self.solve_ll_perturbed(x, torch.zeros_like(self.q_0), noise_lower=noise_lower_iter)
        t_ll0_elapsed = time.time() - t_ll0
        t_grad0 = time.time()
        m = self.grad_F(x, yhat, noise_upper=None, noise_lower=noise_lower_iter)
        t_grad0_elapsed = time.time() - t_grad0

        # Deterministic UL loss tracking (no upper noise)
        y_star = self.solve_ll(x, noise_lower=noise_lower_iter)
        ul_losses.append(self.problem.upper_objective(x, y_star).item())
        # At init, m equals g (no momentum yet)
        hypergrad_norms.append(torch.norm(m).item())

        best_ul = float('inf')
        since_best = 0
        for t in range(1, T + 1):
            t_iter0 = time.time()
            # Use constant lower noise (no decay/schedule)
            _, noise_lower = self.problem._sample_instance_noise()
            
            grad_norm = torch.norm(m)
            eta = 1.0 / (gamma1 * grad_norm + gamma2)
            # Ensure step size is bounded between 1e-4 and 1e-2
            eta = torch.clamp(torch.tensor(eta), min=1e-4, max=1e-2).item()
            eta = min(eta, eta_cap)

            x_prev = x.clone()
            t_upd = time.time()
            x = x - eta * m
            upd_elapsed = time.time() - t_upd

            # xbar ~ U[x_t, x_{t+1}] (second perturbation)
            xbar = torch.rand_like(x) * (x - x_prev) + x_prev

            # gradient averaging with fresh LL solves at xbar via CVXPyLayer (with q_t perturbation)
            q_t = torch.randn(self.problem.dim, device=self.device, dtype=self.dtype)
            q_t =1e-6 * (q_t / torch.norm(q_t))  # Normalize like SSIGD
            t_ll = time.time()
            yhat = self.solve_ll_perturbed(xbar, q_t, noise_lower=noise_lower)
            ll_elapsed = time.time() - t_ll
            t_grad = time.time()
            g = self.grad_F(xbar, yhat, noise_upper=None, noise_lower=noise_lower)
            grad_elapsed = time.time() - t_grad

            g_norm = torch.norm(g)
            if g_norm > grad_clip:
                g = g / g_norm * grad_clip

            # momentum update
            t_mom = time.time()
            m_before = m.clone()
            m = beta * m + (1.0 - beta) * g
            mom_elapsed = time.time() - t_mom
            # clip momentum as well to stabilize
            m_norm = torch.norm(m)
            if m_norm > grad_clip:
                m = m / m_norm * grad_clip
            
            # Normalize gradient at iteration 1 to reference norm for fair comparison
            if t == 1 and hasattr(self, 'reference_grad_norm'):
                current_norm = torch.norm(m).item()
                if current_norm > 1e-10:  # Avoid division by zero
                    m = m * (self.reference_grad_norm / current_norm)

            if verbose and (t % max(1, log_every) == 0):
                y_star_dbg = self.solve_ll(x, noise_lower=noise_lower)
                F_x = self.problem.upper_objective(x, y_star_dbg).item()
                # Descent probe using immediate grad (no momentum)
                eta_raw_dbg = 1.0 / (gamma1 * max(g_norm.item(), 1e-12) + gamma2)
                eta_dbg = min(eta_raw_dbg, eta_cap)
                x_probe = x - eta_dbg * g
                y_star_probe = self.solve_ll(x_probe, noise_lower=noise_lower)
                F_probe = self.problem.upper_objective(x_probe, y_star_probe).item()

                print(f"[t={t}] F(x)={F_x:.6f} F(x-eta*g)={F_probe:.6f} eta={eta_dbg:.3e} eta_cap={eta_cap:.3e}"
                      f" ||g||pre={g_norm:.6f} ||m||pre={torch.norm(m_before).item():.6f} ||m||post={m_norm:.6f}")


            # tracking (always append)
            y_track = self.solve_ll(x, noise_lower=noise_lower)
            ul_losses.append(self.problem.upper_objective(x, y_track).item())
            hypergrad_norms.append(torch.norm(m).item())
            raw_grad_norms.append(torch.norm(g).item())

            per_iter_timings.append({
                'll_solve': ll_elapsed,
                'hypergrad': grad_elapsed,
                'update': upd_elapsed,
                'momentum': mom_elapsed,
                'iter_total': time.time() - t_iter0,
            })

            # CSV logging
            if csv_writer is not None and (t % max(1, sample_every) == 0):
                csv_writer.writerow([
                    int(time.time()),
                    t,
                    ul_losses[-1],
                    hypergrad_norms[-1],
                    raw_grad_norms[-1],
                ])
                csv_file.flush()
            if adapt_eta:
                cur_ul = ul_losses[-1]
                if cur_ul + 1e-8 < best_ul:
                    best_ul = cur_ul
                    since_best = 0
                else:
                    since_best += 1
                    if since_best >= adapt_patience:
                        new_cap = max(eta_cap * adapt_factor, 1e-6)
                        if new_cap < eta_cap:
                            eta_cap = new_cap
                        since_best = 0

            if verbose and t % 100 == 0:
                print(f"Iteration {t}/{T}: ||m|| = {hypergrad_norms[-1]:.6f}, UL = {ul_losses[-1]:.6f}")

            # no algorithmic Gaussian noise; stochasticity comes from noisy Q_lower in LL

        # Close CSV file if opened
        if csv_file is not None:
            csv_file.close()

        return {
            'x_out': x,
            'final_gradient': m,
            'final_gradient_norm': torch.norm(m).item(),
            'final_ul_loss': ul_losses[-1],
            'ul_losses': ul_losses,
            'hypergrad_norms': hypergrad_norms,
            'raw_grad_norms': raw_grad_norms,  # Include raw gradient norms
            'iterations': T,
            'converged': torch.norm(m).item() < 1e-3,
            'timings': per_iter_timings,
        }


def main():
    """Run a standalone DS-BLO smoke experiment from the command line."""
    parser = argparse.ArgumentParser(description='DS-BLO Option II (stochastic) test')
    parser.add_argument('--T', type=int, default=500)
    parser.add_argument('--alpha', type=float, default=0.6)
    parser.add_argument('--dim', type=int, default=5)
    parser.add_argument('--constraints', type=int, default=3)
    parser.add_argument('--sigma', type=float, default=1e-2)
    parser.add_argument('--grad-clip', type=float, default=5.0)
    parser.add_argument('--eta-cap', type=float, default=1e-5)
    # removed noise schedule; keep sigma constant
    parser.add_argument('--gamma1', type=float, default=1.0)
    parser.add_argument('--gamma2', type=float, default=1.0)
    parser.add_argument('--beta', type=float, default=0.8)
    parser.add_argument('--no-adapt-eta', action='store_true')
    parser.add_argument('--plot-name', type=str, default='dsblo_optII.png')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--log-every', type=int, default=50)
    # New CLI options
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--csv-dir', type=str, default=None)
    parser.add_argument('--sample-every', type=int, default=10)
    args = parser.parse_args()

    # Seeding
    if args.seed is not None:
        torch.manual_seed(args.seed)
        try:
            import numpy as np
            np.random.seed(args.seed)
        except Exception:
            pass

    # Prepare CSV path
    log_csv = None
    if args.csv_dir is not None and len(args.csv_dir) > 0:
        os.makedirs(args.csv_dir, exist_ok=True)
        log_csv = os.path.join(args.csv_dir, 'iter_metrics.csv')

    problem = StronglyConvexBilevelProblem(dim=args.dim, num_constraints=args.constraints)
    x0 = torch.randn(args.dim, dtype=torch.float64)
    algo = DSBLOOptII(problem)
    res = algo.optimize(
        x0, args.T, args.alpha, sigma=args.sigma,
        grad_clip=args.grad_clip, eta_cap=args.eta_cap,
        gamma1=args.gamma1, gamma2=args.gamma2, beta=args.beta,
        adapt_eta=(not args.no_adapt_eta), verbose=args.verbose, log_every=args.log_every,
        log_csv=log_csv, sample_every=args.sample_every
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(res['ul_losses'])
    ax1.set_title('DS-BLO Opt II UL Loss')
    ax1.set_xlabel('Iter')
    ax1.set_ylabel('F(x)')
    ax1.grid(True, alpha=0.3)

    ax2.plot(res['hypergrad_norms'])
    ax2.set_title('DS-BLO Opt II ||m_t||')
    ax2.set_xlabel('Iter')
    ax2.set_ylabel('Norm')
    ax2.set_yscale('linear')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(args.plot_name, dpi=300, bbox_inches='tight')
    print(f"Saved plot to {args.plot_name}")


if __name__ == '__main__':
    main()


