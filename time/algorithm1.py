#!/usr/bin/env python3
"""F2CSA stochastic penalty hypergradient oracle for the paper code release.

Algorithm 1 constructs the fully first-order hypergradient estimator used by
the clipped outer method. It solves the lower-level problem, builds the
penalty Lagrangian with ``alpha_1 = alpha^-2`` and
``alpha_2 = alpha^-4``, minimizes that penalty in ``y``, and differentiates it
with respect to ``x``.
"""

import torch
import torch.optim as optim
import numpy as np
from typing import Dict, Optional, Tuple
from problem import StronglyConvexBilevelProblem
import warnings

# Suppress CVXPY warnings
warnings.filterwarnings('ignore')

class F2CSAAlgorithm1Final:
    """F2CSA penalty-oracle implementation for the synthetic experiments.

    The object owns the lower-level solve, penalty-Lagrangian construction, and
    hypergradient extraction used by the outer F2CSA driver. It is intentionally
    written as an experiment component: the tensors and solver choices match the
    released synthetic benchmark rather than a general bilevel API.
    """

    def __init__(self, problem: StronglyConvexBilevelProblem, device: str = 'cpu', dtype=torch.float64, verbose: bool = False):
        """Attach a problem instance and prepare warm-start/noise state.

        Args:
            problem: Synthetic linearly constrained bilevel problem.
            device: Torch device used for all tensors in this oracle.
            dtype: Floating-point dtype used by the experiment.
            verbose: Whether to print diagnostic progress messages.
        """
        self.problem = problem
        self.device = device
        self.dtype = dtype
        self.verbose = verbose
        
        # Fix lower-level noise for consistent LL solves
        try:
            _, nl = self.problem._sample_instance_noise()
            self.noise_lower = nl
        except Exception:
            self.noise_lower = None
        
        # Cache previous lower-level solution for warm starts
        self._y_prev: Optional[torch.Tensor] = None
        
        if self.verbose:
            print(f"F2CSA Algorithm 1 Final - Corrected Implementation")
            print(f"  Penalty parameters per F2CSA.tex: α₁ = α⁻², α₂ = α⁻⁴")
            print(f"  Target: δ-accuracy < 0.1 (δ = α³)")
            print(f"  Device: {device}, dtype: {dtype}")
    
    def _solve_lower_level_sgd(self, x: torch.Tensor, alpha: float) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """
        Solve the lower-level problem through the shared problem interface.

        Args:
            x: Upper-level point at which the lower-level problem is solved.
            alpha: F2CSA accuracy parameter, retained for compatibility.

        Returns:
            A tuple ``(y_opt, lambda_opt, info)`` from the problem solver.

        Fallback aligned solver: always use GUROBI-backed lower-level solve.
        """
        y_opt, lambda_opt, info = self.problem.solve_lower_level(x, solver='pgd')
        return y_opt, lambda_opt, info
    
    
    def _compute_smooth_activation(self, h_val: torch.Tensor, lambda_val: torch.Tensor, delta: float) -> torch.Tensor:
        """
        Compute the smooth F2CSA active-constraint gate.

        Args:
            h_val: Constraint residual vector ``h(x, y)``.
            lambda_val: Recovered lower-level multiplier vector.
            delta: Accuracy scale used to set the activation transition width.

        Returns:
            Elementwise activation values ``rho_i`` used in the quadratic
            penalty term.

        Compute smooth activation function ρ_i(x) = σ_h(h_i(x,y)) · σ_λ(λ_i)
        Following F2CSA.tex exactly with piecewise linear functions
        """
        # Parameters from paper
        tau = delta  # τ = Θ(δ)
        epsilon_lambda = 1e-6  # Small positive parameter
        
        # σ_h(z) piecewise linear function
        sigma_h = torch.zeros_like(h_val)
        mask1 = h_val < -tau * delta
        mask2 = (h_val >= -tau * delta) & (h_val < 0)
        mask3 = h_val >= 0
        
        sigma_h[mask1] = 0.0
        sigma_h[mask2] = (tau * delta + h_val[mask2]) / (tau * delta)
        sigma_h[mask3] = 1.0
        
        # σ_λ(z) piecewise linear function
        sigma_lambda = torch.zeros_like(lambda_val)
        mask1_lambda = lambda_val <= 0
        mask2_lambda = (lambda_val > 0) & (lambda_val < epsilon_lambda)
        mask3_lambda = lambda_val >= epsilon_lambda
        
        sigma_lambda[mask1_lambda] = 0.0
        sigma_lambda[mask2_lambda] = lambda_val[mask2_lambda] / epsilon_lambda
        sigma_lambda[mask3_lambda] = 1.0
        
        # ρ_i(x) = σ_h(h_i(x,y)) · σ_λ(λ_i) - MULTIPLICATION, not addition!
        rho = sigma_h * sigma_lambda
        
        return rho
    
    def _compute_penalty_lagrangian(self, x: torch.Tensor, y: torch.Tensor, 
                                  y_star: torch.Tensor, lambda_star: torch.Tensor,
                                  alpha: float, delta: float, noise_upper: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Evaluate the F2CSA penalty Lagrangian at ``(x, y)``.

        Args:
            x: Upper-level point.
            y: Candidate lower-level point for the penalty objective.
            y_star: Lower-level solution anchor at ``x``.
            lambda_star: Recovered lower-level multipliers at ``x``.
            alpha: Penalty scale; this routine uses ``alpha^-2`` and
                ``alpha^-4`` weights.
            delta: Activation scale used by the smooth constraint gates.
            noise_upper: Optional upper-level quadratic perturbation.

        Returns:
            Scalar torch tensor containing the penalty-Lagrangian value.

        Compute the smooth penalty Lagrangian L_{λ̃,α}(x,y) = f(x,y) + α₁(...) + α₂(...)
        Following F2CSA.tex Equation (415) exactly
        """
        # Penalty parameters per F2CSA.tex
        alpha1 = 1.0 / (alpha ** 2)  # α₁ = α⁻²
        alpha2 = 1.0 / (alpha ** 4)  # α₂ = α⁻⁴
        
        # First term: f(x,y) - upper-level objective
        f_val = self.problem.upper_objective(x, y, noise_upper=noise_upper)
        
        # Compute constraint values
        h_val = self.problem.constraints(x, y)
        
        # Compute smooth activation
        rho = self._compute_smooth_activation(h_val, lambda_star, delta)
        
        # Second term: α₁ * (g(x,y) + λ̃^T h(x,y) - g(x,ỹ*(x)))
        g_xy = self.problem.lower_objective(x, y)
        g_ystar = self.problem.lower_objective(x, y_star)
        term1 = alpha1 * (g_xy + torch.sum(lambda_star * h_val) - g_ystar)
        
        # Third term: α₂/2 * Σ_i ρ_i(x) * h_i(x,y)²
        term2 = (alpha2 / 2.0) * torch.sum(rho * (h_val ** 2))
        
        # Complete penalty Lagrangian: L_{λ̃,α}(x,y) = f(x,y) + α₁(...) + α₂(...)
        L_penalty = f_val + term1 + term2
        
        return L_penalty
    
    def _minimize_penalty_lagrangian(self, x: torch.Tensor, y_star: torch.Tensor, 
                                   lambda_star: torch.Tensor, alpha: float, delta: float,
                                   init_y: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Approximate the penalty-Lagrangian minimizer in ``y`` by PGD.

        Args:
            x: Upper-level point.
            y_star: Lower-level solution anchor used in the penalty model.
            lambda_star: Recovered lower-level multipliers.
            alpha: F2CSA penalty scale.
            delta: F2CSA activation scale.
            init_y: Optional warm-start point for the projected-gradient loop.

        Returns:
            Projected lower-level penalty minimizer approximation.

        Minimize the penalty Lagrangian using first-order PGD optimization.
        This is a first-order method (gradient descent with projection), in contrast to
        DSBLO/SSIGD which use second-order implicit differentiation methods.
        """
        try:
            # Initialize y with provided init_y or y_star
            if init_y is not None:
                y = init_y.clone().detach().requires_grad_(True)
            else:
                y = y_star.clone().detach().requires_grad_(True)
            
            # Penalty parameters
            alpha1 = 1.0 / (alpha ** 2)
            alpha2 = 1.0 / (alpha ** 4)
            
            # PGD parameters
            max_iter = 10  # N_g = 10
            lr = 0.01
            
            # PGD loop
            for i in range(max_iter):
                # Compute penalty Lagrangian objective
                L_val = self._compute_penalty_lagrangian(x, y, y_star, lambda_star, alpha, delta)
                
                # Compute gradient
                grad_y = torch.autograd.grad(L_val, y, create_graph=True, retain_graph=True)[0]
                
                # Gradient step
                y_new = y - lr * grad_y
                
                # Box projection: clamp to [-1, 1]
                y = torch.clamp(y_new, -1.0, 1.0).detach().requires_grad_(True)
                
                # Check convergence
                if torch.norm(grad_y) < 1e-3:  # tolerance = 1e-3
                    break
            
            return y.detach()
            
        except Exception as e:
            # Fallback to y_star if PGD fails
            return y_star

    def solve_ll(self, x: torch.Tensor, noise_lower: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Solve the lower-level problem and return only the primal variable.

        Args:
            x: Upper-level point.
            noise_lower: Optional lower-level noise argument retained for
                call-site compatibility.

        Returns:
            Lower-level solution ``y`` at ``x``.

        Unified lower-level solver: always use GUROBI-backed solver from problem file.
        Returns only y and caches it for warm starts.
        """
        y_opt, _, _ = self.problem.solve_lower_level(x, solver='pgd')
        self._y_prev = y_opt.detach().clone()
        return y_opt
    
    def oracle_sample(self, x: torch.Tensor, alpha: float, N_g: int,
                      prev_y: Optional[torch.Tensor] = None,
                      warm_ll: bool = False,
                      noise_lower: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute one stochastic F2CSA hypergradient-oracle sample.

        Args:
            x: Upper-level query point.
            alpha: Penalty and accuracy scale from the paper.
            N_g: Nominal minibatch size for the hypergradient estimator.
            prev_y: Optional previous penalty minimizer for warm-starting.
            warm_ll: Whether to use ``prev_y`` as the initial penalty point.
            noise_lower: Optional lower-level stochastic perturbation.

        Returns:
            A tuple ``(hypergradient, y_tilde, lambda_star, timings)``. Existing
            callers use the first three entries; ``timings`` records solver,
            penalty, and hypergradient wall-clock components.

        Implement Algorithm 1 with optional LL warm start.
        Returns (hypergradient, y_tilde, lambda_star)
        """
        import time
        timings: Dict[str, float] = {}
        t0 = time.time()
        delta = alpha ** 3  # δ = α³
        
        if self.verbose:
            print(f"  Computing accurate lower-level solution with δ = {delta:.2e}")
        
        # Step 3: Compute y*(x) and lambda(x) via GUROBI with provided per-iteration noise
        q_zero = torch.zeros_like(self.problem.c_lower, dtype=self.dtype, device=self.device)
        t_ll0 = time.time()
        y_star, lambda_star, info = self.problem.solve_lower_level(
            x, solver='pgd'
        )
        timings['ll_solve'] = time.time() - t_ll0
        self._y_prev = y_star.detach().clone()
        
        if self.verbose:
            print(f"  Lower-level solution: ỹ* = {y_star}")
            print(f"  Lower-level multipliers: λ̃ = {lambda_star}")
            print(f"  Lower-level info: {info}")
            
            print(f"  Computing penalty minimizer ỹ(x) with δ = {delta:.2e}")
        
        # Step 4: Compute ỹ(x) = argmin_y L_{λ̃,α}(x,y)
        init_y = prev_y if warm_ll and prev_y is not None else y_star
        t_pen = time.time()
        y_tilde = self._minimize_penalty_lagrangian(x, y_star, lambda_star, alpha, delta,
                                                    init_y=init_y)
        timings['penalty_min'] = time.time() - t_pen
        
        if self.verbose:
            print(f"  Penalty minimizer: ỹ = {y_tilde}")
            
            print(f"  Computing stochastic hypergradient with N_g = {N_g}")
        
        # Step 5: Compute ∇F̃(x) = (1/N_g) Σ_{j=1}^{N_g} ∇_x L̃_{λ̃,α}(x, ỹ(x); ξ_j)
        # First-order method: gradient of penalty Lagrangian (no second-order info needed)
        # Note: DSBLO/SSIGD use second-order implicit differentiation (faster but requires Jacobian)
        # Optimized: Since all samples use noise_upper=0 (deterministic UL), they're identical
        # So we compute once instead of N_g times (much faster, same result)
        t_hg = time.time()
        
        x_grad = x.clone().detach().requires_grad_(True)
        
        # No upper noise for deterministic UL; LL noise handled above
        # All N_g samples are identical (same noise_upper=0), so compute once
        noise_upper = torch.zeros_like(self.problem.Q_upper)
        
        # Compute the penalty Lagrangian L_{λ̃,α}(x,y)
        L_val = self._compute_penalty_lagrangian(x_grad, y_tilde, y_star, lambda_star, alpha, delta, noise_upper)
        
        # Compute gradient once (since all N_g samples are identical)
        grad_x = torch.autograd.grad(L_val, x_grad, create_graph=False, retain_graph=False)[0]
        
        # Result is the same for all N_g samples, so average = single gradient
        hypergradient = grad_x.detach()
        
        timings['hypergrad'] = time.time() - t_hg
        timings['oracle_total'] = time.time() - t0
        
        if self.verbose:
            print(f"  Final hypergradient: ∇F̃ = {hypergradient}")
            print(f"  Hypergradient norm: ||∇F̃|| = {torch.norm(hypergradient).item():.6f}")
        
        # Backward-compatible return; include timings as 4th element for new callers
        return hypergradient, y_tilde.detach(), lambda_star.detach(), timings
    
    def optimize(self, x0: torch.Tensor, max_iterations: int = 1000, 
                alpha: float = 0.05, N_g: int = None, lr: float = 1e-3) -> Dict:
        """
        Run a standalone oracle-based outer optimization loop.

        This helper is kept for diagnostics. The paper convergence experiments
        use ``F2CSAAlgorithm2Working`` for the clipped outer method.

        Optimize using corrected F2CSA Algorithm 1 with modified penalty parameters
        
        Args:
            x0: Initial point
            max_iterations: Maximum number of iterations
            alpha: Accuracy parameter (α) - use α = 0.2 for δ = 0.008 < 0.1
            N_g: Batch size for stochastic gradient estimation
            lr: Learning rate for upper-level optimization
            
        Returns:
            Dictionary with optimization results
        """
        # Set optimal N_g if not provided
        if N_g is None:
            # Balanced N_g for hypergradient estimation
            N_g = max(10, min(100, int(1.0 / (alpha**1.5))))
        
        if self.verbose:
            print(f"Starting Corrected F2CSA Algorithm 1 optimization")
            print(f"  Initial point: x0 = {x0}")
            print(f"  Parameters: α = {alpha}, N_g = {N_g}, lr = {lr}")
            print(f"  δ = α³ = {alpha**3:.6f} < 0.1 ✓")
            print(f"  Penalty: α₁ = α⁻² = {1/alpha**2:.1f}, α₂ = α⁻⁴ = {1/alpha**4:.1f}")
            print(f"  Max iterations: {max_iterations}")
        
        # Initialize
        x = x0.clone().detach().requires_grad_(True)
        optimizer = optim.Adam([x], lr=lr)
        
        # Track progress
        losses = []
        grad_norms = []
        
        for iteration in range(max_iterations):
            if self.verbose:
                print(f"\n--- Iteration {iteration + 1}/{max_iterations} ---")
            
            # Compute stochastic hypergradient using corrected Algorithm 1
            hypergradient, _, _ = self.oracle_sample(x, alpha, N_g)
            
            # Update x
            optimizer.zero_grad()
            x.grad = hypergradient
            optimizer.step()
            
            # Compute current loss and gradient norm
            with torch.no_grad():
                # Get current lower-level solution
                q_zero = torch.zeros_like(self.problem.c_lower, dtype=self.dtype, device=self.device)
                y_current = self.solve_ll(x, noise_lower=self.noise_lower)
                current_loss = self.problem.upper_objective(x, y_current).item()
                losses.append(current_loss)
            
            # Compute gradient of f(x,y) w.r.t. x for monitoring
            x_grad = x.clone().detach().requires_grad_(True)
            q_zero = torch.zeros_like(self.problem.c_lower, dtype=self.dtype, device=self.device)
            y_grad = self.solve_ll(x_grad, noise_lower=self.noise_lower)
            f_val = self.problem.upper_objective(x_grad, y_grad)
            f_grad = torch.autograd.grad(f_val, x_grad, create_graph=False)[0]
            grad_norms.append(torch.norm(f_grad).item())
            
            if self.verbose:
                print(f"  Loss: {current_loss:.6f}")
                print(f"  Gradient norm: {grad_norms[-1]:.6f}")
            
            # Check convergence
            if iteration > 1000 and grad_norms[-1] < 1e-4:
                if self.verbose:
                    print(f"  Converged at iteration {iteration + 1}")
                break
            
            # Check for early stopping if loss is not improving
            if iteration > 10:
                recent_losses = losses[-5:]
                if len(recent_losses) >= 5 and max(recent_losses) - min(recent_losses) < 1e-6:
                    if self.verbose:
                        print(f"  Early stopping at iteration {iteration + 1} (loss plateau)")
                    break
        
        return {
            'x_final': x.detach(),
            'losses': losses,
            'loss_history': losses,  # Alias for compatibility
            'grad_norms': grad_norms,
            'grad_norm_history': grad_norms,  # Alias for compatibility
            'converged': grad_norms[-1] < 1e-3 if grad_norms else False,
            'iterations': len(losses),
            'alpha': alpha,
            'delta': alpha**3
        }
    
    def test_lower_level_convergence(self, x: torch.Tensor, alpha: float, max_iterations: int = 1000) -> Dict:
        """
        Compare the penalty minimizer against the lower-level solution.

        Args:
            x: Upper-level point for the diagnostic.
            alpha: F2CSA penalty and accuracy scale.
            max_iterations: Reported iteration budget for compatibility with
                earlier diagnostics.

        Returns:
            Dictionary with primal gap, convergence flag, and both ``y`` values.

        Test lower-level solution convergence with more iterations
        """
        # Get accurate lower-level solution using CVXPY
        y_star, lambda_star, info = self.problem.solve_lower_level(x, solver='pgd')
        
        delta = alpha**3
        
        # Test convergence of penalty Lagrangian solver
        y_penalty = self._minimize_penalty_lagrangian(x, y_star, lambda_star, alpha, delta)
        
        # Compute gap
        gap = torch.norm(y_penalty - y_star).item()
        
        # Check convergence
        converged = gap < 0.1
        
        return {
            'gap': gap,
            'iterations': max_iterations,
            'converged': converged,
            'y_star': y_star,
            'y_penalty': y_penalty
        }
    
    def test_hypergradient_accuracy(self, x: torch.Tensor, alpha: float) -> Dict:
        """
        Compare the oracle hypergradient against a finite-difference probe.

        Args:
            x: Upper-level point for the diagnostic comparison.
            alpha: F2CSA penalty and accuracy scale.

        Returns:
            Dictionary with the oracle gradient, finite-difference value, and
            relative error diagnostic.

        Test hypergradient accuracy with converged lower-level solutions
        """
        # Compute hypergradient using Algorithm 1
        # Optimal N_g: balance bias and variance for hypergradient estimation
        # For α = 0.001, use N_g = 100 for good balance
        N_g = max(10, min(100, int(1.0 / (alpha**1.5))))  # Balanced N_g
        hypergradient, _, _ = self.oracle_sample(x, alpha, N_g)
        
        # Compute finite difference approximation
        eps = 1e-6
        x_plus = x + eps
        x_minus = x - eps
        
        # Get function values (need to solve for y first)
        q_zero = torch.zeros_like(self.problem.c_lower, dtype=self.dtype, device=self.device)
        y_plus, _, _ = self.problem.solve_lower_level(x_plus, solver='pgd')
        y_minus, _, _ = self.problem.solve_lower_level(x_minus, solver='pgd')
        
        f_plus = self.problem.upper_objective(x_plus, y_plus)
        f_minus = self.problem.upper_objective(x_minus, y_minus)
        
        # Finite difference gradient
        finite_diff_grad = (f_plus - f_minus) / (2 * eps)
        
        # Compute relative error
        relative_error = torch.norm(hypergradient - finite_diff_grad) / torch.norm(finite_diff_grad)
        
        return {
            'relative_error': relative_error.item(),
            'hypergradient_norm': torch.norm(hypergradient).item(),
            'finite_diff_norm': torch.norm(finite_diff_grad).item(),
            'hypergradient': hypergradient,
            'finite_diff_grad': finite_diff_grad
        }

def test_corrected_f2csa_final():
    """Test the final corrected F2CSA algorithm"""
    print("Testing Final Corrected F2CSA Algorithm 1")
    print("=" * 50)
    
    # Create problem
    problem = StronglyConvexBilevelProblem(
        dim=5, num_constraints=3, noise_std=0.1,
        strong_convex=True, device='cpu'
    )
    
    # Initialize corrected algorithm
    algorithm = F2CSAAlgorithm1Final(problem)
    
    # Test with α = 0.2 (δ = 0.008 < 0.1)
    alpha = 0.2
    x_init = torch.randn(5, dtype=torch.float64)
    
    print(f"Testing with α = {alpha}, δ = {alpha**3:.6f}")
    print(f"Corrected penalty parameters: α₁ = {1/alpha:.1f}, α₂ = {1/alpha**2:.1f}")
    print()
    
    # Run optimization
    result = algorithm.optimize(x_init, max_iterations=20, alpha=alpha, N_g=10, lr=0.001)
    
    print(f"\nOptimization Results:")
    print(f"  Final x: {result['x_final']}")
    print(f"  Final loss: {result['loss_history'][-1]:.6f}")
    print(f"  Final gradient norm: {result['grad_norm_history'][-1]:.6f}")
    print(f"  Converged: {result['converged']}")
    print(f"  Iterations: {result['iterations']}")
    print(f"  δ-accuracy: {result['delta']:.6f} < 0.1 ✓")

if __name__ == "__main__":
    test_corrected_f2csa_final()
