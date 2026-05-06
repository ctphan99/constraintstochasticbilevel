#!/usr/bin/env python3
"""Synthetic linearly constrained bilevel problem used by the paper code release.

The benchmark instantiates the lower-level linear-constraint class with box
constraints ``-1 <= y <= 1`` and strongly convex quadratic objectives. This
specialization supports the F2CSA, SSIGD, and DS-BLO convergence and timing
experiments without changing the algorithms' shared problem interface.
"""

import torch
import numpy as np
from typing import Tuple, Dict, Optional
import warnings

# Defer CVXPY imports to avoid loading _cvxcore unless actually needed
_HAS_CVXPY = False
def _ensure_cvxpy():
    """Lazily detect whether CVXPY is importable for small-dimension solves."""
    global _HAS_CVXPY
    if not _HAS_CVXPY:
        try:
            import cvxpy as cp  # type: ignore
            _HAS_CVXPY = True
        except Exception:
            _HAS_CVXPY = False
    return _HAS_CVXPY

class StronglyConvexBilevelProblem:
    """Synthetic strongly convex bilevel problem with linear box constraints.

    The lower-level feasible region is ``[-1, 1]^dim`` represented as
    ``[y - 1, -y - 1] <= 0``. The object provides the shared objective,
    constraint, gradient, and lower-level solve interface used by F2CSA, SSIGD,
    and DS-BLO.
    """

    def __init__(self, dim: int = 10, num_constraints: int = 5, noise_std: float = 0.01, 
                 strong_convex: bool = True, device: str = 'cpu'):
        """
        Initialize the synthetic bilevel problem.
        
        Args:
            dim: Upper- and lower-level dimension.
            num_constraints: Legacy compatibility argument. The active
                benchmark overwrites this to ``2 * dim`` because the feasible
                region is a box.
            noise_std: Standard deviation for stochastic matrix perturbations.
            strong_convex: Whether to shift generated quadratic matrices to be
                positive definite.
            device: Torch device for generated tensors.
        """
        self.dim = dim
        self.num_constraints = num_constraints
        self.noise_std = noise_std
        self.strong_convex = strong_convex
        self.device = device
        self.dtype = torch.float64
        
        # Generate natural problem parameters
        self._generate_problem_parameters()
        
        # Initialize cached CvxpyLayer for fast solving
        self._cvxpy_layer = None
        self._last_noise_lower = None
        self._last_L_lower = None
        
    def _generate_problem_parameters(self):
        """Generate quadratic objectives and the box-constraint metadata."""
        
        # Upper-level objective: f(x,y) = 0.5 * x^T Q_upper x + c_upper^T x + 0.5 * y^T P y + x^T P y
        param_scale = 1.0
        self.Q_upper = torch.randn(self.dim, self.dim, device=self.device, dtype=self.dtype) * param_scale
        self.Q_upper = self.Q_upper @ self.Q_upper.T  # Make positive definite
        
        if self.strong_convex:
            # Ensure strong convexity
            eigenvals = torch.linalg.eigvals(self.Q_upper).real
            min_eigenval = eigenvals.min()
            if min_eigenval <= 0:
                self.Q_upper += (1.0 - min_eigenval) * torch.eye(self.dim, device=self.device, dtype=self.dtype)
        
        self.c_upper = torch.randn(self.dim, device=self.device, dtype=self.dtype) * param_scale
        self.P = torch.randn(self.dim, self.dim, device=self.device, dtype=self.dtype) * param_scale
        self.x_target = torch.randn(self.dim, device=self.device, dtype=self.dtype) * 0.1
        
        # Lower-level objective: g(x,y) = 0.5 * y^T Q_lower y + c_lower^T y
        self.Q_lower = torch.randn(self.dim, self.dim, device=self.device, dtype=self.dtype) * param_scale
        self.Q_lower = self.Q_lower @ self.Q_lower.T  # Make positive definite
        
        if self.strong_convex:
            # Ensure strong convexity
            eigenvals = torch.linalg.eigvals(self.Q_lower).real
            min_eigenval = eigenvals.min()
            if min_eigenval <= 0:
                self.Q_lower += (1.0 - min_eigenval) * torch.eye(self.dim, device=self.device, dtype=self.dtype)
        
        self.c_lower = torch.randn(self.dim, device=self.device, dtype=self.dtype) * param_scale
        
        # The released synthetic family uses box constraints, so the effective
        # LL inequality count is fixed at 2 * dim regardless of the legacy
        # num_constraints argument threaded through older scripts.
        self.num_constraints = 2 * self.dim
        
        # Print problem information
        print(f"Natural Bilevel Problem (dim={self.dim}, constraints={self.num_constraints})")
        
        # Check box constraint feasibility at origin
        x0 = torch.zeros(self.dim, device=self.device, dtype=self.dtype)
        y0 = torch.zeros(self.dim, device=self.device, dtype=self.dtype)
        h0 = self.constraints(x0, y0)
        max_violation = torch.max(torch.clamp(h0, min=0)).item()
        print(f"Constraint violations at origin: {max_violation:.6f}")
        print("Origin is feasible - constraints may not be active" if max_violation <= 1e-6 else "Natural constraint violations present - F2CSA penalty mechanism will engage")

        # Verify strong convexity
        upper_eigenvals = torch.linalg.eigvals(self.Q_upper).real
        lower_eigenvals = torch.linalg.eigvals(self.Q_lower).real

        print(f"Upper level strong convexity: lambda_min={upper_eigenvals.min():.3f}, lambda_max={upper_eigenvals.max():.3f}")                                  
        print(f"Lower level strong convexity: lambda_min={lower_eigenvals.min():.3f}, lambda_max={lower_eigenvals.max():.3f}")                                  

    def _sample_instance_noise(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample symmetric stochastic perturbations for upper and lower Q matrices.

        Returns:
            A pair ``(noise_upper, noise_lower)`` with the same shape as the
            corresponding quadratic matrices.
        """
        noise_upper = torch.randn(self.dim, self.dim, device=self.device, dtype=self.dtype) * self.noise_std
        noise_lower = torch.randn(self.dim, self.dim, device=self.device, dtype=self.dtype) * self.noise_std
        
        # Make symmetric
        noise_upper = (noise_upper + noise_upper.T) / 2
        noise_lower = (noise_lower + noise_lower.T) / 2
        
        return noise_upper, noise_lower
    
    def _get_cvxpy_layer(self, noise_lower: Optional[torch.Tensor] = None):
        """
        Return the optional cached CVXPY layer.

        The current PGD/CVXPY implementation does not use CVXPYLayer, so this
        function returns ``None`` while preserving the older call contract.
        """
        return None
    
    def upper_objective(self, x: torch.Tensor, y: torch.Tensor, 
                       noise_upper: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Evaluate the synthetic upper-level objective ``f(x, y)``.

        Args:
            x: Upper-level variable.
            y: Lower-level variable.
            noise_upper: Optional stochastic perturbation added to ``Q_upper``.

        Returns:
            Scalar torch tensor for the upper-level objective value.
        """
        if noise_upper is None:
            noise_upper = torch.zeros_like(self.Q_upper)
        
        # Ensure tensors are on same device and dtype
        x = x.to(device=self.device, dtype=self.dtype)
        y = y.to(device=self.device, dtype=self.dtype)
            
        Q_upper_noisy = self.Q_upper + noise_upper
        # Use dot-products to avoid deprecation on 1D tensor transposes
        xQx = torch.dot(x, Q_upper_noisy @ x)
        cTx = torch.dot(self.c_upper, x)
        yPy = torch.dot(y, self.P @ y)
        xPy = torch.dot(x, self.P @ y)
        f = 0.5 * xQx + cTx + 0.5 * yPy + xPy
        return f
    
    def lower_objective(self, x: torch.Tensor, y: torch.Tensor, 
                       noise_lower: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Evaluate the synthetic strongly convex lower-level objective.

        Args:
            x: Upper-level variable.
            y: Lower-level variable.
            noise_lower: Optional stochastic perturbation added to ``Q_lower``.

        Returns:
            Scalar torch tensor for the lower-level objective value.
        """
        if noise_lower is None:
            noise_lower = torch.zeros_like(self.Q_lower)
        
        # Ensure tensors are on same device and dtype
        x = x.to(device=self.device, dtype=self.dtype)
        y = y.to(device=self.device, dtype=self.dtype)
            
        Q_lower_noisy = self.Q_lower + noise_lower
        
        # Original quadratic term using dot products
        yQy = torch.dot(y, Q_lower_noisy @ y)
        cTy = torch.dot(self.c_lower, y)
        
        # Add linear coupling term: α * x^T y
        coupling_strength = 1.0  # Strong coupling for testing
        coupling_term = coupling_strength * torch.dot(x, y)
        
        g = 0.5 * yQy + cTy + coupling_term
        return g

    def constraints(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Return the lower-level box-constraint residual vector.

        Args:
            x: Upper-level variable, accepted for interface compatibility.
            y: Lower-level variable.

        Returns:
            Concatenated residuals ``[y - 1, -y - 1]`` whose nonpositive values
            indicate feasibility.
        """
        # Ensure tensors are on same device and dtype
        x = x.to(device=self.device, dtype=self.dtype)
        y = y.to(device=self.device, dtype=self.dtype)
        # Explicit box constraints: y ≤ 1 and -y ≤ 1 → h(y) = [y - 1; -y - 1] ≤ 0
        return torch.cat([y - 1.0, -y - 1.0], dim=0)
    
    def constraint_violations(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Return nonnegative lower-level constraint violations."""
        h = self.constraints(x, y)
        return torch.clamp(h, min=0)
    
    def gradx_f(self, x: torch.Tensor, y: torch.Tensor, 
                noise_upper: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Return the gradient of the upper-level objective with respect to x."""
        if noise_upper is None:
            noise_upper = torch.zeros_like(self.Q_upper)
        
        # Ensure tensors are on same device and dtype
        x = x.to(device=self.device, dtype=self.dtype)
        y = y.to(device=self.device, dtype=self.dtype)
            
        Q_upper_noisy = self.Q_upper + noise_upper
        grad_f = Q_upper_noisy @ x + self.c_upper + self.P @ y
        return grad_f
    
    def grady_f(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Return the gradient of the upper-level objective with respect to y."""
        # Ensure tensors are on same device and dtype
        x = x.to(device=self.device, dtype=self.dtype)
        y = y.to(device=self.device, dtype=self.dtype)
            
        grad_f = self.P @ y + self.P.T @ x
        return grad_f
    
    def project_X(self, x: torch.Tensor) -> torch.Tensor:
        """
        Project the upper-level variable onto the feasible set ``X``.

        The paper experiments use an unconstrained upper-level variable, so this
        is the identity projection after dtype/device normalization.

        Projection of UL variable onto feasible set X. For current setup, X is unconstrained,
        so this is identity. Override if UL constraints are added.
        """
        return x.to(device=self.device, dtype=self.dtype)
    
    def solve_lower_level(self, x: torch.Tensor, solver: str = 'gurobi', 
                         max_iter: int = 10000, tol: float = 1e-8, alpha: float = 0.1,
                         noise_lower: Optional[torch.Tensor] = None,
                         q: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """Solve the lower-level box QP with CVXPY or PGD, depending on size.

        Args:
            x: Upper-level variable.
            solver: Legacy selector retained for compatibility with older
                scripts; the implementation chooses the available backend.
            max_iter: Legacy iteration cap for older PGD call sites.
            tol: Legacy tolerance for older PGD call sites.
            alpha: Accuracy parameter passed through to the CVXPY path.
            noise_lower: Optional stochastic perturbation for the LL quadratic.
            q: Optional perturbation vector used by SSIGD/DS-BLO protocols.

        Returns:
            A tuple ``(y_opt, lambda_opt, info)`` containing the approximate LL
            solution, recovered box multipliers, and backend metadata.
        """
        # Dimension-aware strategy:
        # - dim >= 1000: use pure PyTorch PGD to avoid CVXPY/cvxcore crashes
        # - dim < 1000: use CVXPY (GUROBI with ECOS/SCS fallback)
        if self.dim >= 1000:
            return self._solve_pgd_box(x, noise_lower=noise_lower, q=q)
        return self._solve_cvxpy(x, alpha, noise_lower, q, hiacc=True)

    def _solve_pgd_box(self, x: torch.Tensor, noise_lower: Optional[torch.Tensor], q: Optional[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """
        Solve the lower-level box QP using pure PyTorch projected gradients.

        Args:
            x: Upper-level point.
            noise_lower: Optional perturbation for ``Q_lower``. If omitted, a
                fresh perturbation is sampled.
            q: Optional linear-term perturbation used by the baselines.

        Returns:
            Approximate primal solution, zero placeholder multipliers, and
            solver metadata. This path is used for large dimensions where CVXPY
            overhead or native solver failures are undesirable.

        Pure PyTorch projected gradient descent for LL QP:
          min_y 0.5 y^T Q y + (c + x + q)^T y  s.t. |y| <= 1
        Returns approximate y and zero duals. Robust for very large dims.
        """
        device, dtype = self.device, self.dtype
        x_t = x.detach().to(device=device, dtype=dtype)
        q_vec = torch.zeros_like(self.c_lower, device=device, dtype=dtype) if q is None else q.detach().to(device=device, dtype=dtype)
        if noise_lower is None:
            _, noise_lower = self._sample_instance_noise()
        Ql = (self.Q_lower + noise_lower)
        Ql = ((Ql + Ql.T) / 2).to(device=device, dtype=dtype)
        c_vec = (self.c_lower + x_t + q_vec).to(device=device, dtype=dtype)

        # Power iteration to estimate Lipschitz constant L ~ lambda_max(Ql)
        v = torch.randn(self.dim, device=device, dtype=dtype)
        v = v / (torch.norm(v) + 1e-12)
        for _ in range(10):
            v = Ql @ v
            n = torch.norm(v) + 1e-12
            v = v / n
        L_est = float(((v * (Ql @ v)).sum()).item())
        if not (L_est > 0):
            L_est = float(torch.linalg.norm(Ql, ord=2).item()) if hasattr(torch.linalg, 'norm') else 1.0
        step = 1.0 / max(L_est, 1e-3)

        # PGD loop
        y = torch.zeros(self.dim, device=device, dtype=dtype)
        max_iters = 500
        for _ in range(max_iters):
            grad = Ql @ y + c_vec
            y = y - step * grad
            y = torch.clamp(y, -1.0, 1.0)

        # Build outputs
        y_opt = y.detach()
        lambda_opt = torch.zeros(2 * self.dim, device=device, dtype=dtype)
        h_val = self.constraints(x_t, y_opt)
        violations = torch.clamp(h_val, min=0)
        info = {
            'status': 'pgd_approx',
            'iterations': max_iters,
            'lambda': lambda_opt,
            'constraint_violations': violations,
            'converged': True,
            'max_violation': float(torch.max(violations).item()),
            'solver': 'PGD'
        }
        return y_opt, lambda_opt, info
    
    def _solve_cvxpy(self, x: torch.Tensor, alpha: float, noise_lower: Optional[torch.Tensor] = None,
                     q: Optional[torch.Tensor] = None, hiacc: bool = True) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """
        Solve the lower-level box QP with CVXPY for small dimensions.

        Args:
            x: Upper-level point.
            alpha: Accuracy scale retained for historical call sites.
            noise_lower: Optional perturbation for ``Q_lower``.
            q: Optional linear-term perturbation used by SSIGD/DS-BLO.
            hiacc: Whether to prefer the high-accuracy solve settings.

        Returns:
            Primal solution, recovered box multipliers, and solver metadata.

        Solve using CVXPY with GUROBI solver only - centralized for all algorithms
        Uses cached CvxpyLayer when possible for better performance
        """
        if not _ensure_cvxpy():
            raise RuntimeError("CVXPY not available - solver required")
        
        # Fallback to direct CVXPY solving
        try:
            # Use provided noise_lower or sample new one
            if noise_lower is None:
                _, noise_lower = self._sample_instance_noise()
            Q_lower_noisy = self.Q_lower + noise_lower
            
            # Ensure Q_lower_noisy remains positive definite
            min_eigenval = torch.linalg.eigvals(Q_lower_noisy).real.min()
            if min_eigenval <= 1e-8:
                Q_lower_noisy = Q_lower_noisy + (1e-6 - min_eigenval) * torch.eye(Q_lower_noisy.shape[0], device=Q_lower_noisy.device, dtype=Q_lower_noisy.dtype)
            
            import numpy as _np
            Q_lower_np = _np.ascontiguousarray(Q_lower_noisy.detach().cpu().numpy().real)
            # Allow q-perturbation of linear term
            c_vec = self.c_lower if q is None else (self.c_lower + q)
            c_lower_np = _np.ascontiguousarray(c_vec.detach().cpu().numpy().real)
            x_np = _np.ascontiguousarray(x.detach().cpu().numpy().real)

            # Cholesky factor for DPP-compliant quadratic form: 0.5 * ||L y||^2
            # Ensure numerical PD for Cholesky (stronger jitter at larger dims)
            try:
                L_lower = _np.linalg.cholesky(Q_lower_np)
            except _np.linalg.LinAlgError:
                eig_min = float(_np.linalg.eigvalsh(Q_lower_np).min())
                target_min = 1e-3 if self.dim >= 200 else 1e-6
                jitter = max(1e-8, target_min - eig_min)
                L_lower = _np.linalg.cholesky(Q_lower_np + jitter * _np.eye(Q_lower_np.shape[0]))

            # CVXPY variable (use constants instead of Parameters to reduce parameter count)
            import cvxpy as cp  # local import to avoid loading unless needed
            y = cp.Variable(self.dim)

            # Constants
            L_const = L_lower  # numpy array
            c_const = c_lower_np
            x_const = x_np

            # Objective: 0.5 * ||L y||^2 + c^T y + x^T y (all constants embedded)
            quadratic_term = 0.5 * cp.sum_squares(L_const @ y)
            linear_term = c_const @ y
            coupling_term = x_const @ y
            objective = cp.Minimize(quadratic_term + linear_term + coupling_term)

            # Explicit box constraints
            constraints = [y <= 1, -y <= 1]

            problem_cvx = cp.Problem(objective, constraints)
            # Choose solver by dimension: ECOS for very large problems
            try:
                if self.dim >= 1000:
                    problem_cvx.solve(
                        verbose=True,
                        solver=cp.ECOS,
                        abstol=1e-8,
                        reltol=1e-8,
                        feastol=1e-8,
                        max_iters=100000,
                    )
                else:
                    problem_cvx.solve(
                        verbose=False,
                        solver=cp.GUROBI,
                        FeasibilityTol=1e-8,
                        OptimalityTol=1e-8,
                        BarConvTol=1e-8,
                        NumericFocus=3,
                        Presolve=2,
                        Threads=1,
                    )
            except Exception as _e_primary:
                print(f"Primary LL solver failed ({_e_primary}); trying ECOS then SCS")
                try:
                    problem_cvx.solve(
                        verbose=True,
                        solver=cp.ECOS,
                        abstol=1e-7,
                        reltol=1e-7,
                        feastol=1e-7,
                        max_iters=200000,
                    )
                except Exception as _e_ecos:
                    print(f"ECOS failed in CVXPY solve ({_e_ecos}); falling back to SCS")
                    problem_cvx.solve(
                        verbose=True,
                        solver=cp.SCS,
                        max_iters=100000,
                        eps=1e-6,
                        acceleration_lookback=20,
                    )
            
            if problem_cvx.status == cp.OPTIMAL:
                y_opt = torch.tensor(y.value, dtype=self.dtype, device=self.device)
                
                # Extract dual variables (stack both box sides)
                import numpy as _np
                lambda_np = _np.concatenate([constraints[0].dual_value, constraints[1].dual_value])
                lambda_opt = torch.tensor(lambda_np, dtype=self.dtype, device=self.device)
                
                # Compute constraint violations
                h_val = self.constraints(x, y_opt)
                violations = torch.clamp(h_val, min=0)
                max_violation = torch.max(violations).item()
                
                info = {
                    'status': 'optimal',
                    'iterations': 0,  # CVXPY doesn't report iterations
                    'lambda': lambda_opt,
                    'constraint_violations': violations,
                    'converged': True,
                    'max_violation': max_violation,
                    'solver': 'CVXPY-GUROBI'
                }
                
                return y_opt, lambda_opt, info
            else:
                raise ValueError(f"CVXPY solve failed with status: {problem_cvx.status}")
                
        except Exception as e:
            raise RuntimeError(f"GUROBI solver failed: {e}")
    
    # Removed unused solver methods - only GUROBI is used now
    def _solve_accurate_removed(self, x: torch.Tensor, alpha: float, max_iter: int, tol: float) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """Solve using accurate solver implementing F2CSA.tex Algorithm 1"""
        try:
            from accurate_lower_level_solver import AccurateLowerLevelSolver
            
            solver = AccurateLowerLevelSolver(self, device=self.device, dtype=self.dtype)
            y_opt, lambda_opt, info = solver.solve_lower_level_accurate(x, alpha, max_iter, tol)
            
            return y_opt, lambda_opt, info
            
        except ImportError:
            print("Accurate solver not available, falling back to PGD")
            return self._solve_pgd(x, max_iter, tol)

    def _solve_pgd(self, x: torch.Tensor, max_iter: int, tol: float, q: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """
        Solve using projected gradient descent (natural, no artificial feasibility)
        Uses NOISY Q_lower for stochastic setting with coupling term
        """
        # CRITICAL: Use noisy Q_lower for stochastic setting
        _, noise_lower = self._sample_instance_noise()
        Q_lower_noisy = self.Q_lower + noise_lower
        
        # Ensure Q_lower_noisy remains positive definite
        min_eigenval = torch.linalg.eigvals(Q_lower_noisy).real.min()
        if min_eigenval <= 1e-8:
            Q_lower_noisy = Q_lower_noisy + (1e-6 - min_eigenval) * torch.eye(Q_lower_noisy.shape[0], device=Q_lower_noisy.device, dtype=Q_lower_noisy.dtype)
        
        # Initialize at unconstrained optimum (including coupling term)
        coupling_strength = 1.0  # Strong coupling for testing
        coupling_grad = coupling_strength * x
        linear_term = self.c_lower if q is None else (self.c_lower + q)
        y = -torch.linalg.solve(Q_lower_noisy, linear_term + coupling_grad)

        # Use small learning rate for stability
        lr = 0.01

        for i in range(max_iter):
            # Gradient of lower-level objective with noisy Q and coupling term
            grad_g = Q_lower_noisy @ y + (self.c_lower if q is None else (self.c_lower + q)) + coupling_strength * x
            
            # Gradient step
            y_new = y - lr * grad_g

            # Project onto feasible region: h(x,y) ≤ 0
            y = self._project_onto_constraints(x, y_new)

            # Check convergence
            grad_norm = torch.norm(grad_g)
            if grad_norm < tol:
                break

        # Compute dual variables (Lagrange multipliers)
        h = self.constraints(x, y)
        lambda_opt = torch.clamp(-h, min=0)  # KKT conditions

        info = {
            'iterations': i + 1,
            'lambda': lambda_opt,
            'constraint_violations': self.constraint_violations(x, y),
            'converged': grad_norm < tol,
            'solver': 'PGD'
        }
        
        return y, lambda_opt, info
    
    def _project_onto_constraints(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Project y onto the box constraints: -1 ≤ y ≤ 1"""
        return torch.clamp(y, min=-1.0, max=1.0)
    
 
