import torch
import numpy as np
from problem import StronglyConvexBilevelProblem
import time
from typing import Optional
import argparse
import os
import csv
import matplotlib.pyplot as plt

try:
    import cvxpy as cp
    from cvxpylayers.torch import CvxpyLayer
    _HAS_CVXPYLAYERS = True
except Exception:
    _HAS_CVXPYLAYERS = False


class CorrectSSIGD:
    """
    SSIGD aligned to DS-BLO structure: use CVXPy-based LL solve with noisy Q_lower
    and direct upper gradient ∇x f(x, y*(x)); update via projected step:
    x_{r+1} = proj_X(x_r - beta_r * ∇̂F(x_r)).
    """

    def __init__(self, problem: StronglyConvexBilevelProblem):
        self.prob = problem
        self.device = problem.device
        self.dtype = problem.dtype
        self.use_fd_fallback = True  # Allow disabling FD to use simple gradient directly
        self.use_cvxpy_hiacc = False
        # Warm-start for LL solves and stabilization knob for hypergradient
        self._y_prev: Optional[torch.Tensor] = None
        self._grad_prev: Optional[torch.Tensor] = None  # For gradient smoothing
        self.correction_clip_factor: float = 2.0
        self.ll_steps: int = 30
        self.ll_step_size: float = 2e-2

        # Build CVXPyLayer LL (DPP-safe): min 0.5||L y||^2 + c^T y + x^T y, box constraints
        self._layer = None
        if _HAS_CVXPYLAYERS:
            try:
                y = cp.Variable(problem.dim)
                Lp = cp.Parameter((problem.dim, problem.dim))
                cp_c = cp.Parameter(problem.dim)
                x_par = cp.Parameter(problem.dim)
                objective = cp.Minimize(0.5 * cp.sum_squares(Lp @ y) + cp_c.T @ y + x_par.T @ y)
                constraints = [y <= 1, -y <= 1]
                prob = cp.Problem(objective, constraints)
                assert prob.is_dpp()
                self._layer = CvxpyLayer(prob, parameters=[Lp, cp_c, x_par], variables=[y])
            except Exception:
                self._layer = None

        # SSIGD step 2: sample a fixed q ~ Q for LL perturbation
        self.q = torch.randn(problem.dim, device=self.device, dtype=self.dtype) * (problem.noise_std if hasattr(problem, 'noise_std') else 0.01)

    # Direct UL gradient
    def gradx_f(self, x: torch.Tensor, y: torch.Tensor, noise_upper: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Deterministic UL by default (no noise)
        if noise_upper is None:
            noise_up = torch.zeros_like(self.prob.Q_upper)
        else:
            noise_up = noise_upper
        Q_upper_noisy = self.prob.Q_upper + noise_up
        return Q_upper_noisy @ x + self.prob.c_upper + self.prob.P @ y

    def _solve_layer(self, L_lower_t: torch.Tensor, c_vec: torch.Tensor, x_par: torch.Tensor) -> torch.Tensor:
        """Robust CVXPYLayer forward with tuned SCS settings and PD regularization."""
        # Ensure tensors are on correct device/dtype
        L_lower_t = L_lower_t.to(dtype=self.dtype, device=self.device)
        c_vec = c_vec.to(dtype=self.dtype, device=self.device)
        x_par = x_par.to(dtype=self.dtype, device=self.device)
        # Call with robust SCS args per CVXPY best practices
        y_sol, = self._layer(
            L_lower_t, c_vec, x_par,
            solver_args={
                'max_iters': 20000,
                'eps': 1e-6,
                'alpha': 1.8,
                'scale': 1.0,
                'equilibration': True,
                'verbose': False,
                'normalize': True,
                'acceleration_lookback': 20,
                'acceleration_interval': 50,
            }
        )
        return y_sol.to(dtype=self.dtype, device=self.device)


    def grad_F(self, x: torch.Tensor, y: torch.Tensor,
               noise_upper: Optional[torch.Tensor] = None, noise_lower: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Exact implicit-adjoint hypergradient using residual F(y,x)=y-Proj_{[-1,1]}(y-∇_y g(x,y)).
        Uses autograd VJPs/JVPs and CG on normal equations to avoid forming Jacobians.
        """
        return self._grad_F_implicit_exact(x, y, noise_upper=noise_upper, noise_lower=noise_lower)

    # Removed other gradient methods; using only implicit-adjoint

    def _grad_F_implicit_exact(self, x: torch.Tensor, y_star: torch.Tensor,
                                noise_upper: Optional[torch.Tensor] = None,
                                noise_lower: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Hypergradient via implicit differentiation of the optimality residual:
          F(y,x) = y - clamp(y - (Q_lower y + c_lower + x), -1, 1) = 0 at optimum.
        Solve (∂F/∂y)^T λ = ∇_y f_e, then ∇_x F = ∇_x f_e - (∂F/∂x)^T λ.
        """
        device, dtype = self.device, self.dtype

        # Freeze/noise handling consistent with the iteration
        Q_lo = self.prob.Q_lower if noise_lower is None else (self.prob.Q_lower + noise_lower)
        Q_lo = ((Q_lo + Q_lo.T) / 2).to(device=device, dtype=dtype)
        c_lo = self.prob.c_lower.to(device=device, dtype=dtype)
        P = self.prob.P.to(device=device, dtype=dtype)
        Q_up = self.prob.Q_upper if noise_upper is None else (self.prob.Q_upper + noise_upper)
        Q_up = ((Q_up + Q_up.T) / 2).to(device=device, dtype=dtype)
        c_up = self.prob.c_upper.to(device=device, dtype=dtype)

        # Ensure grads enabled
        x = x.detach().clone().to(device=device, dtype=dtype).requires_grad_(True)
        y = y_star.detach().clone().to(device=device, dtype=dtype).requires_grad_(True)

        # Upper scalar objective f_e(x,y) = 0.5 x^T Q_up x + c_up^T x + 0.5 ||P x - y||^2
        def upper_scalar(x_var: torch.Tensor, y_var: torch.Tensor) -> torch.Tensor:
            return 0.5 * (x_var * (Q_up @ x_var)).sum() + (c_up * x_var).sum() + 0.5 * torch.norm(P @ x_var - y_var) ** 2

        # Optimality residual mapping F(y,x)
        def F_map_yx(y_var: torch.Tensor, x_var: torch.Tensor) -> torch.Tensor:
            grad_g = Q_lo @ y_var + c_lo + x_var
            t = y_var - grad_g
            proj = torch.clamp(t, min=-1.0, max=1.0)
            return y_var - proj

        # ∇_y f_e
        fx = upper_scalar(x, y)
        gy, = torch.autograd.grad(fx, y, create_graph=True, retain_graph=True)

        # JVP helper: v -> J_y F(y,x) v, keeping x fixed
        def jvp_F(v: torch.Tensor) -> torch.Tensor:
            _, jvp = torch.autograd.functional.jvp(lambda yy: F_map_yx(yy, x), (y,), (v,), create_graph=True)
            return jvp

        # VJP helper: v -> (∂F/∂y)^T v
        def vjp_Fy(v: torch.Tensor) -> torch.Tensor:
            JTy, = torch.autograd.grad(F_map_yx(y, x), y, grad_outputs=v, retain_graph=True, create_graph=True)
            return JTy

        # Normal equations operator: (J J^T) v
        def JJt(v: torch.Tensor) -> torch.Tensor:
            u = vjp_Fy(v)
            return jvp_F(u)

        # Right-hand side: J gy
        b = jvp_F(gy)

        # Conjugate gradients to solve (J J^T) λ = b
        def cg_solve(Aop, b_vec, tol=1e-8, max_iter=00):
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

        # ∇_x f_e and (∂F/∂x)^T λ
        gx_direct, = torch.autograd.grad(fx, x, retain_graph=True)
        FTxTlam, = torch.autograd.grad(F_map_yx(y, x), x, grad_outputs=lam, retain_graph=False)
        grad_x = gx_direct - FTxTlam
        return grad_x.detach()

    # Removed other gradient methods; using only implicit-adjoint

    def _grad_F_cvxpy_implicit(self, x: torch.Tensor, y: torch.Tensor, 
                                       noise_upper: Optional[torch.Tensor] = None, 
                                       noise_lower: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        CVXPY-based implicit gradient computation for better accuracy.
        Uses CVXPY's implicit differentiation capabilities.
        """
        try:
            # Deterministic UL by default
            Q_up = self.prob.Q_upper if noise_upper is None else (self.prob.Q_upper + noise_upper)
            c_up = self.prob.c_upper
            
            # Use the same noise for lower level as in the main computation
            Q_lo = self.prob.Q_lower if noise_lower is None else (self.prob.Q_lower + noise_lower)
            c_lo = self.prob.c_lower
            
            # Convert to numpy for CVXPY
            x_np = x.detach().cpu().numpy()
            y_np = y.detach().cpu().numpy()
            Q_up_np = Q_up.detach().cpu().numpy()
            c_up_np = c_up.detach().cpu().numpy()
            Q_lo_np = Q_lo.detach().cpu().numpy()
            c_lo_np = c_lo.detach().cpu().numpy()
            P_np = self.prob.P.detach().cpu().numpy()
            
            # Create CVXPY problem for implicit differentiation
            y_cp = cp.Variable(self.prob.dim)
            x_cp = cp.Parameter(self.prob.dim)
            Q_lo_cp = cp.Parameter((self.prob.dim, self.prob.dim), PSD=True)
            c_lo_cp = cp.Parameter(self.prob.dim)
            
            # Lower-level problem: min_y 0.5 * y^T Q_lo y + c_lo^T y s.t. |y| <= 1
            objective = 0.5 * cp.quad_form(y_cp, Q_lo_cp) + c_lo_cp.T @ y_cp
            constraints = [y_cp >= -1, y_cp <= 1]
            problem = cp.Problem(cp.Minimize(objective), constraints)
            
            # Set parameter values
            x_cp.value = x_np
            Q_lo_cp.value = Q_lo_np
            c_lo_cp.value = c_lo_np
            
            # Solve the problem
            problem.solve(solver=cp.OSQP, verbose=False)
            
            if problem.status != cp.OPTIMAL:
                # Fallback to simple gradient if CVXPY fails
                return self.gradx_f(x, y, noise_upper)
            
            y_star = y_cp.value
            
            # Upper-level objective: F(x,y) = 0.5 * x^T Q_up x + c_up^T x + 0.5 * ||Px - y||^2
            F = 0.5 * x_np.T @ Q_up_np @ x_np + c_up_np.T @ x_np + 0.5 * np.linalg.norm(P_np @ x_np - y_star)**2
            
            # Compute gradient using CVXPY's implicit differentiation
            # dF/dx = Q_up @ x + c_up + P^T @ (P @ x - y_star) + P^T @ (dy_star/dx)
            # where dy_star/dx is computed via implicit differentiation
            
            # Direct gradient: Q_up @ x + c_up + P^T @ (P @ x - y_star)
            grad_direct = Q_up_np @ x_np + c_up_np + P_np.T @ (P_np @ x_np - y_star)
            
            # Implicit gradient: P^T @ (dy_star/dx)
            # For box constraints, dy_star/dx = 0 for active constraints
            # For free variables, we need to solve the KKT system
            
            # Identify active constraints with more robust detection
            active_lower = np.abs(y_star + 1) < 1e-4  # More lenient threshold
            active_upper = np.abs(y_star - 1) < 1e-4  # More lenient threshold
            free_vars = ~(active_lower | active_upper)
            
            # Debug: print active set information
            if r % 1000 == 0:  # Print every 1000 iterations
                print(f"Iter {r}: Active lower: {np.sum(active_lower)}, Active upper: {np.sum(active_upper)}, Free: {np.sum(free_vars)}")
            
            if np.any(free_vars) and np.sum(free_vars) > 0:
                # For free variables, solve the KKT system
                Q_FF = Q_lo_np[np.ix_(free_vars, free_vars)]
                P_F = P_np[:, free_vars]
                
                # Ensure Q_FF is positive definite with stronger regularization
                reg = 1e-3  # Increased regularization
                Q_FF_reg = Q_FF + reg * np.eye(Q_FF.shape[0])
                
                # Check condition number
                cond_num = np.linalg.cond(Q_FF_reg)
                if cond_num > 1e12:
                    # If condition number is too high, use direct gradient only
                    grad_total = grad_direct
                else:
                    try:
                        # Solve: Q_FF @ dy_F/dx = -P_F^T
                        # This gives us dy_F/dx for free variables
                        dy_F_dx = -np.linalg.solve(Q_FF_reg, P_F.T)
                        
                        # Construct full gradient
                        grad_implicit = np.zeros(self.prob.dim)
                        grad_implicit[free_vars] = P_F.T @ dy_F_dx
                        
                        # Check if implicit gradient is reasonable
                        implicit_norm = np.linalg.norm(grad_implicit)
                        direct_norm = np.linalg.norm(grad_direct)
                        
                        if implicit_norm > 10 * direct_norm:
                            # If implicit gradient is too large, scale it down
                            grad_implicit = grad_implicit / implicit_norm * direct_norm
                        
                        grad_total = grad_direct + grad_implicit
                        
                    except (np.linalg.LinAlgError, np.linalg.LinAlgWarning):
                        # If solve fails, use direct gradient only
                        grad_total = grad_direct
            else:
                # All constraints are active, no implicit gradient
                grad_total = grad_direct
            
            return torch.tensor(grad_total, dtype=x.dtype, device=x.device)
            
        except Exception as e:
            # Fallback to simple gradient if anything fails
            return self.gradx_f(x, y, noise_upper)

    def _grad_F_efficient_implicit(self, x: torch.Tensor, y: torch.Tensor, 
                                  noise_upper: Optional[torch.Tensor] = None, 
                                  noise_lower: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Efficient implicit gradient using automatic differentiation.
        More accurate than simple gradient but faster than finite differences.
        """
        try:
            # Deterministic UL by default
            Q_up = self.prob.Q_upper if noise_upper is None else (self.prob.Q_upper + noise_upper)
            c_up = self.prob.c_upper
            
            # Use the same noise for lower level as in the main computation
            Q_lo = self.prob.Q_lower if noise_lower is None else (self.prob.Q_lower + noise_lower)
            c_lo = self.prob.c_lower
            
            # Convert to numpy for efficient computation
            x_np = x.detach().cpu().numpy()
            y_np = y.detach().cpu().numpy()
            Q_up_np = Q_up.detach().cpu().numpy()
            c_up_np = c_up.detach().cpu().numpy()
            Q_lo_np = Q_lo.detach().cpu().numpy()
            c_lo_np = c_lo.detach().cpu().numpy()
            P_np = self.prob.P.detach().cpu().numpy()
            
            # Direct gradient: Q_up @ x + c_up + P^T @ (P @ x - y)
            grad_direct = Q_up_np @ x_np + c_up_np + P_np.T @ (P_np @ x_np - y_np)
            
            # Implicit gradient: P^T @ (dy/dx)
            # For box constraints, we can approximate dy/dx using the KKT conditions
            # For active constraints, dy/dx = 0
            # For free variables, dy/dx ≈ -Q_FF^{-1} @ P_F^T (where F is free set)
            
            # Identify active constraints
            active_lower = np.abs(y_np + 1) < 1e-3
            active_upper = np.abs(y_np - 1) < 1e-3
            free_vars = ~(active_lower | active_upper)
            
            if np.any(free_vars) and np.sum(free_vars) > 0:
                # For free variables, compute implicit gradient
                Q_FF = Q_lo_np[np.ix_(free_vars, free_vars)]
                P_F = P_np[:, free_vars]
                
                # Add regularization for numerical stability
                reg = 1e-4
                Q_FF_reg = Q_FF + reg * np.eye(Q_FF.shape[0])
                
                try:
                    # Solve: Q_FF @ dy_F/dx = -P_F^T
                    dy_F_dx = -np.linalg.solve(Q_FF_reg, P_F.T)
                    
                    # Construct full implicit gradient
                    grad_implicit = np.zeros(self.prob.dim)
                    grad_implicit[free_vars] = P_F.T @ dy_F_dx
                    
                    # Combine direct and implicit gradients
                    grad_total = grad_direct + grad_implicit
                    
                except np.linalg.LinAlgError:
                    # If solve fails, use direct gradient only
                    grad_total = grad_direct
            else:
                # All constraints are active, no implicit gradient
                grad_total = grad_direct
            
            return torch.tensor(grad_total, dtype=x.dtype, device=x.device)
            
        except Exception as e:
            # Fallback to simple gradient if anything fails
            return self.gradx_f(x, y, noise_upper)

    def solve_ll(self, x: torch.Tensor, noise_lower: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Always use GUROBI solver
        y_opt, _, _ = self.prob.solve_lower_level(x, solver='gurobi', noise_lower=noise_lower)
        self._y_prev = y_opt.detach().clone()
        return y_opt

    def solve_ll_with_q(self, x: torch.Tensor, q: torch.Tensor, noise_lower: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Always use GUROBI solver
        y_opt, _, _ = self.prob.solve_lower_level(x, solver='gurobi', noise_lower=noise_lower, q=q)
        self._y_prev = y_opt.detach().clone()
        return y_opt

    def proj_X(self, x: torch.Tensor) -> torch.Tensor:
        # If problem defines a projection, use it; otherwise identity
        if hasattr(self.prob, 'project_X') and callable(getattr(self.prob, 'project_X')):
            return self.prob.project_X(x)
        return x

    def solve(self, T=1000, beta=0.01, x0=None, diminishing: bool = True, mu_F: float = None,
              log_csv: Optional[str] = None, sample_every: int = 10, mu_scale: float = 1.0,
              oscillation_detection: bool = True, auto_switch: bool = True):
        x = (x0.detach().to(device=self.device, dtype=self.dtype).clone()
             if x0 is not None else
             torch.randn(self.prob.dim, device=self.device, dtype=self.dtype) * 0.1)
        losses = []
        grad_norms = []

        # CSV logging setup
        csv_writer = None
        csv_file = None
        if log_csv is not None:
            os.makedirs(os.path.dirname(log_csv) or '.', exist_ok=True)
            file_exists = os.path.isfile(log_csv)
            csv_file = open(log_csv, mode='a', newline='')
            csv_writer = csv.writer(csv_file)
            if not file_exists:
                csv_writer.writerow([
                    'timestamp', 'iter', 'ul_loss', 'grad_norm',
                    'll_kkt_proj_resid', 'll_primal_viol', 'grad_dir_err'
                ])

        # Determine μ_F for diminishing step sizes
        if mu_F is None:
            mu_F = torch.linalg.eigvals(self.prob.Q_upper).real.min().item()
        # Ensure >0 and apply scaling
        mu_F = max(mu_F, 1e-8) * float(mu_scale)
        
        print(f"SSIGD (projected): T={T}, beta={beta:.4f}, diminishing={diminishing}, mu_F={mu_F:.6f}, mu_scale={mu_scale:.3f}")

        # Oscillation detection parameters
        window_size = 100
        oscillation_threshold = 0.1  # Relative change threshold
        grad_norm_threshold = 20.0   # Absolute gradient norm threshold
        switch_params = [
            {'beta': beta * 0.5, 'll_steps': self.ll_steps, 'll_step_size': self.ll_step_size},
            {'beta': beta * 0.33, 'll_steps': int(self.ll_steps * 1.2), 'll_step_size': self.ll_step_size},
            {'beta': beta * 0.2, 'll_steps': int(self.ll_steps * 1.25), 'll_step_size': self.ll_step_size * 0.8},
        ]
        current_param_idx = 0
        last_switch_iter = 0
        switch_cooldown = 100  # Minimum iterations between switches

        for r in range(1, T + 1):  # 1-based iteration like DS-BLO
            # Draw ONE lower-level noise and reuse everywhere; no upper noise
            _, noise_lo_iter = self.prob._sample_instance_noise()
            # 4-5: ŷ(x_r) via LL solve with SAME noisy Q_lower and fixed q; gradient ∇̂F(x_r)
            y_hat = self.solve_ll_with_q(x, self.q, noise_lower=noise_lo_iter)
            grad_est = self.grad_F(x, y_hat, noise_upper=None, noise_lower=noise_lo_iter)
            
            # No gradient clipping or smoothing - show true behavior

            # Oscillation detection and parameter switching
            if oscillation_detection and r > window_size and r - last_switch_iter > switch_cooldown:
                # Check for oscillation in gradient norms
                recent_grads = grad_norms[-window_size:]
                grad_variance = np.var(recent_grads) / (np.mean(recent_grads) + 1e-8)
                current_grad_norm = torch.norm(grad_est).item()
                
                # Check for high gradient norms and oscillation
                is_oscillating = grad_variance > oscillation_threshold
                is_high_grad = current_grad_norm > grad_norm_threshold
                
                if (is_oscillating or is_high_grad) and current_param_idx < len(switch_params) - 1:
                    # Switch to next parameter set
                    current_param_idx += 1
                    new_params = switch_params[current_param_idx]
                    beta = new_params['beta']
                    self.ll_steps = new_params['ll_steps']
                    self.ll_step_size = new_params['ll_step_size']
                    last_switch_iter = r
                    
                    print(f"Iter {r}: OSCILLATION DETECTED! Switching to beta={beta:.6f}, ll_steps={self.ll_steps}, ll_step_size={self.ll_step_size:.6f}")
                    print(f"  Grad variance: {grad_variance:.4f}, Current grad norm: {current_grad_norm:.4f}")

            # 6: projected step with step-size schedule and capping
            if diminishing:
                lr_t = 1.0 / (mu_F * r)  # r is 1-based
                # Cap step size to beta (max step size) and add minimum step size
                lr_t = min(lr_t, beta)
                lr_t = max(lr_t, 1e-6)  # Prevent step size from becoming too small
            else:
                lr_t = beta if isinstance(beta, (int, float)) else float(beta[r-1])  # Adjust for 1-based indexing
            
            # Projected gradient step: x_{r+1} = proj_X(x_r - β_r * ∇̂F(x_r))
            x = self.proj_X(x - lr_t * grad_est)

            # tracking (deterministic UL, LL with SAME noise for y)
            y_star = self.solve_ll(x, noise_lower=noise_lo_iter)
            F = self.prob.upper_objective(x, y_star).item()
            losses.append(F)
            grad_norms.append(torch.norm(grad_est).item())

            # LL KKT conditions: min 0.5 y^T Ql y + (c+x)^T y s.t. |y|<=1
            # KKT: Ql y + (c+x) + λ_+ - λ_- = 0, λ_+ ≥ 0, λ_- ≥ 0, λ_+^T (y-1) = 0, λ_-^T (-y-1) = 0
            Ql_track = (self.prob.Q_lower + noise_lo_iter)
            Ql_track = (Ql_track + Ql_track.T) / 2
            c_track = self.prob.c_lower + x
            
            # Use the actual solver solution y_star for KKT checking, not y_hat
            grad_L = Ql_track @ y_star + c_track
            
            # Compute dual variables for box constraints: λ_+ = max(0, grad_L), λ_- = max(0, -grad_L)
            lambda_pos = torch.clamp(grad_L, min=0.0)  # λ_+ for y ≤ 1
            lambda_neg = torch.clamp(-grad_L, min=0.0)  # λ_- for -y ≤ 1
            
            # KKT stationarity: Ql y + c + λ_+ - λ_- = 0
            kkt_stationarity = grad_L + lambda_pos - lambda_neg
            ll_kkt_proj_resid = torch.norm(kkt_stationarity).item()
            
            # Primal feasibility: |y| ≤ 1
            ll_primal_viol = torch.clamp(torch.abs(y_star) - 1.0, min=0.0).max().item()

            # Finite-difference directional check for hypergradient exactness (sparse)
            grad_dir_err = float('nan')
            if (r % max(1, sample_every) == 0):
                d = torch.randn_like(x)
                d = d / (torch.norm(d) + 1e-12)
                eps = 1e-5
                x_plus = self.proj_X(x + eps * d)
                x_minus = self.proj_X(x - eps * d)
                # Use SAME lower noise and NO upper noise for FD
                y_plus = self.solve_ll(x_plus, noise_lower=noise_lo_iter)
                y_minus = self.solve_ll(x_minus, noise_lower=noise_lo_iter)
                F_plus = self.prob.upper_objective(x_plus, y_plus, noise_upper=torch.zeros_like(self.prob.Q_upper)).item()
                F_minus = self.prob.upper_objective(x_minus, y_minus, noise_upper=torch.zeros_like(self.prob.Q_upper)).item()
                fd_dir = (F_plus - F_minus) / (2 * eps)
                grad_dir = torch.dot(grad_est, d).item()
                grad_dir_err = abs(fd_dir - grad_dir)

            # CSV logging
            if csv_writer is not None and (r % max(1, sample_every) == 0):
                csv_writer.writerow([
                    int(time.time()), r, losses[-1], grad_norms[-1],
                    ll_kkt_proj_resid, ll_primal_viol, grad_dir_err
                ])
                csv_file.flush()
        if csv_file is not None:
            csv_file.close()

        return x, losses, grad_norms

def test_correct_ssigd():
    """Test the correct SSIGD implementation"""
    print("=" * 80)
    print("TESTING CORRECT SSIGD IMPLEMENTATION")
    print("=" * 80)
    
    # Create problem instance
    problem = StronglyConvexBilevelProblem(
        dim=5,
        num_constraints=3,
        noise_std=0.01,
        strong_convex=True,
        device='cpu'
    )
    
    # Create correct SSIGD
    ssigd = CorrectSSIGD(problem)
    
    # Run SSIGD
    x_final, losses, grad_norms = ssigd.solve(T=100, beta=0.01)
    
    print(f"\nResults:")
    print(f"  Final loss: {losses[-1]:.6f}")
    print(f"  Final gradient norm: {grad_norms[-1]:.3f}")
    print(f"  Final x: {x_final}")
    print(f"  Max gradient norm: {max(grad_norms):.3f}")
    print(f"  Loss trajectory: {losses[:5]} ... {losses[-5:]}")
    
    # Check for numerical stability
    if max(grad_norms) > 100:
        print(f"  Warning: Large gradient norms detected - possible numerical issues")
    else:
        print(f"  Gradient norms are reasonable - good numerical stability")
    
    return x_final, losses, grad_norms

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run SSIGD stable variant and optionally log CSVs')
    parser.add_argument('--dim', type=int, default=10)
    parser.add_argument('--constraints', type=int, default=5)
    parser.add_argument('--T', type=int, default=1000)
    parser.add_argument('--beta', type=float, default=0.01)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--diminishing', action='store_true')
    parser.add_argument('--no-diminishing', dest='diminishing', action='store_false')
    parser.set_defaults(diminishing=True)
    parser.add_argument('--csv-dir', type=str, default=None)
    parser.add_argument('--sample-every', type=int, default=10)
    parser.add_argument('--no-cvxpy', action='store_true', help='Disable CvxpyLayer (force fallback path)')
    parser.add_argument('--simple-grad', action='store_true', help='Use simple upper gradient; disable FD fallback')
    parser.add_argument('--mu-scale', type=float, default=1.0, help='Scale factor for mu_F in diminishing schedule')
    parser.add_argument('--cvxpy-hiacc', action='store_true', help='Use high-accuracy CVXPY for lower-level solves')
    parser.add_argument('--plot-name', type=str, default='ssigd_stable_final.png', help='Output plot filename')
    parser.add_argument('--ll-steps', type=int, default=30, help='Unrolled LL-PGD steps for autodiff hypergradient')
    parser.add_argument('--ll-step-size', type=float, default=2e-2, help='Step size for unrolled LL-PGD')
    parser.add_argument('--oscillation-detection', action='store_true', help='Enable oscillation detection and auto-switching')
    parser.add_argument('--no-oscillation-detection', dest='oscillation_detection', action='store_false')
    parser.set_defaults(oscillation_detection=True)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    try:
        np.random.seed(args.seed)
    except Exception:
        pass

    problem = StronglyConvexBilevelProblem(dim=args.dim, num_constraints=args.constraints)
    ssigd = CorrectSSIGD(problem)
    if args.no_cvxpy:
        ssigd._layer = None
    if args.simple_grad:
        ssigd.use_fd_fallback = False
    if args.cvxpy_hiacc:
        ssigd.use_cvxpy_hiacc = True
    ssigd.ll_steps = args.ll_steps
    ssigd.ll_step_size = args.ll_step_size

    log_csv = None
    if args.csv_dir:
        os.makedirs(args.csv_dir, exist_ok=True)
        log_csv = os.path.join(args.csv_dir, 'iter_metrics.csv')

    x_final, losses, grad_norms = ssigd.solve(
        T=args.T, beta=args.beta, diminishing=args.diminishing, log_csv=log_csv, sample_every=args.sample_every, mu_scale=args.mu_scale,
        oscillation_detection=args.oscillation_detection, auto_switch=True
    )
    print(f"Final UL loss: {losses[-1]:.6f}, Final grad norm: {grad_norms[-1]:.6f}")

    # Generate plots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    ax1.plot(losses)
    ax1.set_title('SSIGD UL Loss')
    ax1.set_xlabel('Iter')
    ax1.set_ylabel('F(x)')
    ax1.grid(True, alpha=0.3)

    ax2.plot(grad_norms)
    ax2.set_title('SSIGD ||∇F||')
    ax2.set_xlabel('Iter')
    ax2.set_ylabel('Norm')
    ax2.set_yscale('linear')
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(args.plot_name, dpi=300, bbox_inches='tight')
    print(f"Saved plot to {args.plot_name}")

