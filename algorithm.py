
class F2CSA:
    """F2CSA with all enhancements from successful configuration"""
    
    def __init__(self, problem: StronglyConvexBilevelProblem, N_g: int = 5, alpha: float = 0.3):
        self.problem = problem
        self.N_g = N_g
        self.device = problem.device
        
        # Initialize variables
        self.x = torch.randn(problem.dim, device=self.device) * 0.1
        self.x.requires_grad_(True)
        
        # Linear penalty scaling (SUCCESSFUL configuration)
        self.alpha = alpha
        self.alpha1 = alpha      # α₁ = α
        self.alpha2 = alpha**2   # α₂ = α²
        self.alpha_base = alpha
        
        # Emergency protocols
        self.emergency_resets = 0
        self.max_emergency_resets = 3
        self.divergence_threshold = 100.0
        
        # Convergence acceleration
        self.momentum_beta = 0.9
        self.momentum_x = torch.zeros_like(self.x)
        self.adaptive_lr = 0.01
        
        # Optimizer
        self.optimizer = torch.optim.Adam([self.x], lr=self.adaptive_lr)
        
        print(f"🔧 F2CSA initialized: N_g={N_g}, α={alpha} (SUCCESSFUL config)")
        
    def compute_hypergradient(self, x: torch.Tensor) -> torch.Tensor:
        """Compute hypergradient with N_g samples"""
        gradients = []
        
        for _ in range(self.N_g):
            y_star, _ = self.problem.solve_lower_level(x)
            
            x_copy = x.clone().requires_grad_(True)
            f_val = self.problem.upper_objective(x_copy, y_star, add_noise=False)
            h_val = self.problem.constraints(x_copy, y_star)
            
            # Linear penalty scaling (STABLE)
            penalty1 = self.alpha1 * torch.sum(torch.clamp(h_val, min=0))
            penalty2 = 0.5 * self.alpha2 * torch.sum(torch.clamp(h_val, min=0)**2)
            
            L_penalty = f_val + penalty1 + penalty2
            grad = torch.autograd.grad(L_penalty, x_copy, create_graph=False)[0]
            gradients.append(grad)
        
        return torch.mean(torch.stack(gradients), dim=0)
    
    def emergency_protocol(self, grad_norm: float) -> bool:
        """Emergency protocol for divergence detection"""
        if grad_norm > self.divergence_threshold and self.emergency_resets < self.max_emergency_resets:
            self.emergency_resets += 1
            self.alpha1 = self.alpha_base * 0.5
            self.alpha2 = (self.alpha_base * 0.5)**2
            self.momentum_x.zero_()
            self.adaptive_lr = max(self.adaptive_lr * 0.5, 0.001)
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = self.adaptive_lr
            return True
        return False
    
    def adaptive_penalty_tuning(self, constraint_violation: float):
        """Adaptive penalty tuning in [0.2, 0.4] range"""
        if constraint_violation > 0.1:
            self.alpha1 = min(self.alpha1 * 1.05, 0.4)
            self.alpha2 = min(self.alpha2 * 1.05, 0.4**2)
        elif constraint_violation < 0.01:
            self.alpha1 = max(self.alpha1 * 0.98, 0.2)
            self.alpha2 = max(self.alpha2 * 0.98, 0.2**2)
    
    def optimize(self, max_iterations: int = 1000, convergence_threshold: float = 0.1) -> Dict:
        """Run F2CSA optimization"""
        start_time = time.time()
        history = []
        
        initial_obj = float(self.problem.true_bilevel_objective(self.x))
        best_gap = float('inf')
        
        for iteration in range(max_iterations):
            # Compute hypergradient
            hypergradient = self.compute_hypergradient(self.x)
            grad_norm = float(torch.norm(hypergradient))
            
            # Emergency protocol
            emergency_triggered = self.emergency_protocol(grad_norm)
            if emergency_triggered:
                hypergradient = self.compute_hypergradient(self.x)
                grad_norm = float(torch.norm(hypergradient))
            
            # Get current metrics
            _, ll_info = self.problem.solve_lower_level(self.x)
            self.adaptive_penalty_tuning(ll_info['constraint_violation'])
            
            # Compute gap and objective
            bilevel_obj = float(self.problem.true_bilevel_objective(self.x))
            gap = self.problem.compute_gap(self.x)
            best_gap = min(best_gap, gap)
            
            # Store history
            history.append({
                'iteration': iteration,
                'bilevel_objective': bilevel_obj,
                'gap': gap,
                'gradient_norm': grad_norm,
                'constraint_violation': ll_info['constraint_violation'],
                'alpha1': self.alpha1,
                'alpha2': self.alpha2,
                'emergency_resets': self.emergency_resets,
                'time': time.time() - start_time
            })
            
            # Progress reporting
            if iteration % 100 == 0:
                print(f"  F2CSA Iter {iteration:4d}: F(x)={bilevel_obj:8.4f}, Gap={gap:8.6f}, α₁={self.alpha1:.3f}")
            
            # Convergence check
            if gap < convergence_threshold:
                print(f"✅ F2CSA converged at iteration {iteration}: Gap = {gap:.6f}")
                break
            
            # Momentum-based update
            self.momentum_x = self.momentum_beta * self.momentum_x + (1 - self.momentum_beta) * hypergradient
            
            # Optimization step with gradient clipping
            self.optimizer.zero_grad()
            self.x.grad = self.momentum_x
            
            max_grad_norm = 10.0 if self.emergency_resets == 0 else 5.0
            effective_grad_norm = float(torch.norm(self.momentum_x))
            if effective_grad_norm > max_grad_norm:
                self.x.grad = self.x.grad * (max_grad_norm / effective_grad_norm)
            
            self.optimizer.step()
        
        total_time = time.time() - start_time
        
        return {
            'algorithm': 'F2CSA',
            'final_objective': bilevel_obj,
            'final_gap': gap,
            'best_gap': best_gap,
            'initial_objective': initial_obj,
            'objective_improvement': bilevel_obj - initial_obj,
            'emergency_resets': self.emergency_resets,
            'total_iterations': iteration + 1,
            'total_time': total_time,
            'converged': gap < convergence_threshold,
            'history': history
        }

class SSIGD:
    """SSIGD (Stochastic Subsampled Inexact Gradient Descent) Algorithm"""

    def __init__(self, problem: StronglyConvexBilevelProblem, smoothing_samples: int = 5, epsilon: float = 0.01):
        self.problem = problem
        self.smoothing_samples = smoothing_samples
        self.epsilon = epsilon
        self.device = problem.device

        # Initialize variables
        self.x = torch.randn(problem.dim, device=self.device) * 0.1
        self.x.requires_grad_(True)

        # Optimizer
        self.optimizer = torch.optim.Adam([self.x], lr=0.01)

        print(f"🔧 SSIGD initialized: samples={smoothing_samples}, ε={epsilon}")

    def compute_smoothed_gradient(self, x: torch.Tensor) -> torch.Tensor:
        """Compute smoothed gradient using multiple samples"""
        gradients = []

        for _ in range(self.smoothing_samples):
            # Add smoothing noise
            x_smooth = x + torch.randn_like(x) * self.epsilon

            # Solve lower level
            y_star, _ = self.problem.solve_lower_level(x_smooth)

            # Compute gradient
            x_copy = x_smooth.clone().requires_grad_(True)
            obj = self.problem.upper_objective(x_copy, y_star, add_noise=False)
            grad = torch.autograd.grad(obj, x_copy)[0]
            gradients.append(grad)

        return torch.mean(torch.stack(gradients), dim=0)

    def optimize(self, max_iterations: int = 1000, convergence_threshold: float = 0.1) -> Dict:
        """Run SSIGD optimization"""
        start_time = time.time()
        history = []

        initial_obj = float(self.problem.true_bilevel_objective(self.x))
        best_gap = float('inf')

        for iteration in range(max_iterations):
            # Compute smoothed gradient
            gradient = self.compute_smoothed_gradient(self.x)
            grad_norm = float(torch.norm(gradient))

            # Get current metrics
            _, ll_info = self.problem.solve_lower_level(self.x)
            bilevel_obj = float(self.problem.true_bilevel_objective(self.x))
            gap = self.problem.compute_gap(self.x)
            best_gap = min(best_gap, gap)

            # Store history
            history.append({
                'iteration': iteration,
                'bilevel_objective': bilevel_obj,
                'gap': gap,
                'gradient_norm': grad_norm,
                'constraint_violation': ll_info['constraint_violation'],
                'time': time.time() - start_time
            })

            # Progress reporting
            if iteration % 100 == 0:
                print(f"  SSIGD Iter {iteration:4d}: F(x)={bilevel_obj:8.4f}, Gap={gap:8.6f}")

            # Convergence check
            if gap < convergence_threshold:
                print(f"✅ SSIGD converged at iteration {iteration}: Gap = {gap:.6f}")
                break

            # Optimization step
            self.optimizer.zero_grad()
            self.x.grad = gradient
            self.optimizer.step()

        total_time = time.time() - start_time

        return {
            'algorithm': 'SSIGD',
            'final_objective': bilevel_obj,
            'final_gap': gap,
            'best_gap': best_gap,
            'initial_objective': initial_obj,
            'objective_improvement': bilevel_obj - initial_obj,
            'total_iterations': iteration + 1,
            'total_time': total_time,
            'converged': gap < convergence_threshold,
            'history': history
        }

class DSBLO:
    """DS-BLO (Doubly Stochastic Bilevel Optimization) Algorithm"""

    def __init__(self, problem: StronglyConvexBilevelProblem, momentum: float = 0.9, sigma: float = 0.01):
        self.problem = problem
        self.momentum = momentum
        self.sigma = sigma
        self.device = problem.device

        # Initialize variables
        self.x = torch.randn(problem.dim, device=self.device) * 0.1
        self.x.requires_grad_(True)

        # Momentum terms
        self.momentum_x = torch.zeros_like(self.x)

        # Optimizer
        self.optimizer = torch.optim.Adam([self.x], lr=0.01)

        print(f"🔧 DS-BLO initialized: momentum={momentum}, σ={sigma}")

    def compute_perturbed_gradient(self, x: torch.Tensor) -> torch.Tensor:
        """Compute gradient with stochastic perturbation"""
        # Add perturbation
        q = torch.randn(self.problem.dim, device=self.device) * self.sigma

        # Solve lower level
        y_star, _ = self.problem.solve_lower_level(x)

        # Compute perturbed objective
        x_copy = x.clone().requires_grad_(True)
        obj = self.problem.upper_objective(x_copy, y_star, add_noise=False) + torch.sum(q * y_star)

        # Compute gradient
        grad = torch.autograd.grad(obj, x_copy)[0]
        return grad

    def optimize(self, max_iterations: int = 1000, convergence_threshold: float = 0.1) -> Dict:
        """Run DS-BLO optimization"""
        start_time = time.time()
        history = []

        initial_obj = float(self.problem.true_bilevel_objective(self.x))
        best_gap = float('inf')

        for iteration in range(max_iterations):
            # Compute perturbed gradient
            gradient = self.compute_perturbed_gradient(self.x)
            grad_norm = float(torch.norm(gradient))

            # Get current metrics
            _, ll_info = self.problem.solve_lower_level(self.x)
            bilevel_obj = float(self.problem.true_bilevel_objective(self.x))
            gap = self.problem.compute_gap(self.x)
            best_gap = min(best_gap, gap)

            # Store history
            history.append({
                'iteration': iteration,
                'bilevel_objective': bilevel_obj,
                'gap': gap,
                'gradient_norm': grad_norm,
                'constraint_violation': ll_info['constraint_violation'],
                'time': time.time() - start_time
            })

            # Progress reporting
            if iteration % 100 == 0:
                print(f"  DS-BLO Iter {iteration:4d}: F(x)={bilevel_obj:8.4f}, Gap={gap:8.6f}")

            # Convergence check
            if gap < convergence_threshold:
                print(f"✅ DS-BLO converged at iteration {iteration}: Gap = {gap:.6f}")
                break

            # Momentum update
            self.momentum_x = self.momentum * self.momentum_x + (1 - self.momentum) * gradient

            # Optimization step
            self.optimizer.zero_grad()
            self.x.grad = self.momentum_x
            self.optimizer.step()

        total_time = time.time() - start_time

        return {
            'algorithm': 'DS-BLO',
            'final_objective': bilevel_obj,
            'final_gap': gap,
            'best_gap': best_gap,
            'initial_objective': initial_obj,
            'objective_improvement': bilevel_obj - initial_obj,
            'total_iterations': iteration + 1,
            'total_time': total_time,
            'converged': gap < convergence_threshold,
            'history': history
        }
