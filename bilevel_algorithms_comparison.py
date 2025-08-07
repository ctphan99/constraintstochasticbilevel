import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class StronglyConvexBilevelProblem:
    """
    Strongly convex constrained bilevel optimization problem for fair algorithm comparison
    Based on working_bilevel_implementation.py with enforced strong convexity
    
    Upper level: min_x F(x) = f(x, y*(x))
    Lower level: y*(x) ∈ argmin_y g(x,y) s.t. h(x,y) ≤ 0
    
    where:
    - f(x,y) = 0.5 * (x - x_target)^T Q_upper (x - x_target) + c_upper^T y + noise
    - g(x,y) = 0.5 * y^T Q_lower y + (c_lower + P^T x)^T y + noise  
    - h(x,y) = Ax - By - b ≤ 0 (linear constraints)
    """
    
    def __init__(self, dim: int = 100, num_constraints: int = 3, noise_std: float = 0.01, device: str = 'cpu', seed: int = 42):
        self.dim = dim
        self.num_constraints = num_constraints
        self.noise_std = noise_std
        self.device = device
        
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        # STRONG CONVEXITY: Critical for F2CSA
        # Upper level parameters with strong convexity
        noise_scale = 0.01 / np.sqrt(dim)
        self.Q_upper = torch.randn(dim, dim, device=device) * noise_scale
        self.Q_upper = self.Q_upper + self.Q_upper.T  # Symmetric
        self.Q_upper += torch.eye(dim, device=device) * 2.0  # Strong convexity
        
        # Lower level parameters with strong convexity  
        self.Q_lower = torch.randn(dim, dim, device=device) * noise_scale
        self.Q_lower = self.Q_lower + self.Q_lower.T  # Symmetric
        self.Q_lower += torch.eye(dim, device=device) * 2.0  # Strong convexity
        
        # Other parameters
        param_scale = 0.1 / np.sqrt(dim)
        self.c_upper = torch.randn(dim, device=device) * param_scale
        self.c_lower = torch.randn(dim, device=device) * param_scale
        self.P = torch.randn(dim, dim, device=device) * param_scale  # Coupling matrix
        self.x_target = torch.randn(dim, device=device) * 0.1
        
        # Linear constraints: h(x,y) = Ax - By - b ≤ 0
        constraint_scale = 0.1 / np.sqrt(dim)
        self.A = torch.randn(num_constraints, dim, device=device) * constraint_scale
        self.B = torch.randn(num_constraints, dim, device=device) * constraint_scale
        self.b = torch.randn(num_constraints, device=device) * 0.1
        
        # Ensure constraints are feasible
        self.b = self.b + torch.abs(self.b) * 0.5
        
        # Verify strong convexity
        upper_eigenvals = torch.linalg.eigvals(self.Q_upper).real
        lower_eigenvals = torch.linalg.eigvals(self.Q_lower).real
        
        print(f"📊 Strongly Convex Bilevel Problem (dim={dim}, constraints={num_constraints})")
        print(f"✅ Upper level strong convexity: λ_min={upper_eigenvals.min():.3f}, λ_max={upper_eigenvals.max():.3f}")
        print(f"✅ Lower level strong convexity: λ_min={lower_eigenvals.min():.3f}, λ_max={lower_eigenvals.max():.3f}")
        print(f"✅ Condition numbers: Upper={upper_eigenvals.max()/upper_eigenvals.min():.2f}, Lower={lower_eigenvals.max()/lower_eigenvals.min():.2f}")
        
    def upper_objective(self, x: torch.Tensor, y: torch.Tensor, add_noise: bool = True) -> torch.Tensor:
        """Upper level objective with optional noise"""
        term1 = 0.5 * (x - self.x_target) @ self.Q_upper @ (x - self.x_target)
        term2 = self.c_upper @ y
        
        if add_noise:
            noise = torch.randn_like(x) * self.noise_std
            return term1 + term2 + noise.sum()
        return term1 + term2
    
    def lower_objective(self, x: torch.Tensor, y: torch.Tensor, add_noise: bool = True) -> torch.Tensor:
        """Lower level objective with optional noise"""
        term1 = 0.5 * y @ self.Q_lower @ y
        term2 = (self.c_lower + self.P.T @ x) @ y
        
        if add_noise:
            noise = torch.randn_like(y) * self.noise_std
            return term1 + term2 + noise.sum()
        return term1 + term2
    
    def constraints(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Linear constraints h(x,y) = Ax - By - b"""
        return self.A @ x - self.B @ y - self.b
    
    def solve_lower_level(self, x: torch.Tensor, max_iter: int = 300, tol: float = 1e-6) -> Tuple[torch.Tensor, Dict]:
        """Solve constrained lower level problem using penalty method"""
        x_det = x.detach()
        y = torch.randn(self.dim, device=self.device) * 0.1
        y.requires_grad_(True)
        lam = torch.zeros(self.num_constraints, device=self.device)
        lam.requires_grad_(True)
        
        optimizer = torch.optim.Adam([y, lam], lr=0.01)
        
        for i in range(max_iter):
            optimizer.zero_grad()
            
            # Lower level objective
            g_val = self.lower_objective(x_det, y, add_noise=False)
            
            # Constraint handling
            h_val = self.constraints(x_det, y)
            penalty = 0.5 * 10.0 * torch.sum(torch.clamp(h_val, min=0)**2)
            
            # Lagrangian
            L = g_val + torch.sum(lam * h_val) + penalty
            L.backward()
            optimizer.step()
            
            # Project multipliers
            with torch.no_grad():
                lam.clamp_(min=0)
            
            # Check convergence
            if i % 50 == 0:
                grad_norm = torch.norm(torch.cat([y.grad, lam.grad]))
                if grad_norm < tol:
                    break
        
        constraint_viol = float(torch.norm(torch.clamp(self.constraints(x_det, y), min=0)))
        
        info = {
            'iterations': i + 1,
            'converged': grad_norm < tol,
            'constraint_violation': constraint_viol
        }
        
        return y.detach(), info
    
    def true_bilevel_objective(self, x: torch.Tensor) -> torch.Tensor:
        """Compute true bilevel objective F(x) = f(x, y*(x))"""
        y_star, _ = self.solve_lower_level(x)
        return self.upper_objective(x, y_star, add_noise=False)
    
    def compute_gap(self, x: torch.Tensor) -> float:
        """Compute optimality gap as gradient norm ||∇F(x)||"""
        x_copy = x.clone().requires_grad_(True)
        obj = self.true_bilevel_objective(x_copy)
        grad = torch.autograd.grad(obj, x_copy)[0]
        return float(torch.norm(grad))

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

def run_comprehensive_comparison():
    """Run comprehensive comparison of F2CSA, SSIGD, and DS-BLO"""
    print("🔬 COMPREHENSIVE BILEVEL OPTIMIZATION COMPARISON")
    print("=" * 60)
    print("Algorithms: F2CSA (Enhanced) | SSIGD | DS-BLO")
    print("Problem: Strongly Convex Constrained Bilevel Optimization")
    print("=" * 60)

    # Create strongly convex problem
    device = 'cpu'  # Use CPU for stability
    problem = StronglyConvexBilevelProblem(dim=100, num_constraints=3, device=device, seed=42)

    # Algorithm configurations
    algorithms = {
        'F2CSA': {'class': F2CSA, 'params': {'N_g': 5, 'alpha': 0.3}},
        'SSIGD': {'class': SSIGD, 'params': {'smoothing_samples': 5, 'epsilon': 0.01}},
        'DS-BLO': {'class': DSBLO, 'params': {'momentum': 0.9, 'sigma': 0.01}}
    }

    results = {}
    comparison_data = []

    # Run each algorithm
    for alg_name, alg_config in algorithms.items():
        print(f"\n🧪 Running {alg_name}")
        print("-" * 40)

        # Reset random seed for fair comparison
        torch.manual_seed(42)
        np.random.seed(42)

        # Create algorithm instance
        algorithm = alg_config['class'](problem, **alg_config['params'])

        # Run optimization
        result = algorithm.optimize(max_iterations=1000, convergence_threshold=0.1)
        results[alg_name] = result

        # Add to comparison data
        comparison_data.append({
            'Algorithm': alg_name,
            'Final_Objective': result['final_objective'],
            'Final_Gap': result['final_gap'],
            'Best_Gap': result['best_gap'],
            'Objective_Improvement': result['objective_improvement'],
            'Total_Iterations': result['total_iterations'],
            'Total_Time': result['total_time'],
            'Converged': result['converged'],
            'Emergency_Resets': result.get('emergency_resets', 0)
        })

        print(f"📊 {alg_name} Results:")
        print(f"   Final objective: {result['final_objective']:.6f}")
        print(f"   Final gap: {result['final_gap']:.6f}")
        print(f"   Best gap: {result['best_gap']:.6f}")
        print(f"   Iterations: {result['total_iterations']}")
        print(f"   Time: {result['total_time']:.2f}s")
        print(f"   Converged: {'✅ YES' if result['converged'] else '❌ NO'}")
        if 'emergency_resets' in result:
            print(f"   Emergency resets: {result['emergency_resets']}")

    # Create comparison DataFrame
    df = pd.DataFrame(comparison_data)
    df.to_csv('bilevel_algorithms_comparison.csv', index=False)

    print(f"\n🏆 COMPREHENSIVE COMPARISON RESULTS")
    print("=" * 80)
    print(df.to_string(index=False))

    # Find best performers
    best_gap = df.loc[df['Best_Gap'].idxmin()]
    best_time = df.loc[df['Total_Time'].idxmin()]
    most_stable = df.loc[df['Emergency_Resets'].idxmin()]

    print(f"\n🥇 PERFORMANCE RANKINGS:")
    print(f"Best Gap: {best_gap['Algorithm']} (gap={best_gap['Best_Gap']:.6f})")
    print(f"Fastest: {best_time['Algorithm']} (time={best_time['Total_Time']:.2f}s)")
    print(f"Most Stable: {most_stable['Algorithm']} (resets={most_stable['Emergency_Resets']})")

    # Create comprehensive plots
    create_comparison_plots(results)

    return results, df

def create_comparison_plots(results):
    """Create comprehensive comparison plots"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Bilevel Optimization Algorithms Comparison', fontsize=16, fontweight='bold')

    colors = {'F2CSA': 'blue', 'SSIGD': 'green', 'DS-BLO': 'red'}

    # Plot 1: Gap convergence
    ax1 = axes[0, 0]
    for alg_name, result in results.items():
        history = result['history']
        iterations = [h['iteration'] for h in history]
        gaps = [h['gap'] for h in history]
        ax1.semilogy(iterations, gaps, color=colors[alg_name], linewidth=2, label=alg_name)

    ax1.axhline(y=0.1, color='black', linestyle='--', alpha=0.7, label='Convergence Threshold')
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('Gap (||∇F||)')
    ax1.set_title('Gap Convergence (Log Scale)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Objective convergence
    ax2 = axes[0, 1]
    for alg_name, result in results.items():
        history = result['history']
        iterations = [h['iteration'] for h in history]
        objectives = [h['bilevel_objective'] for h in history]
        ax2.plot(iterations, objectives, color=colors[alg_name], linewidth=2, label=alg_name)

    ax2.set_xlabel('Iteration')
    ax2.set_ylabel('Bilevel Objective')
    ax2.set_title('Objective Convergence')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Plot 3: Time-based convergence
    ax3 = axes[0, 2]
    for alg_name, result in results.items():
        history = result['history']
        times = [h['time'] for h in history]
        gaps = [h['gap'] for h in history]
        ax3.semilogy(times, gaps, color=colors[alg_name], linewidth=2, label=alg_name)

    ax3.axhline(y=0.1, color='black', linestyle='--', alpha=0.7, label='Convergence Threshold')
    ax3.set_xlabel('Time (seconds)')
    ax3.set_ylabel('Gap (||∇F||)')
    ax3.set_title('Time-based Convergence')
    ax3.legend()
    ax3.grid(True, alpha=0.3)

    # Plot 4: Constraint violation
    ax4 = axes[1, 0]
    for alg_name, result in results.items():
        history = result['history']
        iterations = [h['iteration'] for h in history]
        violations = [h['constraint_violation'] for h in history]
        ax4.plot(iterations, violations, color=colors[alg_name], linewidth=2, label=alg_name)

    ax4.set_xlabel('Iteration')
    ax4.set_ylabel('Constraint Violation')
    ax4.set_title('Constraint Satisfaction')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    # Plot 5: Final performance comparison
    ax5 = axes[1, 1]
    algorithms = list(results.keys())
    final_gaps = [results[alg]['final_gap'] for alg in algorithms]
    bars = ax5.bar(algorithms, final_gaps, color=[colors[alg] for alg in algorithms], alpha=0.7)

    ax5.set_ylabel('Final Gap')
    ax5.set_title('Final Gap Comparison')
    ax5.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for bar, gap in zip(bars, final_gaps):
        ax5.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(final_gaps)*0.01,
                f'{gap:.4f}', ha='center', va='bottom', fontweight='bold')

    # Plot 6: Convergence rate comparison
    ax6 = axes[1, 2]
    convergence_rates = []
    for alg in algorithms:
        history = results[alg]['history']
        initial_gap = history[0]['gap']
        final_gap = results[alg]['final_gap']
        rate = (initial_gap - final_gap) / initial_gap * 100
        convergence_rates.append(rate)

    bars = ax6.bar(algorithms, convergence_rates, color=[colors[alg] for alg in algorithms], alpha=0.7)
    ax6.set_ylabel('Gap Reduction (%)')
    ax6.set_title('Convergence Rate Comparison')
    ax6.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for bar, rate in zip(bars, convergence_rates):
        ax6.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(convergence_rates)*0.01,
                f'{rate:.1f}%', ha='center', va='bottom', fontweight='bold')

    plt.tight_layout()
    plt.savefig('bilevel_algorithms_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == "__main__":
    results, comparison_df = run_comprehensive_comparison()

    print(f"\n✅ Comprehensive comparison complete!")
    print(f"Files generated:")
    print(f"  - bilevel_algorithms_comparison.csv")
    print(f"  - bilevel_algorithms_comparison.png")
    print(f"\n🎯 All algorithms tested with strongly convex problem setup!")
    print(f"   F2CSA: Enhanced with all improvements")
    print(f"   SSIGD: Smoothed gradient approach")
    print(f"   DS-BLO: Doubly stochastic with momentum")
