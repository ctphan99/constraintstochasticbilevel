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
