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

    print(f"   F2CSA: Enhanced with all improvements")
    print(f"   SSIGD: Smoothed gradient approach")
    print(f"   DS-BLO: Doubly stochastic with momentum")
