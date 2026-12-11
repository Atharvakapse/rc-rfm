"""
Conditional Flow Matching trainer for regime-conditional covariance estimation.

Implements the DiffeoCFM pipeline:
1. Map SPD matrices to tangent space via matlog
2. Run flow matching in flat (Euclidean) space
3. Map back to SPD via matexp

Supports:
- Linear interpolation (OT paths)
- Mini-batch optimal transport coupling
- Classifier-free guidance for regime conditioning
- ODE integration for sampling
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Optional, Tuple, Dict, Callable
from tqdm import tqdm
import math

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from spd_utils import mat_log_spd, mat_exp_spd, sym_to_vec, vec_to_sym, is_spd
from models.velocity_net import VelocityNet


class ConditionalFlowMatcher:
    """
    Conditional Flow Matching with DiffeoCFM pullback for SPD matrices.
    
    The key insight (Collas et al., NeurIPS 2025): flow matching under the 
    Log-Euclidean metric on the SPD manifold is isometrically equivalent to 
    Euclidean flow matching on log-mapped data. So we:
    
    1. Map SPD matrices X to log-space: X̃ = log(X) ∈ Sym(d)
    2. Train a flow matching model in Sym(d) (flat Euclidean)
    3. Map predictions back: X̂ = exp(X̃̂) ∈ S++^d (guaranteed SPD)
    """
    
    def __init__(
        self,
        sigma: float = 0.0,
        ot_method: str = 'none',  # 'none' or 'exact'
    ):
        """
        Args:
            sigma: noise level for the interpolation path (0 = deterministic OT path)
            ot_method: 'none' for independent coupling, 'exact' for mini-batch OT
        """
        self.sigma = sigma
        self.ot_method = ot_method
    
    def sample_location_and_conditional_flow(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample time t, interpolated location x_t, and target velocity u_t.
        
        Uses linear interpolation (OT path):
            x_t = (1 - t) * x0 + t * x1 + sigma * noise
            u_t = x1 - x0
        
        Args:
            x0: (batch, dim) source samples (in log-space, vectorized)
            x1: (batch, dim) target samples (in log-space, vectorized)
            
        Returns:
            t: (batch, 1) sampled times
            x_t: (batch, dim) interpolated locations
            u_t: (batch, dim) target velocities
        """
        batch = x0.shape[0]
        t = torch.rand(batch, 1, device=x0.device)
        
        # Linear interpolation (optimal transport path)
        x_t = (1 - t) * x0 + t * x1
        
        # Add noise if sigma > 0
        if self.sigma > 0:
            noise = torch.randn_like(x_t) * self.sigma
            # Scale noise to vanish at t=0 and t=1
            noise_scale = torch.sqrt(t * (1 - t) + 1e-8)
            x_t = x_t + noise_scale * noise
        
        # Target velocity is always x1 - x0 for linear interpolation
        u_t = x1 - x0
        
        return t, x_t, u_t
    
    def compute_ot_coupling(
        self, 
        x0: torch.Tensor, 
        x1: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute mini-batch optimal transport coupling.
        
        Rearranges x0 and x1 within a mini-batch so that pairs
        are matched by OT, producing straighter flow trajectories.
        
        Args:
            x0: (batch, dim) source samples
            x1: (batch, dim) target samples
            
        Returns:
            x0_coupled: (batch, dim) rearranged source
            x1_coupled: (batch, dim) rearranged target
        """
        if self.ot_method == 'none':
            return x0, x1
        
        # Compute pairwise cost matrix (squared Euclidean)
        cost = torch.cdist(x0, x1, p=2) ** 2  # (batch, batch)
        
        try:
            import ot as pot
            # Solve OT with POT library
            cost_np = cost.detach().cpu().numpy()
            n = cost_np.shape[0]
            a = np.ones(n) / n
            b = np.ones(n) / n
            
            import numpy as np
            plan = pot.emd(a, b, cost_np)
            
            # Extract permutation from OT plan
            indices = plan.argmax(axis=1)
            x1_coupled = x1[torch.tensor(indices, device=x1.device)]
            return x0, x1_coupled
            
        except ImportError:
            # Fallback: greedy nearest-neighbor matching
            indices = torch.argmin(cost, dim=1)
            return x0, x1[indices]


class RCRFMTrainer:
    """
    Regime-Conditional Riemannian Flow Matching trainer.
    
    End-to-end training pipeline:
    1. Receive (x0_spd, x1_spd, regime_labels)
    2. Map to log-space and vectorize
    3. Train velocity network via CFM loss
    4. Sample by integrating ODE in log-space, then matexp back to SPD
    """
    
    def __init__(
        self,
        model: VelocityNet,
        d: int,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        sigma: float = 0.0,
        ot_coupling: bool = False,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    ):
        """
        Args:
            model: VelocityNet instance
            d: matrix dimension (covariances are d×d)
            lr: learning rate
            weight_decay: AdamW weight decay
            sigma: interpolation noise level
            ot_coupling: whether to use mini-batch OT coupling
            device: torch device
        """
        self.model = model.to(device)
        self.d = d
        self.device = device
        
        self.optimizer = optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=200, eta_min=lr * 0.01
        )
        
        self.flow_matcher = ConditionalFlowMatcher(
            sigma=sigma,
            ot_method='exact' if ot_coupling else 'none',
        )
        
        self.train_losses: list = []
    
    def _spd_to_vec(self, X: torch.Tensor) -> torch.Tensor:
        """Map SPD matrices to vectorized log-space."""
        log_X = mat_log_spd(X)  # (batch, d, d) -> (batch, d, d)
        return sym_to_vec(log_X)  # (batch, d, d) -> (batch, d*(d+1)//2)
    
    def _vec_to_spd(self, v: torch.Tensor) -> torch.Tensor:
        """Map vectorized log-space back to SPD matrices."""
        log_X = vec_to_sym(v, self.d)  # (batch, d*(d+1)//2) -> (batch, d, d)
        return mat_exp_spd(log_X)  # (batch, d, d) -> (batch, d, d) SPD
    
    def train_step(
        self,
        x0_spd: torch.Tensor,
        x1_spd: torch.Tensor,
        regime_labels: torch.Tensor,
    ) -> float:
        """
        Single training step.
        
        Args:
            x0_spd: (batch, d, d) source SPD matrices (reference distribution)
            x1_spd: (batch, d, d) target SPD matrices (regime-specific covariances)
            regime_labels: (batch,) integer regime labels
            
        Returns:
            loss value (float)
        """
        self.model.train()
        
        # Move to device
        x0_spd = x0_spd.to(self.device)
        x1_spd = x1_spd.to(self.device)
        regime_labels = regime_labels.to(self.device)
        
        # Map to vectorized log-space
        x0_vec = self._spd_to_vec(x0_spd)  # (batch, input_dim)
        x1_vec = self._spd_to_vec(x1_spd)  # (batch, input_dim)
        
        # Optional OT coupling
        x0_vec, x1_vec = self.flow_matcher.compute_ot_coupling(x0_vec, x1_vec)
        
        # Sample interpolation
        t, x_t, u_t = self.flow_matcher.sample_location_and_conditional_flow(
            x0_vec, x1_vec
        )
        
        # Predict velocity (with CFG dropout during training)
        v_pred = self.model(
            t=t.squeeze(-1),  # (batch,)
            x=x_t,            # (batch, input_dim)
            regime=regime_labels,
            use_cfg_dropout=True,
        )
        
        # Flow matching loss: ||v_θ(t, x_t, regime) - u_t||²
        loss = torch.mean((v_pred - u_t) ** 2)
        
        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        
        self.optimizer.step()
        
        return loss.item()
    
    def train_epoch(self, dataloader: DataLoader) -> float:
        """
        Train for one epoch.
        
        Args:
            dataloader: yields (x0_spd, x1_spd, regime_labels) batches
            
        Returns:
            average loss for the epoch
        """
        epoch_losses = []
        
        for batch in dataloader:
            x0_spd, x1_spd, regime_labels = batch
            loss = self.train_step(x0_spd, x1_spd, regime_labels)
            epoch_losses.append(loss)
            self.train_losses.append(loss)
        
        self.scheduler.step()
        return sum(epoch_losses) / len(epoch_losses)
    
    @torch.no_grad()
    def sample(
        self,
        x0_spd: torch.Tensor,
        regime_labels: torch.Tensor,
        n_steps: int = 50,
        guidance_scale: float = 1.0,
    ) -> torch.Tensor:
        """
        Generate covariance matrices by integrating the learned ODE.
        
        Euler integration in log-space:
            x̃_{k+1} = x̃_k + (1/N) * v_θ(t_k, x̃_k, regime)
        
        Then map back to SPD:
            X̂ = exp(x̃_N)
        
        Args:
            x0_spd: (batch, d, d) initial SPD matrices (reference distribution)
            regime_labels: (batch,) target regime labels
            n_steps: number of Euler integration steps
            guidance_scale: classifier-free guidance weight (1.0 = no guidance)
            
        Returns:
            (batch, d, d) predicted SPD covariance matrices
        """
        self.model.eval()
        
        x0_spd = x0_spd.to(self.device)
        regime_labels = regime_labels.to(self.device)
        
        # Map to vectorized log-space
        x_t = self._spd_to_vec(x0_spd)  # (batch, input_dim)
        
        dt = 1.0 / n_steps
        
        for k in range(n_steps):
            t_k = torch.full(
                (x_t.shape[0],), k * dt, device=self.device
            )
            
            if guidance_scale != 1.0:
                # Classifier-free guidance
                v = self.model.forward_cfg(
                    t=t_k, x=x_t, regime=regime_labels,
                    guidance_scale=guidance_scale,
                )
            else:
                v = self.model(
                    t=t_k, x=x_t, regime=regime_labels,
                    use_cfg_dropout=False,
                )
            
            x_t = x_t + dt * v
        
        # Map back to SPD
        return self._vec_to_spd(x_t)
    
    @torch.no_grad()
    def sample_multiple(
        self,
        x0_spd: torch.Tensor,
        regime_labels: torch.Tensor,
        n_samples: int = 10,
        n_steps: int = 50,
        guidance_scale: float = 1.0,
    ) -> torch.Tensor:
        """
        Generate multiple covariance samples per input (for uncertainty quantification).
        
        Args:
            x0_spd: (batch, d, d) initial SPD matrices
            regime_labels: (batch,) regime labels
            n_samples: number of covariance samples to generate per input
            n_steps: ODE integration steps
            guidance_scale: CFG weight
            
        Returns:
            (n_samples, batch, d, d) sampled SPD covariance matrices
        """
        samples = []
        for _ in range(n_samples):
            # Add small noise to x0 for diversity
            noise = 0.01 * torch.randn_like(x0_spd)
            x0_noisy = x0_spd + noise
            # Ensure still SPD
            x0_noisy = 0.5 * (x0_noisy + x0_noisy.transpose(-1, -2))
            eigvals = torch.linalg.eigvalsh(x0_noisy)
            shift = torch.clamp(-eigvals.min(dim=-1).values + 0.01, min=0.0)
            x0_noisy = x0_noisy + shift.unsqueeze(-1).unsqueeze(-1) * torch.eye(
                self.d, device=x0_spd.device
            ).unsqueeze(0)
            
            sample = self.sample(
                x0_noisy, regime_labels,
                n_steps=n_steps, guidance_scale=guidance_scale,
            )
            samples.append(sample)
        
        return torch.stack(samples, dim=0)
    
    def save_checkpoint(self, path: str) -> None:
        """Save model checkpoint."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'train_losses': self.train_losses,
            'd': self.d,
        }, path)
    
    def load_checkpoint(self, path: str) -> None:
        """Load model checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.train_losses = checkpoint['train_losses']


if __name__ == '__main__':
    print("Testing CFM Trainer...")
    
    d = 5
    input_dim = d * (d + 1) // 2
    batch_size = 32
    
    # Create model
    model = VelocityNet(
        input_dim=input_dim,
        n_regimes=2,
        hidden_dim=128,
        n_layers=3,
    )
    
    # Create trainer
    trainer = RCRFMTrainer(
        model=model,
        d=d,
        lr=1e-3,
        device='cpu',  # Use CPU for testing
    )
    
    # Create fake SPD data
    def random_spd(batch, d):
        A = torch.randn(batch, d, d)
        return A @ A.transpose(-1, -2) + 0.5 * torch.eye(d).unsqueeze(0)
    
    x0 = random_spd(batch_size, d)
    x1 = random_spd(batch_size, d)
    regimes = torch.randint(0, 2, (batch_size,))
    
    # Test training step
    loss = trainer.train_step(x0, x1, regimes)
    print(f"Training step loss: {loss:.6f}")
    
    # Test sampling
    x0_test = random_spd(4, d)
    regimes_test = torch.tensor([0, 0, 1, 1])
    samples = trainer.sample(x0_test, regimes_test, n_steps=10)
    print(f"Sample shape: {samples.shape}")
    print(f"Samples are SPD: {is_spd(samples).all().item()}")
    
    # Test multiple sampling (UQ)
    multi_samples = trainer.sample_multiple(
        x0_test, regimes_test, n_samples=5, n_steps=10
    )
    print(f"Multi-sample shape: {multi_samples.shape}")
    
    print("\n[OK] CFM Trainer OK")
