"""
Classical baseline covariance estimators.

Provides Ledoit-Wolf shrinkage, EWMA, and sample covariance baselines
for comparison against the flow matching approach.
"""

import torch
import numpy as np
from typing import Optional, Dict, List, Tuple
from sklearn.covariance import LedoitWolf, OAS


class SampleCovarianceEstimator:
    """
    Naive sample covariance estimator (baseline).
    
    Computes Σ̂ = (1/n) X^T X for each observation window.
    """
    
    def estimate(self, observations: torch.Tensor) -> torch.Tensor:
        """
        Estimate covariance from observations.
        
        Args:
            observations: (batch, n_samples, d) centered observations
            
        Returns:
            (batch, d, d) sample covariance matrices
        """
        # Center the data
        obs_centered = observations - observations.mean(dim=1, keepdim=True)
        n = obs_centered.shape[1]
        # (batch, d, n) @ (batch, n, d) = (batch, d, d)
        cov = torch.bmm(obs_centered.transpose(1, 2), obs_centered) / (n - 1)
        return cov


class LedoitWolfEstimator:
    """
    Ledoit-Wolf linear shrinkage covariance estimator.
    
    Uses sklearn's implementation. This is the primary classical baseline.
    Shrinks toward a structured target (scaled identity) with an 
    analytically optimal shrinkage intensity.
    """
    
    def estimate(self, observations: torch.Tensor) -> torch.Tensor:
        """
        Estimate covariance from observations using Ledoit-Wolf shrinkage.
        
        Args:
            observations: (batch, n_samples, d) observations
            
        Returns:
            (batch, d, d) shrinkage covariance matrices
        """
        device = observations.device
        batch, n_samples, d = observations.shape
        results = torch.zeros(batch, d, d, device=device)
        
        # Process each window (sklearn doesn't support batching)
        obs_np = observations.detach().cpu().numpy()
        for i in range(batch):
            lw = LedoitWolf().fit(obs_np[i])
            results[i] = torch.from_numpy(lw.covariance_.astype(np.float32))
        
        return results.to(device)


class OASEstimator:
    """
    Oracle Approximating Shrinkage (OAS) estimator.
    
    Assumes Gaussian data. More efficient than Ledoit-Wolf under 
    Gaussian assumptions, but less robust to heavy tails.
    """
    
    def estimate(self, observations: torch.Tensor) -> torch.Tensor:
        """
        Estimate covariance from observations using OAS.
        
        Args:
            observations: (batch, n_samples, d) observations
            
        Returns:
            (batch, d, d) OAS covariance matrices
        """
        device = observations.device
        batch, n_samples, d = observations.shape
        results = torch.zeros(batch, d, d, device=device)
        
        obs_np = observations.detach().cpu().numpy()
        for i in range(batch):
            oas = OAS().fit(obs_np[i])
            results[i] = torch.from_numpy(oas.covariance_.astype(np.float32))
        
        return results.to(device)


class EWMAEstimator:
    """
    Exponentially Weighted Moving Average (EWMA) covariance estimator.
    
    Σ_t = (1 - λ) r_{t-1} r_{t-1}^T + λ Σ_{t-1}
    
    Standard in RiskMetrics. Uses a single decay parameter λ.
    """
    
    def __init__(self, decay: float = 0.94):
        """
        Args:
            decay: EWMA decay factor λ ∈ (0, 1). 
                   Higher = more persistent (RiskMetrics default: 0.94 daily).
        """
        self.decay = decay
    
    def estimate_sequence(self, observations: torch.Tensor) -> torch.Tensor:
        """
        Estimate a sequence of EWMA covariance matrices.
        
        This is a sequential estimator — it processes windows in order,
        using the previous covariance as a prior for the next.
        
        Args:
            observations: (n_windows, n_samples, d) observations in temporal order
            
        Returns:
            (n_windows, d, d) EWMA covariance estimates
        """
        n_windows, n_samples, d = observations.shape
        device = observations.device
        
        results = torch.zeros(n_windows, d, d, device=device)
        
        # Initialize with sample covariance of first window
        obs_centered = observations[0] - observations[0].mean(dim=0, keepdim=True)
        sigma = (obs_centered.T @ obs_centered) / (n_samples - 1)
        results[0] = sigma
        
        for t in range(1, n_windows):
            obs_centered = observations[t] - observations[t].mean(dim=0, keepdim=True)
            sample_cov = (obs_centered.T @ obs_centered) / (n_samples - 1)
            sigma = self.decay * sigma + (1 - self.decay) * sample_cov
            results[t] = sigma
        
        return results
    
    def estimate(self, observations: torch.Tensor) -> torch.Tensor:
        """
        Estimate covariance independently per window (non-sequential).
        Falls back to sample covariance since EWMA needs temporal context.
        For fair comparison, use estimate_sequence() instead.
        
        Args:
            observations: (batch, n_samples, d) observations
            
        Returns:
            (batch, d, d) sample covariance (EWMA needs sequential data)
        """
        return SampleCovarianceEstimator().estimate(observations)


def run_all_baselines(
    observations: torch.Tensor,
    true_covariances: torch.Tensor,
    sequential: bool = False,
) -> Dict[str, torch.Tensor]:
    """
    Run all baseline estimators and return their predictions.
    
    Args:
        observations: (batch, n_samples, d) observation windows
        true_covariances: (batch, d, d) ground-truth covariances
        sequential: if True, also run EWMA sequential estimator
        
    Returns:
        Dictionary mapping estimator name -> (batch, d, d) predictions
    """
    results = {}
    
    results['sample_covariance'] = SampleCovarianceEstimator().estimate(observations)
    results['ledoit_wolf'] = LedoitWolfEstimator().estimate(observations)
    results['oas'] = OASEstimator().estimate(observations)
    
    if sequential:
        results['ewma_094'] = EWMAEstimator(decay=0.94).estimate_sequence(observations)
        results['ewma_097'] = EWMAEstimator(decay=0.97).estimate_sequence(observations)
    
    results['oracle'] = true_covariances
    
    return results


if __name__ == '__main__':
    print("Testing baseline estimators...")
    
    d = 5
    batch = 16
    n_samples = 100
    
    # Generate test data from known covariance
    true_cov = torch.eye(d) * 2.0
    true_cov[0, 1] = true_cov[1, 0] = 0.8
    true_cov[2, 3] = true_cov[3, 2] = -0.5
    true_cov = true_cov.unsqueeze(0).expand(batch, -1, -1)
    
    # Sample observations
    L = torch.linalg.cholesky(true_cov[0])
    z = torch.randn(batch, n_samples, d)
    observations = z @ L.T
    
    # Run baselines
    results = run_all_baselines(observations, true_cov)
    
    # Import metrics for evaluation (relative import)
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    from metrics.evaluation import evaluate_all, summarize_metrics
    
    print("\nBaseline results:")
    for name, pred in results.items():
        if name == 'oracle':
            continue
        metrics = evaluate_all(pred, true_cov)
        summary = summarize_metrics(metrics)
        print(f"\n  {name}:")
        print(f"    Frobenius error: {summary['frobenius_error_mean']:.4f} ± {summary['frobenius_error_std']:.4f}")
        print(f"    AIRM distance:   {summary['airm_distance_mean']:.4f} ± {summary['airm_distance_std']:.4f}")
    
    print("\n[OK] All baselines computed successfully")
