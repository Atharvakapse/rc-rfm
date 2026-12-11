"""
Evaluation metrics for covariance matrix estimation.

Includes Frobenius error, AIRM geodesic distance, Log-Euclidean distance,
Gaussian log-likelihood, and relative error metrics.
"""

import torch
import torch.nn.functional as F
from typing import Dict, Optional


def frobenius_error(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Frobenius norm error between predicted and target covariance matrices.
    
    ||Σ_pred - Σ_target||_F
    
    Args:
        pred: (batch, d, d) or (d, d) predicted covariance matrices
        target: (batch, d, d) or (d, d) ground-truth covariance matrices
        
    Returns:
        (batch,) or scalar Frobenius error
    """
    diff = pred - target
    if diff.dim() == 2:
        return torch.norm(diff, p='fro')
    return torch.norm(diff.flatten(start_dim=-2), p=2, dim=-1)


def relative_frobenius_error(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Relative Frobenius error: ||Σ_pred - Σ_target||_F / ||Σ_target||_F
    
    Args:
        pred: (batch, d, d) predicted covariance matrices
        target: (batch, d, d) ground-truth covariance matrices
        eps: small constant for numerical stability
        
    Returns:
        (batch,) relative errors
    """
    num = frobenius_error(pred, target)
    if target.dim() == 2:
        denom = torch.norm(target, p='fro') + eps
    else:
        denom = torch.norm(target.flatten(start_dim=-2), p=2, dim=-1) + eps
    return num / denom


def log_euclidean_distance(A: torch.Tensor, B: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Log-Euclidean distance between SPD matrices.
    
    d_LE(A, B) = ||log(A) - log(B)||_F
    
    This is the natural distance when using the DiffeoCFM pullback approach,
    since it corresponds to Euclidean distance in the log-mapped space.
    
    Args:
        A: (batch, d, d) SPD matrices
        B: (batch, d, d) SPD matrices
        eps: eigenvalue clamp for numerical stability
        
    Returns:
        (batch,) Log-Euclidean distances
    """
    # Compute matrix logs via eigendecomposition
    def _matlog(X):
        L, V = torch.linalg.eigh(X)
        L = torch.clamp(L, min=eps)
        return V @ torch.diag_embed(torch.log(L)) @ V.transpose(-1, -2)
    
    log_A = _matlog(A)
    log_B = _matlog(B)
    diff = log_A - log_B
    
    if diff.dim() == 2:
        return torch.norm(diff, p='fro')
    return torch.norm(diff.flatten(start_dim=-2), p=2, dim=-1)


def airm_distance(A: torch.Tensor, B: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Affine-Invariant Riemannian Metric (AIRM) geodesic distance.
    
    d_AIRM(A, B) = ||log(A^{-1/2} B A^{-1/2})||_F
    
    This is the 'gold standard' distance on the SPD manifold — invariant
    under congruence transformations A -> M A M^T.
    
    Args:
        A: (batch, d, d) SPD matrices
        B: (batch, d, d) SPD matrices
        eps: eigenvalue clamp for numerical stability
        
    Returns:
        (batch,) AIRM geodesic distances
    """
    # Compute A^{-1/2}
    L_A, V_A = torch.linalg.eigh(A)
    L_A = torch.clamp(L_A, min=eps)
    A_inv_sqrt = V_A @ torch.diag_embed(L_A ** (-0.5)) @ V_A.transpose(-1, -2)
    
    # Compute A^{-1/2} B A^{-1/2}
    M = A_inv_sqrt @ B @ A_inv_sqrt
    
    # Symmetrize for numerical stability
    M = 0.5 * (M + M.transpose(-1, -2))
    
    # Compute log(M) via eigendecomposition
    L_M, V_M = torch.linalg.eigh(M)
    L_M = torch.clamp(L_M, min=eps)
    log_M = V_M @ torch.diag_embed(torch.log(L_M)) @ V_M.transpose(-1, -2)
    
    if log_M.dim() == 2:
        return torch.norm(log_M, p='fro')
    return torch.norm(log_M.flatten(start_dim=-2), p=2, dim=-1)


def gaussian_log_likelihood(
    returns: torch.Tensor, 
    covariance: torch.Tensor, 
    eps: float = 1e-6
) -> torch.Tensor:
    """
    Gaussian log-likelihood of observed returns under predicted covariance.
    
    ℓ = -1/2 [d·ln(2π) + ln|Σ| + r^T Σ^{-1} r]
    
    Args:
        returns: (batch, n_samples, d) observed return vectors
        covariance: (batch, d, d) predicted covariance matrices
        eps: regularization added to diagonal for numerical stability
        
    Returns:
        (batch,) average log-likelihood per sample
    """
    batch, n_samples, d = returns.shape
    
    # Regularize covariance for numerical stability
    cov_reg = covariance + eps * torch.eye(d, device=covariance.device).unsqueeze(0)
    
    # Cholesky decomposition for efficient computation
    try:
        L = torch.linalg.cholesky(cov_reg)
    except torch.linalg.LinAlgError:
        # Fallback: eigenvalue clamp if Cholesky fails
        eigvals, eigvecs = torch.linalg.eigh(cov_reg)
        eigvals = torch.clamp(eigvals, min=eps)
        cov_reg = eigvecs @ torch.diag_embed(eigvals) @ eigvecs.transpose(-1, -2)
        L = torch.linalg.cholesky(cov_reg)
    
    # log|Σ| = 2 * sum(log(diag(L)))
    log_det = 2.0 * torch.sum(torch.log(torch.diagonal(L, dim1=-2, dim2=-1)), dim=-1)
    
    # Solve L^{-1} r for each sample: (batch, n_samples, d)
    # returns: (batch, n_samples, d) -> (batch, d, n_samples) for solve
    r_T = returns.transpose(-1, -2)  # (batch, d, n_samples)
    solved = torch.linalg.solve_triangular(L, r_T, upper=False)  # (batch, d, n_samples)
    
    # r^T Σ^{-1} r = ||L^{-1} r||^2
    quad_form = torch.sum(solved ** 2, dim=-2)  # (batch, n_samples)
    
    # Log-likelihood per sample
    const = d * torch.log(torch.tensor(2.0 * torch.pi, device=returns.device))
    ll_per_sample = -0.5 * (const + log_det.unsqueeze(-1) + quad_form)  # (batch, n_samples)
    
    # Average over samples
    return ll_per_sample.mean(dim=-1)  # (batch,)


def evaluate_all(
    pred: torch.Tensor, 
    target: torch.Tensor,
    returns: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """
    Compute all evaluation metrics between predicted and target covariance matrices.
    
    Args:
        pred: (batch, d, d) predicted covariance matrices
        target: (batch, d, d) ground-truth covariance matrices
        returns: (batch, n_samples, d) optional observed returns for log-likelihood
        
    Returns:
        Dictionary of metric name -> (batch,) tensor of values
    """
    metrics = {
        'frobenius_error': frobenius_error(pred, target),
        'relative_frobenius_error': relative_frobenius_error(pred, target),
        'log_euclidean_distance': log_euclidean_distance(pred, target),
        'airm_distance': airm_distance(pred, target),
    }
    
    if returns is not None:
        metrics['gaussian_log_likelihood'] = gaussian_log_likelihood(returns, pred)
        metrics['gaussian_log_likelihood_oracle'] = gaussian_log_likelihood(returns, target)
    
    return metrics


def summarize_metrics(metrics: Dict[str, torch.Tensor]) -> Dict[str, float]:
    """
    Summarize batch metrics into mean ± std strings.
    
    Args:
        metrics: dictionary from evaluate_all()
        
    Returns:
        Dictionary of metric name -> mean value (float)
    """
    summary = {}
    for name, values in metrics.items():
        summary[f'{name}_mean'] = values.mean().item()
        summary[f'{name}_std'] = values.std().item()
    return summary


if __name__ == '__main__':
    print("Testing evaluation metrics...")
    
    d = 5
    batch = 32
    n_samples = 50
    
    # Create random SPD matrices
    def random_spd(batch, d):
        A = torch.randn(batch, d, d)
        return A @ A.transpose(-1, -2) + 0.1 * torch.eye(d).unsqueeze(0)
    
    target = random_spd(batch, d)
    pred = target + 0.1 * torch.randn_like(target)
    # Make pred SPD
    pred = 0.5 * (pred + pred.transpose(-1, -2))
    eigvals = torch.linalg.eigvalsh(pred)
    shift = torch.clamp(-eigvals.min(dim=-1).values + 0.1, min=0.0)
    pred = pred + shift.unsqueeze(-1).unsqueeze(-1) * torch.eye(d).unsqueeze(0)
    
    returns = torch.randn(batch, n_samples, d)
    
    metrics = evaluate_all(pred, target, returns)
    summary = summarize_metrics(metrics)
    
    print("\nMetrics summary:")
    for name, value in summary.items():
        print(f"  {name}: {value:.6f}")
    
    # Verify: distance to self should be ~0
    self_metrics = evaluate_all(target, target)
    assert self_metrics['frobenius_error'].max() < 1e-5, "FAIL: Frobenius self-distance not zero"
    assert self_metrics['log_euclidean_distance'].max() < 1e-4, "FAIL: LE self-distance not zero"
    assert self_metrics['airm_distance'].max() < 1e-4, "FAIL: AIRM self-distance not zero"
    
    print("\n[OK] All self-distance tests passed!")
    print("[OK] Metrics module OK")
