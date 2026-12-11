"""
Utility functions for operations on Symmetric Positive Definite (SPD) matrices.
"""

import torch
import math

def mat_log_spd(X: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Computes the matrix logarithm for SPD matrices.
    
    Args:
        X: Tensor of shape (..., d, d) representing SPD matrices.
        eps: Minimum value to clamp eigenvalues for numerical stability.
        
    Returns:
        Symmetric matrices in the tangent space of shape (..., d, d).
    """
    evals, evecs = torch.linalg.eigh(X)
    evals = torch.clamp(evals, min=eps)
    log_evals = torch.log(evals)
    # X = V * diag(log(L)) * V^T
    return evecs @ torch.diag_embed(log_evals) @ evecs.transpose(-1, -2)

def mat_exp_spd(X: torch.Tensor) -> torch.Tensor:
    """
    Computes the matrix exponential for symmetric matrices.
    
    Args:
        X: Tensor of shape (..., d, d) representing symmetric matrices.
        
    Returns:
        SPD matrices of shape (..., d, d).
    """
    evals, evecs = torch.linalg.eigh(X)
    exp_evals = torch.exp(evals)
    return evecs @ torch.diag_embed(exp_evals) @ evecs.transpose(-1, -2)

def mat_sqrt_spd(X: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Matrix square root for SPD matrices via eigendecomposition.

    Args:
        X: (..., d, d) SPD matrices.
        eps: Eigenvalue floor for numerical stability.

    Returns:
        (..., d, d) SPD matrices such that result @ result = X.
    """
    evals, evecs = torch.linalg.eigh(X)
    evals = torch.clamp(evals, min=eps)
    return evecs @ torch.diag_embed(evals.sqrt()) @ evecs.transpose(-1, -2)


def mat_inv_sqrt_spd(X: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    Matrix inverse square root for SPD matrices.

    Args:
        X: (..., d, d) SPD matrices.
        eps: Eigenvalue floor for numerical stability.

    Returns:
        (..., d, d) SPD matrices such that result @ X @ result = I.
    """
    evals, evecs = torch.linalg.eigh(X)
    evals = torch.clamp(evals, min=eps)
    return evecs @ torch.diag_embed(1.0 / evals.sqrt()) @ evecs.transpose(-1, -2)


def mat_power_spd(X: torch.Tensor, p, eps: float = 1e-8) -> torch.Tensor:
    """
    Matrix power X^p for SPD matrices with per-sample or scalar exponent.

    Args:
        X: (..., d, d) SPD matrices.
        p: Scalar or tensor broadcastable to the batch dimensions of X.
           If tensor of shape (batch,), each matrix gets its own exponent.
        eps: Eigenvalue floor for numerical stability.

    Returns:
        (..., d, d) SPD matrices X^p.
    """
    evals, evecs = torch.linalg.eigh(X)
    evals = torch.clamp(evals, min=eps)
    if isinstance(p, torch.Tensor) and p.dim() > 0:
        # p is (batch,), evals is (batch, d) -> need p as (batch, 1)
        powered = evals.pow(p.unsqueeze(-1))
    else:
        powered = evals.pow(p)
    return evecs @ torch.diag_embed(powered) @ evecs.transpose(-1, -2)


def is_spd(X: torch.Tensor, tol: float = 1e-6) -> torch.Tensor:
    """
    Checks if matrices are Symmetric Positive Definite.
    
    Args:
        X: Tensor of shape (..., d, d)
        tol: Tolerance for symmetry and positivity checks.
        
    Returns:
        Boolean tensor of shape (...) indicating if each matrix is SPD.
    """
    # Check symmetry
    sym_diff = torch.abs(X - X.transpose(-1, -2))
    sym_check = torch.all(sym_diff <= tol, dim=(-1, -2))
        
    # Check eigenvalues
    try:
        evals, _ = torch.linalg.eigh(X)
        pos_check = torch.all(evals > -tol, dim=-1)
    except Exception:
        pos_check = torch.zeros(X.shape[:-2], dtype=torch.bool, device=X.device)
        
    return sym_check & pos_check

def sym_to_vec(X: torch.Tensor) -> torch.Tensor:
    """
    Converts symmetric matrices to vectors (upper triangular, row-major).
    Off-diagonal elements are scaled by sqrt(2) to preserve Frobenius norm.
    
    Args:
        X: Tensor of shape (..., d, d)
        
    Returns:
        Tensor of shape (..., d*(d+1)//2)
    """
    d = X.shape[-1]
    # Get upper triangular indices
    idx_row, idx_col = torch.triu_indices(d, d)
    
    # Extract elements
    vec = X[..., idx_row, idx_col]
    
    # Scale off-diagonal elements
    off_diag_mask = idx_row != idx_col
    vec[..., off_diag_mask] *= math.sqrt(2)
    
    return vec

def vec_to_sym(v: torch.Tensor, d: int) -> torch.Tensor:
    """
    Inverse of sym_to_vec.
    
    Args:
        v: Tensor of shape (..., d*(d+1)//2)
        d: Dimension of the original matrix
        
    Returns:
        Tensor of shape (..., d, d)
    """
    # Initialize output tensor
    out_shape = v.shape[:-1] + (d, d)
    X = torch.zeros(out_shape, dtype=v.dtype, device=v.device)
    
    # Get upper triangular indices
    idx_row, idx_col = torch.triu_indices(d, d)
    
    # Extract values and unscale off-diagonal elements
    vals = v.clone()
    off_diag_mask = idx_row != idx_col
    vals[..., off_diag_mask] /= math.sqrt(2)
    
    # Fill upper and lower triangular parts
    X[..., idx_row, idx_col] = vals
    X[..., idx_col, idx_row] = vals
    
    return X

def sample_wishart(d: int, df: int, scale: torch.Tensor, n_samples: int) -> torch.Tensor:
    """
    Samples from Wishart distribution to generate random SPD matrices.
    Uses Bartlett's decomposition.
    
    Args:
        d: Dimension of matrices
        df: Degrees of freedom (must be >= d)
        scale: Scale matrix of shape (d, d)
        n_samples: Number of samples to generate
        
    Returns:
        Tensor of shape (n_samples, d, d) SPD matrices
    """
    assert df >= d, "Degrees of freedom must be >= dimension"
    
    # Cholesky decomposition of scale matrix
    L_scale = torch.linalg.cholesky(scale)
    
    # Bartlett's decomposition
    # Initialize lower triangular matrix A with standard normal
    A = torch.randn(n_samples, d, d, dtype=scale.dtype, device=scale.device)
    A = torch.tril(A, diagonal=-1)
    
    # Fill diagonal with chi-square samples (sqrt of chi-square)
    for i in range(d):
        chi2_samples = torch.distributions.Chi2(df - i).sample((n_samples,)).to(scale.dtype).to(scale.device)
        A[:, i, i] = torch.sqrt(chi2_samples)
        
    W = A @ A.transpose(-1, -2)
    samples = L_scale @ W @ L_scale.transpose(-1, -2)
    
    return samples

def frechet_mean_spd(X: torch.Tensor, max_iter: int = 20, tol: float = 1e-8) -> torch.Tensor:
    """
    Computes the Fréchet mean of SPD matrices under Log-Euclidean metric.
    This is exp(mean(log(X_i))).
    
    Args:
        X: Tensor of shape (n, d, d) SPD matrices.
        max_iter: Unused, kept for API compatibility.
        tol: Unused, kept for API compatibility.
        
    Returns:
        Tensor of shape (d, d) Fréchet mean.
    """
    log_X = mat_log_spd(X)
    mean_log_X = torch.mean(log_X, dim=0)
    return mat_exp_spd(mean_log_X)

if __name__ == '__main__':
    # Test block
    torch.manual_seed(42)
    d = 3
    batch = 5
    
    # Create random SPD matrix batch using Wishart
    scale = torch.eye(d)
    X = sample_wishart(d, d+2, scale, batch)
    
    print("Testing roundtrip matexp(matlog(X)) ~= X ...")
    X_log = mat_log_spd(X)
    X_rec = mat_exp_spd(X_log)
    err_log_exp = torch.norm(X - X_rec)
    if err_log_exp < 1e-4:
        print("PASS")
    else:
        print(f"FAIL (error: {err_log_exp})")
        
    print("Testing roundtrip vec_to_sym(sym_to_vec(X)) ~= X ...")
    v = sym_to_vec(X)
    X_vec_rec = vec_to_sym(v, d)
    err_vec = torch.norm(X - X_vec_rec)
    if err_vec < 1e-5:
        print("PASS")
    else:
        print(f"FAIL (error: {err_vec})")
