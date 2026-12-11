import torch
import torch.distributions as dist
from torch.utils.data import Dataset
from typing import List, Tuple, Dict, Any
import math

class RegimeSwitchingCovarianceProcess:
    """
    Generates synthetic data from a regime-switching covariance process.
    
    This simulates multiple periods (windows) of observations, where the
    underlying covariance matrix switches between K distinct regimes according
    to a Markov chain.
    """
    def __init__(
        self,
        d: int = 5,
        n_regimes: int = 2,
        n_samples_per_window: int = 100,
        n_windows: int = 1000,
        transition_prob: float = 0.05,
        regime_separation: float = 2.0,
        seed: int = 42,
        regime_covariances: torch.Tensor = None,
        commuting: bool = False,
    ):
        """
        Initialize the process generator.
        
        Args:
            d: Matrix dimension (number of variables).
            n_regimes: Number of distinct regimes (K).
            n_samples_per_window: Number of observations per time window.
            n_windows: Total number of time windows.
            transition_prob: Probability of transitioning to a different regime.
            regime_separation: Scalar controlling how different the regimes are.
            seed: Random seed for reproducibility.
            regime_covariances: Optional (K, d, d) tensor of pre-computed regime
                covariances. If provided, these are used instead of generating new
                ones. This ensures train/test splits share the same regimes.
            commuting: If True, every SPD matrix in the experiment (regime
                covariances, flow sources x0, flow targets x1) shares a single
                eigenbasis Q, so all pairs commute. Spectra are kept identical
                to the non-commuting construction; only the eigenvector
                rotation between matrices is removed. Used to test the
                AIRM/Log-Euclidean equivalence result (commuting case).
        """
        self.d = d
        self.n_regimes = n_regimes
        self.n_samples_per_window = n_samples_per_window
        self.n_windows = n_windows
        self.transition_prob = transition_prob
        self.regime_separation = regime_separation
        self.seed = seed
        self._fixed_regime_covariances = regime_covariances
        self.commuting = commuting
        
        torch.manual_seed(seed)

    @staticmethod
    def shared_basis(d: int, basis_seed: int = 12345) -> torch.Tensor:
        """Fixed random orthogonal matrix Q (same for every split/seed)."""
        g = torch.Generator().manual_seed(basis_seed)
        A = torch.randn(d, d, generator=g, dtype=torch.float64)
        Q, R = torch.linalg.qr(A)
        Q = Q * torch.sign(torch.diagonal(R)).unsqueeze(0)
        return Q.float()

    def _commuting_regime_covariances(self) -> List[torch.Tensor]:
        """Same spectra as the default regimes, but all in the shared basis Q."""
        base = self._generate_regime_covariances()
        Q = self.shared_basis(self.d)
        out = []
        for C in base:
            evals = torch.linalg.eigvalsh(0.5 * (C + C.T))  # ascending
            out.append(Q @ torch.diag(evals) @ Q.T)
        return out


    def _generate_regime_covariances(self) -> List[torch.Tensor]:
        """
        Generate K distinct ground-truth covariance matrices.
        
        Returns:
            List of K covariance matrices, each of shape (d, d).
        """
        covariances = []
        for k in range(self.n_regimes):
            if k == 0:
                # Regime 0: "Calm" market
                # Lower variances, moderate correlations
                scale_diag = torch.ones(self.d) * 0.5
                scale_matrix = torch.diag(scale_diag)
                # Add moderate correlations
                off_diag = torch.ones(self.d, self.d) * 0.2
                scale_matrix = scale_matrix + torch.triu(off_diag, diagonal=1) + torch.tril(off_diag, diagonal=-1)
                # Ensure SPD
                scale_matrix = scale_matrix @ scale_matrix.T / self.d
            elif k == 1:
                # Regime 1: "Crisis" market
                # Higher variances, high correlations
                scale_diag = torch.ones(self.d) * 2.0 * self.regime_separation
                scale_matrix = torch.diag(scale_diag)
                off_diag = torch.ones(self.d, self.d) * 0.8 * self.regime_separation
                scale_matrix = scale_matrix + torch.triu(off_diag, diagonal=1) + torch.tril(off_diag, diagonal=-1)
                scale_matrix = scale_matrix @ scale_matrix.T / self.d
            else:
                # Regime 2+: Random distinct structures
                rand_matrix = torch.randn(self.d, self.d) * self.regime_separation
                scale_matrix = rand_matrix @ rand_matrix.T / self.d + torch.eye(self.d)
                
            # Sample from Wishart to get realistic covariance
            df = self.d + 2
            wishart = dist.Wishart(df=df, covariance_matrix=scale_matrix)
            cov = wishart.sample() / df
            covariances.append(cov)
            
        return covariances

    def _generate_regime_sequence(self) -> torch.Tensor:
        """
        Generate regime labels using a Markov chain.
        
        Returns:
            Tensor of shape (n_windows,) containing regime labels in {0, ..., K-1}.
        """
        # Transition matrix P[i, j] = P(s_t = j | s_{t-1} = i)
        P = torch.full((self.n_regimes, self.n_regimes), self.transition_prob)
        for i in range(self.n_regimes):
            P[i, i] = 1.0 - (self.n_regimes - 1) * self.transition_prob
            
        labels = torch.zeros(self.n_windows, dtype=torch.long)
        
        # Initial state is uniformly random
        current_state = torch.randint(0, self.n_regimes, (1,)).item()
        labels[0] = current_state
        
        for t in range(1, self.n_windows):
            probs = P[current_state]
            current_state = torch.multinomial(probs, 1).item()
            labels[t] = current_state
            
        return labels

    def _generate_observations(self, regime_labels: torch.Tensor, covariances: List[torch.Tensor]) -> torch.Tensor:
        """
        Generate observations for each window based on the regime covariance.
        
        Args:
            regime_labels: Tensor of shape (n_windows,) with regime indices.
            covariances: List of K true covariance matrices.
            
        Returns:
            Tensor of shape (n_windows, n_samples_per_window, d).
        """
        obs = torch.zeros(self.n_windows, self.n_samples_per_window, self.d)
        
        for t in range(self.n_windows):
            cov_t = covariances[regime_labels[t]]
            mvn = dist.MultivariateNormal(loc=torch.zeros(self.d), covariance_matrix=cov_t)
            obs[t] = mvn.sample((self.n_samples_per_window,))
            
        return obs

    def generate(self) -> Dict[str, Any]:
        """
        Generate the full synthetic dataset.
        
        Returns:
            Dictionary containing observations, labels, true covariances, etc.
        """
        if self._fixed_regime_covariances is not None:
            regime_covs = [self._fixed_regime_covariances[k] for k in range(self.n_regimes)]
        elif self.commuting:
            regime_covs = self._commuting_regime_covariances()
        else:
            regime_covs = self._generate_regime_covariances()
        labels = self._generate_regime_sequence()
        obs = self._generate_observations(labels, regime_covs)
        
        regime_covs_tensor = torch.stack(regime_covs)
        true_covs = regime_covs_tensor[labels]
        
        # Compute sample covariances
        # x: (n_windows, n_samples, d)
        # sample_cov: (n_windows, d, d)
        centered_obs = obs - obs.mean(dim=1, keepdim=True)
        sample_covs = torch.bmm(centered_obs.transpose(1, 2), centered_obs) / (self.n_samples_per_window - 1)
        
        # Transition matrix for reference
        P = torch.full((self.n_regimes, self.n_regimes), self.transition_prob)
        for i in range(self.n_regimes):
            P[i, i] = 1.0 - (self.n_regimes - 1) * self.transition_prob
            
        return {
            'observations': obs,
            'regime_labels': labels,
            'true_covariances': true_covs,
            'regime_covariances': regime_covs_tensor,
            'sample_covariances': sample_covs,
            'transition_matrix': P
        }

    def make_flow_matching_dataset(
        self, data: Dict[str, Any], noise_scale: float = 0.05
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Convert generated data into pairs for flow matching on SPD manifolds.
        
        Args:
            data: Dictionary returned by generate().
            noise_scale: Scale of random Wishart noise to add to the target
                covariances to form a distribution.
                
        Returns:
            x0: Source SPD matrices (identity). Shape (n_windows, d, d).
            x1: Target SPD matrices (noisy ground truth). Shape (n_windows, d, d).
            labels: Regime labels. Shape (n_windows,).
        """
        true_covs = data['true_covariances']
        labels = data['regime_labels']
        n_windows, d, _ = true_covs.shape
        
        # x0: Base distribution p0 is Log-Normal on the SPD manifold.
        # We sample Gaussian noise in the tangent space and map it via matexp.
        from src.spd_utils import vec_to_sym, mat_exp_spd
        
        # Tangent space dimension
        vec_dim = d * (d + 1) // 2
        # Sample standard normal vectors (scaled down slightly so they don't blow up exp)
        v0 = torch.randn(n_windows, vec_dim) * 0.5
        # Convert to symmetric matrices in the tangent space
        S0 = vec_to_sym(v0, d)
        # Map to the SPD manifold
        x0 = mat_exp_spd(S0)
        
        # x1: Add some Wishart noise to the true covariances to create a distribution
        # rather than just K point masses. We use the true covariance as the scale matrix
        # and a high degrees of freedom to keep it close but noisy.
        df = d + max(10, int(1.0 / (noise_scale + 1e-6)))
        x1 = torch.zeros_like(true_covs)
        
        for t in range(n_windows):
            scale = true_covs[t]
            wishart = dist.Wishart(df=df, covariance_matrix=scale)
            x1[t] = wishart.sample() / df

        if self.commuting:
            # Keep the exact same random spectra, but remove all eigenvector
            # rotation: x0, x1 and the regime covariances share basis Q.
            # (Ascending eigenvalues of x1 are paired with the ascending
            # eigenvalues of the regime covariance in the same Q columns.)
            Q = self.shared_basis(d).to(x0.dtype)
            e0 = torch.linalg.eigvalsh(0.5 * (x0 + x0.transpose(-1, -2)))
            e1 = torch.linalg.eigvalsh(0.5 * (x1 + x1.transpose(-1, -2)))
            x0 = Q @ torch.diag_embed(e0) @ Q.T
            x1 = Q @ torch.diag_embed(e1) @ Q.T

        return x0, x1, labels


class RegimeSwitchingDataset(Dataset):
    """
    PyTorch Dataset wrapper for regime-switching flow matching data.
    """
    def __init__(self, x0: torch.Tensor, x1: torch.Tensor, labels: torch.Tensor):
        """
        Args:
            x0: Source SPD matrices, shape (N, d, d).
            x1: Target SPD matrices, shape (N, d, d).
            labels: Regime labels, shape (N,).
        """
        self.x0 = x0
        self.x1 = x1
        self.labels = labels
        
    def __len__(self) -> int:
        return len(self.labels)
        
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.x0[idx], self.x1[idx], self.labels[idx]


def _is_spd(matrix: torch.Tensor) -> bool:
    """Check if a matrix is symmetric positive-definite."""
    if not torch.allclose(matrix, matrix.transpose(-1, -2), atol=1e-5):
        return False
    try:
        torch.linalg.cholesky(matrix)
        return True
    except RuntimeError:
        return False


if __name__ == '__main__':
    # Test block
    print("Generating synthetic regime-switching data...")
    generator = RegimeSwitchingCovarianceProcess(
        d=5,
        n_regimes=2,
        n_samples_per_window=100,
        n_windows=500,
        transition_prob=0.05,
        regime_separation=2.0,
        seed=42
    )
    
    data = generator.generate()
    
    print("\nData Shapes:")
    for k, v in data.items():
        print(f"  {k}: {v.shape}")
        
    labels = data['regime_labels']
    print(f"\nRegime distribution: {torch.bincount(labels)}")
    
    # Verify SPD
    true_covs = data['true_covariances']
    sample_covs = data['sample_covariances']
    
    all_true_spd = all(_is_spd(c) for c in true_covs)
    all_sample_spd = all(_is_spd(c) for c in sample_covs)
    
    print(f"\nAll true covariances are SPD: {all_true_spd}")
    print(f"All sample covariances are SPD: {all_sample_spd}")
    
    regime_covs = data['regime_covariances']
    print("\nRegime 0 (Calm) Covariance:")
    print(regime_covs[0])
    print("\nRegime 1 (Crisis) Covariance:")
    print(regime_covs[1])
    
    # Test flow matching dataset
    x0, x1, fm_labels = generator.make_flow_matching_dataset(data)
    print("\nFlow Matching Dataset Shapes:")
    print(f"  x0: {x0.shape}")
    print(f"  x1: {x1.shape}")
    print(f"  labels: {fm_labels.shape}")
    print(f"All x1 are SPD: {all(_is_spd(c) for c in x1)}")
