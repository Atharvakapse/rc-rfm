import math
import torch
import torch.nn as nn
from typing import Optional, Tuple


class SinusoidalTimeEmbedding(nn.Module):
    """
    Sinusoidal time embedding as used in diffusion models.
    Maps scalar time t in [0, 1] to a high-dimensional continuous embedding.
    """
    def __init__(self, embed_dim: int = 128):
        super().__init__()
        self.embed_dim = embed_dim
        # Using the standard setting from Attention Is All You Need / DDPM
        self.register_buffer("half_freqs", torch.exp(
            -math.log(10000) * torch.arange(0, embed_dim // 2, dtype=torch.float32) / (embed_dim // 2)
        ))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """
        Args:
            t: (batch_size,) or (batch_size, 1) scalar times in [0, 1]
            
        Returns:
            (batch_size, embed_dim) time embeddings
        """
        if t.dim() == 2:
            t = t.squeeze(-1)
            
        # Scale t if needed (often time is in [0, 1] but original formulations use [0, 1000])
        t_scaled = t * 1000.0
        
        args = t_scaled[:, None] * self.half_freqs[None, :]
        
        # Concat sin and cos
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        
        # Handle odd embed_dim
        if self.embed_dim % 2 != 0:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
            
        return embedding


class RegimeEmbedding(nn.Module):
    """
    Embeds categorical regime labels, supporting a 'null' token for classifier-free guidance.
    """
    def __init__(self, n_regimes: int, embed_dim: int):
        super().__init__()
        self.n_regimes = n_regimes
        self.embed_dim = embed_dim
        
        # We add 1 to n_regimes for the null token, which is at index n_regimes
        self.embedding = nn.Embedding(n_regimes + 1, embed_dim)
        
    def forward(self, regime: torch.Tensor) -> torch.Tensor:
        """
        Args:
            regime: (batch_size,) integer indices in [0, n_regimes]
                    (n_regimes is the null token)
                    
        Returns:
            (batch_size, embed_dim) regime embeddings
        """
        if regime.dim() == 2:
            regime = regime.squeeze(-1)
        return self.embedding(regime)


class ResBlock(nn.Module):
    """
    Residual MLP block with LayerNorm, SiLU, and Dropout.
    """
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class VelocityNet(nn.Module):
    """
    Conditioned velocity network for flow matching on the tangent space of SPD matrices.
    Estimates the velocity field v_theta(t, x, regime).
    """
    def __init__(
        self,
        input_dim: int,
        n_regimes: int = 2,
        hidden_dim: int = 256,
        n_layers: int = 4,
        time_embed_dim: int = 128,
        regime_embed_dim: int = 64,
        dropout: float = 0.1,
        regime_dropout: float = 0.2,
        use_cond: bool = False,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.n_regimes = n_regimes
        self.hidden_dim = hidden_dim
        self.regime_dropout = regime_dropout
        self.use_cond = use_cond
        
        # Time embedding and projection
        self.time_emb = SinusoidalTimeEmbedding(time_embed_dim)
        self.time_proj = nn.Sequential(
            nn.Linear(time_embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Regime embedding and projection
        self.regime_emb = RegimeEmbedding(n_regimes, regime_embed_dim)
        self.regime_proj = nn.Sequential(
            nn.Linear(regime_embed_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Input projection
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        
        # MLP Body
        # The conditioned input is concatenated [x_flat, time_embed, regime_embed]
        # If use_cond is True, we also append [cond_flat]
        concat_dim = input_dim + hidden_dim + hidden_dim
        if self.use_cond:
            concat_dim += input_dim
            
        self.initial_concat_proj = nn.Linear(concat_dim, hidden_dim)
        
        self.blocks = nn.ModuleList([
            ResBlock(hidden_dim, dropout) for _ in range(n_layers)
        ])
        
        # Output projection
        self.output_proj = nn.Linear(hidden_dim, input_dim)

    def forward(
        self, 
        t: torch.Tensor, 
        x: torch.Tensor, 
        regime: torch.Tensor, 
        cond: Optional[torch.Tensor] = None,
        use_cfg_dropout: bool = True
    ) -> torch.Tensor:
        """
        Forward pass estimating the velocity field v(t, x, regime).
        
        Args:
            t: (batch_size,) or (batch_size, 1) scalar times in [0, 1]
            x: (batch_size, input_dim) vectorized log-covariance (tangent space)
            regime: (batch_size,) integer regime labels
            use_cfg_dropout: whether to randomly drop out the regime for CFG training
            
        Returns:
            (batch_size, input_dim) estimated velocity
        """
        batch_size = x.shape[0]
        
        # Process regime labels (apply dropout if training and use_cfg_dropout=True)
        if self.training and use_cfg_dropout and self.regime_dropout > 0:
            # Replace with null token (index n_regimes) with probability regime_dropout
            mask = torch.rand(batch_size, device=x.device) < self.regime_dropout
            regime = regime.clone()
            regime[mask] = self.n_regimes
            
        # Get embeddings and project
        t_embed = self.time_emb(t)
        t_proj = self.time_proj(t_embed)
        
        r_embed = self.regime_emb(regime)
        r_proj = self.regime_proj(r_embed)
        
        # Concatenate and project
        if self.use_cond:
            if cond is None:
                raise ValueError("VelocityNet was initialized with use_cond=True, but no cond was provided.")
            h = torch.cat([x, cond, t_proj, r_proj], dim=-1)
        else:
            h = torch.cat([x, t_proj, r_proj], dim=-1)
        h = self.initial_concat_proj(h)
        
        # Apply ResBlocks
        for block in self.blocks:
            h = block(h)
            
        # Output
        v = self.output_proj(h)
        return v

    def forward_cfg(
        self, 
        t: torch.Tensor, 
        x: torch.Tensor, 
        regime: torch.Tensor, 
        cond: Optional[torch.Tensor] = None,
        guidance_scale: float = 1.0
    ) -> torch.Tensor:
        """
        Classifier-free guidance at inference.
        v_guided = (1 + w) * v(t,x,regime) - w * v(t,x,null)
        
        Args:
            t: (batch_size,) or (batch_size, 1) scalar times in [0, 1]
            x: (batch_size, input_dim) vectorized log-covariance
            regime: (batch_size,) integer regime labels
            cond: optional conditioning tensor
            guidance_scale: CFG scale 'w'
            
        Returns:
            (batch_size, input_dim) guided velocity
        """
        if guidance_scale == 0.0:
            return self.forward(t, x, regime, cond=cond, use_cfg_dropout=False)
            
        # Create null regime tensor
        batch_size = x.shape[0]
        null_regime = torch.full_like(regime, self.n_regimes)
        
        # Double the batch for single pass
        t_double = torch.cat([t, t], dim=0)
        x_double = torch.cat([x, x], dim=0)
        regime_double = torch.cat([regime, null_regime], dim=0)
        cond_double = torch.cat([cond, cond], dim=0) if cond is not None else None
        
        # Forward pass (eval mode effectively, since we turn off cfg dropout here)
        v_double = self.forward(t_double, x_double, regime_double, cond=cond_double, use_cfg_dropout=False)
        
        # Split back
        v_cond, v_null = v_double.chunk(2, dim=0)
        
        # Apply guidance
        v_guided = (1 + guidance_scale) * v_cond - guidance_scale * v_null
        return v_guided


if __name__ == '__main__':
    # Test block
    batch_size = 4
    d = 5
    input_dim = d * (d + 1) // 2  # 15
    n_regimes = 2
    
    net = VelocityNet(
        input_dim=input_dim,
        n_regimes=n_regimes,
        hidden_dim=128,
        n_layers=3,
        time_embed_dim=64,
        regime_embed_dim=32,
    )
    
    # Dummy data
    t = torch.rand(batch_size)
    x = torch.randn(batch_size, input_dim)
    regime = torch.randint(0, n_regimes, (batch_size,))
    
    # Forward pass
    v = net(t, x, regime)
    
    # CFG forward pass
    v_cfg = net.forward_cfg(t, x, regime, guidance_scale=2.0)
    
    print("Model Architecture created successfully.")
    print(f"Input shape: {x.shape}")
    print(f"Output shape (standard): {v.shape}")
    print(f"Output shape (CFG): {v_cfg.shape}")
    
    num_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"Number of trainable parameters: {num_params:,}")
    
    assert v.shape == x.shape, f"Output shape {v.shape} does not match input shape {x.shape}"
    assert v_cfg.shape == x.shape, f"CFG Output shape {v_cfg.shape} does not match input shape {x.shape}"
    print("All tests passed!")
