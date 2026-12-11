"""
Publication-Ready 3x2 Ablation Study with Multi-Seed and Train/Val/Test Split.

3 Geometry axes x 2 Conditioning axes = 6 conditions:
  Euclidean    + {Unconditional, Regime-Conditional}
  Log-Euclidean + {Unconditional, Regime-Conditional}
  AIM (Ours)   + {Unconditional, Regime-Conditional}

Plus classical baselines:
  - Sample Covariance
  - Ledoit-Wolf
  - Regime Mean Oracle (average training cov per regime)

Key methodology:
  - Strict Train/Val/Test split (val for checkpoint selection, test for reporting)
  - Multi-seed loop with mean +/- std and t-test for significance
  - Device-agnostic (--device cuda for Colab)

Usage:
  python scripts/ablation_3x2.py --n_seeds 1 --n_epochs 50           # quick sanity
  python scripts/ablation_3x2.py --device cuda --n_seeds 10           # full d=5
  python scripts/ablation_3x2.py --d 10 --hidden_dim 512 --n_epochs 500 --device cuda
  python scripts/ablation_3x2.py --d 25 --hidden_dim 1024 --n_epochs 1000 --device cuda
"""

import sys
import os
import json
import argparse
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader

from src.spd_utils import (
    mat_log_spd, mat_exp_spd, mat_sqrt_spd, mat_inv_sqrt_spd, mat_power_spd,
    sym_to_vec, vec_to_sym, is_spd,
)
from src.data.synthetic import RegimeSwitchingCovarianceProcess, RegimeSwitchingDataset
from src.models.velocity_net import VelocityNet
from src.metrics.evaluation import evaluate_all, summarize_metrics
from src.baselines.classical import SampleCovarianceEstimator, LedoitWolfEstimator


# ===================================================================
# Geometry Arm 1: Euclidean (no manifold awareness)
# ===================================================================
class EuclideanTrainer:
    """Flow matching in flat Euclidean space (no matlog/matexp)."""

    def __init__(self, model, d, lr=1e-3, n_epochs=200, device='cpu'):
        self.model = model.to(device)
        self.d = d
        self.device = device
        self.optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=n_epochs, eta_min=lr * 0.01
        )

    def train_step(self, x0_spd, x1_spd, regime_labels):
        self.model.train()
        x0_spd = x0_spd.to(self.device)
        x1_spd = x1_spd.to(self.device)
        regime_labels = regime_labels.to(self.device)

        x0_vec = sym_to_vec(x0_spd)
        x1_vec = sym_to_vec(x1_spd)

        batch = x0_vec.shape[0]
        t = torch.rand(batch, 1, device=self.device)
        x_t = (1 - t) * x0_vec + t * x1_vec
        u_t = x1_vec - x0_vec

        v_pred = self.model(t=t.squeeze(-1), x=x_t, regime=regime_labels,
                            use_cfg_dropout=False)
        loss = torch.mean((v_pred - u_t) ** 2)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        return loss.item()

    def train_epoch(self, dataloader):
        losses = []
        for x0, x1, labels in dataloader:
            losses.append(self.train_step(x0, x1, labels))
        self.scheduler.step()
        return sum(losses) / len(losses)

    @torch.no_grad()
    def sample(self, x0_spd, regime_labels, n_steps=50):
        self.model.eval()
        x0_spd = x0_spd.to(self.device)
        regime_labels = regime_labels.to(self.device)
        x_t = sym_to_vec(x0_spd)
        dt = 1.0 / n_steps
        for k in range(n_steps):
            t_k = torch.full((x_t.shape[0],), k * dt, device=self.device)
            v = self.model(t=t_k, x=x_t, regime=regime_labels,
                           use_cfg_dropout=False)
            x_t = x_t + dt * v
        return vec_to_sym(x_t, self.d)


# ===================================================================
# Geometry Arm 2: Log-Euclidean (matlog pullback, linear CFM in log-space)
# ===================================================================
class LogEuclideanTrainer:
    """
    Flow matching via the Log-Euclidean diffeomorphism.
    Maps to log-space, does LINEAR interpolation there, maps back via matexp.
    Guarantees SPD, but treats the log-space as flat (ignoring curvature).
    """

    def __init__(self, model, d, lr=1e-3, n_epochs=200, device='cpu'):
        self.model = model.to(device)
        self.d = d
        self.device = device
        self.optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=n_epochs, eta_min=lr * 0.01
        )

    def _spd_to_vec(self, X):
        return sym_to_vec(mat_log_spd(X))

    def _vec_to_spd(self, v):
        return mat_exp_spd(vec_to_sym(v, self.d))

    def train_step(self, x0_spd, x1_spd, regime_labels):
        self.model.train()
        x0_spd = x0_spd.to(self.device)
        x1_spd = x1_spd.to(self.device)
        regime_labels = regime_labels.to(self.device)

        x0_vec = self._spd_to_vec(x0_spd)
        x1_vec = self._spd_to_vec(x1_spd)

        batch = x0_vec.shape[0]
        t = torch.rand(batch, 1, device=self.device)
        x_t = (1 - t) * x0_vec + t * x1_vec
        u_t = x1_vec - x0_vec

        v_pred = self.model(t=t.squeeze(-1), x=x_t, regime=regime_labels,
                            use_cfg_dropout=False)
        loss = torch.mean((v_pred - u_t) ** 2)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        return loss.item()

    def train_epoch(self, dataloader):
        losses = []
        for x0, x1, labels in dataloader:
            losses.append(self.train_step(x0, x1, labels))
        self.scheduler.step()
        return sum(losses) / len(losses)

    @torch.no_grad()
    def sample(self, x0_spd, regime_labels, n_steps=50):
        self.model.eval()
        x0_spd = x0_spd.to(self.device)
        regime_labels = regime_labels.to(self.device)
        x_t = self._spd_to_vec(x0_spd)
        dt = 1.0 / n_steps
        for k in range(n_steps):
            t_k = torch.full((x_t.shape[0],), k * dt, device=self.device)
            v = self.model(t=t_k, x=x_t, regime=regime_labels,
                           use_cfg_dropout=False)
            x_t = x_t + dt * v
        return self._vec_to_spd(x_t)


# ===================================================================
# Geometry Arm 3: AIM Riemannian (Affine-Invariant Metric geodesics)
# ===================================================================
class AIMTrainer:
    """
    Flow matching using the Affine-Invariant Metric (AIM) on the SPD manifold.

    Key differences from Log-Euclidean:
      - Training interpolation follows the AIM geodesic (not a line in log-space)
      - Velocity targets are computed via the Riemannian Log map and
        parallel-transported to the identity tangent space
      - Sampling uses the Riemannian Exp map at each integration step

    This is the geometrically correct approach: the AIM geodesic preserves the
    determinant along the path (no "swelling effect"), and the AIRM distance is
    the natural Riemannian distance on SPD.

    Computational cost: ~3x per epoch vs Log-Euclidean (more eigendecompositions).
    """

    def __init__(self, model, d, lr=1e-3, n_epochs=200, device='cpu',
                 legacy_step=False):
        self.model = model.to(device)
        self.d = d
        self.device = device
        self.optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=n_epochs, eta_min=lr * 0.01
        )
        # legacy_step=True reproduces the original (transport -> Exp) update,
        # which needs X^{-1/2}. Default uses the algebraically identical
        # simplified update X^{1/2} exp(h W) X^{1/2} (no inverse square root).
        self.legacy_step = legacy_step
        self.reset_safeguard_stats()

    def reset_safeguard_stats(self):
        """Counters for how often the eigenvalue floor / SVD fallback fire."""
        self.safeguard_stats = {
            'n_matrices_projected': 0,   # matrices passed through _project_spd
            'n_clamped': 0,              # of those, how many had min eig < floor
            'n_eigh_fallback': 0,        # eigh failures -> SVD fallback (batches)
            'min_eig_seen': float('inf'),
        }

    def get_safeguard_stats(self):
        s = dict(self.safeguard_stats)
        n = max(s['n_matrices_projected'], 1)
        s['clamp_rate'] = s['n_clamped'] / n
        if s['min_eig_seen'] == float('inf'):
            s['min_eig_seen'] = None
        return s


    def train_step(self, x0_spd, x1_spd, regime_labels):
        self.model.train()
        regime_labels = regime_labels.to(self.device)
        batch = x0_spd.shape[0]

        # All geometry in float64 for numerical stability at high d
        x0 = x0_spd.to(device=self.device, dtype=torch.float64)
        x1 = x1_spd.to(device=self.device, dtype=torch.float64)

        # Sample t in (0, 0.99) to avoid 1/(1-t) blowup
        t = (torch.rand(batch, device=self.device, dtype=torch.float64)
             * 0.99 + 0.005)

        # ----------------------------------------------------------
        # AIM geodesic: gamma(t) = A^{1/2} (A^{-1/2} B A^{-1/2})^t A^{1/2}
        # ----------------------------------------------------------
        x0_sqrt = mat_sqrt_spd(x0)        # (B, d, d)
        x0_isqrt = mat_inv_sqrt_spd(x0)   # (B, d, d)
        M = x0_isqrt @ x1 @ x0_isqrt      # (B, d, d) SPD
        M_t = mat_power_spd(M, t)          # (B, d, d) M^t
        x_t = x0_sqrt @ M_t @ x0_sqrt     # (B, d, d) on geodesic

        # ----------------------------------------------------------
        # Conditional velocity at x_t (OT-CFM style):
        #   u_t = 1/(1-t) * Log_{x_t}(x1)
        # where Log_P(Q) = P^{1/2} log(P^{-1/2} Q P^{-1/2}) P^{1/2}
        # ----------------------------------------------------------
        xt_sqrt = mat_sqrt_spd(x_t)
        xt_isqrt = mat_inv_sqrt_spd(x_t)
        inner = xt_isqrt @ x1 @ xt_isqrt
        log_inner = mat_log_spd(inner)

        # Velocity in tangent space at x_t
        t_inv = 1.0 / (1.0 - t + 1e-5)     # (B,)
        u_at_xt = xt_sqrt @ log_inner @ xt_sqrt  # (B, d, d)
        u_at_xt = u_at_xt * t_inv.unsqueeze(-1).unsqueeze(-1)

        # ----------------------------------------------------------
        # Parallel transport to identity tangent space:
        #   PT_{x_t -> I}(V) = x_t^{-1/2} V x_t^{-1/2}
        # ----------------------------------------------------------
        u_at_I = xt_isqrt @ u_at_xt @ xt_isqrt   # (B, d, d) symmetric

        # Cast to model's dtype for network forward pass
        model_dtype = next(self.model.parameters()).dtype
        x_t_vec = sym_to_vec(mat_log_spd(x_t)).to(model_dtype)
        u_t_vec = sym_to_vec(u_at_I).to(model_dtype)

        v_pred = self.model(t=t.to(model_dtype), x=x_t_vec,
                            regime=regime_labels, use_cfg_dropout=False)

        loss = torch.mean((v_pred - u_t_vec) ** 2)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        return loss.item()


    def train_epoch(self, dataloader):
        losses = []
        for x0, x1, labels in dataloader:
            losses.append(self.train_step(x0, x1, labels))
        self.scheduler.step()
        return sum(losses) / len(losses)

    @torch.no_grad()
    def sample(self, x0_spd, regime_labels, n_steps=50):
        """
        Integrate the learned ODE on the SPD manifold using the Riemannian
        exponential map at each step. Output is guaranteed SPD.

        All geometric operations run in float64 for numerical stability at
        high d. The neural network forward pass stays in its native dtype.
        """
        self.model.eval()
        model_dtype = next(self.model.parameters()).dtype

        # Promote to float64 for all geometry
        x_t = x0_spd.to(device=self.device, dtype=torch.float64)
        regime_labels = regime_labels.to(self.device)
        dt = 1.0 / n_steps

        for k in range(n_steps):
            t_k = torch.full((x_t.shape[0],), k * dt, device=self.device)

            # Re-project x_t to clean SPD (symmetrize + eigenvalue clamp)
            x_t = self._project_spd(x_t)

            # Network input: log(x_t) vectorized â€” cast to model dtype
            x_t_vec = sym_to_vec(mat_log_spd(x_t)).to(model_dtype)

            # Predict velocity at identity tangent space
            v_pred = self.model(t=t_k, x=x_t_vec, regime=regime_labels,
                                use_cfg_dropout=False)
            # Cast prediction back to float64 for geometry
            W = vec_to_sym(v_pred.to(torch.float64), self.d)

            xt_sqrt = mat_sqrt_spd(x_t)
            if self.legacy_step:
                # Original: transport I -> x_t, then Exp_{x_t}(dt * V_xt)
                #   Exp_P(V) = P^{1/2} exp(P^{-1/2} V P^{-1/2}) P^{1/2}
                xt_isqrt = mat_inv_sqrt_spd(x_t)
                V_at_xt = xt_sqrt @ W @ xt_sqrt
                inner = xt_isqrt @ (dt * V_at_xt) @ xt_isqrt
                x_t = xt_sqrt @ mat_exp_spd(inner) @ xt_sqrt
            else:
                # Simplified (algebraically identical): the transport and the
                # inner whitening cancel, so Exp_{x_t}(dt*V_xt) =
                #   x_t^{1/2} exp(dt * W) x_t^{1/2}
                # -> no inverse square root, SPD by construction.
                x_t = xt_sqrt @ mat_exp_spd(dt * W) @ xt_sqrt

        # Final projection, then return in float32
        x_t = self._project_spd(x_t)
        return x_t.float()

    def _project_spd(self, X, min_eig=1e-6):
        """
        Project batch of matrices to SPD. Uses eigh, falls back to SVD
        if eigh fails. Records how often the safeguard actually fires.
        """
        X = 0.5 * (X + X.transpose(-1, -2))
        st = self.safeguard_stats
        st['n_matrices_projected'] += X.shape[0]
        try:
            evals, evecs = torch.linalg.eigh(X)
        except RuntimeError:
            # SVD fallback: for symmetric A, SVD gives U S V^T with U=V
            # so we reconstruct with clamped singular values
            st['n_eigh_fallback'] += 1
            U, S, Vh = torch.linalg.svd(X)
            st['n_clamped'] += int((S.min(dim=-1).values < min_eig).sum())
            S = torch.clamp(S, min=min_eig)
            return U @ torch.diag_embed(S) @ Vh
        min_e = evals.min(dim=-1).values
        st['n_clamped'] += int((min_e < min_eig).sum())
        st['min_eig_seen'] = min(st['min_eig_seen'], float(min_e.min()))
        evals = torch.clamp(evals, min=min_eig)
        return evecs @ torch.diag_embed(evals) @ evecs.transpose(-1, -2)




# ===================================================================
# Unconditional wrapper (drops regime labels)
# ===================================================================
class UnconditionalTrainer:
    """Wraps any trainer to always pass regime=0 (unconditional)."""

    def __init__(self, base_trainer):
        self.base = base_trainer
        self.d = base_trainer.d
        self.device = base_trainer.device

    def train_step(self, x0, x1, regime_labels):
        fake = torch.zeros_like(regime_labels)
        return self.base.train_step(x0, x1, fake)

    def train_epoch(self, dataloader):
        losses = []
        for x0, x1, labels in dataloader:
            losses.append(self.train_step(x0, x1, labels))
        self.base.scheduler.step()
        return sum(losses) / len(losses)

    @torch.no_grad()
    def sample(self, x0, regime_labels, n_steps=50):
        fake = torch.zeros_like(regime_labels)
        return self.base.sample(x0, fake, n_steps)


def robust_spd_project(X, min_eig=1e-4):
    """
    Robustly project a batch of matrices to SPD by:
      1. Symmetrizing
      2. Clamping eigenvalues to min_eig via eigendecomposition
    Falls back to SVD if eigh fails (SVD is guaranteed to converge).
    """
    X = 0.5 * (X + X.transpose(-1, -2))
    try:
        evals, evecs = torch.linalg.eigh(X)
        evals = torch.clamp(evals, min=min_eig)
        return evecs @ torch.diag_embed(evals) @ evecs.transpose(-1, -2)
    except torch._C._LinAlgError:
        U, S, Vh = torch.linalg.svd(X)
        S = torch.clamp(S, min=min_eig)
        return U @ torch.diag_embed(S) @ Vh


# ===================================================================
# Train-and-evaluate with VAL checkpoint selection, TEST reporting
# ===================================================================
def train_and_evaluate(trainer, train_loader, val_x0, val_labels, val_true_cov,
                       test_x0, test_labels, test_true_cov,
                       n_epochs=200, eval_every=5, condition_name=""):
    best_val_frob = float('inf')
    best_state_dict = None
    best_epoch = 0

    for epoch in range(1, n_epochs + 1):
        avg_loss = trainer.train_epoch(train_loader)

        if epoch % eval_every == 0:
            # Evaluate on VALIDATION set only
            val_pred = trainer.sample(val_x0, val_labels, n_steps=50)
            val_pred_cpu = val_pred.cpu()
            val_pred_cpu = 0.5 * (val_pred_cpu + val_pred_cpu.transpose(-1, -2))

            val_pred_cpu = robust_spd_project(val_pred_cpu)

            val_metrics = evaluate_all(val_pred_cpu, val_true_cov)
            val_summary = summarize_metrics(val_metrics)
            val_frob = val_summary['frobenius_error_mean']

            if val_frob < best_val_frob:
                best_val_frob = val_frob
                best_epoch = epoch
                model_ref = (trainer.model if hasattr(trainer, 'model')
                             else trainer.base.model)
                best_state_dict = {
                    k: v.clone() for k, v in model_ref.state_dict().items()
                }

            if epoch % 100 == 0:
                print(f"  [{condition_name}] Epoch {epoch}: loss={avg_loss:.4f}, "
                      f"val_Frob={val_frob:.4f}"
                      + (" *best*" if val_frob <= best_val_frob else ""))

    # --- Restore best and evaluate on TEST set (once) ---
    if best_state_dict is not None:
        model_ref = (trainer.model if hasattr(trainer, 'model')
                     else trainer.base.model)
        model_ref.load_state_dict(best_state_dict)

    # Safeguard instrumentation (AIM only)
    aim = trainer if isinstance(trainer, AIMTrainer) else getattr(trainer, 'base', None)
    aim = aim if isinstance(aim, AIMTrainer) else None
    val_sg = None
    if aim is not None:
        val_sg = aim.get_safeguard_stats()
        aim.reset_safeguard_stats()

    test_pred = trainer.sample(test_x0, test_labels, n_steps=50)
    test_pred_cpu = test_pred.cpu()
    test_pred_cpu = 0.5 * (test_pred_cpu + test_pred_cpu.transpose(-1, -2))

    spd_count = is_spd(test_pred_cpu).sum().item()

    # How many predictions the evaluation-time projection actually changes
    try:
        min_eigs = torch.linalg.eigvalsh(test_pred_cpu.double()).min(dim=-1).values
        n_eval_clamped = int((min_eigs < 1e-4).sum())
    except RuntimeError:
        n_eval_clamped = -1

    # Project to SPD for stable metric computation (does not affect spd_count)
    test_pred_cpu = robust_spd_project(test_pred_cpu)

    test_metrics = evaluate_all(test_pred_cpu, test_true_cov)
    test_summary = summarize_metrics(test_metrics)
    test_summary['spd_fraction'] = spd_count / test_pred_cpu.shape[0]
    test_summary['best_epoch'] = best_epoch
    test_summary['n_eval_clamped'] = n_eval_clamped
    if aim is not None:
        test_summary['safeguard_val_cumulative'] = val_sg
        test_summary['safeguard_test'] = aim.get_safeguard_stats()

    sg_str = ""
    if aim is not None:
        sg = test_summary['safeguard_test']
        sg_str = (f", clamp_rate(test)={sg['clamp_rate']:.4f}, "
                  f"svd_fallbacks={sg['n_eigh_fallback']}")
    print(f"  [{condition_name}] Best val epoch={best_epoch}, "
          f"TEST Frob={test_summary['frobenius_error_mean']:.4f}, "
          f"SPD={spd_count}/{test_pred_cpu.shape[0]}{sg_str}")
    return test_summary


# ===================================================================
# Single-seed run
# ===================================================================
def run_single_seed(seed, args):
    d = args.d
    input_dim = d * (d + 1) // 2
    n_regimes = args.n_regimes
    n_epochs = args.n_epochs
    lr = args.lr
    batch_size = args.batch_size
    device = args.device
    hidden_dim = args.hidden_dim
    n_layers = args.n_layers

    torch.manual_seed(seed)
    np.random.seed(seed)

    # --- Data generation (3-way split, shared regime covariances) ---
    data_seed = args.data_seed
    regime_gen = RegimeSwitchingCovarianceProcess(
        d=d, n_regimes=n_regimes, n_windows=10, n_samples_per_window=10,
        transition_prob=args.transition_prob,
        regime_separation=args.regime_separation, seed=data_seed,
        commuting=args.commuting,
    )
    regime_data = regime_gen.generate()
    shared_regime_covs = regime_data['regime_covariances']

    def make_split(split_seed, n_windows):
        proc = RegimeSwitchingCovarianceProcess(
            d=d, n_regimes=n_regimes, n_windows=n_windows,
            n_samples_per_window=args.n_samples_per_window,
            transition_prob=args.transition_prob,
            regime_separation=args.regime_separation,
            seed=split_seed, regime_covariances=shared_regime_covs,
            commuting=args.commuting,
        )
        data = proc.generate()
        x0, x1, labels = proc.make_flow_matching_dataset(data)
        return data, x0, x1, labels

    train_data, train_x0, train_x1, train_labels = make_split(
        data_seed + 1, args.n_windows_train)
    val_data, val_x0, val_x1, val_labels = make_split(
        data_seed + 2, args.n_windows_val)
    test_data, test_x0, test_x1, test_labels = make_split(
        data_seed + 3, args.n_windows_test)

    train_dataset = RegimeSwitchingDataset(train_x0, train_x1, train_labels)
    train_loader = DataLoader(train_dataset, batch_size=batch_size,
                              shuffle=True, drop_last=True)

    n_val = min(200, val_x0.shape[0])
    n_test = min(200, test_x0.shape[0])

    val_x0_e = val_x0[:n_val]
    val_labels_e = val_labels[:n_val]
    val_true_cov = val_data['true_covariances'][:n_val]

    test_x0_e = test_x0[:n_test]
    test_labels_e = test_labels[:n_test]
    test_true_cov = test_data['true_covariances'][:n_test]
    test_obs = test_data['observations'][:n_test]

    results = {}

    # Helper to create a fresh model
    def make_model():
        torch.manual_seed(seed)
        return VelocityNet(input_dim=input_dim, n_regimes=n_regimes,
                           hidden_dim=hidden_dim, n_layers=n_layers,
                           regime_dropout=0.0)

    # (name, trainer class, conditional?, short tag)
    condition_table = [
        ('AIM + Regime',       AIMTrainer,          True,  'AIM+Regime'),
        ('AIM + Uncond',       AIMTrainer,          False, 'AIM+Uncond'),
        ('LogEucl + Regime',   LogEuclideanTrainer, True,  'LogE+Regime'),
        ('LogEucl + Uncond',   LogEuclideanTrainer, False, 'LogE+Uncond'),
        ('Euclidean + Regime', EuclideanTrainer,    True,  'Eucl+Regime'),
        ('Euclidean + Uncond', EuclideanTrainer,    False, 'Eucl+Uncond'),
    ]
    selected = set(args.conditions_list)

    for name, cls, is_cond, tag in condition_table:
        if name not in selected:
            continue
        print(f"\n  --- {name} ---")
        t0 = time.time()
        kwargs = dict(d=d, lr=lr, n_epochs=n_epochs, device=device)
        if cls is AIMTrainer:
            kwargs['legacy_step'] = args.aim_legacy_step
        trainer = cls(make_model(), **kwargs)
        if not is_cond:
            trainer = UnconditionalTrainer(trainer)
        results[name] = train_and_evaluate(
            trainer, train_loader,
            val_x0_e, val_labels_e, val_true_cov,
            test_x0_e, test_labels_e, test_true_cov,
            n_epochs=n_epochs, condition_name=tag
        )
        results[name]['wall_clock_s'] = time.time() - t0

    # ============== Classical Baselines ==============
    # Sample Covariance
    sample_pred = SampleCovarianceEstimator().estimate(test_obs)
    m = evaluate_all(sample_pred, test_true_cov)
    s = summarize_metrics(m)
    s['spd_fraction'] = 1.0
    results['Sample Cov'] = s

    # Ledoit-Wolf
    lw_pred = LedoitWolfEstimator().estimate(test_obs)
    m = evaluate_all(lw_pred, test_true_cov)
    s = summarize_metrics(m)
    s['spd_fraction'] = 1.0
    results['Ledoit-Wolf'] = s

    # Regime Mean: pooled sample covariance per regime from training data
    # (A fair "label-only" baseline: knows the regime, averages training sample covs)
    regime_mean_preds = torch.zeros_like(test_true_cov)
    for k in range(n_regimes):
        train_mask = train_data['regime_labels'] == k
        regime_mean = train_data['sample_covariances'][train_mask].mean(dim=0)
        test_mask = test_data['regime_labels'][:n_test] == k
        regime_mean_preds[test_mask] = regime_mean
    m = evaluate_all(regime_mean_preds, test_true_cov)
    s = summarize_metrics(m)
    s['spd_fraction'] = 1.0
    results['Regime Mean'] = s

    return results


# ===================================================================
# Multi-seed aggregation
# ===================================================================
def aggregate_seeds(all_results, methods):
    agg = {}
    metrics_keys = ['frobenius_error_mean', 'airm_distance_mean',
                    'log_euclidean_distance_mean', 'spd_fraction']

    for method in methods:
        agg[method] = {}
        for mk in metrics_keys:
            vals = [r[method].get(mk, float('nan')) for r in all_results]
            agg[method][mk + '_mean'] = float(np.mean(vals))
            agg[method][mk + '_std'] = float(np.std(vals))
        # Wall-clock (only for ML methods)
        wc = [r[method].get('wall_clock_s', 0) for r in all_results]
        if any(w > 0 for w in wc):
            agg[method]['wall_clock_mean'] = float(np.mean(wc))
        agg[method]['per_seed'] = [r[method] for r in all_results]
    return agg


# ===================================================================
# Main
# ===================================================================

# ===================================================================
# Main
# ===================================================================
ALL_ML_METHODS = ['AIM + Regime', 'AIM + Uncond',
                  'LogEucl + Regime', 'LogEucl + Uncond',
                  'Euclidean + Regime', 'Euclidean + Uncond']
CONDITION_ALIASES = {
    'aim_r': 'AIM + Regime', 'aim_u': 'AIM + Uncond',
    'le_r': 'LogEucl + Regime', 'le_u': 'LogEucl + Uncond',
    'eu_r': 'Euclidean + Regime', 'eu_u': 'Euclidean + Uncond',
}


def paired_t(diffs):
    """Paired t-statistic (ddof=1) and two-sided p-value if scipy is present."""
    diffs = np.asarray(diffs, dtype=float)
    n = len(diffs)
    if n < 2:
        return float('nan'), float('nan')
    t = np.mean(diffs) / (np.std(diffs, ddof=1) / np.sqrt(n) + 1e-12)
    try:
        from scipy import stats
        p = float(2 * stats.t.sf(abs(t), df=n - 1))
    except ImportError:
        p = float('nan')
    return float(t), p


def main():
    parser = argparse.ArgumentParser(
        description='3x2 Ablation: {Euclidean, LogEuclidean, AIM} x '
                    '{Unconditional, Regime}')
    parser.add_argument('--n_seeds', type=int, default=5)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--d', type=int, default=5)
    parser.add_argument('--n_regimes', type=int, default=2)
    parser.add_argument('--n_windows_train', type=int, default=2000)
    parser.add_argument('--n_windows_val', type=int, default=500)
    parser.add_argument('--n_windows_test', type=int, default=500)
    parser.add_argument('--n_samples_per_window', type=int, default=100)
    parser.add_argument('--transition_prob', type=float, default=0.05)
    parser.add_argument('--regime_separation', type=float, default=2.0)
    parser.add_argument('--data_seed', type=int, default=42)
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--n_layers', type=int, default=4)
    parser.add_argument('--n_epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--batch_size', type=int, default=128)
    # --- New options ---
    parser.add_argument('--commuting', action='store_true',
                        help='All SPD matrices share one eigenbasis (tests the '
                             'AIRM = Log-Euclidean commuting-case result).')
    parser.add_argument('--conditions', type=str, default='all',
                        help="Comma list of: aim_r,aim_u,le_r,le_u,eu_r,eu_u "
                             "(default: all six).")
    parser.add_argument('--aim_legacy_step', action='store_true',
                        help='Use the original AIM sampling step (with X^{-1/2}) '
                             'instead of the simplified X^{1/2} exp(hW) X^{1/2}.')
    parser.add_argument('--tag', type=str, default='',
                        help='Optional suffix for the results filename.')

    args = parser.parse_args()
    if args.conditions == 'all':
        args.conditions_list = list(ALL_ML_METHODS)
    else:
        args.conditions_list = [CONDITION_ALIASES[c.strip()]
                                for c in args.conditions.split(',') if c.strip()]

    print("=" * 80)
    print("3x2 ABLATION: {Euclidean, Log-Euclidean, AIM} x {Uncond, Regime}")
    print("=" * 80)
    print(f"  d={args.d}, seeds={args.n_seeds}, epochs={args.n_epochs}")
    print(f"  hidden_dim={args.hidden_dim}, n_layers={args.n_layers}")
    print(f"  device={args.device}")
    print(f"  train/val/test: {args.n_windows_train}/{args.n_windows_val}/"
          f"{args.n_windows_test}")
    print(f"  commuting={args.commuting}, aim_legacy_step={args.aim_legacy_step}")
    print(f"  conditions={args.conditions_list}")
    print("=" * 80)

    seeds = list(range(100, 100 + args.n_seeds))
    all_results = []
    total_start = time.time()

    for i, seed in enumerate(seeds):
        print(f"\n{'#' * 80}")
        print(f"# SEED {seed} ({i+1}/{args.n_seeds})")
        print(f"{'#' * 80}")
        seed_start = time.time()
        result = run_single_seed(seed, args)
        elapsed = time.time() - seed_start
        print(f"  Seed {seed} completed in {elapsed:.1f}s")
        all_results.append(result)

    total_elapsed = time.time() - total_start

    # ------------------------------------------------------------------
    # Aggregate
    # ------------------------------------------------------------------
    ml_methods = [m for m in ALL_ML_METHODS if m in args.conditions_list]
    baseline_methods = ['Sample Cov', 'Ledoit-Wolf', 'Regime Mean']
    all_methods = ml_methods + baseline_methods

    agg = aggregate_seeds(all_results, all_methods)

    print("\n" + "=" * 90)
    print(f"AGGREGATE RESULTS ({args.n_seeds} seeds, d={args.d}"
          f"{', COMMUTING' if args.commuting else ''})")
    print("=" * 90)

    header = (f"{'Method':<25} {'Frob':>14} {'AIRM':>14} "
              f"{'LE':>14} {'SPD%':>8} {'Time':>8}")
    print(f"\n{header}")
    print("-" * 83)

    for name in all_methods:
        a = agg[name]
        frob = f"{a['frobenius_error_mean_mean']:.3f}+/-{a['frobenius_error_mean_std']:.3f}"
        airm = f"{a['airm_distance_mean_mean']:.3f}+/-{a['airm_distance_mean_std']:.3f}"
        le = f"{a['log_euclidean_distance_mean_mean']:.3f}+/-{a['log_euclidean_distance_mean_std']:.3f}"
        spd = f"{a['spd_fraction_mean'] * 100:.1f}%"
        wc = f"{a.get('wall_clock_mean', 0):.0f}s" if a.get('wall_clock_mean', 0) > 0 else "-"
        print(f"{name:<25} {frob:>14} {airm:>14} {le:>14} {spd:>8} {wc:>8}")

    save_extra = {}
    have = set(ml_methods)

    # ------------------------------------------------------------------
    # Interaction analyses (only if all four required arms were run)
    # ------------------------------------------------------------------
    def interaction(geo_u, geo_r):
        vals = []
        for r in all_results:
            base = r['Euclidean + Uncond']['airm_distance_mean']
            geo = r[geo_u]['airm_distance_mean']
            reg = r['Euclidean + Regime']['airm_distance_mean']
            both = r[geo_r]['airm_distance_mean']
            vals.append((base - both) - ((base - geo) + (base - reg)))
        return np.array(vals)

    for label, gu, gr, key in [('AIM', 'AIM + Uncond', 'AIM + Regime', 'interaction_aim'),
                               ('LogEuclidean', 'LogEucl + Uncond', 'LogEucl + Regime',
                                'interaction_logeucl')]:
        if {gu, gr, 'Euclidean + Uncond', 'Euclidean + Regime'} <= have:
            vals = interaction(gu, gr)
            t, p = paired_t(vals)
            print("\n" + "-" * 83)
            print(f"Interaction Effect: {label} (AIRM metric, per-seed):")
            print(f"  Synergy: {np.mean(vals):+.4f} +/- {np.std(vals, ddof=1) if len(vals) > 1 else 0:.4f}")
            print(f"  t-stat: {t:.2f} (df={len(vals)-1}), p={p:.4f}")
            save_extra[key] = {'mean': float(np.mean(vals)),
                               'per_seed': [float(x) for x in vals],
                               't': t, 'p': p}

    # ------------------------------------------------------------------
    # Regime effect within each geometry (Regime vs Uncond, paired)
    # ------------------------------------------------------------------
    for geo in ['AIM', 'LogEucl', 'Euclidean']:
        r_name, u_name = f'{geo} + Regime', f'{geo} + Uncond'
        if {r_name, u_name} <= have:
            dd = [r[u_name]['airm_distance_mean'] - r[r_name]['airm_distance_mean']
                  for r in all_results]
            t, p = paired_t(dd)
            print(f"\nRegime effect within {geo} (AIRM, Uncond - Regime): "
                  f"{np.mean(dd):+.4f}, t={t:.2f}, p={p:.4f}")
            save_extra[f'regime_effect_{geo.lower()}'] = {
                'mean': float(np.mean(dd)), 'per_seed': [float(x) for x in dd],
                't': t, 'p': p}

    # ------------------------------------------------------------------
    # AIM vs LogEucl head-to-head (regime-conditional), on AIRM and LE
    # ------------------------------------------------------------------
    if {'AIM + Regime', 'LogEucl + Regime'} <= have:
        print("\nAIM vs LogEuclidean (Regime-Conditional):")
        h2h = {}
        for metric in ['airm_distance_mean', 'log_euclidean_distance_mean',
                       'frobenius_error_mean']:
            dd = [r['LogEucl + Regime'][metric] - r['AIM + Regime'][metric]
                  for r in all_results]  # positive => AIM better
            t, p = paired_t(dd)
            print(f"  {metric:<30}: (LE - AIM) = {np.mean(dd):+.4f}, "
                  f"t={t:.2f}, p={p:.4f}")
            h2h[metric] = {'mean': float(np.mean(dd)),
                           'per_seed': [float(x) for x in dd], 't': t, 'p': p}
        save_extra['aim_vs_logeucl'] = h2h

    # ------------------------------------------------------------------
    # Safeguard trigger rates (AIM arms)
    # ------------------------------------------------------------------
    sg_summary = {}
    for name in ml_methods:
        if not name.startswith('AIM'):
            continue
        rates = [r[name]['safeguard_test']['clamp_rate'] for r in all_results]
        fallbacks = [r[name]['safeguard_test']['n_eigh_fallback'] for r in all_results]
        val_rates = [r[name]['safeguard_val_cumulative']['clamp_rate'] for r in all_results]
        min_eigs = [r[name]['safeguard_test']['min_eig_seen'] for r in all_results]
        min_eigs = [m for m in min_eigs if m is not None]
        sg_summary[name] = {
            'test_clamp_rate_mean': float(np.mean(rates)),
            'val_clamp_rate_mean': float(np.mean(val_rates)),
            'svd_fallbacks_total': int(np.sum(fallbacks)),
            'min_eig_seen': float(np.min(min_eigs)) if min_eigs else None,
        }
    if sg_summary:
        print("\nAIM safeguard triggers (eigenvalue floor 1e-6, per projected matrix):")
        for name, s in sg_summary.items():
            print(f"  {name:<16}: test clamp rate={s['test_clamp_rate_mean']:.5f}, "
                  f"val clamp rate={s['val_clamp_rate_mean']:.5f}, "
                  f"SVD fallbacks={s['svd_fallbacks_total']}, "
                  f"min eig seen={s['min_eig_seen']}")
    save_extra['safeguard_summary'] = sg_summary

    print(f"\nTotal time: {total_elapsed:.1f}s ({total_elapsed/60:.1f} min)")

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    os.makedirs('results', exist_ok=True)
    suffix = ''
    if args.commuting:
        suffix += '_comm'
    if args.aim_legacy_step:
        suffix += '_legacy'
    if args.tag:
        suffix += f'_{args.tag}'
    save_path = f'results/ablation_3x2_d{args.d}_s{args.n_seeds}{suffix}.json'

    def make_serializable(obj):
        if isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [make_serializable(v) for v in obj]
        elif isinstance(obj, (torch.Tensor, np.ndarray)):
            return float(obj)
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        return obj

    save_data = {
        'args': vars(args),
        'seeds': seeds,
        'aggregate': make_serializable(agg),
        'per_seed': make_serializable(all_results),
        **make_serializable(save_extra),
    }

    with open(save_path, 'w') as f:
        json.dump(save_data, f, indent=2)
    print(f"\nResults saved to {save_path}")


if __name__ == '__main__':
    main()
