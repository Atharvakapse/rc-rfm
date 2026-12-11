"""
2x2 Ablation Study: The key experiment for the paper.

Trains 4 separate models to prove the interaction effect:
  1. Euclidean + Unconditional  (no matlog, no regime)
  2. Euclidean + Regime-Cond    (no matlog, with regime)
  3. Riemannian + Unconditional (matlog, no regime)
  4. Riemannian + Regime-Cond   (matlog, with regime) <- OURS

The scientific claim: geometry matters MORE when regimes shift.
This is proven when (4) outperforms the sum of individual improvements
from (2) and (3) over baseline (1).
"""

import sys
import os
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
import torch.optim as optim
import yaml
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.spd_utils import mat_log_spd, mat_exp_spd, sym_to_vec, vec_to_sym, is_spd
from src.data.synthetic import RegimeSwitchingCovarianceProcess, RegimeSwitchingDataset
from src.models.velocity_net import VelocityNet
from src.metrics.evaluation import evaluate_all, summarize_metrics
from src.baselines.classical import (
    SampleCovarianceEstimator, LedoitWolfEstimator
)


class EuclideanTrainer:
    """
    Flow matching trainer that works directly in Euclidean space
    (no matlog/matexp). Serves as the ablation control for the
    Riemannian component.
    
    Note: this does NOT guarantee SPD outputs. That's the point -
    we show that the Riemannian version is needed.
    """
    
    def __init__(self, model, d, lr=1e-3, device='cpu'):
        self.model = model.to(device)
        self.d = d
        self.device = device
        self.optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=200, eta_min=lr * 0.01
        )
    
    def _spd_to_vec(self, X):
        """Euclidean: just vectorize the upper triangle (NO matlog)."""
        return sym_to_vec(X)
    
    def _vec_to_mat(self, v):
        """Euclidean: just unvectorize (NO matexp, no SPD guarantee)."""
        return vec_to_sym(v, self.d)
    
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
            v = self.model(t=t_k, x=x_t, regime=regime_labels, use_cfg_dropout=False)
            x_t = x_t + dt * v
        return self._vec_to_mat(x_t)


class UnconditionalTrainer:
    """
    Wrapper that ignores regime labels during training and inference.
    Works with either Riemannian or Euclidean base trainer.
    """
    
    def __init__(self, base_trainer):
        self.base = base_trainer
        self.d = base_trainer.d
        self.device = base_trainer.device
        # The model still has regime embedding, but we always pass regime=0
    
    def train_step(self, x0, x1, regime_labels):
        # Replace all regime labels with 0 (unconditional)
        fake_labels = torch.zeros_like(regime_labels)
        return self.base.train_step(x0, x1, fake_labels)
    
    def train_epoch(self, dataloader):
        losses = []
        for x0, x1, labels in dataloader:
            losses.append(self.train_step(x0, x1, labels))
        self.base.scheduler.step()
        return sum(losses) / len(losses)
    
    @torch.no_grad()
    def sample(self, x0, regime_labels, n_steps=50):
        fake_labels = torch.zeros_like(regime_labels)
        return self.base.sample(x0, fake_labels, n_steps)


def train_and_evaluate(trainer, train_loader, x0_test, labels_test, true_cov,
                       n_epochs=200, eval_every=10, condition_name=""):
    """Train a model and return best eval metrics."""
    best_frob = float('inf')
    best_metrics = None
    best_epoch = 0
    
    for epoch in range(1, n_epochs + 1):
        avg_loss = trainer.train_epoch(train_loader)
        
        if epoch % eval_every == 0:
            pred = trainer.sample(x0_test, labels_test, n_steps=50)
            pred_cpu = pred.cpu()
            
            # Force symmetry for Euclidean predictions
            pred_cpu = 0.5 * (pred_cpu + pred_cpu.transpose(-1, -2))
            
            # Check SPD and fix if needed (for Euclidean)
            spd_count = is_spd(pred_cpu).sum().item()
            
            # For non-SPD predictions, add regularization for metrics
            eigvals = torch.linalg.eigvalsh(pred_cpu)
            min_eig = eigvals.min(dim=-1).values
            needs_fix = min_eig < 1e-6
            if needs_fix.any():
                shift = torch.clamp(-min_eig + 0.01, min=0.0)
                eye = torch.eye(pred_cpu.shape[-1]).unsqueeze(0)
                pred_cpu = pred_cpu + shift.unsqueeze(-1).unsqueeze(-1) * eye
            
            metrics = evaluate_all(pred_cpu, true_cov)
            summary = summarize_metrics(metrics)
            frob = summary['frobenius_error_mean']
            
            if frob < best_frob:
                best_frob = frob
                best_metrics = summary
                best_metrics['spd_fraction'] = spd_count / pred_cpu.shape[0]
                best_epoch = epoch
            
            if epoch % 50 == 0:
                print(f"  [{condition_name}] Epoch {epoch}: loss={avg_loss:.4f}, "
                      f"Frob={frob:.4f}, SPD={spd_count}/{pred_cpu.shape[0]}"
                      + (" *best*" if frob <= best_frob else ""))
    
    print(f"  [{condition_name}] Best: epoch={best_epoch}, Frob={best_frob:.4f}")
    return best_metrics


def run_ablation():
    """Run the full 2x2 ablation study."""
    
    # Load config
    config_path = Path(__file__).parent.parent / 'configs' / 'synthetic_2regime.yaml'
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    
    d = cfg['data']['d']
    input_dim = d * (d + 1) // 2
    n_regimes = cfg['data']['n_regimes']
    n_epochs = cfg['training']['n_epochs']
    lr = float(cfg['training']['lr'])
    batch_size = cfg['training']['batch_size']
    
    torch.manual_seed(cfg['data']['seed'])
    np.random.seed(cfg['data']['seed'])
    
    # Generate data (same for all conditions)
    print("Generating data...")
    proc = RegimeSwitchingCovarianceProcess(
        d=d, n_regimes=n_regimes,
        n_windows=cfg['data']['n_windows'],
        n_samples_per_window=cfg['data']['n_samples_per_window'],
        transition_prob=cfg['data']['transition_prob'],
        regime_separation=cfg['data']['regime_separation'],
        seed=cfg['data']['seed'],
    )
    data = proc.generate()
    x0, x1, labels = proc.make_flow_matching_dataset(data)
    dataset = RegimeSwitchingDataset(x0, x1, labels)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    
    # Test data (same regime covariances)
    test_proc = RegimeSwitchingCovarianceProcess(
        d=d, n_regimes=n_regimes,
        n_windows=cfg['data'].get('n_windows_test', 500),
        n_samples_per_window=cfg['data']['n_samples_per_window'],
        transition_prob=cfg['data']['transition_prob'],
        regime_separation=cfg['data']['regime_separation'],
        seed=cfg['data']['seed'] + 1000,
        regime_covariances=data['regime_covariances'],
    )
    test_data = test_proc.generate()
    x0_test, x1_test, labels_test = test_proc.make_flow_matching_dataset(test_data)
    
    n_eval = min(200, x0_test.shape[0])
    x0_eval = x0_test[:n_eval]
    labels_eval = labels_test[:n_eval]
    true_cov = test_data['true_covariances'][:n_eval]
    test_obs = test_data['observations'][:n_eval]
    
    results = {}
    
    # ======================================================
    # Condition 1: Riemannian + Regime-Conditional (OURS)
    # ======================================================
    print("\n" + "=" * 60)
    print("Condition 1/4: Riemannian + Regime-Conditional (OURS)")
    print("=" * 60)
    torch.manual_seed(cfg['data']['seed'])
    
    from src.training.cfm_trainer import RCRFMTrainer
    model_1 = VelocityNet(input_dim=input_dim, n_regimes=n_regimes,
                           hidden_dim=cfg['model']['hidden_dim'],
                           n_layers=cfg['model']['n_layers'],
                           regime_dropout=0.0)
    trainer_1 = RCRFMTrainer(model=model_1, d=d, lr=lr, device='cpu')
    results['Riemannian + Regime'] = train_and_evaluate(
        trainer_1, loader, x0_eval, labels_eval, true_cov,
        n_epochs=n_epochs, condition_name="Riem+Regime"
    )
    
    # ======================================================
    # Condition 2: Riemannian + Unconditional
    # ======================================================
    print("\n" + "=" * 60)
    print("Condition 2/4: Riemannian + Unconditional")
    print("=" * 60)
    torch.manual_seed(cfg['data']['seed'])
    
    model_2 = VelocityNet(input_dim=input_dim, n_regimes=n_regimes,
                           hidden_dim=cfg['model']['hidden_dim'],
                           n_layers=cfg['model']['n_layers'],
                           regime_dropout=0.0)
    base_trainer_2 = RCRFMTrainer(model=model_2, d=d, lr=lr, device='cpu')
    trainer_2 = UnconditionalTrainer(base_trainer_2)
    results['Riemannian + Uncond'] = train_and_evaluate(
        trainer_2, loader, x0_eval, labels_eval, true_cov,
        n_epochs=n_epochs, condition_name="Riem+Uncond"
    )
    
    # ======================================================
    # Condition 3: Euclidean + Regime-Conditional
    # ======================================================
    print("\n" + "=" * 60)
    print("Condition 3/4: Euclidean + Regime-Conditional")
    print("=" * 60)
    torch.manual_seed(cfg['data']['seed'])
    
    model_3 = VelocityNet(input_dim=input_dim, n_regimes=n_regimes,
                           hidden_dim=cfg['model']['hidden_dim'],
                           n_layers=cfg['model']['n_layers'],
                           regime_dropout=0.0)
    trainer_3 = EuclideanTrainer(model=model_3, d=d, lr=lr, device='cpu')
    results['Euclidean + Regime'] = train_and_evaluate(
        trainer_3, loader, x0_eval, labels_eval, true_cov,
        n_epochs=n_epochs, condition_name="Eucl+Regime"
    )
    
    # ======================================================
    # Condition 4: Euclidean + Unconditional
    # ======================================================
    print("\n" + "=" * 60)
    print("Condition 4/4: Euclidean + Unconditional")
    print("=" * 60)
    torch.manual_seed(cfg['data']['seed'])
    
    model_4 = VelocityNet(input_dim=input_dim, n_regimes=n_regimes,
                           hidden_dim=cfg['model']['hidden_dim'],
                           n_layers=cfg['model']['n_layers'],
                           regime_dropout=0.0)
    base_trainer_4 = EuclideanTrainer(model=model_4, d=d, lr=lr, device='cpu')
    trainer_4 = UnconditionalTrainer(base_trainer_4)
    results['Euclidean + Uncond'] = train_and_evaluate(
        trainer_4, loader, x0_eval, labels_eval, true_cov,
        n_epochs=n_epochs, condition_name="Eucl+Uncond"
    )
    
    # ======================================================
    # Classical baselines
    # ======================================================
    print("\n" + "=" * 60)
    print("Classical Baselines")
    print("=" * 60)
    
    sample_pred = SampleCovarianceEstimator().estimate(test_obs)
    lw_pred = LedoitWolfEstimator().estimate(test_obs)
    
    for name, pred in [('Sample Cov', sample_pred), ('Ledoit-Wolf', lw_pred)]:
        m = evaluate_all(pred, true_cov)
        s = summarize_metrics(m)
        s['spd_fraction'] = 1.0
        results[name] = s
        print(f"  {name}: Frob={s['frobenius_error_mean']:.4f}")
    
    # ======================================================
    # Print final table
    # ======================================================
    print("\n" + "=" * 70)
    print("2x2 ABLATION RESULTS")
    print("=" * 70)
    
    print(f"\n{'Method':<30} {'Frob':>8} {'AIRM':>8} {'LE':>8} {'SPD%':>6}")
    print("-" * 62)
    
    order = ['Riemannian + Regime', 'Riemannian + Uncond',
             'Euclidean + Regime', 'Euclidean + Uncond',
             'Sample Cov', 'Ledoit-Wolf']
    
    for name in order:
        r = results[name]
        spd_pct = r.get('spd_fraction', 1.0) * 100
        print(f"{name:<30} {r['frobenius_error_mean']:>8.4f} "
              f"{r['airm_distance_mean']:>8.4f} "
              f"{r['log_euclidean_distance_mean']:>8.4f} "
              f"{spd_pct:>5.1f}%")
    
    # Interaction effect analysis
    print("\n" + "-" * 62)
    print("Interaction Effect Analysis:")
    base = results['Euclidean + Uncond']['frobenius_error_mean']
    geo = results['Riemannian + Uncond']['frobenius_error_mean']
    reg = results['Euclidean + Regime']['frobenius_error_mean']
    both = results['Riemannian + Regime']['frobenius_error_mean']
    
    geo_gain = base - geo
    reg_gain = base - reg
    both_gain = base - both
    additive = geo_gain + reg_gain
    interaction = both_gain - additive
    
    print(f"  Baseline (Eucl+Uncond):     {base:.4f}")
    print(f"  Geometry gain:              {geo_gain:+.4f} (Riem+Uncond)")
    print(f"  Regime gain:                {reg_gain:+.4f} (Eucl+Regime)")
    print(f"  Expected additive:          {additive:+.4f}")
    print(f"  Actual combined gain:       {both_gain:+.4f} (Riem+Regime)")
    print(f"  Interaction (synergy):      {interaction:+.4f}")
    if interaction > 0:
        print(f"  --> POSITIVE synergy: geometry + regime > sum of parts")
    else:
        print(f"  --> Additive (no synergy detected)")
    
    # Save results
    os.makedirs(cfg['paths']['results_dir'], exist_ok=True)
    save_path = os.path.join(cfg['paths']['results_dir'], 'ablation_results.json')
    
    def make_serializable(obj):
        if isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (torch.Tensor, np.ndarray)):
            return float(obj)
        elif isinstance(obj, (np.integer, np.floating)):
            return float(obj)
        return obj
    
    with open(save_path, 'w') as f:
        json.dump(make_serializable(results), f, indent=2)
    print(f"\nResults saved to {save_path}")


if __name__ == '__main__':
    run_ablation()
