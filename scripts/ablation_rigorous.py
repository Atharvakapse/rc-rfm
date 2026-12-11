"""
Publication-Ready 2x2 Ablation Study with Multi-Seed and Train/Val/Test Split.

Fixes over the prototype ablation_2x2.py:
  1. Proper 3-way data split: Train (for gradient updates), Val (for checkpoint
     selection), Test (for final reported numbers). No data leakage.
  2. Multi-seed loop: runs N seeds and reports mean +/- std for every metric.
  3. Configurable dimension (d) and network capacity for scaling experiments.
  4. Device-agnostic: pass --device cuda on Colab, defaults to cpu.
  5. Saves per-seed and aggregate results to JSON for reproducibility.

Usage:
  python scripts/ablation_rigorous.py                       # d=5, cpu, 5 seeds
  python scripts/ablation_rigorous.py --device cuda          # d=5, gpu, 5 seeds
  python scripts/ablation_rigorous.py --d 10 --device cuda   # d=10, gpu
  python scripts/ablation_rigorous.py --d 25 --hidden_dim 512 --n_epochs 500 --device cuda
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

from src.spd_utils import mat_log_spd, mat_exp_spd, sym_to_vec, vec_to_sym, is_spd
from src.data.synthetic import RegimeSwitchingCovarianceProcess, RegimeSwitchingDataset
from src.models.velocity_net import VelocityNet
from src.metrics.evaluation import evaluate_all, summarize_metrics
from src.baselines.classical import SampleCovarianceEstimator, LedoitWolfEstimator


# ---------------------------------------------------------------------------
# Euclidean Trainer (ablation control -- no manifold mapping)
# ---------------------------------------------------------------------------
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

    def _spd_to_vec(self, X):
        return sym_to_vec(X)

    def _vec_to_mat(self, v):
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
            v = self.model(t=t_k, x=x_t, regime=regime_labels,
                           use_cfg_dropout=False)
            x_t = x_t + dt * v
        return self._vec_to_mat(x_t)


# ---------------------------------------------------------------------------
# Unconditional wrapper (drops regime labels)
# ---------------------------------------------------------------------------
class UnconditionalTrainer:
    """Wraps a base trainer to always pass regime=0 (unconditional)."""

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


# ---------------------------------------------------------------------------
# Core train-and-evaluate loop with VAL for checkpoint selection
# ---------------------------------------------------------------------------
def train_and_evaluate(trainer, train_loader, val_x0, val_labels, val_true_cov,
                       test_x0, test_labels, test_true_cov,
                       n_epochs=200, eval_every=5, condition_name=""):
    """
    Train a model, select best checkpoint using VALIDATION set,
    report final metrics on TEST set.
    """
    best_val_frob = float('inf')
    best_state_dict = None
    best_epoch = 0

    for epoch in range(1, n_epochs + 1):
        avg_loss = trainer.train_epoch(train_loader)

        if epoch % eval_every == 0:
            # --- Evaluate on VALIDATION set (for checkpoint selection) ---
            val_pred = trainer.sample(val_x0, val_labels, n_steps=50)
            val_pred_cpu = val_pred.cpu()
            val_pred_cpu = 0.5 * (val_pred_cpu + val_pred_cpu.transpose(-1, -2))

            # Eigenvalue shift for non-SPD preds so metrics don't NaN
            eigvals = torch.linalg.eigvalsh(val_pred_cpu)
            min_eig = eigvals.min(dim=-1).values
            needs_fix = min_eig < 1e-6
            if needs_fix.any():
                shift = torch.clamp(-min_eig + 0.01, min=0.0)
                eye = torch.eye(val_pred_cpu.shape[-1]).unsqueeze(0)
                val_pred_cpu = val_pred_cpu + shift.unsqueeze(-1).unsqueeze(-1) * eye

            val_metrics = evaluate_all(val_pred_cpu, val_true_cov)
            val_summary = summarize_metrics(val_metrics)
            val_frob = val_summary['frobenius_error_mean']

            if val_frob < best_val_frob:
                best_val_frob = val_frob
                best_epoch = epoch
                # Deep copy model weights
                best_state_dict = {
                    k: v.clone() for k, v in trainer.model.state_dict().items()
                } if hasattr(trainer, 'model') else {
                    k: v.clone() for k, v in trainer.base.model.state_dict().items()
                }

            if epoch % 50 == 0:
                print(f"  [{condition_name}] Epoch {epoch}: loss={avg_loss:.4f}, "
                      f"val_Frob={val_frob:.4f}"
                      + (" *best*" if val_frob <= best_val_frob else ""))

    # --- Restore best checkpoint and evaluate on TEST set ---
    if best_state_dict is not None:
        model_ref = trainer.model if hasattr(trainer, 'model') else trainer.base.model
        model_ref.load_state_dict(best_state_dict)

    test_pred = trainer.sample(test_x0, test_labels, n_steps=50)
    test_pred_cpu = test_pred.cpu()
    test_pred_cpu = 0.5 * (test_pred_cpu + test_pred_cpu.transpose(-1, -2))

    spd_count = is_spd(test_pred_cpu).sum().item()

    # Eigenvalue shift for metrics
    eigvals = torch.linalg.eigvalsh(test_pred_cpu)
    min_eig = eigvals.min(dim=-1).values
    needs_fix = min_eig < 1e-6
    if needs_fix.any():
        shift = torch.clamp(-min_eig + 0.01, min=0.0)
        eye = torch.eye(test_pred_cpu.shape[-1]).unsqueeze(0)
        test_pred_cpu = test_pred_cpu + shift.unsqueeze(-1).unsqueeze(-1) * eye

    test_metrics = evaluate_all(test_pred_cpu, test_true_cov)
    test_summary = summarize_metrics(test_metrics)
    test_summary['spd_fraction'] = spd_count / test_pred_cpu.shape[0]
    test_summary['best_epoch'] = best_epoch

    print(f"  [{condition_name}] Best val epoch={best_epoch}, "
          f"TEST Frob={test_summary['frobenius_error_mean']:.4f}, "
          f"SPD={spd_count}/{test_pred_cpu.shape[0]}")

    return test_summary


# ---------------------------------------------------------------------------
# Single-seed ablation run
# ---------------------------------------------------------------------------
def run_single_seed(seed, args):
    """Run the full 2x2 ablation for one seed. Returns results dict."""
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

    # ------------------------------------------------------------------
    # Data Generation with 3-way split (Train / Val / Test)
    # ------------------------------------------------------------------
    # Step 1: Generate regime covariances with a FIXED data seed
    #         (same regimes across seeds, only network init varies)
    data_seed = args.data_seed
    regime_gen = RegimeSwitchingCovarianceProcess(
        d=d, n_regimes=n_regimes,
        n_windows=10,  # dummy, we just want the regime covariances
        n_samples_per_window=10,
        transition_prob=args.transition_prob,
        regime_separation=args.regime_separation,
        seed=data_seed,
    )
    regime_data = regime_gen.generate()
    shared_regime_covs = regime_data['regime_covariances']

    # Step 2: Generate Train / Val / Test splits with DIFFERENT seeds
    #         but SAME regime covariances
    def make_split(split_seed, n_windows):
        proc = RegimeSwitchingCovarianceProcess(
            d=d, n_regimes=n_regimes,
            n_windows=n_windows,
            n_samples_per_window=args.n_samples_per_window,
            transition_prob=args.transition_prob,
            regime_separation=args.regime_separation,
            seed=split_seed,
            regime_covariances=shared_regime_covs,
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

    # Limit eval sizes for speed
    n_val = min(200, val_x0.shape[0])
    n_test = min(200, test_x0.shape[0])

    val_x0_eval = val_x0[:n_val]
    val_labels_eval = val_labels[:n_val]
    val_true_cov = val_data['true_covariances'][:n_val]

    test_x0_eval = test_x0[:n_test]
    test_labels_eval = test_labels[:n_test]
    test_true_cov = test_data['true_covariances'][:n_test]
    test_obs = test_data['observations'][:n_test]

    results = {}

    # Now seed the MODEL init with the per-run seed
    torch.manual_seed(seed)

    # ==================================================================
    # Condition 1: Riemannian + Regime-Conditional (OURS)
    # ==================================================================
    from src.training.cfm_trainer import RCRFMTrainer
    model_1 = VelocityNet(input_dim=input_dim, n_regimes=n_regimes,
                           hidden_dim=hidden_dim, n_layers=n_layers,
                           regime_dropout=0.0)
    trainer_1 = RCRFMTrainer(model=model_1, d=d, lr=lr, device=device)
    # Override scheduler T_max to match n_epochs
    trainer_1.scheduler = optim.lr_scheduler.CosineAnnealingLR(
        trainer_1.optimizer, T_max=n_epochs, eta_min=lr * 0.01)
    results['Riemannian + Regime'] = train_and_evaluate(
        trainer_1, train_loader,
        val_x0_eval, val_labels_eval, val_true_cov,
        test_x0_eval, test_labels_eval, test_true_cov,
        n_epochs=n_epochs, condition_name="Riem+Regime"
    )

    # ==================================================================
    # Condition 2: Riemannian + Unconditional
    # ==================================================================
    torch.manual_seed(seed)
    model_2 = VelocityNet(input_dim=input_dim, n_regimes=n_regimes,
                           hidden_dim=hidden_dim, n_layers=n_layers,
                           regime_dropout=0.0)
    base_2 = RCRFMTrainer(model=model_2, d=d, lr=lr, device=device)
    base_2.scheduler = optim.lr_scheduler.CosineAnnealingLR(
        base_2.optimizer, T_max=n_epochs, eta_min=lr * 0.01)
    trainer_2 = UnconditionalTrainer(base_2)
    results['Riemannian + Uncond'] = train_and_evaluate(
        trainer_2, train_loader,
        val_x0_eval, val_labels_eval, val_true_cov,
        test_x0_eval, test_labels_eval, test_true_cov,
        n_epochs=n_epochs, condition_name="Riem+Uncond"
    )

    # ==================================================================
    # Condition 3: Euclidean + Regime-Conditional
    # ==================================================================
    torch.manual_seed(seed)
    model_3 = VelocityNet(input_dim=input_dim, n_regimes=n_regimes,
                           hidden_dim=hidden_dim, n_layers=n_layers,
                           regime_dropout=0.0)
    trainer_3 = EuclideanTrainer(model=model_3, d=d, lr=lr,
                                 n_epochs=n_epochs, device=device)
    results['Euclidean + Regime'] = train_and_evaluate(
        trainer_3, train_loader,
        val_x0_eval, val_labels_eval, val_true_cov,
        test_x0_eval, test_labels_eval, test_true_cov,
        n_epochs=n_epochs, condition_name="Eucl+Regime"
    )

    # ==================================================================
    # Condition 4: Euclidean + Unconditional
    # ==================================================================
    torch.manual_seed(seed)
    model_4 = VelocityNet(input_dim=input_dim, n_regimes=n_regimes,
                           hidden_dim=hidden_dim, n_layers=n_layers,
                           regime_dropout=0.0)
    base_4 = EuclideanTrainer(model=model_4, d=d, lr=lr,
                               n_epochs=n_epochs, device=device)
    trainer_4 = UnconditionalTrainer(base_4)
    results['Euclidean + Uncond'] = train_and_evaluate(
        trainer_4, train_loader,
        val_x0_eval, val_labels_eval, val_true_cov,
        test_x0_eval, test_labels_eval, test_true_cov,
        n_epochs=n_epochs, condition_name="Eucl+Uncond"
    )

    # ==================================================================
    # Classical baselines (deterministic -- no seed dependence)
    # ==================================================================
    sample_pred = SampleCovarianceEstimator().estimate(test_obs)
    lw_pred = LedoitWolfEstimator().estimate(test_obs)

    for name, pred in [('Sample Cov', sample_pred), ('Ledoit-Wolf', lw_pred)]:
        m = evaluate_all(pred, test_true_cov)
        s = summarize_metrics(m)
        s['spd_fraction'] = 1.0
        results[name] = s

    return results


# ---------------------------------------------------------------------------
# Multi-seed aggregation
# ---------------------------------------------------------------------------
def aggregate_seeds(all_results, methods):
    """Compute mean +/- std across seeds for each method and metric."""
    agg = {}
    metrics_keys = ['frobenius_error_mean', 'airm_distance_mean',
                    'log_euclidean_distance_mean', 'spd_fraction']

    for method in methods:
        agg[method] = {}
        for mk in metrics_keys:
            vals = [r[method].get(mk, float('nan')) for r in all_results]
            agg[method][mk + '_mean'] = float(np.mean(vals))
            agg[method][mk + '_std'] = float(np.std(vals))
        # Also store raw per-seed values
        agg[method]['per_seed'] = [r[method] for r in all_results]

    return agg


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description='Rigorous 2x2 Ablation Study (multi-seed, train/val/test)')
    # Experiment
    parser.add_argument('--n_seeds', type=int, default=5)
    parser.add_argument('--device', type=str, default='cpu')
    # Data
    parser.add_argument('--d', type=int, default=5)
    parser.add_argument('--n_regimes', type=int, default=2)
    parser.add_argument('--n_windows_train', type=int, default=2000)
    parser.add_argument('--n_windows_val', type=int, default=500)
    parser.add_argument('--n_windows_test', type=int, default=500)
    parser.add_argument('--n_samples_per_window', type=int, default=100)
    parser.add_argument('--transition_prob', type=float, default=0.05)
    parser.add_argument('--regime_separation', type=float, default=2.0)
    parser.add_argument('--data_seed', type=int, default=42,
                        help='Fixed seed for data generation (same across all runs)')
    # Model
    parser.add_argument('--hidden_dim', type=int, default=256)
    parser.add_argument('--n_layers', type=int, default=4)
    # Training
    parser.add_argument('--n_epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--batch_size', type=int, default=128)

    args = parser.parse_args()

    print("=" * 70)
    print("RIGOROUS 2x2 ABLATION STUDY")
    print("=" * 70)
    print(f"  d={args.d}, n_seeds={args.n_seeds}, n_epochs={args.n_epochs}")
    print(f"  hidden_dim={args.hidden_dim}, n_layers={args.n_layers}")
    print(f"  device={args.device}")
    print(f"  train/val/test windows: {args.n_windows_train}/"
          f"{args.n_windows_val}/{args.n_windows_test}")
    print("=" * 70)

    seeds = list(range(100, 100 + args.n_seeds))
    all_results = []

    total_start = time.time()

    for i, seed in enumerate(seeds):
        print(f"\n{'#' * 70}")
        print(f"# SEED {seed} ({i+1}/{args.n_seeds})")
        print(f"{'#' * 70}")
        seed_start = time.time()
        result = run_single_seed(seed, args)
        elapsed = time.time() - seed_start
        print(f"  Seed {seed} completed in {elapsed:.1f}s")
        all_results.append(result)

    total_elapsed = time.time() - total_start

    # ------------------------------------------------------------------
    # Aggregate and print final table
    # ------------------------------------------------------------------
    methods = ['Riemannian + Regime', 'Riemannian + Uncond',
               'Euclidean + Regime', 'Euclidean + Uncond',
               'Sample Cov', 'Ledoit-Wolf']

    agg = aggregate_seeds(all_results, methods)

    print("\n" + "=" * 80)
    print(f"AGGREGATE RESULTS ({args.n_seeds} seeds, d={args.d})")
    print("=" * 80)

    header = (f"{'Method':<30} {'Frob':>14} {'AIRM':>14} "
              f"{'LE':>14} {'SPD%':>10}")
    print(f"\n{header}")
    print("-" * 82)

    for name in methods:
        a = agg[name]
        frob = f"{a['frobenius_error_mean_mean']:.3f}+/-{a['frobenius_error_mean_std']:.3f}"
        airm = f"{a['airm_distance_mean_mean']:.3f}+/-{a['airm_distance_mean_std']:.3f}"
        le = f"{a['log_euclidean_distance_mean_mean']:.3f}+/-{a['log_euclidean_distance_mean_std']:.3f}"
        spd = f"{a['spd_fraction_mean'] * 100:.1f}%"
        print(f"{name:<30} {frob:>14} {airm:>14} {le:>14} {spd:>10}")

    # ------------------------------------------------------------------
    # Interaction effect (on AIRM, with uncertainty)
    # ------------------------------------------------------------------
    print("\n" + "-" * 82)
    print("Interaction Effect Analysis (AIRM, per-seed):")

    interactions = []
    for r in all_results:
        base = r['Euclidean + Uncond']['airm_distance_mean']
        geo = r['Riemannian + Uncond']['airm_distance_mean']
        reg = r['Euclidean + Regime']['airm_distance_mean']
        both = r['Riemannian + Regime']['airm_distance_mean']
        geo_gain = base - geo
        reg_gain = base - reg
        both_gain = base - both
        interaction = both_gain - (geo_gain + reg_gain)
        interactions.append(interaction)

    interactions = np.array(interactions)
    print(f"  Interaction (AIRM): {np.mean(interactions):+.4f} "
          f"+/- {np.std(interactions):.4f}")
    if np.mean(interactions) > 0:
        # Simple t-test: is mean significantly > 0?
        t_stat = np.mean(interactions) / (np.std(interactions) / np.sqrt(len(interactions)) + 1e-12)
        print(f"  t-statistic: {t_stat:.2f} (df={len(interactions)-1})")
        if t_stat > 2.0:
            print(f"  --> SIGNIFICANT positive synergy (p < 0.05)")
        else:
            print(f"  --> Positive trend but not significant at p<0.05")
    else:
        print(f"  --> No synergy detected")

    # ------------------------------------------------------------------
    # Also compute interaction on Frobenius
    # ------------------------------------------------------------------
    print("\nInteraction Effect Analysis (Frobenius, per-seed):")

    interactions_frob = []
    for r in all_results:
        base = r['Euclidean + Uncond']['frobenius_error_mean']
        geo = r['Riemannian + Uncond']['frobenius_error_mean']
        reg = r['Euclidean + Regime']['frobenius_error_mean']
        both = r['Riemannian + Regime']['frobenius_error_mean']
        geo_gain = base - geo
        reg_gain = base - reg
        both_gain = base - both
        interaction = both_gain - (geo_gain + reg_gain)
        interactions_frob.append(interaction)

    interactions_frob = np.array(interactions_frob)
    print(f"  Interaction (Frob): {np.mean(interactions_frob):+.4f} "
          f"+/- {np.std(interactions_frob):.4f}")

    # ------------------------------------------------------------------
    # Timing
    # ------------------------------------------------------------------
    print(f"\nTotal time: {total_elapsed:.1f}s "
          f"({total_elapsed/60:.1f} min)")

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    os.makedirs('results', exist_ok=True)
    save_path = f'results/ablation_rigorous_d{args.d}_s{args.n_seeds}.json'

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
        'interaction_airm': {
            'mean': float(np.mean(interactions)),
            'std': float(np.std(interactions)),
            'per_seed': [float(x) for x in interactions],
        },
        'interaction_frob': {
            'mean': float(np.mean(interactions_frob)),
            'std': float(np.std(interactions_frob)),
            'per_seed': [float(x) for x in interactions_frob],
        },
    }

    with open(save_path, 'w') as f:
        json.dump(save_data, f, indent=2)
    print(f"\nResults saved to {save_path}")


if __name__ == '__main__':
    main()
