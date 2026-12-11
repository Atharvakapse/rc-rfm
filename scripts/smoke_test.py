"""Quick smoke test: runs the full RC-RFM pipeline with tiny settings."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from src.data.synthetic import RegimeSwitchingCovarianceProcess, RegimeSwitchingDataset
from src.models.velocity_net import VelocityNet
from src.training.cfm_trainer import RCRFMTrainer
from src.metrics.evaluation import evaluate_all, summarize_metrics
from src.baselines.classical import SampleCovarianceEstimator, LedoitWolfEstimator
from torch.utils.data import DataLoader

torch.manual_seed(42)
d, K = 3, 2
input_dim = d * (d + 1) // 2

print("=== SMOKE TEST: RC-RFM Full Pipeline ===\n")

# 1. Generate data
print("[1/5] Generating synthetic data...")
proc = RegimeSwitchingCovarianceProcess(d=d, n_regimes=K, n_windows=200, n_samples_per_window=50, seed=42)
data = proc.generate()
x0, x1, labels = proc.make_flow_matching_dataset(data)
dataset = RegimeSwitchingDataset(x0, x1, labels)
loader = DataLoader(dataset, batch_size=64, shuffle=True, drop_last=True)
print(f"  Data: {x0.shape[0]} windows, d={d}, K={K}")

# 2. Create model
print("[2/5] Creating model...")
model = VelocityNet(input_dim=input_dim, n_regimes=K, hidden_dim=64, n_layers=2)
n_params = sum(p.numel() for p in model.parameters())
print(f"  Params: {n_params:,}")

# 3. Train (just 5 epochs)
print("[3/5] Training for 5 epochs...")
trainer = RCRFMTrainer(model=model, d=d, lr=1e-3, device='cpu')
for epoch in range(1, 6):
    avg_loss = trainer.train_epoch(loader)
    print(f"  Epoch {epoch}: loss={avg_loss:.4f}")

# 4. Sample & evaluate
print("[4/5] Sampling predictions...")
n_eval = 50
x0_eval = x0[:n_eval]
labels_eval = labels[:n_eval]
true_cov = data['true_covariances'][:n_eval]

pred_cov = trainer.sample(x0_eval, labels_eval, n_steps=20, guidance_scale=1.0)
pred_cov_cpu = pred_cov.cpu()

from src.spd_utils import is_spd
spd_ok = is_spd(pred_cov_cpu).all().item()
print(f"  All predictions SPD: {spd_ok}")

metrics = evaluate_all(pred_cov_cpu, true_cov)
summary = summarize_metrics(metrics)
print(f"  Frobenius error: {summary['frobenius_error_mean']:.4f}")
print(f"  AIRM distance:   {summary['airm_distance_mean']:.4f}")

# 5. Compare with baseline
print("[5/5] Running Ledoit-Wolf baseline...")
lw_pred = LedoitWolfEstimator().estimate(data['observations'][:n_eval])
lw_metrics = evaluate_all(lw_pred, true_cov)
lw_summary = summarize_metrics(lw_metrics)
print(f"  LW Frobenius error: {lw_summary['frobenius_error_mean']:.4f}")
print(f"  LW AIRM distance:   {lw_summary['airm_distance_mean']:.4f}")

print("\n=== SMOKE TEST COMPLETE ===")
print(f"RC-RFM Frob: {summary['frobenius_error_mean']:.4f} vs LW Frob: {lw_summary['frobenius_error_mean']:.4f}")
print("(Model is undertrained at 5 epochs - this is just a plumbing check)")
