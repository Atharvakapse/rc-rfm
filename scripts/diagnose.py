"""
Diagnostic script: test why evaluation metrics are poor despite good training loss.
Tests different guidance scales and ODE step counts.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import yaml
from src.data.synthetic import RegimeSwitchingCovarianceProcess, RegimeSwitchingDataset
from src.models.velocity_net import VelocityNet
from src.training.cfm_trainer import RCRFMTrainer
from src.metrics.evaluation import evaluate_all, summarize_metrics
from src.spd_utils import mat_log_spd, mat_exp_spd, is_spd
from torch.utils.data import DataLoader

torch.manual_seed(42)

with open(Path(__file__).parent.parent / 'configs' / 'synthetic_2regime.yaml') as f:
    cfg = yaml.safe_load(f)

d = cfg['data']['d']
input_dim = d * (d + 1) // 2

# Generate small dataset
print("Generating data...")
proc = RegimeSwitchingCovarianceProcess(d=d, n_regimes=2, n_windows=500, 
                                         n_samples_per_window=100, seed=42)
data = proc.generate()
x0, x1, labels = proc.make_flow_matching_dataset(data)
dataset = RegimeSwitchingDataset(x0, x1, labels)
loader = DataLoader(dataset, batch_size=128, shuffle=True, drop_last=True)

# Create and train model
print("Training model (100 epochs)...")
model = VelocityNet(input_dim=input_dim, n_regimes=2, hidden_dim=256, n_layers=4,
                     regime_dropout=0.2)
trainer = RCRFMTrainer(model=model, d=d, lr=1e-3, device='cpu')

for epoch in range(1, 101):
    avg_loss = trainer.train_epoch(loader)
    if epoch % 20 == 0:
        print(f"  Epoch {epoch}: loss={avg_loss:.6f}")

# Diagnostic 1: Check what the model generates vs ground truth
print("\n=== DIAGNOSTIC 1: Single regime test ===")
n_test = 50
true_cov = data['true_covariances'][:n_test]
x0_test = x0[:n_test]
labels_test = labels[:n_test]

# Test with different guidance scales
print("\n=== DIAGNOSTIC 2: Guidance scale sweep ===")
for gs in [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]:
    pred = trainer.sample(x0_test, labels_test, n_steps=50, guidance_scale=gs)
    pred_cpu = pred.cpu()
    all_spd = is_spd(pred_cpu).all().item()
    metrics = evaluate_all(pred_cpu, true_cov)
    summary = summarize_metrics(metrics)
    # Note: guidance_scale=1.0 means NO guidance in our implementation
    label = "no-CFG" if gs == 1.0 else f"CFG={gs}"
    print(f"  gs={gs:.1f} ({label:>8s}) | Frob: {summary['frobenius_error_mean']:.4f} | "
          f"AIRM: {summary['airm_distance_mean']:.4f} | SPD: {all_spd}")

# Test with different step counts (no guidance)
print("\n=== DIAGNOSTIC 3: ODE step count sweep (no CFG) ===")
for steps in [10, 25, 50, 100, 200]:
    pred = trainer.sample(x0_test, labels_test, n_steps=steps, guidance_scale=1.0)
    pred_cpu = pred.cpu()
    metrics = evaluate_all(pred_cpu, true_cov)
    summary = summarize_metrics(metrics)
    print(f"  steps={steps:>3d} | Frob: {summary['frobenius_error_mean']:.4f} | "
          f"AIRM: {summary['airm_distance_mean']:.4f}")

# Diagnostic 4: Per-regime analysis
print("\n=== DIAGNOSTIC 4: Per-regime analysis (no CFG, 100 steps) ===")
pred = trainer.sample(x0_test, labels_test, n_steps=100, guidance_scale=1.0)
pred_cpu = pred.cpu()
for k in range(2):
    mask = labels_test == k
    if mask.sum() == 0:
        continue
    metrics_k = evaluate_all(pred_cpu[mask], true_cov[mask])
    summary_k = summarize_metrics(metrics_k)
    print(f"  Regime {k}: n={mask.sum().item()} | Frob: {summary_k['frobenius_error_mean']:.4f} | "
          f"AIRM: {summary_k['airm_distance_mean']:.4f}")

# Diagnostic 5: Check the actual predictions vs truth
print("\n=== DIAGNOSTIC 5: Sample predictions vs truth ===")
pred = trainer.sample(x0_test[:4], labels_test[:4], n_steps=100, guidance_scale=1.0)
pred_cpu = pred.cpu()
for i in range(4):
    regime = labels_test[i].item()
    print(f"\n  Sample {i} (regime={regime}):")
    print(f"    True diag:  {torch.diag(true_cov[i]).numpy().round(3)}")
    print(f"    Pred diag:  {torch.diag(pred_cpu[i]).numpy().round(3)}")
    print(f"    True trace: {true_cov[i].trace():.4f}")
    print(f"    Pred trace: {pred_cpu[i].trace():.4f}")
