"""
End-to-end training script for RC-RFM on synthetic data.

Usage:
    python scripts/train_synthetic.py [--config configs/synthetic_2regime.yaml]
"""

import argparse
import os
import sys
import yaml
import torch
import numpy as np
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.spd_utils import mat_log_spd, mat_exp_spd, is_spd
from src.data.synthetic import RegimeSwitchingCovarianceProcess, RegimeSwitchingDataset
from src.models.velocity_net import VelocityNet
from src.training.cfm_trainer import RCRFMTrainer
from src.metrics.evaluation import evaluate_all, summarize_metrics
from src.baselines.classical import (
    SampleCovarianceEstimator, LedoitWolfEstimator,
    OASEstimator, EWMAEstimator
)


def load_config(config_path: str) -> dict:
    """Load YAML configuration."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def setup_dirs(cfg: dict):
    """Create output directories."""
    for key in ['checkpoint_dir', 'results_dir', 'figures_dir']:
        os.makedirs(cfg['paths'][key], exist_ok=True)


def generate_data(cfg: dict):
    """Generate synthetic training and test data."""
    print("\n" + "=" * 60)
    print("STEP 1: Generating synthetic regime-switching data")
    print("=" * 60)
    
    data_cfg = cfg['data']
    
    # Training data
    print(f"\nGenerating training data: d={data_cfg['d']}, K={data_cfg['n_regimes']}, "
          f"windows={data_cfg['n_windows']}")
    
    train_process = RegimeSwitchingCovarianceProcess(
        d=data_cfg['d'],
        n_regimes=data_cfg['n_regimes'],
        n_samples_per_window=data_cfg['n_samples_per_window'],
        n_windows=data_cfg['n_windows'],
        transition_prob=data_cfg['transition_prob'],
        regime_separation=data_cfg['regime_separation'],
        seed=data_cfg['seed'],
    )
    train_data = train_process.generate()
    
    # Test data (different seed for sequence/observations, but SAME regime covariances)
    print(f"Generating test data: {data_cfg['n_windows_test']} windows")
    test_process = RegimeSwitchingCovarianceProcess(
        d=data_cfg['d'],
        n_regimes=data_cfg['n_regimes'],
        n_samples_per_window=data_cfg['n_samples_per_window'],
        n_windows=data_cfg['n_windows_test'],
        transition_prob=data_cfg['transition_prob'],
        regime_separation=data_cfg['regime_separation'],
        seed=data_cfg['seed'] + 1000,
        regime_covariances=train_data['regime_covariances'],  # share regimes!
    )
    test_data = test_process.generate()
    
    # Print regime covariance matrices
    print("\nGround-truth regime covariance matrices:")
    for k in range(data_cfg['n_regimes']):
        print(f"\n  Regime {k}:")
        cov_k = train_data['regime_covariances'][k]
        print(f"  {cov_k.numpy().round(3)}")
    
    # Print regime distribution
    train_labels = train_data['regime_labels']
    print(f"\nTraining regime distribution:")
    for k in range(data_cfg['n_regimes']):
        count = (train_labels == k).sum().item()
        print(f"  Regime {k}: {count} windows ({100*count/len(train_labels):.1f}%)")
    
    # Create flow matching datasets
    x0_train, x1_train, labels_train = train_process.make_flow_matching_dataset(train_data)
    x0_test, x1_test, labels_test = test_process.make_flow_matching_dataset(test_data)
    
    print(f"\nFlow matching dataset shapes:")
    print(f"  x0_train: {x0_train.shape}, x1_train: {x1_train.shape}")
    print(f"  x0_test: {x0_test.shape}, x1_test: {x1_test.shape}")
    
    return train_data, test_data, (x0_train, x1_train, labels_train), (x0_test, x1_test, labels_test)


def create_model(cfg: dict) -> VelocityNet:
    """Create the velocity network."""
    d = cfg['data']['d']
    input_dim = d * (d + 1) // 2
    model_cfg = cfg['model']
    
    model = VelocityNet(
        input_dim=input_dim,
        n_regimes=cfg['data']['n_regimes'],
        hidden_dim=model_cfg['hidden_dim'],
        n_layers=model_cfg['n_layers'],
        time_embed_dim=model_cfg['time_embed_dim'],
        regime_embed_dim=model_cfg['regime_embed_dim'],
        dropout=model_cfg['dropout'],
        regime_dropout=model_cfg['regime_dropout'],
    )
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel created: {n_params:,} parameters")
    
    return model


def train(
    trainer: RCRFMTrainer,
    train_dataset: RegimeSwitchingDataset,
    test_data: dict,
    test_fm_data: tuple,
    cfg: dict,
):
    """Main training loop with periodic evaluation."""
    print("\n" + "=" * 60)
    print("STEP 2: Training RC-RFM")
    print("=" * 60)
    
    train_cfg = cfg['training']
    eval_cfg = cfg['evaluation']
    
    dataloader = DataLoader(
        train_dataset,
        batch_size=train_cfg['batch_size'],
        shuffle=True,
        drop_last=True,
        num_workers=0,
    )
    
    best_loss = float('inf')
    best_eval_frob = float('inf')
    
    for epoch in range(1, train_cfg['n_epochs'] + 1):
        avg_loss = trainer.train_epoch(dataloader)
        
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:4d}/{train_cfg['n_epochs']} | Loss: {avg_loss:.6f} | "
                  f"LR: {trainer.scheduler.get_last_lr()[0]:.2e}")
        
        # Periodic evaluation
        if epoch % eval_cfg['eval_every'] == 0:
            eval_results = evaluate_model(
                trainer, test_data, test_fm_data, cfg
            )
            eval_frob = eval_results['frobenius_error_mean']
            print(f"  >> Eval | Frob: {eval_frob:.4f} | "
                  f"AIRM: {eval_results['airm_distance_mean']:.4f} | "
                  f"LE: {eval_results['log_euclidean_distance_mean']:.4f}"
                  + (" *best*" if eval_frob < best_eval_frob else ""))
            
            # Save best eval checkpoint
            if eval_frob < best_eval_frob:
                best_eval_frob = eval_frob
                trainer.save_checkpoint(
                    os.path.join(cfg['paths']['checkpoint_dir'], 'best_eval_model.pt')
                )
        
        # Save periodic checkpoints
        if epoch % eval_cfg['save_every'] == 0:
            ckpt_path = os.path.join(
                cfg['paths']['checkpoint_dir'], f'checkpoint_epoch{epoch}.pt'
            )
            trainer.save_checkpoint(ckpt_path)
        
        if avg_loss < best_loss:
            best_loss = avg_loss
            trainer.save_checkpoint(
                os.path.join(cfg['paths']['checkpoint_dir'], 'best_model.pt')
            )
    
    # Load best eval checkpoint for final comparison
    best_eval_path = os.path.join(cfg['paths']['checkpoint_dir'], 'best_eval_model.pt')
    if os.path.exists(best_eval_path):
        print(f"\nLoading best eval checkpoint (Frob={best_eval_frob:.4f})...")
        trainer.load_checkpoint(best_eval_path)
    
    print(f"Training complete. Best train loss: {best_loss:.6f}, Best eval Frob: {best_eval_frob:.4f}")
    return trainer


def evaluate_model(
    trainer: RCRFMTrainer,
    test_data: dict,
    test_fm_data: tuple,
    cfg: dict,
) -> dict:
    """Evaluate the model on test data."""
    x0_test, x1_test, labels_test = test_fm_data
    sample_cfg = cfg['sampling']
    
    # Take a subset for evaluation
    n_eval = min(200, x0_test.shape[0])
    x0_eval = x0_test[:n_eval]
    labels_eval = labels_test[:n_eval]
    true_cov = test_data['true_covariances'][:n_eval]
    
    # Generate predictions
    pred_cov = trainer.sample(
        x0_eval, labels_eval,
        n_steps=sample_cfg['n_steps'],
        guidance_scale=sample_cfg['guidance_scale'],
    )
    
    # Move to CPU for metrics
    pred_cov = pred_cov.cpu()
    true_cov = true_cov.cpu()
    
    metrics = evaluate_all(pred_cov, true_cov)
    return summarize_metrics(metrics)


def run_baselines(test_data: dict, cfg: dict) -> dict:
    """Run all baseline estimators on test data."""
    print("\n" + "=" * 60)
    print("STEP 3: Running baselines")
    print("=" * 60)
    
    observations = test_data['observations']
    true_cov = test_data['true_covariances']
    
    baselines = {
        'Sample Covariance': SampleCovarianceEstimator(),
        'Ledoit-Wolf': LedoitWolfEstimator(),
        'OAS': OASEstimator(),
    }
    
    all_results = {}
    
    for name, estimator in baselines.items():
        print(f"\n  Running {name}...")
        pred = estimator.estimate(observations)
        metrics = evaluate_all(pred, true_cov)
        summary = summarize_metrics(metrics)
        all_results[name] = summary
        
        print(f"    Frobenius: {summary['frobenius_error_mean']:.4f} +/- "
              f"{summary['frobenius_error_std']:.4f}")
        print(f"    AIRM:      {summary['airm_distance_mean']:.4f} +/- "
              f"{summary['airm_distance_std']:.4f}")
    
    # EWMA (sequential)
    print(f"\n  Running EWMA (lambda=0.94)...")
    ewma_pred = EWMAEstimator(decay=0.94).estimate_sequence(observations)
    ewma_metrics = evaluate_all(ewma_pred, true_cov)
    ewma_summary = summarize_metrics(ewma_metrics)
    all_results['EWMA (lambda=0.94)'] = ewma_summary
    print(f"    Frobenius: {ewma_summary['frobenius_error_mean']:.4f} +/- "
          f"{ewma_summary['frobenius_error_std']:.4f}")
    print(f"    AIRM:      {ewma_summary['airm_distance_mean']:.4f} +/- "
          f"{ewma_summary['airm_distance_std']:.4f}")
    
    return all_results


def print_final_comparison(model_results: dict, baseline_results: dict):
    """Print a comparison table of all methods."""
    print("\n" + "=" * 60)
    print("FINAL COMPARISON")
    print("=" * 60)
    
    header = f"{'Method':<25} {'Frob Error':>12} {'AIRM Dist':>12} {'LE Dist':>12}"
    print(header)
    print("-" * len(header))
    
    # Model results
    print(f"{'RC-RFM (Ours)':<25} "
          f"{model_results['frobenius_error_mean']:>12.4f} "
          f"{model_results['airm_distance_mean']:>12.4f} "
          f"{model_results['log_euclidean_distance_mean']:>12.4f}")
    
    # Baseline results
    for name, results in baseline_results.items():
        print(f"{name:<25} "
              f"{results['frobenius_error_mean']:>12.4f} "
              f"{results['airm_distance_mean']:>12.4f} "
              f"{results['log_euclidean_distance_mean']:>12.4f}")


def main():
    parser = argparse.ArgumentParser(description='Train RC-RFM on synthetic data')
    parser.add_argument(
        '--config', type=str, 
        default=str(project_root / 'configs' / 'synthetic_2regime.yaml'),
        help='Path to config file'
    )
    parser.add_argument('--device', type=str, default=None, help='Device override')
    args = parser.parse_args()
    
    # Load config
    cfg = load_config(args.config)
    setup_dirs(cfg)
    
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Set seed
    torch.manual_seed(cfg['data']['seed'])
    np.random.seed(cfg['data']['seed'])
    
    # Generate data
    train_data, test_data, train_fm_data, test_fm_data = generate_data(cfg)
    
    # Create dataset and model
    x0_train, x1_train, labels_train = train_fm_data
    train_dataset = RegimeSwitchingDataset(x0_train, x1_train, labels_train)
    
    model = create_model(cfg)
    
    # Create trainer
    trainer = RCRFMTrainer(
        model=model,
        d=cfg['data']['d'],
        lr=float(cfg['training']['lr']),
        weight_decay=float(cfg['training']['weight_decay']),
        sigma=float(cfg['training']['sigma']),
        ot_coupling=cfg['training']['ot_coupling'],
        device=device,
    )
    
    # Train
    trainer = train(trainer, train_dataset, test_data, test_fm_data, cfg)
    
    # Final evaluation
    print("\n" + "=" * 60)
    print("STEP 4: Final Evaluation")
    print("=" * 60)
    model_results = evaluate_model(trainer, test_data, test_fm_data, cfg)
    
    # Run baselines
    baseline_results = run_baselines(test_data, cfg)
    
    # Print comparison
    print_final_comparison(model_results, baseline_results)
    
    # Save results
    import json
    results = {
        'model': model_results,
        'baselines': baseline_results,
        'config': cfg,
    }
    results_path = os.path.join(cfg['paths']['results_dir'], 'synthetic_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")


if __name__ == '__main__':
    main()
