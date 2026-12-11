# Regime-Conditional Riemannian Flow Matching (RC-RFM)

Official implementation for **Regime-Conditional Riemannian Flow Matching** on the Symmetric Positive Definite (SPD) manifold, comparing Affine-Invariant Metric (AIM), Log-Euclidean, Cholesky, and Euclidean flow matching across synthetic Markov-switching covariance processes and S&P 500 portfolio backtesting.

## Setup

Python 3.10+ is recommended.

```bash
pip install -r requirements.txt
```

*(For GPU acceleration, install the CUDA-enabled build of PyTorch matching your environment.)*

## Repository Structure

```text
.
├── configs/
│   └── synthetic_2regime.yaml    # Default synthetic experiment configuration
├── data/
│   └── financial_cache.pt        # Cached S&P 500 + VIX data for reproducibility
├── scripts/
│   ├── ablation_3x2.py           # 3x2 synthetic geometry x regime sweeps & commuting test
│   ├── real_financial.py         # S&P 500 rolling GMV portfolio backtest & ablations
│   └── ...                       # Auxiliary evaluation & diagnostic scripts
├── src/
│   ├── spd_utils.py              # SPD manifold operations (matlog, matexp, geodesic/SPD checks)
│   ├── baselines/classical.py    # Sample covariance, Ledoit-Wolf, and regime-mean baselines
│   ├── data/synthetic.py         # Markov-switching SPD covariance process generator
│   ├── metrics/evaluation.py     # AIRM, Log-Euclidean, Frobenius, and SPD-validity metrics
│   ├── models/
│   │   ├── velocity_net.py       # Regime-conditional residual MLP vector field (synthetic)
│   │   └── velocity_fin.py       # Conditioned residual MLP vector field (financial)
│   └── training/cfm_trainer.py   # Riemannian conditional flow matching trainer
├── score_saved_covariances.py    # Post-hoc SPD covariance scoring from saved .npz forecasts
└── requirements.txt
```

## Reproducing Experiments

### 1. Synthetic 3×2 Geometry × Regime Sweeps ($d \in \{5, 10, 25\}$)
```bash
python scripts/ablation_3x2.py --d 5  --n_seeds 5 --device cuda
python scripts/ablation_3x2.py --d 10 --n_seeds 5 --device cuda
python scripts/ablation_3x2.py --d 25 --n_seeds 5 --device cuda
```

### 2. Commuting Eigenbasis Experiment (AIM vs. Log-Euclidean Equivalence)
```bash
python scripts/ablation_3x2.py --d 5  --n_seeds 5 --commuting --device cuda
python scripts/ablation_3x2.py --d 10 --n_seeds 5 --commuting --device cuda
python scripts/ablation_3x2.py --d 25 --n_seeds 5 --commuting --device cuda
```

### 3. Empirical Financial Backtest (S&P 500, 2020–2024)
Uses `data/financial_cache.pt` by default (no external download required):
```bash
python scripts/real_financial.py --device cuda
```
To include the ablation configurations:
```bash
python scripts/real_financial.py --ablation --device cuda
```

### 4. Post-Hoc Covariance Scoring
To compute covariance distance metrics from saved `forecast_all_*.npz` files without retraining:
```bash
python score_saved_covariances.py --help
```

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
