#!/usr/bin/env python3
"""RC-RFM financial benchmark, self-contained replacement for scripts/real_financial.py.

Defaults: fixed 20-stock retrospective S&P 500-related universe, 2020-2024 test,
63-day covariance horizon, monthly signals, annual expanding-window refits.
This is NOT a point-in-time full-S&P-500 constituent backtest.
Run --help, or --self_test for mathematical/timing checks without market data.
Only numpy, pandas, scipy, scikit-learn, torch, and (for downloads) yfinance needed.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf, OAS
from torch import nn

VERSION = "rc-rfm-financial-v2.1-selection"
DEFAULT_TICKERS = [
    "AAPL", "BAC", "CAT", "CVX", "DD", "GE", "GS", "IBM", "JNJ", "JPM",
    "KO", "MSFT", "PFE", "PG", "SO", "T", "UNH", "VZ", "WMT", "XOM",
]
RETURN_SCALE = 100.0  # Fixed unit conversion, not fitted using test data.


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sym(x):
    return (x + x.transpose(-1, -2)) * 0.5


def spectral(x, operation, counters=None):
    """Float64 matrix operations; relative floors only on positive-domain functions."""
    x = sym(x.double())
    eig, q = torch.linalg.eigh(x)
    if operation != "exp":
        floor = eig.abs().amax(-1, keepdim=True).clamp_min(1e-12) * 1e-10
        if counters is not None:
            counters["spectral_matrices"] += eig.shape[:-1].numel()
            counters["spectral_floored"] += int((eig < floor).any(-1).sum().item())
        eig = torch.maximum(eig, floor)
    if operation == "log":
        val = eig.log()
    elif operation == "sqrt":
        val = eig.sqrt()
    elif operation == "isqrt":
        val = eig.rsqrt()
    elif operation == "exp":
        val = eig.exp()
    else:
        raise ValueError(operation)
    out = sym((q * val.unsqueeze(-2)) @ q.transpose(-1, -2))
    if not torch.isfinite(out).all():
        raise FloatingPointError("Nonfinite matrix function: " + operation)
    return out


def svec(x):
    d = x.shape[-1]
    i, j = torch.triu_indices(d, d, device=x.device)
    scale = torch.where(i == j, 1.0, math.sqrt(2.0)).to(x.dtype)
    return x[..., i, j] * scale


def smat(x, d):
    i, j = torch.triu_indices(d, d, device=x.device)
    scale = torch.where(i == j, 1.0, math.sqrt(2.0)).to(x.dtype)
    out = x.new_zeros((*x.shape[:-1], d, d))
    out[..., i, j] = x / scale
    out[..., j, i] = x / scale
    return out


def np_log(x):
    e, q = np.linalg.eigh((x + x.T) / 2)
    return (q * np.log(np.maximum(e, max(np.max(np.abs(e)), 1e-12) * 1e-10))) @ q.T


def np_exp(x):
    e, q = np.linalg.eigh((x + x.T) / 2)
    return (q * np.exp(e)) @ q.T


def regularize(x, amount):
    """Relative trace ridge. Inputs and outputs are in percent-return squared units."""
    d = x.shape[-1]
    return (x + x.T) / 2 + np.eye(d) * amount * max(np.trace(x) / d, 1e-12)


def qlike_np(covs, realized):
    """Zero-mean Gaussian quasi-likelihood per asset; realized may be singular."""
    covs = np.asarray(covs, dtype=np.float64)
    realized = np.asarray(realized, dtype=np.float64)
    out = np.full(len(covs), np.nan)
    for k, (c, s) in enumerate(zip(covs, realized)):
        if not np.isfinite(s).all():
            continue
        try:
            ch = np.linalg.cholesky((c + c.T) / 2)
            logdet = 2 * np.log(np.diag(ch)).sum()
            out[k] = (logdet + np.trace(np.linalg.solve(c, s))) / c.shape[0]
        except np.linalg.LinAlgError:
            out[k] = np.inf
    return out


def causal_regimes(vix, history=252, threshold=0.8):
    """Origin i trades the return ending on date i; indicator must end at i-1."""
    out = np.full(len(vix), -1, dtype=int)
    pct = np.full(len(vix), np.nan)
    for i in range(history + 1, len(vix)):
        pct[i] = np.mean(vix[i-history-1:i-1] < vix[i-1])
        out[i] = int(pct[i] >= threshold)
    return out, pct


def load_data(args):
    requested = [t.strip().upper().replace(".", "-")
                 for t in args.tickers.split(",") if t.strip()]
    if len(requested) != len(set(requested)) or len(requested) < 4:
        raise ValueError("Provide at least four distinct tickers.")
    cache = Path(args.cache_path)
    source = ""
    if not cache.exists() and cache.suffix == ".pt":
        cache = cache.with_suffix(".csv")
        print("No legacy cache found; using adjusted-price cache:", cache, flush=True)
    if args.prices_csv:
        # Wide CSV: Date,AAPL,...,^VIX. Prices must already be adjusted.
        prices = pd.read_csv(args.prices_csv, index_col=0, parse_dates=True)
        source = "User adjusted-price CSV: " + str(args.prices_csv)
    elif cache.exists() and cache.suffix == ".pt":
        # Compatibility with the attached archive. No arbitrary pickle execution.
        data = torch.load(cache, map_location="cpu", weights_only=True)
        tickers = list(data["tickers"])
        absent = set(requested) - set(tickers)
        if absent:
            raise ValueError("Legacy cache lacks " + str(sorted(absent)) +
                             ". Use a different --cache_path ending in .csv to download.")
        r = np.expm1(np.asarray(data["log_returns"], dtype=np.float64))
        frame = pd.DataFrame(r, index=pd.to_datetime(data["dates"]), columns=tickers)
        frame = frame[requested]
        vix = pd.Series(np.asarray(data["vix"]).reshape(-1), index=frame.index)
        frame = frame.loc[:args.end_test]
        vix = vix.reindex(frame.index)
        validate_returns(frame, vix, args)
        source = "Legacy cached adjusted log returns converted to simple returns"
        return frame, vix, source
    elif cache.exists():
        prices = pd.read_csv(cache, index_col=0, parse_dates=True)
        source = "Cached adjusted-price CSV: " + str(cache)
    else:
        import yfinance as yf
        end_exclusive = (pd.Timestamp(args.end_test) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        print("Downloading fixed universe and VIX. No test-period ticker filtering.", flush=True)
        raw = yf.download(
            requested + ["^VIX"], start=args.data_start, end=end_exclusive,
            auto_adjust=True, progress=False, group_by="column", threads=False,
        )
        if raw is None or raw.empty:
            raise RuntimeError("Yahoo returned no data. Supply --prices_csv or the ZIP's cache.")
        prices = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
        prices = prices.sort_index()
        cache.parent.mkdir(parents=True, exist_ok=True)
        # A .pt cache cannot receive CSV bytes.
        if cache.suffix != ".csv":
            raise ValueError("For a new download use --cache_path data/sp500_prices.csv")
        prices.to_csv(cache)
        source = "yfinance adjusted closes; fixed retrospective universe"

    required = requested + ["^VIX"]
    missing = set(required) - set(prices.columns)
    if missing:
        raise ValueError("Missing required columns: " + str(sorted(missing)))
    prices = prices.loc[:args.end_test, required].sort_index()
    prices = prices.loc[~prices.index.duplicated(keep="last")]
    # No backward fill and no deletion of tickers based on their test history.
    prices = prices.ffill(limit=2)
    complete = prices.notna().all(axis=1)
    if not complete.any():
        raise ValueError("No complete price rows.")
    prices = prices.loc[complete.idxmax():]
    if prices.isna().any().any():
        raise ValueError("Unresolved gaps after at most two days forward fill. "
                         "Fix the data source; do not silently discard test dates or stocks.")
    if (prices <= 0).any().any():
        raise ValueError("Prices and VIX must be positive.")
    frame = prices[requested].pct_change(fill_method=None).iloc[1:]
    vix = prices["^VIX"].reindex(frame.index)
    validate_returns(frame, vix, args)
    return frame, vix, source


def validate_returns(frame, vix, args):
    if not frame.index.is_monotonic_increasing or not frame.index.is_unique:
        raise ValueError("Dates must be unique and increasing.")
    if not np.isfinite(frame.to_numpy()).all() or not np.isfinite(vix.to_numpy()).all():
        raise ValueError("Nonfinite returns or VIX.")
    if (frame.to_numpy() <= -1).any() or (vix <= 0).any():
        raise ValueError("Invalid simple return or VIX.")
    if frame.index[-1] < pd.Timestamp(args.end_test) - pd.Timedelta(days=7):
        raise ValueError("Data end substantially before --end_test.")
    if frame.index[0] >= pd.Timestamp(args.start_test) - pd.DateOffset(years=6):
        raise ValueError("Insufficient pretest training history.")
    if frame.shape[1] * args.max_weight < 1 - 1e-9:
        raise ValueError("Infeasible GMV cap: d * max_weight must be >= 1.")


def build_windows(frame, vix, args):
    """Features never access i or later; training labels are explicitly time stamped."""
    r = frame.to_numpy(np.float64) * RETURN_SCALE
    vv = vix.to_numpy(np.float64)
    dates = frame.index
    d = r.shape[1]
    warm = max(253, args.lookback) + args.signal_lag
    first_test = int(dates.searchsorted(pd.Timestamp(args.start_test)))
    train_origins = np.arange(warm, len(r), args.train_step)
    test_origins = np.arange(max(warm, first_test), len(r), args.test_step)
    origins = np.union1d(train_origins, test_origins)
    train_set = set(train_origins.tolist())
    test_set = set(test_origins.tolist())
    regimes, pct = causal_regimes(vv, threshold=args.regime_threshold)
    ii, jj = np.triu_indices(d)
    vec_scale = np.where(ii == jj, 1, np.sqrt(2))
    fields = {k: [] for k in ("P", "Y", "Q", "features", "regime", "stress",
                              "commutator", "LW", "OAS", "Sample", "EWMA")}
    feature_lookbacks = sorted(set([21, 63, 252, args.lookback]))
    for count, i in enumerate(origins):
        # A one-session signal lag allows an implementable previous-close execution.
        j = i - args.signal_lag
        covs = {}
        for lookback in feature_lookbacks:
            covs[lookback] = regularize(
                LedoitWolf().fit(r[j-lookback:j]).covariance_, 1e-8)
        logs = {n: np_log(covs[n]) for n in feature_lookbacks}
        feat = [logs[n][ii, jj] * vec_scale for n in feature_lookbacks]
        feat.append(np.array([np.log(vv[j-1]), np.log(vv[j-1]/vv[j-22]), pct[j]]))
        a = logs[21] - np.trace(logs[21]) / d * np.eye(d)
        b = logs[252] - np.trace(logs[252]) / d * np.eye(d)
        comm = np.linalg.norm(a @ b - b @ a) / max(
            np.linalg.norm(a) * np.linalg.norm(b), 1e-12)
        if i + args.forward <= len(r):
            future = r[i:i+args.forward]
            q = future.T @ future / args.forward  # zero-mean second moment
            y = regularize(q, args.target_ridge)
        else:
            q = y = np.full((d, d), np.nan)
        past = r[j-args.lookback:j]
        ew = r[j-252:j]
        weights = np.exp(-np.log(2) * np.arange(len(ew)-1, -1, -1) / args.ewma_halflife)
        weights /= weights.sum()
        values = dict(
            P=covs[args.lookback], Y=y, Q=q, features=np.concatenate(feat),
            regime=regimes[j], stress=bool(regimes[j]), commutator=comm,
            LW=covs[args.lookback],
            OAS=regularize(OAS().fit(past).covariance_, 1e-8),
            Sample=regularize(np.cov(past, rowvar=False), 1e-8),
            EWMA=regularize((ew * weights[:, None]).T @ ew, 1e-8),
        )
        for key in fields:
            fields[key].append(values[key])
        if count % 250 == 0:
            print(f"Features {count}/{len(origins)}", flush=True)
    out = {k: np.asarray(v) for k, v in fields.items()}
    out.update(
        origin=origins, target_end=origins+args.forward-1,
        date=dates[origins].to_numpy(),
        train_grid=np.array([i in train_set for i in origins]),
        test_grid=np.array([i in test_set for i in origins]),
    )
    return out


class ForecastNet(nn.Module):
    """Shared capacity/conditioning for all flow arms; network float32, geometry float64."""
    def __init__(self, d, cond_dim, hidden, layers, direct=False):
        super().__init__()
        self.d = d
        self.m = d * (d + 1) // 2
        self.direct = direct
        self.regime = nn.Embedding(2, 8)
        self.register_buffer("freq", torch.arange(1, 9, dtype=torch.float32) * math.pi)
        inputs = cond_dim + 8 + (0 if direct else self.m + 17)
        self.entry = nn.Linear(inputs, hidden)
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(hidden), nn.SiLU(), nn.Linear(hidden, hidden),
                          nn.SiLU(), nn.Linear(hidden, hidden)) for _ in range(layers)])
        self.head = nn.Linear(hidden, self.m)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, state, t, cond, regime):
        parts = [cond.float(), self.regime(regime)]
        if not self.direct:
            phase = t.float()[:, None] * self.freq
            parts += [state.float(), t.float()[:, None], phase.sin(), phase.cos()]
        h = self.entry(torch.cat(parts, -1))
        for block in self.blocks:
            h = h + block(h)
        return self.head(h)


def source_from_z(p, z, tau, counters=None):
    if tau == 0:
        return p.clone()
    root = spectral(p, "sqrt", counters)
    return sym(root @ spectral(tau*z, "exp") @ root)


def draw_source(p, tau):
    d = p.shape[-1]
    m = d * (d+1) // 2
    z = smat(torch.randn(len(p), m, dtype=torch.float64, device=p.device) / math.sqrt(d), d)
    return source_from_z(p, z, tau)


def aim_path_target(x0, x1, t):
    """Exact identity-frame target Q log(M) Q^T; no division by 1-t near the endpoint."""
    root = spectral(x0, "sqrt")
    invroot = spectral(x0, "isqrt")
    m = sym(invroot @ x1 @ invroot)
    e, q = torch.linalg.eigh(m)
    e = e.clamp_min(1e-12)
    loge = e.log()
    halfpower = (q * torch.exp(0.5*t[:, None]*loge).unsqueeze(-2)) @ q.transpose(-1, -2)
    g = root @ halfpower
    xt = sym(g @ g.transpose(-1, -2))
    rotation = spectral(xt, "isqrt") @ g
    logm = (q * loge.unsqueeze(-2)) @ q.transpose(-1, -2)
    target = sym(rotation @ logm @ rotation.transpose(-1, -2))
    return xt, target


def direct_covariance(net, p, cond, labels):
    out = net(None, None, cond, labels).double()
    d = p.shape[-1]
    i, j = torch.tril_indices(d, d, device=p.device)
    tri = out.new_zeros((len(p), d, d))
    # Bounded diagonal log corrections protect the optimizer from exponential overflow.
    vals = out / math.sqrt(d)
    vals = torch.where(i == j, torch.exp(vals.clamp(-5, 5)), vals)
    tri[:, i, j] = vals
    l = torch.linalg.cholesky(p) @ tri
    return sym(l @ l.transpose(-1, -2))


def loss_batch(net, geom, p, y, q, cond, labels, tau):
    d = p.shape[-1]
    if geom == "cholesky":
        pred = direct_covariance(net, p, cond, labels)
        chol = torch.linalg.cholesky(pred)
        # Two triangular solves compute C^{-1} Q without the batched CUDA
        # cholesky_solve kernel, which is incompatible with some GPU builds.
        intermediate = torch.linalg.solve_triangular(chol, q, upper=False)
        solution = torch.linalg.solve_triangular(
            chol.transpose(-1, -2), intermediate, upper=True)
        return (2*chol.diagonal(dim1=-2, dim2=-1).log().sum(-1)
                + solution.diagonal(dim1=-2, dim2=-1).sum(-1)).mean()/d
    with torch.no_grad():
        x0 = draw_source(p, tau)
        t = torch.rand(len(p), device=p.device, dtype=torch.float64)
        if geom == "le":
            a, b = spectral(x0, "log"), spectral(y, "log")
            state, target = svec((1-t[:, None, None])*a + t[:, None, None]*b), svec(b-a)
        elif geom == "aim":
            xt, u = aim_path_target(x0, y, t)
            state, target = svec(spectral(xt, "log")), svec(u)
        else:
            # Local scalar normalization removes raw financial-unit loss scaling.
            scale = p.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None]
            state = svec(((1-t[:, None, None])*x0+t[:, None, None]*y)/scale)
            target = svec((y-x0)/scale)
    v = net(state, t, cond, labels)
    return (v-target.float()).square().mean()


def repair_euclidean(x):
    e, q = torch.linalg.eigh(sym(x))
    floor = e.abs().amax(-1, keepdim=True).clamp_min(1e-12) * 1e-6
    return sym((q * torch.maximum(e, floor).unsqueeze(-2)) @ q.transpose(-1, -2))


@torch.no_grad()
def predict(net, geom, p, cond, labels, tau, args, steps=None):
    """Shared fixed normal draws; arithmetic MC mean. Euclidean repair is explicit."""
    net.eval()
    steps = args.n_steps_ode if steps is None else steps
    counters = dict(spectral_matrices=0, spectral_floored=0,
                    raw_draws=0, invalid_raw_draws=0, invalid_raw_means=0)
    d = p.shape[-1]
    n_mc = 1 if geom == "cholesky" or tau == 0 else args.n_mc
    generator = torch.Generator(device="cpu").manual_seed(args.mc_seed)
    z = smat(torch.randn(n_mc, d*(d+1)//2, generator=generator, dtype=torch.float64)
             / math.sqrt(d), d).to(p.device)
    outputs = []
    for start in range(0, len(p), args.predict_batch):
        base = p[start:start+args.predict_batch]
        c = cond[start:start+args.predict_batch]
        lbl = labels[start:start+args.predict_batch]
        n = len(base)
        if geom == "cholesky":
            outputs.append(direct_covariance(net, base, c, lbl).cpu().numpy())
            counters["raw_draws"] += n
            continue
        x = source_from_z(base[:, None].expand(-1, n_mc, -1, -1).reshape(-1, d, d),
                          z[None].expand(n, -1, -1, -1).reshape(-1, d, d), tau, counters)
        c, lbl = c.repeat_interleave(n_mc, 0), lbl.repeat_interleave(n_mc, 0)
        scale = base.diagonal(dim1=-2, dim2=-1).mean(-1).repeat_interleave(n_mc)[:, None, None]
        if geom == "le":
            state = spectral(x, "log", counters)
        for k in range(steps):
            t = torch.full((len(x),), k/steps, device=p.device, dtype=torch.float32)
            if geom == "le":
                v = smat(net(svec(state), t, c, lbl).double(), d)
                state = sym(state + v/steps)
            elif geom == "aim":
                v = smat(net(svec(spectral(x, "log", counters)), t, c, lbl).double(), d)
                root = spectral(x, "sqrt", counters)
                x = sym(root @ spectral(v/steps, "exp") @ root)
            else:
                v = smat(net(svec(x/scale), t, c, lbl).double(), d)
                x = sym(x + scale*v/steps)
        if geom == "le":
            x = spectral(state, "exp")
        if not torch.isfinite(x).all():
            raise FloatingPointError("Nonfinite prediction.")
        eig = torch.linalg.eigvalsh(sym(x))
        counters["raw_draws"] += len(x)
        counters["invalid_raw_draws"] += int((eig <= 0).any(-1).sum().item())
        raw_mean = x.reshape(n, n_mc, d, d).mean(1)
        counters["invalid_raw_means"] += int((torch.linalg.eigvalsh(raw_mean) <= 0).any(-1).sum().item())
        # Average FIRST: this is a point forecast comparison, not samplewise clipping.
        if geom == "euclidean":
            raw_mean = repair_euclidean(raw_mean)
        outputs.append(raw_mean.cpu().numpy())
    out = np.concatenate(outputs)
    if not np.isfinite(out).all() or (np.linalg.eigvalsh(out) <= 0).any():
        raise FloatingPointError("Output forecast failed strict SPD check.")
    return out, counters


def to_tensors(ds, ids, mean, sd, use_regime, device):
    return (
        torch.as_tensor(ds["P"][ids], dtype=torch.float64, device=device),
        torch.as_tensor(ds["Y"][ids], dtype=torch.float64, device=device),
        torch.as_tensor(ds["Q"][ids], dtype=torch.float64, device=device),
        torch.as_tensor((ds["features"][ids]-mean)/sd, dtype=torch.float32, device=device),
        torch.as_tensor(ds["regime"][ids] if use_regime else np.zeros(len(ids)),
                        dtype=torch.long, device=device),
    )


def train_epochs(net, geom, train, tau, epochs, args, validate=None):
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.n_epochs)
    best, best_epoch, best_state, stalled = np.inf, 0, None, 0
    history = []

    def evaluate(epoch, train_loss):
        nonlocal best, best_epoch, best_state, stalled
        p, _, q, c, lbl = validate
        pred, _ = predict(net, geom, p, c, lbl, tau, args)
        score = float(np.mean(qlike_np(pred, q.cpu().numpy())))
        history.append(dict(epoch=epoch, train_objective=train_loss, val_qlike=score))
        print(f"    epoch={epoch} train_loss={train_loss} val_qlike={score:.5f}", flush=True)
        if np.isfinite(score) and score < best - 1e-6:
            best, best_epoch, best_state, stalled = score, epoch, copy.deepcopy(net.state_dict()), 0
        else:
            stalled += 1

    # The untrained head has zero output and is a valid candidate, not an
    # unavailable baseline. Include it and all first-ten-epoch checkpoints.
    if validate is not None:
        evaluate(0, None)
    for epoch in range(1, epochs+1):
        net.train()
        order = torch.randperm(len(train[0]), device=train[0].device)
        losses = []
        for ix in order.split(args.batch_size):
            p, y, q, c, lbl = [a[ix] for a in train]
            optimizer.zero_grad(set_to_none=True)
            loss = loss_batch(net, geom, p, y, q, c, lbl, tau)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training objective.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        schedule.step()
        if validate is not None and (
            epoch <= 10 or epoch % args.eval_every == 0 or epoch == epochs
        ):
            evaluate(epoch, float(np.mean(losses)))
            if epoch >= args.min_epochs and stalled >= args.patience:
                break
    if validate is None:
        return epochs, None, history
    if best_state is None:
        raise RuntimeError("No finite validation checkpoint, including initialization.")
    net.load_state_dict(best_state)
    return best_epoch, best, history

def fit_predict(ds, train_ids, val_ids, all_ids, test_ids, config, seed, args, output, fold):
    name, geom, use_regime, tau = config
    device = torch.device(args.device)
    mean = ds["features"][train_ids].mean(0)
    sd = ds["features"][train_ids].std(0).clip(0.05)
    d = ds["P"].shape[-1]
    make_net = lambda: ForecastNet(d, len(mean), args.hidden_dim, args.n_layers,
                                   direct=geom == "cholesky").to(device)
    seed_all(seed)
    net = make_net()
    train = to_tensors(ds, train_ids, mean, sd, use_regime, device)
    val = to_tensors(ds, val_ids, mean, sd, use_regime, device)
    start = time.perf_counter()
    epoch, val_score, validation_history = train_epochs(net, geom, train, tau, args.n_epochs, args, validate=val)
    if not args.no_refit_after_selection:
        # Validation has finished before this fold's test. Refit at fixed selected epoch.
        mean = ds["features"][all_ids].mean(0)
        sd = ds["features"][all_ids].std(0).clip(0.05)
        seed_all(seed)
        net = make_net()
        train = to_tensors(ds, all_ids, mean, sd, use_regime, device)
        train_epochs(net, geom, train, tau, epoch, args)
    training_seconds = time.perf_counter()-start
    p, _, _, c, labels = to_tensors(ds, test_ids, mean, sd, use_regime, device)
    start = time.perf_counter()
    pred, stats = predict(net, geom, p, c, labels, tau, args)
    inference_seconds = time.perf_counter()-start
    info = dict(fold=fold, method=name, seed=seed, best_epoch=epoch, val_qlike=val_score,
                training_seconds=training_seconds, inference_seconds=inference_seconds,
                parameters=sum(p.numel() for p in net.parameters()), safeguards=stats,
                validation_history=validation_history,
                n_train=len(train_ids), n_validation=len(val_ids), n_refit=len(all_ids))
    if args.save_models:
        torch.save(dict(version=VERSION, config=config, state=net.state_dict(),
                        feature_mean=mean, feature_sd=sd, args=vars(args), info=info),
                   output / f"model_{fold}_{name}_{seed}.pt")
    return pred, info


def closed_form(ds, train_ids, test_ids):
    pred = {k: ds[k][test_ids].copy() for k in ("LW", "OAS", "Sample", "EWMA")}
    lp = np.stack([np_log(c) for c in ds["P"][train_ids]])
    ly = np.stack([np_log(c) for c in ds["Y"][train_ids]])
    lt = np.stack([np_log(c) for c in ds["P"][test_ids]])
    resid = ly-lp
    pred["LW_GlobalShift"] = np.stack([np_exp(a+resid.mean(0)) for a in lt])
    pred["LW_RegimeShift"] = np.empty_like(pred["LW"])
    pred["Regime_LEMean"] = np.empty_like(pred["LW"])
    for regime in (0, 1):
        tr = ds["regime"][train_ids] == regime
        te = ds["regime"][test_ids] == regime
        delta = resid[tr].mean(0) if tr.any() else resid.mean(0)
        loc = ly[tr].mean(0) if tr.any() else ly.mean(0)
        for j in np.flatnonzero(te):
            pred["LW_RegimeShift"][j] = np_exp(lt[j]+delta)
            pred["Regime_LEMean"][j] = np_exp(loc)
    return pred


def gmv_weights(cov, cap):
    cov = (cov+cov.T)/2
    d = len(cov)
    if cap*d < 1-1e-10:
        raise ValueError("Infeasible portfolio cap.")
    # Positive scalar scaling leaves the optimizer unchanged and improves SLSQP tolerances.
    cov = cov / (np.trace(cov)/d)
    result = minimize(lambda w: float(w@cov@w), np.ones(d)/d,
                      jac=lambda w: 2*cov@w, method="SLSQP",
                      bounds=[(0, cap)]*d,
                      constraints=[dict(type="eq", fun=lambda w: w.sum()-1,
                                        jac=lambda w: np.ones(d))],
                      options=dict(ftol=1e-11, maxiter=500))
    w = result.x
    if not result.success or abs(w.sum()-1)>1e-6 or w.min() < -1e-7 or w.max() > cap+1e-7:
        raise RuntimeError("Constrained GMV optimizer failed: " + result.message)
    return w


def backtest(covs, origins, returns, args, equal=False):
    """Trade before the first forecast return; buy-and-hold drift until next signal."""
    gross, net, turns, dates_used, weights = [], [], [], [], []
    current = np.zeros(returns.shape[1])
    for j, (cov, origin) in enumerate(zip(covs, origins)):
        target = np.ones(len(current))/len(current) if equal else gmv_weights(cov, args.max_weight)
        one_way = 1.0 if j == 0 else 0.5*np.abs(target-current).sum()
        turns.append(one_way)
        weights.append(target)
        current = target.copy()
        stop = origins[j+1] if j+1 < len(origins) else len(returns)
        for i in range(origin, stop):
            daily = float(current@returns[i])
            cost = args.cost_bps/10000*one_way if i == origin else 0.0
            gross.append(daily)
            net.append((1-cost)*(1+daily)-1)
            dates_used.append(i)
            current = current*(1+returns[i])/(1+daily)
    return np.array(gross), np.array(net), np.array(turns), np.array(dates_used), np.array(weights)


def block_indices(n, block, n_boot, rng):
    starts = rng.integers(0, n, size=(n_boot, math.ceil(n/block)))
    return ((starts[..., None]+np.arange(block)) % n).reshape(n_boot, -1)[:, :n]


def performance(r):
    vol = np.std(r, axis=-1, ddof=1)*np.sqrt(252)
    mean = np.mean(r, axis=-1)*252
    return vol, mean/(vol+1e-12)  # zero-risk-free descriptive ratio, not excess-return Sharpe


def summarize(predictions, seed_map, ds, test_ids, frame, args, output, high_comm):
    results, rows, portfolio_rows = {}, [], []
    all_scores = {}
    fit_records = json.loads((output/"fit_diagnostics.json").read_text())
    q = ds["Q"][test_ids]
    full = np.isfinite(q).all(axis=(1, 2))
    lw_score = qlike_np(predictions["LW"][0], q)
    rng = np.random.default_rng(2027)
    q_ix = block_indices(int(full.sum()), max(math.ceil(args.forward/args.test_step),
                                              math.ceil(args.block_days/args.test_step)),
                         args.n_boot, rng)
    returns = frame.to_numpy(np.float64)
    origins = ds["origin"][test_ids]
    baseline_bt = backtest(predictions["LW"][0], origins, returns, args)
    lw_gross = baseline_bt[0]
    day_ix = block_indices(len(lw_gross), args.block_days, args.n_boot, rng)
    lw_vol_boot = lw_gross[day_ix].std(-1, ddof=1)*np.sqrt(252)
    groups = {"all": np.ones(len(test_ids), bool),
              "stress": ds["stress"][test_ids], "normal": ~ds["stress"][test_ids],
              "high_commutator": high_comm, "other_commutator": ~high_comm}
    for name, covs in predictions.items():
        if not np.isfinite(covs).all():
            raise RuntimeError("Incomplete predictions for " + name)
        scores = np.stack([qlike_np(c, q) for c in covs])
        if np.isinf(scores).any():
            raise RuntimeError("Invalid QLIKE for " + name)
        all_scores[name] = scores[:, full].mean(0)
        delta = scores[:, full].mean(0)-lw_score[full]
        boot = delta[q_ix].mean(1)
        group_stats = {}
        for group, mask in groups.items():
            use = mask & full
            group_stats[group] = dict(n_windows=int(use.sum()),
                                     delta_qlike=float((scores[:, use].mean(0)-lw_score[use]).mean())
                                     if use.any() else None)
        gross_list, net_list, turns_list = [], [], []
        for s, cov in zip(seed_map[name], covs):
            gross, net, turns, days, weights = backtest(cov, origins, returns, args)
            gross_list.append(gross)
            net_list.append(net)
            turns_list.append(turns)
            for j, idx in enumerate(test_ids):
                rows.append(dict(method=name, seed=s, date=str(pd.Timestamp(ds["date"][idx]).date()),
                                 qlike=float(scores[len(gross_list)-1, j]) if full[j] else None,
                                 lw_qlike=float(lw_score[j]) if full[j] else None,
                                 stress=bool(ds["stress"][idx]), high_commutator=bool(high_comm[j]),
                                 min_eigenvalue=float(np.linalg.eigvalsh(cov[j]).min())))
            for j, day in enumerate(days):
                portfolio_rows.append(dict(method=name, seed=s, date=str(frame.index[day].date()),
                                           gross_return=gross[j], net_return=net[j]))
            np.savez_compressed(output/f"portfolio_{name}_{s}.npz", weights=weights,
                                origins=origins, turnover=turns, daily_indices=days,
                                gross_returns=gross, net_returns=net)
        gross_array, net_array = np.stack(gross_list), np.stack(net_list)
        vol, ratio = performance(gross_array)
        net_vol, net_ratio = performance(net_array)
        # Bootstrap the SAME statistic as reported: mean seed volatility, not volatility
        # of a seed-averaged portfolio. Seeds are optimization repeats, not market histories.
        vol_boot = np.stack([r[day_ix].std(-1, ddof=1)*np.sqrt(252) for r in gross_array]).mean(0)
        method_records = [r for r in fit_records if r["method"] == name]
        draws = sum(r["safeguards"]["raw_draws"] for r in method_records)
        invalid_draws = sum(r["safeguards"]["invalid_raw_draws"] for r in method_records)
        invalid_means = sum(r["safeguards"]["invalid_raw_means"] for r in method_records)
        stats = dict(
            raw_draw_spd_fraction=1-invalid_draws/draws if draws else 1.0,
            raw_mean_spd_fraction=1-invalid_means/(len(covs)*len(test_ids)),
            qlike_seed_sd=float(scores[:, full].mean(1).std(ddof=1)) if len(covs)>1 else 0.0,
            n_seeds=len(covs), n_score_windows=int(full.sum()), n_portfolio_days=len(lw_gross),
            qlike=float(scores[:, full].mean()), delta_qlike_vs_LW=float(delta.mean()),
            delta_qlike_ci95=np.quantile(boot, [.025, .975]).tolist(),
            annual_vol=float(vol.mean()), annual_vol_seed_sd=float(vol.std(ddof=1)) if len(vol)>1 else 0,
            delta_annual_vol_vs_LW=float(vol.mean()-performance(lw_gross)[0]),
            delta_annual_vol_ci95=np.quantile(vol_boot-lw_vol_boot, [.025, .975]).tolist(),
            zero_rf_sharpe=float(ratio.mean()), net_annual_vol=float(net_vol.mean()),
            net_zero_rf_sharpe=float(net_ratio.mean()),
            annual_compound_return=float(np.mean(np.prod(1+net_array, axis=1)**(252/net_array.shape[1])-1)),
            mean_turnover=float(np.mean(turns_list)), groups=group_stats,
        )
        results[name] = stats
    # Equal weight is a portfolio comparator only; it is not a covariance forecast.
    eq = backtest(predictions["LW"][0], origins, returns, args, equal=True)
    results["EqualWeight"] = dict(annual_vol=float(performance(eq[0])[0]),
                                 net_zero_rf_sharpe=float(performance(eq[1])[1]),
                                 mean_turnover=float(eq[2].mean()))
    (output/"summary.json").write_text(json.dumps(results, indent=2, allow_nan=False))
    pairwise = []
    names = list(all_scores)
    for i, a in enumerate(names):
        for b in names[i+1:]:
            delta = all_scores[a]-all_scores[b]
            ci = np.quantile(delta[q_ix].mean(1), [.025, .975])
            pairwise.append(dict(method_a=a, method_b=b, delta_a_minus_b=float(delta.mean()),
                                 ci95_low=float(ci[0]), ci95_high=float(ci[1])))
    pd.DataFrame(pairwise).to_csv(output/"pairwise_qlike.csv", index=False)
    pd.DataFrame(rows).to_csv(output/"window_scores.csv", index=False)
    pd.DataFrame(portfolio_rows).to_csv(output/"daily_portfolio_returns.csv", index=False)
    table = pd.DataFrame({n: {k: v for k, v in r.items() if not isinstance(v, (dict, list))}
                          for n, r in results.items()}).T
    table.to_csv(output/"summary.csv")
    print("\n", table[["qlike", "delta_qlike_vs_LW", "annual_vol", "net_zero_rf_sharpe"]].to_string())
    print("\nPaired 95% intervals are unadjusted; subgroup analyses are descriptive.")
    print("QLIKE uses complete horizons; the portfolio includes the final partial holding interval.")
    return results


def configs(args):
    result = []
    for geom in args.models.split(","):
        geom = geom.strip()
        if geom not in {"aim", "le", "euclidean", "cholesky"}:
            raise ValueError("Unknown --models entry: " + geom)
        title = {"aim": "AIM", "le": "LE", "euclidean": "EuclideanProjected",
                 "cholesky": "DirectCholesky"}[geom]
        result.append((title+"_R", geom, True, args.source_noise))
        if args.ablation and geom != "cholesky":
            result.append((title+"_NoLabel", geom, False, args.source_noise))
            if args.source_noise != 0:
                result.append((title+"_Deterministic", geom, True, 0.0))
    if not result:
        raise ValueError("At least one model is required.")
    return result


def run(args):
    frame, vix, source = load_data(args)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    old_manifest = None
    if (output/"manifest.json").exists():
        if not args.resume:
            raise FileExistsError("Output directory contains a run. Use --resume or a new directory.")
        old_manifest = json.loads((output/"manifest.json").read_text())
    data_hash = hashlib.sha256(frame.to_csv().encode()+vix.to_csv().encode()).hexdigest()
    manifest = dict(
        version=VERSION, args=vars(args), source=source, tickers=list(frame.columns),
        actual_data_start=str(frame.index[0].date()), actual_data_end=str(frame.index[-1].date()),
        data_sha256=data_hash, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        python=platform.python_version(), torch=torch.__version__,
        numpy=np.__version__, pandas=pd.__version__,
        universe_note="Fixed retrospective subset; not survivorship-free, not all index constituents.",
        target="Future zero-mean simple-return second moment, percent-return squared units.",
        forecast_covariance_file_units="Decimal simple-return squared; divide model units by 10000.",
        inference_note="Annual refit uses only targets fully observed before January 1.",
        uncertainty_note="Paired circular block bootstrap; seed averages; unadjusted marginal intervals.",
        trading_note=f"Signal lag={args.signal_lag} sessions. At return origin i, features end "
                     f"at i-1-signal_lag; trade at close i-1. Holdings drift until next signal.",
    )
    if old_manifest is not None:
        ignored = {"resume", "threads", "device"}
        old_args = {k: v for k, v in old_manifest["args"].items() if k not in ignored}
        new_args = {k: v for k, v in vars(args).items() if k not in ignored}
        if old_args != new_args or old_manifest["data_sha256"] != data_hash:
            raise ValueError("Resume rejected: configuration or data changed.")
        if old_manifest.get("script_sha256") != manifest["script_sha256"]:
            raise ValueError("Resume rejected: script contents changed.")
        if old_manifest["version"] != VERSION:
            raise ValueError("Resume rejected: script version changed.")
    else:
        (output/"manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"{VERSION}: d={frame.shape[1]}, {len(frame)} days; {source}", flush=True)
    print(manifest["universe_note"], flush=True)
    ds = build_windows(frame, vix, args)
    is_test = ds["test_grid"] & (ds["date"] >= np.datetime64(args.start_test))
    is_test &= ds["date"] <= np.datetime64(args.end_test)
    test_ids = np.flatnonzero(is_test)
    if len(test_ids) < 6:
        raise ValueError("Too few test windows.")
    test_positions = {idx: j for j, idx in enumerate(test_ids)}
    seeds = [int(s) for s in args.seeds.split(",")]
    if len(seeds) != len(set(seeds)):
        raise ValueError("Seeds must be unique.")
    conf = configs(args)
    d = frame.shape[1]
    base_names = ["LW", "OAS", "Sample", "EWMA", "LW_GlobalShift", "LW_RegimeShift", "Regime_LEMean"]
    seed_map = {name: [0] for name in base_names}
    seed_map.update({name: seeds for name, *_ in conf})
    predictions = {n: np.full((len(ss), len(test_ids), d, d), np.nan) for n, ss in seed_map.items()}
    high_comm = np.zeros(len(test_ids), bool)
    years = sorted(set(pd.DatetimeIndex(ds["date"][test_ids]).year))
    fold_plan = []
    if args.refit == "annual":
        for year in years:
            ids = test_ids[pd.DatetimeIndex(ds["date"][test_ids]).year == year]
            cutoff = max(pd.Timestamp(f"{year}-01-01"), pd.Timestamp(args.start_test))
            fold_plan.append((str(year), cutoff, ids))
    else:
        fold_plan = [("frozen", pd.Timestamp(args.start_test), test_ids)]
    fit_info = json.loads((output/"fit_diagnostics.json").read_text()) if (
        args.resume and (output/"fit_diagnostics.json").exists()) else []
    for fold, cutoff, ids in fold_plan:
        cutoff_i = int(frame.index.searchsorted(cutoff))
        val_start = cutoff-pd.DateOffset(years=args.val_years)
        val_i = int(frame.index.searchsorted(val_start))
        available = ds["train_grid"] & (ds["target_end"] < cutoff_i)
        available &= ds["date"] >= np.datetime64(args.start_train)
        train_ids = np.flatnonzero(available & (ds["target_end"] < val_i))
        val_ids = np.flatnonzero(available & (ds["origin"] >= val_i))
        all_ids = np.flatnonzero(available)
        if len(train_ids) < 80 or len(val_ids) < 20:
            raise ValueError(f"Fold {fold} has too little training/validation data: "
                             f"{len(train_ids)}/{len(val_ids)}")
        assert ds["target_end"][train_ids].max() < ds["origin"][val_ids].min()
        assert ds["target_end"][all_ids].max() < ds["origin"][ids].min()
        positions = np.array([test_positions[idx] for idx in ids])
        threshold = np.quantile(ds["commutator"][all_ids], 0.75)
        high_comm[positions] = ds["commutator"][ids] >= threshold
        fitting_ids = train_ids if args.no_refit_after_selection else all_ids
        baseline = closed_form(ds, fitting_ids, ids)
        for name, pred in baseline.items():
            predictions[name][0, positions] = pred
        print(f"\nFold {fold}: train={len(train_ids)}, val={len(val_ids)}, "
              f"refit={len(all_ids)}, test={len(ids)}", flush=True)
        for config in conf:
            name = config[0]
            for s_index, seed in enumerate(seeds):
                print(f"  {name}, seed={seed}", flush=True)
                saved = output/f"forecast_{fold}_{name}_{seed}.npz"
                record = next((r for r in fit_info if r["fold"] == fold
                               and r["method"] == name and r["seed"] == seed), None)
                if args.resume and saved.exists() and record is not None:
                    with np.load(saved, allow_pickle=False) as cache:
                        if not np.array_equal(cache["dates"], ds["date"][ids].astype(str)):
                            raise ValueError("Resume forecast dates do not match.")
                        predictions[name][s_index, positions] = cache["covariance"]*RETURN_SCALE**2
                    print("    restored completed fit", flush=True)
                    continue
                # A crash between diagnostic and forecast saves leaves an incomplete fit.
                fit_info = [r for r in fit_info if not (
                    r["fold"] == fold and r["method"] == name and r["seed"] == seed)]
                try:
                    pred, info = fit_predict(ds, train_ids, val_ids, all_ids, ids,
                                             config, seed, args, output, fold)
                except Exception as exc:
                    failure = dict(fold=fold, method=name, seed=seed,
                                   error=repr(exc), completed_fits=fit_info)
                    (output/"failure.json").write_text(json.dumps(failure, indent=2))
                    raise
                predictions[name][s_index, positions] = pred
                info.update(commutator_threshold=float(threshold),
                            train_last_target=str(frame.index[ds["target_end"][train_ids].max()].date()),
                            val_first_origin=str(pd.Timestamp(ds["date"][val_ids[0]]).date()),
                            refit_last_target=str(frame.index[ds["target_end"][all_ids].max()].date()),
                            test_first_origin=str(pd.Timestamp(ds["date"][ids[0]]).date()))
                fit_info.append(info)
                (output/"fit_diagnostics.json").write_text(json.dumps(fit_info, indent=2))
                # Persist completed fold predictions so a later failure loses no finished fit.
                np.savez_compressed(output/f"forecast_{fold}_{name}_{seed}.npz",
                                    covariance=pred/RETURN_SCALE**2,
                                    dates=ds["date"][ids].astype(str))
    for name, covs in predictions.items():
        np.savez_compressed(output/f"forecast_all_{name}.npz",
                            covariance=covs/RETURN_SCALE**2,
                            dates=ds["date"][test_ids].astype(str), seeds=seed_map[name])
    summarize(predictions, seed_map, ds, test_ids, frame, args, output, high_comm)
    print("\nSaved results to", output.resolve())


def self_test():
    seed_all(17)
    d, n = 4, 6
    a = torch.randn(n, d, d, dtype=torch.float64)
    p = a@a.transpose(-1, -2)+torch.eye(d)
    b = torch.randn(n, d, d, dtype=torch.float64)
    y = b@b.transpose(-1, -2)+torch.eye(d)
    torch.testing.assert_close(smat(svec(p), d), p)
    torch.testing.assert_close(spectral(spectral(p, "log"), "exp"), p)
    x, _ = aim_path_target(p, y, torch.zeros(n, dtype=torch.float64))
    torch.testing.assert_close(x, p)
    x, _ = aim_path_target(p, y, torch.ones(n, dtype=torch.float64))
    torch.testing.assert_close(x, y)
    t = torch.full((n,), 0.43, dtype=torch.float64)
    xt, w = aim_path_target(p, y, t)
    dt = 1e-5
    xp, _ = aim_path_target(p, y, t+dt)
    xm, _ = aim_path_target(p, y, t-dt)
    root = spectral(xt, "sqrt")
    torch.testing.assert_close((xp-xm)/(2*dt), root@w@root, rtol=1e-5, atol=1e-6)
    diag0 = torch.diag_embed(torch.rand(n, d).double()+1)
    diag1 = torch.diag_embed(torch.rand(n, d).double()+2)
    _, w = aim_path_target(diag0, diag1, t)
    torch.testing.assert_close(w, spectral(diag1, "log")-spectral(diag0, "log"))
    vix = np.linspace(12, 40, 800)
    rg, pc = causal_regimes(vix)
    changed = vix.copy()
    changed[500:] *= 10
    rg2, pc2 = causal_regimes(changed)
    np.testing.assert_equal(rg[:501], rg2[:501])
    np.testing.assert_equal(pc[:501], pc2[:501])
    assert rg[:253].max() == -1
    cov = np.diag([0.01, 1, 2, 3])
    weights = gmv_weights(cov, .4)
    assert weights.max() <= .4+1e-7 and abs(weights.sum()-1) < 1e-7
    np.testing.assert_allclose(weights, gmv_weights(cov*100, .4), atol=1e-7)
    q = np.eye(d)
    assert qlike_np(np.array([q]), np.array([q]))[0] < qlike_np(np.array([2*q]), np.array([q]))[0]
    args = parse_args([])
    args.n_mc, args.n_steps_ode, args.predict_batch = 3, 4, 2
    for geom in ("aim", "le", "euclidean", "cholesky"):
        net = ForecastNet(d, 7, 16, 1, geom == "cholesky")
        cond = torch.zeros(n, 7)
        labels = torch.zeros(n, dtype=torch.long)
        loss = loss_batch(net, geom, p, y, y, cond, labels, .15)
        loss.backward()
        assert torch.isfinite(loss)
        assert all(torch.isfinite(z.grad).all() for z in net.parameters() if z.grad is not None)
        pred, counters = predict(net, geom, p, cond, labels, .15, args)
        assert np.linalg.eigvalsh(pred).min() > 0
        pred2, _ = predict(net, geom, p, cond, labels, .15, args)
        np.testing.assert_allclose(pred, pred2)
        # Zero-field deterministic source must reproduce LW in every flow arm.
        if geom != "cholesky":
            zero, _ = predict(net, geom, p, cond, labels, 0, args)
            np.testing.assert_allclose(zero, p.numpy(), atol=1e-8)
    raw = torch.tensor([[[-1., 0.], [0., 2.]]], dtype=torch.float64)
    assert torch.linalg.eigvalsh(repair_euclidean(raw)).min() > 0
    print("PASS: matrix identities, AIM derivative/commuting case, causal labels, "
          "constrained GMV, QLIKE, all four training gradients and samplers, repeatable MC.")

    # Feature timing: modifying unavailable returns and VIX cannot change a forecast's inputs.
    rng = np.random.default_rng(9)
    index = pd.bdate_range("2004-01-01", periods=1100)
    frame = pd.DataFrame(rng.normal(0, .01, (1100, 4)), index=index, columns=list("ABCD"))
    vix_series = pd.Series(rng.uniform(12, 35, 1100), index=index)
    check = parse_args([])
    check.start_test = str(index[900].date())
    check.train_step = 150
    check.test_step = 63
    check.lookback = 42  # also exercise custom source-window conditioning
    ds1 = build_windows(frame, vix_series, check)
    row = int(np.flatnonzero(ds1["test_grid"])[0])
    origin = ds1["origin"][row]
    changed_frame, changed_vix = frame.copy(), vix_series.copy()
    changed_frame.iloc[origin-check.signal_lag:] *= 4
    changed_vix.iloc[origin-check.signal_lag:] *= 2
    ds2 = build_windows(changed_frame, changed_vix, check)
    for key in ("P", "features", "regime", "commutator", "LW", "OAS", "Sample", "EWMA"):
        np.testing.assert_allclose(ds1[key][row], ds2[key][row])
    assert not np.allclose(ds1["Q"][row], ds2["Q"][row])
    check.max_weight = .4
    rr = np.array([[.1, 0, 0, 0], [.1, 0, 0, 0], [0, 0, 0, 0], [.1, 0, 0, 0]])
    bt = backtest(np.stack([np.eye(4)]*2), np.array([0, 2]), rr, check, equal=True)
    np.testing.assert_allclose(np.prod(1+bt[0][:2]), .25*1.1**2+.75)
    assert bt[2][1] > 0  # turnover against drifted holdings, not previous target weights
    print("PASS: full-feature causality with execution lag and buy-and-hold portfolio accounting.")

    # A deliberately deteriorating training target must not force selection of
    # a worse trained model when a valid zero-epoch checkpoint exists.
    check = parse_args([])
    check.n_epochs, check.eval_every, check.min_epochs = 2, 10, 50
    check.patience, check.n_mc, check.n_steps_ode, check.predict_batch = 5, 1, 2, 2
    check.batch_size, check.lr = 2, .01
    class ScalarCovarianceNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = nn.Parameter(torch.zeros(1))
        def forward(self, state, t, cond, regime):
            return self.bias.expand(len(state), 1)
    net = ScalarCovarianceNet()
    base = torch.ones(2, 1, 1, dtype=torch.float64)
    target = base * 4
    cond = torch.zeros(2, 1)
    labels = torch.zeros(2, dtype=torch.long)
    training = (base, target, target, cond, labels)
    validation = (base, base, base, cond, labels)
    selected, score, history = train_epochs(
        net, "le", training, 0, check.n_epochs, check, validate=validation)
    assert selected == 0
    assert [entry["epoch"] for entry in history] == [0, 1, 2]
    assert float(net.bias.detach()) == 0
    epochs, _, _ = train_epochs(net, "le", training, 0, 0, check)
    assert epochs == 0 and float(net.bias.detach()) == 0
    print("PASS: initialization/early checkpoints retained, zero-epoch refit supported.")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--cache_path", default="data/financial_cache.pt",
                        help="Existing ZIP .pt cache, or a .csv path for new Yahoo downloads.")
    parser.add_argument("--prices_csv", default="", help="Adjusted price CSV: Date,tickers...,^VIX")
    parser.add_argument("--tickers", default=",".join(DEFAULT_TICKERS))
    parser.add_argument("--data_start", default="2004-01-01")
    parser.add_argument("--start_train", default="2005-01-01")
    parser.add_argument("--start_test", default="2020-01-01")
    parser.add_argument("--end_test", default="2024-12-31")
    parser.add_argument("--forward", type=int, default=63)
    parser.add_argument("--lookback", type=int, default=63)
    parser.add_argument("--train_step", type=int, default=5)
    parser.add_argument("--test_step", type=int, default=21)
    parser.add_argument("--signal_lag", type=int, default=1,
                        help="Sessions between final feature close and execution close; 0 is idealized.")
    parser.add_argument("--val_years", type=int, default=3)
    parser.add_argument("--refit", choices=["annual", "frozen"], default="annual")
    parser.add_argument("--target_ridge", type=float, default=1e-4)
    parser.add_argument("--regime_threshold", type=float, default=.8)
    parser.add_argument("--ewma_halflife", type=float, default=21)
    parser.add_argument("--models", default="aim,le,euclidean,cholesky")
    parser.add_argument("--source_noise", type=float, default=.15)
    parser.add_argument("--n_mc", type=int, default=16)
    parser.add_argument("--mc_seed", type=int, default=12345)
    parser.add_argument("--n_steps_ode", type=int, default=25)
    parser.add_argument("--seeds", default="42,43,44,45,46")
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--n_layers", type=int, default=3)
    parser.add_argument("--n_epochs", type=int, default=200)
    parser.add_argument("--eval_every", type=int, default=10)
    parser.add_argument("--patience", type=int, default=10, help="Validation checks without improvement.")
    parser.add_argument("--min_epochs", type=int, default=50,
                        help="Minimum training epochs before stopping; limited by n_epochs.")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--predict_batch", type=int, default=16, help="Forecast origins per inference batch.")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=2, help="CPU BLAS/PyTorch threads.")
    parser.add_argument("--max_weight", type=float, default=.25)
    parser.add_argument("--cost_bps", type=float, default=10)
    parser.add_argument("--block_days", type=int, default=126)
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--no_refit_after_selection", action="store_true")
    parser.add_argument("--save_models", action="store_true")
    parser.add_argument("--resume", action="store_true",
                        help="Restore completed fits only if configuration and data match.")
    parser.add_argument("--output_dir", default="results/financial_v21")
    parser.add_argument("--self_test", action="store_true")
    args = parser.parse_args(argv)
    for key in ("forward", "lookback", "train_step", "test_step", "val_years", "n_mc",
                "n_steps_ode", "n_epochs", "eval_every", "patience", "batch_size",
                "predict_batch", "block_days", "n_boot", "threads", "hidden_dim", "n_layers", "min_epochs"):
        if getattr(args, key) <= 0:
            parser.error("--"+key+" must be positive")
    if args.lookback < 2 or args.forward < 2 or args.source_noise < 0 or args.target_ridge <= 0:
        parser.error("Lookback/forward must be >=2; source noise >=0; target ridge >0.")
    if not 0 < args.regime_threshold < 1 or not 0 < args.max_weight <= 1:
        parser.error("Invalid regime threshold or weight cap.")
    if args.signal_lag < 0:
        parser.error("signal_lag must be nonnegative")
    if args.cost_bps < 0 or args.lr <= 0 or args.ewma_halflife <= 0:
        parser.error("Invalid cost, learning rate, or EWMA half-life.")
    if pd.Timestamp(args.start_test) > pd.Timestamp(args.end_test):
        parser.error("start_test must be <= end_test")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    torch.set_num_threads(arguments.threads)
    if arguments.self_test:
        self_test()
    else:
        run(arguments)

