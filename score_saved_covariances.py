#!/usr/bin/env python3
"""Post-hoc covariance scores from saved forecast_all_*.npz files.
Run from the RC-RFM project root. No models are retrained.
"""
import argparse
import json
import math
import sys
from pathlib import Path
import numpy as np


def log_spd(a):
    eig, vec = np.linalg.eigh((a+a.T)/2)
    if not np.isfinite(eig).all() or eig.min() <= 0:
        raise ValueError("Scoring requires strictly SPD matrices; no silent eigenvalue clipping.")
    return (vec*np.log(eig))@vec.T


def distances(c, q):
    logc, logq = log_spd(c), log_spd(q)
    eig, vec = np.linalg.eigh((c+c.T)/2)
    invroot = (vec*(eig**-.5))@vec.T
    whitened = invroot@q@invroot
    log_whitened = log_spd(whitened)
    delta = c-q
    return dict(
        frobenius=float(np.linalg.norm(delta)),
        frobenius_squared=float(np.sum(delta*delta)),
        relative_frobenius=float(np.linalg.norm(delta)/np.linalg.norm(q)),
        airm=float(np.linalg.norm(log_whitened)),
        logeuclidean=float(np.linalg.norm(logc-logq)),
    )


def bootstrap_indices(n, block, count):
    rng = np.random.default_rng(2027)
    starts = rng.integers(0,n,size=(count,math.ceil(n/block)))
    return ((starts[...,None]+np.arange(block))%n).reshape(count,-1)[:,:n]


def main(options):
    import pandas as pd
    from sklearn.covariance import LedoitWolf
    root = Path(options.project_root).resolve()
    sys.path.insert(0, str(root/"scripts"))
    import real_financial as f
    run = Path(options.run_dir).resolve()
    manifest = json.loads((run/"manifest.json").read_text())
    arguments = argparse.Namespace(**manifest["args"])
    if options.cache_path:
        arguments.cache_path = options.cache_path
    elif not Path(arguments.cache_path).is_absolute():
        arguments.cache_path = str(root/arguments.cache_path)
    if arguments.prices_csv and not Path(arguments.prices_csv).is_absolute():
        arguments.prices_csv = str(root/arguments.prices_csv)
    frame, vix, _ = f.load_data(arguments)
    if list(frame.columns) != manifest["tickers"]:
        raise ValueError("Ticker order differs from the run manifest.")
    # Fixed percent-return units match QLIKE and eigenvalues in the supplied CSV.
    r = frame.to_numpy(np.float64)*100
    files = sorted(run.glob("forecast_all_*.npz"))
    if not files:
        raise FileNotFoundError("No saved forecast_all_*.npz files in --run_dir.")
    rows, arrays, scores = [], {}, {}
    dates_common = None
    for path in files:
        name = path.stem.removeprefix("forecast_all_")
        with np.load(path, allow_pickle=False) as saved:
            covs = saved["covariance"]*10000
            dates = pd.to_datetime(saved["dates"])
            seeds = saved["seeds"]
        if covs.shape[-2:] != (r.shape[1],r.shape[1]):
            raise ValueError("Forecast dimensions differ from data.")
        full = []
        for date in dates:
            i = frame.index.get_loc(date)
            full.append(i+arguments.forward <= len(r))
        full = np.asarray(full)
        kept_dates = dates[full]
        if dates_common is None:
            dates_common = kept_dates
        elif not dates_common.equals(kept_dates):
            raise ValueError("Methods have different score dates.")
        values = {}
        for s, seed in enumerate(seeds):
            for j in np.flatnonzero(full):
                date = dates[j]
                i = frame.index.get_loc(date)
                future = r[i:i+arguments.forward]
                qraw = future.T@future/arguments.forward
                qgeo = f.regularize(qraw, options.target_ridge)
                c = covs[s,j]
                value = distances(c,qgeo)
                past_end = i-arguments.signal_lag
                past = r[past_end-arguments.lookback:past_end]
                lw = f.regularize(LedoitWolf().fit(past).covariance_,1e-8)
                logdet = float(np.trace(log_spd(c))/r.shape[1])
                quadratic = float(np.trace(np.linalg.solve(c,qraw))/r.shape[1])
                value.update(
                    qlike=logdet+quadratic,
                    logdet_per_asset=logdet, quadratic_term_per_asset=quadratic,
                    trace_ratio_to_LW=float(np.trace(c)/np.trace(lw)),
                    trace_ratio_to_realized=float(np.trace(c)/np.trace(qraw)),
                    minimum_eigenvalue=float(np.linalg.eigvalsh(c).min()),
                    condition_number=float(np.linalg.cond(c)),
                )
                rows.append(dict(method=name,seed=int(seed),date=str(date.date()),**value))
                values[(int(seed),str(date.date()))] = value
        keys=list(next(iter(values.values())))
        arrays[name] = {key:np.array([
            [values[(int(seed),str(date.date()))][key] for date in kept_dates]
            for seed in seeds]) for key in keys}
        scores[name] = {key:float(a.mean()) for key,a in arrays[name].items()}
    if "LW" not in arrays:
        raise ValueError("LW forecasts are needed for paired comparisons.")
    count = len(dates_common)
    block = max(math.ceil(arguments.forward/arguments.test_step),
                math.ceil(arguments.block_days/arguments.test_step))
    indices = bootstrap_indices(count,block,options.n_boot)
    comparisons = []
    metrics = ["frobenius","frobenius_squared","relative_frobenius",
               "airm","logeuclidean","qlike"]
    pairs=[(name,"LW") for name in arrays if name!="LW"]
    if "AIM_R" in arrays and "LE_R" in arrays:
        pairs.append(("LE_R","AIM_R"))
    for a,b in pairs:
        for metric in metrics:
            delta=arrays[a][metric].mean(0)-arrays[b][metric].mean(0)
            ci=np.quantile(delta[indices].mean(1),[.025,.975])
            comparisons.append(dict(method_a=a,method_b=b,metric=metric,
                                    delta_a_minus_b=float(delta.mean()),
                                    ci95_low=float(ci[0]),ci95_high=float(ci[1])))
    output = run/"posthoc_geometry"
    output.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(output/"per_window_covariance_scores.csv",index=False)
    pd.DataFrame(scores).T.to_csv(output/"summary.csv")
    pd.DataFrame(comparisons).to_csv(output/"paired_differences.csv",index=False)
    (output/"scoring_protocol.json").write_text(json.dumps(dict(
        status="Exploratory post-hoc diagnostics, selected models unchanged",
        n_windows=count, geometry_target_ridge=options.target_ridge,
        geometry_target="Future raw zero-mean second moment plus specified relative ridge",
        qlike_target="Future raw zero-mean second moment, without added scoring ridge",
        covariance_units="Percent-return squared for Frobenius and QLIKE level",
        bootstrap="Paired circular window blocks; fixed optimizer seeds; unadjusted intervals",
        block_windows=block,n_boot=options.n_boot,
        caution="Geometric scores describe realized-proxy location, not latent covariance "
                "or conditional distribution accuracy.",
    ),indent=2))
    print(pd.DataFrame(scores).T[["frobenius","airm","logeuclidean","qlike"]].to_string())
    print("Saved exploratory scores to",output)
    print("No forecasts, training settings, or existing results were changed.")


def self_test():
    a=np.diag([1.,4.,9.])
    same=distances(a,a)
    assert max(abs(v) for v in same.values())<1e-12
    b=np.diag([2.,3.,12.])
    value=distances(a,b)
    np.testing.assert_allclose(value["airm"],value["logeuclidean"],atol=1e-12)
    m=np.array([[1.,.3,.2],[0.,2.,.1],[.2,0.,1.]])
    transformed=distances(m@a@m.T,m@b@m.T)
    np.testing.assert_allclose(transformed["airm"],value["airm"],atol=1e-10)
    try:
        distances(a,np.diag([1.,0.,1.]))
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid target was silently scored.")
    print("PASS: distances, commuting identity, AIM congruence invariance, strict SPD scoring.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir")
    parser.add_argument("--project_root",default=".")
    parser.add_argument("--cache_path",default="")
    parser.add_argument("--target_ridge",type=float,default=0,
                        help="Relative ridge for geometric target only; 0 means raw realized proxy.")
    parser.add_argument("--n_boot",type=int,default=2000)
    parser.add_argument("--self_test",action="store_true")
    opts=parser.parse_args()
    if opts.self_test:
        self_test()
    else:
        if not opts.run_dir or opts.n_boot<=0 or opts.target_ridge<0:
            parser.error("Provide --run_dir; n_boot>0 and target_ridge>=0 are required.")
        main(opts)

