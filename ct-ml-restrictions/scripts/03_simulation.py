"""Experiment 3 - Monte Carlo: when do economic restrictions help?

Grid: 6 data-generating processes (src/ctml/data/synthetic.py) x 2 signal levels
(cross-sectional R^2 of the truth 0.5% / 2%) x 3 training lengths (24 / 96 / 384
months of 1,000 stocks) x replications. Test window: 60 months.
Every tree rung is early-stopped on the last 20% of training months, so a
restriction is only credited for what statistical regularisation does not
already deliver (the fair comparison; experiment 1 shows the unfair one).

Run:  python scripts/03_simulation.py [--reps 4] [--quick]
Re-running resumes: each replication is cached in outputs/cache/sim/.
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
import warnings

import numpy as np
import pandas as pd

from ctml import ladder as LD
from ctml.config import CACHE, LOG, TAB, ensure_dirs
from ctml.data.synthetic import SimConfig, Simulator

warnings.filterwarnings("ignore")
ensure_dirs()
ap = argparse.ArgumentParser()
ap.add_argument("--reps", type=int, default=4)
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()

DGPS = ["additive", "hedge", "interact", "size", "wrong", "weak"]
SNRS = [0.005, 0.02]
TTR = [24, 96, 384]
TTE = 60
RUNGS = ["R1 ridge", "R1s sign-LS", "R2 CT-comb", "R3 additive", "R4 additive+mono", "R5 mono", "R6 free",
         "R7c iso+NNLS", "T theme-dir", "X5 xgb-mono", "X6 xgb-free"]
if args.quick:
    DGPS, SNRS, TTR, args.reps = ["hedge"], [0.02], [24], 1
cdir = CACHE / "sim"
cdir.mkdir(parents=True, exist_ok=True)
logf = open(LOG / "simulation.log", "a")


def one(dgp, snr, ttr, rep):
    key = f"{dgp}_{snr}_{ttr}_{rep}"
    f = cdir / f"{key}.json"
    if f.exists():
        return json.loads(f.read_text())
    t0 = time.time()
    seed = 10_000 * rep + 100 * DGPS.index(dgp) + TTR.index(ttr) + int(snr * 1000)
    sim = Simulator(SimConfig(dgp=dgp, snr=snr, seed=seed))
    X, y, m, t = sim.panel(ttr + TTE)
    tr, te = t < ttr, t >= ttr
    preds, info = LD.fit_predict(X[tr], y[tr], t[tr], X[te], sim.s, sim.themes, RUNGS)
    post, diag = LD.postprocess(preds, X[te], t[te], sim.s, record_terms_y=y[te])
    preds.update(post)
    df = pd.DataFrame({"month": t[te], "y": y[te], "m": m[te], **preds})
    ev = LD.evaluate_xs(df, list(preds), truth="m")
    out = {"dgp": dgp, "snr": snr, "ttr": ttr, "rep": rep, "seconds": time.time() - t0,
           "metrics": ev.to_dict(orient="index"),
           "best_iter": info.get("best_iter", {}),
           "diag": {c: float(diag[c].mean()) for c in diag.columns if c != "month"},
           "test_stat": {w: {"mean_G_minus_D": float((diag[f"{w}_G"] - diag[f"{w}_D"]).mean()),
                             "mean_D": float(diag[f"{w}_D"].mean())} for w in ("P-cov", "P-spr", "P-mono")},
           "iso_nnls_zero_share": info.get("iso_nnls_zero_share"),
           "signls_zero_share": info.get("signls_zero_share")}
    f.write_text(json.dumps(out))
    print(f"{key:28s} {out['seconds']:6.0f}s  R6 R2_truth {ev.loc['R6 free', 'R2_truth']:+.3f}  "
          f"R5 {ev.loc['R5 mono', 'R2_truth']:+.3f}  P-cov {ev.loc['P-cov(R6)', 'R2_truth']:+.3f}", file=logf,
          flush=True)
    return out


results = []
for rep, ttr, snr, dgp in itertools.product(range(args.reps), TTR, SNRS, DGPS):
    results.append(one(dgp, snr, ttr, rep))

rows = []
for r in results:
    for mdl, met in r["metrics"].items():
        rows.append(dict(dgp=r["dgp"], snr=r["snr"], ttr=r["ttr"], rep=r["rep"], model=mdl, **met))
D = pd.DataFrame(rows)
D.to_csv(TAB / ("sim_results_raw.csv" if not args.quick else "sim_quick.csv"), index=False)
S = D.groupby(["dgp", "snr", "ttr", "model"])[["R2_truth", "corr_truth", "R2_zero", "IC", "SR_ls"]].mean()
S.to_csv(TAB / ("sim_results_mean.csv" if not args.quick else "sim_quick_mean.csv"))
T = pd.DataFrame([dict(dgp=r["dgp"], snr=r["snr"], ttr=r["ttr"], rep=r["rep"],
                       **{f"{w}_{k}": v for w, d in r["test_stat"].items() for k, v in d.items()},
                       **{k: v for k, v in r["diag"].items() if k.endswith("violated") or k.endswith("rel")})
                  for r in results])
T.to_csv(TAB / ("sim_restriction_tests.csv" if not args.quick else "sim_quick_tests.csv"), index=False)
print(S["R2_truth"].unstack("model").round(3).to_string())
