"""Experiment 8 - the restriction ladder with neural networks (Monte Carlo).

Same panels as experiment 3 (identical seeds, so every network is compared with the
tree rungs on the *same* data): 6 DGPs x 2 signal levels x 3 training lengths, test
window 60 months of 1,000 stocks. Every network is early-stopped on the last 20% of
training months and averaged over `--seeds` initialisations (one at 384 months).

Rungs (src/ctml/models/neural.py): N0 free MLP, N1 NAM, N2 monotone NAM, N3
constrained monotone net, N3L Lipschitz monotone net, NT theme-directional net,
NP paths+join, NS soft (gradient penalty); post-processing of N0: P-cov(N0) with its
restriction test, NB = 0.5 N3 + 0.5 N0.

Run:  python scripts/08_nn_simulation.py [--reps 3] [--procs 4] [--seeds 2] [--quick] [--collect]
Re-running resumes from outputs/cache/sim_nn/.
"""
from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
import os
import time
import warnings

import numpy as np
import pandas as pd

from ctml.config import CACHE, LOG, TAB, ensure_dirs

warnings.filterwarnings("ignore")
DGPS = ["additive", "hedge", "interact", "size", "wrong", "weak"]   # order fixes the seeds (= experiment 3)
SNRS = [0.005, 0.02]
TTR = [24, 96, 384]
TTE = 60
CDIR = CACHE / "sim_nn"


def one(job):
    dgp, snr, ttr, rep, seeds = job
    import torch
    torch.set_num_threads(1)
    from ctml import ladder as LD
    from ctml.data.synthetic import SimConfig, Simulator
    from ctml.models import neural as NN

    key = f"{dgp}_{snr}_{ttr}_{rep}"
    f = CDIR / f"{key}.json"
    if f.exists():
        try:
            return json.loads(f.read_text())
        except json.JSONDecodeError:            # half-written by a concurrent process: recompute
            pass
    t0 = time.time()
    seed = 10_000 * rep + 100 * DGPS.index(dgp) + TTR.index(ttr) + int(snr * 1000)   # = experiment 3
    sim = Simulator(SimConfig(dgp=dgp, snr=snr, seed=seed))
    X, y, m, t = sim.panel(ttr + TTE)
    tr, te = t < ttr, t >= ttr
    cfg = dict(seeds=seeds, threads=1, lip=(0.1, 0.3))
    preds, info = NN.fit_predict_nn(X[tr], y[tr], t[tr], X[te], sim.s, sim.themes, cfg=cfg)
    post, diag = LD.postprocess(preds, X[te], t[te], sim.s, base="N0 mlp", which=["P-cov"],
                                record_terms_y=y[te])
    preds.update(post)
    preds["NB blend"] = 0.5 * preds["N3 mono"] + 0.5 * preds["N0 mlp"]
    df = pd.DataFrame({"month": t[te], "y": y[te], "m": m[te], **preds})
    ev = LD.evaluate_xs(df, list(preds), truth="m")
    Zte, mono = NN.oriented_inputs(X[te], sim.s)
    audit = {}
    for k in ("N0 mlp", "NS soft", "N3 mono", "N2 nam-mono", "N3L lip-mono", "NP paths+join"):
        ens, mm = info["models"][k]
        a = NN.audit_monotone_nn(ens, Zte[:5000], mm, n_grid=21, n_rows=30)
        audit[k] = dict(worst_step_rel=max(r["worst_step_rel"] for r in a),
                        mean_share_rows_violating=float(np.mean([r["share_rows_violating"] for r in a])),
                        min_grad=min(r["min_grad"] for r in a))
    out = {"dgp": dgp, "snr": snr, "ttr": ttr, "rep": rep, "seconds": time.time() - t0,
           "metrics": ev.to_dict(orient="index"), "best_epochs": info["best_epochs"],
           "timing": info["timing"], "audit": audit,
           "lip": info["models"]["N3L lip-mono"][0].cfg["lip"],
           "diag": {c: float(diag[c].mean()) for c in diag.columns if c != "month"},
           "test_stat": {"P-cov": {"mean_G_minus_D": float((diag["P-cov_G"] - diag["P-cov_D"]).mean()),
                                   "mean_D": float(diag["P-cov_D"].mean())}}}
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(out))
    os.replace(tmp, f)                             # atomic: a parallel --ttr process never reads half a file
    with open(LOG / "simulation_nn.log", "a") as lg:
        print(f"{key:24s} {out['seconds']:6.0f}s  N0 {ev.loc['N0 mlp', 'R2_truth']:+.3f}  "
              f"N3 {ev.loc['N3 mono', 'R2_truth']:+.3f}  NT {ev.loc['NT theme-dir', 'R2_truth']:+.3f}", file=lg)
    return out


def main():
    ensure_dirs()
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--collect", action="store_true", help="only summarise the cached replications")
    ap.add_argument("--ttr", type=int, nargs="*", help="only these training lengths (e.g. to run short cells "
                    "in a second process while the long ones run)")
    a = ap.parse_args()
    CDIR.mkdir(parents=True, exist_ok=True)
    dg, sn, tt, reps = (["hedge"], [0.02], [24], 1) if a.quick else (DGPS, SNRS, a.ttr or TTR, a.reps)
    # longest jobs first, so the pool does not end on one straggler
    # (one initialisation at 384 months, where the estimation variance is smallest, to bound run time)
    jobs = sorted(((d, s_, t_, r, a.seeds if t_ < 384 else 1) for d, s_, t_, r in itertools.product(dg, sn, tt, range(reps))),
                  key=lambda j: -j[2] if not a.ttr else j[2])
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    if not a.collect:
        with mp.get_context("spawn").Pool(a.procs) as pool:
            list(pool.imap_unordered(one, jobs))
    # summarise every cached cell, not just this process's jobs (a parallel --ttr run writes the same tables)
    results = [json.loads(f.read_text()) for f in sorted(CDIR.glob("*.json"))]
    if a.quick:
        results = [r for r in results if (r["dgp"], r["snr"], r["ttr"]) == ("hedge", 0.02, 24)]
    rows, tests = [], []
    for r in results:
        for mdl, met in r["metrics"].items():
            rows.append(dict(dgp=r["dgp"], snr=r["snr"], ttr=r["ttr"], rep=r["rep"], model=mdl, **met))
        tests.append(dict(dgp=r["dgp"], snr=r["snr"], ttr=r["ttr"], rep=r["rep"], lip=r["lip"],
                          **{f"P-cov_{k}": v for k, v in r["test_stat"]["P-cov"].items()},
                          **{k: v for k, v in r["diag"].items() if k.endswith("violated")},
                          **{f"audit_{m}_{k}": v for m, d in r["audit"].items() for k, v in d.items()}))
    sfx = "_quick" if a.quick else ""
    D = pd.DataFrame(rows)
    D.to_csv(TAB / f"sim_nn_results_raw{sfx}.csv", index=False)
    pd.DataFrame(tests).to_csv(TAB / f"sim_nn_tests{sfx}.csv", index=False)
    S = D.groupby(["dgp", "snr", "ttr", "model"])[["R2_truth", "corr_truth", "IC", "SR_ls"]].mean()
    S.to_csv(TAB / f"sim_nn_results_mean{sfx}.csv")
    print(S["R2_truth"].unstack("model").round(3).to_string())


if __name__ == "__main__":
    main()
