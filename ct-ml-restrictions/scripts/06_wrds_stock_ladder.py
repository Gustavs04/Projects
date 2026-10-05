"""Experiment 6 - the restriction ladder on the JKP stock-level panel (WRDS).

This is the main empirical exercise of the paper. It needs WRDS access, so it was
*not* run in the environment that produced the other outputs; it was verified end
to end on a synthetic panel in the exact contrib.global_factor schema
(`smoke`). Run it on Colab or locally:

  pip install -e ".[wrds]"                 # from the ct-ml-restrictions folder
  python scripts/06_wrds_stock_ladder.py pull --wrds-user YOUR_USER
  python scripts/06_wrds_stock_ladder.py prep
  python scripts/06_wrds_stock_ladder.py run --mode fast --signs jkp
  python scripts/06_wrds_stock_ladder.py evaluate --tag fast_jkp
  python scripts/06_wrds_stock_ladder.py diagnose --mode fast --signs jkp
  python scripts/06_wrds_stock_ladder.py run --mode fast --signs insample   # robustness
  python scripts/06_wrds_stock_ladder.py run --mode fast --signs pubdate    # robustness
  # only when every design choice is frozen:
  python scripts/06_wrds_stock_ladder.py final --mode fast --signs jkp --unlock-holdout

  python scripts/06_wrds_stock_ladder.py smoke   # synthetic end-to-end test, ~5 min

Samples (as in the project notebook): training = start of data .. 1989, validation
(all development) = target months 1990-2010, holdout = 2011 onwards (locked).
Data live in data/wrds/ (override with CTML_WRDS_DIR=/path); results in
outputs/wrds/<tag>/.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from ctml import evaluation as E
from ctml import ladder as LD
from ctml.config import OUT, WRDS_DIR
from ctml.data import wrds_jkp as W
from ctml.models import trees as TR

warnings.filterwarnings("ignore")
DATA = Path(os.environ.get("CTML_WRDS_DIR", WRDS_DIR))
VALID_START, HOLDOUT_START = "1990-01-31", "2011-01-31"

NJ = int(os.environ.get("CTML_NJOBS", "-1"))
GEERTSEMA = dict(n_estimators=1000, learning_rate=0.01, num_leaves=255, min_child_samples=2000,
                 verbose=-1, n_jobs=NJ, deterministic=True, force_row_wise=True, random_state=0)
XGB_G = dict(n_estimators=1000, learning_rate=0.01, max_depth=8, min_child_weight=2000, n_jobs=NJ,
             random_state=0, tree_method="hist", max_bin=255)
MODES = {
    # Geertsema's specification: annual refits, 1000 trees x 0.01, no early stopping
    "full": dict(refit=12, early_stopping=None, lgb=GEERTSEMA, xgb=XGB_G),
    # same capacity (trees x learning rate = 10), refit every 5 years
    "fast": dict(refit=60, early_stopping=None,
                 lgb=dict(GEERTSEMA, n_estimators=300, learning_rate=1 / 30),
                 xgb=dict(XGB_G, n_estimators=300, learning_rate=1 / 30)),
    # statistically regularised benchmark: early stopping on the last 20% of training months
    "es": dict(refit=60, early_stopping=50,
               lgb=dict(GEERTSEMA, n_estimators=2000, learning_rate=0.02),
               xgb=dict(XGB_G, n_estimators=2000, learning_rate=0.02)),
    # pipeline test on the synthetic panel
    "smoke": dict(refit=60, early_stopping=None,
                  lgb=dict(GEERTSEMA, n_estimators=60, learning_rate=1 / 6, num_leaves=31, min_child_samples=300),
                  xgb=dict(XGB_G, n_estimators=60, learning_rate=1 / 6, max_depth=4, min_child_weight=300)),
}
RUNGS = ["R1 ridge", "R1s sign-LS", "R2 CT-comb", "R3 additive", "R4 additive+mono", "R5 mono", "R5c mono-controls",
         "R6 free", "R7a iso+EW", "R7b iso+ridge", "R7c iso+NNLS", "T theme-dir", "X5 xgb-mono", "X6 xgb-free"]
# neural-network rungs (src/ctml/models/neural.py; need PyTorch, use a GPU when there is one).
# Not in the default list: pass rungs=NN_RUNGS (or a subset) to run them.
NN_RUNGS = ["N0 mlp", "N1 nam", "N2 nam-mono", "N3 mono", "N3L lip-mono", "NT theme-dir", "NP paths+join", "NS soft"]
NN_CFG = dict(seeds=3, batch=10_000)          # Gu-Kelly-Xiu use batches of 10,000 and average seeds


def outdir(tag):
    d = OUT / "wrds" / tag
    d.mkdir(parents=True, exist_ok=True)
    return d


# ------------------------------------------------------------------------ run


def run(mode="fast", signs="jkp", rungs=None, which="dev", start=VALID_START, impute="none",
        mono_method="basic", projections=("P-cov", "P-spr", "P-mono", "B blend"), tag=None, nn_cfg=None):
    """Expanding-window ladder over the validation (or holdout) period with
    per-refit checkpoints, so an interrupted run resumes. Rungs named in NN_RUNGS
    are fitted by ctml.models.neural (same training window, same signs); the free
    network N0 gets the same projections as R6 (columns P-cov(N0), ...) and the
    blend NB = 0.5 N3 + 0.5 N0."""
    cfg = MODES[mode]
    rungs = rungs or RUNGS
    nn_rungs = [r for r in rungs if r in NN_RUNGS]
    tree_rungs = [r for r in rungs if r not in NN_RUNGS]
    # runs with networks get their own tag, so a tree-only run's checkpoints are never reused
    tag = tag or f"{mode}_{signs}" + ("_nn" if nn_rungs else "") + ("" if which == "dev" else "_final")
    od = outdir(tag)
    meta, X, y, tm, chars = W.load(which, DATA)
    S = W.sign_table(X, y, tm, chars, VALID_START)
    S.to_csv(od / "signs.csv")
    themes = S["theme"].to_numpy()
    st = np.datetime64(pd.Timestamp(start))
    months = np.unique(tm[tm >= st])
    anchors = months[::cfg["refit"]]
    print(f"[run {tag}] {len(chars)} characteristics, {len(anchors)} refits, rungs: {', '.join(rungs)}")
    outs, diags = [], []
    for i, a in enumerate(anchors):
        fp = od / f"ckpt_{pd.Timestamp(a):%Y%m}.parquet"
        fd = od / f"ckpt_{pd.Timestamp(a):%Y%m}_diag.parquet"
        if fp.exists():
            ck = pd.read_parquet(fp)
            missing = [r for r in rungs if r not in ck.columns]
            if not missing:
                outs.append(ck)
                if fd.exists():
                    diags.append(pd.read_parquet(fd))
                print(f"  {pd.Timestamp(a):%Y-%m} loaded from checkpoint")
                continue
            print(f"  {pd.Timestamp(a):%Y-%m} checkpoint lacks {missing}: refitting this anchor")
        k = int(np.searchsorted(tm, a, "left"))
        k2 = len(tm) if i + 1 == len(anchors) else int(np.searchsorted(tm, anchors[i + 1], "left"))
        s = W.sign_vector(S, signs, pd.Timestamp(a))
        s_partial = s * (S["controls"].fillna(0).to_numpy() == 2)   # partial signs only where evidence was partial
        t0 = time.time()
        ttr = tm[:k].astype("datetime64[M]").astype(int)
        preds, info = {}, {"timing": {}}
        if tree_rungs:
            preds, info = LD.fit_predict(X[:k], y[:k], ttr, X[k:k2], s, themes, tree_rungs, cfg["lgb"], cfg["xgb"],
                                         early_stopping=cfg["early_stopping"], mono_method=mono_method, impute=impute,
                                         s_partial=s_partial)
        if nn_rungs:
            from ctml.models import neural as NN
            pn, inn = NN.fit_predict_nn(X[:k], y[:k], ttr, X[k:k2], s, themes, nn_rungs, cfg=dict(NN_CFG, **(nn_cfg or {})))
            preds.update(pn)
            info["timing"].update(inn["timing"])
            info["nn_best_epochs"] = inn["best_epochs"]
            if "N0 mlp" in pn and "N3 mono" in pn:
                preds["NB blend"] = 0.5 * pn["N3 mono"] + 0.5 * pn["N0 mlp"]
        tte = tm[k:k2].astype("datetime64[M]").astype(int)
        diag = None
        for base in ("R6 free", "N0 mlp"):
            if base not in preds or not projections:
                continue
            which_ = [w for w in projections if base == "R6 free" or w != "B blend"]
            if not which_:
                continue
            post, dg = LD.postprocess(preds, X[k:k2], tte, s, base=base, which=which_, record_terms_y=y[k:k2])
            preds.update(post)
            if base != "R6 free":       # P-cov_G -> P-cov(N0)_G, ...
                dg = dg.rename(columns=lambda c: c if c == "month" else c.replace("_", f"({base.split()[0]})_", 1))
            diag = dg if diag is None else diag.merge(dg, on="month")
        if diag is not None:
            diag["anchor"] = pd.Timestamp(a)
            diag.to_parquet(fd, index=False)
            diags.append(diag)
        out = meta.iloc[k:k2].reset_index(drop=True).copy()
        for r, v in preds.items():
            out[r] = np.asarray(v, np.float32)
        out.to_parquet(fp, index=False)
        outs.append(out)
        json.dump({kk: vv for kk, vv in info.items() if kk != "models"}, open(od / f"info_{pd.Timestamp(a):%Y%m}.json", "w"),
                  default=float, indent=1)
        print(f"  {pd.Timestamp(a):%Y-%m}  train {k:>9,}  test {k2 - k:>8,}  ({time.time() - t0:.0f}s)  "
              + " ".join(f"{r.split()[0]}:{t:.0f}s" for r, t in info["timing"].items()))
    P = pd.concat(outs, ignore_index=True)
    P.to_parquet(od / "preds.parquet", index=False)
    if diags:
        pd.concat(diags, ignore_index=True).to_parquet(od / "postprocess_diag.parquet", index=False)
    return tag


def final(mode="fast", signs="jkp", rungs=None, impute="none", mono_method="basic", tag=None):
    """Open the locked holdout (2011-): append a stamp to outputs/wrds/HOLDOUT_OPENED.txt,
    then run and evaluate on the full panel from HOLDOUT_START. Use only once every design
    choice is frozen; the stamp is the audit trail."""
    rungs = rungs or RUNGS
    nn = any(r in NN_RUNGS for r in rungs)
    stamp = OUT / "wrds" / "HOLDOUT_OPENED.txt"
    stamp.parent.mkdir(parents=True, exist_ok=True)
    with open(stamp, "a") as fh:
        fh.write(f"opened {pd.Timestamp.now():%Y-%m-%d %H:%M} mode={mode} signs={signs} rungs={len(rungs)}\n")
    tag = (tag or f"{mode}_{signs}" + ("_nn" if nn else "")) + "_final"
    run(mode, signs, rungs, which="all", start=HOLDOUT_START, impute=impute, mono_method=mono_method, tag=tag)
    evaluate(tag, base="N0 mlp" if (nn and "R6 free" not in rungs) else "R6 free")
    return tag


# ------------------------------------------------------------------- evaluate


def _ls(P, m, ret="ret_exc_lead1m", min_n=50):
    rows = []
    prev = None
    for eom, g in P.groupby("eom", sort=True):
        g = g.dropna(subset=[m, ret])
        n = len(g)
        if n < min_n:
            continue
        k = max(1, n // 10)
        o = g.sort_values(m, kind="mergesort")
        lo, hi = o.iloc[:k], o.iloc[-k:]
        ew = hi[ret].mean() - lo[ret].mean()
        vw = np.average(hi[ret], weights=hi.me.fillna(0) + 1e-9) - np.average(lo[ret], weights=lo.me.fillna(0) + 1e-9)
        ic = g[m].rank().corr(g[ret].rank())
        L, S = set(hi.permno), set(lo.permno)
        to = np.nan if prev is None else 0.5 * ((1 - len(L & prev[0]) / len(L)) + (1 - len(S & prev[1]) / len(S)))
        prev = (L, S)
        yd = g.y - g.y.mean()
        fd = g[m] - g[m].mean()
        rows.append((eom, ic, ew, vw, to, float((yd - fd).pow(2).sum()), float(yd.pow(2).sum()), n))
    return pd.DataFrame(rows, columns=["eom", "ic", "ls_ew", "ls_vw", "turnover", "sse", "sst", "n"]).set_index("eom")


def evaluate(tag, base="R6 free", costs_bp=(10, 20)):
    od = outdir(tag)
    P = pd.read_parquet(od / "preds.parquet")
    models = [c for c in P.columns if c not in W.META_COLS]
    M = {m: _ls(P, m) for m in models}
    b = M.get(base)
    rows = []
    for m, d in M.items():
        r = {"model": m, "R2_xs": 1 - d.sse.sum() / d.sst.sum(), "IC": d.ic.mean(), "IC_t": E.nw_t(d.ic),
             "SR_ew": E.sharpe(d.ls_ew), "SR_vw": E.sharpe(d.ls_vw), "turnover": d.turnover.mean(),
             # fundamental-law benchmark for a forecast-weighted portfolio with N independent
             # bets (THEORY.md eq. 8.1): SR ~ IC sqrt(N); the realised decile Sharpe sits far below
             "FL_SR_bound": float(np.sqrt(12) * d.ic.mean() * np.sqrt(d.n.mean()))}
        for c in costs_bp:
            r[f"SR_ew_net{c}bp"] = E.sharpe(d.ls_ew - 2 * 2 * c / 1e4 * d.turnover.fillna(0))
        if b is not None and m != base:
            j = d.join(b, rsuffix="_b", how="inner")
            r["dIC"], r["dIC_t"] = (j.ic - j.ic_b).mean(), E.nw_t(j.ic - j.ic_b)
            r["DM_t"] = E.nw_t(j.sse / j.n - j.sse_b / j.n_b)
            r["dSR_ew"], r["dSR_ew_t"] = E.sharpe_diff(j.ls_ew.to_numpy(), j.ls_ew_b.to_numpy())
        rows.append(r)
    T = pd.DataFrame(rows).set_index("model")
    T.to_csv(od / "ladder.csv")
    # sub-periods and size groups
    per = []
    for m, d in M.items():
        for lab, sl in (("1990-2000", slice("1990", "2000")), ("2001-2010", slice("2001", "2010")),
                        ("2011-", slice("2011", None))):
            dd = d.loc[sl]
            if len(dd) > 12:
                per.append(dict(model=m, period=lab, IC=dd.ic.mean(), SR_ew=E.sharpe(dd.ls_ew)))
    pd.DataFrame(per).to_csv(od / "by_period.csv", index=False)
    sz = []
    for g_, G in P.groupby("size_grp"):
        for m in models:
            d = _ls(G, m, min_n=30)
            if len(d) >= 24:
                sz.append(dict(size_grp=g_, model=m, IC=d.ic.mean(), SR_ew=E.sharpe(d.ls_ew), avg_n=d.n.mean()))
    pd.DataFrame(sz).to_csv(od / "by_size.csv", index=False)
    # the restriction test (Corollary 2): E[G - D] >= 0 if the published sorts are right
    dp = od / "postprocess_diag.parquet"
    if dp.exists():
        D = pd.read_parquet(dp)
        tests = []
        for w in sorted({c[:-2] for c in D.columns if c.endswith("_G")}):
            if f"{w}_D" in D:
                x = (D[f"{w}_G"] - D[f"{w}_D"]).to_numpy()
                tests.append(dict(projection=w, months=len(x), mean_violated=D[f"{w}_violated"].mean(),
                                  mean_dist2_rel=D[f"{w}_dist2_rel"].mean(), mean_G_minus_D=x.mean(),
                                  t=E.nw_t(x), share_months_binding=(D[f"{w}_violated"] > 0).mean()))
        pd.DataFrame(tests).to_csv(od / "restriction_tests.csv", index=False)
        print(pd.DataFrame(tests).round(5).to_string(index=False))
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(T.round(4).to_string())
    return T


# ------------------------------------------------------------------- diagnose


def diagnose(mode="fast", signs="jkp", impute="none", mono_method="basic", tag=None, n_base=50):
    """Fit the tree rungs once on pre-validation data: exact monotonicity audit and
    how much of the free model's fitted variation goes against the signs."""
    import lightgbm as lgb
    cfg = MODES[mode]
    tag = tag or f"{mode}_{signs}"
    od = outdir(tag)
    meta, X, y, tm, chars = W.load("dev", DATA)
    S = W.sign_table(X, y, tm, chars, VALID_START)
    s = W.sign_vector(S, signs, pd.Timestamp(VALID_START))
    k = int(np.searchsorted(tm, np.datetime64(pd.Timestamp(VALID_START))))
    rng = np.random.default_rng(0)
    base = X[rng.choice(k, n_base, replace=False)].astype(np.float64)
    rows = {}
    for r, kind in (("R4 additive+mono", "additive_mono"), ("R5 mono", "mono"), ("R6 free", "free")):
        t0 = time.time()
        mdl = lgb.LGBMRegressor(**TR.lgbm_params(kind, s, cfg["lgb"], mono_method)).fit(X[:k], y[:k])
        a = TR.audit_monotone(mdl, base, s)
        rows[r] = a["share"]
        print(f"  {r:18s} fitted in {time.time() - t0:.0f}s; worst wrong-way step {np.nanmax(a['worst']):.2e}; "
              f"mean share against sign {np.nanmean(a['share']):.3f}")
    V = pd.DataFrame(rows, index=chars)
    V["theme"], V["sign"] = S["theme"].to_numpy(), s
    V.to_csv(od / "diag_violation_share.csv")
    print(V.groupby("theme")["R6 free"].mean().round(3).to_string())


# -------------------------------------------------------------------- smoke


def smoke():
    global DATA
    DATA = OUT / "wrds_smoke_data"
    for f in [*DATA.glob("*.parquet"), *outdir("smoke").glob("*")]:   # fresh data and no stale checkpoints
        f.unlink()
    W.synthetic_raw(DATA)
    W.prep(HOLDOUT_START, DATA)
    try:                                    # the neural rungs need PyTorch
        import torch  # noqa: F401
        rungs, nn_cfg = RUNGS + NN_RUNGS, dict(seeds=1, max_epochs=4, patience=2, lip=0.3)
    except ImportError:
        rungs, nn_cfg = RUNGS, None
    tag = run("smoke", "jkp", rungs=rungs, tag="smoke", nn_cfg=nn_cfg)
    evaluate(tag)
    diagnose("smoke", "jkp", tag="smoke")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["pull", "prep", "run", "evaluate", "diagnose", "final", "smoke"])
    ap.add_argument("--wrds-user")
    ap.add_argument("--mode", default="fast", choices=list(MODES))
    ap.add_argument("--signs", default="jkp", choices=["jkp", "insample", "pubdate", "reliable"])
    ap.add_argument("--impute", default="none", choices=["none", "all", "constrained"])
    ap.add_argument("--mono-method", default="basic", choices=["basic", "intermediate", "advanced"])
    ap.add_argument("--rungs", nargs="*")
    ap.add_argument("--nn", action="store_true", help="also fit the neural-network rungs (needs PyTorch)")
    ap.add_argument("--base", default="R6 free", help="evaluate: the model every other is tested against")
    ap.add_argument("--tag")
    ap.add_argument("--start-year", type=int, default=1926)
    ap.add_argument("--unlock-holdout", action="store_true")
    a = ap.parse_args()
    if a.stage == "pull":
        W.pull(a.wrds_user, start_year=a.start_year, out=DATA)
    elif a.stage == "prep":
        W.prep(HOLDOUT_START, DATA)
    elif a.stage == "run":
        run(a.mode, a.signs, (a.rungs or RUNGS) + (NN_RUNGS if a.nn else []), impute=a.impute,
            mono_method=a.mono_method, tag=a.tag)
    elif a.stage == "evaluate":
        evaluate(a.tag or f"{a.mode}_{a.signs}" + ("_nn" if a.nn else ""), base=a.base)
    elif a.stage == "diagnose":
        diagnose(a.mode, a.signs, a.impute, a.mono_method, a.tag)
    elif a.stage == "final":
        if not a.unlock_holdout:
            raise SystemExit("HOLDOUT IS LOCKED. Re-run with --unlock-holdout once every design choice is frozen.")
        final(a.mode, a.signs, (a.rungs or RUNGS) + (NN_RUNGS if a.nn else []), a.impute, a.mono_method, a.tag)
    elif a.stage == "smoke":
        smoke()
