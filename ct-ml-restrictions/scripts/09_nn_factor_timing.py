"""Experiment 9 - neural networks and the CT restrictions on the 153 JKP factors.

Same panel, target, sample split and refit schedule as experiment 4
(ctml.factor_timing.build_panel): forecast each factor's next-month return, pooled
over factors, as a vol-scaled deviation from its historical average (HA); refit every
January 1975-2024 on an expanding window; the last 20% of training months is the
early-stopping set.

Networks (ctml.models.neural), theory signs as in experiment 4 (own 1- and 12-month
return +, theme 12-month return +, post-publication and post-sample dummies -):
  NN free        N0, unrestricted                       NN mono        N3, partial monotone
  NN add+mono    N2, additive monotone                  NN lip-mono    N3L, Lipschitz monotone
  NN soft        NS, gradient penalty
CT2 two ways:  "+ct2"      post-hoc truncation max(f, 0)  (a projection: Prop. 1)
               "ct2loss"   the floor inside the training loss, prediction = max(net, 0)
               (constrained least squares; not a projection of the free fit)

Run:  python scripts/09_nn_factor_timing.py [--procs 4] [--seeds 3]
Per-year forecasts are cached in outputs/cache/factor_nn[_ew]_s<seeds>/.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import time
import warnings

import numpy as np
import pandas as pd

from ctml import evaluation as E
from ctml import factor_timing as FT
from ctml import plotting as P
from ctml.config import CACHE, FIG, TAB, ensure_dirs

warnings.filterwarnings("ignore")
OOS_START, OOS_END = "1975-01-31", "2024-12-31"
NETS = {"NN free": ("N0 mlp", False), "NN mono": ("N3 mono", False), "NN add+mono": ("N2 nam-mono", False),
        "NN lip-mono": ("N3L lip-mono", False), "NN soft": ("NS soft", False),
        "NN free ct2loss": ("N0 mlp", True), "NN mono ct2loss": ("N3 mono", True)}
_G = {}


def _init(weighting):
    long, names, s_vec, _ = FT.build_panel(weighting)
    long["d"] = (long["y"] - long["ha_t"]) / long["sig"]
    _G.update(long=long, names=names, s=s_vec)


def one_year(args):
    yr, seeds, cdir = args
    import torch
    torch.set_num_threads(1)
    from ctml.models import neural as NN
    f = cdir / f"{yr}.parquet"
    if f.exists():
        return pd.read_parquet(f)
    t0 = time.time()
    long, names, s = _G["long"], _G["names"], _G["s"]
    cut = pd.Timestamp(f"{yr}-01-01")
    tr = long[long.tdate < cut].dropna(subset=["d"])
    te = long[(long.tdate.dt.year == yr) & (long.tdate >= OOS_START) & (long.tdate <= OOS_END)]
    Xtr, Xte = tr[names].to_numpy(np.float64), te[names].to_numpy(np.float64)
    mu, sd = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0) + 1e-12             # = experiment 4
    orient = np.where(s != 0, s, 1)
    Ztr = (np.nan_to_num((Xtr - mu) / sd) * orient).astype(np.float32)
    Zte = (np.nan_to_num((Xte - mu) / sd) * orient).astype(np.float32)
    mono = s != 0
    ttr = tr.tdate.dt.year.to_numpy() * 12 + tr.tdate.dt.month.to_numpy()
    floor_tr = (-tr["ha_t"] / tr["sig"]).to_numpy()                       # CT2 in d units
    floor_te = (-te["ha_t"] / te["sig"]).to_numpy()
    out = te[["date", "factor"]].copy()
    cfg = dict(seeds=seeds, threads=1, lip=(0.01, 0.03, 0.1), batch=4096)
    for name, (key, ct2loss) in NETS.items():
        ens = NN.NetEnsemble(key, cfg).fit(Ztr, tr["d"].to_numpy(), ttr, mono, floor=floor_tr if ct2loss else None)
        out[name] = ens.predict(Zte, floor=floor_te if ct2loss else None)
        out[name + "_epochs"] = float(np.mean(ens.info["best_epochs"]))
    out.to_parquet(f, index=False)
    print(f"  {yr}: train {len(tr):,} test {len(te):,} ({time.time() - t0:.0f}s)", flush=True)
    return out


def port(df, mname):
    w = df[mname] / df["sig"] ** 2
    return (w * df["y"]).groupby(df["tdate"]).sum() / w.abs().groupby(df["tdate"]).sum()


def main():
    ensure_dirs()
    P.style()
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--weighting", default="vw_cap", choices=["vw_cap", "ew", "vw"])
    a = ap.parse_args()
    sfx = "" if a.weighting == "vw_cap" else f"_{a.weighting}"      # as experiment 4
    cdir = CACHE / f"factor_nn{sfx}_s{a.seeds}"                       # cache keyed by weighting and seeds
    cdir.mkdir(parents=True, exist_ok=True)
    years = list(range(int(OOS_START[:4]), int(OOS_END[:4]) + 1))
    with mp.get_context("fork").Pool(a.procs, initializer=_init, initargs=(a.weighting,)) as pool:
        parts = pool.map(one_year, [(y, a.seeds, cdir) for y in years[::-1]], chunksize=1)
    NNP = pd.concat(parts)
    oos = pd.read_parquet(CACHE / f"factor_oos{sfx}.parquet")            # experiment 4's forecasts
    oos = oos.merge(NNP, on=["date", "factor"], how="left", validate="1:1")
    assert oos[list(NETS)].notna().all().all(), "missing network forecasts"
    for k in NETS:
        oos[k] = oos["ha_t"] + oos["sig"] * oos[k]                       # back to return units
        if k.endswith("ct2loss"):              # max(net, -ha/sig) in d units is 0 up to rounding here
            oos[k] = np.maximum(oos[k], 0.0)
        else:
            oos[k + " +ct2"] = np.maximum(oos[k], 0.0)
    nn_models = [k for k in NETS] + [k + " +ct2" for k in NETS if not k.endswith("ct2loss")]
    ref = ["zero", "TS-CT ct1+ct2", "OLS", "OLS +ct2", "sign-LS", "LGB free", "LGB free +ct2", "LGB mono",
           "LGB mono +ct2", "LGB add+mono", "XGB free", "XGB mono"]
    models = ref + nn_models
    EV = pd.concat([FT.evaluate_forecasts(d, models, lab) for lab, d in FT.subsamples(oos)])
    EV.to_csv(TAB / f"factor_nn_forecasts{sfx}.csv", index=False)
    pairs = [(k, k + " +ct2") for k in NETS if not k.endswith("ct2loss")]
    pairs += [("NN free +ct2", "NN free ct2loss"), ("NN mono +ct2", "NN mono ct2loss"),
              ("NN free", "NN mono"), ("NN free", "NN add+mono"), ("NN free", "NN lip-mono"), ("NN free", "NN soft"),
              ("LGB free", "NN free"), ("LGB mono", "NN mono")]
    DM = FT.dm_ct2(oos, pairs)
    DM.to_csv(TAB / f"factor_nn_dm_tests{sfx}.csv", index=False)
    PR = pd.DataFrame({m: port(oos, m) for m in ["HA", "LGB free +ct2", "LGB mono +ct2", "NN free", "NN free +ct2",
                                                  "NN mono +ct2", "NN add+mono +ct2", "NN free ct2loss",
                                                  "NN mono ct2loss"]})
    PS = []
    for c in PR:
        dsr, t = E.sharpe_diff(PR[c].to_numpy(), PR["HA"].to_numpy()) if c != "HA" else (np.nan, np.nan)
        PS.append(dict(portfolio=c, SR=E.sharpe(PR[c]), dSR_vs_HA=dsr, t=t))
    PS = pd.DataFrame(PS)
    PS.to_csv(TAB / f"factor_nn_portfolios{sfx}.csv", index=False)
    ep = NNP[[c for c in NNP if c.endswith("_epochs")]].mean()
    ep.to_csv(TAB / f"factor_nn_epochs{sfx}.csv")
    with pd.option_context("display.width", 220):
        print(EV[EV["sample"] == "1975-2024"].set_index("model").round(4).to_string())
        print(DM.pivot_table(index=["model", "restricted"], columns="sample", values="DM_t").round(2).to_string())
        print(PS.round(3).to_string(index=False))

    ev = EV[EV["sample"] == "1975-2024"].set_index("model")
    show = ["TS-CT ct1+ct2", "OLS", "OLS +ct2", "LGB free", "LGB free +ct2", "LGB mono +ct2", "NN free", "NN free +ct2",
            "NN free ct2loss", "NN mono", "NN mono +ct2", "NN mono ct2loss", "NN add+mono +ct2", "NN lip-mono +ct2",
            "NN soft +ct2", "zero"]
    fig, ax = P.plt.subplots(figsize=(7.5, 5.4))
    vals = ev.loc[show, "R2_oos"] * 100
    cols = [P.SERIES[1] if m.startswith("NN") else P.SERIES[0] for m in show]
    ax.barh(range(len(show))[::-1], vals, color=cols, height=0.6)
    ax.set_yticks(range(len(show))[::-1], show)
    ax.axvline(0, color=P.INK2, lw=0.8)
    ax.set_xlabel("pooled out-of-sample R² vs each factor's historical average (%)")
    ax.set_title("Neural networks (orange) vs trees and linear models (blue), 153 JKP factors, 1975-2024",
                 loc="left", fontsize=9.5)
    for i, v in enumerate(vals):
        ax.text(v + (0.02 if v >= 0 else -0.02), len(show) - 1 - i, f"{v:.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=7, color=P.INK2)
    P.save(fig, FIG / f"09_factor_nn_r2{sfx}.png")


if __name__ == "__main__":
    main()
