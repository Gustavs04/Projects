"""Summaries and figures for experiment 3 (reads outputs/tables/sim_results_raw.csv)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ctml import plotting as P
from ctml.config import FIG, TAB

P.style()
D = pd.read_csv(TAB / "sim_results_raw.csv")
T = pd.read_csv(TAB / "sim_restriction_tests.csv")
DGP_ORDER = [d for d in ["additive", "weak", "hedge", "interact", "size", "wrong"] if d in D.dgp.unique()]
LABEL = {"additive": "additive\n(partial ✓, sort ✓)", "weak": "weak size\n(partial ✓, sort ✓ barely)",
         "hedge": "hedge\n(partial ✗, sort ✓)", "interact": "interaction\n(partial ✗, sort ✓)",
         "size": "weak size, sort flips\n(partial ✓, sort ✗)", "wrong": "theory wrong\n(partial ✗, sort ✗)"}
KEY = ["R6 free", "R5 mono", "R4 additive+mono", "T theme-dir", "P-cov(R6)", "P-mono(R6)", "B blend", "R1 ridge"]

# mean and standard error over replications
G = D.groupby(["dgp", "snr", "ttr", "model"])
S = G[["R2_truth", "corr_truth", "IC", "SR_ls", "R2_zero"]].mean()
SE = G["R2_truth"].std() / np.sqrt(G["R2_truth"].count())
S["R2_truth_se"] = SE
S.to_csv(TAB / "sim_summary.csv")

# difference to R6 within replication (paired), so noise common to all models cancels
base = D[D.model == "R6 free"].set_index(["dgp", "snr", "ttr", "rep"])["R2_truth"]
D["dR2"] = D["R2_truth"].to_numpy() - base.reindex(pd.MultiIndex.from_frame(D[["dgp", "snr", "ttr", "rep"]])).to_numpy()
dG = D.groupby(["dgp", "snr", "ttr", "model"])["dR2"]
dS = pd.DataFrame({"dR2": dG.mean(), "t": dG.mean() / (dG.std() / np.sqrt(dG.count()))})
basec = D[D.model == "R6 free"].set_index(["dgp", "snr", "ttr", "rep"])["corr_truth"]
D["dcorr"] = D["corr_truth"].to_numpy() - basec.reindex(pd.MultiIndex.from_frame(D[["dgp", "snr", "ttr", "rep"]])).to_numpy()
dS["dcorr"] = D.groupby(["dgp", "snr", "ttr", "model"])["dcorr"].mean()
dS.to_csv(TAB / "sim_delta_vs_R6.csv")

for snr in sorted(D.snr.unique()):
    fig, axs = P.plt.subplots(1, len(DGP_ORDER), figsize=(2.6 * len(DGP_ORDER) + 1, 3.6), sharey=True)
    for ax, dgp in zip(np.atleast_1d(axs), DGP_ORDER):
        for k, m in enumerate(KEY):
            try:
                g = S.loc[(dgp, snr)].xs(m, level="model")
            except KeyError:
                continue
            ax.errorbar(g.index, g.R2_truth, yerr=1.96 * g.R2_truth_se, marker="o", ms=4, lw=1.8,
                        color=P.SERIES[k % 8], label=m, capsize=2)
        ax.set_xscale("log")
        ax.set_xticks([24, 96, 384], ["24", "96", "384"])
        ax.set_title(LABEL[dgp], loc="left", fontsize=8.5)
        ax.set_xlabel("training months (×1,000 stocks)")
    np.atleast_1d(axs)[0].set_ylabel("R² against the true conditional mean")
    np.atleast_1d(axs)[-1].legend(loc="lower right", fontsize=7)
    fig.suptitle(f"Monte Carlo, signal R² = {snr:.1%} per stock-month (mean ± 95% CI over replications)",
                 x=0.01, ha="left", fontsize=10)
    P.save(fig, FIG / f"03_sim_r2_truth_snr{snr}.png")

# heatmaps of paired differences to R6 (R2 against the truth, and correlation with it)
models = [m for m in ["R1 ridge", "R1s sign-LS", "R2 CT-comb", "R3 additive", "R4 additive+mono", "R5 mono",
                      "R7c iso+NNLS", "T theme-dir", "X6 xgb-free", "X5 xgb-mono", "P-cov(R6)", "P-spr(R6)",
                      "P-mono(R6)", "B blend"] if m in D.model.unique()]
cols = [(d, s, t) for s in sorted(D.snr.unique()) for d in DGP_ORDER for t in sorted(D.ttr.unique())]
for metric, lab in (("dR2", "R² against the truth"), ("dcorr", "correlation with the truth")):
    H = np.array([[dS[metric].get((d, s, t, m), np.nan) for (d, s, t) in cols] for m in models])
    fig, ax = P.plt.subplots(figsize=(1.2 + 0.34 * len(cols), 0.4 * len(models) + 2.0))
    v = 0.4 if metric == "dR2" else 0.3
    im = ax.imshow(np.clip(H, -v, v), cmap=P.DIVERGING.reversed(), vmin=-v, vmax=v, aspect="auto")
    ax.set_yticks(range(len(models)), models)
    ax.set_xticks(range(len(cols)), [f"{t}" for (d, s, t) in cols], fontsize=6.5)
    nT = len(sorted(D.ttr.unique()))
    for j, (d, s, t) in enumerate(cols):
        if t == sorted(D.ttr.unique())[0]:
            ax.text(j + (nT - 1) / 2, -0.9, f"{d}\n{s:.1%}", fontsize=6.5, ha="center", va="bottom", color=P.INK2)
        if j > 0 and t == sorted(D.ttr.unique())[0]:
            ax.axvline(j - 0.5, color="white", lw=2)
    for i in range(len(models)):
        for j in range(len(cols)):
            if not np.isnan(H[i, j]):
                ax.text(j, i, f"{H[i, j]:+.2f}", ha="center", va="center", fontsize=5.2,
                        color="white" if abs(H[i, j]) > 0.6 * v else P.INK)
    ax.grid(False)
    ax.set_xlabel("training months (×1,000 stocks), grouped by DGP and signal R²")
    ax.set_title(f"Paired difference in {lab} relative to the free model R6 (blue = better than R6; "
                 f"colour clipped at ±{v})", loc="left", fontsize=9.5, pad=30)
    fig.colorbar(im, ax=ax, shrink=0.6)
    P.save(fig, FIG / f"03_sim_delta_heatmap_{metric}.png")

# restriction test: mean of G - D (Corollary 2) by DGP
TT = T.groupby(["dgp"]).agg(**{f"{w}_mean_GmD_x1e4": (f"{w}_mean_G_minus_D", lambda x: 1e4 * x.mean())
                               for w in ("P-cov", "P-spr", "P-mono")},
                            **{f"{w}_share_reps_neg": (f"{w}_mean_G_minus_D", lambda x: (x < 0).mean())
                               for w in ("P-cov", "P-spr", "P-mono")},
                            **{f"{w}_violated": (f"{w}_violated", "mean") for w in ("P-cov", "P-spr", "P-mono")})
TT = TT.reindex(DGP_ORDER)
TT.to_csv(TAB / "sim_restriction_test_summary.csv")
print(TT.round(3).to_string())
print(dS.xs(0.005, level="snr")["dR2"].unstack("model")[models].round(3).to_string())
print(dS.xs(0.02, level="snr")["dR2"].unstack("model")[models].round(3).to_string())
