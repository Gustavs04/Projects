"""Summaries and figures for experiment 8 (neural Monte Carlo), side by side with the
tree rungs of experiment 3 on the same panels (identical seeds, replications 0..reps-1).

Outputs: tables sim_nn_delta_vs_N0.csv, sim_nn_vs_tree.csv, sim_nn_sign_agreement.csv,
sim_nn_audit_summary.csv, sim_nn_restriction_test_summary.csv; figures
08_nn_delta_heatmap.png, 08_nn_vs_tree_heatmap.png.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ctml import plotting as P
from ctml.config import FIG, TAB

P.style()
N = pd.read_csv(TAB / "sim_nn_results_raw.csv")
Tr = pd.read_csv(TAB / "sim_results_raw.csv")
Tr = Tr.merge(N[["dgp", "snr", "ttr", "rep"]].drop_duplicates(), on=["dgp", "snr", "ttr", "rep"])  # same panels
D = pd.concat([N, Tr], ignore_index=True)
TESTS = pd.read_csv(TAB / "sim_nn_tests.csv")
DGP_ORDER = [d for d in ["additive", "weak", "hedge", "interact", "size", "wrong"] if d in N.dgp.unique()]
KEYS = ["dgp", "snr", "ttr", "rep"]


def paired(df, base, metric="R2_truth"):
    b = df[df.model == base].set_index(KEYS)[metric]
    d = df[metric].to_numpy() - b.reindex(pd.MultiIndex.from_frame(df[KEYS])).to_numpy()
    g = df.assign(d=d).groupby(["dgp", "snr", "ttr", "model"])["d"]
    return pd.DataFrame({"d": g.mean(), "t": g.mean() / (g.std() / np.sqrt(g.count())), "n": g.count()})


dN = paired(N, "N0 mlp")
dN.to_csv(TAB / "sim_nn_delta_vs_N0.csv")

# network minus its tree analogue, same panel
PAIRS = [("N0 mlp", "R6 free"), ("N1 nam", "R3 additive"), ("N2 nam-mono", "R4 additive+mono"),
         ("N3 mono", "R5 mono"), ("N3L lip-mono", "R5 mono"), ("NP paths+join", "R5 mono"),
         ("NT theme-dir", "T theme-dir"), ("NB blend", "B blend"), ("P-cov(N0)", "P-cov(R6)"),
         ("N0 mlp", "R1 ridge")]
W = D.pivot_table(index=KEYS, columns="model", values="R2_truth")
rows = []
for a, b in PAIRS:
    if a in W and b in W:
        diff = (W[a] - W[b]).dropna().groupby(level=["dgp", "snr", "ttr"])
        for k, v in diff:
            rows.append(dict(zip(["dgp", "snr", "ttr"], k), pair=f"{a} − {b}", d=v.mean(), n=v.count(),
                             t=v.mean() / (v.std() / np.sqrt(v.count())) if v.count() > 1 else np.nan))
VT = pd.DataFrame(rows)
VT.to_csv(TAB / "sim_nn_vs_tree.csv", index=False)

# does the network ladder reproduce the tree ladder? sign of (restricted − free) per cell
SA = []
for (rn, fn), (rt, ft) in [(("N3 mono", "N0 mlp"), ("R5 mono", "R6 free")),
                           (("N2 nam-mono", "N0 mlp"), ("R4 additive+mono", "R6 free")),
                           (("NT theme-dir", "N0 mlp"), ("T theme-dir", "R6 free")),
                           (("NB blend", "N0 mlp"), ("B blend", "R6 free")),
                           (("P-cov(N0)", "N0 mlp"), ("P-cov(R6)", "R6 free"))]:
    a = (W[rn] - W[fn]).groupby(level=["dgp", "snr", "ttr"]).mean()
    b = (W[rt] - W[ft]).groupby(level=["dgp", "snr", "ttr"]).mean()
    ok = (np.abs(a) > 0.005) & (np.abs(b) > 0.005)
    SA.append(dict(network=f"{rn} − {fn}", tree=f"{rt} − {ft}", cells=int(ok.sum()),
                   same_sign=float((np.sign(a[ok]) == np.sign(b[ok])).mean()) if ok.any() else np.nan,
                   corr=float(a.corr(b))))
SA = pd.DataFrame(SA)
SA.to_csv(TAB / "sim_nn_sign_agreement.csv", index=False)

# monotonicity audit and restriction test
AU = TESTS.groupby("dgp")[[c for c in TESTS if c.startswith("audit_")]].mean().reindex(DGP_ORDER)
AU.to_csv(TAB / "sim_nn_audit_summary.csv")
RT = TESTS.groupby("dgp").agg(PcovN0_mean_GmD_x1e4=("P-cov_mean_G_minus_D", lambda x: 1e4 * x.mean()),
                              share_reps_neg=("P-cov_mean_G_minus_D", lambda x: (x < 0).mean()),
                              violated=("P-cov_violated", "mean"),
                              lip_median=("lip", "median")).reindex(DGP_ORDER)
RT.to_csv(TAB / "sim_nn_restriction_test_summary.csv")


def heat(rows_, H_of, title, path, v=0.4):
    snrs = sorted(N.snr.unique())
    TT_ = sorted(N.ttr.unique())
    fig, axs = P.plt.subplots(len(snrs), 1, figsize=(11, 0.36 * len(rows_) * len(snrs) + 2.4),
                            gridspec_kw=dict(hspace=0.32))
    for ax, s in zip(np.atleast_1d(axs), snrs):
        cols = [(d, s, tt) for d in DGP_ORDER for tt in TT_]
        H = np.array([[H_of(r, c) for c in cols] for r in rows_])
        im = ax.imshow(np.clip(H, -v, v), cmap=P.DIVERGING.reversed(), vmin=-v, vmax=v, aspect="auto")
        ax.set_yticks(range(len(rows_)), rows_, fontsize=8)
        ax.set_xticks(range(len(cols)), [f"{tt}" for (_, _, tt) in cols], fontsize=7)
        for j, (d, _, tt) in enumerate(cols):
            if tt == TT_[0]:
                ax.text(j + (len(TT_) - 1) / 2, -0.8, d, fontsize=8, ha="center", va="bottom", color=P.INK)
                if j > 0:
                    ax.axvline(j - 0.5, color="white", lw=2.5)
        for i in range(len(rows_)):
            for j in range(len(cols)):
                if not np.isnan(H[i, j]):
                    ax.text(j, i, f"{H[i, j]:+.2f}", ha="center", va="center", fontsize=6.3,
                            color="white" if abs(H[i, j]) > 0.6 * v else P.INK)
        ax.grid(False)
        ax.set_title(f"signal R² {s:.1%}", loc="left", fontsize=9.5, pad=26)
    np.atleast_1d(axs)[-1].set_xlabel("training months (×1,000 stocks)")
    fig.suptitle(title, x=0.01, ha="left", fontsize=10)
    fig.colorbar(im, ax=axs, shrink=0.5, pad=0.01)
    P.save(fig, path)


rows_nn = [m for m in ["N1 nam", "N2 nam-mono", "N3 mono", "N3L lip-mono", "NP paths+join", "NT theme-dir",
                       "NS soft", "NB blend", "P-cov(N0)"] if m in N.model.unique()]
heat(rows_nn, lambda r, c: dN["d"].get((c[0], c[1], c[2], r), np.nan),
     "Networks: paired difference in R² against the truth vs the free network N0 (blue = better; clipped at ±0.4)",
     FIG / "08_nn_delta_heatmap.png")
pairs_lab = [f"{a} − {b}" for a, b in PAIRS if f"{a} − {b}" in set(VT.pair)]
VTi = VT.set_index(["pair", "dgp", "snr", "ttr"])["d"]
heat(pairs_lab, lambda r, c: VTi.get((r, c[0], c[1], c[2]), np.nan),
     "Network minus its tree analogue on the same panels: difference in R² against the truth (blue = network better)",
     FIG / "08_nn_vs_tree_heatmap.png")

with pd.option_context("display.width", 220):
    for s in sorted(N.snr.unique()):
        print(f"\n== d R2_truth vs N0, snr {s}")
        print(dN.xs(s, level="snr")["d"].unstack("model")[rows_nn].round(3).to_string())
    print("\n== network minus tree analogue (mean over cells)")
    print(VT.groupby("pair")["d"].describe()[["mean", "min", "max"]].round(3).to_string())
    print("\n== sign agreement of the ladders\n", SA.round(3).to_string(index=False))
    print("\n== audit\n", AU.round(4).T.to_string())
    print("\n== P-cov(N0) restriction test\n", RT.round(3).to_string())
