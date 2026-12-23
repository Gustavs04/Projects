"""All figures of the report, from the tables in outputs/tables. Plain matplotlib."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB, FIG = ROOT / "outputs" / "tables", ROOT / "outputs" / "figures"
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9, "axes.titlelocation": "left", "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 7.5, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})
BLUE, ORANGE, GREY, DARK = "#1f5fa8", "#c8641b", "#8a8a8a", "#222222"
NAME = {"D1": "US predictors", "D2": "50 anomalies", "D3": "World factors"}


def fig_signs():
    """Sign constraint against no constraint, with random signs as control, for a bad and a good covariance matrix."""
    X = pd.read_csv(TAB / "random_sign_constraint.csv"); R = pd.read_csv(TAB / "random_sign_constraint_draws.csv")
    X = X[X.free == "R"]
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.1), sharey=True, layout="constrained")
    for ax, cov, t in zip(axs, ("sample", "cv"), ("Raw sample covariance matrix", "Repaired covariance matrix")):
        for i, k in enumerate(NAME):
            q = X[(X.data == k) & (X["cov"] == cov)].iloc[0]; v = np.sort(R[f"{k}_{cov}_R+"].to_numpy())
            ax.scatter(i + 0.26 + np.linspace(-.09, .09, len(v))[np.random.default_rng(i).permutation(len(v))], v, s=5, color="#bdbdbd", lw=0,
                       label="Random signs as constraint, 100 draws" if i == 0 else None)
            ax.plot([i + .14, i + .38], [v.mean()] * 2, color=DARK, lw=1.4, label="Mean of the random draws" if i == 0 else None)
            ax.scatter(i - .22, q.sr_free, marker="o", s=38, color=BLUE, label="No sign constraint" if i == 0 else None, zorder=3)
            ax.scatter(i, q.sr_true_signs, marker="D", s=34, color=ORANGE, label="Published signs as constraint" if i == 0 else None, zorder=3)
        ax.set_xticks(range(3), NAME.values()); ax.set_title(t); ax.set_xlim(-.5, 2.6); ax.set_ylim(-.4, 4); ax.grid(axis="y", color="#ececec", lw=.6); ax.set_axisbelow(True)
    axs[0].set_ylabel("Out-of-sample Sharpe ratio (annual)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncols=2)
    return fig, "1_sign_constraint_or_shrinkage.png"


def fig_windows():
    """Gain from the theory prior by length of the estimation window, and the share of theory the data have not learned."""
    P = pd.read_csv(TAB / "pooled_short_windows.csv"); S = pd.read_csv(TAB / "short_windows.csv")
    S = S[S.unlearned.notna()].astype({"window": int})
    w = sorted(P.window.unique()); x = np.arange(len(w))
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.9), layout="constrained")
    ax = axs[0]
    for j, (pair, c, mk, lab) in enumerate((("A-R", BLUE, "o", "against ridge"), ("A-M", ORANGE, "s", "against Markowitz with\nrepaired covariance"))):
        q = P[P.pair == pair].set_index("window").loc[w]
        ax.errorbar(x + (j - .5) * .22, q["mean"], yerr=1.96 * q.se, fmt=mk, ms=4.5, color=c, lw=1.1, capsize=2, label=lab)
    ax.axhline(0, color=DARK, lw=.7); ax.set_xticks(x, w); ax.set_xlabel("Estimation window (months)"); ax.set_ylabel("Gain in Sharpe ratio from the theory prior")
    ax.set_title("Mean of three data sets, 95% interval"); ax.legend(loc="upper right"); ax.set_ylim(-.24, .42)
    ax = axs[1]
    for (k, n), c, mk in zip(NAME.items(), (BLUE, ORANGE, GREY), ("o", "s", "^")):
        q = S[S.data == k].set_index("window").loc[w]
        ax.plot(x, 100 * q.unlearned, color=c, marker=mk, ms=4.5, lw=1.3, label=n)
    ax.set_xticks(x, w); ax.set_xlabel("Estimation window (months)"); ax.set_ylabel("Theory not yet learned from the data (%)"); ax.set_ylim(0)
    ax.set_title("Why: what is left for theory to add"); ax.legend(loc="upper right")
    return fig, "2_value_of_theory_by_window.png"


def fig_simulation():
    X = pd.read_csv(TAB / "simulation_mechanism.csv"); X = X[X["align"] == 0.5]
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.9), sharey=True, layout="constrained")
    T = [36, 60, 120, 240, 480]
    for ax, col, t in zip(axs, ("A-R", "R+-R"), ("Theory as a prior", "Theory as a constraint")):
        for wr, c, mk, lab in ((0.0, BLUE, "o", "all signs right"), (0.25, ORANGE, "s", "25% of signs wrong"), (0.5, GREY, "^", "signs are random")):
            q = X[X.wrong == wr].set_index("T").loc[T]
            ax.plot(range(5), q[col], color=c, marker=mk, ms=4.5, lw=1.3, label=lab)
        ax.axhline(0, color=DARK, lw=.7); ax.set_xticks(range(5), T); ax.set_xlabel("Months of data"); ax.set_title(t); ax.set_ylim(-.37, .25)
    axs[0].set_ylabel("Change in true Sharpe ratio against ridge"); axs[0].legend(loc="lower right")
    return fig, "3_simulation_prior_against_constraint.png"


def fig_forest():
    X = pd.read_csv(TAB / "robustness.csv"); X = X[X["A-R"].notna() & ~X.check.str.contains("categories")]
    X["se"] = (X["A-R"] / X["t(A-R)"]).abs()
    X = X[~((X.data == "D3") & X.check.str.contains("analytical"))]
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 3.3), sharex=True, layout="constrained", width_ratios=(1, 1, 1))
    order = ["main", "first half", "second half", "penalty by cross-validation", "monthly re-estimation", "all predictors (look-ahead)", "Kozak et al. covariance",
             "analytical shrinkage covariance", "without 22 predictors with |r|>60%", "low-beta sign corrected", "market-hedged"]
    lab = {"main": "Main test", "first half": "First half", "second half": "Second half", "penalty by cross-validation": "Penalty by cross-validation",
           "monthly re-estimation": "Monthly updates", "all predictors (look-ahead)": "All predictors", "Kozak et al. covariance": "KNS covariance",
           "analytical shrinkage covariance": "Analytical covariance", "without 22 predictors with |r|>60%": "Without extreme returns", "low-beta sign corrected": "Low-beta sign flipped",
           "market-hedged": "Market hedged"}
    for ax, k in zip(axs, NAME):
        q = X[X.data == k].set_index("check"); o = [c for c in order if c in q.index]; y = np.arange(len(o))[::-1]
        q = q.loc[o]
        ax.errorbar(q["A-R"], y, xerr=1.96 * q.se, fmt="o", ms=3.8, color=GREY, lw=1)
        ax.errorbar(q["A-R"].iloc[:1], y[:1], xerr=1.96 * q.se.iloc[:1], fmt="o", ms=5, color=BLUE, lw=1.6)
        ax.axvline(0, color=DARK, lw=.7); ax.set_yticks(y, [lab[c] for c in o]); ax.set_title(NAME[k]); ax.set_xlim(-.36, .36); ax.set_xticks([-.3, 0, .3], ["−0.3", "0", "0.3"]); ax.set_ylim(-.6, len(o) - .4)
        ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    fig.supxlabel("Sharpe ratio with theory prior minus without, 95% interval", fontsize=8)
    return fig, "4_main_test_and_robustness.png"


def fig_stock():
    X = pd.read_csv(TAB / "stock_features.csv"); X = X[X.window == 120]
    fig, axs = plt.subplots(1, 2, figsize=(6.9, 3.0), layout="constrained", width_ratios=(1.15, 1))
    g = X[X.kind != "linear"].groupby("P")[["R", "A", "T"]].mean()
    ax = axs[0]
    ax.plot(g.index, g.A, color=BLUE, marker="o", ms=4.5, lw=1.4, label="with theory prior"); ax.plot(g.index, g.R, color=ORANGE, marker="s", ms=4, lw=1.4, label="without")
    ax.plot(g.index, g["T"], color=GREY, lw=1.2, ls="--", label="theory portfolio alone")
    ax.set_xscale("log"); ax.set_xticks([10, 100, 1000, 10000], ["10", "100", "1k", "10k"]); ax.set_xlabel("Number of random features (120 months of data)"); ax.set_ylabel("Out-of-sample Sharpe ratio (annual)")
    ax.set_title("More complex models do better,\nwith or without theory"); ax.set_ylim(-.3, 1.75); ax.legend(loc="center right", bbox_to_anchor=(1, .33))
    ax = axs[1]
    M = pd.read_csv(TAB / "stock_models.csv")
    lab = ["Boosted trees", "Neural network", "Transformer"]; mode = [("free", ORANGE, "s", "free"), ("anchored", BLUE, "o", "theory first,\nlearn the rest"), ("pretrained", "#5b3d8f", "D", "taught theory,\nfine-tuned"), ("monotone", GREY, "^", "sign constraint")]
    for j, (m, c, mk, l) in enumerate(mode):
        q = M[M["mode"] == m].set_index("model").reindex(lab)
        ax.errorbar(np.arange(3) + (j - 1.5) * .17, q.sharpe, yerr=1.96 * q.se, fmt=mk, ms=4.5, color=c, lw=1, label=l)
    ax.axhline(0, color=DARK, lw=.7); ax.set_xticks(range(3), lab); ax.set_title("Three ways of adding theory,\n95% interval"); ax.set_ylim(-.8, 3.6); ax.legend(ncols=2, loc="upper center", columnspacing=1)
    return fig, "5_stock_level_models.png"


FIGS = [fig_signs, fig_windows, fig_simulation, fig_forest, fig_stock]
if __name__ == "__main__":
    for f in FIGS:
        fig, name = f(); fig.savefig(FIG / name); plt.close(fig); print(name)
