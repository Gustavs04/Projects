"""Re-draw the value-pair bias-variance sweep (experiment 1, part B2) from its saved
table as a 2 x 2 grid, without refitting (outputs/tables/toy_value_pair_sweep.csv)."""
from __future__ import annotations

import pandas as pd

from ctml import plotting as P
from ctml.config import FIG, TAB

P.style()
MODELS = ["free", "additive", "mono (partial)", "additive + mono", "theme-directional"]


def plot_sweep(SWm: pd.DataFrame, path):
    fig, axs = P.plt.subplots(2, 2, figsize=(9.5, 7), sharey=True, gridspec_kw=dict(hspace=0.45, wspace=0.08))
    for ax, ((snr, n_tr), g) in zip(axs.ravel(), SWm.groupby(level=["snr", "n_train"])):
        g = g.droplevel(["snr", "n_train"])
        x = g.index.get_level_values("partial_B")
        for k, lab in enumerate(MODELS):
            ax.plot(x, g[lab], marker="o", ms=4, color=P.SERIES[k], label=lab)
        ax.axvline(0, color=P.AXIS, lw=1)
        ax.set_title(f"signal R² {snr:.0%}, n = {n_tr:,}", loc="left")
        ax.set_xlabel("true partial effect of B (negative = theory wrong ceteris paribus)", fontsize=8)
    for a in axs[:, 0]:
        a.set_ylabel("R² against the true expected return")
    axs[0, 0].set_ylim(bottom=-0.3)
    axs[0, 1].legend(loc="lower right")
    P.save(fig, path)


if __name__ == "__main__":
    SWm = pd.read_csv(TAB / "toy_value_pair_sweep.csv").set_index(["snr", "n_train", "b", "partial_B"])
    plot_sweep(SWm, FIG / "01_value_pair_sweep.png")
