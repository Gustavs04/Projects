"""Experiment 10 - pictures: how the restricted networks (and boosted trees) work.

A. Architecture sketches of every neural rung (N0 ... NS) and of post-processing.
B. Why the activations matter: a network with non-negative weights and ReLU units is
   monotone but convex (it cannot bend down); adding concave and saturated units
   (Runje & Shankaranarayana 2023) fixes it. Fits to a concave and an S-shaped
   monotone truth.
C. The two correlated value measures of experiment 1 (opposite partial signs, both
   sorts positive), now with networks: free, additive monotone, monotone,
   theme-directional, soft penalty.
D. Boosting, step by step: the forecast of a free and a monotone LightGBM after
   1, 3, 10 and 100 trees.

Outputs: outputs/figures/10_*.png, outputs/tables/nn_toy_value_pair.csv
"""
from __future__ import annotations

import os
import textwrap

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
from scipy.stats import norm

from ctml import plotting as P
from ctml import restrictions as R
from ctml.config import FIG, TAB, ensure_dirs
from ctml.models import neural as NN

ensure_dirs()
P.style()
torch.set_num_threads(2)
BLUE, ORANGE, GREEN, GREY, RED = P.SERIES[0], P.SERIES[1], P.SERIES[2], P.MUTED, P.SERIES[7]

# ============================================================ A. architecture sketches


def node(ax, x, y, label="", color=GREY, r=0.32, fc=None, fs=7.5):
    ax.add_patch(Circle((x, y), r, fc=fc or P.SURFACE, ec=color, lw=1.4, zorder=3))
    if label:
        ax.text(x, y, label, ha="center", va="center", fontsize=fs, color=P.INK, zorder=4)


def box(ax, x, y, w, h, text, ec=GREY, fc=None, fs=7.2):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.04,rounding_size=0.12",
                                fc=fc or P.SURFACE, ec=ec, lw=1.3, zorder=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=P.INK, zorder=4, linespacing=1.25)


def edge(ax, p, q, color=GREY, lw=0.9, ls="-", arrow=False, alpha=0.9):
    if arrow:
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, color=color, lw=lw, ls=ls,
                                     alpha=alpha, zorder=1, shrinkA=10, shrinkB=10))
    else:
        ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=lw, ls=ls, alpha=alpha, zorder=1)


def inputs(ax, x=0.8, ys=(4.6, 3.5, 2.4, 1.3), labels=("z₁", "z₂", "z₃", "x₄")):
    for i, (y, l) in enumerate(zip(ys, labels)):
        node(ax, x, y, l, color=BLUE if i < 3 else GREY, fc="#eaf2fc" if i < 3 else None)
    return [(x, y) for y in ys]


def caption(ax, text):
    text = "\n".join(textwrap.fill(par, 62) for par in text.replace("\n", " ").split("  "))
    ax.text(0.1, -0.1, text, ha="left", va="top", fontsize=7.0, color=P.INK2, linespacing=1.3)


def panel(ax, title):
    ax.set_xlim(0, 10)
    ax.set_ylim(-1.0, 5.6)
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=9.5)


PARTS = os.environ.get("PARTS", "ABCD")


# ============================================================ A. architecture sketches
def part_a():
    fig, axs = P.plt.subplots(2, 4, figsize=(17, 8.6), gridspec_kw=dict(hspace=0.42, wspace=0.10))
    rng = np.random.default_rng(3)

    # (a) free MLP
    ax = axs[0, 0]
    panel(ax, "N0  free network (GKX NN3)")
    I = inputs(ax)
    H1 = [(3.6, y) for y in (4.8, 3.6, 2.4, 1.2)]
    H2 = [(6.0, y) for y in (4.2, 3.0, 1.8)]
    O = (8.6, 3.0)
    for a in I:
        for b in H1:
            w = rng.normal()
            edge(ax, a, b, color=BLUE if w > 0 else RED, lw=0.4 + 0.9 * abs(w))
    for a in H1:
        for b in H2:
            w = rng.normal()
            edge(ax, a, b, color=BLUE if w > 0 else RED, lw=0.4 + 0.9 * abs(w))
    for a in H2:
        edge(ax, a, O, color=BLUE if rng.normal() > 0 else RED, lw=1.0)
    for p in H1 + H2:
        node(ax, *p, "∪")
    node(ax, *O, "f", color=P.INK)
    caption(ax, "weights of either sign (blue +, red −), ReLU units (∪).\nf can fall when a restricted z_j rises.")

    # (b) additive / additive monotone
    ax = axs[0, 1]
    panel(ax, "N1 / N2  additive network (NAM)")
    I = inputs(ax)
    S_ = (7.2, 2.95)
    for i, a in enumerate(I):
        c = BLUE if i < 3 else GREY
        box(ax, 3.9, a[1], 2.5, 0.75, "φ%s(·)  %s" % ("₁₂₃₄"[i], "↑ (N2)" if i < 3 else "free"), ec=c,
            fc="#eaf2fc" if i < 3 else None)
        edge(ax, a, (2.65, a[1]), color=c, arrow=True)
        edge(ax, (5.15, a[1]), S_, color=c, arrow=True)
    node(ax, *S_, "Σ", color=P.INK)
    node(ax, 9.0, 2.95, "f", color=P.INK)
    edge(ax, S_, (9.0, 2.95), color=P.INK, arrow=True)
    caption(ax, "one small network per characteristic, summed: f = b + Σ φ_j(z_j).\n"
                "N2: each restricted path is monotone (|W|, see N3) — the R4 analogue.")

    # (c) constrained monotone
    ax = axs[0, 2]
    panel(ax, "N3  constrained monotone network")
    I = inputs(ax)
    H1 = [(3.6, y) for y in (4.8, 3.6, 2.4, 1.2)]
    H2 = [(6.0, y) for y in (4.2, 3.0, 1.8)]
    O = (8.6, 3.0)
    for i, a in enumerate(I):
        for b in H1:
            if i < 3:
                edge(ax, a, b, color=BLUE, lw=1.1)
            else:
                edge(ax, a, b, color=GREY, lw=0.9, ls=(0, (3, 2)))
    for a in H1:
        for b in H2:
            edge(ax, a, b, color=BLUE, lw=1.1)
    for a in H2:
        edge(ax, a, O, color=BLUE, lw=1.1)
    for p, g in zip(H1 + H2, ["∪", "∩", "S", "∪", "∪", "∩", "S"]):
        node(ax, *p, g)
    node(ax, *O, "f", color=P.INK)
    caption(ax, "blue = weight forced ≥ 0 (|W|); dashed = free weight, first layer only.\n"
                "units: convex ∪, concave ∩, saturated S — all increasing ⇒ f ↑ in z.")

    # (d) Lipschitz monotone
    ax = axs[0, 3]
    panel(ax, "N3L  Lipschitz monotone network")
    I = inputs(ax)
    box(ax, 4.75, 3.6, 3.9, 1.7, "g(x): GroupSort units,\nnorm-capped weights,\n|∂g/∂x_j| ≤ λ", ec=GREY, fs=6.8)
    for a in I:
        edge(ax, a, (2.8, 3.6), color=GREY, arrow=True, alpha=0.6)
    box(ax, 4.4, 1.0, 3.0, 0.75, "λ · (z₁ + z₂ + z₃)", ec=BLUE, fc="#eaf2fc")
    for a in I[:3]:
        edge(ax, a, (2.9, 1.0), color=BLUE, arrow=True, alpha=0.7)
    S_ = (7.4, 2.4)
    node(ax, *S_, "+", color=P.INK)
    edge(ax, (6.7, 3.6), S_, color=P.INK, arrow=True)
    edge(ax, (5.9, 1.0), S_, color=BLUE, arrow=True)
    node(ax, 9.0, 2.4, "f", color=P.INK)
    edge(ax, S_, (9.0, 2.4), color=P.INK, arrow=True)
    caption(ax, "∂f/∂z_j = ∂g/∂z_j + λ ≥ 0 (Nolte et al. 2023).\n"
                "λ also caps every slope: chosen on the validation months.")

    # (e) theme-directional
    ax = axs[1, 0]
    panel(ax, "NT  theme-directional network")
    I = inputs(ax, labels=("z₁", "z₂", "z₃", "x₄"))
    box(ax, 3.9, 3.5, 2.7, 2.6, "theme score\nu = mean z_j\n\ndeviations\ne_j = z_j − u", ec=GREEN, fs=6.8)
    for a in I[:3]:
        edge(ax, a, (2.6, 3.5), color=BLUE, arrow=True)
    box(ax, 7.6, 2.9, 2.6, 1.7, "N3 network:\n↑ in u only,\ne and x₄ free", ec=BLUE, fc="#eaf2fc", fs=6.8)
    edge(ax, (5.25, 3.9), (6.3, 3.2), color=BLUE, arrow=True, lw=1.6)
    edge(ax, (5.25, 3.0), (6.3, 2.8), color=GREY, arrow=True, ls=(0, (3, 2)))
    edge(ax, I[3], (6.3, 2.3), color=GREY, arrow=True, ls=(0, (3, 2)))
    ax.text(5.55, 4.05, "u", fontsize=7, color=BLUE)
    ax.text(5.5, 2.55, "e", fontsize=7, color=GREY)
    caption(ax, "raising all measures of a theme together raises u and leaves e\nunchanged: "
                "f ↑ along the theme direction, hedges inside the theme allowed.")

    # (f) paths then join
    ax = axs[1, 1]
    panel(ax, "NP  paths first, join later")
    I = inputs(ax)
    for i, a in enumerate(I):
        c = BLUE if i < 3 else GREY
        box(ax, 3.6, a[1], 2.0, 0.75, "φ%s ↑" % "₁₂₃₄"[i] if i < 3 else "φ₄ free", ec=c,
            fc="#eaf2fc" if i < 3 else None)
        edge(ax, a, (2.6, a[1]), color=c, arrow=True)
        edge(ax, (4.6, a[1]), (5.9, 2.95), color=c, arrow=True)
    box(ax, 7.0, 2.95, 2.3, 2.0, "joiner:\nN3 network,\n↑ in φ₁, φ₂, φ₃", ec=ORANGE, fc="#fdefe8", fs=6.8)
    node(ax, 9.2, 2.95, "f", color=P.INK)
    edge(ax, (8.1, 2.95), (9.2, 2.95), color=P.INK, arrow=True)
    caption(ax, "monotone calibrators, then a monotone joiner (deep-lattice idea).\n"
                "Prop. 3: same function class as N3; the paths add 1-D flexibility.")

    # (g) soft penalty
    ax = axs[1, 2]
    panel(ax, "NS  soft restriction (penalty)")
    I = inputs(ax)
    box(ax, 4.2, 2.95, 2.6, 2.6, "N0 network\n(free)", ec=GREY)
    for a in I:
        edge(ax, a, (2.9, 2.95), color=GREY, arrow=True, alpha=0.7)
    node(ax, 7.0, 2.95, "f", color=P.INK)
    edge(ax, (5.5, 2.95), (7.0, 2.95), color=P.INK, arrow=True)
    box(ax, 5.0, 0.4, 7.4, 0.9, "loss = MSE + κ · mean[max(0, −∂f/∂z_j)²]", ec=ORANGE, fc="#fdefe8", fs=6.8)
    caption(ax, "wrong-way slopes are penalised where there are data (Sill & Abu-Mostafa\n"
                "1997; Gupta et al. 2019): violations shrink but do not vanish.")

    # (h) post-processing
    ax = axs[1, 3]
    panel(ax, "after any network: projections")
    node(ax, 1.0, 2.95, "f", color=P.INK)
    box(ax, 4.6, 4.0, 4.5, 1.4, "each month's cross-section:\nP-cov, P-spr (NNLS)\nP-mono (Dykstra)", ec=BLUE,
        fc="#eaf2fc", fs=6.8)
    box(ax, 4.6, 1.7, 4.5, 1.1, "time series, factor premia:\nCT2 = max(f, 0)", ec=BLUE, fc="#eaf2fc", fs=6.8)
    edge(ax, (1.3, 3.1), (2.35, 4.0), color=P.INK, arrow=True)
    edge(ax, (1.3, 2.8), (2.35, 1.7), color=P.INK, arrow=True)
    node(ax, 8.9, 2.95, "f*", color=P.INK)
    edge(ax, (6.85, 4.0), (8.7, 3.1), color=P.INK, arrow=True)
    edge(ax, (6.85, 1.7), (8.7, 2.8), color=P.INK, arrow=True)
    caption(ax, "model-agnostic: a projection onto a convex cone that contains\n"
                "the truth never moves the forecast away from it (Prop. 1).")
    P.save(fig, FIG / "10_nn_architectures.png")
    print("A. architectures done")


# ============================================================ B. activation mechanics
def part_b():


    def fit_1d(key, z, y, epochs=300, seed=0, act_cfg=None):
        t = np.arange(len(z)) // 200                     # pseudo-months for the validation split
        cfg = dict(seeds=1, max_epochs=epochs, patience=25, hidden=(16, 16), l1=0.0, threads=2, lr=3e-3)
        cfg.update(act_cfg or {})
        return NN.NetEnsemble(key, cfg).fit(z[:, None].astype(np.float32), y, t, np.array([True]))


    rng = np.random.default_rng(0)
    n = 20_000
    z = rng.uniform(-0.5, 0.5, n)
    truths = {"concave (saturating) truth": lambda u: 1 - np.exp(-5 * (u + 0.5)),
              "S-shaped truth": lambda u: np.tanh(7 * u)}
    grid = np.linspace(-0.5, 0.5, 201).astype(np.float32)[:, None]
    fig, axs = P.plt.subplots(1, 3, figsize=(13, 3.7))
    hh = np.linspace(-2.5, 2.5, 200)
    # own colours and dashes: blue/orange/red are the fitted networks in the other panels
    axs[0].plot(hh, np.maximum(hh, 0), color=P.SERIES[6], label="convex ∪: ReLU")
    axs[0].plot(hh, -np.maximum(-hh, 0), color=P.SERIES[4], ls=(0, (5, 2)), label="concave ∩: −ReLU(−x)")
    axs[0].plot(hh, np.clip(hh, -1, 1), color=P.SERIES[2], ls=(0, (1.5, 1.5)), lw=2.4, label="saturated S: hard-tanh")
    axs[0].set_title("three increasing activations", loc="left")
    axs[0].legend(loc="upper left")
    axs[0].set_xlabel("pre-activation")
    rows = []
    for ax, (name, fn) in zip(axs[1:], truths.items()):
        m = fn(z)
        m = (m - m.mean()) / m.std()
        y = m + rng.normal(0, 2.0, n)                    # R² of the truth = 0.2
        mg = (fn(grid[:, 0]) - fn(z).mean()) / fn(z).std()
        ax.scatter(z[:1500], y[:1500], s=2, color=P.AXIS, alpha=0.5, lw=0, label="data (1,500 of 20,000)")
        ax.plot(grid[:, 0], mg, color=P.INK, ls="--", lw=1.4, label="truth")
        for k, (key, lab, c) in enumerate([("N+ relu-pos", "|W| + ReLU only (convex)", RED),
                                            ("N3 mono", "|W| + mixed units (N3)", BLUE),
                                            ("N0 mlp", "free network (N0)", ORANGE)]):
            ens = fit_1d(key, z, y)
            f = ens.predict(grid)
            ax.plot(grid[:, 0], f, color=c, label=lab)
            rows.append(dict(truth=name, model=lab, rmse_vs_truth=float(np.sqrt(np.mean((f - mg) ** 2))),
                             min_slope=float(np.diff(f).min())))
        ax.set_ylim(-3.2, 2.6)
        ax.set_title(name, loc="left")
        ax.set_xlabel("oriented characteristic z")
    axs[1].set_ylabel("forecast")
    axs[2].legend(loc="lower right", fontsize=7)
    P.save(fig, FIG / "10_nn_activation_mechanics.png")
    pd.DataFrame(rows).to_csv(TAB / "nn_toy_activation.csv", index=False)
    print("B.", pd.DataFrame(rows).round(3).to_string(index=False))


# ============================================================ C. value pair with networks
def part_c():
    rho = 0.8
    L2 = np.linalg.cholesky([[1, rho], [rho, 1]])
    s2, TH2 = np.array([1, 1]), np.array(["value", "value"])


    def value_pair(n_, a_, b_, snr, seed):          # = experiment 1
        r = np.random.default_rng(seed)
        X = norm.cdf(r.standard_normal((n_, 2)) @ L2.T)
        zA, zB = X[:, 0] - .5, X[:, 1] - .5
        m_ = a_ * (zA + zB) / 2 + b_ * (zA - zB)
        sd = m_.std()
        m_ = np.sqrt(snr) * m_ / sd
        return X, m_, m_ + np.sqrt(1 - snr) * r.standard_normal(n_), sd


    a_, b_ = 1.0, 0.8
    X, m, y, sd0 = value_pair(200_000, a_, b_, 0.25, 1)
    tr = slice(0, 150_000)
    tmon = np.arange(150_000) // 1000
    cfg = dict(seeds=2, threads=2)
    fits = {}
    Z, mono = NN.oriented_inputs(X[tr], s2)
    for key in ("N0 mlp", "N2 nam-mono", "N3 mono", "NS soft"):
        fits[key] = NN.NetEnsemble(key, cfg).fit(Z, y[tr], tmon, mono)
    Tz, tm_, _ = R.theme_coordinates(X[tr], s2, TH2)
    fits["NT theme-dir"] = NN.NetEnsemble("NT theme-dir", cfg).fit(Tz.astype(np.float32), y[tr], tmon, tm_ == 1)


    def predict(key, Xg):
        if key == "NT theme-dir":
            return fits[key].predict(R.theme_coordinates(Xg, s2, TH2)[0].astype(np.float32))
        return fits[key].predict(NN.oriented_inputs(Xg, s2)[0])


    mte = m[150_000:]
    rows = [dict(model=k, r2_truth=1 - np.mean((mte - predict(k, X[150_000:])) ** 2) / np.var(mte)) for k in fits]
    pd.DataFrame(rows).to_csv(TAB / "nn_toy_value_pair.csv", index=False)
    print("C.", pd.DataFrame(rows).round(3).to_string(index=False))
    g1 = np.linspace(0.02, 0.98, 90)
    GA, GB = np.meshgrid(g1, g1)
    gridX = np.column_stack([GA.ravel(), GB.ravel()])
    truth = a_ * ((gridX[:, 0] - .5) + (gridX[:, 1] - .5)) / 2 + b_ * ((gridX[:, 0] - .5) - (gridX[:, 1] - .5))
    labels = {"N0 mlp": "N0 free", "N2 nam-mono": "N2 additive + monotone", "N3 mono": "N3 monotone (partial)",
              "NT theme-dir": "NT theme-directional", "NS soft": "NS soft penalty"}
    panels = [("truth", truth)] + [(labels[k], predict(k, gridX)) for k in labels]
    fig, axs = P.plt.subplots(2, 3, figsize=(11, 7.6), gridspec_kw=dict(hspace=0.42, wspace=0.28))
    t_ = np.linspace(0, 2 * np.pi, 200)
    ell = (L2 @ np.vstack([np.cos(t_), np.sin(t_)]) * np.sqrt(5.99)).T
    for ax, (name, zz) in zip(axs.ravel(), panels):
        zz = (zz - zz.mean()) / (zz.std() + 1e-12)
        im = ax.imshow(zz.reshape(GA.shape), origin="lower", extent=(0, 1, 0, 1), cmap=P.DIVERGING,
                       vmin=-2.5, vmax=2.5, aspect="auto", interpolation="nearest")
        ax.set_title(name, loc="left")
        ax.set_xlabel("value measure A (rank)")
        ax.set_ylabel("value measure B (rank)")
        ax.grid(False)
        ax.plot(norm.cdf(ell[:, 0]), norm.cdf(ell[:, 1]), color=P.INK, lw=1.0, alpha=0.7)
    fig.colorbar(im, ax=axs, shrink=0.6, label="forecast (standardised)")
    fig.suptitle("Networks on the two correlated value measures (both sorts positive; holding A fixed, a higher B is "
                 "worse)\nblack curve: region holding 95% of stocks; red = high forecast", x=0.02, ha="left",
                 fontsize=10.5)
    P.save(fig, FIG / "10_nn_value_pair_surfaces.png")

    fig, axs = P.plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, aval in zip(axs, (0.25, 0.5, 0.75)):
        pts = np.column_stack([np.full_like(g1, aval), g1])
        for k, key in enumerate(["N0 mlp", "N3 mono", "NT theme-dir"]):
            zz = predict(key, pts)
            ax.plot(g1, zz - zz.mean(), color=P.SERIES[k], label=labels[key])
        tz = a_ * ((aval - .5) + (g1 - .5)) / 2 + b_ * ((aval - .5) - (g1 - .5))
        tz = np.sqrt(0.25) * tz / sd0
        ax.plot(g1, tz - tz.mean(), color=P.INK, lw=1.2, ls="--", label="truth")
        ax.set_title(f"value A held at rank {aval}", loc="left")
        ax.set_xlabel("value measure B (rank)")
    axs[0].set_ylabel("forecast (demeaned)")
    axs[0].legend(loc="lower left")
    P.save(fig, FIG / "10_nn_value_pair_slices.png")


# ============================================================ D. boosting step by step
def part_d():
    r = np.random.default_rng(5)
    n = 4000
    x = r.uniform(0, 1, n)
    mtrue = np.where(x < 0.5, 0.6 * x, 0.3 + 1.6 * (x - 0.5) ** 2 * 2) + 0.15 * np.sin(12 * x)
    yb = mtrue + r.normal(0, 0.25, n)
    xs = np.linspace(0, 1, 400)
    fig, axs = P.plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, (lab, mc) in zip(axs, [("free boosted trees", None), ("monotone (+) boosted trees", [1])]):
        prm = dict(n_estimators=100, learning_rate=0.3, num_leaves=4, min_child_samples=40, verbose=-1,
                   deterministic=True, force_row_wise=True, random_state=0, n_jobs=1)
        if mc:
            prm.update(monotone_constraints=mc, monotone_constraints_method="basic")
        mdl = lgb.LGBMRegressor(**prm).fit(x[:, None], yb)
        ax.scatter(x[:800], yb[:800], s=3, color=P.AXIS, alpha=0.6, lw=0)
        ax.plot(xs, np.interp(xs, np.sort(x), mtrue[np.argsort(x)]), color=P.INK, lw=1.2, ls="--", label="truth")
        for k, (nt, c) in enumerate(zip((1, 3, 10, 100), ["#cde2fb", "#86b6ef", "#3987e5", "#0d366b"])):
            ax.step(xs, mdl.predict(xs[:, None], num_iteration=nt), where="mid", color=c, lw=1.8,
                    label=f"after {nt} tree{'s' if nt > 1 else ''}")
        ax.set_title(lab, loc="left")
        ax.set_xlabel("characteristic (rank)")
    axs[0].set_ylabel("forecast")
    axs[1].legend(loc="upper left", fontsize=7.5)
    fig.text(0.01, -0.06, "Each tree adds a small step function fitted to the current residuals (learning rate 0.3, four "
             "leaves). With the constraint every tree's steps go up, so the sum can never turn down - the wiggle of the "
             "truth is smoothed into a staircase.", fontsize=8, color=P.INK2, wrap=True)
    P.save(fig, FIG / "10_boosting_mechanics.png")
    print("figures ->", FIG)


if __name__ == "__main__":
    if "A" in PARTS:
        part_a()
    if "B" in PARTS:
        part_b()
    if "C" in PARTS:
        part_c()
    if "D" in PARTS:
        part_d()
