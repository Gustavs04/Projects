"""Experiment 2 - figures and numbers that illustrate the theory (docs/THEORY.md).

(a) projection geometry: why imposing a true restriction can never hurt
(b) CT's R^2 -> Sharpe mapping, time series and cross section
(c) how often two stocks are comparable under the partial (ceteris-paribus)
    order as the number of characteristics grows, using the JKP correlation
    structure - i.e. how little a partial monotonicity constraint restricts the
    fitted values at observed stocks
(d) when does a correct marginal sign coexist with a wrong partial sign
(e) the 'paths first, join later' architecture as a diagram
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

from ctml import evaluation as E
from ctml import plotting as P
from ctml.config import FIG, TAB, ensure_dirs
from ctml.data import public_jkp as J

ensure_dirs()
P.style()
plt = P.plt

# ---------------------------------------------------------------- (a) geometry
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.4))
for ax, inside in zip(axs, (True, False)):
    cone = Polygon([[0, 0], [3.2, 0], [3.2, 3.2 * np.tan(np.deg2rad(55))], [0, 0]], closed=True,
                   fc="#cde2fb", ec=P.SERIES[0], lw=1.2, alpha=0.8)
    ax.add_patch(cone)
    ax.text(3.1, 0.25, "C: forecasts that\nobey the restriction", color=P.INK2, fontsize=8.5, ha="right")
    f = np.array([1.0, 3.7])
    d = np.array([np.cos(np.deg2rad(55)), np.sin(np.deg2rad(55))])
    pf = (f @ d) * d                                   # projection onto the boundary ray
    m = np.array([1.9, 1.2]) if inside else np.array([0.3, 2.7])
    ax.plot(*f, "o", color=P.SERIES[1], ms=8, mec=P.SURFACE, mew=2, zorder=5)
    ax.plot(*pf, "o", color=P.SERIES[2], ms=8, mec=P.SURFACE, mew=2, zorder=5)
    ax.plot(*m, "*", color=P.INK, ms=13, zorder=5)
    ax.annotate("", pf, f, arrowprops=dict(arrowstyle="->", color=P.MUTED, lw=1.2))
    ax.plot([f[0], m[0]], [f[1], m[1]], color=P.SERIES[1], lw=1.0, ls="--")
    ax.plot([pf[0], m[0]], [pf[1], m[1]], color=P.SERIES[2], lw=1.0, ls="--")
    ax.text(f[0] - 0.12, f[1] + 0.05, "f (unrestricted\nML forecast)", fontsize=8.5, color=P.INK, ha="right")
    ax.text(pf[0] + 0.15, pf[1] - 0.05, "P_C f (restricted)", fontsize=8.5, color=P.INK, ha="left")
    ax.text(m[0] + 0.12, m[1] - 0.25, "m (truth)", fontsize=8.5, color=P.INK)
    e1, e2 = np.linalg.norm(f - m), np.linalg.norm(pf - m)
    ax.set_title(("truth inside C: the restricted forecast is always closer"
                  if inside else "truth outside C: the restriction can add bias"), loc="left", fontsize=9.5)
    ax.text(0.0, -0.1, f"||f - m|| = {e1:.2f}    ||P_C f - m|| = {e2:.2f}", fontsize=8.5, color=P.INK2)
    ax.set_xlim(-0.2, 3.6)
    ax.set_ylim(-0.35, 4.2)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
P.save(fig, FIG / "02_projection_geometry.png")

# ------------------------------------------------------- (b) R^2 -> Sharpe
r2 = np.linspace(0, 0.03, 200)
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
for k, s0 in enumerate((0.0, 0.1, 0.12, 0.2)):
    axs[0].plot(r2 * 100, E.ct_sharpe(s0, r2) * np.sqrt(12), color=P.SERIES[k],
                label=f"buy-and-hold monthly SR {s0:.2f} (annual {s0 * np.sqrt(12):.2f})")
axs[0].set_xlabel("monthly out-of-sample R² (%)")
axs[0].set_ylabel("annualised Sharpe ratio of the timer")
axs[0].set_title("Time series (Campbell-Thompson 2008)", loc="left")
axs[0].legend(loc="upper left")
r2c = np.linspace(0, 0.01, 200)
for k, n in enumerate((100, 1000, 4000)):
    axs[1].plot(r2c * 100, E.fl_sharpe(r2c, n) * np.sqrt(12), color=P.SERIES[k], label=f"N = {n:,} independent bets")
axs[1].set_xlabel("monthly cross-sectional R² of the forecast (%)")
axs[1].set_ylabel("annualised Sharpe ratio, long-short")
axs[1].set_title("Cross section: CT with s0 = 0, summed over N stocks", loc="left")
axs[1].legend(loc="upper left")
P.save(fig, FIG / "02_r2_to_sharpe.png")
pd.DataFrame({"R2_monthly": [0.001, 0.005, 0.01],
              "SR_ann_timer_s0_0.12": E.ct_sharpe(0.12, np.array([0.001, 0.005, 0.01])) * np.sqrt(12),
              "SR_ann_xs_N1000": E.fl_sharpe(np.array([0.001, 0.005, 0.01]), 1000) * np.sqrt(12),
              "SR_ann_xs_N4000": E.fl_sharpe(np.array([0.001, 0.005, 0.01]), 4000) * np.sqrt(12)}
             ).to_csv(TAB / "r2_to_sharpe.csv", index=False)

# ------------------------------------------- (c) comparability under partial order
F = J.load_factors()
meta = J.factor_meta()
Fp = F.loc["1972":].dropna(axis=1, thresh=int(0.95 * len(F.loc["1972":])))
Cf = Fp.corr().to_numpy()
w, V = np.linalg.eigh(Cf)
Cf = (V * np.maximum(w, 1e-4)) @ V.T
dd = np.sqrt(np.diag(Cf))
Cf = Cf / np.outer(dd, dd)
rng = np.random.default_rng(0)
Lc = np.linalg.cholesky(Cf)
ptot = Cf.shape[0]
rows = []
for p in (1, 2, 3, 5, 8, 10, 15, 20, 30, 50, 80, 120, ptot):
    for design in ("JKP factor correlations", "independent"):
        fr = []
        for rep in range(20):
            cols = rng.choice(ptot, p, replace=False)
            if design == "independent":
                Z = rng.standard_normal((2000, p))
            else:
                Z = rng.standard_normal((2000, ptot)) @ Lc.T
                Z = Z[:, cols]
            a, b = Z[:1000], Z[1000:]
            ge = np.all(a >= b, axis=1) | np.all(a <= b, axis=1)
            fr.append(ge.mean())
        rows.append(dict(p=p, design=design, share_comparable=np.mean(fr)))
CP = pd.DataFrame(rows)
CP.to_csv(TAB / "partial_order_comparability.csv", index=False)
fig, ax = plt.subplots(figsize=(6.2, 3.6))
for k, (dsg, g) in enumerate(CP.groupby("design")):
    ax.plot(g.p, g.share_comparable.clip(lower=1e-5), marker="o", ms=4, color=P.SERIES[k], label=dsg)
ax.set_yscale("log")
ax.set_xscale("log")
ax.set_xlabel("number of sign-restricted characteristics p")
ax.set_ylabel("share of random stock pairs that are\nordered in every characteristic")
ax.set_title("A partial-sign constraint compares stocks that almost never exist", loc="left", fontsize=9.5)
ax.legend()
ax.text(1.05, 1.3e-5, "values below 1e-5 drawn at the floor (none found in 20,000 pairs)", fontsize=7, color=P.MUTED)
P.save(fig, FIG / "02_partial_order_comparability.png")
print(CP.pivot(index="p", columns="design", values="share_comparable").to_string())

# --------------------------------- (d) marginal vs partial sign, two predictors
# m = x1 + beta2 x2, corr(x1, x2) = rho, unit variances: marginal slope on x2 is
# rho + beta2. Theory (a sort on x2) says '+'; the partial slope beta2 may be '-'.
rho = np.linspace(-0.95, 0.95, 300)
b2 = np.linspace(-1.5, 1.5, 300)
RR, BB = np.meshgrid(rho, b2)
region = np.where((RR + BB) > 0, 1, -1) * np.where(BB > 0, 1, 2)
fig, ax = plt.subplots(figsize=(5.8, 4.2))
cmap = P.matplotlib.colors.ListedColormap(["#f6c9c8", "#ffffff", "#cde2fb", "#f0efec"])
code = np.select([(RR + BB > 0) & (BB > 0), (RR + BB > 0) & (BB <= 0), (RR + BB <= 0) & (BB > 0)], [2, 0, 3], 1)
ax.imshow(code, origin="lower", extent=(rho[0], rho[-1], b2[0], b2[-1]), aspect="auto",
          cmap=P.matplotlib.colors.ListedColormap(["#f6c9c8", "#ffffff", "#cde2fb", "#f0efec"]), vmin=0, vmax=3)
ax.plot(rho, -rho, color=P.INK, lw=1.2)
ax.axhline(0, color=P.INK2, lw=0.8)
ax.text(0.45, -0.3, "sort says '+'\npartial is '−'\n(monotone constraint\nis biased here)", fontsize=8, ha="center", color=P.INK)
ax.text(-0.1, 0.9, "both '+'", fontsize=8.5, ha="center", color=P.INK)
ax.text(-0.6, -1.1, "both '−'", fontsize=8.5, ha="center", color=P.INK)
ax.text(-0.75, 0.35, "sort '−',\npartial '+'", fontsize=8, ha="center", color=P.INK)
ax.set_xlabel("correlation between the two characteristics ρ")
ax.set_ylabel("true partial slope of x2 (slope of x1 = 1)")
ax.set_title("Marginal (sort) sign = sign(ρ + β2); partial sign = sign(β2)", loc="left", fontsize=9.5)
ax.grid(False)
P.save(fig, FIG / "02_marginal_vs_partial.png")

# ------------------------------------------------------------ (e) architecture
fig, ax = plt.subplots(figsize=(11, 4.2))
ax.axis("off")
ax.set_xlim(0, 11)
ax.set_ylim(0, 4.4)


def box(x, y, w, h, txt, fc="#ffffff", ec=P.AXIS, fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08", fc=fc, ec=ec, lw=1.0))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=P.INK)


def arrow(a, b, c=P.MUTED):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, color=c, lw=1.0))


names = ["value (x1)", "momentum (x2)", "investment (x3)", "…  (xp)"]
for i, nm in enumerate(names):
    y = 3.5 - i * 0.95
    box(0.1, y, 1.6, 0.6, nm)
    box(2.3, y, 2.2, 0.6, f"path {i + 1}: φ{i + 1}(x{i + 1})\nmonotone in sign s{i + 1}", fc="#eef5fd", ec=P.SERIES[0])
    arrow((1.7, y + 0.3), (2.3, y + 0.3))
    arrow((4.5, y + 0.3), (5.6, 2.15))
box(5.6, 1.5, 2.6, 1.3, "join  g(φ1, …, φp)\n\nnon-decreasing in every φ\n⇒ signs preserved", fc="#fdf0ea", ec=P.SERIES[1])
box(9.0, 1.85, 1.8, 0.6, "forecast f(x)")
arrow((8.2, 2.15), (9.0, 2.15))
ax.text(5.6, 0.95, "g additive (weights 1): R4    g linear, w ≥ 0: R7c    g = monotone boosted trees: R5\n"
        "g free (may undo signs): R7b / R6", fontsize=8, color=P.INK2)
ax.text(0.1, 4.25, "'Paths first, join later': per-characteristic sign-restricted paths and a joiner that cannot reverse them",
        fontsize=10, color=P.INK, weight="bold")
ax.text(0.1, 0.15, "Trees are invariant to strictly monotone transforms of an input, so with strictly monotone paths "
        "a monotone tree joiner spans the same functions as a monotone tree on x directly (R5).", fontsize=8,
        color=P.INK2)
P.save(fig, FIG / "02_architecture.png")
print("figures ->", FIG)

# ----------------------------- (f) marginal vs partial signs in the real JKP factors
from sklearn.covariance import LedoitWolf  # noqa: E402

meta = J.factor_meta()
theme = meta["theme"].str.lower().str.replace(" ", "_").str.replace("-", "_")
Fs = F.loc["1972":"2024"]
Fs = Fs[Fs.columns[Fs.notna().all()]]
mu = Fs.mean()
S = pd.DataFrame(LedoitWolf().fit(Fs.to_numpy()).covariance_, index=Fs.columns, columns=Fs.columns)
w = pd.Series(np.linalg.solve(S.to_numpy(), mu.to_numpy()), index=Fs.columns)
rows = []
# partial premium within theme: alpha of factor j regressed on the other factors of its theme
for c in Fs.columns:
    mates = [k for k in Fs.columns if theme[k] == theme[c] and k != c]
    if mates:
        Xm = np.column_stack([np.ones(len(Fs)), Fs[mates].to_numpy()])
        b = np.linalg.lstsq(Xm, Fs[c].to_numpy(), rcond=None)[0]
        alpha_theme = b[0]
    else:
        alpha_theme = np.nan
    rows.append(dict(char=c, theme=theme[c], mean=mu[c], t_mean=mu[c] / (Fs[c].std() / np.sqrt(len(Fs))),
                     tangency_w=w[c], alpha_in_theme=alpha_theme))
MP = pd.DataFrame(rows)
MP.to_csv(TAB / "jkp_marginal_vs_partial.csv", index=False)
pos = MP["mean"] > 0
summ = {
    "factors": len(MP),
    "mean>0 (marginal sign agrees with theory)": int(pos.sum()),
    "mean>0 but tangency weight<0": int((pos & (MP.tangency_w < 0)).sum()),
    "mean>0 but alpha vs theme-mates<0": int((pos & (MP.alpha_in_theme < 0)).sum()),
    "mean<0 but tangency weight>0": int((~pos & (MP.tangency_w > 0)).sum()),
}
# stability of the published sign: pre-1990 vs 1990-2024 sample means
pre, post = F.loc[:"1989"], F.loc["1990":"2024"]
ok = pre.count() >= 120
summ["factors with >=10y pre-1990 data"] = int(ok.sum())
summ["pre-1990 mean > 0"] = int((pre.mean()[ok] > 0).sum())
summ["1990-2024 mean > 0"] = int((post.mean() > 0).sum())
summ["sign of pre-1990 mean = sign of 1990-2024 mean"] = int((np.sign(pre.mean()[ok]) == np.sign(post.mean()[ok])).sum())
pd.Series(summ).to_csv(TAB / "jkp_sign_reliability.csv")
print(pd.Series(summ).to_string())
by_theme = MP.assign(neg_w=(MP.tangency_w < 0) & pos, neg_a=(MP.alpha_in_theme < 0) & pos).groupby("theme")[
    ["neg_w", "neg_a"]].mean()
by_theme.to_csv(TAB / "jkp_marginal_vs_partial_by_theme.csv")
print(by_theme.round(2).to_string())

# ---------------------------------------- (g) how a monotone split constrains a tree
fig, ax = plt.subplots(figsize=(11, 5.2))
ax.axis("off")
ax.set_xlim(0, 11)
ax.set_ylim(-0.6, 5.4)


def node(x, y, txt, ec=P.AXIS, fc="#ffffff", w=2.1, h=0.62, fs=8.5):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.03,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.2))
    ax.text(x, y, txt, ha="center", va="center", fontsize=fs, color=P.INK)


def edge(a, b, lab=None):
    ax.plot([a[0], b[0]], [a[1] - 0.31, b[1] + 0.31], color=P.AXIS, lw=1.1)
    if lab:
        ax.text((a[0] + b[0]) / 2 + (0.12 if b[0] > a[0] else -0.12), (a[1] + b[1]) / 2, lab, fontsize=8,
                color=P.INK2, ha="left" if b[0] > a[0] else "right")


node(5.5, 4.8, "value ≤ 0.5 ?   (constraint: +)", ec=P.SERIES[1], w=3.2)
node(2.8, 3.4, "left child  w_L = −0.10", fc="#eef5fd")
node(8.2, 3.4, "right child  w_R = +0.12", fc="#fdf0ea")
edge((5.5, 4.8), (2.8, 3.4))
edge((5.5, 4.8), (8.2, 3.4))
ax.text(2.8, 3.85, "yes (cheap side)", ha="center", fontsize=8, color=P.INK2)
ax.text(8.2, 3.85, "no (value side)", ha="center", fontsize=8, color=P.INK2)
ax.text(5.5, 3.25, "admissible only if w_L ≤ w_R\nmidpoint m = (w_L + w_R)/2 = +0.01", ha="center", fontsize=8.5,
        color=P.INK2)
node(2.8, 2.6, "every leaf below: ≤ m (cap)", fc="#cde2fb", w=2.6)
node(8.2, 2.6, "every leaf below: ≥ m (floor)", fc="#f6c9c8", w=2.6)
node(1.6, 1.2, "size ≤ 0.3 ?", w=1.5)
node(4.0, 1.2, "leaf −0.20", w=1.5)
node(7.0, 1.2, "momentum ≤ 0.6 ?", w=1.9)
node(9.4, 1.2, "leaf +0.30", w=1.5)
edge((2.8, 2.6), (1.6, 1.2))
edge((2.8, 2.6), (4.0, 1.2))
edge((8.2, 2.6), (7.0, 1.2))
edge((8.2, 2.6), (9.4, 1.2))
ax.text(1.6, 0.3, "a later split on another\ncharacteristic may want +0.05\nhere: clipped to m = +0.01",
        ha="center", fontsize=7.8, color=P.INK2)
ax.text(7.0, 0.3, "a later split may want −0.04:\nclipped up to m = +0.01", ha="center", fontsize=7.8, color=P.INK2)
ax.text(0.05, 5.3, "How a monotone constraint propagates (XGBoost; LightGBM 'basic'): the order set by a split on value "
        "can never be undone further down", fontsize=9.5, color=P.INK, weight="bold")
ax.text(0.05, -0.45, "Every tree is monotone in value, so the boosted sum is too. 'intermediate'/'advanced' (LightGBM) replace "
        "the midpoint by tighter data-dependent bounds - less restrictive, but they leak with missing values (Table 2).",
        fontsize=8, color=P.INK2)
P.save(fig, FIG / "02_monotone_split_mechanics.png")
