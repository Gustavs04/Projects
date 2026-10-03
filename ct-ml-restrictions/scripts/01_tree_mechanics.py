"""Experiment 1 - what sign (monotone) constraints do inside boosted trees.

A. Exactness audit: are LightGBM's three constraint methods and XGBoost's
   constraint actually monotone, with and without interactions?
B. Two correlated "value" measures whose *partial* effects have opposite signs
   but whose *marginal* (sort) effects are both positive: what every rung of the
   ladder learns.
C. Pictures of real trees, free vs constrained.

Outputs: outputs/tables/tree_audit.csv, outputs/tables/toy_value_pair.csv,
         outputs/figures/01_*.png
"""
from __future__ import annotations

import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import norm

from ctml import plotting as P
from ctml import restrictions as R
from ctml.config import FIG, TAB, ensure_dirs
from ctml.models import trees as T

ensure_dirs()
P.style()
rng = np.random.default_rng(42)

BASE_L = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=200,
              verbose=-1, n_jobs=4, deterministic=True, force_row_wise=True, random_state=0)
BASE_X = dict(n_estimators=300, learning_rate=0.05, max_depth=6, min_child_weight=200,
              n_jobs=4, random_state=0, tree_method="hist")

# ---------------------------------------------------------------- A. audit


def audit_data(n=60_000, p=10, seed=0):
    r = np.random.default_rng(seed)
    C = 0.4 * np.ones((p, p)) + 0.6 * np.eye(p)
    Z = r.multivariate_normal(np.zeros(p), C, size=n)
    X = norm.cdf(Z)
    # non-monotone partial effects and interactions so that constraints bind
    m = (np.sin(6 * X[:, 0]) + (X[:, 1] - .5) * (X[:, 2] - .5) * 8 - 2 * (X[:, 3] - .5) ** 2
         + X[:, 4] * (X[:, 5] > .5) - X[:, 4] * (X[:, 5] <= .5) + 0.5 * X[:, 6])
    y = m + r.normal(0, 1.0, n)
    s = np.array([1, 1, -1, 1, 1, -1, 1, 0, 0, -1])
    return X, y, s


rows = []
for seed in range(3):
    X, y, s = audit_data(seed=seed)
    base = X[np.random.default_rng(seed).choice(len(X), 60, replace=False)]
    for leaves in (31, 255):
        for method in ("basic", "intermediate", "advanced"):
            for kind in ("mono", "additive_mono"):
                prm = T.lgbm_params(kind, s, dict(BASE_L, num_leaves=leaves,
                                                  min_child_samples=50 if leaves == 255 else 200), method)
                t0 = time.time()
                mdl = lgb.LGBMRegressor(**prm).fit(X, y)
                a = T.audit_monotone(mdl, base, s)
                sd = mdl.predict(X[:5000]).std()
                rows.append(dict(seed=seed, library="LightGBM 4.7", method=method, kind=kind, leaves=leaves,
                                 worst_violation_rel=np.nanmax(a["worst"]) / sd,
                                 n_features_violated=int(np.nansum(a["worst"] > 1e-12)),
                                 max_share=np.nanmax(a["share"]), seconds=time.time() - t0))
        for kind in ("mono", "additive_mono"):
            prm = T.xgb_params(kind, s, dict(BASE_X, max_depth=8 if leaves == 255 else 5))
            t0 = time.time()
            mdl = xgb.XGBRegressor(**prm).fit(X, y)
            a = T.audit_monotone(mdl, base, s)
            sd = mdl.predict(X[:5000]).std()
            rows.append(dict(seed=seed, library="XGBoost 3.2", method="hist", kind=kind, leaves=leaves,
                             worst_violation_rel=np.nanmax(a["worst"]) / sd,
                             n_features_violated=int(np.nansum(a["worst"] > 1e-12)),
                             max_share=np.nanmax(a["share"]), seconds=time.time() - t0))
    # free model, for scale: how much does an unconstrained model move against s?
    mdl = lgb.LGBMRegressor(**BASE_L).fit(X, y)
    a = T.audit_monotone(mdl, base, s)
    rows.append(dict(seed=seed, library="LightGBM 4.7", method="none", kind="free", leaves=31,
                     worst_violation_rel=np.nanmax(a["worst"]) / mdl.predict(X[:5000]).std(),
                     n_features_violated=int(np.nansum(a["worst"] > 1e-12)),
                     max_share=np.nanmax(a["share"]), seconds=np.nan))
# A2. the JKP setting: many features, ~15% missing values, big leaves
for seed in range(2):
    r = np.random.default_rng(100 + seed)
    p30 = 30
    C = 0.3 * np.ones((p30, p30)) + 0.7 * np.eye(p30)
    X30 = norm.cdf(r.multivariate_normal(np.zeros(p30), C, size=100_000))
    m30 = (np.sin(6 * X30[:, 0]) + 8 * (X30[:, 1] - .5) * (X30[:, 2] - .5) - 2 * (X30[:, 3] - .5) ** 2
           + X30[:, 4] * np.sign(X30[:, 5] - .5) + (X30[:, 6:] - .5) @ r.normal(0, .3, p30 - 6))
    y30 = m30 + r.normal(0, 1.5, len(m30))
    X30[r.random(X30.shape) < 0.15] = np.nan
    s30 = r.choice([-1, 1], p30)
    base30 = X30[r.choice(len(X30), 40, replace=False)]
    for method in ("basic", "intermediate", "advanced"):
        prm = T.lgbm_params("mono", s30, dict(BASE_L, num_leaves=255, min_child_samples=500,
                                              n_estimators=200), method)
        t0 = time.time()
        mdl = lgb.LGBMRegressor(**prm).fit(X30, y30)
        a = T.audit_monotone(mdl, base30, s30)
        sd = mdl.predict(X30[:5000]).std()
        rows.append(dict(seed=seed, library="LightGBM 4.7", method=method, kind="mono_p30_nan15", leaves=255,
                         worst_violation_rel=np.nanmax(a["worst"]) / sd,
                         n_features_violated=int(np.nansum(a["worst"] > 1e-12)),
                         max_share=np.nanmax(a["share"]), seconds=time.time() - t0))
    prm = T.xgb_params("mono", s30, dict(BASE_X, max_depth=8, min_child_weight=500, n_estimators=200))
    t0 = time.time()
    mdl = xgb.XGBRegressor(**prm).fit(X30, y30)
    a = T.audit_monotone(mdl, base30, s30)
    rows.append(dict(seed=seed, library="XGBoost 3.2", method="hist", kind="mono_p30_nan15", leaves=255,
                     worst_violation_rel=np.nanmax(a["worst"]) / mdl.predict(X30[:5000]).std(),
                     n_features_violated=int(np.nansum(a["worst"] > 1e-12)),
                     max_share=np.nanmax(a["share"]), seconds=time.time() - t0))
A = pd.DataFrame(rows)
A.to_csv(TAB / "tree_audit_raw.csv", index=False)
S = (A.groupby(["library", "method", "kind", "leaves"])
       .agg(worst_violation_rel=("worst_violation_rel", "max"),
            features_violated=("n_features_violated", "max"),
            max_share_against=("max_share", "max"), seconds=("seconds", "mean")).reset_index())
S.to_csv(TAB / "tree_audit.csv", index=False)
print("A. monotone audit (worst wrong-way step relative to prediction sd, max over 3 seeds)")
print(S.round(4).to_string(index=False))

# ------------------------------------------------- B. two correlated value measures
# z = rank - 1/2. m = a*(zA + zB)/2 + b*(zA - zB): theme score plus a within-theme
# spread. Partial effect of B is a/2 - b (< 0 when b > a/2); the marginal (sort)
# effect of B is (a/2 + b) rho + (a/2 - b) > 0 as long as b < a (1 + rho)/(2 (1 - rho)).
rho = 0.8
L2 = np.linalg.cholesky([[1, rho], [rho, 1]])
s2 = np.array([1, 1])
TH2 = np.array(["value", "value"])


def value_pair(n, a_, b_, snr, seed):
    r = np.random.default_rng(seed)
    X = norm.cdf(r.standard_normal((n, 2)) @ L2.T)
    zA, zB = X[:, 0] - .5, X[:, 1] - .5
    m = a_ * (zA + zB) / 2 + b_ * (zA - zB)
    sd = m.std()
    m = np.sqrt(snr) * m / sd
    return X, m, m + np.sqrt(1 - snr) * r.standard_normal(n), sd


def fit_all(X, y, base=BASE_L):
    out = {k: lgb.LGBMRegressor(**T.lgbm_params(k, s2, base)).fit(X, y) for k in T.KINDS}
    Z, mono, _ = R.theme_coordinates(X, s2, TH2)
    out["theme_dir"] = lgb.LGBMRegressor(**dict(base, monotone_constraints=list(mono),
                                                monotone_constraints_method="intermediate")).fit(Z, y)
    return out


def predict(fits, kind, X):
    if kind == "theme_dir":
        return fits[kind].predict(R.theme_coordinates(X, s2, TH2)[0])
    return fits[kind].predict(X)


MODELS = [("free", "free"), ("additive", "additive"), ("mono", "mono (partial)"),
          ("additive_mono", "additive + mono"), ("theme_dir", "theme-directional")]

# B1. surfaces at a high signal-to-noise ratio, so shapes are visible
a_, b_ = 1.0, 0.8
X, m, y, sd0 = value_pair(200_000, a_, b_, 0.25, 1)
fits = fit_all(X[:150_000], y[:150_000])
marg = [float(np.cov(m, X[:, j])[0, 1]) for j in range(2)]
print(f"\nB. value pair (a={a_}, b={b_}, rho={rho}): marginal cov with truth = {np.round(marg, 5)}, "
      f"partial slopes = {[a_ / 2 + b_, a_ / 2 - b_]}")
g1 = np.linspace(0.02, 0.98, 90)
GA, GB = np.meshgrid(g1, g1)
grid = np.column_stack([GA.ravel(), GB.ravel()])
truth = a_ * ((grid[:, 0] - .5) + (grid[:, 1] - .5)) / 2 + b_ * ((grid[:, 0] - .5) - (grid[:, 1] - .5))
panels = [("truth", truth)] + [(lab, predict(fits, k, grid)) for k, lab in MODELS]
fig, axs = P.plt.subplots(2, 3, figsize=(11, 7.6), gridspec_kw=dict(hspace=0.42, wspace=0.28))
t_ = np.linspace(0, 2 * np.pi, 200)
ell = (L2 @ np.vstack([np.cos(t_), np.sin(t_)]) * np.sqrt(5.99)).T
for ax, (name, z) in zip(axs.ravel(), panels):
    z = (z - z.mean()) / (z.std() + 1e-12)
    im = ax.imshow(z.reshape(GA.shape), origin="lower", extent=(0, 1, 0, 1), cmap=P.DIVERGING,
                   vmin=-2.5, vmax=2.5, aspect="auto", interpolation="nearest")
    ax.set_title(name, loc="left")
    ax.set_xlabel("value measure A (rank)")
    ax.set_ylabel("value measure B (rank)")
    ax.grid(False)
    ax.plot(norm.cdf(ell[:, 0]), norm.cdf(ell[:, 1]), color=P.INK, lw=1.0, alpha=0.7)
fig.colorbar(im, ax=axs, shrink=0.6, label="forecast (standardised)")
fig.suptitle("Two correlated value measures: both sorts are positive, but holding A fixed a higher B is worse\n"
             "black curve: region holding 95% of stocks; red = high forecast", x=0.02, ha="left", fontsize=10.5)
P.save(fig, FIG / "01_value_pair_surfaces.png")

fig, axs = P.plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
for ax, aval in zip(axs, (0.25, 0.5, 0.75)):
    pts = np.column_stack([np.full_like(g1, aval), g1])
    for k, (kind, lab) in enumerate([("free", "free"), ("mono", "mono (partial)"),
                                      ("theme_dir", "theme-directional")]):
        z = predict(fits, kind, pts)
        ax.plot(g1, z - z.mean(), color=P.SERIES[k], label=lab)
    tz = a_ * ((aval - .5) + (g1 - .5)) / 2 + b_ * ((aval - .5) - (g1 - .5))
    tz = np.sqrt(0.25) * tz / sd0
    ax.plot(g1, tz - tz.mean(), color=P.INK, lw=1.2, ls="--", label="truth")
    ax.set_title(f"value A held at rank {aval}", loc="left")
    ax.set_xlabel("value measure B (rank)")
axs[0].set_ylabel("forecast (demeaned)")
axs[0].legend(loc="lower left")
P.save(fig, FIG / "01_value_pair_slices.png")

# B2. bias-variance sweep: hedge strength b x sample size x noise
rows = []
for snr in (0.01, 0.05):
    for n_tr in (20_000, 300_000):
        for b_ in (0.3, 0.6, 0.9, 1.2, 1.8):
            for rep in range(3):
                X, m, y, _ = value_pair(n_tr + 50_000, 1.0, b_, snr, 1000 * rep + int(100 * b_) + n_tr % 97)
                fits = fit_all(X[:n_tr], y[:n_tr], dict(BASE_L, n_estimators=200))
                mte = m[n_tr:]
                for kind, lab in MODELS:
                    f = predict(fits, kind, X[n_tr:])
                    rows.append(dict(snr=snr, n_train=n_tr, b=b_, partial_B=0.5 - b_,
                                     marginal_B=(0.5 + b_) * rho + (0.5 - b_), rep=rep, model=lab,
                                     r2_truth=1 - np.mean((mte - f) ** 2) / np.var(mte)))
SW = pd.DataFrame(rows)
SW.to_csv(TAB / "toy_value_pair_sweep_raw.csv", index=False)
SWm = SW.groupby(["snr", "n_train", "b", "partial_B", "model"]).r2_truth.mean().unstack("model")
SWm.to_csv(TAB / "toy_value_pair_sweep.csv")
print("\nB2. R^2 against the truth (1 = perfect), mean of 3 reps")
print(SWm.round(3).to_string())
fig, axs = P.plt.subplots(1, 4, figsize=(13, 3.4), sharey=True)
for ax, ((snr, n_tr), g) in zip(axs, SWm.groupby(level=["snr", "n_train"])):
    g = g.droplevel(["snr", "n_train"])
    for k, (kind, lab) in enumerate(MODELS):
        ax.plot(g.index.get_level_values("partial_B"), g[lab], marker="o", ms=4, color=P.SERIES[k], label=lab)
    ax.axvline(0, color=P.AXIS, lw=1)
    ax.set_title(f"signal R² {snr:.0%}, n = {n_tr:,}", loc="left")
    ax.set_xlabel("true partial effect of B\n(negative = theory wrong ceteris paribus)")
axs[0].set_ylabel("R² against the true expected return")
axs[0].set_ylim(bottom=max(-0.2, float(np.nanmin(SWm.values)) - 0.05))
axs[-1].legend(loc="lower left")
P.save(fig, FIG / "01_value_pair_sweep.png")

# ------------------------------------------------------------- C. real trees
# a strong within-theme hedge at high signal so the first trees split on B
X, m, y, _ = value_pair(150_000, 1.0, 1.5, 0.5, 7)
small = dict(BASE_L, n_estimators=20, num_leaves=8, max_depth=3, learning_rate=0.3, min_child_samples=2000)
names = ["value A", "value B"]
tf = lgb.LGBMRegressor(**small).fit(X, y)
tm = lgb.LGBMRegressor(**dict(small, monotone_constraints=[1, 1], monotone_constraints_method="basic")).fit(X, y)
fig, axs = P.plt.subplots(1, 2, figsize=(13, 4.0))
for ax, (mdl, ttl) in zip(axs, [(tf, "free LightGBM - first tree"), (tm, "monotone (+,+) LightGBM - first tree")]):
    P.draw_tree(ax, P.lgbm_tree_struct(mdl, 0, names), ttl, highlight="value B")
fig.text(0.02, -0.03, "Leaves coloured by value (blue low, red high); orange boxes split on value B. Free: a higher B "
         "(right branch) can get a lower forecast. Monotone: the right branch of every B split must score at least as "
         "high, so the tree cannot express the hedge and leans on A.", fontsize=8, color=P.INK2, wrap=True)
P.save(fig, FIG / "01_trees_free_vs_mono.png")

xs = dict(BASE_X, n_estimators=20, max_depth=3, learning_rate=0.3, min_child_weight=2000)
xf = xgb.XGBRegressor(**xs).fit(X, y)
xm = xgb.XGBRegressor(**T.xgb_params("mono", s2, xs)).fit(X, y)
fig, axs = P.plt.subplots(1, 2, figsize=(13, 4.0))
for ax, (mdl, ttl) in zip(axs, [(xf, "free XGBoost - first tree"), (xm, "monotone (+,+) XGBoost - first tree")]):
    P.draw_tree(ax, P.xgb_tree_struct(mdl, 0, names), ttl, highlight="value B")
P.save(fig, FIG / "01_trees_xgb_free_vs_mono.png")
json.dump({"marginal_cov_B1": marg, "rho": rho}, open(TAB / "toy_value_pair_meta.json", "w"), indent=1)
print("figures ->", FIG)
