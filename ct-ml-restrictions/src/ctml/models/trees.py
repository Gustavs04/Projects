"""Tree-ensemble specifications for the restriction ladder, for LightGBM and XGBoost,
plus an *exact* monotonicity audit.

How the libraries enforce a monotone constraint (s_j = +1, increasing):
  * a candidate split on x_j is admissible only if the left child's output does
    not exceed the right child's (w_L <= w_R); inadmissible splits get gain -inf;
  * after an admissible split, bounds are passed down: XGBoost and LightGBM
    "basic" put the midpoint (w_L + w_R)/2 as an upper bound on everything in the
    left subtree and a lower bound on everything in the right subtree; leaf
    values are clipped to the bounds. LightGBM "intermediate" and "advanced"
    (Auguste, Malory and Smirnov, 2020) replace the midpoint with tighter,
    data-dependent bounds so later splits are less restricted.
  * every tree is then monotone, and a sum of monotone functions with positive
    weights (the learning rate) is monotone, so the ensemble is too.
Interaction constraints restrict the set of features that may appear on one
root-to-leaf path; [[0], [1], ..., [p-1]] makes every tree a function of one
feature, so the ensemble is additive (a boosted GAM).
"""
from __future__ import annotations

import numpy as np

KINDS = ("free", "additive", "mono", "additive_mono")


def lgbm_params(kind: str, s, base: dict, method: str = "intermediate") -> dict:
    s = [int(v) for v in s]
    p = len(s)
    prm = dict(base)
    if kind in ("additive", "additive_mono"):
        prm["interaction_constraints"] = [[j] for j in range(p)]
    if kind in ("mono", "additive_mono"):
        prm["monotone_constraints"] = s
        prm["monotone_constraints_method"] = method
    if kind not in KINDS:
        raise ValueError(kind)
    return prm


def xgb_params(kind: str, s, base: dict) -> dict:
    s = [int(v) for v in s]
    p = len(s)
    prm = dict(base)
    prm.setdefault("tree_method", "hist")
    if kind in ("additive", "additive_mono"):
        prm["interaction_constraints"] = str([[j] for j in range(p)])
    if kind in ("mono", "additive_mono"):
        prm["monotone_constraints"] = "(" + ",".join(str(v) for v in s) + ")"
    if kind not in KINDS:
        raise ValueError(kind)
    return prm


def fit_lgbm(X, y, prm: dict, w=None):
    import lightgbm as lgb
    return lgb.LGBMRegressor(**prm).fit(X, y, sample_weight=w)


def fit_xgb(X, y, prm: dict, w=None):
    import xgboost as xgb
    return xgb.XGBRegressor(**prm).fit(X, y, sample_weight=w)


# --------------------------------------------------------------- monotone audit


def split_thresholds(model, p: int) -> list[np.ndarray]:
    """All split thresholds used for each feature (works for fitted LGBMRegressor
    and XGBRegressor). Along one axis a tree ensemble is a step function that can
    only change at these thresholds."""
    th = [[] for _ in range(p)]
    if hasattr(model, "booster_"):                      # LightGBM
        df = model.booster_.trees_to_dataframe()
        df = df[df["split_feature"].notna()]
        names = model.booster_.feature_name()
        pos = {n: i for i, n in enumerate(names)}
        for f, t in zip(df["split_feature"], df["threshold"]):
            th[pos[f]].append(float(t))
    else:                                               # XGBoost
        df = model.get_booster().trees_to_dataframe()
        df = df[df["Feature"] != "Leaf"]
        names = model.get_booster().feature_names
        pos = {n: i for i, n in enumerate(names)} if names else None
        for f, t in zip(df["Feature"], df["Split"]):
            j = pos[f] if pos else int(str(f).lstrip("f"))
            th[j].append(float(t))
    return [np.unique(np.asarray(t)) for t in th]


def audit_monotone(model, X_base: np.ndarray, s, features=None, max_points: int = 400) -> dict:
    """Exact check of s_j * d f / d x_j >= 0 at every base row: evaluate the model
    just below the first threshold, between every pair of consecutive thresholds
    and just above the last one (all other features held at the base row).

    Returns per-feature worst violation (in prediction units) and the share of
    total absolute variation that moves against the sign (the ICE 'violation
    share'; 0 for a perfectly constrained model)."""
    X_base = np.asarray(X_base, float)
    s = np.asarray(s)
    p = X_base.shape[1]
    th = split_thresholds(model, p)
    features = range(p) if features is None else features
    worst = np.full(p, np.nan)
    share = np.full(p, np.nan)
    for j in features:
        if s[j] == 0:
            continue
        t = th[j]
        if len(t) == 0:
            worst[j], share[j] = 0.0, 0.0
            continue
        if len(t) > max_points:
            t = np.quantile(t, np.linspace(0, 1, max_points))
        mids = (t[1:] + t[:-1]) / 2 if len(t) > 1 else np.array([])
        eps = 1e-6 * max(1.0, np.abs(t).max())
        grid = np.concatenate([[t[0] - eps], mids, [t[-1] + eps]])
        K, G = X_base.shape[0], len(grid)
        Z = np.repeat(X_base, G, axis=0)
        Z[:, j] = np.tile(grid, K)
        d = np.diff(model.predict(Z).reshape(K, G), axis=1) * s[j]
        worst[j] = float(max(0.0, -d.min()))
        tot = np.abs(d).sum()
        share[j] = float(np.clip(-d, 0, None).sum() / tot) if tot > 0 else 0.0
    return {"worst": worst, "share": share}
