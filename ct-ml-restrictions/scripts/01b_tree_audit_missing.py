"""Experiment 1b - isolate the source of monotonicity violations in LightGBM.

30 features, 255 leaves, 100k rows, 15% missing values. Compares the three
LightGBM constraint methods with LightGBM's missing-value handling on and off,
and with/without missing values (2 seeds), then repeats basic vs intermediate
over 8 seeds. Outputs tree_audit_nan_isolation.csv, tree_audit_intermediate_seeds.csv.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import norm

from ctml.config import TAB, ensure_dirs
from ctml.models import trees as T

ensure_dirs()
BASE_L = dict(n_estimators=200, learning_rate=0.05, num_leaves=255, min_child_samples=500,
              verbose=-1, n_jobs=4, deterministic=True, force_row_wise=True, random_state=0)


def data(seed, nan_first=False):
    r = np.random.default_rng(100 + seed)
    p = 30
    C = 0.3 * np.ones((p, p)) + 0.7 * np.eye(p)
    X = norm.cdf(r.multivariate_normal(np.zeros(p), C, size=100_000))
    m = (np.sin(6 * X[:, 0]) + 8 * (X[:, 1] - .5) * (X[:, 2] - .5) - 2 * (X[:, 3] - .5) ** 2
         + X[:, 4] * np.sign(X[:, 5] - .5) + (X[:, 6:] - .5) @ r.normal(0, .3, p - 6))
    y = m + r.normal(0, 1.5, len(m))
    return X, y, r


rows = []
for seed in range(2):
    X, y, r = data(seed)
    s = r.choice([-1, 1], X.shape[1])
    Xn = X.copy()
    Xn[r.random(X.shape) < 0.15] = np.nan
    for lab, Xf in (("no NaN", X), ("15% NaN", Xn)):
        base = Xf[r.choice(len(Xf), 40, replace=False)]
        base_full = X[r.choice(len(X), 40, replace=False)]
        for method in ("basic", "intermediate", "advanced"):
            for use_missing in (True, False):
                mdl = lgb.LGBMRegressor(**T.lgbm_params("mono", s, dict(BASE_L, use_missing=use_missing), method)).fit(Xf, y)
                sd = mdl.predict(X[:5000]).std()
                a, b = T.audit_monotone(mdl, base, s), T.audit_monotone(mdl, base_full, s)
                rows.append(dict(seed=seed, data=lab, method=method, use_missing=use_missing,
                                 worst_rel_nanbase=np.nanmax(a["worst"]) / sd,
                                 worst_rel_fullbase=np.nanmax(b["worst"]) / sd,
                                 n_feat=int(np.nansum(a["worst"] > 1e-12))))
D = pd.DataFrame(rows)
D.to_csv(TAB / "tree_audit_nan_isolation.csv", index=False)
print(D.groupby(["data", "method", "use_missing"])[["worst_rel_nanbase", "worst_rel_fullbase", "n_feat"]].max().round(4))

rows = []
for seed in range(8):
    X, y, r = data(seed)
    X[r.random(X.shape) < 0.15] = np.nan
    s = r.choice([-1, 1], X.shape[1])
    base = X[r.choice(len(X), 40, replace=False)]
    for method in ("basic", "intermediate"):
        for use_missing in (True, False):
            mdl = lgb.LGBMRegressor(**T.lgbm_params("mono", s, dict(BASE_L, use_missing=use_missing), method)).fit(X, y)
            a = T.audit_monotone(mdl, base, s)
            sd = mdl.predict(X[:5000][~np.isnan(X[:5000]).any(1)]).std()
            rows.append(dict(seed=seed, method=method, use_missing=use_missing,
                             worst_rel=np.nanmax(a["worst"]) / sd, n_feat=int(np.nansum(a["worst"] > 1e-12))))
D = pd.DataFrame(rows)
D.to_csv(TAB / "tree_audit_intermediate_seeds.csv", index=False)
print(D.pivot_table(index="seed", columns=["method", "use_missing"], values="worst_rel").round(4))
