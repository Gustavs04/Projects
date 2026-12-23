"""Replicate Kozak, Nagel and Santosh (2020) from the authors' own data before using their estimator.
Published: OOS cross-sectional R2 about 30% at kappa about 0.30 (3-fold CV, 50 anomalies, daily, 1963-2017);
withheld sample 2005-2017: CAPM alpha 12.35% (s.e. 5.26), FF6 alpha 8.71% (4.94)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd

from theoryprior import data as D

OUT = Path(__file__).resolve().parents[1] / "outputs" / "tables"
F, mkt = D.load_kns(daily=True, signed=False)
ok = F.notna().all(axis=1)
F, mkt = F[ok], mkt[ok]
print(f"{F.shape[1]} anomalies after the authors' 20% missing rule, {len(F)} days {F.index[0]:%Y-%m-%d}..{F.index[-1]:%Y-%m-%d}")


def beta(R, m):
    X = np.column_stack([np.ones(len(m)), m])
    return np.linalg.lstsq(X, R, rcond=None)[0][1]


def regcov(R):                       # the authors' covariance regularisation
    X = np.cov(R.T)
    T, n = R.shape
    a = n / (n + T)
    return a * np.trace(X) / n * np.eye(n) + (1 - a) * X


def fit(R, m, folds=3, grid=100):
    """R demarketed; returns kappa grid, CV R2 and penalties for the full training sample."""
    T, n = R.shape
    X = regcov(R)
    k = np.logspace(np.log10(4), np.log10(0.01), grid)
    pen = 252 * np.trace(X) / T / k ** 2
    s = T // folds
    r2 = np.zeros((folds, grid))
    for i in range(folds):
        te = np.arange(s * i, s * (i + 1) if i < folds - 1 else T)
        tr = np.setdiff1d(np.arange(T), te)
        A, y, B, z = regcov(R[tr]), R[tr].mean(0), regcov(R[te]), R[te].mean(0)
        for j, g in enumerate(pen / (1 - 1 / folds)):
            b = np.linalg.solve(A + g * np.eye(n), y)
            e = B @ b - z
            r2[i, j] = 1 - e @ e / (z @ z)
    return k, r2.mean(0), pen


R0, m = F.to_numpy(), mkt.to_numpy()
R = R0 - np.outer(m, beta(R0, m))
k, r2, _ = fit(R, m)
j = r2.argmax()
print(f"full sample: max CV R2 = {r2[j]:.3f} at kappa = {k[j]:.2f}   (published: about 0.30 at about 0.30)")

tr = F.index < "2005-01-01"
bt = beta(R0[tr], m[tr])
R = R0 - np.outer(m, bt)
k2, r22, pen = fit(R[tr], m[tr])
g = pen[r22.argmax()]
b = np.linalg.solve(regcov(R[tr]) + g * np.eye(R.shape[1]), R[tr].mean(0))
p = R[~tr] @ b
mo = m[~tr]
p = p / p.std(ddof=1) * mo.std(ddof=1)
ff = D.load_ff_daily().reindex(F.index[~tr])
rows = []
for nm, X in [("CAPM", mo[:, None]), ("FF6", np.column_stack([ff["Mkt-RF"], ff[["SMB", "HML", "RMW", "CMA", "Mom"]]]))]:
    Z = np.column_stack([np.ones(len(p)), X])
    q, *_ = np.linalg.lstsq(Z, p, rcond=None)
    e = p - Z @ q
    se = np.sqrt(e @ e / (len(p) - Z.shape[1]) * np.linalg.inv(Z.T @ Z)[0, 0])
    rows.append((nm, 25200 * q[0], 25200 * se))
    print(f"withheld 2005-2017 {nm}: alpha {25200 * q[0]:.2f}% (s.e. {25200 * se:.2f})")
pd.DataFrame(rows, columns=["benchmark", "alpha", "se"]).assign(published=[12.35, 8.71], published_se=[5.26, 4.94]).to_csv(OUT / "kns_replication.csv", index=False)
pd.DataFrame({"kappa": k, "cv_r2": r2}).to_csv(OUT / "kns_cv_curve.csv", index=False)
print("withheld-sample Sharpe", np.sqrt(252) * p.mean() / p.std(ddof=1), "kappa pre-2005", k2[r22.argmax()])
