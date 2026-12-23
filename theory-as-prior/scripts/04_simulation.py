"""Monte Carlo with known truth, calibrated to the covariance of the US predictors.

Question 1: which covariance estimate makes the empirical-Bayes machinery reliable when N is close to T?
Question 2: when does theory help, as a prior and as a constraint?"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from theoryprior import backtest as B, data as D, estimators as E

OUT = ROOT / "outputs" / "tables"
reps = int(sys.argv[1]) if len(sys.argv) > 1 else 200
P, doc = D.load_cz()
W = P.loc["2003-01":"2022-12"]
W = W.loc[:, W.notna().all()]
rng = np.random.default_rng(1)
FULL = E.cv_covariance((W / W.std()).to_numpy())
MAXSR = 3.0                                         # annual Sharpe ratio of the true tangency portfolio


def truth(N, align):
    """Random subset of predictors; SDF weights w = c 1 + u scaled so that cos^2(w, 1) in the Sigma metric = align."""
    i = rng.choice(len(FULL), N, replace=False)
    S = FULL[np.ix_(i, i)]
    s = np.sqrt(np.diag(S)); S = S / np.outer(s, s)
    one = np.ones(N)
    u = rng.normal(size=N)
    u -= one * (one @ S @ u) / (one @ S @ one)       # orthogonal to the theory portfolio
    w = np.sqrt(align) * one / np.sqrt(one @ S @ one) + np.sqrt(1 - align) * u / np.sqrt(u @ S @ u)
    w *= MAXSR / np.sqrt(12)
    return S, w


rows = []
METH = ["T", "M", "M+", "R", "R+", "A"]
grid = [(240, n, a) for n in (20, 60, 150) for a in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)] + \
       [(t, 60, 0.25) for t in (120, 480, 960)]
for T, N, al in grid:
    for r in range(reps):
        S, w = truth(N, al)
        C = np.linalg.cholesky(S)
        X = S @ w + rng.normal(size=(T, N)) @ C.T
        sc = X.std(0)
        for cov in ("sample", "nls", "cv"):
            ww, H, *_ = B.weights(X / sc, None, METH, cov=cov)
            for m, v in ww.items():
                h = v / sc
                rows.append((T, N, al, cov, m, np.sqrt(12) * (h @ S @ w) / np.sqrt(h @ S @ h)))
        if r < reps // 4:
            ww, *_ = B.weights(X / sc, None, ["R", "A"], tuning="cv")
            for m, v in ww.items():
                h = v / sc
                rows.append((T, N, al, "cv + CV penalty", m, np.sqrt(12) * (h @ S @ w) / np.sqrt(h @ S @ h)))
    print(T, N, al, flush=True)
R = pd.DataFrame(rows, columns=["T", "N", "align", "cov", "model", "sharpe"])
R.to_parquet(OUT / "simulation_raw.parquet")
S = R.groupby(["T", "N", "align", "cov", "model"]).sharpe.mean().unstack("model")
S.to_csv(OUT / "simulation.csv")
print(S.round(2).to_string())
