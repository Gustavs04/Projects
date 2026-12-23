"""Monte Carlo, second part: when does theory help, as a function of the amount of data, how much of the truth theory
covers (alignment) and how many published directions are wrong?"""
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
FULL = E.cv_covariance((W / W.std()).to_numpy())
N, MAXSR = 60, 3.0
rows = []
for T in (36, 60, 120, 240, 480):
    for al in (0.0, 0.15, 0.5):
        for wrong in (0.0, 0.25, 0.5):
            if al == 0 and wrong > 0:
                continue
            rng = np.random.default_rng(7)               # same draws in every cell
            for r in range(reps):
                i = rng.choice(len(FULL), N, replace=False)
                S = FULL[np.ix_(i, i)]; s = np.sqrt(np.diag(S)); S = S / np.outer(s, s)
                one = np.ones(N)
                u = rng.normal(size=N); u -= one * (one @ S @ u) / (one @ S @ one)
                w = np.sqrt(al) * one / np.sqrt(one @ S @ one) + np.sqrt(1 - al) * u / np.sqrt(u @ S @ u)
                w *= MAXSR / np.sqrt(12)
                X = S @ w + rng.normal(size=(T, N)) @ np.linalg.cholesky(S).T
                q = np.where(rng.random(N) < wrong, -1.0, 1.0)      # what the literature claims
                sc = X.std(0) * q
                ww, H, *_ = B.weights(X / sc, None, ["T", "M", "R", "R+", "A"])
                for m, v in ww.items():
                    h = v / sc
                    d = h @ S @ h
                    rows.append((T, al, wrong, r, m, np.sqrt(12) * (h @ S @ w) / np.sqrt(d) if d > 0 else 0.0))
R = pd.DataFrame(rows, columns=["T", "align", "wrong", "rep", "model", "sharpe"])
R.to_parquet(OUT / "simulation_mechanism_raw.parquet")
S = R.groupby(["align", "wrong", "T", "model"]).sharpe.mean().unstack("model")
piv = R.pivot_table(index=["align", "wrong", "T", "rep"], columns="model", values="sharpe")
g = piv["A"] - piv["R"]; h = piv["R+"] - piv["R"]
S["A-R"] = g.groupby(level=[0, 1, 2]).mean(); S["se"] = g.groupby(level=[0, 1, 2]).std() / np.sqrt(reps)
S["R+-R"] = h.groupby(level=[0, 1, 2]).mean()
S.to_csv(OUT / "simulation_mechanism.csv"); print(S.round(3).to_string())
