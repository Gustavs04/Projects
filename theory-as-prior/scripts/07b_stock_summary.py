"""One table for all stock-level models: Sharpe ratio, standard error, difference with the free version of the same model."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd

from theoryprior import inference as I

OUT = ROOT / "outputs" / "tables"
PRE = "wrds_stock" if "--wrds" in sys.argv else "stock"
S = {}
f = OUT / f"{PRE}_trees_returns.pkl"
if f.exists():
    x = pd.read_pickle(f); S["Boosted trees"] = x.rename(columns={"residual": "anchored"})
for part in ("mlp", "transformer"):                                          # join runs that were split by years
    q = sorted(OUT.glob(f"{PRE}_{part}_returns_[0-9]*.pkl"))
    if q:
        x = pd.concat([pd.read_pickle(f) for f in q]).sort_index(); assert not x.index.duplicated().any()
        x.to_pickle(OUT / f"{PRE}_{part}_returns.pkl")
        pd.concat([pd.read_csv(f) for f in sorted(OUT.glob(f"{PRE}_{part}_log_[0-9]*.csv"))]).to_csv(OUT / f"{PRE}_{part}_log.csv", index=False)
for part, n in (("mlp", "Neural network"), ("transformer", "Transformer")):
    f = OUT / f"{PRE}_{part}_returns.pkl"
    if f.exists():
        x = pd.read_pickle(f); S[n] = x.T.groupby(level=0).mean().T            # average over seeds, as in Gu, Kelly and Xiu
f = OUT / f"{PRE}_features_returns.pkl"
if f.exists():
    x = pd.read_pickle(f); y = {}
    for P in (93, 10000):
        for m, k in (("R", "free"), ("A", "anchored")):
            y[P, k] = x.xs(m, axis=1, level=3)[P].xs(120, axis=1, level=1).mean(axis=1)
    S["Linear"] = pd.DataFrame({k: v for (P, k), v in y.items() if P == 93}); S["10,000 random features"] = pd.DataFrame({k: v for (P, k), v in y.items() if P == 10000})
rows = []
for n, x in S.items():
    for m in x:
        d = I.sharpe_diff(x[m], x["free"]) if m != "free" else (np.nan,) * 3
        rows.append({"model": n, "mode": m, "months": len(x), "sharpe": I.sharpe(x[m]), "se": I.sharpe_se(x[m]), "diff": d[0], "se_diff": d[1], "t": d[2],
                     "corr_free": x[m].corr(x["free"])})
X = pd.DataFrame(rows); X.to_csv(OUT / f"{PRE}_models.csv", index=False); print(X.round(2).to_string())
