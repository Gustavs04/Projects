"""Stock-level SDF portfolios: f(characteristics) is the weight of a stock, the portfolio return is
R_t = (1/N_t) sum_i f(x_it) r_it+1, and f is chosen to minimise sum_t (1 - R_t)^2 + penalty (maximum Sharpe ratio;
Britten-Jones 1999; Kelly, Malamud and co-authors). Theory enters as an unpenalised portfolio (F2/F3)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import ROOT

SIGNS = Path(__file__).with_name("stock_signs.csv")
LABELS = ["R1M_Usd", "R3M_Usd", "R6M_Usd", "R12M_Usd"]


def load_panel(clip=1.0):
    """Public panel of Coqueret and Guida. Returns list of months: dict(date, X in [-.5, .5], r demeaned, ids).
    `R1M_Usd` at date t is the return over the following month. Returns above `clip` (100%) are cut."""
    d = pd.read_parquet(ROOT / "stock" / "data_ml.parquet").sort_values(["date", "stock_id"])
    d["date"] = pd.to_datetime(d["date"])
    names = [c for c in d.columns if c not in LABELS + ["stock_id", "date"]]
    out, cut = [], 0
    for dt, g in d.groupby("date"):
        g = g[g["R1M_Usd"].notna()]
        X = g[names].to_numpy(np.float32)
        X = np.nan_to_num(X, nan=0.5) - 0.505
        r = g["R1M_Usd"].to_numpy(float)
        cut += int((r > clip).sum())
        r = np.minimum(r, clip)
        out.append(dict(date=dt, X=X, r=r - r.mean(), raw=r, id=g["stock_id"].to_numpy()))
    return out, names, cut


def load_jkp_panel(folder, start=1980, end=2025, sizes=("small", "large", "mega"), clip=1.0):
    """US stock panel of Jensen, Kelly and Pedersen from WRDS, read from yearly files raw_YYYY.parquet with columns eom, id,
    size_grp, ret_exc_lead1m and the 153 characteristics. Characteristics become within-month ranks in [-.5, .5]; missing
    values become 0, the median. Nano and micro caps are left out by default."""
    meta = pd.read_csv(Path(__file__).with_name("jkp_factor_meta.csv"))
    out, cut, names = [], 0, None
    for y in range(start, end + 1):
        f = Path(folder) / f"raw_{y}.parquet"
        if not f.exists():
            continue
        d = pd.read_parquet(f)
        d["eom"] = pd.to_datetime(d["eom"])
        names = [c for c in meta["char"] if c in d.columns] if names is None else names
        d = d[d["ret_exc_lead1m"].notna() & d["size_grp"].isin(sizes)].drop_duplicates(["eom", "id"])
        for dt, g in d.groupby("eom"):
            if len(g) < 100:
                continue
            X = (g[names].rank(pct=True) - 0.5).fillna(0.0).to_numpy(np.float32)
            r = g["ret_exc_lead1m"].to_numpy(float)
            cut += int((r > clip).sum())
            r = np.minimum(r, clip)
            out.append(dict(date=dt, X=X, r=r - r.mean(), raw=r, id=g["id"].to_numpy()))
    return out, names, cut


def signs(names, before=None, table=None):
    """Vector of published directions (0 where the literature gives none, or not yet). table: "jkp" or None."""
    if table == "jkp":
        s = pd.read_csv(Path(__file__).with_name("jkp_factor_meta.csv")).rename(columns={"direction": "sign", "pub_year": "year"})
        s["year"] = s["year"].fillna(2023)
        s = s.set_index("char")
    else:
        s = pd.read_csv(SIGNS).set_index("char")
    if before is not None:
        s = s[s["year"] < before]
    return np.array([s["sign"].get(c, 0) for c in names], float)


def managed(panel, phi):
    """T x P matrix of managed portfolio returns (1/sqrt(N)) phi(X)' r (phi returns N x P)."""
    return np.stack([phi(m["X"]).T @ m["r"] / len(m["r"]) for m in panel])


class RFF:
    """Random Fourier features (Rahimi and Recht 2007; Didisheim, Ke, Kelly and Malamud 2023): sin and cos of random
    projections, so a linear model on them approximates a very wide one-layer network."""

    def __init__(self, K, P, scales=(0.125, 0.25, 0.5), seed=0):
        r = np.random.default_rng(seed)
        self.W = (r.normal(size=(K, P // 2)) * r.choice(scales, P // 2)).astype(np.float32)

    def __call__(self, X):
        Z = X @ self.W
        return np.hstack([np.sin(Z), np.cos(Z)])


def dual_ridge(F, z=None, grid=np.logspace(-4, 4, 33)):
    """min_{c, theta} sum_t (1 - c z_t - F_t theta)^2 + lam |theta|^2 for P possibly much larger than T.

    F is scaled so that trace(FF') = T. The penalty is chosen by exact leave-one-month-out errors. Returns the dual
    vector alpha (theta = F' alpha on scaled F), c, the chosen penalty and the scale."""
    T = len(F)
    y = np.ones(T)
    K = F @ F.T
    sc = np.trace(K) / T
    K = K / sc
    d, Q = np.linalg.eigh(K)
    best = None
    for lam in grid:
        G = (Q / (d + lam)) @ Q.T
        if z is None:
            A, c = G, 0.0
            a = G @ y
        else:
            Gz = G @ z
            den = z @ Gz
            c = float(Gz @ y / den)
            if c <= 0:                                        # theory is never used against itself
                A, c = G, 0.0
            else:
                A = G - np.outer(Gz, Gz) / den
            a = A @ y
        e = a / np.diag(A)                                    # leave-one-out residuals
        loss = float(np.mean(e ** 2))
        if best is None or loss < best[0]:
            best = (loss, lam, a / sc, c)
    return dict(loo=best[0], lam=best[1], alpha=best[2], c=best[3])
