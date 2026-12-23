"""Stock-level SDFs: complexity curve with random features, neural SDFs, transformer, boosted trees.

usage: 06_stock_level.py features | mlp [seeds] | transformer [seeds] | trees     public panel (Coqueret and Guida)
       add  --wrds FOLDER                                                        JKP panel, yearly files raw_YYYY.parquet

Window 120 months, refitted every January. The public panel suffers from survivorship bias, so its results compare methods
and do not measure attainable profits. Out of sample: 2009 to March 2019 (public), 1990 to 2025 (WRDS)."""
import sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from theoryprior import inference as I, stock as K

OUT = ROOT / "outputs" / "tables"
WRDS = None
if "--wrds" in sys.argv:
    i = sys.argv.index("--wrds"); WRDS = sys.argv[i + 1]; del sys.argv[i:i + 2]
part = sys.argv[1]
TAB = "jkp" if WRDS else None
PRE = "wrds_stock" if WRDS else "stock"
YEARS = None                                                 # --years 2009-2013 runs a part; parts are joined by 07b_stock_summary.py
if "--years" in sys.argv:
    i = sys.argv.index("--years"); YEARS = [int(v) for v in sys.argv[i + 1].split("-")]; del sys.argv[i:i + 2]
panel, names, cut = K.load_jkp_panel(WRDS) if WRDS else K.load_panel()
dates = pd.DatetimeIndex([m["date"] for m in panel])
Kc = len(names)
print(len(panel), "months", dates[0].date(), dates[-1].date(), Kc, "characteristics; returns above 100% cut:", cut, flush=True)
FX = K.managed(panel, lambda X: X)                              # characteristic portfolios, T x 93
starts = [i for i, d in enumerate(dates) if d.month == 1 and d.year >= (1990 if WRDS else 2009)]

if YEARS:
    starts = [p for p in starts if YEARS[0] <= dates[p].year <= YEARS[1]]


def theory(p, w, flip=None):
    """Equal-risk combination of the characteristics whose direction was published before the estimation date.
    Returns coefficient vector b (score = X b) with the theory portfolio at unit volatility in the window."""
    s = K.signs(names, before=dates[p].year, table=TAB)
    if flip is not None:
        s = s * flip
    v = FX[p - w:p].std(0)
    b = np.where(s != 0, s / v, 0.0)
    return b / (FX[p - w:p] @ b).std()


if part == "features":
    rows, ret = [], {}
    rng = np.random.default_rng(0)
    for P, seeds in [(0, 1), (10, 10), (30, 10), (100, 10), (300, 5), (1000, 5), (3000, 3), (10000, 2)]:
        for sd in range(seeds):
            t0 = time.time()
            F = FX if P == 0 else K.managed(panel, K.RFF(Kc, P, seed=100 + sd))
            for w in (36, 60, 120):
                res = {"T": [], "R": [], "A": [], "placebo": []}
                cs, lam = [], []
                for p in starts:
                    e = min(p + 12, len(panel))
                    b = theory(p, w)
                    z, zo = FX[p - w:p] @ b, FX[p:e] @ b
                    G = F[p - w:p]
                    res["T"] += list(zo)
                    for m, zz in (("R", None), ("A", z)):
                        h = K.dual_ridge(G, zz)
                        x = F[p:e] @ (G.T @ h["alpha"]) + (0 if zz is None else h["c"] * zo)
                        res[m] += list(x / np.sqrt(max(h["loo"], 1e-12)))
                        if zz is not None:
                            cs.append(h["c"]); lam.append(h["lam"])
                    if sd == 0:
                        fl = [np.random.default_rng(1000 + j).choice([-1.0, 1.0], Kc) for j in range(200)]
                        pl = []
                        for f in fl:
                            bb = theory(p, w, f)
                            h = K.dual_ridge(G, FX[p - w:p] @ bb, grid=np.logspace(-4, 4, 17))
                            pl.append((F[p:e] @ (G.T @ h["alpha"]) + h["c"] * (FX[p:e] @ bb)) / np.sqrt(h["loo"]))
                        res["placebo"].append(np.array(pl).T)
                r = {m: np.array(v) for m, v in res.items() if m != "placebo"}
                q = dict(P=P if P else Kc, kind="linear" if P == 0 else "random features", seed=sd, window=w, **{m: I.sharpe(v) for m, v in r.items()},
                         diff=I.sharpe_diff(r["A"], r["R"])[0], t=I.sharpe_diff(r["A"], r["R"])[2], c=np.mean(cs))
                if sd == 0:
                    pp = np.concatenate(res["placebo"]); sr = np.sqrt(12) * pp.mean(0) / pp.std(0, ddof=1)
                    q.update(placebo=sr.mean(), beaten=(sr < q["A"]).mean())
                rows.append(q)
                for m, v in r.items():
                    ret[(q["P"], sd, w, m)] = v
            print(P, sd, f"{time.time() - t0:.0f}s", flush=True)
    X = pd.DataFrame(rows); X.to_csv(OUT / f"{PRE}_features.csv", index=False)
    pd.DataFrame(ret, index=dates[starts[0]:]).to_pickle(OUT / f"{PRE}_features_returns.pkl")
    print(X.groupby(["window", "P"])[["T", "R", "A", "diff", "t", "c", "placebo", "beaten"]].mean().round(2).to_string())

if part in ("mlp", "transformer"):
    import torch
    from theoryprior import nets as N
    torch.set_num_threads(int(__import__("os").environ.get("OMP_NUM_THREADS", 2)))
    w, seeds = 120, int(sys.argv[2]) if len(sys.argv) > 2 else 3
    make = (lambda: N.MLP(Kc)) if part == "mlp" else (lambda: N.Transformer(Kc))
    kw = dict(val=24) if part == "mlp" else dict(val=24, epochs=60, patience=10, pre_epochs=20, sub=600)
    log, ret = [], {m: {s: [] for s in range(seeds)} for m in ("free", "anchored", "pretrained")}
    for p in starts:
        e = min(p + 12, len(panel))
        b = theory(p, w)
        sc = lambda X: (X @ b).astype(np.float32)
        lev = N.leverage(panel[p - w:p], sc)
        D = N.pad(panel[p - w:p], sc, lev); O = N.pad(panel[p:e], sc, lev)
        for m in ret:
            for s in range(seeds):
                t0 = time.time()
                net, c, h = N.train(make, D, mode=m, seed=s, **kw)
                with torch.no_grad():
                    x = (c * N.port(O[3], O[1], O[2]) + N.port(net(O[0], O[2]), O[1], O[2])).cpu().numpy()
                    vi = slice(w - kw["val"], w)
                    xv = (c * N.port(D[3][vi], D[1][vi], D[2][vi]) + N.port(net(D[0][vi], D[2][vi]), D[1][vi], D[2][vi])).cpu().numpy()
                ret[m][s] += list(x)
                log.append(dict(year=dates[p].year, mode=m, seed=s, sec=time.time() - t0, val_sd=xv.std(), **h))
        print(dates[p].year, pd.DataFrame(log).query(f"year=={dates[p].year}").groupby("mode")[["val_loss", "stopped", "sec"]].mean().round(2).to_dict("index"), flush=True)
    R = pd.DataFrame({(m, s): v for m, q in ret.items() for s, v in q.items()}, index=dates[starts[0]:min(starts[-1] + 12, len(panel))])
    tag = f"_{YEARS[0]}" if YEARS else ""
    R.to_pickle(OUT / f"{PRE}_{part}_returns{tag}.pkl"); pd.DataFrame(log).to_csv(OUT / f"{PRE}_{part}_log{tag}.csv", index=False)
    ens = R.T.groupby(level=0).mean().T
    print({m: round(I.sharpe(ens[m]), 2) for m in ens}, {m: [round(I.sharpe(R[(m, s)]), 2) for s in range(seeds)] for m in ens})

if part == "trees":
    import lightgbm as lgb
    from theoryprior import debiased as B
    w = 120
    par = dict(objective="regression", learning_rate=0.03, num_leaves=16, min_data_in_leaf=500, feature_fraction=0.3, bagging_fraction=0.7,
               bagging_freq=1, lambda_l2=10.0, num_threads=int(__import__("os").environ.get("OMP_NUM_THREADS", 2)), verbosity=-1, seed=0, deterministic=True, force_col_wise=True)
    MOD = ["theory", "free", "monotone", "residual"]
    TAUS = (0.001, 0.0025, 0.005, 0.01)                      # smoothing in units of monthly return; 0.001 as in Barendse and Cheng
    hard, std, deb, ics, info = {m: [] for m in MOD}, {(m, t): [] for m in MOD for t in TAUS}, {(m, t): [] for m in MOD for t in TAUS}, {m: [] for m in MOD}, []

    def boost(X, y, val, mono=None):
        q = dict(par)
        if mono is not None:
            q.update(monotone_constraints=[int(v) for v in mono], monotone_constraints_method="basic")
        tr, va = lgb.Dataset(X[~val], y[~val]), lgb.Dataset(X[val], y[val])
        b = lgb.train(q, tr, 500, valid_sets=[va], callbacks=[lgb.early_stopping(30, verbose=False)])
        return b, max(b.best_iteration, 1)
    for p in starts:
        e = min(p + 12, len(panel))
        s = K.signs(names, before=dates[p].year, table=TAB)
        ms = panel[p - w:p]
        X = np.vstack([m["X"] for m in ms]); y = np.concatenate([m["r"] for m in ms])
        val = np.concatenate([np.full(len(m["r"]), t >= w - 24) for t, m in enumerate(ms)])
        score = lambda A: A @ s / (s != 0).sum()
        z = score(X); z0 = z - z.mean()
        beta = max(float(z0 @ y / (z0 @ z0)), 0.0)           # theory is never used against itself
        f = {}
        b, n = boost(X, y, val); f["free"] = lambda A, b=b, n=n: b.predict(A, num_iteration=n)
        n1 = n
        b, n = boost(X, y, val, s); f["monotone"] = lambda A, b=b, n=n: b.predict(A, num_iteration=n)
        n2 = n
        f["theory"] = lambda A, c=max(beta, 1e-3): c * score(A)
        c = beta                                             # Francke and van de Minne: structural fit, boosting on the residual, repeat
        for it in range(3):
            b, n = boost(X, y - c * z, val)
            c = max(float(z0 @ (y - b.predict(X, num_iteration=n)) / (z0 @ z0)), 0.0)
        f["residual"] = lambda A, b=b, n=n, c=c: c * score(A) + b.predict(A, num_iteration=n)
        info.append(dict(year=dates[p].year, beta=beta, c=c, n_free=n1, n_mono=n2, n_res=n))
        ids = {}
        for m in panel[p:e]:
            for i in m["id"]:
                ids.setdefault(i, len(ids))
        for k in MOD:
            E = np.zeros((w, len(ids)))
            for t, m in enumerate(ms):
                u = m["r"] - f[k](m["X"])
                j = np.array([ids.get(i, -1) for i in m["id"]]); ok = j >= 0
                E[t, j[ok]] = u[ok]
            for m in panel[p:e]:
                g = f[k](m["X"]); g = g - g.mean()
                g = g + 1e-9 * np.arange(len(g))             # ties
                o = g.argsort().argsort(); q = len(g) // 10
                hard[k].append(m["r"][o >= len(g) - q].mean() - m["r"][o < q].mean())
                for t in TAUS:
                    a, d = B.moments(g, m["r"], E[:, [ids[i] for i in m["id"]]], tau=t)
                    std[k, t].append(a); deb[k, t].append(d)
                ics[k].append(np.corrcoef(o, m["r"].argsort().argsort())[0, 1])
        print(info[-1], flush=True)
    H = pd.DataFrame(hard, index=dates[starts[0]:])
    H.to_pickle(OUT / f"{PRE}_trees_returns.pkl"); pd.DataFrame(info).to_csv(OUT / f"{PRE}_trees_log.csv", index=False)
    rows = []
    for k in MOD:
        d = I.sharpe_diff(H[k], H["free"]) if k != "free" else (np.nan,) * 3
        q = dict(model=k, tau="hard deciles", sharpe=I.sharpe(H[k]), ic=np.mean(ics[k]), diff=d[0], t=d[2])
        rows.append(q)
        for t in TAUS:                                       # nan: the corrected variance is negative, no estimate
            sr, se, _ = B.sharpe_from(deb[k, t])
            d = B.difference(deb[k, t], deb["free", t]) if k != "free" else (np.nan,) * 3
            rows.append(dict(model=k, tau=t, sharpe=B.sharpe_from(std[k, t])[0], debiased=sr, se=se, diff=d[0], t=d[2]))
    X = pd.DataFrame(rows); X.to_csv(OUT / f"{PRE}_trees.csv", index=False); print(X.round(3).to_string())
