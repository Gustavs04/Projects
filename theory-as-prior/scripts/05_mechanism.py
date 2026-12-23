"""Mechanism and robustness: windows, number of predictors, placebos for prior and constraint, robustness checks."""
import sys, time, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

from theoryprior import backtest as B, data as D, estimators as E, inference as I

OUT = ROOT / "outputs" / "tables"
parts = sys.argv[1:] or ["windows", "placebo", "short", "origin", "eta", "signs", "number", "robust"]
P, doc = D.load_cz()
K, kmkt = D.load_kns()
L, meta = D.load_jkp_world()
SETS = {"D1": (P, doc), "D2": (K * 100, D.kns_doc(K.columns)), "D3": (L, meta)}
CORE = ["T", "M", "M+", "R", "R+", "A"]


def cmp(R, a, b):
    d, se, t = I.sharpe_diff(R[a], R[b])
    return d, t


def row(R, **kw):
    out = dict(kw, months=len(R))
    for m in R:
        out[m] = I.sharpe(R[m])
    for a, b in (("A", "R"), ("R+", "R"), ("M+", "M"), ("R", "M")):
        if a in R and b in R:
            out[f"{a}-{b}"], out[f"t({a}-{b})"] = cmp(R, a, b)
    return out


if "windows" in parts:                    # same out-of-sample months for every window: 1993 on (360 months from 1963)
    rows = []
    for k, (F, d) in SETS.items():
        for w in (60, 120, 240, 360):
            for cov in ("cv", "sample"):
                if cov == "sample" and w < 240:
                    continue
                r = B.run(F, d, window=w, start=1994, methods=CORE, cov=cov)["ret"]
                rows.append(row(r, data=k, window=w, cov=cov))
    X = pd.DataFrame(rows); X.to_csv(OUT / "windows.csv", index=False)
    print(X.round(2).to_string(), flush=True)

if "placebo" in parts:                    # the anchor with random signs, 1,000 draws
    rows = {}
    for k, (F, d) in SETS.items():
        for w in (60, 240):
            r = B.run(F, d, window=w, start=1990, methods=["R", "A"], keep_moments=True)
            p, _ = B.placebo(r["store"], B=1000, seed=0)
            sr = np.sqrt(12) * p.mean(0) / p.std(0, ddof=1)
            a, rr = I.sharpe(r["ret"]["A"]), I.sharpe(r["ret"]["R"])
            rows[f"{k}_{w}"] = dict(true=a, ridge=rr, mean=sr.mean(), sd=sr.std(), q05=np.quantile(sr, .05), q95=np.quantile(sr, .95),
                                    beaten=(sr < a).mean())
            np.save(OUT / f"placebo_{k}_{w}.npy", sr)
    X = pd.DataFrame(rows).T; X.to_csv(OUT / "placebo.csv")
    print(X.round(3).to_string(), flush=True)

if "signs" in parts:                      # the constraint with random signs: is it economics or just regularisation?
    rows, raw = [], {}
    rng = np.random.default_rng(0)
    for k, (F, d) in SETS.items():
        for cov in ("sample", "cv"):
            r = B.run(F, d, window=240, start=1990, methods=["M", "M+", "R", "R+"], cov=cov, keep_moments=True)
            names = sorted({c for s in r["store"] for c in s["cols"]})
            res = {"M+": [], "R+": []}
            for b in range(100):
                g = pd.Series(rng.choice([-1.0, 1.0], len(names)), index=names)
                out = {"M+": [], "R+": []}
                for st in r["store"]:
                    q = g[st["cols"]].to_numpy()
                    S, mu = st["S"] * np.outer(q, q), st["mu"] * q
                    for m, pen in (("M+", 0.0), ("R+", E.eb_fit(st["mu"], st["S"], st["T"])["g"])):
                        v = q * E.nonneg(mu, S, pen)
                        q0 = v @ st["S"] @ v        # all weights can be zero under wrong signs: no position, zero return
                        out[m].append(st["fut"] @ (v / st["s"] / np.sqrt(q0)) if q0 > 0 else np.zeros(len(st["fut"])))
                for m in res:
                    res[m].append(I.sharpe(np.concatenate(out[m])))
            for m, f in (("M+", "M"), ("R+", "R")):
                v = np.array(res[m]); raw[f"{k}_{cov}_{m}"] = v
                rows.append(dict(data=k, cov=cov, free=f, sr_free=I.sharpe(r["ret"][f]), sr_true_signs=I.sharpe(r["ret"][m]),
                                 sr_random_mean=v.mean(), sr_random_sd=v.std(), share_random_above_free=(v > I.sharpe(r["ret"][f])).mean()))
            print(k, cov, flush=True)
    pd.DataFrame(raw).to_csv(OUT / "random_sign_constraint_draws.csv", index=False)
    X = pd.DataFrame(rows); X.to_csv(OUT / "random_sign_constraint.csv", index=False)
    print(X.round(2).to_string(), flush=True)

if "number" in parts:                     # random subsets of the published universe
    rows = []
    rng = np.random.default_rng(0)
    for k in ("D1", "D3"):
        F, d = SETS[k]
        pool = [c for c in F.columns if d.loc[c, "Year"] < 2012 and F[c].loc["1992":"2011"].notna().all()]
        for n in [n for n in (10, 20, 40, 80, 120) if n <= len(pool)]:
            for b in range(20):
                c = list(rng.choice(pool, n, replace=False))
                r = B.run(F[c], d.loc[c], window=240, start=2012, methods=CORE)["ret"]
                rows.append(row(r, data=k, n=n, draw=b))
    X = pd.DataFrame(rows); X.to_csv(OUT / "number.csv", index=False)
    print(X.groupby(["data", "n"])[CORE + ["A-R", "R+-R"]].mean().round(2).to_string(), flush=True)

if "short" in parts:                      # how the value of theory falls with the amount of data, with placebo at each length
    rows = []
    for k, (F, d) in SETS.items():
        for w in (36, 48, 60, 84, 120, 180, 240):
            r = B.run(F, d, window=w, start=1990, methods=CORE, keep_moments=True)
            p, _ = B.placebo(r["store"], B=300, seed=1)
            sr = np.sqrt(12) * p.mean(0) / p.std(0, ddof=1)
            q = row(r["ret"], data=k, window=w)
            q.update(placebo_mean=sr.mean(), beaten=(sr < q["A"]).mean(), agree=r["info"].agree.mean(), z=r["info"].z_A.mean(), unlearned=r["info"].unlearned.mean(),
                     p_boot=I.bootstrap_pvalue(r["ret"]["A"], r["ret"]["R"], B=1999))
            rows.append(q)
            if w == 60:
                q2 = row(B.run(F, d, window=w, start=1990, methods=["R", "A"], tuning="cv")["ret"], data=k, window="60, CV penalty")
                rows.append(q2)
        print(k, flush=True)
    X = pd.DataFrame(rows); X.to_csv(OUT / "short_windows.csv", index=False)
    print(X[["data", "window", "T", "M", "R", "A", "R+", "A-R", "t(A-R)", "p_boot", "placebo_mean", "beaten", "agree", "z", "unlearned"]].round(3).to_string(), flush=True)

if "origin" in parts:                     # is the published sign more than a summary of older data?
    def old_sign(H, cols, y):
        m = H.mean(); n = H.notna().sum()
        return np.where(n >= 60, np.sign(m), 0.0)

    def old_t(H, cols, y):                # older data used in full: expected SDF direction from standardised old means
        m = H.mean() / H.std(); n = H.notna().sum()
        return np.where(n >= 60, m, 0.0)

    def pub_same(H, cols, y):             # published sign, only where old data exist (same information set)
        return np.where(H.notna().sum() >= 60, 1.0, 0.0)
    anc = {"old sign": old_sign, "old means": old_t, "published, same predictors": pub_same}
    rows = []
    for k, (F, d) in SETS.items():
        for w in (36, 60, 120):
            r = B.run(F, d, window=w, start=1990, methods=["R", "A"] + [f"anchor:{a}" for a in anc], anchors=anc)["ret"]
            q = dict(data=k, window=w, R=I.sharpe(r["R"]), A=I.sharpe(r["A"]))
            for a in anc:
                c = f"anchor:{a}"
                q[a] = I.sharpe(r[c]); q[f"t({a} - R)"] = cmp(r, c, "R")[1]
            q["t(old sign - published)"] = cmp(r, "anchor:old sign", "anchor:published, same predictors")[1]
            rows.append(q)
    X = pd.DataFrame(rows); X.to_csv(OUT / "origin_of_sign.csv", index=False)
    print(X.round(2).to_string(), flush=True)

if "eta" in parts:                        # the second piece of economics: how tightly are means tied to covariances?
    rows, yr = [], []
    ms = ["M", "eta0", "eta1", "R", "eta3", "eta*"]
    for k, (F, d) in SETS.items():
        for w in (60, 120, 240):
            r = B.run(F, d, window=w, start=1990, methods=ms)
            R = r["ret"]
            q = dict(data=k, window=w, **{m: I.sharpe(R[m]) for m in ms})
            q["t(R-eta0)"] = cmp(R, "R", "eta0")[1]; q["t(eta*-R)"] = cmp(R, "eta*", "R")[1]
            q["mean eta*"] = r["info"]["eta_eta*"].mean()
            rows.append(q)
    X = pd.DataFrame(rows); X.to_csv(OUT / "no_arbitrage_strength.csv", index=False)
    print(X.round(2).to_string(), flush=True)

if "robust" in parts:
    rows = []
    ext = [c for c in P if P[c].abs().max() > 60]
    fl = P.copy(); fl["BetaFP"] *= -1
    fac = {"D1": None, "D2": kmkt * 100, "D3": L["market"] if "market" in L else None}
    econ = doc.assign(group=doc["Cat.Economic"].fillna("other"))
    for k, (F, d) in SETS.items():
        v = {
            "main": {}, "penalty by cross-validation": dict(tuning="cv"), "monthly re-estimation": dict(every=1),
            "all predictors (look-ahead)": dict(universe="all"), "Kozak et al. covariance": dict(cov="kns"),
            "analytical shrinkage covariance": dict(cov="nls"),
        }
        for nm, kw in v.items():
            r = B.run(F, d, window=240, start=1990, methods=CORE, **kw)["ret"]
            rows.append(row(r, data=k, check=nm))
            if nm == "main":
                h = len(r) // 2
                rows.append(row(r.iloc[:h], data=k, check="first half")); rows.append(row(r.iloc[h:], data=k, check="second half"))
        print(k, flush=True)
        if k == "D1":
            rows.append(row(B.run(F, d, methods=CORE, exclude=ext)["ret"], data=k, check=f"without {len(ext)} predictors with |r|>60%"))
            rows.append(row(B.run(fl, d, methods=CORE)["ret"], data=k, check="low-beta sign corrected"))
            r = B.run(F, econ, methods=["R", "A", "A-H"])["ret"]
            rows.append(row(r, data=k, check="35 economic categories as groups"))
        if k == "D2":
            rows.append(row(B.run(F, d, methods=CORE, mkt=kmkt * 100)["ret"], data=k, check="market-hedged"))
    X = pd.DataFrame(rows); X.to_csv(OUT / "robustness.csv", index=False)
    print(X.round(2).to_string(), flush=True)
