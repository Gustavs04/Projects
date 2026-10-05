"""Experiment 5 - where should 'non-negativity' live: in the weights or in the forecasts?

The research update found that forcing non-negative tangency weights on the
sign-oriented JKP factors lowers the Sharpe ratio (2.68 -> 2.50). Campbell and
Thompson's restriction 2 is a restriction on the *expected return forecast*
(premium >= 0), not on portfolio weights. Theory (factors signed by the original
paper) pins the sign of each factor's premium mu_j, not of (Sigma^-1 mu)_j, so:

  W+    tangency with w >= 0                      (restriction on weights)
  M+    tangency with mu_hat truncated at 0       (CT2: restriction on forecasts)
  both, plus the unrestricted tangency, 1/N, GMV and ridge ('KNS-style') shrinkage
  of the SDF coefficients (an economically motivated bound on the maximum Sharpe
  ratio, Kozak, Nagel and Santosh 2020; cf. the Sharpe-ratio bounds of
  Pettenuzzo, Timmermann and Valkanov 2014).
mu_hat is either the historical mean (expanding) or the CT-restricted timing
forecasts of experiment 4 (time-varying, so truncation actually binds).
Sigma_hat: Ledoit-Wolf (2004) shrinkage to a scaled identity on an expanding
window. OOS 1990-01 .. 2024-12, monthly rebalancing, unit gross exposure.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from ctml import evaluation as E
from ctml import plotting as P
from ctml import restrictions as RS
from ctml.config import CACHE, FIG, TAB, ensure_dirs
from ctml.data import public_jkp as J

warnings.filterwarnings("ignore")
ensure_dirs()
P.style()

F = J.load_factors("vw_cap")
START, OOS = "1972-01-31", "1990-01-31"
Fx = F.loc[START:]
full = Fx.columns[Fx.notna().all()]
Fx = Fx[full]
print(f"{len(full)} factors with complete history since {START[:7]}")

# timing forecasts from experiment 4 (optional)
fo = CACHE / "factor_oos.parquet"
TF = None
if fo.exists():
    o = pd.read_parquet(fo)
    TF = {m: o.pivot(index="date", columns="factor", values=m) for m in ("TS-CT raw", "TS-CT ct1", "LGB free")}


def tangency_nonneg(mu, S):
    """Long-only maximum-Sharpe portfolio (exact NNLS; see restrictions.tangency_long_only)."""
    return RS.tangency_long_only(mu, S)


def premia_nonneg_mahalanobis(mu, S):
    """CT2 in the S^-1 metric (see restrictions.tangency_premia_nonneg)."""
    return RS.tangency_premia_nonneg(mu, S)[0]


def unit_gross(w):
    g = np.abs(w).sum()
    return w / g if g > 0 else w


dates = Fx.loc[OOS:].index
rows, wstore = [], {}
for i, d in enumerate(dates):
    hist = Fx.loc[:d - pd.offsets.MonthEnd(1)]                # information up to the previous month end
    if len(hist) < 120:
        continue
    X = hist.to_numpy()
    lw = LedoitWolf().fit(X)
    S = lw.covariance_
    mu = X.mean(0)
    r = Fx.loc[d].to_numpy()
    Si = np.linalg.inv(S)
    out = {"date": d}
    W = {}
    W["1/N"] = np.full(len(mu), 1 / len(mu))
    W["GMV"] = unit_gross(Si @ np.ones(len(mu)))
    W["tangency"] = unit_gross(Si @ mu)
    W["W+ (w>=0)"] = unit_gross(tangency_nonneg(mu, S))
    W["M+ (mu>=0)"] = unit_gross(Si @ np.maximum(mu, 0))
    W["MΣ+ (Σw>=0)"] = unit_gross(premia_nonneg_mahalanobis(mu, S))
    tr = np.trace(S) / len(mu)
    for lam in (0.1, 1.0):
        W[f"ridge-SDF λ={lam}"] = unit_gross(np.linalg.solve(S + lam * tr * np.eye(len(mu)), mu))
    if TF is not None:
        prev = d - pd.offsets.MonthEnd(1)
        for m, tf in TF.items():
            if prev in tf.index:
                f = tf.loc[prev].reindex(full).to_numpy()
                if np.isnan(f).mean() < 0.05:
                    f = np.where(np.isnan(f), mu, f)
                    W[f"timing {m}"] = unit_gross(Si @ f)
                    W[f"timing {m} M+"] = unit_gross(Si @ np.maximum(f, 0))
                    W[f"timing {m} MΣ+"] = unit_gross(premia_nonneg_mahalanobis(f, S))
                    W[f"timing {m} W+"] = unit_gross(tangency_nonneg(f, S))
    for k, w in W.items():
        out[k] = float(w @ r)
        wstore.setdefault(k, []).append(w)
    out["share_neg_tangency_w"] = float((W["tangency"] < 0).mean())
    out["share_neg_mu"] = float((mu < 0).mean())
    out["lw_shrinkage"] = float(lw.shrinkage_)
    rows.append(out)
R = pd.DataFrame(rows).set_index("date")
R.to_csv(TAB / "factor_portfolio_returns.csv")
cols = [c for c in R.columns if c not in ("share_neg_tangency_w", "share_neg_mu", "lw_shrinkage")]
res = []
for c in cols:
    to = np.nan
    if c in wstore and len(wstore[c]) > 1:
        Wm = np.array(wstore[c])
        to = float(np.mean(np.abs(np.diff(Wm, axis=0)).sum(1)))
    dsr, t = E.sharpe_diff(R[c].to_numpy(), R["tangency"].to_numpy()) if c != "tangency" else (np.nan, np.nan)
    res.append(dict(portfolio=c, SR=E.sharpe(R[c]), dSR_vs_tangency=dsr, t=t, turnover=to,
                    mean_ann_pct=100 * 12 * R[c].mean(), vol_ann_pct=100 * np.sqrt(12) * R[c].std(),
                    n_months=int(R[c].notna().sum())))
res = pd.DataFrame(res)
res.to_csv(TAB / "factor_portfolio_nonneg.csv", index=False)
print(res.round(3).to_string(index=False))
print(f"avg share of negative tangency weights: {R.share_neg_tangency_w.mean():.2f}; "
      f"avg share of negative historical means: {R.share_neg_mu.mean():.3f}; LW shrinkage {R.lw_shrinkage.mean():.2f}")

# sub-periods
sub = []
for lab, sl in (("1990-2007", slice("1990", "2007")), ("2008-2024", slice("2008", "2024"))):
    for c in cols:
        sub.append(dict(period=lab, portfolio=c, SR=E.sharpe(R.loc[sl, c])))
pd.DataFrame(sub).pivot(index="portfolio", columns="period", values="SR").to_csv(TAB / "factor_portfolio_nonneg_sub.csv")

# sanity: the Mahalanobis projection is the closest non-negative premium vector
_mu, _S = np.array([0.5, -0.1, 0.3]), np.array([[1, .5, .2], [.5, 1, .4], [.2, .4, 1]])
_w = premia_nonneg_mahalanobis(_mu, _S)
assert np.all(_S @ _w >= -1e-12)

# the two-factor example from the research update
mu2, S2 = np.array([0.5, 0.3]), np.array([[1, 0.9], [0.9, 1]])
w2 = unit_gross(np.linalg.solve(S2, mu2))
sr2 = np.sqrt(mu2 @ np.linalg.solve(S2, mu2))
print(f"two-factor example: tangency weights {w2.round(3)}, SR {sr2:.3f}; w>=0 -> SR {mu2[0]:.3f}")

fig, ax = P.plt.subplots(figsize=(7.5, 4.2))
keep = [c for c in ["1/N", "GMV", "tangency", "W+ (w>=0)", "M+ (mu>=0)", "MΣ+ (Σw>=0)", "ridge-SDF λ=0.1",
                    "ridge-SDF λ=1.0", "timing TS-CT ct1", "timing TS-CT ct1 M+", "timing TS-CT ct1 MΣ+",
                    "timing TS-CT ct1 W+"] if c in cols]
v = res.set_index("portfolio").loc[keep, "SR"]
colors = [P.SERIES[1] if "W+" in k else (P.SERIES[2] if "Σ+" in k else (P.SERIES[3] if "M+" in k else
          (P.SERIES[6] if "ridge" in k else P.SERIES[0]))) for k in keep]
ax.barh(range(len(keep))[::-1], v.values, color=colors, height=0.6)
ax.set_yticks(range(len(keep))[::-1], keep)
for i, x in enumerate(v.values):
    ax.text(x + 0.03, len(keep) - 1 - i, f"{x:.2f}", va="center", fontsize=7.5, color=P.INK2)
ax.set_xlabel("annualised out-of-sample Sharpe ratio, 1990-2024")
ax.set_title(f"{len(full)} JKP factors: restrict weights (orange), premia coordinate-wise (yellow),\n"
             "implied premia in the Σ⁻¹ metric (green), or shrink the SDF (violet)?", loc="left", fontsize=9.5)
P.save(fig, FIG / "05_factor_portfolio_nonneg.png")
