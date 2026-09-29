"""Per-ticker 'government dossier': everything the datasets say about one stock."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import contracts as C
from . import lobbying as L
from . import wsb as W
from .config import SETTINGS
from .congress import qualified_mask
from .loaders import DatasetNotFound, load_raw


def _fmt_usd(x: float) -> str:
    if pd.isna(x):
        return "-"
    return f"${x / 1e6:,.1f}m" if abs(x) >= 1e6 else f"${x / 1e3:,.0f}k"


def dossier(ticker: str, events: pd.DataFrame, screen: pd.DataFrame | None = None,
            skill: pd.Series | None = None, n_trades: int = 15) -> str:
    t = ticker.upper()
    out = [f"# Government dossier: {t}"]
    if screen is not None and t in screen.index:
        r = screen.loc[t]
        out.append(f"**{r.get('company', '')}** - composite score {r['score']:.2f} "
                   f"(percentile {100 * r['score_pctile']:.0f}, model view: {r['model_view']})")
        if isinstance(r.get("notes"), str) and r["notes"]:
            out.append(f"Notes: {r['notes']}")
        comps = [c for c in screen.columns if c.startswith("z_")]
        out.append("Component scores: " + ", ".join(f"{c[2:]} {r[c]:+.2f}" for c in comps))

    # ---- congress
    ev = events[(events["ticker"] == t)].sort_values("public_date", ascending=False)
    q = ev[qualified_mask(ev)]
    out.append("\n## Congressional trading")
    if q.empty:
        out.append("No discretionary congressional trades on record.")
    else:
        asof = events["public_date"].max()
        for w in SETTINGS.screen.windows_days:
            d = q[q["public_date"] > asof - pd.Timedelta(days=w)]
            out.append(f"- last {w}d: {int((d['signal_direction'] > 0).sum())} buys by "
                       f"{d.loc[d['signal_direction'] > 0, 'member_id'].nunique()} members, "
                       f"{int((d['signal_direction'] < 0).sum())} sells by "
                       f"{d.loc[d['signal_direction'] < 0, 'member_id'].nunique()} members")
        rows = []
        for _, e in q.head(n_trades).iterrows():
            sk = skill.get(e["member_id"], np.nan) if skill is not None else np.nan
            rows.append(f"| {e['public_date']:%Y-%m-%d} | {e['traded_date']:%Y-%m-%d} | {e['member']} ({e['party']}) | "
                        f"{'BUY' if e['signal_direction'] > 0 else 'SELL'} {e['asset_class']} | "
                        f"{_fmt_usd(e['amount_low'])}+ | {e['filing_lag_days']:.0f}d | "
                        f"{'high-activity' if e['high_activity_member'] else ''} | "
                        f"{'' if pd.isna(sk) else f'{sk:.3f}'} |")
        out.append("\n| disclosed | traded | member | side | size | lag | account | member track record* |")
        out.append("|---|---|---|---|---|---|---|---|")
        out.extend(rows)
        out.append("\n*shrunk average within-week 'good call' percentile (0.5 = no skill); in-sample, "
                   "does not persist over time -- informational only.")

    # ---- lobbying
    try:
        lob = L.clean_lobbying(load_raw("lobbying"))
        x = lob[(lob["ticker"] == t) & ~lob["superseded"]]
        out.append("\n## Lobbying (LD-2)")
        if x.empty:
            out.append("No lobbying reports mapped to this ticker in the export.")
        else:
            qs = L.quarterly_spend(x)
            out.append("Quarterly spend: " + ", ".join(f"{r.quarter}: {_fmt_usd(r.spend)}" for r in qs.itertuples()))
            firms = x.loc[~x["self_filed"], "Registrant"].value_counts().head(5)
            if len(firms):
                out.append("Outside firms: " + ", ".join(firms.index))
            codes = x.explode("issue_codes")["issue_codes"].value_counts().head(6)
            out.append("Top issue codes: " + ", ".join(f"{k} ({v})" for k, v in codes.items()))
            latest = x.sort_values("filed_at").iloc[-1]
            out.append(f"Latest specific issues ({latest['filed_at']:%Y-%m-%d}, {latest['Registrant']}): "
                       + str(latest["Specific_Issue"])[:600].replace("\n", " / "))
            clients = x["Client"].unique()
            out.append("Clients mapped to this ticker: " + "; ".join(clients[:6]))
    except DatasetNotFound:
        pass

    # ---- contracts
    try:
        con = C.clean_contracts(load_raw("contracts"))
        x = con[con["ticker"] == t].sort_values("amount", ascending=False)
        out.append("\n## Federal contracts (export window)")
        if x.empty:
            out.append("No contract actions in the export.")
        else:
            out.append(f"{len(x)} actions, {_fmt_usd(x['amount'].sum())} obligated "
                       f"({_fmt_usd(x.loc[~x['routine'], 'amount'].sum())} non-routine).")
            for r in x.head(6).itertuples():
                out.append(f"- {r.date:%Y-%m-%d} {r.agency}: {_fmt_usd(r.amount)} [{r.category}] {str(r.Description)[:110]}")
    except DatasetNotFound:
        pass

    # ---- WSB
    try:
        w = W.clean_wsb(load_raw("wsb"))
        x = w[w["ticker"] == t]
        out.append("\n## WallStreetBets")
        if x.empty:
            out.append("Never mentioned in the WSB export.")
        else:
            last = x["date"].max()
            recent = x[x["date"] > last - pd.Timedelta(days=30)]
            out.append(f"{int(x['mentions'].sum()):,} mentions {x['date'].min():%Y-%m} to {last:%Y-%m-%d}; "
                       f"last 30 days: {int(recent['mentions'].sum()):,} mentions, "
                       f"avg sentiment {recent['sentiment'].mean():+.2f}, calls/puts "
                       f"{int(recent['calls'].sum())}/{int(recent['puts'].sum())}. (WSB export ends {w['date'].max():%Y-%m-%d}.)")
    except DatasetNotFound:
        pass
    return "\n".join(out)
