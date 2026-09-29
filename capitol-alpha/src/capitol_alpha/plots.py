"""Static report figures (matplotlib).

Style: validated colour-blind-safe categorical slots (blue, orange, aqua),
thin marks, hairline solid grids, no dual axes, legends for >= 2 series,
text in ink colours (never the series colour). Every figure has a CSV twin in
outputs/tables so no value is readable only from a chart.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, BASE, NEUTRAL = "#e1e0d9", "#c3c2b7", "#c9c8c2"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": BASE, "axes.linewidth": 0.8, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.labelsize": 9.5,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.7, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "legend.fontsize": 8.5, "font.family": "DejaVu Sans", "lines.linewidth": 2.0,
    "lines.solid_capstyle": "round", "text.color": INK,
})


def _save(fig, path: Path, note: str | None = None):
    if note:
        fig.text(0.01, 0.005, note, fontsize=7.5, color=MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03 if note else 0, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _subtitle(ax, text):
    ax.text(0, 1.015, text, transform=ax.transAxes, fontsize=8.5, color=INK2, va="bottom")


# ------------------------------------------------------------------ data overview
def coverage(ranges: dict[str, tuple], path: Path):
    fig, ax = plt.subplots(figsize=(8.5, 2.9))
    names = list(ranges)[::-1]
    for i, n in enumerate(names):
        a, b = pd.Timestamp(ranges[n][0]), pd.Timestamp(ranges[n][1])
        ax.barh(i, (b - a).days, left=a, height=0.42, color=BLUE)
        ax.text(b + pd.Timedelta(days=40), i, f"{a:%b %Y} – {b:%b %Y}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(range(len(names)), names, color=INK2)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(pd.Timestamp("2011-06-01"), pd.Timestamp("2029-06-01"))
    ax.set_title("Dataset coverage", pad=18)
    _subtitle(ax, "Only Congress trades span 2012–2026; lobbying = 1 year, contracts = 1 month, WSB ends Feb 2025")
    return _save(fig, path)


def congress_activity(trades: pd.DataFrame, events: pd.DataFrame, path: Path):
    ev = events.copy()
    ev["year"] = ev["traded_date"].dt.year
    tab = ev.groupby(["year", "high_activity_member"]).size().unstack(fill_value=0).reindex(columns=[True, False], fill_value=0)
    tab = tab.loc[2014:]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    x = np.arange(len(tab))
    ax.bar(x, tab[True], width=0.6, color=BLUE, label="High-activity / managed accounts (>150 trades/yr)")
    ax.bar(x, tab[False], width=0.6, bottom=tab[True], color=ORANGE, label="Other members",
           edgecolor=SURFACE, linewidth=1.5)
    ax.set_xticks(x, [str(y) for y in tab.index], rotation=0)
    ax.set_ylabel("Trade events")
    ax.set_title("Congressional trade events per year", pad=18)
    _subtitle(ax, "Unique member-ticker-day-direction events (2026 = Jan–Sep)")
    ax.legend(loc="upper left", fontsize=7.8)
    ax.grid(axis="x", visible=False)

    ax = axes[1]
    share = trades.groupby("member")["ticker"].size().sort_values(ascending=False)
    top = (share / share.sum()).head(8)[::-1]
    ax.barh(range(len(top)), top.values * 100, height=0.55, color=BLUE)
    for i, v in enumerate(top.values * 100):
        ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=8, color=INK2)
    ax.set_yticks(range(len(top)), top.index, color=INK2, fontsize=8)
    ax.set_xlabel("% of all disclosed line items")
    ax.set_title("Who files the trades", pad=18)
    _subtitle(ax, "Two members = ~47% of all rows")
    ax.grid(axis="y", visible=False)
    return _save(fig, path)


def filing_lag(trades: pd.DataFrame, path: Path):
    lag = trades["filing_lag_days"].dropna()
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.hist(lag.clip(upper=120), bins=np.arange(0, 122, 3), color=BLUE, edgecolor=SURFACE, linewidth=1.0)
    ax.axvline(45, color=INK2, linewidth=1.2)
    ax.text(46.5, ax.get_ylim()[1] * 0.92, "STOCK Act deadline: 45 days", fontsize=8, color=INK2)
    n_tail = int((lag >= 120).sum())
    ax.text(118, n_tail * 1.03, f"≥120 days\n{n_tail:,}", ha="center", va="bottom", fontsize=7.5, color=INK2)
    ax.set_xlabel("Days from trade to filing (clipped at 120)")
    ax.set_ylabel("Line items")
    ax.set_title("Disclosure lag: the public sees trades ~4 weeks late", pad=18)
    _subtitle(ax, f"Median {lag.median():.0f} days; {100 * (lag > 45).mean():.1f}% filed late; "
                  f"{int((lag > 365).sum()):,} filed more than a year late")
    ax.grid(axis="x", visible=False)
    return _save(fig, path)


# ------------------------------------------------------------------ congress evidence
def level_by_horizon(levels: pd.DataFrame, path: Path):
    order = ["<6m", "6-12m", "1-2y", "2-5y", ">5y"]
    piv = levels.pivot(index="horizon", columns="side", values="median_er_pct").reindex(order)
    beat = levels.pivot(index="horizon", columns="side", values="share_beating_spy").reindex(order)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    x = np.arange(len(piv))
    for ax, data, ttl, fmt in [(axes[0], piv, "Median excess return vs SPY (%)", "{:.0f}"),
                               (axes[1], beat * 100, "Share of trades that beat SPY (%)", "{:.0f}%")]:
        ax.bar(x - 0.17, data["buy"], width=0.32, color=BLUE, label="Stocks bought")
        ax.bar(x + 0.17, data["sell"], width=0.32, color=ORANGE, label="Stocks sold")
        for xi, v in zip(x - 0.17, data["buy"]):
            ax.text(xi, v + (1 if v >= 0 else -1) * 0.02 * np.abs(data.values).max(), fmt.format(v),
                    ha="center", va="bottom" if v >= 0 else "top", fontsize=7.5, color=INK2)
        ax.axhline(0, color=BASE, linewidth=0.8)
        ax.set_xticks(x, [f"{h}" for h in data.index])
        ax.set_xlabel("Time since the trade (to the Sep-2026 as-of date)")
        ax.set_title(ttl, pad=8)
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="lower left")
    axes[1].legend(loc="upper right", ncols=2)
    axes[1].axhline(50, color=INK2, linewidth=1.0)
    axes[1].set_ylim(0, 72)
    axes[1].text(-0.45, 51, "50% = coin flip", ha="left", fontsize=7.5, color=INK2)
    return _save(fig, path, "Source: Quiver congressional trading, excess_return = stock minus SPY return from trade date. "
                            "Discretionary single-stock events.")


def spread_timeseries(series: pd.DataFrame, path: Path, title: str, subtitle: str):
    s = series["spread"] * 100
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(s.index, s.values, color=NEUTRAL, linewidth=1.0, label="Weekly cohort")
    ax.plot(s.index, s.rolling(26, min_periods=8).mean(), color=BLUE, linewidth=2.0, label="26-week rolling mean")
    ax.axhline(0, color=INK2, linewidth=1.0)
    ax.set_ylabel("Buys minus sells\n(percentile points)")
    ax.set_title(title, pad=18)
    _subtitle(ax, subtitle)
    ax.legend(loc="upper left", ncols=2)
    ax.set_ylim(np.nanpercentile(s, 1) - 5, np.nanpercentile(s, 99) + 5)
    return _save(fig, path)


def feature_ic(ic_buy: pd.DataFrame, ic_sell: pd.DataFrame, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.2), sharey=True)
    order = ic_buy["mean_ic"].sort_values().index
    for ax, ic, ttl in [(axes[0], ic_buy, "Purchases: does the feature pick better buys?"),
                        (axes[1], ic_sell, "Sales: does the feature pick better sells?")]:
        d = ic.reindex(order)
        colors = [BLUE if abs(t) >= 3 else NEUTRAL for t in d["ic_t"]]
        ax.barh(range(len(d)), d["mean_ic"], height=0.55, color=colors)
        for i, (v, t) in enumerate(zip(d["mean_ic"], d["ic_t"])):
            ax.text(v + (0.003 if v >= 0 else -0.003), i, f"t={t:.1f}", va="center",
                    ha="left" if v >= 0 else "right", fontsize=7.5, color=INK2)
        ax.axvline(0, color=INK2, linewidth=1.0)
        ax.set_title(ttl, fontsize=10.5, pad=8)
        ax.set_xlabel("Mean monthly rank IC (within-month)")
        ax.grid(axis="y", visible=False)
        lim = max(0.12, np.abs(d["mean_ic"]).max() * 1.35)
        ax.set_xlim(-lim, lim)
    axes[0].set_yticks(range(len(order)), [ic_buy.loc[f, "description"] for f in order], color=INK2, fontsize=8.5)
    fig.suptitle("Crowding features 'help' buys and 'hurt' sells by the same amount: a stock effect, not trading skill",
                 x=0.01, ha="left", fontsize=10.5, color=INK2)
    return _save(fig, path, "Blue = |t| >= 3 (Harvey, Liu & Zhu 2016 hurdle), grey = below it. "
                            "Positive = the feature identifies trades that did better. Newey-West t-stats.")


def flow_buckets(panel: pd.DataFrame, path: Path):
    p = panel.copy()
    p["bucket"] = pd.cut(p["net_members_90d"], [-99, -2, -1, 0, 1, 2, 99],
                         labels=["≤ −2", "−1", "0", "+1", "+2", "≥ +3"])
    a = p.groupby("bucket", observed=True)["target"].agg(["mean", "count"])
    p["dec"] = p.groupby("cohort")["log_activity"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 10, labels=False))
    b = p.groupby("dec")["target"].mean()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    ax = axes[0]
    ax.bar(range(len(a)), (a["mean"] - 0.5) * 100, width=0.55, color=BLUE)
    for i, (v, n) in enumerate(zip((a["mean"] - 0.5) * 100, a["count"])):
        ax.text(i, v + (0.2 if v >= 0 else -0.2), f"{v:+.1f}\nn={n:,}", ha="center",
                va="bottom" if v >= 0 else "top", fontsize=7.2, color=INK2)
    ax.axhline(0, color=INK2, linewidth=1.0)
    ax.set_xticks(range(len(a)), a.index)
    ax.set_xlabel("Net members buying the stock, prior 90 days (disclosed)")
    ax.set_ylabel("Subsequent return rank vs median\n(percentile points)")
    ax.set_title("Net congressional buying does not predict returns", fontsize=10.5, pad=8)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(-9, 9)
    ax = axes[1]
    ax.bar(b.index + 1, (b - 0.5) * 100, width=0.55, color=BLUE)
    ax.axhline(0, color=INK2, linewidth=1.0)
    ax.set_xticks(range(1, 11))
    ax.set_ylabel("Subsequent return rank vs median\n(percentile points)")
    ax.set_xlabel("Congressional activity decile (events in prior 365 days)")
    ax.set_title("…but how much Congress trades a stock does", fontsize=10.5, pad=8)
    ax.grid(axis="x", visible=False)
    return _save(fig, path, "Cross-section of 82k congressional price probes 2015–2026, ranked within month. "
                            "The activity effect is concentrated in the most-traded mega caps.")


def member_funnel(skill: pd.DataFrame, path: Path, highlight: list[str], persistence: float = np.nan):
    fig, ax = plt.subplots(figsize=(9, 4.6))
    n = np.logspace(np.log10(skill["events"].min()), np.log10(skill["events"].max()), 200)
    se = np.sqrt(1 / 12 / n) * 100
    ax.fill_between(n, -2 * se, 2 * se, color=BLUE, alpha=0.10, linewidth=0, label="±2 s.e. band if there is no skill")
    ax.scatter(skill["events"], (skill["raw_skill"] - 0.5) * 100, s=22, color=BLUE,
               edgecolor=SURFACE, linewidth=1.2, zorder=3, label="Member track record")
    for name in highlight:
        r = skill[skill["member"].str.contains(name, case=False, regex=False)]
        if len(r):
            r = r.iloc[0]
            ax.annotate(r["member"], (r["events"], (r["raw_skill"] - 0.5) * 100), xytext=(6, 4),
                        textcoords="offset points", fontsize=7.5, color=INK2)
    ax.axhline(0, color=INK2, linewidth=1.0)
    ax.set_xscale("log")
    ax.set_xlabel("Number of trade events (log scale)")
    ax.set_ylabel("Avg. 'good call' rank vs median\n(percentile points)")
    ax.set_title("Member track records mostly sit inside the no-skill funnel", pad=18)
    _subtitle(ax, f"Before-2021 vs after-2021 track records: rank correlation {persistence:.2f} (no persistence)")
    ax.legend(loc="lower right")
    return _save(fig, path, "Independence assumed for the band; trades by one member are correlated, "
                            "so points just outside it are weaker evidence than they look.")


def copy_trade(tab: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    x = np.arange(len(tab))
    ax.bar(x - 0.17, tab["spread_from_trade_date"] * 100, width=0.32, color=BLUE, label="Measured from trade date")
    ax.bar(x + 0.17, tab["spread_from_disclosure"] * 100, width=0.32, color=ORANGE,
           label="Measured from public disclosure (copyable)")
    for off, col, tcol in [(-0.17, "spread_from_trade_date", "t_trade"), (0.17, "spread_from_disclosure", "t_disclosure")]:
        for xi, v, t in zip(x + off, tab[col] * 100, tab[tcol]):
            ax.text(xi, v + (0.08 if v >= 0 else -0.08), f"{v:+.1f}\nt={t:.1f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=7.2, color=INK2)
    ax.axhline(0, color=INK2, linewidth=1.0)
    ax.set_xticks(x, [f"{s}\n(n={n:,})" for s, n in zip(tab["sample"], tab["events"])])
    lo = min(0, (tab[["spread_from_trade_date", "spread_from_disclosure"]] * 100).min().min())
    hi = max(0, (tab[["spread_from_trade_date", "spread_from_disclosure"]] * 100).max().max())
    ax.set_ylim(lo - 1.2, hi + 1.2)
    ax.set_ylabel("Buys minus sells\n(percentile points)")
    ax.set_title("Copy-trading after disclosure: no edge to capture", pad=18)
    _subtitle(ax, "Same events, two start dates; disclosure-date returns from same-ticker price probes")
    ax.legend(loc="lower left")
    ax.grid(axis="x", visible=False)
    return _save(fig, path)


# ------------------------------------------------------------------ WSB / sentiment
def wsb_overview(wsb: pd.DataFrame, fg: pd.Series, path: Path):
    daily = wsb.groupby("date")["mentions"].sum()
    fig, axes = plt.subplots(2, 1, figsize=(10, 5.4), sharex=True)
    ax = axes[0]
    ax.plot(daily.index, daily.rolling(7).mean(), color=BLUE, linewidth=1.6)
    ax.set_ylabel("Ticker mentions / day\n(7-day avg)")
    ax.set_title("WallStreetBets attention and the WSB Fear & Greed index", pad=8)
    ax = axes[1]
    f = fg[fg.index >= daily.index.min() - pd.Timedelta(days=30)]
    ax.plot(f.index, f.rolling(5, min_periods=1).mean(), color=BLUE, linewidth=1.6)
    for y, lbl in [(20, "extreme fear"), (80, "extreme greed")]:
        ax.axhline(y, color=MUTED, linewidth=0.9)
        ax.text(f.index.min(), y + 2, lbl, fontsize=7.5, color=INK2)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Fear & Greed\n(0 fear – 100 greed)")
    return _save(fig, path, "Two panels, two scales (no dual axis). Data ends 21 Feb 2025.")


def wsb_quintiles(res: dict, path: Path):
    q = res["quintiles"]["mean"]
    vals = [res["unmentioned"]["mean"], *q.values]
    labels = ["Not\nmentioned", *[f"Q{int(i) + 1}" for i in q.index]]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    colors = [NEUTRAL] + [BLUE] * len(q)
    ax.bar(range(len(vals)), (np.array(vals) - 0.5) * 100, width=0.55, color=colors)
    ax.axhline(0, color=INK2, linewidth=1.0)
    ax.set_xticks(range(len(vals)), labels)
    ax.set_xlabel("Abnormal WSB attention quintile (mentioned stocks), prior 7 days")
    ax.set_ylabel("Return rank vs median\n(percentile points)")
    ax.set_title("WSB: steady popularity did well, attention spikes did worse", pad=18)
    _subtitle(ax, "Congress-probed stocks Jan-2022–Feb-2025, ranked within week; Q5 = biggest spike vs own baseline")
    ax.grid(axis="x", visible=False)
    return _save(fig, path)


# ------------------------------------------------------------------ lobbying / contracts
def lobbying_overview(lob: pd.DataFrame, qspend: pd.DataFrame, path: Path):
    themes = lob.explode("themes").groupby("themes").size().sort_values()
    themes = themes[themes.index != "Other"].tail(10)
    top = qspend.groupby("ticker")["spend"].sum().sort_values().tail(12) / 1e6
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax = axes[0]
    ax.barh(range(len(themes)), themes.values, height=0.55, color=BLUE)
    ax.set_yticks(range(len(themes)), themes.index, color=INK2, fontsize=8.5)
    ax.set_xlabel("LD-2 reports mentioning the theme")
    ax.set_title("What companies lobby on", fontsize=10.5, pad=8)
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    ax.barh(range(len(top)), top.values, height=0.55, color=BLUE)
    for i, v in enumerate(top.values):
        ax.text(v + top.max() * 0.01, i, f"${v:.1f}m", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(top)), top.index, color=INK2, fontsize=8.5)
    ax.set_xlabel("Lobbying spend, last 4 quarters ($m, de-duplicated)")
    ax.set_title("Largest corporate lobbying budgets", fontsize=10.5, pad=8)
    ax.grid(axis="y", visible=False)
    return _save(fig, path, "Self-filers' expenses replace outside firms' income for the same quarter (OpenSecrets rule).")


def contracts_overview(con: pd.DataFrame, path: Path):
    cat = con.groupby("category")["amount"].agg(["sum", "size"]).sort_values("sum")
    top = con.groupby("ticker")["amount"].sum().sort_values().tail(12) / 1e6
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    ax.barh(range(len(cat)), cat["sum"] / 1e6, height=0.55, color=BLUE)
    for i, (v, n) in enumerate(zip(cat["sum"] / 1e6, cat["size"])):
        ax.text(v + cat["sum"].max() / 1e6 * 0.01, i, f"{n} awards", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(cat)), cat.index.str.replace("_", " "), color=INK2, fontsize=8.5)
    ax.set_xlabel("Obligated $m (one month)")
    ax.set_title("Contract actions by type", fontsize=10.5, pad=8)
    ax.grid(axis="y", visible=False)
    ax = axes[1]
    ax.barh(range(len(top)), top.values, height=0.55, color=BLUE)
    ax.set_yticks(range(len(top)), top.index, color=INK2, fontsize=8.5)
    ax.set_xlabel("Obligated $m (one month)")
    ax.set_title("Largest federal contract recipients", fontsize=10.5, pad=8)
    ax.grid(axis="y", visible=False)
    return _save(fig, path)


# ------------------------------------------------------------------ screen
def screen_top(scr: pd.DataFrame, weights: dict, path: Path, n: int = 20):
    top = scr.head(n)[::-1]
    comps = [("congress_breadth", "Congress breadth", BLUE), ("lobbying_intensity", "Lobbying intensity", ORANGE),
             ("contract_flow", "Contract flow", AQUA)]
    total_w = sum(abs(v) for v in weights.values())
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    left_pos = np.zeros(len(top))
    left_neg = np.zeros(len(top))
    for key, label, color in comps:
        contrib = top[f"z_{key}"].to_numpy() * weights.get(key, 0) / total_w
        pos = np.where(contrib > 0, contrib, 0)
        neg = np.where(contrib < 0, contrib, 0)
        ax.barh(range(len(top)), pos, left=left_pos, height=0.6, color=color, label=label,
                edgecolor=SURFACE, linewidth=1.5)
        ax.barh(range(len(top)), neg, left=left_neg, height=0.6, color=color, edgecolor=SURFACE, linewidth=1.5)
        left_pos += pos
        left_neg += neg
    for i, s in enumerate(top["score"]):
        ax.text(left_pos[i] + 0.03, i, f"{s:.2f}", va="center", fontsize=7.5, color=INK2)
    ax.set_yticks(range(len(top)), [f"{t}  {str(c)[:26]}" for t, c in zip(top.index, top["company"].fillna(""))],
                  fontsize=8, color=INK2)
    ax.axvline(0, color=INK2, linewidth=1.0)
    ax.set_xlabel("Composite score = weighted rank-normal scores")
    ax.set_title(f"Top {n} stocks by government-attention score", pad=18)
    _subtitle(ax, "Segment = component contribution; net congressional buying is not scored; WSB (stale) contributes 0")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncols=3, fontsize=8)
    ax.set_xlim(min(0, left_neg.min()) - 0.05, left_pos.max() * 1.1)
    ax.grid(axis="y", visible=False)
    return _save(fig, path)


def backtest_equity(curves: dict[str, pd.Series], path: Path, title: str):
    colors = [BLUE, ORANGE, AQUA]
    fig, ax = plt.subplots(figsize=(10, 4))
    for (name, r), c in zip(curves.items(), colors):
        ax.plot(r.index, (1 + r.fillna(0)).cumprod(), color=c, linewidth=1.8, label=name)
    ax.set_yscale("log")
    ax.set_ylabel("Growth of $1 (log)")
    ax.set_title(title, pad=8)
    ax.legend(loc="upper left")
    return _save(fig, path)
