"""Command-line interface.

    python -m capitol_alpha research           # evidence, figures, screen
    python -m capitol_alpha screen --top 30    # print the latest screen
    python -m capitol_alpha dossier NVDA       # everything about one ticker
    python -m capitol_alpha recent --days 14   # latest congressional disclosures
    python -m capitol_alpha backtest           # price-based tests (needs yfinance)
"""
from __future__ import annotations

import argparse
import logging
import sys

import pandas as pd


def _screen_and_skill():
    from .config import SETTINGS
    from .pipeline import load_events
    from .research import member_skill
    from .screen import build_screen

    _, ev = load_events()
    skill, _ = member_skill(ev)
    path = SETTINGS.paths.outputs / "screen_latest.csv"
    if path.exists():
        scr = pd.read_csv(path, index_col=0)
    else:
        scr, _ = build_screen(events=ev, skill=skill["skill"])
    return ev, scr, skill


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="capitol_alpha", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("research", help="run all evidence tests, figures and the screen")
    s = sub.add_parser("screen", help="build and print the screen")
    s.add_argument("--asof", default=None)
    s.add_argument("--top", type=int, default=25)
    s.add_argument("--view", choices=["overweight", "neutral", "underweight"], default=None)
    d = sub.add_parser("dossier", help="full breakdown for one ticker")
    d.add_argument("ticker")
    r = sub.add_parser("recent", help="latest congressional disclosures")
    r.add_argument("--days", type=int, default=14)
    b = sub.add_parser("backtest", help="price-based event studies & portfolios")
    b.add_argument("--start", default="2015-01-01")
    b.add_argument("--prices-csv", default=None, help="long CSV with date,ticker,adj_close (else yfinance)")
    b.add_argument("--cost-bps", type=float, default=10.0)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)

    if args.cmd == "research":
        from .pipeline import run_research
        res = run_research()
        print(f"done in {res['runtime_s']:.0f}s -> outputs/ (results.json, screen_latest.csv, figures/, tables/)")
    elif args.cmd == "screen":
        from .config import SETTINGS
        from .pipeline import load_events
        from .research import member_skill
        from .screen import build_screen
        _, ev = load_events()
        skill, _ = member_skill(ev)
        scr, meta = build_screen(asof=args.asof, events=ev, skill=skill["skill"])
        from .screen import screen_markdown
        scr.to_csv(SETTINGS.paths.outputs / "screen_latest.csv")
        (SETTINGS.paths.outputs / "screen_snapshot.md").write_text(screen_markdown(scr, meta["asof"]))
        view = scr if args.view is None else scr[scr["model_view"] == args.view]
        cols = ["company", "score", "score_pctile", "model_view", "buyers_90d", "sellers_90d",
                "congress_events_365d", "lobby_spend_ttm", "contract_amount_nonroutine", "notes"]
        print(f"Screen as of {meta['asof']:%Y-%m-%d}: {meta['n_tickers']} tickers")
        print(view[[c for c in cols if c in view]].head(args.top).to_string())
    elif args.cmd == "dossier":
        from .dossier import dossier
        ev, scr, skill = _screen_and_skill()
        print(dossier(args.ticker, ev, scr, skill["skill"]))
    elif args.cmd == "recent":
        from .congress import qualified_mask
        from .pipeline import load_events
        _, ev = load_events()
        asof = ev["public_date"].max()
        x = ev[qualified_mask(ev) & (ev["public_date"] > asof - pd.Timedelta(days=args.days))]
        x = x.sort_values(["public_date", "amount_mid"], ascending=[False, False])
        x = x.assign(side=x["signal_direction"].map({1: "BUY", -1: "SELL"}))
        print(x[["public_date", "traded_date", "member", "party", "ticker", "side", "asset_class",
                 "amount_low", "filing_lag_days", "high_activity_member"]].to_string(index=False))
    elif args.cmd == "backtest":
        from .pipeline import run_price_backtests
        from .prices import FrameProvider, YFinanceProvider
        prov = FrameProvider.from_long_csv(args.prices_csv) if args.prices_csv else YFinanceProvider()
        out = run_price_backtests(prov, start=args.start, cost_bps=args.cost_bps)
        print(pd.DataFrame(out["event_study"]["buys"]).T.to_string())
        print("-> outputs/results_prices.json, outputs/tables/prices_*.csv, figures/20_backtest_equity.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
