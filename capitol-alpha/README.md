# Capitol Alpha: government-flow quant screen & signal lab

A Python project that turns Quiver Quantitative's government datasets into a breakdown of how every stock is traded,
lobbied for and contracted by Washington. It adds an evidence-weighted model score and a statistics toolkit for
checking which signals actually predict returns.

| Data source | Used for |
|---|---|
| Congress trading | per-member trades, cluster/herding features, breadth, track records, copy-trade tests |
| Corporate lobbying (LD-2) | de-duplicated quarterly spend, issue themes, bills & hot topics, ticker-match audit |
| Government contracts | non-routine award flow, agency mix, award classification |
| WallStreetBets mentions & Fear/Greed | attention spikes, options sentiment, market-sentiment regime |
| Patents (optional) | innovation growth, claims, technology drift, text novelty |

**Read the research report first: [REPORT.md](REPORT.md).** Short version:
- **Copying congressional trades does not beat the market.** Buys are no better than sells (−0.7 percentile points, t = −1.4, 79,508 trades), and net congressional buying of a stock has no predictive power (IC −0.002).
- **Government *attention* does predict returns.** How much a stock is traded by Congress, lobbied for or talked about predicts higher returns (ICs 0.09–0.20). This is largely a mega-cap effect.
- **WSB attention *spikes* predict underperformance** (IC −0.10, t = −5.4).
- **The screen scores these tilts;** net congressional buying is shown but not scored.

![top of screen](outputs/figures/14_screen_top.png)

## Quick start

```bash
cd capitol-alpha
python -m venv .venv && source .venv/bin/activate
pip install -e ".[prices,ml,dev]"        # pandas, statsmodels, matplotlib, yfinance, lightgbm, pytest

# 1. Put your Quiver exports in data/raw/ (xlsx, csv or parquet; names just need to contain
#    congress / lobbying / contract / wsb / fear...greed / patent)
# 2. Run everything: evidence tests, figures, screen  (~90 s; first load of the xlsx files takes ~60 s)
capitol-alpha research

capitol-alpha screen --top 30                 # ranked screen (also writes outputs/screen_latest.csv)
capitol-alpha screen --view overweight --top 50
capitol-alpha dossier PLTR                    # everything the data says about one stock
capitol-alpha recent --days 14                # latest congressional disclosures (discretionary only)
capitol-alpha backtest --start 2015-01-01     # price-based event studies & portfolios (needs internet / yfinance)
pytest -q                                     # 26 tests incl. known-answer backtest tests
```

Without installing, `PYTHONPATH=src python -m capitol_alpha research` works too.

## What you get (`outputs/`)

| File | Content |
|---|---|
| `screen_latest.csv` | one row per stock (1,700+): congressional buys/sells/buyers/sellers/$ over 30/90/365 days, net flow, bipartisan flag, top buyers & sellers, buyers' track record, filing lag, lobbying spend/growth/firms/themes/hot topics/match audit, contract $ / agencies / largest award, WSB features & staleness, component scores, composite score, model view, notes |
| `screen_snapshot.md` | readable top-25 / bottom-10 |
| `results.json` | every headline statistic used in the report |
| `tables/*.csv` | evidence tables (spreads, ICs, Fama–MacBeth, member skill, WSB, lobbying, monthly net buying, mapping suspects, recent trades) |
| `figures/*.png` | 14 report figures (+ backtest equity curve when prices are available) |

## How the model works

```
raw Quiver exports ──► cleaning & interpretation ──► point-in-time features ──► evidence tests ──► composite score ──► screen / dossier
   (loaders.py)        (congress/lobbying/contracts/  (no look-ahead:          (research.py,       (model.py)          (screen.py,
                        wsb/patents/text.py)           public dates only)       evaluation.py)                          dossier.py)
                                                                         └──► price backtests (prices.py, backtest.py) when prices are available
```

Score = 0.40 × congressional breadth + 0.40 × lobbying intensity + 0.20 × contract flow − 0.15 × WSB attention spike
(rank-normal cross-sectional scores; stale data gets zero weight). The weights come from the measured information
coefficients and the literature. Every formula and its source is in [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

## Project layout

```
capitol-alpha/
├── REPORT.md                 research report (findings, figures, how to use it)
├── docs/
│   ├── DATA_DICTIONARY.md    how to read every dataset + data-quality findings
│   ├── METHODOLOGY.md        all formulas with academic / industry sources
│   └── REFERENCES.md         bibliography
├── src/capitol_alpha/
│   ├── config.py             paths & every tunable parameter
│   ├── loaders.py            discovery, xlsx→parquet cache, schema validation
│   ├── text.py               free-text interpretation (non-discretionary trades, options, names)
│   ├── congress.py           PTR cleaning, events, member & cluster features
│   ├── lobbying.py           LD-2 quarters, amendments, de-dup, themes, ticker audit
│   ├── contracts.py          award classification, routine filter, features
│   ├── wsb.py                ticker-noise filter, attention panel
│   ├── patents.py            optional innovation features
│   ├── timing.py             Fear & Greed regimes, congressional net buying, exposure overlay
│   ├── er_probe.py           Quiver excess_return as a price probe
│   ├── evaluation.py         Newey-West, Fama-MacBeth, IC, bootstrap, deflated Sharpe, alpha
│   ├── research.py           all evidence tests
│   ├── prices.py             yfinance / CSV price providers with cache
│   ├── backtest.py           event studies, calendar-time portfolios, costs
│   ├── model.py              composite score, IC weights, purged walk-forward LightGBM
│   ├── screen.py, dossier.py the usable outputs
│   ├── plots.py              figures
│   └── pipeline.py, cli.py   orchestration & command line
├── tests/                    pytest suite
├── data/raw/                 your Quiver exports (git-ignored: licensed data)
└── outputs/                  generated results (committed)
```

## Data notes
- **Licensing:** Quiver exports are licensed data, so `data/raw/` is git-ignored and the raw files are never committed. Only derived, aggregated outputs are.
- **Patents:** no patents export was supplied for this analysis. Drop one into `data/raw/` and it is detected automatically (see DATA_DICTIONARY §6).
- **Stale data is flagged automatically:** WSB and Fear & Greed data end in February 2025.

## Disclaimer
This is research software, not investment advice. The evidence is historical and partly in-sample, and the main
patterns are consistent with a large-cap tilt rather than exploitable insider information. Validate with
`capitol-alpha backtest` on real prices before risking money.
