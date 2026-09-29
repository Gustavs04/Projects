# Capitol Alpha: can government trading data predict stock returns?

*Research report. Data: Quiver Quantitative exports downloaded 2026-09-29 (Quiver's `excess_return`
as-of date is 2026-09-23). All numbers come from `outputs/results.json` and `outputs/tables/`. Rerun
`python -m capitol_alpha research` to refresh them.*

> **Not investment advice.** This is a research tool. Every result here is in-sample evidence from
> 2012–2026, much of it measured with Quiver's own return field rather than a full price history
> (see §3 and §8).

---

## 1. Executive summary

**The question.** You asked whether the stocks members of Congress trade, together with corporate lobbying,
federal contracts and WallStreetBets chatter, can be turned into a screen and a model that says *what* to buy
and *when*.

**Does something like this exist?** Yes, and plenty of it:
- **Trackers:** Quiver, Capitol Trades, Unusual Whales, Autopilot.
- **"Congress Buys" copy strategies:** Quiver's Congress Buys is size-weighted with weekly rebalancing, and its published figures are hypothetical backtests.
- **ETFs:** NANC (Democrats) and KRUZ (Republicans), launched February 2023.
- **Academic work:** a large literature (§2). Before the 2012 STOCK Act, studies found abnormal returns of 6–12% a year. Most post-2012 studies find none. The exceptions are specific pockets: members who rise to leadership, bearish "negative" trades, and short windows before disclosure.

**What the data says (verified here):**

| # | Finding | Evidence |
|---|---|---|
| 1 | **Copying congressional trades does not beat the market on average.** Disclosed purchases trail SPY: median −5.6% within six months and −11.6% over 6–12 months. Only 32–36% of them beat SPY. | Fig. 04 |
| 2 | **Buys are no better than sells.** Within the same week, stocks members bought did no better than stocks they sold: −0.7 percentile points, t = −1.4, 664 weekly cohorts, 79,508 trades. The same holds measured from the public disclosure date (−1.4 pts, t = −1.5). | Fig. 05, 09 |
| 3 | **Net congressional buying of a stock has zero predictive power.** IC = −0.002 (t = −0.25) across 82,455 observations, 2015–2026. | Fig. 07 |
| 4 | **What does predict returns is *how much* government attention a stock gets.** Congressional trading activity (IC 0.09, t = 6.1, positive in 90% of months), lobbying spend (IC 0.14, t = 4.8) and WSB mention volume (IC 0.20) all predict the same thing. This is largely the 2015–2026 **mega-cap effect**: excluding the 10 most-traded stocks cuts the congressional-activity IC to 0.03 (t = 1.7). | Fig. 06, 07, 11 |
| 5 | **Member track records do not persist.** Pre-2021 vs post-2021 skill correlates at 0.08. Popular names like Pelosi (0.51), Tuberville (0.50) and Khanna (0.50) sit at the no-skill median. | Fig. 08 |
| 6 | **WSB attention spikes are a contrarian signal.** Among WSB-mentioned stocks, a spike in attention relative to the stock's own baseline predicts lower subsequent returns (IC −0.10, t = −5.4; t = −4.9 controlling for popularity), as the attention literature predicts. | Fig. 11 |
| 7 | **The raw data needs heavy interpretation.** Two members file 47% of all trades, mostly through managed accounts. 13% of trades are filed late. Quiver's ticker matching is wrong for ~4% of lobbying rows and for whole blocks of contracts. Lobbying amendments double-count. WSB "tickers" like V, E and R are English words. | DATA_DICTIONARY |

**So is the idea feasible?** A *return predictor based on what Congress buys and sells* is not supported by this data or
by the post-2012 literature, and building one would mostly fit noise. What **is** feasible, and what this repo delivers:

1. **A government-flow screen** covering 1,704 stocks. It shows how each stock is traded by Congress, lobbied for, contracted
   and discussed on WSB, with a per-ticker dossier (`capitol-alpha dossier TICKER`).
2. **An evidence-weighted composite score** of 0.4 congressional breadth + 0.4 lobbying intensity + 0.2 contract flow − 0.15
   WSB attention spike. It is a *slow, government-relevance tilt*, not an insider-information signal.
3. **A signal lab** that re-tests every idea with the right statistics. That includes the price-based event studies and portfolio
   backtests you can run locally (`capitol-alpha backtest`), which were blocked in the build environment.

---

## 2. What has been done before

| Study / product | Sample | Result |
|---|---|---|
| Ziobrowski et al. (2004) JFQA | Senate 1993–98 | Mimicking portfolio beats the market by ~12%/yr |
| Ziobrowski et al. (2011) Business & Politics | House 1985–2001 | ~6%/yr |
| Eggers & Hainmueller (2013) J. Politics | 2004–08 | Members would have done better in index funds |
| Karadas (2019) Financial Review | 2004–10 | Powerful Republicans' buy-minus-sell >35%/yr at 1-week horizon; gone after STOCK Act |
| Huang & Xuan (SSRN) | 2010–13 | Outperformance before the STOCK Act, none after |
| Belmont, Sacerdote, Sehgal & Van Hoek (2022) J. Public Econ. | 2012–20 | No outperformance. House buys trail by 26 bp over 6 months; returns look like random picks |
| Karadas & Schlosky (2024) IREF | 181k trades 2004–22 | Members buy more when uncertainty is high |
| Herron, Popescu & Xu (2025) Financial Management | 2012–23 | Buys earn small abnormal returns that *shrink when members herd* |
| Molk & Partnoy (2025) Indiana L.J. | ~150k trades 2012–23 | Shorts, puts and inverse funds earn 1–1.5% extra in the next week; longs do not |
| Pyun (2025) SSRN | PTRs | Predictability stronger from the trade date than the report date, but some remains after disclosure |
| Wei & Zhou (2025) NBER 34524 | Leaders vs peers | Leaders outperform matched peers by 47 pp/yr *after* rising to leadership |
| Blonien, Crane & Crotty (2025) SSRN | Bayesian model | Informed trades exist but are rare; fund trades less informed |
| Chen & Sacerdote (2026) NBER 35041 | 2012–23 | Congressional trades look like uninformed retail trading and follow social-media sentiment |
| Equibles (2026) research note | 17,859 disclosures | Copying after disclosure trails the S&P by 5.4 pts over one year; buys − sells = +1.1 pts (t = 1.15) |
| NANC / KRUZ ETFs, Quiver "Congress Buys" | 2023– | Live copy products. NANC +44% vs KRUZ +22% since launch (etf.com, 2025); Quiver's figures are hypothetical backtests |

Adjacent literatures used for the other datasets:
- **Lobbying** (Chen, Parsley & Yang 2015; Borisov, Goldman & Gupta 2016): high-lobbying firms outperform.
- **Government contracts** (Pyun 2025): large awards predict long-run returns, mostly in large caps.
- **Retail attention** (Da, Engelberg & Gao 2011; Barber et al. 2022; Bradley et al. 2024): attention spikes → short pop, then reversal. WSB research lost its value after GameStop.
- **Sentiment** (Baker & Wurgler 2006): high sentiment → low future returns for speculative stocks.
- **Insider-trading analogues** (Lakonishok & Lee 2001; Cohen, Malloy & Pomorski 2012; Alldredge & Blank 2019): purchases, opportunistic traders and clusters carry the information.
- **Patents** (Hirshleifer, Hsu & Li 2013; Kogan et al. 2017).

Full citations: [docs/REFERENCES.md](docs/REFERENCES.md).

---

## 3. Data and how it was interpreted

Full detail: [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md). Coverage differs sharply by dataset:

![coverage](outputs/figures/01_coverage.png)

**Congressional trades** (115,812 rows; 346 members; 5,144 securities). Key decisions:
- **Timing:** the tradable date is the *public* date (upload/filing), not the trade date. The median disclosure lag is 28 days.
- **Deduplication:** multi-lot lines are collapsed into 96,897 unique events.
- **What counts as a signal:**
  - Options are parsed: call buys are bullish, put buys bearish, option sales ambiguous.
  - Inverse-ETF buys are bearish.
  - Non-discretionary lines (7.5%) are excluded: dividend reinvestment, managed/UMA/Parametric/tax-loss-harvesting accounts, mergers, transfers, "purchased in error".
- **Concentration:** 47% of rows come from two members (Khanna, McCaul), so tests weight members equally.

![activity](outputs/figures/02_congress_activity.png)
![lag](outputs/figures/03_filing_lag.png)

**The outcome variable.** No price feed was reachable from the build environment, so the tests use Quiver's own `excess_return`.
- **What it measures:** the audit shows it depends only on (ticker, trade date). It equals the stock's return minus SPY's return from the trade date to the export date.
- **Within-cohort comparison:** trades made in the same week share the same horizon and the same SPY term, so comparing their *within-week percentile ranks* is a clean cross-sectional test.
- **Copy-trade measurement:** the same field acts as a **price probe**. The ER of a same-ticker trade dated within 5 days after a disclosure gives the return a copy-trader could have earned; this covers 20% of events.
- **Known limits:** horizons vary across cohorts, delisted stocks are missing, and the universe is congress-traded (large-cap-heavy) stocks.

**Lobbying** (13,686 LD-2 reports, 1,164 tickers, Q3-2025 to Q2-2026):
- Filings are mapped to the prior quarter.
- Only the latest amendment is kept. This matters: Eli Lilly's Q3 figure fell from $18.3m to $2.7m.
- Self-filer expenses replace outside-firm income (no double counting).
- Issue codes are grouped into 14 themes, and the free text is scanned for bills and hot topics (tariffs, China, AI/chips, tax credits, drug pricing…).
- Client names are audited against the ticker's company name; 4.4% look mismatched.

![lobbying](outputs/figures/12_lobbying.png)

**Contracts** (2,920 actions, $1.59bn, one month):
- **Routine actions (56%)** are separated out: GSA supply orders, fleet vehicles, VA monthly expenditure reports, sub-$10k micro-purchases and utilities.
- **Mismatched vendors** are flagged, e.g. "James E Woodward Inc" → WWD, and 781 toner/tool orders → DNOW.
- **Signal:** what remains is new/large awards such as TPC's $315m USCG pier, MSI radio systems and PLTR's IRS/HUD work.

![contracts](outputs/figures/13_contracts.png)

**WallStreetBets and the Fear & Greed index** (ticker mentions 2021-12 → 2025-02):
- 43 word-like "tickers" were removed.
- Features: abnormal attention, call/put ratio, hype words per mention, sentiment.
- The Fear & Greed index is Quiver's WSB-sentiment index, not CNN's.
- Both end in February 2025, so they are stale for a September-2026 screen and are down-weighted automatically.

![wsb](outputs/figures/10_wsb_overview.png)

**Patents:** no patents export was included in the upload. `patents.py` is ready for it; see DATA_DICTIONARY §6
for how patent data should be read (grant lags, size bias, novelty and technology drift).

---

## 4. Methodology in one paragraph

Every test compares like with like: trades or stocks in the same week or month, ranked by subsequent excess return.
The statistics are those used in empirical asset pricing and at quant funds:
- Newey–West standard errors (with long lags, because the windows overlap)
- block-bootstrap confidence intervals
- rank information coefficients (Grinold & Kahn)
- Fama–MacBeth regressions
- Benjamini–Hochberg false-discovery control plus the Harvey–Liu–Zhu |t| ≥ 3 hurdle
- empirical-Bayes shrinkage for member track records
- the deflated Sharpe ratio for backtests

Every feature is **point-in-time**: it uses only information public before the decision date, and unit tests enforce this.
Formulas and sources: [docs/METHODOLOGY.md](docs/METHODOLOGY.md).

---

## 5. Results

### 5.1 Congressional trades vs the market
![levels](outputs/figures/04_levels_by_horizon.png)

At every horizon the median disclosed purchase trails SPY, and only 26–36% of purchases beat it. Sales look the same.
This matches Belmont et al. (2022) and the Equibles note (purchases trail by 5.36 pts over a year).

Part of it is mechanical. The typical single stock lags a cap-weighted index in a mega-cap-led market (Bessembinder 2018),
which is why the rest of the report compares buys with sells and stocks with stocks in the same week.

### 5.2 Do the stocks Congress buys beat the stocks it sells?
![spread](outputs/figures/05_buy_sell_spread.png)

| Sample | Buy − sell (pct. pts) | t (NW) | Cohorts | Events |
|---|---|---|---|---|
| All discretionary stock trades | −0.71 | −1.41 | 664 | 79,508 |
| Opportunistic members (≤150 trades/yr) | −0.95 | −1.74 | 618 | 21,314 |
| High-activity / managed accounts | +0.32 | 0.44 | 640 | 57,398 |
| House / Senate | −1.04 / +0.55 | −1.70 / 0.37 | | |
| Democrats / Republicans | −1.38 / −0.63 | −1.71 / −0.82 | | |
| Trades ≥ $50k | −0.31 | −0.19 | 308 | 4,614 |
| Clustered (other members trading the same stock) | **−1.58** | **−2.10** | 618 | 30,204 |
| 2014–19 / 2020–22 / 2023–26 | −0.76 / +0.74 / −2.15 | −1.80 / 0.67 / −2.04 | | |

No subsample shows a positive, significant edge. Clustered trades are *worse*, which is consistent with Herron et al.'s
finding that returns shrink when members herd. None of these results clears the |t| ≥ 3 multiple-testing hurdle.

### 5.3 Copy-trading after disclosure
![copy](outputs/figures/09_copy_trade.png)

On the same 17,039 events, the buy-minus-sell spread is −2.15 pts measured from the trade date (t = −2.2) and −1.4 pts
measured from the disclosure date (t = −1.5). Neither clears the |t| ≥ 3 hurdle, and both point the wrong way. For opportunistic members it goes from +1.3 pts (trade date) to −1.9 pts
(disclosure). Any edge they have is gone by the time the public can see the trade, which is the first-mover pattern Pyun (2025) describes.

### 5.4 Which trade characteristics matter?
![features](outputs/figures/06_feature_ic.png)

Fourteen features were tested separately for purchases and sales (within-month rank IC; Fama–MacBeth in `outputs/tables/`).
- **Trade characteristics show no effect:** trade size, filing lag, late filing, routine (Cohen–Malloy–Pomorski) status, a member's first position, retirement or spouse accounts.
- **Crowding features are significant** (Benjamini–Hochberg): other members buying or selling, bipartisan buying, activity in the ticker, and Republican.
- **But they work in mirror image.** The same features make buys look *better* and sells look *worse*. A stock-level effect produces exactly that pattern: heavily traded, bipartisan, Republican-held stocks outperformed whoever traded them and in whichever direction. It is not trading skill.

**Special instruments** (share of "good calls"; 0.5 = random):

| Instrument | Events | Members | Good-call percentile | t |
|---|---|---|---|---|
| Stock purchases | 41,303 | 238 | 0.500 | 0.1 |
| Stock sales (full / partial) | 2,793 / 35,516 | | 0.501 / 0.501 | 0.1 / 0.4 |
| Call-option purchases | 228 | 15 | 0.534 | 1.5 |
| Put-option purchases | 127 | 12 | 0.457 | −1.6 |
| Short sales | 127 | **2** | 0.670 | 6.5 |

Short sales look strongly informed, in line with Molk & Partnoy, but all 127 come from two members, so this is not a
signal you can generalise.

### 5.5 Are some members skilled?
![skill](outputs/figures/08_member_skill.png)

- **Dispersion:** 163 members have ≥20 trades. 15% sit outside ±2 standard errors, against 5% expected under pure chance. But trades by the same member are correlated, so the funnel overstates significance.
- **Persistence:** a pre-2021 track record has almost no relation to post-2021 performance (rank correlation 0.08 across 42 members).
- **Famous names:** Pelosi (0.51, options included), Tuberville (0.50), Khanna (0.50) and McCaul (0.51) are indistinguishable from random.
- **How the screen uses it:** track records appear in the dossier *for information only*. Leadership status, the one member attribute with strong published evidence (Wei & Zhou 2025), is not in Quiver's data; it could be added from the `unitedstates/congress-legislators` dataset.

### 5.6 Stock-level signals: flow vs attention
![flow](outputs/figures/07_stock_flow.png)

| Stock-level feature (point-in-time, 82,455 probes, 140 months) | Mean IC | t | Months > 0 |
|---|---|---|---|
| Net members buying, prior 90 days | −0.002 | −0.25 | 43% |
| Buy share of trades, prior 90 days | 0.004 | 0.30 | 49% |
| **Congressional activity, prior 365 days** | **0.091** | **6.13** | **90%** |
| … excluding the 10 most-traded tickers | 0.027 | 1.74 | 67% |

Net buying is U-shaped: heavy buying and heavy selling *both* precede outperformance, because both simply mean
"Congress trades this stock a lot". The activity effect is concentrated in the top decile (+8.6 pts) and grew
over time: IC −0.02 in 2015, 0.17 in 2021, 0.14 in 2026. That is the signature of the mega-cap bull market, and it is
consistent with breadth-of-ownership effects (Chen, Hong & Stein 2002).

### 5.7 WallStreetBets
![wsb q](outputs/figures/11_wsb_quintiles.png)

Among congress-probed stocks, January 2022 to February 2025 (21,164 probes, 164 weeks):

| Feature | All probes: IC (t) | Mentioned stocks only: IC (t) |
|---|---|---|
| Mentioned in last 7 days | 0.162 (16.4) | — |
| log mentions, 7 days | 0.204 (18.3) | 0.253 (11.0) |
| **Abnormal attention (spike vs own baseline)** | 0.039 (3.0) | **−0.100 (−5.4)** |
| Hype words per mention | 0.210 (9.4) | 0.211 (10.7) |
| Call/put ratio | 0.058 (1.9) | 0.034 (1.1) |
| Sentiment | −0.007 (−0.2) | −0.005 (−0.2) |

- **Popularity** (steadily high mention counts) went with outperformance: again the mega-caps.
- **Spikes** relative to a stock's own baseline went with *underperformance*. This holds controlling for the mention level (Fama–MacBeth −0.031, t = −4.9) and weakens outside the top-10 names (t = −1.8). It matches Da et al. (2011) and Barber et al. (2022).
- **Sentiment** has no predictive value.

### 5.8 Lobbying (exploratory: one year of data)
Across 7,329 probes dated after each quarterly filing wave (44 weeks):
- The lobbying-spend IC is 0.142 (t = 4.8), using only original filings known at each date.
- It survives controlling for congressional activity (Fama–MacBeth coefficient 0.0035 per log-dollar, t = 3.2). That means a company spending $10m a year ranks about 6 percentile points higher than a non-lobbying peer.
- The direction matches Chen, Parsley & Yang (2015). But the horizon is under a year and spend scales with firm size, so treat it as a tilt, not a proven anomaly.

### 5.9 Contracts and market timing (descriptive only)
- **Contracts:** one month of awards cannot be back-tested, and neither can market timing without index prices.
- **Fear & Greed history:** 17% extreme greed, 42% greed, 19% neutral, 13% fear, 10% extreme fear. The extreme-fear episodes in 2022 coincided with the bear-market lows, which is at least consistent with the contrarian use proposed in the literature.
- **Aggregate congressional net buying** (members equal-weighted) is published monthly in `congress_monthly_net_buying.csv`.
- **The overlay** in `timing.py` is a *hypothesis* until `capitol-alpha backtest` validates it on SPY.

---

## 6. The model and the screen

**Score** (rank-normal cross-sectional scores; weights from §5, shrunk and rounded):

| Component | Weight | Measured evidence | Literature |
|---|---|---|---|
| Congressional breadth: log(1 + events in 365 days) | 0.40 | IC 0.091 (t 6.1); ex-top-10 0.027 | Chen–Hong–Stein breadth |
| Lobbying intensity: log(1 + TTM spend) | 0.40 | IC 0.142 (t 4.8); FM t 3.2 | Chen–Parsley–Yang 2015 |
| Contract flow: log $ non-routine awards, 30 days | 0.20 | untestable (one month) | Pyun 2025 |
| WSB abnormal attention (mentioned stocks, fresh data only) | −0.15 | IC −0.100 (t −5.4) | Da et al. 2011; Barber et al. 2022 |
| Congressional net buying | 0 | IC −0.002 (t −0.25) | Belmont et al. 2022 |

**How to read the views:**
- **overweight candidate** = top 20% of the score; **underweight** = bottom 20%.
- **Notes** flag bipartisan buying, several members selling, doubled lobbying, large new awards, lobbying topics and suspect ticker matches.

**Top 15 as of 2026-09-23** (full list: [outputs/screen_snapshot.md](outputs/screen_snapshot.md), all columns:
`outputs/screen_latest.csv`):

| # | Ticker | Company | Score | Congress events 365d | Buyers / sellers 90d | Lobbying TTM | Contracts 30d |
|---|---|---|---|---|---|---|---|
| 1 | AMZN | Amazon.com | 2.27 | 67 | 3 / 3 | $17.7m | |
| 2 | T | AT&T | 2.10 | 38 | 3 / 2 | $11.2m | $0.4m |
| 3 | PLTR | Palantir | 2.03 | 34 | 3 / 0 | $6.9m | $17.3m |
| 4 | ABT | Abbott Laboratories | 1.99 | 39 | 3 / 5 | $4.6m | $9.0m |
| 5 | ACN | Accenture | 1.97 | 39 | 5 / 2 | $3.0m | $44.4m |
| 6 | MU | Micron Technology | 1.96 | 48 | 4 / 2 | $3.3m | $0.6m |
| 7 | IBM | IBM | 1.86 | 39 | 3 / 3 | $2.8m | $5.7m |
| 8 | BSX | Boston Scientific | 1.76 | 40 | 3 / 3 | $2.4m | $0.2m |
| 9 | DELL | Dell Technologies | 1.75 | 16 | 1 / 0 | $6.0m | $64.3m |
| 10 | UBER | Uber | 1.69 | 50 | 3 / 2 | $3.6m | |
| 11 | BA | Boeing | 1.67 | 13 | 2 / 2 | $10.7m | $0.7m |
| 12 | INTU | Intuit | 1.62 | 43 | 3 / 3 | $3.9m | |
| 13 | LLY | Eli Lilly | 1.60 | 23 | 2 / 2 | $12.2m | |
| 14 | SPGI | S&P Global | 1.56 | 32 | 2 / 2 | $1.4m | $1.5m |
| 15 | MA | Mastercard | 1.52 | 35 | 1 / 4 | $5.5m | |

![screen](outputs/figures/14_screen_top.png)

The list is dominated by large, politically exposed companies. That is by design: it is what the evidence supports.
Do not read it as "Congress knows something about AMZN".

---

## 7. How to actually use this when investing

1. **Treat the score as a slow tilt, not a trade trigger.**
   - Rebalance monthly (lobbying data changes quarterly, contracts monthly).
   - Use it to *choose among* stocks you would already consider, or to overweight them against an index core. The evidence is a cross-sectional ranking effect, not an absolute-return forecast.
2. **Don't chase individual disclosures.** Within-week buys are no better than sells, and whatever edge exists is gone by disclosure. Use `capitol-alpha recent` and the dossier for *awareness*: political risk, upcoming regulation, lobbying on tariffs or drug pricing.
3. **Use the red flags.**
   - Several members selling, lobbying spend collapsing, or a WSB attention spike (when WSB data is fresh) are reasons to look harder, not to buy.
   - Clustered congressional buying underperformed in this sample.
4. **Size positions sensibly.** The attention tilt is mostly mega-cap exposure, so it adds little diversification to an S&P 500 core. Cap single names (the backtest engine uses 10%) and prefer an index core plus a tilt.
5. **Timing ("when"):**
   - No market-timing signal could be validated here.
   - Before using the Fear & Greed / congressional-net-buying overlay, run `capitol-alpha backtest` and check that `timing_overlay` beats buy-and-hold *after* costs.
   - If it does, apply it only at extremes (±25% exposure), as the sentiment literature suggests.
6. **Re-validate before trusting it.**
   - Install `yfinance` and run `capitol-alpha backtest`. This gives disclosure-date event studies at 1–252 days and calendar-time portfolios with 10 bp costs, alphas and deflated Sharpe ratios.
   - Add market caps to size-neutralise the attention signals. If breadth and lobbying lose their significance once size is controlled, set their weights to zero and hold the index instead.
7. **Refresh the data monthly** from Quiver (same file names into `data/raw/`) and rerun `capitol-alpha research`. The evidence tables update automatically, so you will see if a signal decays or appears.

---

## 8. Cross-checks performed

| Check | Result |
|---|---|
| `excess_return` definition | identical within (ticker, trade date) for all 15,882 multi-row pairs; SPY ≈ 0 → SPY-relative, trade date to export date |
| Unit tests (31, incl. evidence-vs-output consistency) | parsing, flags, deduplication, point-in-time features, probes, NW / FM / IC maths, deflated Sharpe, lobbying quarters/amendments/de-dup, contract classes, WSB lag, composite, patents. **Known-answer backtest tests** on synthetic prices: BHAR = 1.01^h − 1, entry after disclosure (incl. weekends), turnover = 2, costs = 2 × 10 bp, long-short spread = 2%/day |
| End-to-end price pipeline | run on synthetic random-walk prices: finishes in 10 s; zero-skill data gives insignificant BHARs; long-short losses equal to the cost drag (6.9% p.a. at 21-day holds). Synthetic outputs deleted |
| Look-ahead audit | public date, cluster windows, WSB lag, lobbying filed-before, purge gap — see METHODOLOGY §A |
| Figure review | every chart re-rendered and inspected. Fixed: horizon order, legend collisions, gridlines over bars, zero-inflated z-scores (switched to rank-normal), company-name suffixes |
| Data sanity | lobbying totals checked against filings (the LLY amendment bug was found and fixed); GM's $11.4m quarter confirmed as reported; mis-mapped tickers listed |
| Literature consistency | no average edge (Belmont 2022, Eggers & Hainmueller 2013, Chen & Sacerdote 2026) ✔; herding hurts (Herron et al.) ✔; attention spikes reverse (Da et al.; Barber et al.) ✔; negative trading informative (Molk & Partnoy) — only via 2 members' short sales |

## 9. Limitations
- **No price series in the build environment** (network policy). Everything uses Quiver's `excess_return`, which has variable horizons, is survivorship-biased (7.7% missing) and only covers congress-traded tickers.
- **Size and style are uncontrolled** (no market caps or sectors in the exports). The attention effects are probably largely a mega-cap tilt.
- **Short samples:** lobbying covers one year, contracts one month, and WSB ends in February 2025. No patents file was supplied.
- **In-sample weights:** the composite weights are set from in-sample evidence, although they are shrunk, rounded and few. Out-of-sample validation is the price-based backtest.
- **Quiver's entity matching** is imperfect: suspect rows are flagged but not all can be fixed.

## 10. Extensions worth doing
1. **Leadership and committee enrichment.** Add leadership roles and committee membership from the public
   `unitedstates/congress-legislators` data. Test leaders (Wei & Zhou) and committee-industry overlap (Karadas 2019).
2. **Size neutralisation.** Rerun every IC after regressing on log market cap.
3. **Longer histories.** Use Quiver's full-history lobbying and contracts endpoints to back-test those signals across years.
4. **Patents.** Export them and add innovation-quality features (efficiency, novelty, tech drift).
