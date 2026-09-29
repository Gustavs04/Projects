# Data dictionary & interpretation guide

This covers each Quiver Quantitative export: what the columns mean, how the project interprets
them, and the data-quality problems found in the audit. All numbers refer to the exports analysed on
2026-09-29. Re-running `python -m capitol_alpha research` refreshes them in `outputs/results.json`.

| Dataset (file) | Rows | Coverage | Grain |
|---|---|---|---|
| Congress Trading - full history (`congress-trading-all.xlsx`) | 115,812 | trades 2012-02 → 2026-09 (filings 2014-01 → 2026-09) | one disclosed line item of a Periodic Transaction Report |
| Corporate Lobbying - last year (`lobbying-recent.xlsx`) | 13,686 | filed 2025-09-29 → 2026-09-28 | one quarterly LD-2 report (registrant × client) |
| Government Contracts - last month (`contracts-recent.xlsx`) | 2,920 | 2026-09-03 → 2026-09-26 | one contract action mapped to a listed company |
| WallStreetBets ticker mentions - full history (`wsb-all.xlsx`) | 297,346 | 2021-12-01 → 2025-02-21 | ticker × day (only days with ≥1 mention) |
| WSB Fear & Greed index (`fear-and-greed.xlsx`) | 2,393 | 2018-08-01 → 2025-02-21 | day |
| U.S. Patents | **not supplied** | - | see §6 |

---

## 1. Congressional trading (STOCK Act Periodic Transaction Reports)

| Column | Meaning | How it is used |
|---|---|---|
| `Ticker`, `Company` | security as parsed by Quiver | tickers normalised (`BRK-B`→`BRK.B`); 1,316 rows have non-tickers (`91282CNG2` CUSIPs, `WB1`, `GLAS FUNDS, LP`) → `asset_class = other` |
| `TickerType` | ST/Stock = stock, OP/Stock Option = option, GS = government security, CS = corporate security, CT/Cryptocurrency, HN = hedge/private fund, ET = ETF, OT/PS/AB/... = other; **60% blank** (House filings) | combined with description and company-name regexes into `asset_class ∈ {stock, option, fund, other}` |
| `Traded` | trade date | **not tradable information** — nobody sees the trade until it is filed |
| `Filed` | date the PTR was filed | basis of the public date |
| `Quiver_Upload_Time` | when Quiver ingested the row. Median 666 days *after* filing, because data before Jul-2020 was back-filled | used as the public date only when it falls within 7 days of `Filed` (live ingestion); otherwise public date = `Filed` + 1 day |
| `Transaction` | Purchase, Sale, Sale (Full), Sale (Partial), Exchange (+ upper-case variants) | `direction` = +1 / −1 / 0 (exchanges from mergers are excluded) |
| `Trade_Size_USD` | STOCK-Act amount band: $1,001–15,000 (74% of rows), $15,001–50,000, … "Over $50,000,000"; a few exact amounts | parsed to low / high / midpoint. The true size is unknowable within a band |
| `Description`, `Comments`, `Subholding` | free text: option details ("CALL OPTIONS; STRIKE PRICE $330; EXPIRES 10/16/2026"), account names ("MORGAN STANLEY - SELECT UMA ACCOUNT", "… > PARAMETRIC", "TLH"), intent ("DIVIDEND REINVESTMENT", "PURCHASED IN ERROR", "TO AVOID ANY POSSIBLE CONFLICTS…") | regex flags: `non_discretionary` (DRIP, rebalancing, **managed / UMA / Parametric / tax-loss-harvesting accounts**, mergers, transfers, errors, exercises; 7.5% of rows), `retirement_account`, `spouse_or_dependent`, `option_type` (call/put), `short_sale` |
| `Name`, `BioGuideID` | member; 424 name spellings → 346 BioGuide IDs | ID is the member key; display name = modal spelling ("Perdue, David" → "David Perdue") |
| `Party`, `Chamber`, `State`, `District` | member attributes at filing | party D/R/I/L |
| `excess_return` | **Quiver's stock return minus SPY return, in %, from the trade date to a common as-of date (the export date)** | the project's outcome variable — see below |
| `Status`, `last_modified` | Quiver bookkeeping | unused |

### What `excess_return` really is (verified)
* It is a function of `(Ticker, Traded)` only: for all 15,882 ticker-date pairs with several rows, the
  value is identical (std = 0), even when rows were filed on different dates.
* SPY's own `excess_return` is ≈ 0 (−2.7% to +0.5%), IVV ≈ 0, QQQ strongly positive → it is measured
  **against SPY**.
* Magnitudes grow with the age of the trade (median −116% for trades 8–15 years old), consistent with
  a buy-and-hold window running to *today*. Simple (not log) returns: min −503% = stock −100% while
  SPY +403%.
* 7.7% missing (delisted / unpriced tickers → **survivorship bias** in any ER-based level statistic);
  41 old trades have exactly 0.0 (e.g. VOO) — treated as missing.

Therefore `ER_i(d) = 100 × [P_i(T)/P_i(d) − S(T)/S(d)]`. Two trades made the same week share the
same horizon and the same SPY term, which is why every test compares trades **within weekly/monthly
cohorts** (see METHODOLOGY.md).

### Data-quality findings
* **Concentration:** Ro Khanna (25.9%) and Michael McCaul (21.4%) file 47% of all rows, largely from
  professionally managed accounts; 72% of trade events come from members with >150 events per year.
  Any equal-weighted "copy Congress" statistic is really a statement about two managed accounts.
  Tests therefore weight members equally within each cohort.
* **Duplicates:** 11,176 rows are exact duplicates (separate lots or double entries). They are collapsed
  into 96,897 unique *events* (member × ticker × trade date × direction × asset class), summing amounts.
* **Disclosure lag:** median 28 days; 13.3% filed after the 45-day legal deadline; 2,519 rows more than
  a year late; 49 rows have filing *before* trading (data errors → lag set to missing).
* **Options:** 1,305 rows; call purchases are bullish, put purchases bearish, option *sales* ambiguous
  (closing vs writing) → `signal_direction = 0`.
* **Funds:** 3,777 rows are ETFs / mutual funds (SPY, VEA, SH, inverse funds...). Inverse-ETF purchases are
  bearish bets (Molk & Partnoy 2024).

## 2. Corporate lobbying (Lobbying Disclosure Act, LD-2)

| Column | Meaning / interpretation |
|---|---|
| `Date` | filing timestamp. LD-2s are due 20 days after quarter end, so filings cluster in Oct / Jan / Apr / Jul (3,203 / 3,234 / 3,178 / 3,199 rows vs ~100 in other months). The **report quarter = the quarter before the filing date** (Quiver drops the period column). |
| `Amount` | quarterly lobbying **income** (outside firm) or **expenses** (self-filing company), rounded to $10,000; amounts under $5,000 are reported as 0 — 7.9% of rows are 0 and are *not* "no lobbying" |
| `Client`, `Registrant` | who is represented / who lobbies. 16% of rows are self-filed (client = registrant after name normalisation) |
| `Issue` | LDA general issue-area codes, newline-separated (78 distinct). Mapped to 14 themes (Tax, Trade, Health, Defense & Security, …) |
| `Specific_Issue` | free text: bills ("H.R. 4779"), programmes (CHIPS, PEPFAR), topics. Parsed for bill counts and keyword themes: tariffs/trade, China, AI/semis, tax credits (TCJA §174, reconciliation), drug pricing (340B, PBM, MFN), defense budget (NDAA), energy, crypto, privacy/online, antitrust |
| `Ticker` | Quiver's fuzzy match of the client to a listed company |

### Interpretation rules implemented
1. **Amendments.** Re-filed / amended LD-2s land in the same inferred quarter (e.g. Eli Lilly filed seven
   self-reports on 2025-10-16, inflating Q3 to $18.3m). Keep only the **latest** filing per
   client × registrant × quarter (1,392 rows share a key).
2. **No double counting.** A self-filer's expenses include what it pays outside firms, so when a client
   self-files for a quarter its own figure replaces outside firms' income (the OpenSecrets convention).
3. **Mapping audit.** Client names are compared with the company name Congress filings give for the
   same ticker. 4.4% of comparable rows look wrong, e.g. *Thurgood Marshall College Fund → MRSH*,
   *American Psychological Association → HOLX*, *Stockbridge-Munsee Mohican Community → KBR*,
   *IntraMicron → MU*, *Southwest Airlines Pilots Assn → LUV* (a union, not the company). Some
   flags are false positives from renamed tickers (FOXA, CNR). See `outputs/tables/lobbying_mapping_suspects.csv`.

Result after cleaning: META $25.5m, GM $22.9m (a reported $11.4m in Q1-2026), AMZN $17.7m and LMT $16.4m
over the last four quarters — plausible magnitudes for the largest corporate lobbyists (before the
amendment fix LLY showed $27.8m).

## 3. Government contracts (USAspending / FPDS)

| Column | Meaning / interpretation |
|---|---|
| `Amount` | dollars **obligated** by this action. 3.4% are $0: base IDIQ / BPA vehicles (no money until task orders) or administrative actions |
| `Description` | award text; classified by ordered regex rules into 15 categories |
| `Agency` | awarding department. GSA = 49% of rows (schedule orders) |

Findings:
* 56% of actions are **routine**: GSA supply orders (781 toner/tape/tool orders mapped to DNOW —
  almost certainly a vendor mis-match), fleet vehicles (F, GM), monthly VA "EXPRESS REPORT" prime-vendor
  expenditures, maintenance, utilities, USDA food commodities, and purchases under the FAR
  micro-purchase threshold ($10,000). They are excluded from the contract signal.
* USFS equipment-rental rows embed the vendor name ("JAMES E WOODWARD INC ORDEF000685 E17" → WWD,
  "GENERAL LEE ENTERPRISES" → LEE): these small private vendors were fuzzy-matched to unrelated tickers.
* Largest real awards: TPC (USCG Kodiak pier, $315m), MSI (DHS radio systems), GD (IHS EHR), GEO (ICE
  detention), PLTR (IRS, HUD, State).
* Only **one month** of awards was exported, so the contract signal cannot be back-tested here and
  relative size (award ÷ market cap), which is what the literature says matters, needs market caps
  (`YFinanceProvider.market_caps`).

## 4. WallStreetBets ticker mentions

| Column | Meaning |
|---|---|
| `Mentions` | comments/posts mentioning the ticker that day |
| `Calls`, `Puts` | of those, how many talk about calls / puts → options bullishness |
| `YOLO`, `Rocket`, `Diamonds`, `Moon`, `FOMO`, `Stimulus` | counts of WSB slang/emoji → hype intensity |
| `Sentiment` | mean compound sentiment in [−1, 1] (Quiver does not document the model; the scale matches VADER) |
| `Time` (epoch ms), `Datetime` | day |

Findings:
* **Ticker noise:** single-letter and word-like "tickers" (V, E, R, J, L, X, C, B, W, G, K, Z, H,
  SAVE, GOOD, EV, BTC, …) appear on most days (typically >85%) with ~1/3 the call/put intensity of real tickers
  (0.09 vs 0.25). They are English words. 43 tickers are excluded by rule plus a data-driven test
  (≥1,000 mentions and call/put intensity < 0.12), see `wsb_ambiguous_tickers.csv`. Legitimate but
  quiet stocks (ASML, NBIS) can be caught by the data-driven rule; the list is reviewable.
* The whole sample is **post-GameStop**, when WSB research lost its predictive value (Bradley et al. 2024).
* The export **ends 2025-02-21**: 19 months stale for a September-2026 screen, so WSB features are
  shown but automatically carry zero weight (staleness rule: 45 days).

## 5. WSB Fear & Greed index
Quiver's index of the bullishness of WSB discussion, 0 (fear) to 100 (greed); this is **not** CNN's
index. Daily, including weekends from 2019. Its time spent in each regime was 17% extreme greed (>80),
42% greed, 19% neutral, 13% fear and 10% extreme fear (<20). Lows came in mid/late-2022 and highs in
late 2024. It also ends 2025-02-21.

## 6. U.S. Patents (not supplied)
No patents export was among the uploaded files. `capitol_alpha/patents.py` auto-detects the columns
of a Quiver or PatentsView export (ticker, grant date, claims, CPC/IPC classes, title/abstract) and builds:
count & growth, mean claims (scope/quality; Lanjouw & Schankerman 2004), technology breadth,
technology drift (change in the firm's CPC mix, similar in spirit to Quiver's "Tech Drift"), and
text novelty (1 − max TF-IDF similarity to the firm's earlier patents; after Kelly et al. 2021).
How to read patent data:
* grants lag applications by ~2–3 years → a grant is old news about R&D done years ago;
* counts scale with firm size → use growth, per-R&D efficiency (Hirshleifer, Hsu & Li 2013) or
  quality/novelty, not raw counts;
* the value of a patent is revealed in the few days around its grant (Kogan et al. 2017), so
  patent signals are slow "quality/innovation" tilts, not trading triggers.
It is unit-tested on synthetic data only; drop the export into `data/raw/` to include it.
