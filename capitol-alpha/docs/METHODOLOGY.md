# Methodology: every formula and where it comes from

Notation: *i* = stock, *d* = date, *c* = cohort (week or month), *T* = as-of date of the Quiver export.
Code references point to `src/capitol_alpha/`. Full citations are in [REFERENCES.md](REFERENCES.md).

---

## A. Point-in-time rules (no look-ahead)

| Rule | Implementation | Why |
|---|---|---|
| A congressional trade becomes information on its **public date** `D = Quiver upload` if the upload is ≤ 7 days after filing, else `Filed + 1 day`; never earlier than the trade date | `congress.clean_trades` | the trade date is unknown to the public for a median 28 days |
| All member / ticker features at an event use only events with `public_date ≤ D` (cluster counts: *other* members' disclosures in `(D−30, D]`) | `congress.add_member_features`, `add_ticker_cluster_features`, `research.congress_flow_at` (strictly `< D`) | avoids counting later disclosures |
| WSB features for decision date *d* use data up to *d − 1* | `wsb.features_at(lag_days=1)` | Quiver's daily file is complete only after the day ends |
| Lobbying known at *d* = reports **filed** before *d* | `research.lobbying_test`, `lobbying.ticker_features(asof)` | quarter-end ≠ filing date |
| Price-based entry at the close of the first trading day **strictly after** `D` | `backtest._entry_index` (`searchsorted(..., side="right")`) | a filing released during day *D* cannot be traded at *D*'s close |
| Walk-forward ML: train only on rows dated before `start(test month) − 1.5 × horizon` | `model.WalkForwardRanker` | purging overlapping labels (López de Prado 2018, ch. 7) |

Unit tests covering these rules: `tests/test_congress.py::test_cluster_features_ignore_future_disclosures`,
`test_member_activity_counts_only_prior_disclosures`, `test_public_date_uses_live_upload_or_day_after_filing`,
`tests/test_datasets.py::test_wsb_quality_and_point_in_time_features`,
`tests/test_backtest.py::test_event_study_no_lookahead_on_weekend_disclosure`,
`test_walk_forward_purges_overlapping_labels`.

---

## B. Outcome variable without a price feed

**Quiver excess return** (verified in the data audit, DATA_DICTIONARY §1):

$$ER_i(d) = 100\left[\frac{P_i(T)}{P_i(d)} - \frac{S(T)}{S(d)}\right]$$

with $P$ the stock price and $S$ SPY. Properties used:

1. Same-cohort comparisons cancel the SPY term and share the horizon:
   $ER_i(d) - ER_j(d) = 100\,[P_i(T)/P_i(d) - P_j(T)/P_j(d)]$.
2. **Price probe** (`er_probe.ERProbe`): every (ticker, trade date) pair in the congressional file reveals the
   excess return a buyer on that date earned until *T*. The copy-trade outcome of an event disclosed on *D* is
   the ER of the first same-ticker probe dated in `[D, D+5]` (median gap 2 days; 20% of events covered).
3. **Within-cohort percentile rank** (`evaluation.cohort_percentile`):
   $u_{i} = (\text{rank}_c(ER_i) - 0.5)/n_c \in (0,1)$, so 0.5 is the median stock of its cohort. Ranking removes
   the common market move and horizon and tames the extreme skewness of multi-year buy-and-hold returns
   (Bessembinder 2018 shows most individual stocks underperform the index over long horizons; ranks are also used
   for characteristics by Gu, Kelly & Xiu 2020).

Limitations: horizons differ across cohorts (a few weeks to 14 years); probes exist only for tickers Congress
trades (a large-cap-heavy universe); delisted stocks lack ER (survivorship). Price-based tests (§E) remove all three.

---

## C. Statistical tests

**C1. Buy-minus-sell spread** (`research.buy_sell_spread`). Per cohort *c* with ≥3 buys and ≥3 sells,
member-equal weights $w = 1/n_{c,\text{member}}$:
$$s_c = \bar u_{c}^{\text{buy}} - \bar u_{c}^{\text{sell}}, \qquad \hat s = \frac{1}{C}\sum_c s_c$$
The logic of comparing purchases with sales follows Ziobrowski et al. (2004, 2011), Eggers & Hainmueller (2013)
and Belmont et al. (2022); insider-trading analogue: Lakonishok & Lee (2001).

**C2. Newey–West standard error** of a mean (`evaluation.newey_west_se`), Bartlett kernel, *L* lags:
$$\hat\Omega = \hat\gamma_0 + 2\sum_{l=1}^{L}\Big(1-\frac{l}{L+1}\Big)\hat\gamma_l,\qquad \text{se}(\bar x)=\sqrt{\hat\Omega/n}$$
Newey & West (1987); default $L=\lfloor 4(n/100)^{2/9}\rfloor$ (Newey & West 1994). Cohorts that end on the same *T*
overlap almost completely, so long lags are used (26 weeks / 12 months).

**C3. Moving-block bootstrap CI** (`evaluation.block_bootstrap_ci`): resample blocks of consecutive cohorts
(Künsch 1989), 2,000 draws, 95% percentile interval.

**C4. Rank information coefficient** (`evaluation.rank_ic`, `ic_summary`):
$$IC_c = \text{Spearman}(x_{i,c}, u_{i,c}),\qquad \overline{IC},\quad t = \overline{IC}/\text{se}_{NW},\quad ICIR = \overline{IC}/\sigma_{IC}\cdot\sqrt{\text{periods per year}}$$
Grinold (1989), Grinold & Kahn (2000). Fundamental law of active management: $IR \approx IC\sqrt{\text{breadth}}$.

**C5. Fama–MacBeth regressions** (`evaluation.fama_macbeth`): each cohort,
$u_{i,c} = a_c + \sum_k b_{k,c}\, z_{k,i,c} + e_{i,c}$ with features z-scored within cohort; report
$\bar b_k$ with Newey–West t-statistics. Fama & MacBeth (1973).

**C6. Multiple testing.** 28 feature tests (14 features × buys/sells): Benjamini–Hochberg FDR at 10%
(Benjamini & Hochberg 1995, `research.benjamini_hochberg`) and the |t| ≥ 3 hurdle of Harvey, Liu & Zhu (2016)
(blue bars in figure 06).

**C7. Member skill with empirical-Bayes shrinkage** (`research.member_skill`). Raw skill of member *m* =
mean "good-call" percentile ($u$ for buys, $1-u$ for sells, ranked among all congress-traded stocks of the week).
With noise variance $\sigma^2_\varepsilon$ and between-member variance $\tau^2$:
$$\hat\theta_m = 0.5 + (\bar u_m - 0.5)\frac{n_m}{n_m + k},\qquad k=\sigma^2_\varepsilon/\tau^2$$
James & Stein (1961); the same shrinkage is used for fund-manager alpha. Persistence = rank correlation of
pre-2021 vs post-2021 skill.

**C8. Routine vs opportunistic traders** (`congress.add_member_features`). Cohen, Malloy & Pomorski (2012):
a member is *routine* if they traded in the same calendar month in each of the previous 3 years; members with
>150 disclosed events in the trailing year are flagged *high-activity* (managed accounts).

**C9. Clusters / herding** (`add_ticker_cluster_features`): number of *other* members whose discretionary
stock buys (sells) in the same ticker were disclosed in the past 30 days; bipartisan flag if both parties
bought in 90 days. Alldredge & Blank (2019) for insider clusters; Herron, Popescu & Xu (2025) for
congressional herding.

---

## D. Signals and the composite model

**D1. Congressional breadth** = $\log(1 + N_i)$, with $N_i$ the number of discretionary congressional
trade events in stock *i* disclosed in the last 365 days. Analogy: breadth of ownership
(Chen, Hong & Stein 2002).

**D2. Lobbying intensity** = $\log(1 + \text{spend}^{TTM}_i)$, trailing four report quarters, de-duplicated
(latest amendment; self-filer expenses replace outside income). Chen, Parsley & Yang (2015) — high
lobbying-intensity portfolios outperform over the next three years; Borisov, Goldman & Gupta (2016).

**D3. Contract flow** = $\log_{10}(1 + \$\text{non-routine obligations}_{30d})$; relative size
(award ÷ market cap, bps) when market caps are supplied. Pyun (2025): contract size predicts long-term returns.

**D4. Congressional net flow** (displayed, weight 0):
$$F_i = \sum_{e\in i,\ \text{365d}} \text{dir}_e \cdot 0.5^{\text{age}_e/45} \cdot w^{\text{member}}_e \cdot (\log_{10}\text{amount}_e - 2)$$
with $w^{\text{member}}=0.25$ for routine / high-activity members, 1 otherwise.

**D5. WSB abnormal attention** (weight −0.15, contrarian; only for WSB-mentioned stocks and only when the WSB data is
< 45 days old) — analogue of Da, Engelberg & Gao's (2011) ASVI:
$$AA_{i,d} = \log\Big(1+\sum_{k=0}^{6} m_{i,d-k}\Big) - \log\big(1 + 7\cdot\text{median}(m_{i,d-34..d-7})\big)$$
plus call/put ratio $\log\frac{1+\text{calls}_{7d}}{1+\text{puts}_{7d}}$, hype per mention and mention-weighted sentiment.

**D6. Normalisation**: rank-to-normal score $z_i = \Phi^{-1}\big((\text{rank}_i - 0.5)/n\big)$ across the screen
universe (robust to heavy tails and to zero-inflated inputs; `model.rank_normal`).

**D7. Composite** (`model.CompositeScore`):
$$\text{Score}_i = \frac{\sum_k w_k z_{k,i}}{\sum_k |w_k|},\qquad w = (0.40,\ 0.40,\ 0.20,\ 0,\ -0.15)$$
for (breadth, lobbying, contracts, net flow, WSB spike). Weights follow the measured information coefficients
(breadth 0.091, lobbying 0.142, contracts untested → literature prior, net flow −0.002 → 0, WSB spike among
mentioned stocks −0.100), shrunk toward zero and rounded toward equal weights between the two best-evidenced
components; a missing or stale component gets z = 0 (neutral). Linear composites of standardised signals are the industry default (Grinold & Kahn 2000),
and simple weights are hard to beat out of sample (DeMiguel, Garlappi & Uppal 2009). `model.ic_weights`
implements the alternative $w_k \propto \max(0, (1-\lambda)\,IC_k)$.
Model view: top 20% of the score = *overweight candidate*, bottom 20% = *underweight*, rest neutral.

**D8. Market-timing overlay** (`timing.exposure_overlay`), equity exposure in [0.5, 1.5]:
$$E_d = 1 + 0.25\cdot\big(\mathbb 1[\text{FG}_{5d}<20] - \mathbb 1[\text{FG}_{5d}>80]\big) + 0.25\cdot\text{clip}(z^{NPR}_{m-1}, -2, 2)/2$$
with the contrarian sentiment logic of Baker & Wurgler (2006, 2007) and Brown & Cliff (2005), and the aggregate
congressional net-purchase ratio $NPR_m = \frac{1}{M}\sum_{\text{members}}\frac{\#buys - \#sells}{\#buys + \#sells}$
(members equal-weighted, lagged one month; Lakonishok & Lee 2001 show aggregate insider buying is contrarian and
predicts market returns). **Hypothesis only** until validated on index prices with `timing.evaluate_overlay`.

---

## E. Price-based validation (run locally with prices)

**E1. Buy-and-hold abnormal return** (Barber & Lyon 1997), from entry $t_0$ (first close after the public date):
$$BHAR_i(h) = \prod_{k=1}^{h}(1+r_{i,t_0+k}) - \prod_{k=1}^{h}(1+r_{m,t_0+k})$$
signed by the bet direction; summarised per disclosure month to handle event clustering (MacKinlay 1997).

**E2. Calendar-time portfolio** (Jaffe 1974; Mitchell & Stafford 2000; Fama 1998): each day hold every stock with an
event in the previous *h* trading days (equal or amount weight, max 10% per name), daily return
$r_{p,t}=\sum_i w_{i,t} r_{i,t}$, costs $c\cdot\sum_i|w_{i,t}-w_{i,t-1}|$ (default *c* = 10 bps), alpha from
$r_{p,t}-r_{f,t} = \alpha + \beta' f_t + \varepsilon_t$ with Newey–West errors; *f* = market (default) or
Fama–French/Carhart factors if supplied.

**E3. Performance statistics**: CAGR, annualised volatility, Sharpe $\bar r/\sigma\sqrt{252}$, Sortino, maximum drawdown,
Calmar, hit rate (`evaluation.performance_stats`).

**E4. Probabilistic and Deflated Sharpe Ratio** (Bailey & López de Prado 2012, 2014):
$$PSR(SR^*) = \Phi\!\left(\frac{(\widehat{SR}-SR^*)\sqrt{n-1}}{\sqrt{1-\hat\gamma_3\widehat{SR}+\frac{\hat\gamma_4-1}{4}\widehat{SR}^2}}\right),\quad
SR^*_0=\sqrt{V[\widehat{SR}]}\Big((1-\gamma)\Phi^{-1}(1-\tfrac1N)+\gamma\,\Phi^{-1}(1-\tfrac1{Ne})\Big)$$
$DSR = PSR(SR^*_0)$ with *N* = number of strategy variants tried and γ the Euler–Mascheroni constant.

**E5. Walk-forward gradient boosting** (`model.WalkForwardRanker`): LightGBM (Ke et al. 2017) retrained each month on an
expanding window with a purge gap; tree ensembles for return prediction follow Gu, Kelly & Xiu (2020).
