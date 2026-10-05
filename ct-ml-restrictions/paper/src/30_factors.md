# 7. Evidence from the JKP factors

The stock-level panel requires WRDS access; the 153 signed JKP factor returns do
not. They give a clean laboratory for CT's question with many assets and several
predictors: *can anything beat each factor's historical average premium?* Because
every factor is signed so that the original paper predicts a positive premium,
CT2 — "the forecast premium is non-negative" — is the theory's own restriction
for every factor.

## 7.1 Design

Assets are the 153 US factors (capped value weights, 1926–2024). The target is
the next-month return $`r_{j,t+1}`$; the benchmark is the expanding historical
average $`HA_{j,t}`$ (CT's benchmark). Ten predictors are available from public data:
the factor's own 1-month and 12-month returns (sign +; factor momentum, Gupta and
Kelly, 2019; Ehsani and Linnainmaa, 2022), its return from $`t-59`$ to $`t-12`$, its
36-month volatility, the 12-month return of its JKP theme (+), dummies for the
period after the original paper's publication and after its sample (−; McLean and
Pontiff, 2016), the market's 12-month return and volatility, and the HA itself
(signs 0 where theory is silent). Forecasts cover target months 1975–2024, with
expanding windows. We consider (i) CT exactly: per-factor univariate regressions
for each predictor, re-estimated monthly, unrestricted / CT1 / CT1+CT2, combined
with equal weights (Rapach et al., 2010); and (ii) pooled panel models of the
volatility-scaled deviation $`(r_{j,t+1}-HA_{j,t})/\hat\sigma_{j,t}`$ refitted every
January: OLS, sign-restricted least squares, LightGBM free / monotone / additive /
additive+monotone and XGBoost free / monotone, early-stopped on the last 20% of
training months, each with and without CT2. Hyper-parameters were fixed before
looking at out-of-sample results (no tuning on 1975–2024).

## 7.2 Forecast accuracy

| model | 1975–2024 | 1975–1999 | 2000–2024 | post-publication | CW $`t`$ (full) | share of factors $`R^2>0`$ |
|---|---|---|---|---|---|---|
| zero forecast | −0.58 | −1.11 | −0.34 | −0.02 | | 0.37 |
| TS-CT unrestricted | 0.08 | 0.97 | −0.33 | 0.31 | 0.69 | 0.62 |
| TS-CT CT1 | 0.14 | 1.01 | −0.25 | 0.39 | 0.75 | 0.69 |
| TS-CT CT1+CT2 | **0.42** | 0.62 | **0.32** | **0.54** | **2.27** | **0.82** |
| pooled OLS | −2.98 | 2.59 | −5.56 | −2.19 | 0.77 | 0.41 |
| pooled OLS + CT2 | 0.29 | 1.42 | −0.23 | 0.50 | 2.18 | 0.70 |
| sign-restricted LS | −3.02 | 2.86 | −5.74 | −2.11 | 0.79 | 0.41 |
| sign-restricted LS + CT2 | 0.22 | 1.50 | −0.37 | 0.49 | 2.18 | 0.70 |
| LightGBM free | −0.67 | 0.26 | −1.10 | −0.89 | 1.03 | 0.29 |
| LightGBM free + CT2 | −0.22 | 0.34 | −0.49 | −0.42 | 1.46 | 0.46 |
| LightGBM monotone | −0.21 | 0.76 | −0.65 | −0.61 | 1.55 | 0.50 |
| LightGBM monotone + CT2 | 0.06 | 0.77 | −0.27 | −0.29 | 1.93 | 0.55 |
| LightGBM additive | −0.75 | 0.83 | −1.48 | −0.67 | 0.70 | 0.44 |
| LightGBM additive + monotone | −0.31 | 1.74 | −1.25 | −0.29 | 1.79 | 0.50 |
| LightGBM additive + monotone + CT2 | −0.03 | 1.31 | −0.64 | −0.10 | 2.06 | 0.59 |
| XGBoost free | 0.32 | 0.65 | 0.17 | 0.01 | 2.36 | 0.66 |
| XGBoost free + CT2 | **0.52** | 0.65 | **0.46** | 0.32 | **2.62** | 0.65 |
| XGBoost monotone | −0.41 | 1.41 | −1.26 | −0.53 | 1.71 | 0.50 |
| XGBoost monotone + CT2 | −0.03 | 1.12 | −0.55 | −0.14 | 2.07 | 0.58 |

: @TABCAP:factor_r2 Pooled out-of-sample $`R^2`$ (%) against each factor's historical average; Clark–West $`t`$ on the cross-factor monthly average of the adjusted loss differential. The post-publication sample (37% of observations) is where a real-time investor knew the sign. Source: `outputs/tables/factor_ct_forecasts.csv`.

Four results stand out.

*CT replicates on factor premia.* For the literal CT procedure the out-of-sample
$`R^2`$ rises from 0.08% (unrestricted) to 0.14% (CT1) and 0.42% (CT1+CT2), the
Clark–West statistic from 0.7 to 2.3, and the share of factors whose own $`R^2`$ is
positive from 62% to 82%. The ordering is the same as CT's for the equity
premium.

*CT2 helps every multivariate model (capped value weights).* Truncating negative premium forecasts
raises the full-sample $`R^2`$ of all eight pooled models, by between 0.2 (XGBoost)
and 3.3 percentage points (OLS, from −2.98% to +0.29%), and does so again in the
post-publication sample, where the signs were knowable in real time and the
look-ahead in the factor signs is absent. Proposition 1 predicts exactly this if
conditional factor premia are non-negative. The restriction test of Corollary 2
($`2r_{t+1}|f_t|\mathbf 1\{f_t<0\}`$) is positive in 2000–2024 for most models
($`t`$ up to 1.3) but **negative in 1975–1999** for every model ($`t`$ between −0.4 and
−1.6): before most anomalies were published, the months in which the models
predicted negative premia did tend to have negative returns. CT2 then costs
accuracy — e.g. the pooled OLS $`R^2`$ falls from 2.59% to 1.42% in 1975–1999. This is
the bias side of Proposition 1, and it is consistent with time-varying, sometimes
negative conditional premia (Daniel and Moskowitz, 2016, for momentum).

*But no single CT2 gain is statistically significant.* A Diebold–Mariano test on
the monthly cross-factor average of the loss differential (restricted minus
unrestricted) gives $`t`$-statistics between −1.4 and −0.5 in the full sample and
between −1.4 and +0.1 in the post-publication sample (`factor_ct2_dm_tests.csv`;
negative favours CT2). The month-weighted test can disagree in sign with the
observation-weighted $`R^2`$ when later months contain more factors (XGBoost free in
the post-publication sample). The evidence for CT2 is the consistency of the
improvement across nine models and the theory that predicts it, not any single
test. Against the historical average, the Clark–West statistic exceeds 1.9 for
eight of the nine CT2-restricted forecasts (range 1.5–2.6) but for only one of the
nine unrestricted ones (range 0.7–2.4).

*Partial monotonicity is not a reliable improvement.* Monotone constraints help
LightGBM (−0.67% → −0.21%) but hurt XGBoost (+0.32% → −0.41%); in the
post-publication sample the monotone versions are worse than XGBoost free in both
libraries. The sign-restricted linear model is indistinguishable from OLS (the
pooled partial slopes rarely contradict the signs). With ten predictors that are
mostly unsigned, the partial restriction has little to work with; what matters is
CT2.

*Predictability has declined.* Every model has a positive $`R^2`$ in 1975–1999 and
most are negative in 2000–2024 without CT2, in line with post-publication decay.

![Pooled out-of-sample $`R^2`$ against each factor's historical average, 1975–2024. Green bars carry an economic restriction.](../../outputs/figures/04_factor_r2.png){width=75%}

## 7.3 Economic value

For each factor we form CT's mean–variance timer ($`\gamma=3`$, weights
$`f_t/(\gamma\hat\sigma^2_t)`$ restricted to $`[0,1.5]`$) and compare it with the same
investor using the historical average. Median certainty-equivalent gains are
positive for every model: 20–25 bp per year for the CT regressions, 44–49 bp for
the pooled linear models and 17–58 bp for the tree models, with 61–72% of factors
showing a gain (@TAB:factor_econ). Two caveats matter. First, the timer's weight bounds
already set negative forecasts to a zero position, so CT2 has no *incremental*
effect on this metric — CT's own portfolio constraint is CT2. Second, a different
use of the same forecasts — weights proportional to forecast over variance across
all 153 factors — produces Sharpe ratios *below* the portfolio that uses the
historical averages (1.59 per year): the best timed portfolio (CT1+CT2) reaches
1.51 (difference −0.08, $`t=-1.0`$) and the tree models 0.97–1.18. Positive $`R^2`$ at
the factor level does not automatically become a better multi-factor portfolio,
echoing Kelly, Malamud and Zhou (2024) on the gap between $`R^2`$ and portfolio
performance; CT2 narrows the gap for every model (e.g. LightGBM 0.97 → 1.12).

| model | median CE gain (bp/yr) | share of factors with gain | mean SR of timer | mean SR of HA timer |
|---|---|---|---|---|
| TS-CT unrestricted | 20 | 0.69 | 0.32 | 0.27 |
| TS-CT CT1 | 21 | 0.69 | 0.34 | 0.27 |
| TS-CT CT1+CT2 | 25 | 0.72 | 0.32 | 0.27 |
| pooled OLS | 44 | 0.66 | 0.39 | 0.27 |
| sign-restricted LS | 49 | 0.69 | 0.39 | 0.27 |
| LightGBM free | 17 | 0.61 | 0.32 | 0.27 |
| LightGBM monotone | 40 | 0.64 | 0.36 | 0.27 |
| LightGBM additive + monotone | 55 | 0.71 | 0.38 | 0.27 |
| XGBoost free | 43 | 0.67 | 0.36 | 0.27 |
| XGBoost monotone | 58 | 0.69 | 0.39 | 0.27 |

: @TABCAP:factor_econ Economic value of the per-factor timers relative to the historical-average timer (CT's investor, $`\gamma=3`$, weights in $`[0,1.5]`$). Source: `outputs/tables/factor_ct_economic.csv`.

![Per factor: out-of-sample $`R^2`$ and the Sharpe-ratio gain of the CT timer over the HA timer, with CT's mapping.](../../outputs/figures/04_factor_r2_vs_sharpe.png){width=60%}

## 7.4 Robustness: equal-weighted factors

Repeating the exercise with equal-weighted factor returns (same predictors, themes
rebuilt from the equal-weighted factors) changes three conclusions, which we
therefore state conditionally.

| model | VW-cap, 1975–2024 | VW-cap, post-publication | EW, 1975–2024 | EW, post-publication |
|---|---|---|---|---|
| TS-CT unrestricted / CT1 / CT1+CT2 | 0.08 / 0.14 / 0.42 | 0.31 / 0.39 / 0.54 | 0.81 / 0.80 / 0.80 | 1.09 / 1.10 / 1.00 |
| pooled OLS → + CT2 | −2.98 → 0.29 | −2.19 → 0.50 | −2.42 → 0.05 | −1.13 → 0.94 |
| LightGBM free → + CT2 | −0.67 → −0.22 | −0.89 → −0.42 | −0.83 → −0.34 | −0.41 → −0.07 |
| XGBoost free → + CT2 | 0.32 → 0.52 | 0.01 → 0.32 | −0.14 → 0.18 | 0.46 → 0.60 |
| LightGBM monotone → + CT2 | −0.21 → 0.06 | −0.61 → −0.29 | 0.26 → 0.01 | −0.11 → −0.35 |
| XGBoost monotone → + CT2 | −0.41 → −0.03 | −0.53 → −0.14 | 0.53 → 0.22 | 0.75 → 0.28 |
| LightGBM additive+monotone → + CT2 | −0.31 → −0.03 | −0.29 → −0.10 | 0.14 → 0.01 | 0.70 → 0.51 |

: @TABCAP:factor_ew Out-of-sample $`R^2`$ (%) against the historical average, capped value-weighted versus equal-weighted JKP factors. Source: `factor_ct_forecasts.csv`, `factor_ct_forecasts_ew.csv`.

First, equal-weighted premia are more predictable (the unrestricted CT regressions
reach 0.8%), and the literal CT restrictions no longer add anything. Second, the
partial monotone restriction now *helps* every tree model (LightGBM −0.83% →
+0.26%, XGBoost −0.14% → +0.53%). Third, CT2 still improves every *unrestricted*
model in both weightings and samples, but it lowers the $`R^2`$ of the
already-monotone models in the equal-weighted data. Here the restriction test of
Corollary 2 rejects: when the monotone models predict a negative premium, the
equal-weighted factor does tend to lose money ($`t=-2.4`$ for LightGBM and $`-2.1`$ for
XGBoost in the post-publication sample; in 1975–1999 the test is between $`-2.1`$ and
$`-3.5`$ for every tree model). The test has power exactly where the restriction is
costly. Restrictions behave as substitutes: once one restriction has
removed the variance, a second one mostly adds bias. The robust conclusion is the
conditional one the theory predicts: a restriction helps when the forecast it is
applied to is noisy relative to how wrong the restriction is, and the unrestricted
ML forecasts are the noisiest objects in this exercise. The multi-factor timed
portfolios again fall short of the historical-average portfolio (equal-weighted:
2.86 versus 2.27 for XGBoost + CT2 and 2.59 for CT1+CT2).

## 7.5 Non-negativity in the portfolio: weights, premia, and the metric

The earlier ladder found that forcing non-negative tangency weights on the signed
JKP factors lowered the out-of-sample Sharpe ratio (2.68 to 2.50). Theory signs the
premia, not the weights, so we compare three ways of imposing "non-negativity" on
a mean–variance investor in all 153 factors (complete since 1972; expanding-window
historical means and Ledoit–Wolf covariance; monthly rebalancing; out of sample
1990–2024; unit gross exposure):

* **W+** — tangency portfolio with $`w\ge0`$ (a restriction on weights; computed
  exactly as an NNLS problem);
* **M+** — truncate each estimated premium at zero, then $`w=\hat\Sigma^{-1}\max(\hat\mu,0)`$
  (CT2 coordinate by coordinate);
* **MΣ+** — project $`\hat\mu`$ onto $`\{m\ge0\}`$ in the $`\hat\Sigma^{-1}`$ metric, then
  $`w=\hat\Sigma^{-1}m^\star`$. Because the tangency portfolio's Sharpe ratio is the
  $`\Sigma^{-1}`$-cosine between estimated and true premia, this is the projection to
  which Corollary 1 applies: if all true premia are non-negative it cannot lower the
  population Sharpe ratio (Proposition 4). Equivalently, it is mean–variance subject
  to non-negative *implied* premia $`\hat\Sigma w\ge0`$.

We add an "economically motivated" ridge shrinkage of the SDF coefficients,
$`w=(\hat\Sigma+\lambda\,\bar\sigma^2 I)^{-1}\hat\mu`$, which penalises implausibly
large Sharpe ratios in the spirit of Kozak, Nagel and Santosh (2020), and repeat
everything with the time-varying premium forecasts of Section 7.2.

| portfolio | SR | ΔSR vs tangency | $`t`$ |
|---|---|---|---|
| 1/N | 0.62 | −1.05 | −5.5 |
| global minimum variance | 0.68 | −0.99 | −5.2 |
| tangency (historical means) | 1.67 | | |
| W+ ($`w\ge0`$) | 1.82 | +0.15 | 2.2 |
| M+ (coordinate truncation of $`\hat\mu`$) | 1.50 | −0.17 | −2.4 |
| MΣ+ ($`\hat\Sigma^{-1}`$-metric projection of $`\hat\mu`$) | 1.64 | −0.03 | −0.6 |
| ridge SDF, $`\lambda=0.1`$ | 1.79 | +0.13 | 3.1 |
| ridge SDF, $`\lambda=1`$ | 1.92 | +0.26 | 2.6 |
| timing, CT1 forecasts | 1.55 | −0.12 | −0.8 |
| timing, CT1 forecasts, M+ / MΣ+ / W+ | 1.54 / 1.60 / 1.93 | | |
| timing, LightGBM forecasts | 1.08 | −0.59 | −2.9 |
| timing, LightGBM forecasts, M+ / MΣ+ / W+ | 1.17 / 1.23 / 1.31 | | |

: @TABCAP:factor_port Out-of-sample Sharpe ratios (annualised), 153 signed JKP factors, 1990–2024. $`t`$: HAC test of the Sharpe-ratio difference (Ledoit and Wolf, 2008). Source: `outputs/tables/factor_portfolio_nonneg.csv`.

Three findings. (i) **The metric matters.** Truncating the premium estimates
coordinate-wise lowers the Sharpe ratio significantly (−0.17, $`t=-2.4`$), although
the factors whose historical premium is negative (12% of factor-months) go on to
earn +6.6 bp per month on average ($`t=4.9`$) — the truncated premia are *closer* to
the truth in the Euclidean sense. The $`\Sigma^{-1}`$-metric projection, which
respects the way premia enter the portfolio, is neutral for historical means
(−0.03, $`t=-0.6`$) and improves the portfolio for all three sets of timing forecasts
(e.g. LightGBM 1.08 → 1.23), whose noisier, more often negative premium estimates
give the restriction more to do. (ii) **Here the binding problem is estimation
error in $`\hat\Sigma^{-1}\hat\mu`$**, not violations of the theory sign: with 153
factors and light covariance shrinkage, the non-negative-weight constraint
*raises* the Sharpe ratio (+0.15, $`t=2.2`$), as Jagannathan and Ma (2003) would
predict, and ridge shrinkage of the SDF raises it most (+0.26). (iii) This
reverses the sign of the earlier ladder's W+ result (−0.18). The two exercises
differ in the factor set (138 vs 153 factors), estimation window and sample end;
that the effect of the weight constraint flips with such choices is what one
expects of a statistical regulariser and not of an economic restriction, which is
the point of Section 3: W+ is not implied by theory and its value depends on how
much estimation error it removes.

![Out-of-sample Sharpe ratios of factor portfolios under different non-negativity restrictions, 1990–2024.](../../outputs/figures/05_factor_portfolio_nonneg.png){width=85%}
