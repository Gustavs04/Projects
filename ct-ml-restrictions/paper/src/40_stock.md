# 8. The stock-level ladder

## 8.1 Design

The main application uses the JKP stock-level panel (`contrib.global_factor`,
US, the four standard screens, 1926–2025, about 4.1 million stock-months, 153
characteristics). Following Geertsema's specification for the JKP common task,
characteristics are ranked within each month and the target is the arctan of the
within-month z-score of next month's excess return. Models are trained on an
expanding window starting in 1926; development uses target months 1990–2010 and
2011–2025 is a locked holdout. The free model R6 is LightGBM with 255 leaves,
`min_child_samples` = 2,000 and trees × learning rate = 10 (1,000 × 0.01 with
annual refits; 300 × 1/30 with five-year refits in the "fast" mode). Evaluation
follows the earlier ladder: pooled cross-sectional $`R^2`$, mean rank IC, decile
long–short Sharpe ratios (equal and value weighted, gross and net of costs), HAC
tests against R6 (Diebold–Mariano on squared errors, IC and Sharpe-ratio
differences), sub-periods and size groups.

The pipeline in `scripts/06_wrds_stock_ladder.py` (and the Colab notebook)
extends the ladder with the rungs of @TAB:ladder: sign-restricted least squares (R1s),
the theme-directional model (T), XGBoost counterparts (X5, X6), the three
projections of R6 (P-cov, P-spr, P-mono), the R5/R6 blend, and the restriction test
of Corollary 2 computed month by month; plus an exact monotonicity audit of every
constrained model and an early-stopped "es" mode that provides the statistical
regularisation benchmark. Two further options target "where is the theory
reliable?": a hybrid rung (R5c) that imposes partial signs only on characteristics
whose original evidence controlled for other characteristics (the JKP `controls`
flag; our reading of that undocumented column is an assumption to verify), and a
"reliable" sign source that restricts only characteristics whose original result
was significant and whose pre-1990 sort agrees with the paper. It was verified end to end on a synthetic panel with the
exact WRDS schema; the real run needs WRDS access.

## 8.2 What the earlier run found, read through this paper

@TAB:prelim reproduces the preliminary validation-period results of the earlier
notebook ("fast" mode, five-year refits, published signs). They were not produced
by this repository's code and are reported for interpretation only.

| rung | rank IC | Sharpe (EW) | Sharpe (VW) |
|---|---|---|---|
| R1 ridge | 0.115 | 1.77 | 1.29 |
| R2 Campbell–Thompson (univariate, CT1, equal weights) | 0.104 | 0.53 | 0.70 |
| R3 additive LightGBM | 0.108 | 1.26 | 0.69 |
| R4 additive + monotone | 0.109 | 1.26 | 0.72 |
| R5 monotone, interactions | 0.119 | 2.59 | 1.25 |
| R6 free (Geertsema) | 0.126 | 4.25 | 1.80 |
| R7c isotonic + NNLS join | 0.102 | 0.59 | 0.50 |

: @TABCAP:prelim Preliminary stock-level results, target months 1990–2010 (earlier notebook run; not reproduced here).

Each pattern has a counterpart in our results.

* **R3 ≈ R4.** In an additive model partial and marginal signs of each component
  coincide (Section 5), so the restriction is consistent with the published sorts
  wherever the univariate shape is monotone; at JKP sample sizes it neither costs
  nor buys much. The insensitivity of R4 to the sign source (1.26 / 1.18 / 1.22 for
  published / pre-1990 / real-time signs) fits the same reading.
* **R5 ≪ R6.** The partial restriction with interactions binds where correlated
  characteristics are used as hedges. In the JKP factors 36–38% of the
  positive-premium factors have negative partial loadings (@TAB:signs), close to the
  40% of fitted variation in which R6 moves against the sign and to the 40–51% of
  signs a ridge join reverses. Section 5.2 explains why the variance reduction that
  could compensate is small with 153 interacting characteristics, and the Monte
  Carlo (Section 6) shows the resulting bias–variance pattern: at large sample sizes
  the partial restriction loses whenever partial signs differ from marginal ones.
* **R7c fails, and NNLS sets >90% of the weights to zero.** By Proposition 3 a
  sign-preserving join of sign-restricted paths can only add positively; with
  hedges in the truth, the least-squares join prefers to drop characteristics
  rather than add them with the wrong partial sign.
* **Non-negative tangency weights cost 0.18 in Sharpe ratio.** Theory signs the
  premia, not the weights (Section 3, theory §9); Section 7.5 separates the two.

## 8.3 Predictions for the extended run

Our results imply testable predictions for the stock-level run:

1. The projections P-cov and P-spr should change R6 little in most months — the
   free model usually agrees with the marginal signs — so their Sharpe ratios
   should be close to R6's. When they bind, the restriction test decides who is
   right; a positive mean of $`G-D`$ would say the anomalies the model bets against
   keep paying, a negative one that the model has learned something the published
   sorts miss.
2. T should lie between R5 and R6: it allows the within-theme hedges that R5 forbids.
3. Restrictions should help most where variance is largest — nano- and
   micro-caps, early refits with short histories, and the "es" benchmark should
   absorb part of what the restrictions deliver (they are partly substitutes for
   statistical regularisation, as the earlier `min_child_samples` sweep suggested).
4. X5/X6 should reproduce R5/R6 up to library differences; any gap between them
   is a warning about implementation rather than economics.
