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
follows the earlier ladder: pooled cross-sectional $R^2$, mean rank IC, decile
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
   right; a positive mean of $G-D$ would say the anomalies the model bets against
   keep paying, a negative one that the model has learned something the published
   sorts miss.
2. T should lie between R5 and R6: it allows the within-theme hedges that R5 forbids.
3. Restrictions should help most where variance is largest — nano- and
   micro-caps, early refits with short histories, and the "es" benchmark should
   absorb part of what the restrictions deliver (they are partly substitutes for
   statistical regularisation, as the earlier `min_child_samples` sweep suggested).
4. X5/X6 should reproduce R5/R6 up to library differences; any gap between them
   is a warning about implementation rather than economics.

# 9. Limitations and possible remedies

* **No stock-level results from this repository.** WRDS was not reachable from the
  environment that produced the paper's numbers. The stock-level conclusions rest
  on the earlier run, the theory and the simulations; the pipeline is ready.
* **Proposition 1 needs the restriction to hold for the conditional mean in every
  period.** Time-varying premia break this (Section 7.2 finds negative restriction
  tests in 1975–1999). Remedies: impose the restriction only where theory is strong
  (published, significant factors), on longer-horizon premia, or softly (below).
* **Hard versus soft restrictions.** Projections and truncations are hard.
  Pettenuzzo et al. (2014) impose restrictions on the posterior, Hillebrand, Lee and
  Medeiros smooth them by bagging, and Kozak, Nagel and Santosh (2020) use priors. The
  simplest soft version is a partial projection $(1-\alpha)f+\alpha P_Cf$, which
  inherits Proposition 1's guarantee for every $\alpha\in[0,1]$ (`docs/THEORY.md`,
  Remark) and can be tuned on validation; a penalised projection
  ($\min_g\lVert g-f\rVert^2+\eta\sum_j\max(0,-\langle g,a_j\rangle)^2$) interpolates
  similarly between R6 ($\eta=0$) and P-cov ($\eta\to\infty$). The Monte Carlo's
  50/50 blend shows how much softening can buy.
* **Norms and metrics.** Projections are in the equal-weighted cross-sectional norm,
  and the guarantees concern squared error and correlation with the truth. Decile
  sorts are rank-based and value-weighted portfolios use another norm; a weighted
  projection (supported in the code) aligns the two.
* **Signs and look-ahead.** Published signs are look-ahead before publication
  (131 of 142 dated characteristics were published after 1990) and JKP themes are
  formed on the full sample. We report publication-timed restrictions and
  post-publication samples; real-time theme assignment remains to be done.
* **The equity-premium setting itself.** The Goyal–Welch predictor file was not
  reachable; `scripts/07_timeseries_ct_welch_goyal.py` runs CT, the kitchen sink,
  partial-sign least squares and the tree models with and without CT2 on the
  equity premium once the file is supplied.
* **Weak time-series predictors for factors.** Valuation spreads (Haddad, Kozak and
  Santosh, 2020) need stock-level data and would strengthen Section 7.
* **Stylised simulation.** 24 characteristics, 1,000 stocks, stationary premia and
  independent residuals. Factor structure in residuals would reduce effective
  breadth and the Sharpe mapping of Section 3.4.
* **Hyper-parameters.** The stock-level specification is Geertsema's, fixed across
  rungs, so a restriction can look good or bad partly because of a regularisation
  mismatch; the "es" mode and tuned rungs address this.
* **Software.** The monotonicity audit covers LightGBM 4.7 and XGBoost 3.2. Neural
  versions (deep lattice networks, You et al. 2017) are discussed but not run.

# 10. Conclusion

Campbell and Thompson's restrictions survive the move to many predictors, but only
after two clarifications. First, they are projections, which tells us exactly when
they cannot hurt (the truth satisfies them), how much they help (at least the
distance moved), why they raise Sharpe ratios (they cannot lower the correlation
with the truth), and how to test them (the realised return of the theory portfolios
the model bets against). Second, the theory sign is a statement about sorts, not
about ceteris-paribus effects. Monotone constraints in boosted trees impose the
latter; they are strong regularisers in small or noisy samples, nearly free in
additive models, but biased when correlated characteristics are used as hedges or
when interactions reverse a sign, and with many interacting characteristics they
remove little variance — which is why the earlier ladder lost Sharpe ratio when it
imposed them with interactions. Building per-predictor sign-restricted paths and
joining them later does not escape this: with trees the architecture spans exactly
the monotone class. Restricting what theory actually claims — the marginal sorts,
or the direction of a whole theme — keeps the interactions that make machine
learning valuable, but they are insurance with a deductible rather than a free
lunch: when the published sorts are right the free model rarely violates them, and
when they are wrong the restriction is costly — which the restriction test reveals
from realised returns alone. On the JKP factor premia CT's restrictions replicate
for capped value-weighted factors, non-negativity of the forecast premium improves
every unrestricted multivariate model, and restrictions behave as substitutes:
stacking one on an already-restricted model can lower accuracy. In portfolios the
metric matters — non-negativity belongs on implied premia in the $\Sigma^{-1}$
metric, not on weights. The stock-level run will show which of these regularities
carry over where the stakes are highest.

# Appendix A. Proofs

Lemma 1, Propositions 1–3, Corollaries 1–2 and Lemmas 2–4 are proved in
`docs/THEORY.md` (Sections 3–6). The proofs use only the variational
characterisation of projections onto closed convex sets, positive homogeneity of
projections onto cones, the identity $\lVert f-m\rVert^2=\lVert f-P f\rVert^2+\lVert Pf-m\rVert^2+2\langle f-Pf,Pf-m\rangle$,
and the invariance of regression trees to strictly monotone transformations of
inputs. Unit tests (`tests/test_restrictions.py`) check Proposition 1 and
Corollary 1 numerically for the cross-sectional cones, the NNLS projection against
a generic quadratic program, and Lemma 4.

# Appendix B. Implementation details

* **Projections.** $C_{\text{cov}}$, $C_{\text{spr}}$: dual NNLS on the month's
  $N\times p$ constraint matrix (`restrictions.project_cone`); missing ranks are
  set to the median. $C_{\text{mono}}$: Dykstra's algorithm over the $p$ quintile-sort
  constraints, each projected by weighted pool-adjacent-violators on the bin means
  (`project_marginal_monotone`).
* **Theme coordinates.** Oriented ranks $z_j=s_j(x_j-1/2)$; theme score = mean of
  available oriented ranks in the theme; deviations $z_j-u_g$; LightGBM monotone
  constraint +1 on theme scores only (`theme_coordinates`).
* **Monotonicity audit.** Thresholds collected from the fitted trees; predictions
  at points below the first, between consecutive and above the last threshold for
  50 base rows; any decrease against the sign is reported
  (`trees.audit_monotone`).
* **Long-only tangency.** Exact via NNLS: the KKT conditions of the long-only
  maximum-Sharpe problem and of $\min_{w\ge0}w'\Sigma w-2\mu'w$ coincide up to scale.
* **Hyper-parameters.** Monte Carlo: LightGBM 31 leaves, learning rate 0.05, up
  to 600 trees, `min_child_samples` 500, early stopping (50 rounds) on the last 20% of
  training months; XGBoost depth 5, `min_child_weight` 500. Factor study: 15 leaves /
  depth 4, learning rate 0.02, up to 500 trees, `min_child_samples` 500, early
  stopping. Stock level: Table in `docs/WRDS_RUNBOOK.md`.

# Appendix C. What did not work (summary of `docs/EXPERIMENT_LOG.md`)

* Parsing the JKP theme table from the PDF misclassified four factors; the exact
  membership was recovered from the theme returns.
* A naive "theory wrong" simulation (flipping isolated characteristics) left their
  sorts positive — another instance of marginal ≠ partial; whole themes had to be
  flipped with larger loadings.
* JKP-calibrated correlations made a supposedly benign DGP violate the marginal
  cone (the weak-size case), which became its own design cell.
* Untuned free models overfit badly in small samples; crediting restrictions for
  that would be unfair, so all tree models are early-stopped in the Monte Carlo.
* LightGBM's advanced monotone method leaks with missing values; the earlier
  ladder's "intermediate" choice leaks occasionally.
* SLSQP for long-only tangency portfolios was ~300× slower than the exact NNLS
  formulation.
* Two LightGBM jobs on four cores stalled through OpenMP oversubscription.
