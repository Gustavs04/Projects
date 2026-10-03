# Experiment log — everything that was tried, including what failed

Chronological. Each entry: what was done, what happened, what was decided.
"Fixed" means the code in the repository is the corrected version; the failure is
recorded so it is not repeated.

## 0. Starting point

* Inputs: the research update (ladder R1–R7 on the WRDS stock panel, validation
  1990–2010) and `sign_ladder_colab.ipynb`. Their headline: additive models pay
  nothing for the sign restriction (R3 ≈ R4, Sharpe 1.26), interactions pay a lot
  (R6 4.25 → R5 2.59); NNLS joins zero out >90% of weights; non-negative
  tangency weights cost 0.18 Sharpe (t = −2.0).
* The thesis PDF was mentioned but was not among the uploaded files; its content
  is inferred from the update (936 months, one series, CT restrictions helped).

## 1. Data access

| attempt | result | decision |
|---|---|---|
| `jkpfactors.com`, SSRN, Ken French, Goyal's site, WRDS | blocked by the environment's network policy | — |
| JKP public S3 bucket `jkpfactors.s3.amazonaws.com` | reachable; full factor/theme/market files | use for experiments 2, 4, 5 |
| `factor_details.xlsx` from the jkp-data GitHub repo | reachable | signs, citations, sample periods |
| Goyal–Welch predictor file | not reachable | loader provided; time-series CT replication left to the user (the thesis did it) |
| WRDS stock-level panel | not reachable | full pipeline + Colab notebook, verified on a synthetic panel in the same schema |

## 2. JKP themes

* Parsing Table 9 of the JKP documentation PDF assigned 4 factors to the wrong
  theme (page-break artefacts; e.g. `prc` landed in momentum). **Fixed**: exact
  membership recovered by regressing theme returns × number of factors on all
  factor returns (coefficients 0/1 to 1e-14).
* `factor_details.xlsx` `group` column is the 7-group HXZ classification, not the
  13 JKP themes — easy to confuse.

## 3. Unit tests that failed for an instructive reason

* `test_marginal_monotone_projection` first failed: the "truth" had positive
  *partial* loadings on correlated characteristics but one *marginal* (sort)
  relation was negative, so it was not inside the constraint set and the
  projection made it worse. **Fixed** by projecting the truth into the set first.
  This is the paper's central distinction appearing in a unit test.

## 4. Experiment 1 — monotone constraints inside trees

* **Audit (no missing values):** LightGBM basic / intermediate / advanced and
  XGBoost `hist` were exactly monotone (additive and interacting, 31 and 255
  leaves). The notebook's report that `advanced` violates monotonicity was *not*
  reproduced in this setting.
* **Audit (30 features, 15% missing, 255 leaves):** `advanced` violates (worst
  wrong-way step 5.5% of the prediction s.d., 24–25 of 30 features);
  `intermediate` leaks slightly (in 3 of 8 seeds, ≤ 0.5%); `basic` and XGBoost
  exact. With `use_missing=False` or without NaN, all exact. **Conclusion:** the
  leak is in LightGBM's missing-value handling under the advanced/intermediate
  methods (cf. LightGBM GitHub issues #3621, #5358, #6155). The notebook's choice
  of `intermediate` is not fully safe; default here is `basic` plus an audit.
* **Toy (two correlated value measures, partial sign of B wrong):** first run had
  the monotone model *beating* the free one (R² vs truth 0.967 vs 0.943) even
  though theory is wrong partially — the bias was small relative to the noise.
  Turned into a sweep over hedge strength × sample size × noise (figure
  `01_value_pair_sweep.png`): restrictions win massively at n = 20k/1% signal
  (0.65–0.93 vs ≈ −0.2), lose clearly at n = 300k/5% signal when the partial sign
  is wrong (0.72 vs 0.98). The theme-directional model is robust to the hedge
  (0.98) but gives little regularisation in small samples.
* **Fairness problem found:** the free model with fixed hyper-parameters had
  *negative* R² against the truth in small samples — it was simply overfitting.
  Crediting the restriction for that would be unfair (statistical regularisation
  could do it too). **Decision:** every tree model in the Monte Carlo is
  early-stopped on a validation split.
* First tree pictures showed no split on B at all (signal too weak); regenerated
  with a stronger hedge so the constraint is visible.

## 5. Experiment 3 — Monte Carlo design iterations

1. `wrong` DGP flipping 25% of characteristics: their *marginal* signs stayed
   positive (theme-mates' correlation dominates) → truth still inside the
   marginal cone. Changed to flipping a whole theme.
2. Whole-theme flip: marginal sign negative only for some seeds. Loadings of the
   flipped theme ×3 → negative for every seed.
3. `hedge` truth was linear in ranks → ridge regression near-perfect (R² 0.97),
   which says nothing about trees. Made theme effects nonlinear.
4. Calibrating between-theme correlations to the JKP theme returns (value,
   momentum, quality, investment, low risk, size) made even the `additive` truth
   violate the marginal cone: a weak size theme negatively correlated with
   momentum (−0.40), quality (−0.30) and low risk (−0.41) has a negative sort
   although its partial effect is positive. Kept as its own DGP (`size`: partial
   ✓, sort ✗) and chose theme loadings so that the other DGPs sit cleanly in their
   cells (verified for every seed). Added `weak` (sort barely right) after seeing
   that projections never bind when the truth's sorts are comfortably right.
5. Two LightGBM jobs on 4 cores stalled (OpenMP oversubscription: a 5-second
   replication took minutes). **Fixed** with a thread cap (`CTML_NJOBS`).

6. Final run: 6 DGPs × 2 signals × 3 training lengths × 5 replications (180
   cells, ~2 h on 3 threads). Results in `outputs/tables/sim_*.csv`.
7. **Hypothesis that failed:** the `weak` DGP (correct but thin-margin sort) was
   added expecting the marginal projection to pay there. It did not (ΔR² −0.005
   to +0.004). Month-level check: with a thin population margin the realised
   cross-section's size sort is slightly negative in some months (9 of 60 in one
   replication), so the truth leaves the month's cone; in every month in which the
   truth satisfied the constraints the projection was at least as accurate
   (Proposition 1 verified, no bug).
8. Ridge beats the free LightGBM in most simulated cells (truths are near-additive);
   reported as a caveat. The CT-combination rung has correlation 0.77 with the
   truth but R² 0.18 — a scale effect of averaging slopes over p.

## 6. Experiment 4 — CT on the 153 JKP factors

* Expected-utility gains of the CT timer are identical with and without CT2:
  CT's own portfolio bounds (weights in [0, 1.5]) already truncate negative
  forecasts. CT2 matters for R² and for portfolios that may short, not for the
  CT timer. Recorded in the paper.
* Look-ahead: factor signs come from papers mostly published after 1990, so a
  1975 investor could not know them. Added `+ct2pub` (truncate only after
  publication) and a post-publication evaluation sample.
* The multi-factor "timed" portfolios all have lower Sharpe ratios than the
  portfolio weighted by historical averages over variance — positive R² did not
  translate into a better multi-factor portfolio (see paper §5).

* **Robustness that changed conclusions — equal-weighted factors.** Rerun with EW
  factor returns: unrestricted CT regressions reach R² 0.8% and CT1/CT2 add
  nothing; monotone constraints help every tree model; CT2 helps the unrestricted
  models but *hurts* the monotone ones (CT2 test t = −2.4 / −2.1 post-publication).
  The paper's claims were narrowed accordingly ("restrictions are substitutes").
* Significance: Diebold–Mariano tests of each CT2 gain are individually
  insignificant (t between −1.4 and +0.1); the evidence is the consistency across
  models plus the theory.

## 7. Experiment 5 — non-negativity in the factor portfolio

* First version used SLSQP for the long-only tangency portfolio: ~0.4 s per solve,
  far too slow for 420 months × several variants (the job ran > 45 minutes).
  **Fixed** with an exact NNLS formulation (KKT conditions of the long-only
  maximum-Sharpe and long-only mean-variance problems coincide up to scale);
  verified against SLSQP (same Sharpe ratio, weights equal to 1e-6, ~300× faster).
* **Surprise 1:** with 153 factors, expanding windows and Ledoit–Wolf covariance,
  W+ (w ≥ 0) *raised* the Sharpe ratio (1.67 → 1.82, t = 2.2), the opposite of
  the research update (2.68 → 2.50). Differences: 153 vs 138 factors, estimation
  window, sample end. Interpretation: W+ is a statistical regulariser
  (Jagannathan–Ma) whose sign depends on estimation error — not an economic
  restriction. Not reconciled numerically (the update's code was not available).
* **Surprise 2:** the "CT-faithful" restriction on premia, coded first as
  coordinate-wise truncation max(μ̂, 0), *lowered* the Sharpe ratio (1.67 → 1.50,
  t = −2.4), although factors with negative historical premia went on to earn
  +6.6 bp/month (t = 4.9) — the truncated premia were closer to the truth.
  Diagnosis: the tangency Sharpe ratio is a cosine in the Σ⁻¹ inner product, and
  Corollary 1 applies only to projections in that inner product. **Fixed**: the
  Σ⁻¹-metric projection (Proposition 4; equivalently non-negative implied premia
  Σw ≥ 0) is neutral on historical means (−0.03, t = −0.6) and improves all three
  timing-forecast portfolios. Random-draw check: Euclidean truncation lowers the
  population Sharpe ratio in 2% of draws, the Σ⁻¹ projection never (but its average
  gain is slightly smaller: a worst-case guarantee, not an average-case winner).

## 8. Experiment 6 — WRDS pipeline

* Smoke test on a synthetic panel in the exact `contrib.global_factor` schema
  (400 stocks × 492 months × 18 real characteristic names/signs/themes): every
  stage (prep, run with all 13 rungs + projections, evaluate, diagnose) runs.
  The real run needs WRDS.

* Hybrid rung R5c (partial constraints only where the original evidence used
  controls; JKP `controls` column, meaning inferred: Jegadeesh–Titman sorts = 0,
  Bhandari with size/beta controls = 1, Fama–French 1992 Fama–MacBeth = 2) and a
  "reliable" sign source added; smoke-tested.
* Experiment 7 (Goyal–Welch, thesis setting) written and tested on a synthetic file.

## 9. Open items / not done

* Stock-level results (experiment 6) require the WRDS run.
* Time-series CT with Goyal–Welch predictors: script ready (experiment 7), data not
  reachable here.
* Soft restrictions (Bayesian/penalised, bagged CT) are discussed but not run.
