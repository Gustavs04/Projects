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

## 9. Neural networks (experiments 8–10)

What was built: `src/ctml/models/neural.py` (eight network rungs, a training loop with
early stopping and seed ensembles, CT2 inside the loss, a grid audit of monotonicity),
`tests/test_neural.py` (monotone by construction for random weights; the ReLU
convexity trap; the Lipschitz bound; end-to-end training; the CT2 floor), and
experiments 8 (Monte Carlo on experiment 3's panels), 9 (JKP factors) and 10
(pictures). PyTorch 2.14 (CPU) was installed from PyPI; `download.pytorch.org` is
blocked by the environment's proxy.

What failed first, and why:

* **Monotone networks with the wrong output scale.** In the first smoke test, the
  additive-monotone N2 and the Lipschitz N3L ranked stocks well (correlation with the
  truth 0.86 and 0.82) but had R² against the truth of −110 and −132: their forecasts
  were ten times too dispersed. Two causes. (i) With |W| weights the initial output
  is a large one-signed sum, and (ii) with 24 training months and batches of 4,096 an
  epoch was five Adam steps, so 60 epochs were 300 steps — too few to shrink it.
  **Fixed**: small initial output weights (as recommended for non-negative layers by
  Hoedt and Klambauer, 2023) and batches chosen so that every epoch has at least 40
  steps. After the fix the same cells give R² 0.87 (N2) and 0.90 (N3L).
* **The Lipschitz network's linear prior.** f = g + λ Σ z starts as λ Σ z. With λ = 1
  (in units of the target's s.d.) and 24 correlated oriented ranks its cross-sectional
  s.d. is 2.6, about 18 times that of the truth at a 2% signal (0.14), and g must
  learn to cancel it. **Fixed** by choosing λ on the validation
  months from a small grid ({0.05, 0.15, 0.5} by default; {0.1, 0.3} in the Monte
  Carlo; {0.01, 0.03, 0.1} for the factor panel). This is a real weakness of the
  construction at low signal-to-noise ratios and is reported as such.
* **The WRDS smoke test reused stale checkpoints**, so the new network rungs never
  ran. **Fixed**: `smoke()` now deletes its own checkpoints first.
* **Over-subscribed CPU.** Running the notebook test, the figure script and the
  three-process Monte Carlo at once slowed every job three-fold; the notebook test
  was stopped after its first refit, which already covered the new code paths.

Design decisions (all documented in `docs/NEURAL_NETS.md`): no batch normalisation
(a negative learned scale breaks monotonicity); |W| rather than clipping for
non-negative weights (no weights stuck at zero); ReLU, −ReLU(−x) and hard-tanh units
mixed in every constrained layer (Lemma N2); the networks see the same panels, seeds
and early-stopping split as the trees.

Results (details in `docs/NEURAL_NETS.md` §7):

* Experiment 8: the network ladder reproduces the tree ladder on the same 108 panels
  (the first three of the tree Monte Carlo's five replications; same-sign gains in
  32/33, 36/36, 32/32, 13/13 and 23/29 of the cells with |gain| > 0.005 for
  N3/N2/NB/P-cov/NT against R5/R4/B/P-cov/T; cell-level correlation 0.90–0.94). Hard
  networks are monotone up to float rounding (largest wrong-way step 1.3e-7 of the
  prediction s.d., in 3 of 108 replications, N2 and NP); the free network's
  forecast falls along a restricted characteristic for 33% of audited stocks, the soft
  penalty only lowers this to 21%. Networks beat their tree analogues on these smooth
  truths; the free network is at best level with ridge except under `interact`.
* Experiment 9: unrestricted networks are unstable (free N0: R²_OS +2.09% in
  1975–1999, −3.99% in 2000–2024, −2.07% overall; pooled OLS behaves alike). CT2 after
  training: N0 0.62%, N3 1.13% (highest of all models; CW t 3.9; best tree with CT2:
  XGBoost 0.52%). CT2 inside the loss: N0 0.66% (about equal to the projection), N3
  0.76% (worse than the projection, DM t 1.8). Post-publication CT2 gains significant for N3, N3L and
  NS (DM t −2.7, −3.2, −3.4). Timed portfolios below the HA portfolio (SR 0.87–1.21 vs
  1.59). Equal-weighted factors: the free network is already strong (R²_OS 1.45% vs at
  most 0.53% for trees); CT2 adds little overall (1.65%, not significant) but is
  significant post-publication for N3, N3L, NS; the monotone restriction does not help
  (1.34%) and hurts post-publication; CT2 in the loss again worse than the projection.
* Reviewed after the runs (adversarial code review): the validation pass would run out of
  memory on the WRDS panel for the additive networks (now chunked); inputs were copied
  to float64 (now float32 in place); NS ignored the CT2 floor in its loss (fixed; it was
  never called with a floor); `run --nn` reused the tree-only checkpoints (now its own
  tag and a rung check); experiment 9's `--weighting` mixed EW forecasts with VW files
  (now keyed by weighting); two parallel Monte Carlo processes could overwrite each
  other's summary tables (summaries now built from every cached cell; writes atomic).
  None of these affected the reported numbers, which were recomputed from the caches
  after the fixes.
* **The paper's reference list was empty** in the previous build: the `.bib` parser in
  `paper/build.py` expected every entry to end with `}` on its own line, but every entry
  ends inline, so it matched nothing. Replaced by a brace-matching parser that reads
  entries in order and skips `@string`/`@comment`; `tests/test_paper_build.py` checks
  that every entry parses. The conversion of GitHub's maths forms back to pandoc's now
  uses the same block parser as the checker, so code blocks are never rewritten.

## 10. Repository fixes after the first review

* **Formulas did not render on GitHub.** GitHub refuses `\operatorname` ("The
  following macros are not allowed"), and its Markdown parser eats backslash escapes
  such as `\;` inside `$$` blocks before MathJax sees them, which garbled the display
  formulas. Every formula is now written in GitHub's robust forms (```` ```math ````
  fences, `` $`...`$ `` inline, `\mathrm` for operators, `\qquad (n.m)` instead of
  `\tag`), converted by `scripts/tools/github_math.py`, which also checks them;
  `tests/test_markdown_math.py` fails if a formula regresses. `paper/build.py`
  converts back to pandoc's forms for the PDF. Checked additionally with a replica of
  GitHub's renderer (MathJax 3.2.0 with GitHub's package list and refused-macro list).
* **Figures were not visible on GitHub.** The docs only named the figure files, and the
  image links in `paper/src/` pointed to a non-existent folder. The figures are now
  embedded in README, THEORY, INTUITION_GUIDE and NEURAL_NETS, and collected in
  `docs/FIGURES.md`; the paper sources link `../../outputs/figures/`.
* **The Colab notebook failed in its first cell** (`cd: /content/Projects: No such file
  or directory`, then an invalid editable requirement). Cause: the repository is
  private, so Colab's anonymous `git clone` failed, and the error was hidden by
  `2>/dev/null`. The setup cell now clones with a GitHub token from Colab Secrets (or
  uses a copy on Google Drive), refreshes an existing copy, stops with a clear message
  otherwise, never stores the token on disk, and adds the source folder to `sys.path`
  (an editable install is only visible to a new kernel). Tested with a fake
  `google.colab` module: fresh clone, refresh, a failing clone (token masked), a
  missing Drive folder, the paths cell, and the smoke run with the network rungs.
* Experiment 4's panel construction moved to `ctml.factor_timing` (shared with the
  network run); re-running experiment 4 reproduces all four result tables exactly.

## 11. Open items / not done

* Stock-level results (experiment 6) require the WRDS run.
* Time-series CT with Goyal–Welch predictors: script ready (experiment 7), data not
  reachable here.
* Soft restrictions (Bayesian/penalised, bagged CT) are discussed but not run; the
  gradient-penalty network NS and the 50/50 blends are the only soft versions run.
* Networks: GKX-scale tuning (several architectures, L1 and learning-rate grids, 10
  seeds) needs a GPU; the WRDS stock-level network run is ready (`--nn`) but not run.
* Training *through* the marginal projection (a differentiable NNLS layer, as in
  OptNet-style optimisation layers) is proposed in `docs/NEURAL_NETS.md` §8 but not
  implemented.
