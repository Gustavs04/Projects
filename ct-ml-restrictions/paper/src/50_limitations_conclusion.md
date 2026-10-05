# 10. Limitations and possible remedies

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
  simplest soft version is a partial projection $`(1-\alpha)f+\alpha P_Cf`$, which
  inherits Proposition 1's guarantee for every $`\alpha\in[0,1]`$ (`docs/THEORY.md`,
  Remark) and can be tuned on validation; a penalised projection
  ($`\min_g\lVert g-f\rVert^2+\eta\sum_j\max(0,-\langle g,a_j\rangle)^2`$) interpolates
  similarly between R6 ($`\eta=0`$) and P-cov ($`\eta\to\infty`$). The Monte Carlo's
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
* **Software.** The exact tree audit covers LightGBM 4.7 and XGBoost 3.2; the network
  audit is a dense grid plus input gradients, not an exact certificate (Section 9).
* **Neural networks.** The networks of Section 9 are tuned only lightly (one
  architecture, a three-point grid for the Lipschitz bound, one to three seeds against
  GKX's ten), are trained by non-convex optimisation (so only their post-processed
  versions inherit Proposition 1), and have no known convergence rates under
  monotonicity constraints. A GPU run with GKX's full tuning grid on the WRDS panel is
  the natural next step; the code supports it.

# 11. Conclusion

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
metric matters — non-negativity belongs on implied premia in the $`\Sigma^{-1}`$
metric, not on weights. Neural networks change the implementation, not the logic:
every restriction can be built into a network exactly, the networks reproduce the
trees' pattern of gains and losses on the same simulated data, and on the factor
premia CT2 matters even more for them than for trees. The stock-level run will show which of these regularities
carry over where the stakes are highest.

# Appendix A. Proofs

Lemma 1, Propositions 1–3, Corollaries 1–2 and Lemmas 2–4 are proved in
`docs/THEORY.md` (Sections 3–6). The proofs use only the variational
characterisation of projections onto closed convex sets, positive homogeneity of
projections onto cones, the identity $`\lVert f-m\rVert^2=\lVert f-P f\rVert^2+\lVert Pf-m\rVert^2+2\langle f-Pf,Pf-m\rangle`$,
and the invariance of regression trees to strictly monotone transformations of
inputs. Unit tests (`tests/test_restrictions.py`) check Proposition 1 and
Corollary 1 numerically for the cross-sectional cones, the NNLS projection against
a generic quadratic program, and Lemma 4.

# Appendix B. Implementation details

* **Projections.** $`C_{\text{cov}}`$, $`C_{\text{spr}}`$: dual NNLS on the month's
  $`N\times p`$ constraint matrix (`restrictions.project_cone`); missing ranks are
  set to the median. $`C_{\text{mono}}`$: Dykstra's algorithm over the $`p`$ quintile-sort
  constraints, each projected by weighted pool-adjacent-violators on the bin means
  (`project_marginal_monotone`).
* **Theme coordinates.** Oriented ranks $`z_j=s_j(x_j-1/2)`$; theme score = mean of
  available oriented ranks in the theme; deviations $`z_j-u_g`$; LightGBM monotone
  constraint +1 on theme scores only (`theme_coordinates`).
* **Monotonicity audit.** Thresholds collected from the fitted trees; predictions
  at points below the first, between consecutive and above the last threshold for
  50 base rows; any decrease against the sign is reported
  (`trees.audit_monotone`).
* **Long-only tangency.** Exact via NNLS: the KKT conditions of the long-only
  maximum-Sharpe problem and of $`\min_{w\ge0}w'\Sigma w-2\mu'w`$ coincide up to scale.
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
