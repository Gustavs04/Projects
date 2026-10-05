# Figure gallery

Every figure of the project, grouped by topic, with the script that draws it. All
files are in [`outputs/figures/`](../outputs/figures). The paper
([`paper/paper.pdf`](../paper/paper.pdf)) uses most of them with numbered captions.

## 1. How boosted trees work, and what a sign constraint does to them

**A real first tree, free and monotone.** Two correlated value measures whose partial
effects have opposite signs. Orange nodes split on measure B. The free tree gives the
high-B branch the lower value (a hedge); the monotone tree cannot, and splits on A
only. (`01_tree_mechanics.py`)

![Free vs monotone LightGBM tree](../outputs/figures/01_trees_free_vs_mono.png)

**The same with XGBoost.**

![Free vs monotone XGBoost tree](../outputs/figures/01_trees_xgb_free_vs_mono.png)

**How the constraint propagates.** The order set by a split on a constrained
characteristic is protected by caps and floors on everything below it.
(`02_theory_figures.py`)

![Monotone split mechanics](../outputs/figures/02_monotone_split_mechanics.png)

**Boosting step by step.** The forecast after 1, 3, 10 and 100 trees. Each tree adds
a small step function fitted to the current residuals. With the constraint every
tree's steps go up, so the sum can never turn down. (`10_nn_mechanics.py`)

![Boosting step by step](../outputs/figures/10_boosting_mechanics.png)

## 2. The theory in pictures

**Proposition 1 in two dimensions.** Left: the truth satisfies the restriction, so
the projected forecast is closer to it. Right: the truth violates it, and the
restriction adds bias.

![Projection geometry](../outputs/figures/02_projection_geometry.png)

**Marginal versus partial sign.** Two predictors, slope of the first fixed at 1. The
sort on the second is positive iff ρ + β₂ > 0; the partial sign is that of β₂.

![Marginal vs partial](../outputs/figures/02_marginal_vs_partial.png)

**Why partial-sign constraints regularise little with many characteristics.** Share of
stock pairs ordered in every characteristic (JKP correlations), by the number of
characteristics.

![Comparable pairs](../outputs/figures/02_partial_order_comparability.png)

**"Paths first, join later"** and the rungs of the ladder it nests.

![Architecture](../outputs/figures/02_architecture.png)

**From R² to Sharpe ratios.** CT's mapping in the time series (left) and its
cross-sectional analogue (right).

![R2 to Sharpe](../outputs/figures/02_r2_to_sharpe.png)

## 3. Two correlated value measures (trees)

**Fitted surfaces.** Both sorts are positive, but holding A fixed a higher B is worse.
The black curve encloses 95% of stocks.

![Value pair surfaces](../outputs/figures/01_value_pair_surfaces.png)

**Slices at fixed A.**

![Value pair slices](../outputs/figures/01_value_pair_slices.png)

**Bias–variance sweep.** R² against the truth as the partial effect of B turns
negative; little data and signal (left) to much data and more signal (right).

![Sweep](../outputs/figures/01_value_pair_sweep.png)

## 4. Monte Carlo with trees (experiment 3)

**Paired difference in R² against the truth relative to the free model R6** (blue =
better than R6), by DGP, signal and training length.

![MC heatmap R2](../outputs/figures/03_sim_delta_heatmap_dR2.png)

**The same for the correlation with the truth.**

![MC heatmap corr](../outputs/figures/03_sim_delta_heatmap_dcorr.png)

**Levels at the 2% and 0.5% signal.**

![MC levels 2%](../outputs/figures/03_sim_r2_truth_snr0.02.png)

![MC levels 0.5%](../outputs/figures/03_sim_r2_truth_snr0.005.png)

## 5. JKP factors (experiments 4 and 5)

**Pooled out-of-sample R² against each factor's historical average, 1975–2024**
(green = with an economic restriction). Capped value weights, then equal weights.

![Factor R2](../outputs/figures/04_factor_r2.png)

![Factor R2 EW](../outputs/figures/04_factor_r2_ew.png)

**Per factor: R² and the Sharpe-ratio gain of the CT timer**, with CT's mapping.

![Factor R2 vs Sharpe](../outputs/figures/04_factor_r2_vs_sharpe.png)

![Factor R2 vs Sharpe EW](../outputs/figures/04_factor_r2_vs_sharpe_ew.png)

**Timed multi-factor portfolios.**

![Factor portfolios](../outputs/figures/04_factor_portfolios.png)

![Factor portfolios EW](../outputs/figures/04_factor_portfolios_ew.png)

**Non-negativity in the factor portfolio**: weights, premia, and the metric.

![Portfolio non-negativity](../outputs/figures/05_factor_portfolio_nonneg.png)

## 6. Neural networks (experiments 8–10)

**Every network rung, and post-processing.** (`10_nn_mechanics.py`)

![NN architectures](../outputs/figures/10_nn_architectures.png)

**The convexity trap.** With non-negative weights and only ReLU units a network can
only bend upwards; mixed convex, concave and saturated units fix it.

![Activation mechanics](../outputs/figures/10_nn_activation_mechanics.png)

**Networks on the two value measures.** The partially monotone N3 and additive N2
cannot express the hedge (vertical bands); the theme-directional NT can.

![NN value pair](../outputs/figures/10_nn_value_pair_surfaces.png)

![NN value pair slices](../outputs/figures/10_nn_value_pair_slices.png)

**Monte Carlo with networks (experiment 8).** Each network rung minus the free network
N0, on the same panels as the tree Monte Carlo (blue = better).

![NN Monte Carlo](../outputs/figures/08_nn_delta_heatmap.png)

**Networks against their tree analogues** on the same panels (blue = network better).

![NN vs trees](../outputs/figures/08_nn_vs_tree_heatmap.png)

**Networks on the 153 JKP factors (experiment 9)**: pooled out-of-sample R² against
each factor's historical average, 1975–2024, with CT2 after training ("+ct2") or inside
the loss ("ct2loss").

![NN factors](../outputs/figures/09_factor_nn_r2.png)

**The same for equal-weighted factors.**

![NN factors EW](../outputs/figures/09_factor_nn_r2_ew.png)
