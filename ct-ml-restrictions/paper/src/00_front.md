---
title: "Sign Restrictions with Many Predictors: Campbell–Thompson Meets Machine Learning"
subtitle: "Working draft — theory, Monte Carlo and JKP evidence"
author: "Gustavs Doniņš (research assistant, University of Amsterdam)"
date: "October 2026 — draft for discussion"
abstract: |
  Campbell and Thompson (2008) show that two weak restrictions from economic theory — a predictor's slope must have the theoretically expected sign, and the forecast equity premium must be non-negative — let simple predictive regressions beat the historical average. We ask how these restrictions can be imposed on machine-learning models with many interacting predictors, such as the gradient-boosted trees that dominate the JKP common-task leaderboard, and whether they help. We make four points. First, both restrictions are projections onto convex cones; if the truth satisfies the restriction, the projected forecast is closer to the true conditional mean in every period, by at least the distance moved, and its correlation with the truth — hence the Sharpe ratio of the forecast-weighted portfolio — cannot fall. The same inequality delivers a test of the restriction whose statistic is the realised return of the theory portfolios the model bets against. Second, in the cross-section the two restrictions coincide: a univariate cross-sectional slope is a long–short portfolio return, so both become one linear constraint per published anomaly, imposed by a small non-negative least-squares problem each month without touching the model's interactions. Third, "the theory sign" is a marginal (sorting) statement, while monotone constraints in LightGBM and XGBoost impose partial (ceteris-paribus) signs; in the JKP factors 50 of the 138 factors with a positive premium receive a negative tangency weight, and with many correlated characteristics a partial-sign constraint removes little variance while adding bias. Fourth, the "paths first, join later" architecture spans exactly the monotone tree class, so any extra flexibility must break a partial sign; restricting marginal or theme-directional behaviour avoids this. A Monte Carlo calibrated to JKP correlations and an out-of-sample study of the 153 JKP factor premia (1975–2024) support these predictions, conditionally: for capped value-weighted factors the CT restrictions raise the out-of-sample R² of factor-premium forecasts from 0.08% to 0.42%, and the non-negativity restriction raises the R² of every unrestricted multivariate model in both value- and equal-weighted factors, but restrictions act as substitutes — stacked on an already monotone model it can lower accuracy — and for these models no single improvement is statistically significant on its own. The same restrictions can be built into neural networks by construction (non-negative weights after the restricted inputs, with mixed convex and concave units to escape a convexity trap, and theme coordinates for the directional restriction). On the same simulated panels the network ladder reproduces the tree ladder's pattern of gains and losses, and on the factor premia unrestricted networks are unstable while CT2 makes the monotone network the most accurate forecaster (out-of-sample R² 1.13%). Imposing CT2 inside the training loss is no better than projecting afterwards. A complete pipeline for the stock-level study on WRDS data, with trees and networks, accompanies the paper.
---

# 1. Introduction

Out-of-sample return prediction is a contest between bias and variance. Welch and
Goyal (2008) showed that the historical average excess return is hard to beat
because predictive regressions estimated on short, noisy samples have large
variance. Campbell and Thompson (2008, CT hereafter) showed that two weak
restrictions motivated by economic theory tilt the contest: (CT1) if an estimated
predictive slope has the sign opposite to what theory predicts, the predictor is
ignored; (CT2) a negative forecast of the equity premium is replaced by zero.
With these restrictions many predictors beat the historical average, and CT map
the small out-of-sample $`R^2`$ into economically meaningful Sharpe-ratio gains.

Modern return prediction looks very different. Gu, Kelly and Xiu (2020) and the
common-task framework built on the Jensen, Kelly and Pedersen (2023, JKP) data
(Hellum, Jensen, Kelly and Pedersen, 2025) forecast the cross-section of stock
returns with hundreds of characteristics and flexible learners; gradient-boosted
trees (XGBoost, LightGBM) are among the most successful. Each JKP characteristic
comes with a theory sign — the direction in which the original paper found it to
predict returns — so the natural question is whether CT's restrictions can be
carried over. Two features make this non-trivial. Predictors interact, so the
effect of one characteristic depends on the others; and they are correlated, so
the *marginal* relation documented in the original paper (a univariate sort) need
not coincide with the *partial* relation a joint model estimates. Earlier work in
this project (the "restriction ladder" on the JKP stock panel) found that a sign
restriction costs nothing in additive models but a lot once interactions are
allowed: a free LightGBM model reaches a decile long–short Sharpe ratio of 4.25 in
1990–2010 against 2.59 for the same model with monotone constraints.

This paper explains that finding and proposes alternatives. Our contributions:

1. **Restrictions as projections (Section 3).** Both CT restrictions are metric
   projections onto closed convex cones. A one-line consequence of convex
   analysis (Proposition 1) is that, whenever the true conditional mean satisfies
   the restriction, projecting *any* forecast onto it reduces the squared error in
   every period by at least the squared distance moved. For cone restrictions the
   projection also weakly raises the correlation with the true conditional mean
   (Corollary 1), which — through CT's own $`R^2`$-to-Sharpe mapping and its
   cross-sectional analogue (Grinold's fundamental law) — means a higher Sharpe
   ratio. The inequality yields a test of the restriction (Corollary 2): the
   realised gain minus the distance moved equals the next-period return of the
   theory portfolios the model bets against.
2. **CT in the cross-section (Section 3.3).** A univariate cross-sectional slope is
   the return of a long–short portfolio (Fama, 1976), so CT1 ("the forecast's slope
   on value is positive") and CT2 ("the forecast premium of the value portfolio is
   non-negative") are the same linear inequality on the month's forecast vector.
   With 153 JKP characteristics this is 153 inequalities; their projection is a
   non-negative least-squares problem whose solution adds the smallest tilt toward
   each anomaly the model was betting against — CT's "use the historical mean when
   the sign is wrong", anomaly by anomaly — and leaves every interaction intact.
3. **Marginal versus partial signs (Section 4).** The published signs are marginal;
   LightGBM/XGBoost monotone constraints are partial. With correlated
   characteristics the two disagree in both directions: a characteristic whose
   sort is positive can have a negative partial effect (two value measures used as
   a hedge), and a characteristic with a positive partial effect can have a negative
   sort (a weak size premium negatively correlated with momentum, quality and low
   risk). In the JKP factors 36% of the factors with a positive premium receive a
   negative tangency weight and 38% have a negative alpha against their own theme.
4. **Implementing restrictions in trees (Section 5).** We document how monotone
   constraints work inside boosted trees, show that LightGBM's "advanced" (and
   occasionally "intermediate") method violates monotonicity when the data contain
   missing values, prove that the "paths first, join later" architecture suggested
   for this project spans exactly the monotone-tree class (Proposition 3), and argue
   from the theory of multivariate isotonic regression that a partial-sign
   restriction regularises little when many characteristics interact (with JKP
   correlations, two stocks are ordered in all of 20 characteristics with probability
   $`5\times10^{-5}`$). We propose two alternatives that keep interactions: projections
   onto marginal constraints, and *theme-directional* monotonicity imposed through a
   reparametrisation.
5. **Evidence (Sections 6–7).** A Monte Carlo calibrated to JKP theme correlations
   covers every combination of right and wrong partial and marginal signs. Partial
   monotonicity follows a bias–variance crossover (large gains with little data,
   losses with more data once interactions reverse a sign); the theme-directional
   restriction is the most robust tree restriction; a 50/50 blend of the restricted
   and free models is the best insurance; and marginal projections almost never bind
   when the published sorts are right and are very costly when they are wrong —
   exactly the cases the restriction test flags. On the
   153 JKP factor premia, CT's restrictions replicate: out-of-sample $`R^2`$ against the
   historical average rises from 0.08% (unrestricted univariate regressions,
   combined) to 0.42% (CT1+CT2) for capped value-weighted factors, and CT2 raises
   the out-of-sample $`R^2`$ of every unrestricted multivariate model in value- and
   equal-weighted factors and in the post-publication sample, where the signs were
   knowable — consistently, though no single improvement is significant on its own.
   For equal-weighted factors the literal CT restrictions add nothing and CT2 lowers
   the accuracy of already-monotone models: restrictions are substitutes, as the
   bias–variance logic predicts.
   In the factor portfolio, the binding problem is estimation error: a restriction
   on implied premia in the $`\Sigma^{-1}`$ metric is the CT-consistent one
   (Proposition 4), while the non-negative-weight constraint helps or hurts
   depending on how much estimation error it removes.

6. **Neural networks (Section 9).** Every rung can be imposed in a neural network by
   construction: non-negative weights after the restricted inputs give partial
   monotonicity with interactions, monotone additive paths give the additive rung,
   and the theme reparametrisation gives the directional one. A network with
   non-negative weights and ReLU units can only fit *convex* functions, which mixed
   convex, concave and saturated units avoid. On the Monte Carlo panels the
   network ladder reproduces the tree ladder (the same sign of gain or loss in
   79–100% of the cells with non-negligible gains). On the factor premia, CT2
   rescues unstable networks and makes the monotone network the most accurate
   forecaster, and CT2 inside the training loss is no better than the projection
   after training.

The stock-level ladder itself requires WRDS data; Section 8 describes the pipeline
that extends the earlier ladder with the new rungs and the restriction test, and
the predictions our results imply for it.

# 2. Related literature

**Economic restrictions in return prediction.** CT (2008) impose sign and
non-negativity restrictions by truncation. Pettenuzzo, Timmermann and Valkanov
(2014) impose non-negative premia and bounds on the conditional Sharpe ratio in a
Bayesian framework and find the Sharpe-ratio bound most valuable. Hillebrand,
Lee and Medeiros smooth CT's hard thresholds by bagging; Lee, Tu and Ullah (2014)
impose monotonicity in nonparametric predictive regressions; Li, Li, Lyu and Yu
(2025) dominate the historical average with a conservative constant slope;
Rapach, Strauss and Zhou (2010) combine univariate forecasts. All of these work
with one or a few time-series predictors. Goyal, Welch and Zafirov (2024) update
the evidence that most predictors fail out of sample.

**Machine learning in the cross-section.** Gu, Kelly and Xiu (2020) document large
gains from trees and neural networks; Freyberger, Neuhierl and Weber (2020) find
that additive nonparametric effects of a few characteristics capture much of the
cross-section; Kelly, Malamud and Zhou (2024) show that complex models can raise
Sharpe ratios even with small or negative $`R^2`$; Avramov, Cheng and Metzker (2023)
show that ML profits concentrate in hard-to-arbitrage stocks, a different sense of
"economic restriction". Kozak, Nagel and Santosh (2020) impose an economically
motivated prior — implausibly high Sharpe ratios are unlikely — on the SDF, the
cross-sectional analogue of Pettenuzzo et al.'s Sharpe bound. JKP (2023) provide
the signed factors and themes we use; McLean and Pontiff (2016) show premia
decline after publication, which matters for how much a 1990 investor could know.

**Monotone learning and shape restrictions.** XGBoost (Chen and Guestrin, 2016) and
LightGBM (Ke et al., 2017) enforce monotone constraints split by split; Auguste,
Malory and Smirnov (2020) propose the less restrictive methods implemented in
LightGBM. Deep lattice networks (You et al., 2017; Gupta et al., 2016) build
monotone neural networks from per-feature calibrators and monotone lattices — the
neural version of "paths first, join later". In statistics, isotonic least squares
is a strong, adaptive regulariser in one dimension (Chatterjee, Guntuboyina and Sen,
2015) but a weak one in many dimensions (Han, Wang, Chatterjee and Samworth, 2019).
Jagannathan and Ma (2003) show that a "wrong" constraint (no short sales) can help
portfolio performance by shrinking the covariance matrix — a reminder that a
restriction can help for statistical rather than economic reasons.

# 3. Restrictions as projections

## 3.1 Set-up

Write the return as $`r = m(x) + \varepsilon`$ with $`m(x)=\mathbb E[r\mid x]`$ and
$`\mathbb E[\varepsilon\mid x]=0`$. For any forecast $`f`$,
$`\mathbb E[(r-f)^2] = \lVert m-f\rVert^2 + \sigma^2`$: comparing mean squared errors
(and CT's out-of-sample $`R^2`$) is comparing distances to the true conditional mean.
In the cross-section of one month we use the inner product
$`\langle u,v\rangle=\sum_i w_iu_iv_i`$ over the $`N`$ stocks (equal weights $`w_i=1/N`$
unless stated). A theory sign $`s_j\in\{-1,0,1\}`$ orients characteristic $`j`$.

## 3.2 The two CT restrictions are projections

CT forecast $`r_{t+1}`$ by $`\hat a+\hat bx_t`$. **Lemma 1.** (a) CT2,
$`f\mapsto\max(f,0)`$, is the projection onto the cone $`[0,\infty)`$. (b) CT1 — set
$`\hat b=0`$ (forecast $`=\bar r`$) if $`s\hat b<0`$ — is the least-squares projection of
the fitted values onto the cone $`\{a+bx: sb\ge0\}`$. (Proofs in Appendix A and
`docs/THEORY.md`.)

**Proposition 1.** Let $`C`$ be closed and convex and $`P_C`$ the projection. If
$`m\in C`$, then for every forecast $`f`$
```math
\lVert P_Cf-m\rVert^2\le\lVert f-m\rVert^2-\lVert f-P_Cf\rVert^2 .
```

The restriction never hurts if the theory is right in the sense encoded by $`C`$,
and the gain is at least the squared distance the forecast is moved. If $`m\notin C`$
the restriction can add bias — the familiar trade-off, now with a precise
statement of what "theory right" must mean.

**Corollary 1 (correlation and Sharpe ratio).** If $`C`$ is a cone, $`m\in C`$ and
$`\langle f,m\rangle>0`$, then $`\mathrm{corr}(P_Cf,m)\ge\mathrm{corr}(f,m)`$.

**Corollary 2 (a test of the restriction).** With realised returns $`r`$,
$`G=\lVert r-f\rVert^2-\lVert r-P_Cf\rVert^2`$ and $`D=\lVert f-P_Cf\rVert^2`$,
$`G-D=2\langle P_Cf-f,\,r-P_Cf\rangle`$ and $`\mathbb E[G-D\mid f]\ge0`$ if $`m\in C`$.
For CT2, $`G-D=2r_{t+1}|f_t|\mathbf 1\{f_t<0\}`$: the restriction is rejected if
returns are negative precisely when the model predicts a negative premium.

## 3.3 CT in the cross-section

**Proposition 2.** The univariate cross-sectional slope of a forecast $`f`$ on
characteristic $`j`$ equals $`\langle f,x_j-\bar x_j\rangle/\lVert x_j-\bar x_j\rVert^2`$,
the forecast return of the portfolio with weights $`\propto x_j-\bar x_j`$. Hence CT1
for the slope is CT2 for that portfolio.

We therefore consider the cones
```math
C_{\text{cov}}=\{f:\langle f,s_j(x_j-\bar x_j)\rangle\ge0\ \forall j\},\qquad
C_{\text{spr}}=\{f:\langle f,a_j\rangle\ge0\ \forall j\},
```
with $`a_j=s_j(\mathbf 1_{\text{top}}/w_{\text{top}}-\mathbf 1_{\text{bottom}}/w_{\text{bottom}})`$
the weights of the JKP tercile factor: "the forecast premium of every published,
signed factor is non-negative". The projection solves
$`\lambda^\star=\arg\min_{\lambda\ge0}\lVert f+A\lambda\rVert^2`$ (non-negative least
squares) and sets $`P_Cf=f+A\lambda^\star`$. It is applied to each month's forecasts
of any model, after fitting, without access to future data. A third cone,
$`C_{\text{mono}}`$, requires the forecast's quintile sorts on every characteristic to
be monotone (the shape most anomaly papers report); it is computed with Dykstra's
alternating projections.

## 3.4 From $`R^2`$ to Sharpe ratios

CT's mapping for a market timer with buy-and-hold Sharpe ratio $`s_0`$ is
$`s_1^2=(s_0^2+R^2)/(1-R^2)`$. In the cross-section, with $`N`$ stocks whose
residuals are independent, the Sharpe ratio of the forecast-weighted long–short
portfolio satisfies $`SR^2=N R^2_\star/(1-R^2_m)`$, where $`R^2_\star`$ is the $`R^2`$ of
the optimally scaled forecast and $`R^2_m`$ the infeasible $`R^2`$ of the truth — CT
with $`s_0=0`$ summed over $`N`$ bets, i.e. Grinold's (1989) fundamental law. With
$`N=1{,}000`$ and a monthly $`R^2`$ of 0.5% the bound is an annual Sharpe ratio of 7.8;
realised ratios are far lower because residuals are correlated and forecasts noisy,
but the mapping makes Corollary 1 economically relevant: a true cone restriction
cannot lower the correlation with the truth, so it cannot lower this Sharpe ratio
(@FIG:02_r2_to_sharpe).

![CT's $`R^2`$-to-Sharpe mapping in the time series (left) and its cross-sectional analogue (right).](../../outputs/figures/02_r2_to_sharpe.png){width=95%}

![Proposition 1 in two dimensions. Left: the truth satisfies the restriction, so the projected forecast is closer. Right: the truth violates it, and the restriction adds bias.](../../outputs/figures/02_projection_geometry.png){width=85%}

# 4. What does "the theory sign" mean with many predictors?

The evidence behind each JKP sign is a marginal statement: sorting stocks on $`x_j`$
alone, the theory-favoured tercile outperforms. A monotone constraint inside a joint
model is a partial statement: holding all other characteristics fixed, a higher
$`x_j`$ never lowers the forecast. In the linear Gaussian case
$`m(x)=\beta'x`$, $`\mathrm{Cov}(x)=\Sigma`$, the marginal slope is
$`(\Sigma\beta)_j/\Sigma_{jj}=\beta_j+\sum_{k\ne j}\beta_k\Sigma_{jk}/\Sigma_{jj}`$
(Lemma 2), so the two signs differ whenever spill-overs through correlated
characteristics dominate the own effect (@FIG:02_marginal_vs_partial).

![Two predictors, slope of $`x_1`$ = 1: the sort on $`x_2`$ is positive iff $`\rho+\beta_2>0`$; the partial sign is that of $`\beta_2`$.](../../outputs/figures/02_marginal_vs_partial.png){width=60%}

Both disagreements occur in the data. Using the signed JKP factor returns over
1972–2024 (all 153 factors complete), 138 factors have a positive mean — the
marginal sign agrees with the original paper. Of these 138, **50 receive a negative
weight in the (Ledoit–Wolf) tangency portfolio** and **53 have a negative alpha when
regressed on the other factors of their own theme** (@TAB:signs). Tangency weights and
within-theme alphas are partial objects; the theory makes no claim about their
signs, and a model that respects the marginal signs will typically need negative
partial loadings on roughly a third of the characteristics. This is the same
magnitude as in the earlier stock-level ladder, where the free LightGBM model moved
against the sign in about 40% of its fitted variation and a ridge join of
sign-restricted shape functions reversed 40–51% of the signs.

| | count |
|---|---|
| factors (complete 1972–2024) | 153 |
| mean > 0 (marginal sign agrees with theory) | 138 |
| … of which negative tangency weight | 50 |
| … of which negative alpha against theme-mates | 53 |
| pre-1990 mean > 0 | 133 |
| 1990–2024 mean > 0 | 129 |
| sign of pre-1990 mean = sign of 1990–2024 mean | 129 |

: @TABCAP:signs Marginal versus partial signs in the JKP factors (US, capped value weights). Source: `outputs/tables/jkp_sign_reliability.csv`, `jkp_marginal_vs_partial.csv`.

The reverse case — a positive partial effect with a negative sort — arises for weak
characteristics correlated with strong ones. Signed size is negatively correlated
with signed momentum (−0.40), quality (−0.30) and low risk (−0.41) at the theme
level; a small positive partial size premium then produces a negative univariate
size spread. Neither concept nests the other, so a theory restriction must state
which it means. The original papers mean the marginal one.

# 5. Imposing restrictions in boosted trees

## 5.1 How monotone constraints work, and an audit

In XGBoost and LightGBM a split on a constrained characteristic is admissible only
if the child on the theory side receives the higher output; after the split, the
outputs of everything below the left child are capped (and below the right child
floored) at the midpoint ("basic") or at tighter data-dependent bounds
("intermediate", "advanced"; Auguste et al., 2020), so later splits on other
characteristics cannot reverse the order. Every tree is monotone and so is their
sum (@FIG:02_monotone_split_mechanics).

![How a monotone constraint propagates through a tree: the order set by a split on a constrained characteristic is protected by caps and floors on everything below it.](../../outputs/figures/02_monotone_split_mechanics.png){width=100%}

Interaction constraints `[[0],[1],…]` restrict each tree to one
characteristic, producing an additive model in which partial and marginal effects
of each component coincide.

We audited the constraint exactly: along one axis a tree ensemble is a step
function that can change only at that axis's split thresholds, so evaluating the
model between consecutive thresholds at many base points checks monotonicity
without approximation (`ctml.models.trees.audit_monotone`). Without missing
values, all LightGBM methods and XGBoost were exact. With 15% missing values,
LightGBM's "advanced" method violated monotonicity (worst wrong-way step 5.5% of
the prediction's standard deviation, 24 of 30 features), "intermediate" leaked
slightly in 3 of 8 seeds (at most 0.5%), and "basic" and XGBoost remained exact;
switching LightGBM's missing-value handling off removed every violation. The
earlier ladder used "intermediate" on data with many missing ranks; we default to
"basic" and audit every fitted model.

| method | data | worst wrong-way step / s.d. of prediction | features violated |
|---|---|---|---|
| LightGBM basic, intermediate, advanced | no missing values | 0 | 0 |
| LightGBM advanced | 15% missing | 0.055 | 24–25 of 30 |
| LightGBM intermediate | 15% missing | ≤ 0.005 (3 of 8 seeds) | ≤ 1 |
| LightGBM basic | 15% missing | 0 | 0 |
| XGBoost hist | 15% missing | 0 | 0 |
| any LightGBM method, `use_missing=False` | 15% missing | 0 | 0 |

: @TABCAP:audit Exact monotonicity audit. Source: `outputs/tables/tree_audit*.csv`.

![First trees of a free and a monotone LightGBM model on two correlated value measures whose partial effects have opposite signs. Orange nodes split on measure B. The free tree gives the high-B branch the lower value (a hedge); the monotone tree cannot and splits on A only.](../../outputs/figures/01_trees_free_vs_mono.png){width=100%}

## 5.2 Why the partial restriction costs more with interactions

In an additive model the partial restriction is a restriction on $`p`$ univariate
shape functions, a small class: isotonic least squares converges at rate
$`n^{-2/3}`$ and adapts to simpler shapes (Chatterjee et al., 2015). The earlier
ladder found exactly this: R3 (additive) and R4 (additive + monotone) are
indistinguishable. With interactions the restriction acts on a $`p`$-dimensional
monotone class, whose minimax rate $`n^{-\min\{2/(d+2),1/d\}}`$ (Han et al., 2019) is
essentially no regularisation for large $`d`$. An intuitive version: a partial-sign
constraint only compares two stocks when one dominates the other in every
characteristic. Simulating stocks with the JKP factor correlation structure, the
share of such pairs is 11% for 5 characteristics, 0.9% for 10, 0.005% for 20 and
zero in 20,000 draws for 30 or more (@FIG:02_partial_order_comparability). At observed stocks a
153-dimensional monotonicity constraint restricts almost nothing; in a boosted tree
it bites through the axis-aligned way trees extrapolate, adding bias without much
variance reduction.

![Share of stock pairs ordered in every characteristic, as a function of the number of characteristics (log–log).](../../outputs/figures/02_partial_order_comparability.png){width=60%}

## 5.3 "Paths first, join later"

**Proposition 3.** If $`\varphi_j`$ is $`s_j`$-monotone and $`g`$ is non-decreasing in
each argument, $`F(x)=g(\varphi_1(x_1),\dots,\varphi_p(x_p))`$ satisfies every partial
sign. If the $`\varphi_j`$ are strictly monotone and $`g`$ is a monotone-constrained tree
ensemble, the class of such $`F`$ equals the class of monotone-constrained tree
ensembles on $`x`$.

Trees are invariant to strictly monotone transformations of inputs, so
per-characteristic monotone paths followed by a monotone joiner add nothing to R5
unless the paths coarsen the inputs (isotonic paths with flat segments, R7) or the
joiner is restricted (additive R4, non-negative linear R7c). Any joiner that
improves on R5 must be able to reverse a partial sign; the concern that "the
learner may mess up the sign restrictions in the rejoinder" is not a side effect
but the only source of additional flexibility. Deep lattice networks (You et al.,
2017) implement the same architecture for neural networks and inherit the same
logic.

![The "paths first, join later" architecture and the rungs of the ladder it nests.](../../outputs/figures/02_architecture.png){width=95%}

## 5.4 Two alternatives that keep interactions

**Marginal projections (P-cov, P-spr, P-mono).** Fit any unrestricted model and
project each month's forecasts onto $`C_{\text{cov}}`$, $`C_{\text{spr}}`$ or
$`C_{\text{mono}}`$ (Section 3.3). These impose exactly what the published evidence
claims, leave every interaction and hedge intact, are covered by Proposition 1 and
Corollaries 1–2, and come with the restriction test.

**Theme-directional monotonicity (rung T).** Replace the oriented characteristics
$`z_j`$ of each JKP theme $`g`$ by the theme score $`u_g=\frac1{|g|}\sum_{j\in g}z_j`$ and
deviations $`e_j=z_j-u_g`$. Moving a stock up on every measure of a theme raises
$`u_g`$ and leaves the deviations unchanged, so a standard monotone constraint on
$`u_g`$ alone (deviations free) imposes "more of the theme is better" while allowing
hedges between measures of the same theme and interactions (Lemma 4). @FIG:01_value_pair_surfaces
shows the fitted surfaces for the two-value-measure example: the monotone models
collapse onto measure A, the theme-directional model recovers the tilted contours.

![Fitted surfaces for two correlated value measures whose sorts are both positive but whose partial effects have opposite signs.](../../outputs/figures/01_value_pair_surfaces.png){width=95%}

| rung | model | restriction | type |
|---|---|---|---|
| R1 | ridge on ranks | — | — |
| R1s | least squares, sign-restricted slopes | partial, linear | fit |
| R2 | univariate slopes, CT1 filter, equal weights | marginal, linear | fit |
| R3 | LightGBM, one characteristic per tree | — | — |
| R4 | R3 + monotone | partial = marginal per component | fit |
| R5 | LightGBM monotone, interactions | partial, everywhere | fit |
| R5c | R5, constraints only where the original evidence used controls | partial, selective | fit |
| R6 | LightGBM free (Geertsema's specification) | — | — |
| R7a/b/c | isotonic per characteristic; EW / ridge / NNLS join | marginal per path | fit |
| T | LightGBM on theme coordinates, monotone in theme scores | directional | fit |
| X5/X6 | XGBoost monotone / free | partial / — | fit |
| P-cov, P-spr | projection of R6 on $`C_{\text{cov}}`$, $`C_{\text{spr}}`$ (CT1 = CT2) | marginal | post-fit |
| P-mono | projection of R6 on monotone sorts | marginal shape | post-fit |
| B | ½ R5 + ½ R6 | soft | combination |

: @TABCAP:ladder The extended restriction ladder.

<!-- RESULTS-SECTIONS -->
