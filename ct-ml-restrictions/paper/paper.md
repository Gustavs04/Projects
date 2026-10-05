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
(Figure 1).

![Figure 1. CT's $`R^2`$-to-Sharpe mapping in the time series (left) and its cross-sectional analogue (right).](../outputs/figures/02_r2_to_sharpe.png){width=95%}

![Figure 2. Proposition 1 in two dimensions. Left: the truth satisfies the restriction, so the projected forecast is closer. Right: the truth violates it, and the restriction adds bias.](../outputs/figures/02_projection_geometry.png){width=85%}

# 4. What does "the theory sign" mean with many predictors?

The evidence behind each JKP sign is a marginal statement: sorting stocks on $`x_j`$
alone, the theory-favoured tercile outperforms. A monotone constraint inside a joint
model is a partial statement: holding all other characteristics fixed, a higher
$`x_j`$ never lowers the forecast. In the linear Gaussian case
$`m(x)=\beta'x`$, $`\mathrm{Cov}(x)=\Sigma`$, the marginal slope is
$`(\Sigma\beta)_j/\Sigma_{jj}=\beta_j+\sum_{k\ne j}\beta_k\Sigma_{jk}/\Sigma_{jj}`$
(Lemma 2), so the two signs differ whenever spill-overs through correlated
characteristics dominate the own effect (Figure 3).

![Figure 3. Two predictors, slope of $`x_1`$ = 1: the sort on $`x_2`$ is positive iff $`\rho+\beta_2>0`$; the partial sign is that of $`\beta_2`$.](../outputs/figures/02_marginal_vs_partial.png){width=60%}

Both disagreements occur in the data. Using the signed JKP factor returns over
1972–2024 (all 153 factors complete), 138 factors have a positive mean — the
marginal sign agrees with the original paper. Of these 138, **50 receive a negative
weight in the (Ledoit–Wolf) tangency portfolio** and **53 have a negative alpha when
regressed on the other factors of their own theme** (Table 1). Tangency weights and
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

: Table 1. Marginal versus partial signs in the JKP factors (US, capped value weights). Source: `outputs/tables/jkp_sign_reliability.csv`, `jkp_marginal_vs_partial.csv`.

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
sum (Figure 4).

![Figure 4. How a monotone constraint propagates through a tree: the order set by a split on a constrained characteristic is protected by caps and floors on everything below it.](../outputs/figures/02_monotone_split_mechanics.png){width=100%}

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

: Table 2. Exact monotonicity audit. Source: `outputs/tables/tree_audit*.csv`.

![Figure 5. First trees of a free and a monotone LightGBM model on two correlated value measures whose partial effects have opposite signs. Orange nodes split on measure B. The free tree gives the high-B branch the lower value (a hedge); the monotone tree cannot and splits on A only.](../outputs/figures/01_trees_free_vs_mono.png){width=100%}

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
zero in 20,000 draws for 30 or more (Figure 6). At observed stocks a
153-dimensional monotonicity constraint restricts almost nothing; in a boosted tree
it bites through the axis-aligned way trees extrapolate, adding bias without much
variance reduction.

![Figure 6. Share of stock pairs ordered in every characteristic, as a function of the number of characteristics (log–log).](../outputs/figures/02_partial_order_comparability.png){width=60%}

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

![Figure 7. The "paths first, join later" architecture and the rungs of the ladder it nests.](../outputs/figures/02_architecture.png){width=95%}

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
hedges between measures of the same theme and interactions (Lemma 4). Figure 8
shows the fitted surfaces for the two-value-measure example: the monotone models
collapse onto measure A, the theme-directional model recovers the tilted contours.

![Figure 8. Fitted surfaces for two correlated value measures whose sorts are both positive but whose partial effects have opposite signs.](../outputs/figures/01_value_pair_surfaces.png){width=95%}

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

: Table 3. The extended restriction ladder.

# 6. Monte Carlo evidence

## 6.1 Two correlated value measures: a bias–variance sweep

The simplest setting with a hedge has two value measures with rank correlation
0.8 and a true conditional mean $`m=a\,\tfrac{z_A+z_B}{2}+b\,(z_A-z_B)`$: a theme
effect plus a within-theme spread. Both sorts are positive, but the partial effect
of B, $`a/2-b`$, is negative once $`b>a/2`$. We vary $`b`$ (the partial effect of B ranges
from +0.2 to −1.3), the training sample (20,000 or 300,000 observations) and the
signal-to-noise ratio ($`R^2`$ of the truth 1% or 5%), and fit the free, additive,
monotone, additive+monotone and theme-directional LightGBM models with identical
fixed hyper-parameters (Figure 9; three replications per cell; test set 50,000).

![Figure 9. $`R^2`$ against the true conditional mean as the partial effect of measure B turns negative. Left to right: little data and little signal → much data and more signal.](../outputs/figures/01_value_pair_sweep.png){width=100%}

With 20,000 observations and a 1% signal, the monotone models reach an $`R^2`$
against the truth of 0.92 when the theory is right and still 0.64 when the partial
effect of B is strongly negative, while the free model is negative ($`\approx-0.2`$):
the restriction removes so much variance that even a wrong partial sign is a good
bet. With 300,000 observations and a 5% signal the free model reaches 0.98
regardless of $`b`$, and the monotone models fall to 0.72 when the partial sign is
wrong — the bias regime. The theme-directional model is unaffected by the hedge
(0.98) because it constrains only the direction in which both measures rise
together, but it provides little regularisation in the small-sample cells. In this
experiment the free model is not tuned; part of the restrictions' small-sample
advantage is a substitute for statistical regularisation, which is why the main
Monte Carlo early-stops every model.

## 6.2 A JKP-calibrated Monte Carlo

**Design.** Each month has 1,000 stocks with 24 characteristics in six themes of
four (value, momentum, quality, investment, low risk, size). Characteristics are
generated theory-oriented from a persistent Gaussian process (monthly
autocorrelation 0.9) and ranked within month; the within-theme correlation is
0.6 and the between-theme correlations are 0.6 × the correlations of the signed
JKP theme returns over 1972–2024 (e.g. value–momentum −0.27, momentum–size −0.40,
value–investment 0.83). Under idiosyncratic-dominated returns, correlations of
characteristic-sorted long–short returns approximate cross-sectional correlations
of the characteristics, which justifies the calibration. Theory signs are random
(raw characteristics are $`x_j=\tfrac12+s_jz_j`$). Returns are $`r=m(x)+\varepsilon`$
with independent Gaussian noise; the true conditional mean is scaled so that it
explains 0.5% or 2% of the cross-sectional variance of returns (the latter produces
rank ICs of about 0.10–0.13, the range of the stock-level ladder). Training samples
have 24, 96 or 384 months; the test sample has 60 months; five replications per
cell. Every tree model is early-stopped on the last 20% of training months, so a
restriction is credited only for what statistical regularisation does not already
deliver.

Six data-generating processes place the truth inside or outside each cone:

| DGP | true conditional mean | partial signs right ($`m\in C_{\text{part}}`$) | sorts right ($`m\in C_{\text{cov}}`$) |
|---|---|---|---|
| additive | $`\sum_j\beta_jh_j(z_j)`$, $`\beta_j>0`$, $`h_j`$ increasing (linear, convex-tail, S-shaped) | ✓ | ✓ |
| weak | as additive, size theme just strong enough for its sort to keep the theory sign | ✓ | ✓ (thin margin) |
| hedge | $`\sum_g a_g h(u_g)+0.9\,a_g(z_{g1}-z_{g2})`$: theme effect plus within-theme spread | ✗ (one measure per theme) | ✓ |
| interact | $`\big(\sum_g a_g h_g(u_g)\big)(1+3\,z_{\text{size}})`$: effects reverse for the smallest stocks | ✗ (all, in regions) | ✓ |
| size | as additive with a weak size theme ($`a=0.1`$), negatively correlated with strong themes | ✓ | ✗ (size sorts negative) |
| wrong | as additive, size theme with the opposite sign and triple loadings | ✗ | ✗ |

: Table 4. Monte Carlo data-generating processes. Membership was verified for every seed by computing the true conditional mean's covariance with every oriented characteristic and its finite-difference partial derivatives. Code: `src/ctml/data/synthetic.py`.

Two features of the design came from failed first attempts (Appendix C): flipping
the sign of isolated characteristics does not make the theory wrong *marginally*,
because positively correlated theme-mates keep the sort positive; and with the
JKP correlation structure even an all-partial-signs-right truth can violate the
marginal cone (the `size` cell), the reverse of the hedge case.

Because the simulated truths are additive or nearly so with smooth shapes, ridge
regression on ranks is a strong competitor and beats the free LightGBM model in
most cells — unlike the stock-level data, where the free model dominates ridge.
We therefore focus on differences *between* the tree rungs, which isolate the
restrictions, and report ridge for reference.

## 6.3 Results

![Figure 10. Paired difference in $`R^2`$ against the true conditional mean relative to the free model R6, by DGP, signal and training length (five replications per cell; blue = better than R6).](../outputs/figures/03_sim_delta_heatmap_dR2.png){width=100%}

![Figure 11. As the previous figure, for the correlation with the true conditional mean (scale-free).](../outputs/figures/03_sim_delta_heatmap_dcorr.png){width=100%}

![Figure 12. Levels of $`R^2`$ against the truth at the realistic 2% signal (rank ICs of 0.10–0.13), mean ± 95% interval over replications.](../outputs/figures/03_sim_r2_truth_snr0.02.png){width=100%}

Figure 10 reports, for every cell, the paired difference in $`R^2`$
against the true conditional mean between each rung and the free model R6
(differences are taken within replication, so noise common to all models cancels;
Figure 11 repeats it for the correlation with the truth, which
is scale-free and closer to what decile sorts reward). Figure 12
shows levels at the realistic 2% signal. Six regularities emerge, each predicted by
Sections 3–5.

**1. Partial monotonicity follows the bias–variance script.** When every partial
sign is right (`additive`, `size`) the monotone model R5 gains in every cell, by
+0.24 in $`R^2`$ with 24 months of data and a 0.5% signal, falling to +0.03 with 384
months; the gain shrinks as data accumulate because the free model's variance
shrinks. When partial signs are wrong in a region (`interact`) the same restriction
gains with little data (+0.17) and loses with more (−0.05 at 384 months and 0.5%
signal, −0.10 at 2%): the crossover the earlier ladder's R5 < R6 result sits on. When
the theory is wrong (`wrong`) R5 loses 0.18–0.43 everywhere. XGBoost's monotone
model (X5) behaves identically, so this is not a library artefact.

**2. Mild hedges are cheap; interactions are not.** In `hedge` one measure per theme
has a negative partial effect, yet R5 still gains in all but the largest, most
informative cell (−0.006). The cost of a wrong partial sign scales with how much of
the signal runs through it; in `interact` every characteristic's effect reverses for
small stocks, and the additive monotone model R4 — the strongest regulariser — loses
up to 0.31.

**3. The theme-directional restriction is the robust tree restriction.** T gains
less than R5 when partial signs are right (it constrains one direction per theme
instead of every axis) but loses least when they are wrong through interactions
(−0.01 to −0.03 at 384 months versus −0.05 to −0.10 for R5), while still gaining
+0.14 and +0.08 in the small-sample `interact` cells (the largest gain of any tree
restriction at the 2% signal).

**4. A soft restriction is the best insurance.** The 50/50 blend of R5 and R6 gains
in every cell where any restriction gains (by 0.01–0.25 in $`R^2`$), loses at most 0.02
under `interact`, and under `wrong` loses at most 0.10 (and gains in the smallest
cell), against 0.18–0.43 for R5.

**5. Marginal projections are insurance with a deductible, not a free lunch.** In
the three DGPs whose sorts are comfortably right, the free model almost never
violates a marginal constraint (0.2–0.4 of 24 constraints per month on average,
always by tiny amounts), so P-cov and P-spr change nothing (|Δ| ≤ 0.004). When the
sorts are wrong they are very costly: −0.09 to −0.12 in `size` (one weak theme with
the wrong sort) and −0.74 to −0.86 in `wrong`. The monotone-sort projection P-mono
behaves the same way and is slightly biased even when the truth's sorts are right,
because a finite-sample quintile sort of a nonlinear truth need not be monotone.

The thin-margin DGP `weak` was added to look for the case where the projection
should pay: a correct but weak sort that a noisy free model might get backwards. It
does not pay there either (−0.005 to +0.004). Inspecting the months shows why:
with a thin population margin, the *realised* cross-section of 1,000 stocks has a
slightly negative size sort in some months (9 of 60 test months in one
replication), so the truth itself sits outside the month's cone and Proposition 1
no longer applies; in every month in which the truth satisfied the constraints the
projected forecast was at least as accurate, as the proposition requires. The
practical reading: "theory right" has to hold for the month's cross-section, which
weak premia cannot guarantee.

**6. The restriction test detects exactly the cells where the projection is
biased.** The mean of $`G-D`$ (Corollary 2) is essentially zero in `additive`,
`hedge` and `interact`, slightly negative in `weak` (where the truth leaves the cone
in some months) and strongly negative in every replication of `size` and `wrong`
(Table 5). Because the test statistic is the realised return of the theory
portfolios the model bets against, it is available in real data without knowing the
truth — the way to decide, characteristic by characteristic, whether a marginal
restriction should be imposed.

| DGP | partial / sort right | constraints violated by R6 per month (of 24) | mean $`G-D`$ (×10⁴) | share of replications with $`G-D<0`$ | $`\Delta R^2`$ of P-cov vs R6 |
|---|---|---|---|---|---|
| additive | ✓ / ✓ | 0.36 | +0.00 | 0.10 | +0.000 to +0.004 |
| weak | ✓ / ✓ (thin) | 1.30 | −0.62 | 0.43 | −0.005 to +0.004 |
| hedge | ✗ / ✓ | 0.16 | +0.02 | 0.30 | +0.000 to +0.001 |
| interact | ✗ / ✓ | 0.33 | +0.02 | 0.00 | +0.000 to +0.001 |
| size | ✓ / ✗ | 4.00 | −26.00 | 1.00 | −0.124 to −0.092 |
| wrong | ✗ / ✗ | 4.32 | −179.03 | 1.00 | −0.860 to −0.738 |

: Table 5. The marginal projection P-cov and its restriction test in the Monte Carlo (30 replication-cells per DGP). Source: `outputs/tables/sim_restriction_test_summary.csv`, `sim_delta_vs_R6.csv`.

Two caveats. First, ridge regression beats the free LightGBM model in most cells,
because these truths are close to additive and smooth; restricted trees gain partly
by behaving more like smooth additive models, which is what the restrictions do.
Second, the free model here is early-stopped; with fixed hyper-parameters
(Section 6.1) the restrictions' small-sample advantage is much larger, and some of
it is a substitute for statistical regularisation.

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

: Table 6. Pooled out-of-sample $`R^2`$ (%) against each factor's historical average; Clark–West $`t`$ on the cross-factor monthly average of the adjusted loss differential. The post-publication sample (37% of observations) is where a real-time investor knew the sign. Source: `outputs/tables/factor_ct_forecasts.csv`.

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

![Figure 13. Pooled out-of-sample $`R^2`$ against each factor's historical average, 1975–2024. Green bars carry an economic restriction.](../outputs/figures/04_factor_r2.png){width=75%}

## 7.3 Economic value

For each factor we form CT's mean–variance timer ($`\gamma=3`$, weights
$`f_t/(\gamma\hat\sigma^2_t)`$ restricted to $`[0,1.5]`$) and compare it with the same
investor using the historical average. Median certainty-equivalent gains are
positive for every model: 20–25 bp per year for the CT regressions, 44–49 bp for
the pooled linear models and 17–58 bp for the tree models, with 61–72% of factors
showing a gain (Table 7). Two caveats matter. First, the timer's weight bounds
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

: Table 7. Economic value of the per-factor timers relative to the historical-average timer (CT's investor, $`\gamma=3`$, weights in $`[0,1.5]`$). Source: `outputs/tables/factor_ct_economic.csv`.

![Figure 14. Per factor: out-of-sample $`R^2`$ and the Sharpe-ratio gain of the CT timer over the HA timer, with CT's mapping.](../outputs/figures/04_factor_r2_vs_sharpe.png){width=60%}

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

: Table 8. Out-of-sample $`R^2`$ (%) against the historical average, capped value-weighted versus equal-weighted JKP factors. Source: `factor_ct_forecasts.csv`, `factor_ct_forecasts_ew.csv`.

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

: Table 9. Out-of-sample Sharpe ratios (annualised), 153 signed JKP factors, 1990–2024. $`t`$: HAC test of the Sharpe-ratio difference (Ledoit and Wolf, 2008). Source: `outputs/tables/factor_portfolio_nonneg.csv`.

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

![Figure 15. Out-of-sample Sharpe ratios of factor portfolios under different non-negativity restrictions, 1990–2024.](../outputs/figures/05_factor_portfolio_nonneg.png){width=85%}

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
extends the ladder with the rungs of Table 3: sign-restricted least squares (R1s),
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

Table 10 reproduces the preliminary validation-period results of the earlier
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

: Table 10. Preliminary stock-level results, target months 1990–2010 (earlier notebook run; not reproduced here).

Each pattern has a counterpart in our results.

* **R3 ≈ R4.** In an additive model partial and marginal signs of each component
  coincide (Section 5), so the restriction is consistent with the published sorts
  wherever the univariate shape is monotone; at JKP sample sizes it neither costs
  nor buys much. The insensitivity of R4 to the sign source (1.26 / 1.18 / 1.22 for
  published / pre-1990 / real-time signs) fits the same reading.
* **R5 ≪ R6.** The partial restriction with interactions binds where correlated
  characteristics are used as hedges. In the JKP factors 36–38% of the
  positive-premium factors have negative partial loadings (Table 1), close to the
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

# 9. Neural networks: the same restrictions by architecture

Gu, Kelly and Xiu (2020) find that neural networks are the best single forecaster of
stock returns, so the question of this paper applies to them as well. This section
shows how every rung of the ladder can be built into a network by construction. It
then repeats the Monte Carlo and the factor study with networks on the same data.
The full treatment, with proofs and literature, is in `docs/NEURAL_NETS.md`; the
code is `src/ctml/models/neural.py`.

## 9.1 Construction

Restricted characteristics enter oriented, $`z_j=s_j(x_j-\tfrac12)`$. Three facts
carry the construction (proofs in `docs/NEURAL_NETS.md`, Lemmas N1–N3):

1. *Monotone by construction.* If all activations are non-decreasing, the
   first-layer weights on restricted inputs and all later weights are non-negative,
   and free inputs enter only the first layer, then the network is non-decreasing in
   every restricted input for every value of the free inputs. This is the partial
   cone $`C_{\text{part}}`$ with interactions, the analogue of R5. Seed ensembles and
   $`\max(f,0)`$ stay in the cone; a blend with the free network does not.
2. *The convexity trap.* If, in addition, every activation is convex (ReLU), the
   network is convex in its inputs and cannot fit a saturating or S-shaped premium.
   Mixed convex, concave and saturated units (Runje and Shankaranarayana, 2023) avoid
   this and keep universal approximation of monotone functions
   (Figure 16).
3. *A Lipschitz alternative.* If $`g`$ is $`\lambda`$-Lipschitz in the $`\ell_1`$ norm,
   $`f=g+\lambda\sum_{j\in M}z_j`$ is monotone in the restricted inputs $`M`$ (Nolte, Kitouni and Williams, 2023); the bound
   doubles as a slope cap.

![Figure 16. The convexity trap. Left: three increasing activations. Middle and right: 20,000 noisy draws (the truth explains 20% of the variance) of a concave and an S-shaped monotone truth, fitted by a network with non-negative weights and ReLU units only (red; it can only bend upwards), by the mixed-unit N3 (blue) and by the free N0 (orange).](../outputs/figures/10_nn_activation_mechanics.png){width=100%}

![Figure 17. Every network rung and the post-processing step. Blue: weights forced non-negative; dashed: free weights (first layer only); ∪, ∩, S: convex, concave and saturated units.](../outputs/figures/10_nn_architectures.png){width=100%}

Figure 17 shows the resulting ladder. N0 is GKX's NN3 (32-16-8 ReLU);
N1 and N2 are neural additive models (Agarwal et al., 2021) with free and monotone
paths (R3 and R4); N3 and N3L are the two monotone constructions (R5); NT is N3 on
the theme coordinates of Lemma 4 (T); NP feeds monotone one-dimensional calibrators
into an N3 joiner. This is the deep-lattice idea (You et al., 2017); by Proposition 3
it stays in the partial cone, and since monotone calibrators can approximate the
identity it can represent at least what N3 can. NS adds a penalty on wrong-signed input
gradients (Sill and Abu-Mostafa, 1997; Gupta et al., 2019). It is soft and gives no
guarantee. The marginal projections and CT2 apply to any network forecast unchanged,
because Proposition 1 does not depend on how the forecast was produced. Training
follows GKX with two deviations forced by the restrictions. There are no normalisation
layers: a negative batch-normalisation scale would flip a path, and layer
normalisation breaks monotonicity outright. And the output weights of non-negative
layers start small, in the spirit of Hoedt and Klambauer (2023). Other deviations save
compute: one architecture, fixed L1 penalty and learning rate, one to three seeds
instead of ten, and batches chosen so that every epoch has at least 40 optimiser steps
(so the 24-month samples are not under-trained). A sampled grid audit, which can find
violations but not certify their absence, finds no wrong-way step for N3 and N3L and
steps of at most $`1.3\times10^{-7}`$ of the forecast's standard deviation (float32
rounding) for N2 and NP.

![Figure 18. The two correlated value measures of Section 6.1, fitted by networks. Like the monotone tree, the partially monotone N3 and the additive N2 cannot express the hedge (vertical bands); the theme-directional NT can.](../outputs/figures/10_nn_value_pair_surfaces.png){width=100%}

## 9.2 Monte Carlo

The networks are fitted to the first three of the tree Monte Carlo's five
replications (108 panels, identical seeds), so every network is paired with its tree
analogue on the same data (Figure 19; Table 11).

![Figure 19. Networks: paired difference in $`R^2`$ against the truth relative to the free network N0 (blue = better), by DGP, signal and training length.](../outputs/figures/08_nn_delta_heatmap.png){width=100%}

| restriction | partial signs right | `hedge` | `interact`, 24 → 384 months | `wrong` |
|---|---|---|---|---|
| N2 additive + monotone | +0.01 to +0.16 | +0.01 to +0.06 | −0.06 → −0.32 | −0.36 to −0.44 |
| N3 partial monotone | −0.01 to +0.13 | −0.01 to +0.05 | +0.06 → −0.05 | −0.33 to −0.44 |
| N3L Lipschitz monotone | +0.01 to +0.17 | −0.01 to +0.06 | −0.02 → −0.11 | −0.39 to −0.45 |
| NP paths + join | +0.01 to +0.18 | 0.00 to +0.10 | +0.05 → −0.07 | −0.32 to −0.44 |
| NT theme-directional | −0.04 to +0.08 | −0.01 to +0.04 | −0.01 → −0.01 | −0.36 to −0.46 |
| NS soft penalty | 0.00 to +0.08 | 0.00 to +0.02 | +0.08 → −0.03 | −0.10 to −0.20 |
| NB blend | +0.01 to +0.11 | +0.01 to +0.07 | +0.09 → +0.01 | −0.01 to −0.10 |
| P-cov(N0) | −0.13 to +0.01 | 0.00 | +0.01 → 0.00 | −0.80 to −0.86 |

: Table 11. Paired difference in $`R^2`$ against the truth versus the free network N0, ranges over signal levels and training lengths ("partial signs right" = `additive`, `weak`, `size`; the `interact` column gives means at 24 and 384 months). Source: `outputs/tables/sim_nn_delta_vs_N0.csv`.

Four results stand out. First, the network ladder reproduces the tree ladder. In the
cells where both gains exceed 0.005 in absolute value, the gain of a restricted
network over N0 has the same sign as the gain of the corresponding tree rung over R6
in 32 of 33 cells for partial monotonicity, in all cells for additive monotonicity
(36), the blends (32) and the marginal projections (13), and in 23 of 29 for the
theme-directional pair. The cell-level gains are correlated 0.90–0.94 across the two
ladders. The bias–variance crossover of Section 6 is therefore a property of the
restrictions, not of boosted trees: N3 gains when the partial signs are right and in
the small `interact` samples, and loses with 384 months under `interact`. Second, the
theme-directional network is again the robust hard restriction (−0.03 to +0.02
under `interact`), and the blend NB is again the best insurance: it gains wherever a
sign restriction gains and loses at most 0.10 when the theory is wrong. Third, the
marginal projection of the network forecast behaves exactly like that of the tree
forecast: nothing changes when the published sorts are right; it costs 0.10–0.13
(`size`) and 0.80–0.86 (`wrong`) when they are not; and its restriction test is
negative in every replication of those two DGPs. Fourth, a soft restriction is not a
substitute for a hard one: along a typical restricted characteristic the free
network's forecast falls somewhere for 33% of audited stocks, and the penalty NS
lowers this only to 21%, while the hard networks are monotone up to float rounding.

On these smooth simulated truths the networks beat their tree analogues on average
(by 0.05 to 0.30 in $`R^2`$ on average over cells, depending on the pair; 0.09 for
N3 against R5), most in small samples, while in a few cells the tree is better by at
most 0.02, and the free network is at best level with ridge regression except under
`interact`. This reflects the simulation's
nearly additive, smooth truths and should not be read as evidence about real data.


## 9.3 JKP factors

The factor study of Section 7 is repeated with the networks: same panel, signals,
signs, expanding window and annual refits, three seeds per network (Figure 20).

![Figure 20. Pooled out-of-sample $`R^2`$ against each factor's historical average, 1975–2024: networks (orange) against the trees and linear models of Section 7 (blue).](../outputs/figures/09_factor_nn_r2.png){width=80%}

Unrestricted networks are unstable, like pooled OLS: the free network has $`R^2`$
2.1% in 1975–1999 and −4.0% in 2000–2024 (OLS: 2.6% and −5.6%), and it loses to the
historical average over the full sample (−2.1%). CT2 rescues every network. Over the
full sample every network with CT2 does at least as well as the best tree with CT2
(XGBoost, 0.52%), and the monotone network with CT2 reaches the highest $`R^2`$ of all
models (1.13%, Clark–West $`t`$ = 3.9, positive for 79% of the factors, against 0.42%
for CT's own per-factor regressions); the ranking is not uniform across sub-periods. After publication, when the signs
were knowable, the CT2 gain is individually significant for three of the five networks
(Diebold–Mariano $`t`$ between −2.7 and −3.4), which is not the case for any tree or
linear model. The restriction test is negative in 1975–1999 for every network ($`t`$ between −1.1
and −1.4), when CT2 lowers the accuracy of four of the five networks, positive in
2000–2024, and negative but insignificant after publication. The post-publication gain
therefore comes from shrinking large negative forecasts (the distance term $`D`$), not
from the factors earning positive returns when the networks predicted negative ones. Imposing CT2 inside the training loss is
not better than projecting afterwards: about equal for the free network (0.66% vs
0.62%, never significantly different) and worse for the monotone one (0.76% vs 1.13%,
DM $`t`$ = 1.8), consistent with the dead gradient below the floor. As with trees, a higher $`R^2`$ does not make a better
multi-factor timing portfolio: the timed network portfolios have Sharpe ratios of
0.87–1.21 against 1.59 for the historical-average portfolio.

For equal-weighted factors the networks are already strong forecasters without any
restriction ($`R^2`$ 1.45% against at most 0.53% for the trees). CT2 adds little over
the full sample (1.65%, not significant) but is again significant after publication for
three of the five networks. The partial-monotone restriction does not help (1.34%) and
hurts after publication, and CT2 inside the loss is again worse than the projection.
The pattern is the substitutes logic of Section 7.4: a restriction pays where the
forecast is still noisy.


## 9.4 What changes with networks, and what does not

Three things change with networks. Every restriction can be imposed exactly and
cheaply by construction, interactions included. Mixed convex and concave units are
needed to avoid the convexity trap. And CT2 matters more, because the networks, especially the monotone ones, produce
more negative premium forecasts than the trees (N3: 37% of forecasts, 57% after
publication, against 16–21% for the trees). Two things do not change. First,
which restriction helps depends on whether the truth satisfies it in the sense it
encodes (partial, marginal, directional), so the bias–variance crossover and the cost
of a wrong sort reappear exactly. Second, projections after the model keep their
guarantee and their test whatever the learner. The networks therefore strengthen the
paper's conclusions rather than change them. Their stock-level run on WRDS uses the
same pipeline (`06_wrds_stock_ladder.py run --nn`).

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

# References

- Agarwal, Rishabh, Melnick, Levi, Frosst, Nicholas, Zhang, Xuezhou, Lengerich, Ben, Caruana, Rich, and Hinton, Geoffrey E. (2021). Neural Additive Models: Interpretable Machine Learning with Neural Nets. In *Advances in Neural Information Processing Systems 34*, pp. 4699–4711.
- Aït-Sahalia, Yacine and Duarte, Jefferson (2003). Nonparametric Option Pricing under Shape Restrictions. *Journal of Econometrics* 116, 9–47.
- Amos, Brandon, Xu, Lei, and Kolter, J. Zico (2017). Input Convex Neural Networks. In *Proceedings of the 34th International Conference on Machine Learning, PMLR 70*, pp. 146–155.
- Anil, Cem, Lucas, James, and Grosse, Roger (2019). Sorting Out Lipschitz Function Approximation. In *Proceedings of the 36th International Conference on Machine Learning, PMLR 97*, pp. 291–301.
- Auguste, Charles, Malory, Sean, and Smirnov, Ivan (2020). A Better Method to Enforce Monotonic Constraints in Regression and Classification Trees. arXiv:2011.00986.
- Avramov, Doron, Cheng, Si, and Metzker, Lior (2023). Machine Learning vs. Economic Restrictions: Evidence from Stock Return Predictability. *Management Science* 69(5), 2587–2619.
- Bakaev, Egor, Brunck, Florestan, Hertrich, Christoph, Reichman, Daniel, and Yehudayoff, Amir (2025). On the Depth of Monotone ReLU Neural Networks and ICNNs. arXiv:2505.06169.
- Bauschke, Heinz H. and Combettes, Patrick L. (2017). *Convex Analysis and Monotone Operator Theory in Hilbert Spaces*, 2nd ed. Springer.
- Bianchi, Daniele, Büchner, Matthias, and Tamoni, Andrea (2021). Bond Risk Premiums with Machine Learning. *Review of Financial Studies* 34(2), 1046–1089. †
- Boyle, James P. and Dykstra, Richard L. (1986). A Method for Finding Projections onto the Intersection of Convex Sets in Hilbert Spaces. In *Advances in Order Restricted Statistical Inference*, pp. 28–47.
- Campbell, John Y. and Thompson, Samuel B. (2008). Predicting Excess Stock Returns Out of Sample: Can Anything Beat the Historical Average?. *Review of Financial Studies* 21(4), 1509–1531.
- Chang, Chun-Hao, Caruana, Rich, and Goldenberg, Anna (2022). NODE-GAM: Neural Generalized Additive Model for Interpretable Deep Learning. In *International Conference on Learning Representations (ICLR)*.
- Chatterjee, Sabyasachi, Guntuboyina, Adityanand, and Sen, Bodhisattva (2015). On Risk Bounds in Isotonic and Other Shape Restricted Regression Problems. *Annals of Statistics* 43(4), 1774–1800.
- Chen, Tianqi and Guestrin, Carlos (2016). XGBoost: A Scalable Tree Boosting System. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, pp. 785–794.
- Chen, Xi, Chernozhukov, Victor, Fernández-Val, Iván, Kostyshak, Scott, and Luo, Ye (2021). Shape-Enforcing Operators for Generic Point and Interval Estimators of Functions. *Journal of Machine Learning Research* 22(220), 1–42.
- Chen, Dangxing and Ye, Weicheng (2022). Monotonic Neural Additive Models: Pursuing Regulated Machine Learning Models for Credit Scoring. In *Proceedings of the Third ACM International Conference on AI in Finance (ICAIF)*, pp. 70–78.
- Chen, Dangxing and Ye, Weicheng (2023). How to Address Monotonicity for Model Risk Management?. In *Proceedings of the 40th International Conference on Machine Learning, PMLR 202*, pp. 5282–5295.
- Chen, Luyang, Pelger, Markus, and Zhu, Jason (2024). Deep Learning in Asset Pricing. *Management Science* 70(2), 714–750.
- Chernozhukov, Victor, Fernández-Val, Iván, and Galichon, Alfred (2009). Improving Point and Interval Estimators of Monotone Functions by Rearrangement. *Biometrika* 96(3), 559–575. †
- Chetverikov, Denis, Santos, Andres, and Shaikh, Azeem M. (2018). The Econometrics of Shape Restrictions. *Annual Review of Economics* 10, 31–63.
- Clark, Todd E. and West, Kenneth D. (2007). Approximately Normal Tests for Equal Predictive Accuracy in Nested Models. *Journal of Econometrics* 138(1), 291–311.
- Daniel, Kent and Moskowitz, Tobias J. (2016). Momentum Crashes. *Journal of Financial Economics* 122(2), 221–247.
- Daniels, Hennie and Velikova, Marina (2010). Monotone and Partially Monotone Neural Networks. *IEEE Transactions on Neural Networks* 21(6), 906–917.
- DeMiguel, Victor, Garlappi, Lorenzo, and Uppal, Raman (2009). Optimal Versus Naive Diversification: How Inefficient Is the 1/N Portfolio Strategy?. *Review of Financial Studies* 22(5), 1915–1953.
- Diebold, Francis X. and Mariano, Roberto S. (1995). Comparing Predictive Accuracy. *Journal of Business \& Economic Statistics* 13(3), 253–263.
- Dugas, Charles, Bengio, Yoshua, Bélisle, François, Nadeau, Claude, and Garcia, René (2009). Incorporating Functional Knowledge in Neural Networks. *Journal of Machine Learning Research* 10, 1239–1262.
- Ehsani, Sina and Linnainmaa, Juhani T. (2022). Factor Momentum and the Momentum Factor. *Journal of Finance* 77(3), 1877–1919.
- Enouen, James and Liu, Yan (2022). Sparse Interaction Additive Networks via Feature Interaction Detection and Sparse Selection. In *Advances in Neural Information Processing Systems 35*, pp. 13908–13920.
- Fama, Eugene F. (1976). *Foundations of Finance* Basic Books.
- Fang, Zheng and Seo, Juwon (2021). A Projection Framework for Testing Shape Restrictions That Form Convex Cones. *Econometrica* 89(5), 2439–2458.
- Farrell, Max H., Liang, Tengyuan, and Misra, Sanjog (2021). Deep Neural Networks for Estimation and Inference. *Econometrica* 89(1), 181–213.
- Feng, Guanhao, He, Jingyu, Polson, Nicholas G., and Xu, Jianeng (2024). Deep Learning in Characteristics-Sorted Factor Models. *Journal of Financial and Quantitative Analysis* 59(7), 3001–3036.
- Freyberger, Joachim, Neuhierl, Andreas, and Weber, Michael (2020). Dissecting Characteristics Nonparametrically. *Review of Financial Studies* 33(5), 2326–2377.
- Friedman, Jerome H. (2001). Greedy Function Approximation: A Gradient Boosting Machine. *Annals of Statistics* 29(5), 1189–1232.
- Garcia, René and Gençay, Ramazan (2000). Pricing and Hedging Derivative Securities with Neural Networks and a Homogeneity Hint. *Journal of Econometrics* 94(1--2), 93–115.
- Geertsema, Paul (2026). (LightGBM on the JKP common-task data; title to verify).  to verify: specification as implemented in the project notebook. †
- Goldstein, Alex, Kapelner, Adam, Bleich, Justin, and Pitkin, Emil (2015). Peeking Inside the Black Box: Visualizing Statistical Learning with Plots of Individual Conditional Expectation. *Journal of Computational and Graphical Statistics* 24(1), 44–65.
- Goyal, Amit, Welch, Ivo, and Zafirov, Athanasse (2024). A Comprehensive 2022 Look at the Empirical Performance of Equity Premium Prediction. *Review of Financial Studies* 37(11), 3490–3557.
- Grinold, Richard C. (1989). The Fundamental Law of Active Management. *Journal of Portfolio Management* 15(3), 30–37.
- Gu, Shihao, Kelly, Bryan, and Xiu, Dacheng (2020). Empirical Asset Pricing via Machine Learning. *Review of Financial Studies* 33(5), 2223–2273.
- Gu, Shihao, Kelly, Bryan, and Xiu, Dacheng (2021). Autoencoder Asset Pricing Models. *Journal of Econometrics* 222(1), 429–450.
- Guntuboyina, Adityanand and Sen, Bodhisattva (2018). Nonparametric Shape-Restricted Regression. *Statistical Science* 33(4), 568–594.
- Gupta, Maya, Cotter, Andrew, Pfeifer, Jan, Voevodski, Konstantin, Canini, Kevin, Mangylov, Alexander, Moczydlowski, Wojciech, and van Esbroeck, Alexander (2016). Monotonic Calibrated Interpolated Look-Up Tables. *Journal of Machine Learning Research* 17(109), 1–47.
- Gupta, Tarun and Kelly, Bryan (2019). Factor Momentum Everywhere. *Journal of Portfolio Management* 45(3), 13–36.
- Gupta, Akhil, Shukla, Naman, Marla, Lavanya, Kolbeinsson, Arinbjörn, and Yellepeddi, Kartik (2019). How to Incorporate Monotonicity in Deep Networks While Preserving Flexibility?. arXiv:1909.10662 (NeurIPS 2019 Workshop on Machine Learning with Guarantees).
- Haddad, Valentin, Kozak, Serhiy, and Santosh, Shrihari (2020). Factor Timing. *Review of Financial Studies* 33(5), 1980–2018.
- Han, Qiyang, Wang, Tengyao, Chatterjee, Sabyasachi, and Samworth, Richard J. (2019). Isotonic Regression in General Dimensions. *Annals of Statistics* 47(5), 2440–2471.
- Harvey, Campbell R., Liu, Yan, and Zhu, Heqing (2016). ... and the Cross-Section of Expected Returns. *Review of Financial Studies* 29(1), 5–68.
- Hellum, Oliver, Jensen, Theis Ingerslev, Kelly, Bryan, and Pedersen, Lasse Heje (2025). The Power of the Common Task Framework.  SSRN working paper 5242901.
- Hillebrand, Eric, Lee, Tae-Hwy, and Medeiros, Marcelo C. (2014). Bagging Constrained Equity Premium Predictors. University of California, Riverside, Department of Economics CREATES RP 2012-41; publication outlet to verify. †
- Hoedt, Pieter-Jan and Klambauer, Günter (2023). Principled Weight Initialisation for Input-Convex Neural Networks. In *Advances in Neural Information Processing Systems 36*.
- Igel, Christian (2024). Smooth Min-Max Monotonic Networks. In *Proceedings of the 41st International Conference on Machine Learning, PMLR 235*, pp. 20908–20923.
- Jagannathan, Ravi and Ma, Tongshu (2003). Risk Reduction in Large Portfolios: Why Imposing the Wrong Constraints Helps. *Journal of Finance* 58(4), 1651–1683.
- Jensen, Theis Ingerslev, Kelly, Bryan, and Pedersen, Lasse Heje (2023). Is There a Replication Crisis in Finance?. *Journal of Finance* 78(5), 2465–2518.
- Ke, Guolin, Meng, Qi, Finley, Thomas, Wang, Taifeng, Chen, Wei, Ma, Weidong, Ye, Qiwei, and Liu, Tie-Yan (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. In *Advances in Neural Information Processing Systems 30*.
- Kelly, Bryan, Malamud, Semyon, and Zhou, Kangying (2024). The Virtue of Complexity in Return Prediction. *Journal of Finance* 79(1), 459–503.
- Kim, Hyunho and Lee, Jong-Seok (2024). Scalable Monotonic Neural Networks. In *International Conference on Learning Representations (ICLR)*.
- Kozak, Serhiy, Nagel, Stefan, and Santosh, Shrihari (2020). Shrinking the Cross-Section. *Journal of Financial Economics* 135(2), 271–292.
- Ledoit, Olivier and Wolf, Michael (2004). A Well-Conditioned Estimator for Large-Dimensional Covariance Matrices. *Journal of Multivariate Analysis* 88(2), 365–411.
- Ledoit, Olivier and Wolf, Michael (2008). Robust Performance Hypothesis Testing with the Sharpe Ratio. *Journal of Empirical Finance* 15(5), 850–859.
- Lee, Tae-Hwy, Tu, Yundong, and Ullah, Aman (2014). Nonparametric and Semiparametric Regressions Subject to Monotonicity Constraints: Estimation and Forecasting. *Journal of Econometrics* 182(1), 196–210.
- Li, Jiahan and Tsiakas, Ilias (2017). Equity Premium Prediction: The Role of Economic and Statistical Constraints. *Journal of Financial Markets* 36, 56–75.
- Li, Kai, Li, Yingying, Lyu, Changlei, and Yu, Jialin (2025). How to Dominate the Historical Average. *Review of Financial Studies* 38(10), 3086–3116.
- Liu, Xingchao, Han, Xing, Zhang, Na, and Liu, Qiang (2020). Certified Monotonic Neural Networks. In *Advances in Neural Information Processing Systems 33*, pp. 15427–15438.
- Lou, Yin, Caruana, Rich, Gehrke, Johannes, and Hooker, Giles (2013). Accurate Intelligible Models with Pairwise Interactions. In *Proceedings of the 19th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*.
- Mammen, Enno (1991). Estimating a Smooth Monotone Regression Function. *Annals of Statistics* 19(2), 724–740. †
- Mammen, Enno and Yu, Kyusang (2007). Additive Isotone Regression. In *Asymptotics: Particles, Processes and Inverse Problems, IMS Lecture Notes--Monograph Series 55*, pp. 179–195.
- McLean, R. David and Pontiff, Jeffrey (2016). Does Academic Research Destroy Stock Return Predictability?. *Journal of Finance* 71(1), 5–32.
- Mikulincer, Dan and Reichman, Daniel (2022). Size and Depth of Monotone Neural Networks: Interpolation and Approximation. In *Advances in Neural Information Processing Systems 35*.
- Milani Fard, Mahdi, Canini, Kevin, Cotter, Andrew, Pfeifer, Jan, and Gupta, Maya (2016). Fast and Flexible Monotonic Functions with Ensembles of Lattices. In *Advances in Neural Information Processing Systems 29*, pp. 2919–2927.
- Monteiro, João, Ahmed, Mohamed Osama, Hajimirsadeghi, Hossein, and Mori, Greg (2022). Monotonicity Regularization: Improved Penalties and Novel Applications to Disentangled Representation Learning and Robust Classification. In *Proceedings of the 38th Conference on Uncertainty in Artificial Intelligence, PMLR 180*, pp. 1381–1391.
- Moreira, Alan and Muir, Tyler (2017). Volatility-Managed Portfolios. *Journal of Finance* 72(4), 1611–1644.
- Nagel, Stefan (2025). Seemingly Virtuous Complexity in Return Prediction. NBER Working Paper 34104.
- Newey, Whitney K. and West, Kenneth D. (1987). A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix. *Econometrica* 55(3), 703–708.
- Nolte, Niklas, Kitouni, Ouail, and Williams, Mike (2023). Expressive Monotonic Neural Networks. In *International Conference on Learning Representations (ICLR)*.
- Pettenuzzo, Davide, Timmermann, Allan, and Valkanov, Rossen (2014). Forecasting Stock Returns under Economic Constraints. *Journal of Financial Economics* 114(3), 517–553.
- Radenovic, Filip, Dubey, Abhimanyu, and Mahajan, Dhruv (2022). Neural Basis Models for Interpretability. In *Advances in Neural Information Processing Systems 35*, pp. 8414–8426.
- Rapach, David E., Strauss, Jack K., and Zhou, Guofu (2010). Out-of-Sample Equity Premium Prediction: Combination Forecasts and Links to the Real Economy. *Review of Financial Studies* 23(2), 821–862.
- Runje, Davor and Shankaranarayana, Sharath M. (2023). Constrained Monotonic Neural Networks. In *Proceedings of the 40th International Conference on Machine Learning, PMLR 202*, pp. 29338–29353.
- Sartor, Davide, Sinigaglia, Alberto, and Susto, Gian Antonio (2025). Advancing Constrained Monotonic Neural Networks: Achieving Universal Approximation Beyond Bounded Activations. In *Proceedings of the 42nd International Conference on Machine Learning (ICML)*.
- Schmidt-Hieber, Johannes (2020). Nonparametric Regression Using Deep Neural Networks with ReLU Activation Function. *Annals of Statistics* 48(4), 1875–1897.
- Sill, Joseph and Abu-Mostafa, Yaser S. (1997). Monotonicity Hints. In *Advances in Neural Information Processing Systems 9*, pp. 634–640.
- Sill, Joseph (1998). Monotonic Networks. In *Advances in Neural Information Processing Systems 10*, pp. 661–667.
- Sivaraman, Aishwarya, Farnadi, Golnoosh, Millstein, Todd, and Van den Broeck, Guy (2020). Counterexample-Guided Learning of Monotonic Neural Networks. In *Advances in Neural Information Processing Systems 33*, pp. 11936–11948.
- Tsang, Michael, Cheng, Dehua, and Liu, Yan (2018). Detecting Statistical Interactions from Neural Network Weights. In *International Conference on Learning Representations (ICLR)*.
- Wehenkel, Antoine and Louppe, Gilles (2019). Unconstrained Monotonic Neural Networks. In *Advances in Neural Information Processing Systems 32*, pp. 1543–1553.
- Welch, Ivo and Goyal, Amit (2008). A Comprehensive Look at the Empirical Performance of Equity Premium Prediction. *Review of Financial Studies* 21(4), 1455–1508.
- Yang, Zebin, Zhang, Aijun, and Sudjianto, Agus (2021). GAMI-Net: An Explainable Neural Network Based on Generalized Additive Models with Structured Interactions. *Pattern Recognition* 120, 108192.
- You, Seungil, Ding, David, Canini, Kevin, Pfeifer, Jan, and Gupta, Maya (2017). Deep Lattice Networks and Partial Monotonic Functions. In *Advances in Neural Information Processing Systems 30*.

† Reference details to be verified before submission.
