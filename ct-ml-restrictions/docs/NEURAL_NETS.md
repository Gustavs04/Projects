# Neural networks and the Campbell–Thompson restrictions

This chapter asks whether the project's restrictions can be imposed inside a neural
network instead of a boosted tree, how this would work, what is provably true, and
what the evidence says. It is an extension: the thesis of the project is unchanged.
CT1 and CT2 are projections onto convex cones. With many predictors there are
several non-equivalent "theory signs" (partial, marginal/sort, theme-directional).
A restriction helps exactly when the truth lies in its cone, and the restriction test
can tell when that is the case. Networks give a second, independent way to impose
the same cones, and a second check that the tree results are not a quirk of
LightGBM or XGBoost.

Code: `src/ctml/models/neural.py` (all networks, the training loop, the
monotonicity audit), `tests/test_neural.py`, and the scripts
`08_nn_simulation.py` (Monte Carlo), `09_nn_factor_timing.py` (JKP factors),
`10_nn_mechanics.py` (pictures) and `06_wrds_stock_ladder.py` (stock level,
`--nn`). Proofs of the general results (Propositions 1–4, Lemma 4) are in
[`THEORY.md`](THEORY.md).

![The network rungs and post-processing](../outputs/figures/10_nn_architectures.png)

---

## 1. The neural ladder

Characteristic $`j`$ with theory sign $`s_j\ne0`$ enters in oriented form
$`z_j=s_j(x_j-\tfrac12)`$ (cross-sectional ranks $`x_j\in[0,1]`$, as in the Monte Carlo and
the stock-level run; in the factor study the signals are standardised and multiplied
by $`s_j`$), so "theory right" always means "$`f`$ non-decreasing in $`z_j`$".
Characteristics with $`s_j=0`$ enter free. Each network has a tree analogue
with the same cone.

| key | network | restriction (cone) | guarantee | tree analogue |
|---|---|---|---|---|
| N0 mlp | feed-forward ReLU net 32-16-8 (Gu, Kelly & Xiu 2020, NN3) | none | – | R6 |
| N1 nam | neural additive model: one sub-network per characteristic, summed (Agarwal et al. 2021) | additivity | by construction | R3 |
| N2 nam-mono | N1 with every restricted path monotone | additive + partial sign | by construction | R4 |
| N3 mono | constrained monotone network (Runje & Shankaranarayana 2023) | partial sign, interactions allowed | by construction | R5 / X5 |
| N3L lip-mono | Lipschitz monotone network (Nolte, Kitouni & Williams 2023) | partial sign plus a slope cap | by construction | R5 |
| NT theme-dir | N3 on theme coordinates: monotone in the theme scores, free in the deviations | theme-directional | by construction | T |
| NP paths+join | monotone 1-D calibrators, then an N3 joiner (deep-lattice idea; You et al. 2017) | partial sign | by construction | "paths first, join later" (Prop. 3) |
| NS soft | N0 plus a penalty on wrong-signed input gradients (Sill & Abu-Mostafa 1997; Gupta et al. 2019) | none (soft) | none | B blend |
| P-cov(N0), P-spr(N0), P-mono(N0) | month-by-month projections of the N0 forecast | marginal / sort signs | exact (projection) | P-cov(R6), ... |
| NB blend | 0.5 N3 + 0.5 N0 (not in the cone: N0 is free) | soft | none | B |
| CT2 | max(f, 0) after training, or inside the loss | non-negative premium | see §5 | CT2 |

---

## 2. Hard restrictions by construction

Write a network as
$`h^1=\sigma_1(W^1_M z_M+W^1_F x_F+b^1)`$,
$`h^{l+1}=\sigma_{l+1}(W^{l+1}h^l+b^{l+1})`$ for $`l=1,\dots,L-1`$, and
$`f=w'h^L+b`$. Here $`M`$ is the set of restricted characteristics and $`F`$ the free ones.

**Lemma N1 (monotone by construction).** If every activation is non-decreasing and
$`W^1_M\ge0`$, $`W^{l}\ge0`$ for $`l\ge2`$ and $`w\ge0`$ (elementwise), then $`f`$ is
non-decreasing in every $`z_j`$, $`j\in M`$, for every value of the free inputs
$`x_F`$ and for any $`W^1_F`$.

*Proof.* For fixed $`x_F`$, each coordinate of $`W^1_M z_M+W^1_F x_F+b^1`$ is a
non-negative combination of the $`z_j`$ plus a constant, hence non-decreasing in
$`z_M`$. A non-decreasing function of a non-decreasing function is non-decreasing,
and a non-negative combination of non-decreasing functions is non-decreasing.
Induction over the layers gives the claim. $`\square`$

The free inputs may interact with the restricted ones through the first layer, which
is what makes the restriction *partial*: $`f(z,x_F)`$ is monotone in $`z`$ for each
$`x_F`$, while the slope may depend on $`x_F`$. In the code the non-negative weights
are $`|W|`$ (`SignedLinear`). Averages of networks that are each in the cone (seed
ensembles of one hard rung, or blends of two hard rungs) and $`\max(f,0)`$ stay in the
cone, because the cone of monotone functions is convex and closed under a pointwise
maximum with a constant. The blend NB = 0.5 N3 + 0.5 N0 is *not* in the cone, because N0
is free; it is a soft restriction (§3).

**Lemma N2 (the convexity trap).** If, in addition, every activation is *convex*
(ReLU), then $`f`$ is convex in all its inputs. With non-negative weights and ReLU
units, a network can therefore represent only monotone functions that are also
convex.

*Proof.* $`h^1`$ is a convex non-decreasing function of an affine map, hence convex.
Non-negative combinations of convex functions are convex, and a convex
non-decreasing function of a convex function is convex. Induction. $`\square`$

The trap matters for returns: a premium that saturates in the extreme ranks
(concave) or an S-shaped response cannot be fitted. With non-negative weights in the
first layer as well, such networks cannot even approximate the maximum of their inputs
(Bakaev et al. 2025). Runje & Shankaranarayana
(2023) split the units of each layer into three groups: a convex activation
$`\rho`$, its point reflection $`-\rho(-x)`$ (concave) and a saturated version. All
three are non-decreasing, so Lemma N1 still applies, and they prove that the
resulting networks approximate continuous monotone functions. Our N2, N3, NT and NP
use ReLU, $`-\mathrm{ReLU}(-x)`$ and hard-tanh. The unit test
`test_relu_nonnegative_net_is_convex` checks Lemma N2 numerically.
`test_mixed_activation_net_can_be_concave_somewhere` checks that the mixed
network escapes it.

![Convexity trap](../outputs/figures/10_nn_activation_mechanics.png)

**Figure.** 20,000 noisy observations (the truth explains 20% of the variance) of a
concave and of an S-shaped monotone truth. The network with only ReLU units and
non-negative weights (red) can only bend upwards and ends up nearly linear (RMSE
against the truth 0.52 and 0.26). The mixed-unit N3 (blue) fits both (0.05 and
0.04), as does the free N0 (0.12 and 0.05). Source: `outputs/tables/nn_toy_activation.csv`.

**Lemma N3 (the Lipschitz construction).** Let $`g`$ be a network with MaxMin
activations (sort the units in pairs; Anil, Lucas & Grosse 2019). Rescale each
weight matrix in every forward pass so that the first layer has
$`\max_{ij}|W^1_{ij}|\le c`$, every hidden layer has
$`\max_i\sum_k|W^l_{ik}|\le c`$ and the output layer has $`\sum_k|w_k|\le c`$, with
$`c^{L+1}=\lambda`$. Then

```math
|g(x)-g(y)|\le\lambda\lVert x-y\rVert_1 ,\qquad\text{so}\qquad
f(x)=g(x)+\lambda\sum_{j\in M}z_j
\ \text{ has }\ \frac{\partial f}{\partial z_j}=\frac{\partial g}{\partial z_j}+\lambda\ \ge\ 0 .
```

*Proof.* The three bounds are the operator norms $`\ell_1\to\ell_\infty`$,
$`\ell_\infty\to\ell_\infty`$ and $`\ell_\infty\to\mathbb R`$:
$`\lVert W^1v\rVert_\infty\le\max_{ij}|W^1_{ij}|\,\lVert v\rVert_1`$,
$`\lVert W v\rVert_\infty\le\max_i\sum_k|W_{ik}|\,\lVert v\rVert_\infty`$ and
$`|w'v|\le\lVert w\rVert_1\lVert v\rVert_\infty`$. Biases cancel in differences.
MaxMin is 1-Lipschitz in $`\ell_\infty`$, because
$`|\max(a,b)-\max(a',b')|\le\max(|a-a'|,|b-b'|)`$ and likewise for the minimum.
Chaining the bounds gives the Lipschitz constant $`c^{L+1}=\lambda`$ with respect to
$`\lVert\cdot\rVert_1`$, i.e. $`|\partial g/\partial x_k|\le\lambda`$ for every $`k`$.
$`\square`$

This is the construction of Nolte et al. (2023). It gives an ordering
guarantee and a slope bound at the same time: in each restricted coordinate the
slope of $`f`$ lies in $`[0,2\lambda]`$, and in each free coordinate in
$`[-\lambda,\lambda]`$. The bound $`\lambda`$ is therefore a second regulariser, and it
is chosen on the validation months (the grid is in the code). Its weakness showed up
in the first runs: before training $`f`$ equals the large linear prior
$`\lambda\sum_j z_j`$, which $`g`$ must learn to cancel. With a badly chosen
$`\lambda`$ the ranking is right but the scale is wrong (EXPERIMENT_LOG §9).
`test_lipschitz_bound` checks $`|\partial g/\partial x_k|\le\lambda`$ numerically.

**What each class can represent.** Every hard network lies in the cone it
restricts to (Lemmas N1, N3). In the other direction:

* *Additive monotone paths (N2).* A non-negative combination of bounded increasing
  units approximates any continuous increasing function of one variable (approximate
  it by a non-negative staircase and each step by a steep unit). So N2's closure is
  the additive isotone class $`\{c+\sum_j\varphi_j(z_j)\}`$. This class is strictly
  smaller than the partial-monotone cone: $`\min(z_1,z_2)`$ is monotone but not
  additive. In additive isotone regression each component is estimated, to first
  order, as well as if the other components were known (Mammen & Yu 2007). This is
  why the additive restriction is the strongest regulariser, and also the most
  biased when interactions matter (R4 and N2 in the Monte Carlo).
* *Partial monotone networks (N3, NP).* Min–max networks with non-negative weights
  approximate continuous monotone functions (Sill 1998), and their partially monotone
  version, with free weights on the unrestricted inputs, extends this to partial
  monotonicity (Daniels & Velikova 2010). Mixed-unit networks like N3 approximate
  continuous monotone functions (Runje & Shankaranarayana 2023); whether their theorem
  also covers *partial* monotonicity we could not verify. Sartor, Sinigaglia & Susto
  (2025) show more generally that non-negative weights with activations saturating on
  alternating sides are universal, and Mikulincer & Reichman (2022) that depth 4
  suffices for threshold units, at a possibly large cost in size. Monotone calibrators
  followed by a monotone joiner (NP; You et al. 2017) stay in the cone (Proposition 3,
  first part); since a monotone calibrator can approximate the identity on a compact
  set, NP can represent at least what its joiner can. The paths add cheap
  one-dimensional flexibility, not new functions beyond the joiner's closure.
* *Theme-directional (NT).* Lemma 4 makes "monotone in the theme score $`u_g`$ with
  the deviations $`e_j=z_j-u_g`$ held fixed" the same as "non-decreasing along the
  theme direction". A partially monotone universal approximator on $`(u,e)`$ is
  therefore dense in $`C_{\text{dir}}`$ (for NT this needs N3 to be universal for
  *partially* monotone functions, which we could not verify; a partially monotone
  min–max network would do). One pitfall: the free path must see only
  the deviations, which are unchanged when the whole theme moves. If it also sees
  the raw $`z_j`$, shifting the theme moves the free path and the guarantee is lost.
* *Lipschitz monotone (N3L).* Its class is the monotone functions with the slope
  bounds above. It is universal within that class to the extent that norm-constrained
  GroupSort networks are universal for Lipschitz functions (Anil et al. 2019; Nolte
  et al. 2023).

None of this changes the complexity argument of THEORY §7. A partial-sign
restriction on many interacting characteristics restricts little at the data
points (comparable pairs vanish as $`p`$ grows), whichever learner imposes it. The
multivariate isotonic rate is $`n^{-1/d}`$ (Han et al. 2019). Monotonicity helps
statistically only together with low effective dimension: additivity, a few theme
indices, or a compositional structure.

---

## 3. Soft restrictions and certification

A penalty on wrong-signed slopes,

```math
\mathcal L(f)=\frac1n\sum_i\big(y_i-f(x_i)\big)^2
+\kappa\,\frac1{n\,|M|}\sum_i\sum_{j\in M}\max\Big(0,-\frac{\partial f}{\partial z_j}(x_i)\Big)^2 ,
```

(averaged over the restricted inputs, so $`\kappa`$ is a per-input weight; $`\kappa=10`$ in
all runs, with the target standardised),

is the "monotonicity hint" of Sill & Abu-Mostafa (1997) and the point-wise penalty of
Gupta et al. (2019). It keeps the free network's flexibility and shrinks violations.
It gives no guarantee, however, and none at all away from the points where it is
evaluated. In the Monte Carlo (§7.2), NS cuts the share of audited stocks whose
forecast falls somewhere along a typical restricted characteristic from 33% (N0) to
21%, and the largest wrong-way step from 24% to 4% of the prediction s.d. It never
removes violations. A soft model can be *certified* after training: by mixed-integer programming
for ReLU networks (Liu et al. 2020), or made monotone at prediction time by
counterexample-guided envelopes (Sivaraman et al. 2020). Both are expensive in 150
dimensions. The project's audit `audit_monotone_nn` is cheaper but weaker: a sampled
grid check that moves each restricted input over a grid for a sample of rows and
inspects input gradients there. It can find violations but cannot certify their
absence. For the hard rungs the guarantee comes from Lemmas N1 and N3; NS has none.

The NS penalty is a soft *partial* restriction. The project's other soft
restriction, the blend NB = 0.5 N3 + 0.5 N0 (B for trees), is *not* the partial
projection of THEORY §3's remark, because N3 is a separately trained network, not the
projection of N0. Its insurance property comes from the convexity of the squared
error instead: for any two forecasts,
$`\lVert\tfrac12(a+b)-m\rVert^2\le\tfrac12\lVert a-m\rVert^2+\tfrac12\lVert b-m\rVert^2`$,
so NB loses at most half of what N3 loses against N0, and gains at least half of what
N3 gains. A true partial projection would be $`(1-\alpha)\,\mathrm{N0}+\alpha\,P_C(\mathrm{N0})`$.

---

## 4. Post-processing is model-agnostic

Proposition 1 holds for *any* forecast $`f`$. It needs a closed convex cone $`C`$ that
contains the truth, and nothing about how $`f`$ was produced. Every projection of the
project therefore applies unchanged to a network forecast, with the same guarantee
and the same restriction test (Corollary 2):

* P-cov(N0) and P-spr(N0): NNLS projections of each month's N0 forecasts onto the
  marginal-sign and factor-premium cones (CT1 = CT2 in the cross section,
  Proposition 2);
* P-mono(N0): the monotone-sort cone (Dykstra);
* CT2 on a time-series or factor-premium forecast, $`\max(f,0)`$, which is the
  "range" shape-enforcing operator of Chen, Chernozhukov & Fernández-Val (2021).

This is the cheapest guaranteed way to add an economic restriction to a network, and
the benchmark against which in-training restrictions should be judged. Mammen (1991)
adds a caveat: when the truth's slope is bounded away from zero, projecting a smooth
estimate onto the monotone cone is first-order asymptotically equivalent to the
estimate itself.
The gains are finite-sample gains, concentrated where the constraint nearly binds,
which is the pattern of every experiment in this project.

---

## 5. CT2 inside a network: three ways, not equivalent

| version | definition | properties |
|---|---|---|
| post-hoc | train $`g`$ freely, forecast $`\max(g,0)`$ | the Euclidean projection: Prop. 1 applies; uses all gradient information |
| inside the loss | train on $`\max(g,\text{floor})`$, forecast the same | least squares over the restricted class; **not** the projection of the free fit. Where $`g<\text{floor}`$ the gradient is zero, so those observations stop informing $`g`$ (a "dead" region that can persist) |
| softplus output | $`\beta^{-1}\log(1+e^{\beta g})`$ | strictly positive and smooth, universal for positive functions (Dugas et al. 2009), but biased upwards near zero and not a projection |

The project implements the first two (the `floor` argument of `train` and
`NetEnsemble`). Experiment 9 compares them on the JKP factors, where CT2 is the
theory's own restriction because every factor is signed to have a positive premium.
There the floor is $`-\mathrm{HA}/\sigma`$ in the units of the vol-scaled target.

Kelly, Malamud & Zhou (2024) report that high-complexity random-feature timing
strategies behave like long-only strategies that respect CT2 without imposing it.
Nagel (2025) shows that in that regime the forecast is a similarity-weighted average
of recent returns, i.e. volatility-timed momentum. A learned CT2-like behaviour is
therefore not evidence for the theory, and the restriction test of Corollary 2 is
the right diagnostic.

---

## 6. Training in a low signal-to-noise setting

* **Recipe.** GKX (2020) use NN1–NN5 (32; 32-16; …; 32-16-8-4-2), ReLU, an L1 penalty,
  Adam, early stopping, batch normalisation and an average of 10 seeds. NN3 had the
  highest monthly stock-level $`R^2`$ (0.40%). We use the 32-16-8 shape, L1 = 1e-5,
  Adam with learning rate 1e-3, and early stopping on the last 20% of training months
  (the same split as the trees in the Monte Carlo and the factor study; in the WRDS
  `fast`/`full` modes the trees use the whole window, see §7.4). Each rung averages over seeds: 2 in the Monte Carlo
  (1 at 384 months), 3 in the factor run and 3 by default for WRDS.
* **No normalisation layers.** In batch normalisation a learned negative scale flips a
  path's sign, and training-mode statistics couple the rows. Layer normalisation breaks
  monotonicity even with a positive scale, because it centres and rescales across the
  units of each observation. Either breaks Lemma N1. The inputs are bounded ranks (or,
  in the factor study, standardised signals), so normalisation is not needed.
* **Initialisation of non-negative layers.** With $`|W|`$ weights a network starts
  with a large one-signed output. We scale the initial output weights of N2, N3, NT and
  NP down by a factor of ten, a simple fix in the spirit of Hoedt & Klambauer (2023),
  who derive a principled initialisation for non-centred weights. Without it the first
  run of N2 ranked stocks well (correlation 0.86 with the truth) but at ten times the
  right scale. N3L's similar first-run problem (correlation 0.82) had a different
  cause, the linear prior of Lemma N3, and was fixed by choosing λ on the validation
  months (EXPERIMENT_LOG §9).
* **Steps per epoch.** With 24 training months (19,000 rows) and batches of 4,096,
  an epoch is five optimiser steps. The batch is now the fitting sample divided by 40
  (between 128 and 4,096 rows), so every epoch has at least 40 steps whenever the
  fitting sample has more than 5,120 rows.
* **Other differences from GKX.** One architecture, fixed L1 penalty and learning
  rate (GKX tune both on validation), 1–3 seeds instead of 10, and batches of up to
  4,096 rows instead of 10,000 (10,000 in the WRDS run).
* **Paired comparisons.** At these signal levels seed noise is first-order. Every
  rung sees the same data, splits and seeds, and the Monte Carlo reuses experiment
  3's panels exactly (same seeds), so network and tree rungs are compared on
  identical data.

---

## 7. Evidence

### 7.1 Mechanics (experiment 10)

![Networks on two correlated value measures](../outputs/figures/10_nn_value_pair_surfaces.png)

**Figure.** Two correlated value measures. Both sorts are positive, but holding A fixed a
higher B is worse (the "hedge"). Like the monotone tree, the partially monotone N3
and the additive N2 cannot express the hedge: their colour bands are vertical
(B ignored), $`R^2`$ against the truth 0.970. The theme-directional NT reproduces it
(1.000), as does the free N0 (0.999), because the restriction NT imposes, "raising
both measures together helps", is true here. Source: `outputs/tables/nn_toy_value_pair.csv`.

![Slices](../outputs/figures/10_nn_value_pair_slices.png)

### 7.2 Monte Carlo (experiment 8)

The first three of the tree Monte Carlo's five replications: 108 panels (6 DGPs × 2
signal levels × 3 training lengths × 3 replications) with identical seeds, so every
network is paired with the tree rungs on the same data. Tables: `outputs/tables/sim_nn_*.csv`; script
`08_nn_simulation.py`, figures `08b_nn_simulation_figures.py`.

![Network rungs vs the free network](../outputs/figures/08_nn_delta_heatmap.png)

**Figure.** Paired difference in $`R^2`$ against the true conditional mean, each network
rung minus the free network N0 (blue = better).

1. **The network ladder reproduces the tree ladder.** In the cells where both gains
   exceed 0.005 in absolute value, the gain of a restricted network over N0 has the
   same sign as the gain of the corresponding tree rung over R6 in 32 of 33 cells for
   the partial-monotone pair (N3 vs R5), 36 of 36 for the additive-monotone pair (N2 vs
   R4), 32 of 32 for the blends and 13 of 13 for the P-cov projections. The
   theme-directional pair agrees in 23 of 29: NT loses up to 0.035 in a few small-sample
   cells where T gains. The cell-level gains are correlated 0.90–0.94 across the two
   ladders (0.999 for P-cov; `sim_nn_sign_agreement.csv`). The bias–variance pattern is therefore a property of
   the restrictions, not of boosted trees.
2. **Partial monotonicity: gains when right, the same crossover with interactions.**
   Where every partial sign is right (`additive`, `weak`, `size`), N3 gains up to
   +0.13 in $`R^2`$ (mean +0.03), most with 24 months. Under `interact` it gains
   +0.05/+0.07 with 24 months and loses 0.04/0.06 with 384. The additive N2 cannot
   represent the interaction and loses 0.30–0.33 with 384 months, like R4. When the
   theory is wrong all hard restrictions lose 0.32–0.46.
3. **The theme-directional network is again the robust hard restriction**: −0.03 to
   +0.02 under `interact`, where N3 loses up to 0.06 and N2 up to 0.33 with 384 months. The soft penalty NS
   loses only 0.10–0.20 when the theory is wrong, and the 50/50 blend NB at most 0.10.
   NB gains in every cell where any sign restriction gains, so it is again the best
   insurance.
4. **The marginal projection behaves exactly as for trees.** P-cov(N0) changes nothing
   when the published sorts are right ($`|\Delta R^2|\le0.02`$) and costs 0.10–0.13
   (`size`) and 0.80–0.86 (`wrong`) when they are not. Its restriction test (mean
   $`G-D`$) is negative in every replication of `size` and `wrong` and essentially
   zero elsewhere (`sim_nn_restriction_test_summary.csv`), as Corollary 2 predicts.
5. **Monotonicity audit.** N3 and N3L never take a wrong-way step in the audit; N2
   and NP do so in 3 of 108 replications, by at most $`1.3\times10^{-7}`$ of the
   prediction s.d. (float32 rounding), and every audited input gradient is
   non-negative. Along a typical restricted
   characteristic, the free N0 forecast falls somewhere in 33% of audited rows (up to
   62% under `wrong`), with steps up to 24% of the prediction s.d.; the penalty NS
   reduces this to 21% and 4%. A soft restriction shrinks violations but does not
   remove them.
6. **Networks versus trees.** On these smooth truths the networks beat their tree
   analogues on the same panels on average (N0 − R6 = +0.13, N3 − R5 = +0.09, NT − T =
   +0.10, N2 − R4 = +0.05), mostly in the small samples; a few cells go the other way
   by at most 0.02. The free network is at best level with ridge
   regression (it loses up to 0.13) except under `interact`, where it gains 0.19–0.38. The simulation's truths
   are close to additive and smooth, which favours smooth learners; this says nothing
   about real JKP data, where trees lead the common-task leaderboard.

| restriction | partial signs right (additive, weak, size) | `hedge` | `interact`, 24 → 384 months | `wrong` |
|---|---|---|---|---|
| N2 additive + monotone | +0.01 to +0.16 | +0.01 to +0.06 | −0.06 → −0.32 | −0.36 to −0.44 |
| N3 partial monotone | −0.01 to +0.13 | −0.01 to +0.05 | +0.06 → −0.05 | −0.33 to −0.44 |
| N3L Lipschitz monotone | +0.01 to +0.17 | −0.01 to +0.06 | −0.02 → −0.11 | −0.39 to −0.45 |
| NP paths + join | +0.01 to +0.18 | 0.00 to +0.10 | +0.05 → −0.07 | −0.32 to −0.44 |
| NT theme-directional | −0.04 to +0.08 | −0.01 to +0.04 | −0.01 → −0.01 | −0.36 to −0.46 |
| NS soft penalty | 0.00 to +0.08 | 0.00 to +0.02 | +0.08 → −0.03 | −0.10 to −0.20 |
| NB blend (0.5 N3 + 0.5 N0) | +0.01 to +0.11 | +0.01 to +0.07 | +0.09 → +0.01 | −0.01 to −0.10 |
| P-cov(N0) projection | −0.13 to +0.01 | 0.00 | +0.01 → 0.00 | −0.80 to −0.86 |

**Table.** Paired difference in $`R^2`$ against the truth versus the free network N0.
Ranges over signal levels and training lengths (the `interact` column gives the mean
at 24 and at 384 months). Source: `outputs/tables/sim_nn_delta_vs_N0.csv`.

![Networks vs trees](../outputs/figures/08_nn_vs_tree_heatmap.png)

**Figure.** Each network minus its tree analogue on the same panels (blue = network better).


### 7.3 JKP factors (experiment 9)

The design is experiment 4's. Each of the 153 capped value-weighted JKP factors is
forecast one month ahead from ten signals (own 1- and 12-month returns, theme return,
post-publication and post-sample dummies, volatility, market state, historical
average). The forecasts are pooled across factors, the target is the vol-scaled
deviation from the historical average (HA), and the model is refitted every January
1975–2024 on an expanding window. Signs: own and theme returns +, publication dummies
−. Each network averages three seeds. CT2 is applied after training ("+ct2") or inside
the loss ("ct2loss", with floor $`-\mathrm{HA}/\sigma`$ in target units).
Tables: `outputs/tables/factor_nn_*.csv`; script `09_nn_factor_timing.py`.

![Networks on the JKP factors](../outputs/figures/09_factor_nn_r2.png)

| model | 1975–2024 | 1975–1999 | 2000–2024 | post-publication |
|---|---|---|---|---|
| TS-CT, CT1 + CT2 (per factor, combined) | 0.42 | 0.62 | 0.32 | 0.54 |
| pooled OLS (no restriction) | −2.98 | 2.59 | −5.56 | −2.19 |
| pooled OLS + CT2 | 0.29 | 1.42 | −0.23 | 0.50 |
| XGBoost free + CT2 (best tree with CT2) | 0.52 | 0.65 | 0.46 | 0.32 |
| LightGBM free + CT2 | −0.22 | 0.34 | −0.49 | −0.42 |
| LightGBM monotone + CT2 | 0.06 | 0.77 | −0.27 | −0.29 |
| N0 free network | −2.07 | 2.09 | −3.99 | −0.59 |
| N0 + CT2 (after training) | 0.62 | 1.39 | 0.26 | 0.94 |
| N0, CT2 inside the loss | 0.66 | 1.41 | 0.31 | 0.95 |
| N3 monotone network | −0.11 | 1.97 | −1.07 | −1.01 |
| N3 + CT2 (after training) | **1.13** | 1.51 | 0.96 | 0.78 |
| N3, CT2 inside the loss | 0.76 | 1.25 | 0.54 | 0.40 |
| N2 additive monotone + CT2 | 0.52 | 1.43 | 0.10 | 0.50 |
| N3L Lipschitz monotone + CT2 | 0.84 | 1.53 | 0.52 | 0.60 |
| NS soft penalty + CT2 | 0.75 | 1.41 | 0.44 | 0.86 |

**Table.** Pooled out-of-sample $`R^2`$ (%) against each factor's historical average.
Source: `outputs/tables/factor_nn_forecasts.csv` (tree and linear rows from experiment 4).

* **Unrestricted networks are unstable, like pooled OLS.** The free network has
  $`R^2`$ 2.09% in 1975–1999 and −3.99% in 2000–2024 (pooled OLS: 2.59% and −5.56%).
  Over the full sample it loses to the historical average (−2.07%; OLS −2.98%).
* **CT2 rescues them.** Over the full sample, CT2 after training lifts every network
  to at least the best tree with CT2 (XGBoost, 0.52%; the additive monotone network
  ties it at 0.52%). The monotone network with CT2 has the highest $`R^2`$ of all models
  (1.13%, Clark–West $`t`$ = 3.9, positive for 79% of factors). The ranking is not
  uniform across sub-periods: in 2000–2024 XGBoost + CT2 (0.46%) beats three of the five
  networks with CT2. After publication, when the signs were knowable, the CT2 gain is
  significant for three of the five networks (Diebold–Mariano $`t`$ = −2.7, −3.2 and
  −3.4 for N3, N3L and NS). For the trees and linear models no CT2 gain is
  significant on its own ($`|t|\le1.6`$).
* **What the CT2 restriction test says.** Its statistic is negative in 1975–1999 for
  every network ($`t`$ between −1.1 and −1.4), the period in which CT2 lowers the
  accuracy of four of the five networks (NS gains 0.08 points), and positive in
  2000–2024. After publication it is negative for every network ($`t`$ between −0.2 and
  −1.0), although CT2 gains most there. The post-publication gain therefore comes from
  the distance term $`D`$, shrinking large negative forecasts toward zero, not from the
  factors earning positive returns when the networks predicted negative ones. The three
  networks with significant post-publication CT2 gains are also the ones that do worst
  without CT2 in that sample.
* **CT2 inside the loss is not better than the projection.** For the free network the
  two are about equal (0.66% vs 0.62%; the in-loss version is marginally better in
  every sample, never significantly). For the monotone network the in-loss version is
  worse (0.76% vs 1.13%; DM $`t`$ = 1.8 over the full sample, 2.1 in 1975–1999 and 1.9
  after publication). This is consistent with the dead-gradient effect of §5:
  observations whose forecast sits at the floor stop informing the network.
* **Partial monotonicity helps the network on average but not after publication.** N3
  versus N0: DM $`t`$ = −1.2 over the full sample, +2.2 after publication.
* **Timed portfolios still trail the historical-average portfolio**, as for the trees:
  Sharpe ratios 0.87 (N0), 1.17 (N0 + CT2) and 1.21 (N0, CT2 in the loss) against 1.59
  for the HA-weighted portfolio. A better $`R^2`$ does not by itself make a better
  multi-factor timing portfolio (THEORY §8).

**Robustness: equal-weighted factors** (`--weighting ew`; tables `factor_nn_*_ew.csv`,
figure `09_factor_nn_r2_ew.png`). Equal-weighted factor premia are more predictable,
and here the networks are strong forecasters even unrestricted: the free network has
$`R^2`$ 1.45% (Clark–West $`t`$ = 3.2), against at most 0.53% for the trees and 0.80% for
CT's per-factor regressions. CT2 after training adds little over the full sample (N0
1.65%, N3 1.65%, NS 1.55%; DM $`t`$ between −0.3 and −0.8, not significant). After
publication its gain is again significant for N3, N3L and NS (DM $`t`$ = −2.4, −2.8 and
−2.6). The partial-monotone restriction does not help the network (N3 1.34% vs N0
1.45%) and hurts it after publication (DM $`t`$ = +3.1). CT2 inside the loss is again
worse than the projection (N3: 1.03% vs 1.65%, DM $`t`$ = 2.2). The CT2 restriction test
is negative but insignificant over the full sample ($`t`$ between −1.1 and −0.3), and
reaches −2.1 for the additive network in 1975–1999. As for the trees, restrictions act
as substitutes: they pay where the forecast is still noisy and add little to an already
good one. Timed portfolios again trail the HA portfolio (Sharpe ratios 1.9–2.2 against
2.86).

![Networks on equal-weighted factors](../outputs/figures/09_factor_nn_r2_ew.png)



### 7.4 Stock level (WRDS)

`06_wrds_stock_ladder.py run --nn` (or section 6b of the Colab notebook) fits all
network rungs next to the trees, under their own tag (`..._nn`), with the same refits,
signs and projections. `evaluate(..., base="N0 mlp")` (CLI: `--base "N0 mlp"`) tests
every restricted network against the free one. The smoke test on a synthetic panel in
the JKP schema runs end to end; the real run has not been done here (no WRDS access).
Two practical points. First, the networks hold out the last 20% of training months
for early stopping, while the `fast` and `full` tree modes use the whole window, so
compare with `--mode es` trees when the window matters. Second, memory: the
validation loss is computed in chunks and the inputs are kept in float32, but the
additive networks (N1, N2, NP) build tensors of size rows × characteristics × 16 per
batch, so on a ~3 million × 150 panel a High-RAM or GPU runtime is advisable. Run
times on the real panel are untested; scaling the measured CPU times of the Monte
Carlo (about a minute per rung for 384,000 rows × 24 characteristics) suggests tens of
minutes per rung and refit on a CPU, and less on a GPU.

---

## 8. Limitations and open questions

* **No convergence-rate theory for monotone deep networks.** Rates exist for
  unconstrained deep ReLU least squares (Schmidt-Hieber 2020; Farrell, Liang & Misra
  2021) and for isotonic and additive isotone regression. We found no verified rate
  for least squares over monotone-by-construction deep networks. The bias–variance
  argument for networks therefore rests on the projection inequality and on
  simulation.
* **Non-convex training.** Unlike NNLS or isotonic regression, the constrained
  networks are fitted by SGD. Proposition 1's "never worse" holds for projections,
  not for constrained re-fitting, which can land in a different local optimum. The
  exact-projection variants (P-cov(N0), CT2 post-hoc, and the NNLS "anchor" of a
  monotone additive model with fixed knots, which is R7c) keep the guarantee.
* **Tuning.** The Lipschitz bound, the penalty weight $`\kappa`$ and the network size
  are tuned only lightly (λ on a two- or three-point validation grid, κ = 10, one
  architecture). A full
  GKX-style grid would need a GPU.
* **Seeds.** GKX average 10 seeds. We use 1–3 to fit the CPU budget. The paired design
  limits the damage, but levels (not differences) of network $`R^2`$ are slightly
  understated.
* **What networks cannot fix.** The partial-versus-marginal distinction (THEORY §4) is
  about the *theory*, not the learner. A network imposing the wrong kind of sign is
  biased in exactly the way a tree is.

---

## 9. References for this chapter

Full entries are in [`references.bib`](references.bib). The literature table is in
[`LITERATURE.md`](LITERATURE.md#g-neural-networks-and-economic-restrictions).
