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
$`z_j=s_j(x_j-\tfrac12)`$, so "theory right" always means "$`f`$ non-decreasing in
$`z_j`$". Characteristics with $`s_j=0`$ enter free. Each network has a tree analogue
with the same cone.

| key | network | restriction (cone) | guarantee | tree analogue |
|---|---|---|---|---|
| N0 mlp | feed-forward ReLU net 32-16-8 (Gu, Kelly & Xiu 2020, NN3) | none | – | R6 |
| N1 nam | neural additive model: one sub-network per characteristic, summed (Agarwal et al. 2021) | additivity | by construction | R3 |
| N2 nam-mono | N1 with every restricted path monotone | additive + partial sign | by construction | R4 |
| N3 mono | constrained monotone network (Runje & Shankaranarayana 2023) | partial sign, interactions allowed | by construction | R5 / X5 |
| N3L lip-mono | Lipschitz monotone network (Nolte, Kitouni & Williams 2023) | partial sign plus a slope cap | by construction | R5 |
| NT theme-dir | N3 on theme coordinates: monotone in the theme scores, free in the deviations | theme-directional | by construction | T |
| NP paths+join | monotone 1-D calibrators, then an N3 joiner (deep-lattice idea; You et al. 2017) | partial sign | by construction | Prop. 3 |
| NS soft | N0 plus a penalty on wrong-signed input gradients (Sill & Abu-Mostafa 1997; Gupta et al. 2019) | none (soft) | none | B blend |
| P-cov(N0), P-spr(N0), P-mono(N0) | month-by-month projections of the N0 forecast | marginal / sort signs | exact (projection) | P-cov(R6), ... |
| NB blend | 0.5 N3 + 0.5 N0 | soft | none | B |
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
are $`|W|`$ (`SignedLinear`). Averages of such networks (seed ensembles, the blend NB)
and $`\max(f,0)`$ stay in the cone, because the cone of monotone functions is convex
and closed under a pointwise maximum with a constant.

**Lemma N2 (the convexity trap).** If, in addition, every activation is *convex*
(ReLU), then $`f`$ is convex in all its inputs. With non-negative weights and ReLU
units, a network can therefore represent only monotone functions that are also
convex.

*Proof.* $`h^1`$ is a convex non-decreasing function of an affine map, hence convex.
Non-negative combinations of convex functions are convex, and a convex
non-decreasing function of a convex function is convex. Induction. $`\square`$

The trap matters for returns: a premium that saturates in the extreme ranks
(concave) or an S-shaped response cannot be fitted. Runje & Shankaranarayana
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
* *Partial monotone networks (N3, NP).* Monotone networks with min-max or mixed units
  approximate continuous monotone functions (Sill 1998; Daniels & Velikova 2010 for
  partial monotonicity; Runje & Shankaranarayana 2023). Monotone calibrators
  followed by a universal monotone joiner (NP; You et al. 2017) have the same
  closure: Proposition 3 again. The paths add cheap one-dimensional flexibility but
  no new functions.
* *Theme-directional (NT).* Lemma 4 makes "monotone in the theme score $`u_g`$ with
  the deviations $`e_j=z_j-u_g`$ held fixed" the same as "non-decreasing along the
  theme direction". A partially monotone universal approximator on $`(u,e)`$ is
  therefore dense in $`C_{\text{dir}}`$. One pitfall: the free path must see only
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
+\kappa\,\frac1n\sum_i\sum_{j\in M}\max\Big(0,-\frac{\partial f}{\partial z_j}(x_i)\Big)^2 ,
```

is the "monotonicity hint" of Sill & Abu-Mostafa (1997) and the point-wise penalty of
Gupta et al. (2019). It keeps the free network's flexibility and shrinks violations.
It gives no guarantee, however, and none at all away from the points where it is
evaluated. In our runs NS roughly halves the worst wrong-way step of N0. Most rows
still contain a small violation along some restricted characteristic (the audit in
§6). A soft model can be *certified* after training: by mixed-integer programming
for ReLU networks (Liu et al. 2020), or made monotone at prediction time by
counterexample-guided envelopes (Sivaraman et al. 2020). Both are expensive in 150
dimensions. The project's cheaper certificate for every rung is the grid audit
`audit_monotone_nn`, the network counterpart of the exact tree audit.

The NS penalty is a soft *partial* restriction. The project's other soft
restriction, the blend NB (or B for trees), is the partial projection of THEORY §3's
remark. That remark is the reason a blend is "insurance": it can lose at most a
fraction of what the restriction can lose.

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
adds a caveat: when the truth is strictly monotone, projecting a smooth estimate onto
the monotone cone is first-order asymptotically equivalent to the estimate itself.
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
  (the same split as the trees). Each rung averages over seeds: 2 in the Monte Carlo
  (1 at 384 months), 3 in the factor run and 3 by default for WRDS.
* **No batch normalisation.** A learned negative scale flips a path's sign, and
  training-mode statistics couple the rows, which breaks Lemma N1. The inputs are
  bounded ranks, so normalisation is not needed.
* **Initialisation of non-negative layers.** With $`|W|`$ weights a network starts
  with a large one-signed output. We scale the initial output weights down, as Hoedt
  & Klambauer (2023) recommend for non-centred weights. Without this the first runs
  of N2 and N3L had the right ranking (correlation 0.86 with the truth) but a 10×
  too large scale (EXPERIMENT_LOG §9).
* **Steps per epoch.** With 24 training months (19,000 rows) and batches of 4,096,
  an epoch is five optimiser steps. The batch is now chosen so that each epoch has at
  least 40 steps.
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

<!-- NN-MC-RESULTS -->

### 7.3 JKP factors (experiment 9)

<!-- NN-FACTOR-RESULTS -->

### 7.4 Stock level (WRDS)

`06_wrds_stock_ladder.py run --nn` (or section 6b of the Colab notebook) fits all
network rungs next to the trees. The same refits, signs and projections are used,
and `evaluate(..., base="N0 mlp")` tests every restricted network against the free
one. The smoke test on a synthetic panel in the JKP schema runs end to end. The run
time on the real panel (about 3 million training rows, 150 characteristics) is
minutes per rung and refit on a GPU and roughly 10–30 minutes on a CPU.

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
  are tuned only lightly (λ on a three-point grid, κ = 10, one architecture). A full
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
