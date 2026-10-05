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
   cone $`C_{\text{part}}`$ with interactions, the analogue of R5. Seed ensembles, blends
   and $`\max(f,0)`$ stay in the cone.
2. *The convexity trap.* If, in addition, every activation is convex (ReLU), the
   network is convex in its inputs and cannot fit a saturating or S-shaped premium.
   Mixed convex, concave and saturated units (Runje and Shankaranarayana, 2023) avoid
   this and keep universal approximation of monotone functions
   (@FIG:10_nn_activation_mechanics).
3. *A Lipschitz alternative.* If $`g`$ is $`\lambda`$-Lipschitz in the $`\ell_1`$ norm,
   $`f=g+\lambda\sum_{j}z_j`$ is monotone (Nolte, Kitouni and Williams, 2023); the bound
   doubles as a slope cap.

![The convexity trap. Left: three increasing activations. Middle and right: 20,000 noisy draws (the truth explains 20% of the variance) of a concave and an S-shaped monotone truth, fitted by a network with non-negative weights and ReLU units only (red; it can only bend upwards), by the mixed-unit N3 (blue) and by the free N0 (orange).](../../outputs/figures/10_nn_activation_mechanics.png){width=100%}

![Every network rung and the post-processing step. Blue: weights forced non-negative; dashed: free weights (first layer only); ∪, ∩, S: convex, concave and saturated units.](../../outputs/figures/10_nn_architectures.png){width=100%}

@FIG:10_nn_architectures shows the resulting ladder. N0 is GKX's NN3 (32-16-8 ReLU);
N1 and N2 are neural additive models (Agarwal et al., 2021) with free and monotone
paths (R3 and R4); N3 and N3L are the two monotone constructions (R5); NT is N3 on
the theme coordinates of Lemma 4 (T); NP feeds monotone one-dimensional calibrators
into an N3 joiner. This is the deep-lattice idea (You et al., 2017), and by
Proposition 3 it spans the same class as N3. NS adds a penalty on wrong-signed input
gradients (Sill and Abu-Mostafa, 1997; Gupta et al., 2019). It is soft and gives no
guarantee. The marginal projections and CT2 apply to any network forecast unchanged,
because Proposition 1 does not depend on how the forecast was produced. Training
follows GKX with three deviations. The first two are forced by the restrictions.
There are no normalisation layers: a negative batch-normalisation scale would flip a
path, and layer normalisation breaks monotonicity outright. And the output weights of
non-negative layers start small (Hoedt and Klambauer, 2023). The third is that every
epoch has at least 40 optimiser steps, so that the 24-month samples are not
under-trained. A grid audit, the network counterpart of the exact tree audit,
confirms that N2, N3, N3L and NP have no wrong-way step in any replication.

![The two correlated value measures of Section 6.1, fitted by networks. Like the monotone tree, the partially monotone N3 and the additive N2 cannot express the hedge (vertical bands); the theme-directional NT can.](../../outputs/figures/10_nn_value_pair_surfaces.png){width=100%}

## 9.2 Monte Carlo

The networks are fitted to the 108 panels of the tree Monte Carlo (three replications
per cell, identical seeds), so every network is paired with its tree analogue on the
same data (@FIG:08_nn_delta_heatmap; @TAB:nn_mc).

![Networks: paired difference in $`R^2`$ against the truth relative to the free network N0 (blue = better), by DGP, signal and training length.](../../outputs/figures/08_nn_delta_heatmap.png){width=100%}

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

: @TABCAP:nn_mc Paired difference in $`R^2`$ against the truth versus the free network N0, ranges over signal levels and training lengths ("partial signs right" = `additive`, `weak`, `size`; the `interact` column gives means at 24 and 384 months). Source: `outputs/tables/sim_nn_delta_vs_N0.csv`.

Four results stand out. First, the network ladder reproduces the tree ladder. The
gain of a restricted network over N0 has the same sign as the gain of the
corresponding tree rung over R6 in 97% of cells for partial monotonicity, 100% for
additive monotonicity, the blends and the marginal projections, and 79% for the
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
lowers this only to 21%, while the four hard networks never take a wrong-way step
(the largest is $`3\times10^{-8}`$ of the forecast's standard deviation).

On these smooth simulated truths the networks beat their tree analogues on average
(by 0.05 to 0.30 in $`R^2`$ across cells; 0.09 for N3 against R5), most in small
samples, and the free network is at best level with ridge regression except under
`interact`. This reflects the simulation's
nearly additive, smooth truths and should not be read as evidence about real data.


## 9.3 JKP factors

The factor study of Section 7 is repeated with the networks: same panel, signals,
signs, expanding window and annual refits, three seeds per network (@FIG:09_factor_nn_r2).

![Pooled out-of-sample $`R^2`$ against each factor's historical average, 1975–2024: networks (orange) against the trees and linear models of Section 7 (blue).](../../outputs/figures/09_factor_nn_r2.png){width=80%}

Unrestricted networks are unstable. The free network is the best forecaster of
1975–1999 ($`R^2`$ 2.1%) and the worst of 2000–2024 (−4.0%), and it loses to the
historical average over the full sample (−2.1%). CT2 rescues every network, more
strongly than it rescues the trees. After CT2 every network beats every tree and
linear model of Section 7, and the monotone network with CT2 reaches the highest
$`R^2`$ of all models (1.13%, Clark–West $`t`$ = 3.9, positive for 79% of the factors,
against 0.42% for CT's own per-factor regressions). After publication, when the signs
were knowable, the CT2 gain is individually significant for three of the five networks
(Diebold–Mariano $`t`$ between −2.7 and −3.4), which is not the case for any tree or
linear model. The restriction test agrees with Section 7. It is negative in 1975–1999
for every network ($`t`$ between −1.1 and −1.4), the period in which CT2 slightly lowers
network accuracy, and positive in 2000–2024. Imposing CT2 inside the training loss is
not better than projecting afterwards: equal for the free network (0.66% vs 0.62%)
and worse for the monotone one (0.76% vs 1.13%, DM $`t`$ = 1.8), consistent with the
dead gradient below the floor. As with trees, a higher $`R^2`$ does not make a better
multi-factor timing portfolio: the timed network portfolios have Sharpe ratios of
0.87–1.21 against 1.59 for the historical-average portfolio.

<!-- NN-PAPER-EW -->


## 9.4 What changes with networks, and what does not

Three things change with networks. Every restriction can be imposed exactly and
cheaply by construction, interactions included. Mixed convex and concave units are
needed to avoid the convexity trap. And CT2 matters more, because unrestricted networks
produce more and larger negative premium forecasts. Two things do not change. First,
which restriction helps depends on whether the truth satisfies it in the sense it
encodes (partial, marginal, directional), so the bias–variance crossover and the cost
of a wrong sort reappear exactly. Second, projections after the model keep their
guarantee and their test whatever the learner. The networks therefore strengthen the
paper's conclusions rather than change them. Their stock-level run on WRDS uses the
same pipeline (`06_wrds_stock_ladder.py run --nn`).

