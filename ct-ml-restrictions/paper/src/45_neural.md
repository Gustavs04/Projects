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
follows GKX with three deviations, each forced by the restrictions. There is no batch
normalisation, because a learned negative scale would flip a path. The output
weights of non-negative layers start small (Hoedt and Klambauer, 2023). And every
epoch has at least 40 optimiser steps, so that the 24-month samples are not
under-trained. A grid audit, the network counterpart of the exact tree audit,
confirms that N2, N3, N3L and NP have no wrong-way step in any replication.

![The two correlated value measures of Section 6.1, fitted by networks. Like the monotone tree, the partially monotone N3 and the additive N2 cannot express the hedge (vertical bands); the theme-directional NT can.](../../outputs/figures/10_nn_value_pair_surfaces.png){width=100%}

## 9.2 Monte Carlo

<!-- NN-MC -->

## 9.3 JKP factors

<!-- NN-FACTORS -->

## 9.4 What changes with networks, and what does not

<!-- NN-SUMMARY -->
