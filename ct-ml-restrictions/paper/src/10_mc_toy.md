# 6. Monte Carlo evidence

## 6.1 Two correlated value measures: a bias–variance sweep

The simplest setting with a hedge has two value measures with rank correlation
0.8 and a true conditional mean $`m=a\,\tfrac{z_A+z_B}{2}+b\,(z_A-z_B)`$: a theme
effect plus a within-theme spread. Both sorts are positive, but the partial effect
of B, $`a/2-b`$, is negative once $`b>a/2`$. We vary $`b`$ (the partial effect of B ranges
from +0.2 to −1.3), the training sample (20,000 or 300,000 observations) and the
signal-to-noise ratio ($`R^2`$ of the truth 1% or 5%), and fit the free, additive,
monotone, additive+monotone and theme-directional LightGBM models with identical
fixed hyper-parameters (@FIG:01_value_pair_sweep; three replications per cell; test set 50,000).

![$`R^2`$ against the true conditional mean as the partial effect of measure B turns negative. Left to right: little data and little signal → much data and more signal.](../../outputs/figures/01_value_pair_sweep.png){width=100%}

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
