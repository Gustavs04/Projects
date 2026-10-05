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

: @TABCAP:dgps Monte Carlo data-generating processes. Membership was verified for every seed by computing the true conditional mean's covariance with every oriented characteristic and its finite-difference partial derivatives. Code: `src/ctml/data/synthetic.py`.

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
