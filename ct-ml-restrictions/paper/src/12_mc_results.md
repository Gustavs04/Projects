## 6.3 Results

![Paired difference in $`R^2`$ against the true conditional mean relative to the free model R6, by DGP, signal and training length (five replications per cell; blue = better than R6).](../../outputs/figures/03_sim_delta_heatmap_dR2.png){width=100%}

![As the previous figure, for the correlation with the true conditional mean (scale-free).](../../outputs/figures/03_sim_delta_heatmap_dcorr.png){width=100%}

![Levels of $`R^2`$ against the truth at the realistic 2% signal (rank ICs of 0.10–0.13), mean ± 95% interval over replications.](../../outputs/figures/03_sim_r2_truth_snr0.02.png){width=100%}

@FIG:03_sim_delta_heatmap_dR2 reports, for every cell, the paired difference in $`R^2`$
against the true conditional mean between each rung and the free model R6
(differences are taken within replication, so noise common to all models cancels;
@FIG:03_sim_delta_heatmap_dcorr repeats it for the correlation with the truth, which
is scale-free and closer to what decile sorts reward). @FIG:03_sim_r2_truth_snr0.02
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
(@TAB:sim_tests). Because the test statistic is the realised return of the theory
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

: @TABCAP:sim_tests The marginal projection P-cov and its restriction test in the Monte Carlo (30 replication-cells per DGP). Source: `outputs/tables/sim_restriction_test_summary.csv`, `sim_delta_vs_R6.csv`.

Two caveats. First, ridge regression beats the free LightGBM model in most cells,
because these truths are close to additive and smooth; restricted trees gain partly
by behaving more like smooth additive models, which is what the restrictions do.
Second, the free model here is early-stopped; with fixed hyper-parameters
(Section 6.1) the restrictions' small-sample advantage is much larger, and some of
it is a substitute for statistical regularisation.
