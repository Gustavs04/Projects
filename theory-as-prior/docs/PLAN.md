# Research plan

Written and committed before any of the new estimators was run on real data (23 December 2026).
Changes made afterwards are listed at the bottom with the reason.

## 1. Question

Campbell and Thompson (2008) show that weak restrictions from theory rescue a forecast built on *one* noisy
predictor. The first phase of this project tried to carry their sign restriction over to models with many
predictors. It did not work: the sign-restricted model lost to the free one at stock level and at factor level,
and the only case where it won (factor level, after costs) was explained by lower leverage.

The question is therefore widened, not dropped:

> **When many predictors are combined by machine learning, which economic knowledge improves the portfolio out of
> sample, and in which form should it enter: as a constraint, as a prior, or as a starting model that the machine
> learns to correct?**

Two things are varied separately, because the first phase mixed them up.

*What the economics says*

| | Content | Source |
|---|---|---|
| E1 | Direction: the published sign of each predictor | Campbell and Thompson (2008) |
| E2 | No near-arbitrage: very high Sharpe ratios are implausible, so means are tied to covariances | Ross (1976); Kozak, Nagel and Santosh (2020) |
| E3 | Mechanism: predictors with the same explanation (risk, mispricing, none) share information | Jensen, Kelly and Pedersen (2023); Chen, Lopez-Lira and Zimmermann |
| E4 | Competition: premia shrink once they are published | McLean and Pontiff (2016) |

*How it is imposed*

| | Form | Source |
|---|---|---|
| F1 | Hard constraint | Campbell and Thompson (2008); Jagannathan and Ma (2003) |
| F2 | Prior or shrinkage target | Fessler and Kasy (2019); Kozak et al. (2020) |
| F3 | Structural model first, machine learning on what it leaves unexplained | Francke and van de Minne (2024); Grammig et al. (2025) |
| F4 | Train on theory first, then fine-tune on data | Chen, Cheng, Liu and Tang (2026) |

## 2. Model

Factor returns $F_t$ (long the published side, scaled to unit volatility in the estimation window), SDF weights
$w=\Sigma^{-1}\mu$. The theory portfolio $w_0$ holds every published predictor on its published side with equal risk.

$$ w = c\,w_0 + u,\qquad u\sim N(0,\sigma^2 I),\qquad \hat\mu\mid w\sim N(\Sigma w,\ \Sigma/T) $$

* $c=0$ is Kozak, Nagel and Santosh: only no near-arbitrage.
* $\sigma\to0$ is pure theory, $\sigma\to\infty$ pure data (Markowitz).
* $c$ and $\sigma$ are estimated by marginal likelihood on past data only, so the data decide how much theory is trusted.

Claims to prove and to verify numerically
1. The posterior mean equals the ridge fit of a machine-learning part on what the theory portfolio leaves
   unexplained, and equals the limit of the alternating algorithm of Francke and van de Minne. Early-stopped
   gradient descent started at the theory weights (transfer learning) is the same estimator with a slightly
   different shrinkage curve. F2, F3 and F4 are one idea.
2. The gain from theory is governed by one number, the alignment $\cos^2(w,w_0)$, and vanishes as $T\to\infty$.
3. A sign constraint on $w$ is not the sign restriction on $\mu$ that theory delivers.

## 3. Estimators

| Code | Name | Economics | Form |
|---|---|---|---|
| T | theory only: equal-risk portfolio of published predictors | E1 | no learning |
| M | Markowitz on estimated moments | none | |
| M+ | Markowitz with $w\ge0$ | E1 | hard |
| R | ridge SDF, prior mean zero | E2 | prior |
| R+ | ridge SDF with $w\ge0$ | E1, E2 | hard + prior |
| **A** | **anchored SDF: ridge towards $c\,w_0$** | E1, E2 | prior |
| A-H | anchored, with an anchor per explanation, partially pooled | E1, E2, E3 | hierarchical prior |
| A-D | anchored, pre-publication means discounted by the decay seen so far | E1, E2, E4 | prior |

Nonlinear versions at stock level: random-feature SDF (Didisheim et al.), multilayer network SDF, transformer SDF
(Kelly et al. 2025), each free, anchored and theory-pretrained; gradient boosting free, monotone and on theory residuals.

## 4. Data

| | Data | Use |
|---|---|---|
| D1 | Chen and Zimmermann open-source predictors: 212 US long-short returns, 1926-2025, with publication years | main test |
| D2 | Kozak, Nagel and Santosh authors' files: 50 US anomaly portfolios, daily and monthly, 1963-2017 | replication of the published estimator, then second test |
| D3 | Jensen, Kelly and Pedersen: 153 world factors, 1926-2025 | third test |
| D4 | Public stock panel of Coqueret and Guida: about 1,200 US stocks, 93 characteristics, 1998-2019 | nonlinear models. Survivorship problem found in the audit, so it can only compare methods, not measure profits |
| D5 | JKP stock panel from WRDS | code prepared and tested, to be run with the author's access |

## 5. Design (fixed now)

* Main test on D1, real-time universe: in January of year y only predictors published before y are used, and they
  need a complete return history in the estimation window. Rolling window of 240 months, re-estimated every
  January, held for twelve months. Out-of-sample period January 1990 to December 2025.
* Every tuning parameter comes from the estimation window. No parameter is chosen on out-of-sample results.
* **Primary hypothesis: Sharpe(A) > Sharpe(R).** One test, 5% two-sided, Ledoit and Wolf (2008) HAC and a
  studentised circular block bootstrap.
* Secondary, with Holm correction: R vs M; R+ vs R; A vs T; A-H vs A; A-D vs A.
* Replication: the primary comparison on D2 and D3 with the same code and settings.
* Mechanism: (i) the gain should fall with the window length (60, 120, 240, 360 months) and rise with the number of
  predictors; (ii) **placebo**: anchors with random signs must not help. The true anchor should beat at least 95% of
  1,000 random-sign anchors; (iii) the estimated alignment should predict the size of the gain across data sets.
* Robustness: cross-validation instead of marginal likelihood; monthly instead of yearly updates; halves of the
  sample; all predictors instead of published ones; excluding predictors with extreme returns; costs through
  gross exposure.

## 6. Decision rules

* A beats R on D1 and points the same way on D2 and D3, and the placebo fails to help: the result is "direction
  works as a prior, not as a constraint".
* A does not beat R: the result is "no near-arbitrage is the only economics the machine needs", which is
  also a finding, and is reported as such.
* Whatever happens, all estimators in section 3 are reported.

## 7. Changes after this version

*Clarifications written before the first out-of-sample run (24 December 2026). They fill gaps, they change nothing above.*
1. Each January every portfolio is scaled to 10% annual volatility as measured inside the estimation window, so that
   the comparison is about direction and not about leverage timing.
2. If a predictor stops being reported during the holding year its return counts as zero.
3. A-D: the decay ratio is the average post-publication mean over the average in-sample mean of all predictors
   published before the estimation date (at least 36 months after publication), clipped to [0, 1]. It multiplies the
   pre-publication part of each mean.
4. A-H groups: the three explanations of Chen, Lopez-Lira and Zimmermann on D1, the thirteen themes on D3. D2 has no
   groups, so A-H is not run there.
5. D2 also uses the real-time universe. Publication years are those of the papers behind each characteristic; 34 of the
   35 that can be matched to D1's documentation carry the same year.
6. Eleven world factors without a citation count as published in 2023, with the paper that introduced them.
7. The data audit found that D1 codes the Frazzini-Pedersen beta with a positive sign although the paper claims the
   opposite. The official file is left as it is in the main test; the flipped version is a robustness check.

*Change after the first run (24 December 2026). This one is a correction and is reported as such.*

8. **Covariance matrix.** The first run treated the sample covariance matrix as if it were the true one. Its output showed
   that this was wrong before looking at any comparison: portfolios built for 10% volatility realised 55% (D1), because
   with up to 206 predictors and 240 months the smallest sample eigenvalues are far too small. The empirical-Bayes step then
   mistakes noise in those directions for huge Sharpe ratios and hardly shrinks, so R and A were practically
   Markowitz portfolios and could not differ (Sharpe difference 0.001). All estimators now use the nonlinear shrinkage
   covariance of Ledoit and Wolf (2020), which estimates exactly the quantity needed, the out-of-sample variance of
   each eigenvector portfolio. The change was chosen in a simulation with known truth (scripts/04_simulation.py), not on
   the out-of-sample results. The first run is kept in outputs/tables/first_run and reported.
9. **Covariance matrix, second correction.** The analytical Ledoit-Wolf formula worked in the simulation and on D1 but
   broke on D3: portfolios built for 10% volatility realised 96%, because the formula cut the largest eigenvalue from 52
   to 7 (its kernel estimate is unstable when a few eigenvalues are far away from the rest). Eigenvalues are now replaced
   by their cross-validated variances (Abadir, Distaso and Zikes 2014; Bartz 2016): the same idea, estimated directly.
   Criterion for the change: realised against planned volatility, not Sharpe ratios. The second run is kept in
   outputs/tables/second_run.

*Exploratory additions, written after the main test and the pre-registered window and placebo tests (24 December 2026).
They are labelled exploratory in the report.*

10. The main test says that direction as a prior adds nothing with 240 months, the window test says that it helps with 60.
    Added: a finer grid of windows with a placebo at each length.
11. A possible reason: the published sign was itself estimated on the same returns, so with a long window it is not new
    information. Test: replace the published sign by the sign of the average return *before* the window.
12. The strength of the no near-arbitrage prior (the exponent that ties means to covariances) is varied and estimated.
13. The sign constraint is repeated with random signs, to separate economics from regularisation.
14. **Small correction found in the final check.** With fewer months than predictors the covariance estimate depended on the
    arbitrary basis of the directions with zero sample variance (differences in the second decimal of some Sharpe ratios for
    windows of 36 to 84 months). These directions now share one variance, with a test. The main test (240 months) is not affected.
    All short-window tables and the simulation were run again.
15. Sign constraint in boosted trees: the first run used LightGBM's "advanced" method, which the first phase found to be inexact.
    The reported run uses "basic".
