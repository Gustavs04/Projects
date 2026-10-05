# Intuition guide — the whole project in plain language

Written for the research assistant: what the professor is asking, why it is hard,
what we found, and the few formulas you need, each with a worked example.
The formal versions are in [THEORY.md](THEORY.md); the paper is in
[`paper/paper.md`](../paper/paper.md).

---

## 1. The question in one paragraph

Campbell and Thompson (2008) showed that simple predictive regressions for the
stock market beat the historical average once you add two pieces of common sense
from economic theory: **(CT1)** if a predictor's slope comes out with the "wrong"
sign, ignore the predictor; **(CT2)** never forecast a negative equity premium.
Modern return prediction uses hundreds of predictors and machine learning (XGBoost,
LightGBM, neural nets). The professor asks: *can the same two pieces of common
sense still be imposed when predictors interact, and do they still help?*

## 2. Why one predictor is easy and many are hard

With one predictor, "the sign of value" has one meaning: cheaper stocks earn more.

With many predictors it has two meanings that can disagree:

* **marginal** — sort all stocks on value alone; the cheap portfolio beats the
  expensive one. This is what the anomaly papers (and the JKP sign column) report.
* **partial** — take two stocks that are identical in *every other* characteristic
  and differ only in value; the cheaper one gets the higher forecast. This is what
  a sign (monotone) constraint in LightGBM/XGBoost enforces.

**Example (two value measures).** Book-to-market (A) and earnings-to-price (B) are
correlated 0.8. Suppose the truth is "A matters a lot, and *given A*, a higher B
means slightly lower returns" (partial slopes +1.3 and −0.3). Sort on B alone: the
high-B stocks are mostly high-A stocks, so they still earn more — the marginal sign
of B is **positive** (0.8 × 1.3 − 0.3 = +0.74 in correlation units). Theory and the
sort agree that "B is good", but a monotone constraint that says "holding A fixed,
B is good" is **wrong** here. The model loses the ability to use the *difference*
between the two measures.

**The reverse also happens (weak size).** Small stocks have a tiny positive partial
premium, but small stocks are also low-momentum, low-quality, high-risk stocks
(JKP correlations of signed size with momentum, quality and low risk are −0.40,
−0.30, −0.41). Sorting on size alone then gives a *negative* spread, even though
holding everything else fixed small is (slightly) good. Now the marginal
restriction is the wrong one.

> Take-away: before imposing "the sign from theory", you must say whether you mean
> the sort (marginal) or the ceteris-paribus effect (partial). The papers mean the
> sort. Tree constraints mean ceteris paribus.

![Marginal vs partial sign](../outputs/figures/02_marginal_vs_partial.png)

*Two predictors, the slope of x₁ fixed at 1: the sort on x₂ is positive whenever ρ + β₂ > 0, while the partial sign is that of β₂. In the red and grey regions the two notions of "the sign" disagree.*

## 3. How a monotone constraint works inside a tree

A regression tree asks yes/no questions ("value ≤ 0.53?") and ends in leaves with
a forecast. With a monotone (+) constraint on value:

1. a split on value is only allowed if the "value > threshold" side gets a forecast
   at least as high as the "≤" side;
2. after the split, everything below the left child is capped at the midpoint of the
   two child values and everything below the right child is floored at it, so later
   splits on *other* characteristics cannot undo the order;
3. every tree is monotone, so their sum (the boosted model) is monotone.

The picture below shows a real first tree: the free tree splits on B and gives the
high-B branch the *lower* value (the hedge); the monotone tree is not allowed to and
splits on A instead.

![A real free and monotone LightGBM tree](../outputs/figures/01_trees_free_vs_mono.png)

How rule 2 works, step by step:

![How a monotone split constrains the leaves below it](../outputs/figures/02_monotone_split_mechanics.png)

And how a boosted model is built: each tree adds a small step function fitted to the
current errors. With the constraint every tree's steps go up, so the sum never turns down:

![Boosting step by step](../outputs/figures/10_boosting_mechanics.png)

Two practical warnings we found (tables `tree_audit*.csv`):

* LightGBM's `monotone_constraints_method="advanced"` **violates** monotonicity when
  the data contain missing values and LightGBM's missing-value handling is on (the
  default) — up to 6% of the prediction's standard deviation. `"intermediate"`
  leaks slightly too (in 3 of 8 seeds, up to 0.5%). `"basic"` and XGBoost were always
  exact. Filling missing ranks with 0.5 makes every method exact. Always audit.
* `interaction_constraints=[[0],[1],...]` makes each tree use one characteristic:
  the model becomes additive, `f(x) = f1(x1) + f2(x2) + …`, and then partial = marginal
  per component.

## 4. The key idea: restrictions are projections

CT's two rules are both "move the forecast to the closest point that obeys the
rule":

* CT2: a forecast of −0.3% becomes 0% — the closest non-negative number.
* CT1: a wrong-signed slope becomes 0 — the closest slope with the right sign.

**Geometry fact (Proposition 1).** If the truth obeys the rule, moving your forecast
to the closest point that obeys the rule can only bring you closer to the truth —
in every single month, not just on average — and the improvement is at least as
big as the distance you moved. Picture a fenced field (the rule), the truth inside,
your forecast outside: walking straight to the fence brings you closer to anything
inside the field.

![Projection geometry](../outputs/figures/02_projection_geometry.png)

**Worked example (CT2).** True premium 0.4%, model forecast −0.2%.
Error before: 0.6. After truncation to 0: error 0.4. Improvement in squared error:
0.36 − 0.16 = 0.20 ≥ (distance moved)² = 0.04. ✔

If the truth is outside the field (theory wrong), the walk can take you further
away: that is the **bias** a restriction adds.

## 5. Translating CT to the cross-section of stocks

In the cross-section a forecast is a whole vector (one number per stock). Both CT
rules become one family of rules:

* CT1 → "the forecast's univariate slope on value (a Fama–MacBeth slope) must be
  positive", which is the same as
* CT2 → "the forecast return of the value long-short portfolio must be ≥ 0".

(A cross-sectional slope *is* the return of a long-short portfolio — Fama, 1976.)
With 153 characteristics that is 153 linear inequalities. The closest forecast that
satisfies them is found by a small non-negative least-squares problem each month,
and it adds the smallest tilt toward each anomaly the model was betting against
(**P-cov**, **P-spr** in the code). This is CT's "if the sign is wrong, use zero",
anomaly by anomaly — and the model keeps its interactions and hedges, because the
rule only constrains *net* exposures.

**It also gives a test of the theory.** Each month the projection moves the forecast
by a known amount D. If theory is right, the realised gain G is on average ≥ D. And
G − D equals (twice) the next-month return of the anomaly portfolios the model was
betting against. So: *when the ML model disagrees with an anomaly, does the anomaly
win next month?* If yes, the restriction helps; if no, the model knew better.

## 6. The professor's architecture ("paths first, join later")

Build one sign-restricted path per characteristic (e.g. a monotone curve
φ_value(x_value)), then join the paths. If the joiner can only increase in each path
(additive, non-negative weights, or monotone trees), the signs survive. But:

* with trees, monotone paths followed by a monotone tree joiner can represent
  exactly the same functions as a monotone tree on the raw characteristics (trees do
  not care about monotone re-scalings of inputs) — so it *is* R5;
* any joiner that can do better than R5 must be able to reverse some partial sign.

So "the learner may mess up the signs in the rejoinder" is not a bug of a particular
design — it is the only way to get extra flexibility. The fix is to restrict a
different thing: the marginal behaviour (P-cov/P-spr/P-mono) or the direction of a
whole theme (rung **T**: moving a stock up on *all* value measures at once must help,
but the difference between value measures is free).

![Paths first, join later](../outputs/figures/02_architecture.png)

## 7. Why restrictions helped in the thesis and hurt with JKP data

Error = bias² + variance. A restriction adds a little bias (if theory is slightly
wrong) to remove variance.

* Thesis: 936 noisy months, one series → variance dominates → restrictions pay.
* JKP stock panel: millions of stock-months, `min_child_samples = 2000` → little
  variance left → mostly bias → R5 loses Sharpe ratio vs R6.

![Bias-variance sweep](../outputs/figures/01_value_pair_sweep.png)

Our experiment 1 sweep shows exactly this (figure above): with
20,000 noisy observations the monotone model has R² against the truth of 0.64–0.93
while the free model is *negative*, even when the partial sign is wrong; with
300,000 cleaner observations the free model wins by 0.26 when the partial sign is
wrong. A second reason (THEORY §7): with many interacting characteristics a partial
sign constraint removes very little variance — two real stocks almost never differ
in only one direction — but it still adds the bias.

## 8. Non-negativity in the portfolio

Theory says each signed factor has a positive **premium** μ_j. It does not say each
factor gets a positive **tangency weight** — weights are Σ⁻¹μ, a multiple-regression
object that can be negative for a good factor used as a hedge (two factors with
premia 0.5 and 0.3, correlation 0.9: weights 0.61 and −0.39). So the CT-faithful
restriction is "premium forecast ≥ 0", not "weight ≥ 0".

**But in which sense of "closest"?** A tangency portfolio's Sharpe ratio measures
how well the estimated premia line up with the true ones *after weighting by Σ⁻¹*
(correlated factors count together). Truncating each estimated premium at zero
separately is "closest" in the ordinary sense, not in that one, and carries no
guarantee. The right projection keeps the portfolio's *implied* premia Σw
non-negative (Proposition 4). On the JKP factors (experiment 5, 1990–2024):

| portfolio | Sharpe |
|---|---|
| unrestricted tangency | 1.67 |
| weights ≥ 0 | **1.82** (helps here — acts like covariance shrinkage, Jagannathan–Ma) |
| premia truncated one by one | 1.50 (hurts, t = −2.4) |
| premia ≥ 0 in the Σ⁻¹ metric | 1.64 (neutral; helps with noisy timing forecasts) |
| ridge-shrunk SDF ("Sharpe ratios can't be huge") | **1.92** |

Lesson: in a 153-factor portfolio the big problem is estimation error, and the
"wrong" restriction (w ≥ 0) can help for statistical reasons — which is why it
helped here and hurt in the earlier run. That fragility is itself evidence that it
is not an economic restriction.

## 9. R² and Sharpe ratios

CT: an investor with buy-and-hold Sharpe ratio s0 who uses a forecast with R² gets
Sharpe ratio √((s0² + R²)/(1 − R²)). Example: s0 = 0.12 per month (0.42 a year) and
R² = 0.5% → 0.14 per month (0.48 a year).

Cross-section: with N stocks and independent residuals the same formula with s0 = 0
summed over N bets gives SR ≈ √(N·R²/(1−R²)) — Grinold's fundamental law
(IR = IC·√breadth). Example: N = 1,000, monthly R² = 0.5% → monthly SR 2.2, annual
7.8 — far above anything realised, because residuals are correlated and forecasts
are noisy. The formula's real use is qualitative: a restriction that raises the
correlation between your forecast and the truth raises the Sharpe ratio
(Corollary 1).

![From R² to Sharpe ratios](../outputs/figures/02_r2_to_sharpe.png)

## 10. Neural networks in plain language

A neural network can carry the same restrictions, built into its wiring instead of
into tree splits ([NEURAL_NETS.md](NEURAL_NETS.md) has the details and proofs):

* **Make every connection after a restricted input non-negative.** Then raising a
  restricted characteristic can only push every unit, and finally the forecast, up.
  This is the network version of a monotone tree (rung **N3**).
* **But choose the units carefully.** If every unit is a ReLU ("0 below, a straight
  line above") and every weight is positive, the network can only produce *convex*
  curves. It cannot learn a premium that flattens out in the extreme ranks. Mixing in
  mirrored (concave) and capped (saturating) units fixes this:

![Convexity trap](../outputs/figures/10_nn_activation_mechanics.png)

* **One small network per characteristic, added up** (a "neural additive model") is
  the network version of the professor's "paths first, join later" with an additive
  joiner. With monotone paths it is the analogue of the additive monotone tree **R4**.
* **The theme trick works unchanged:** feed the network the theme average and the
  deviations from it, and constrain only the average (**NT**).
* **Everything after the model is the same.** The cross-sectional projections (P-cov,
  P-spr, P-mono) and CT2 do not care which model produced the forecast, and keep their
  guarantee.

![All network rungs](../outputs/figures/10_nn_architectures.png)

On the two-value-measure example the networks behave like the trees: the partial-sign
network cannot learn "given A, more B is worse" (vertical bands), the
theme-directional one can:

![Networks on the value pair](../outputs/figures/10_nn_value_pair_surfaces.png)

## 11. What to say in the meeting

1. The two CT restrictions are projections; in the cross-section they become one
   family of linear constraints on the forecast (one per anomaly portfolio).
2. "The theory sign" must be read as marginal (what papers show), not partial (what
   tree constraints impose). These differ both ways in JKP data.
3. Partial sign constraints in fully interacting trees remove little variance and
   add bias → expect losses at JKP scale (consistent with R5 < R6). In additive
   models they are nearly free (R3 ≈ R4).
4. A projection onto the marginal constraints cannot hurt if the published sorts
   are right, keeps every interaction, and yields a test of whether the model or
   the theory is right where they disagree.
5. Restrictions are substitutes: on equal-weighted factors CT2 helps the free
   models but hurts models that are already monotone (and the restriction test
   flags it). Stack restrictions only where the forecast is still noisy.
6. In portfolios, "non-negative" must mean non-negative *implied premia* in the Σ⁻¹
   metric; w ≥ 0 is a statistical regulariser whose sign of effect depends on the
   setup.
7. Watch the LightGBM "advanced"/"intermediate" + missing-values monotonicity leak.
8. Neural networks can impose every one of these restrictions by construction
   (non-negative weights after restricted inputs, mixed units, theme coordinates), and
   the projections apply to their forecasts unchanged. The partial-versus-marginal
   question is about the theory, so it does not go away with a different learner.
