# Theory: what the Campbell–Thompson restrictions become with many predictors

This note states and proves every formal claim used in the paper. Section numbers
are referenced from `paper/paper.md` and the code docstrings.

---

## 1. Set-up and notation

A return $`r`$ is predicted from information $`x`$. Write
$`r = m(x) + \varepsilon`$ with $`m(x) = \mathbb E[r \mid x]`$ (the *true* conditional
mean) and $`\mathbb E[\varepsilon \mid x] = 0`$, $`\mathrm{Var}(\varepsilon\mid x)=\sigma^2`$.
For any forecast $`f`$,

```math
\mathbb E\big[(r - f(x))^2\big] \;=\; \lVert m - f\rVert^2 + \sigma^2 ,
\qquad \lVert g\rVert^2 = \mathbb E[g(x)^2]. \qquad (1.1)
```

So every comparison of mean squared forecast errors (and hence of the
out-of-sample $`R^2`$ of Campbell and Thompson, 2008, CT hereafter) is a comparison
of distances to $`m`$. In the cross section the expectation is the average over the
stocks of one month, $`\langle u,v\rangle = \sum_i w_i u_i v_i`$ with weights
$`w_i\ge 0`$, $`\sum_i w_i = 1`$ (equal weights unless stated).

A *theory sign* is $`s_j\in\{-1,0,+1\}`$ for characteristic $`j`$ ($`0`$ = theory silent).
Oriented, centred characteristics are $`z_j = s_j(x_j - \bar x_j)`$.

---

## 2. Campbell and Thompson (2008) in one page

CT forecast the equity premium with univariate predictive regressions
$`r_{t+1} = a + b\,x_t + \varepsilon_{t+1}`$, estimated recursively, and impose

* **CT1** — if $`\hat b`$ has the sign opposite to theory, set $`\hat b = 0`$
  (the forecast becomes the historical average $`\bar r`$);
* **CT2** — if the forecast $`\hat a + \hat b x_t < 0`$, replace it by $`0`$.

They show the restricted forecasts beat the historical average for many predictors
and translate $`R^2_{OS}`$ into economics. For a mean–variance investor with
buy-and-hold Sharpe ratio $`s_0`$ (per period), using a forecast that explains a
share $`R^2`$ of the return variance:

```math
s_1^2 \;=\; \frac{s_0^2 + R^2}{1-R^2}, \qquad
\frac{\Delta \mathbb E[r_p]}{\mathbb E[r_p]} \;=\; \frac{R^2}{1-R^2}\,\frac{1+s_0^2}{s_0^2}. \qquad (2.1)
```

*Derivation.* Let $`r = \mu + x + \varepsilon`$ with $`\mathrm{Var}(x)=R^2\sigma^2`$,
$`\mathrm{Var}(\varepsilon)=(1-R^2)\sigma^2`$. The active investor holds
$`\alpha_t = (\mu + x_t)/(\gamma(1-R^2)\sigma^2)`$ and earns
$`\mathbb E[\alpha r] = (\mu^2 + R^2\sigma^2)/(\gamma(1-R^2)\sigma^2)`$; buy-and-hold earns
$`\mu^2/(\gamma\sigma^2)`$. Their ratio is $`(s_0^2+R^2)/(s_0^2(1-R^2))`$, which gives
both parts of (2.1). $`\square`$

`ctml.evaluation.ct_sharpe`, `ct_return_gain` implement (2.1).

---

## 3. Both CT restrictions are projections onto convex cones

**Lemma 1.**
(a) CT2 is the Euclidean projection of the forecast onto the cone $`[0,\infty)`$:
$`\max(f,0) = \arg\min_{g\ge 0}|g-f|`$.
(b) CT1 is the least-squares projection of the OLS fit onto the cone of fits
$`\{a + b x : s\,b \ge 0\}`$ in the in-sample norm.

*Proof.* (a) is immediate. (b) $`\min_{a,b}\sum_t (r_{t+1}-a-bx_t)^2`$ s.t. $`s b\ge0`$
is a convex quadratic program; if the unconstrained $`\hat b`$ satisfies the
constraint it is the solution, otherwise the constraint binds, $`b=0`$, and the
optimal intercept is $`\bar r`$ — exactly CT1. Because
$`\sum_t(r-a-bx)^2 = \sum_t (r-\hat a-\hat b x)^2 + \sum_t\big((\hat a-a) + (\hat b - b)x\big)^2`$,
minimising the left side over the cone is projecting the fitted values. $`\square`$

This observation is the key to generalising CT: *any* economic restriction that
defines a closed convex set $`C`$ of admissible forecasts (or admissible regression
functions) can be imposed by projection, and the following inequality tells us
when it helps.

### Proposition 1 (a true restriction can only help)

Let $`C`$ be a closed convex subset of a Hilbert space with norm $`\lVert\cdot\rVert`$
and $`P_C`$ the metric projection. If $`m\in C`$, then for **every** forecast $`f`$

```math
\lVert P_C f - m\rVert^2 \;\le\; \lVert f - m\rVert^2 - \lVert f - P_C f\rVert^2 . \qquad (3.1)
```

*Proof.* The projection is characterised by $`\langle f-P_Cf,\, c - P_Cf\rangle\le 0`$
for all $`c\in C`$ (e.g. Bauschke and Combettes, 2017, Ch. 3). Take $`c=m`$ and expand
$`\lVert f-m\rVert^2 = \lVert f-P_Cf\rVert^2 + \lVert P_Cf-m\rVert^2 + 2\langle f-P_Cf, P_Cf-m\rangle`$;
the last term is $`\ge 0`$. $`\square`$

So if the theory is right in the sense encoded by $`C`$, the restricted forecast is
closer to the truth realisation by realisation, and the gain is at least the
squared distance the projection moved the forecast. Through (1.1), the expected
MSE (and $`R^2_{OS}`$) gain is at least $`\mathbb E\lVert f - P_Cf\rVert^2`$. If
$`m\notin C`$, (3.1) fails and the restriction can add bias; this is the whole
trade-off.

Two caveats matter in practice. (i) The inequality holds in the norm used for the
projection; we project each month's cross-section in the equal-weighted norm and
evaluate in the same norm. (ii) The constrained *fits* used by monotone boosting
(R4, R5) are greedy and are not projections of the unconstrained fit, so (3.1)
does not apply to them; their behaviour is a bias–variance question (Section 7).

![Projection geometry](../outputs/figures/02_projection_geometry.png)

### Corollary 1 (cones raise the correlation with the truth — and the Sharpe ratio)

Let $`C`$ be a closed convex **cone** ($`c\in C,\ \kappa\ge0 \Rightarrow \kappa c\in C`$),
$`m\in C`$ and $`\langle f,m\rangle>0`$. Then
$`\mathrm{corr}(P_Cf, m) \ge \mathrm{corr}(f,m)`$ (cosines; with demeaned
vectors these are correlations).

*Proof.* Projections onto cones are positively homogeneous: $`P_C(\kappa f)=\kappa P_C f`$.
Let $`\kappa^\star=\langle f,m\rangle/\lVert f\rVert^2>0`$ (best scaling of $`f`$). By (3.1),
$`\lVert \kappa^\star P_Cf - m\rVert^2 \le \lVert\kappa^\star f-m\rVert^2 = \lVert m\rVert^2(1-\rho_f^2)`$.
The best-scaled error of any $`g`$ is $`\lVert m\rVert^2(1-\rho_g^2)`$ and is no larger
than the error at $`\kappa^\star`$, so $`\rho_{P_Cf}^2\ge\rho_f^2`$; and the displayed bound
is $`<\lVert m\rVert^2`$, which forces $`\langle P_Cf,m\rangle>0`$. $`\square`$

Every restriction used in this project (CT2, sign cones, monotone classes, the
marginal cones of Section 5) is a cone, so the corollary applies to all of them.
Combined with Section 8, a higher correlation with the true expected return means
a higher Sharpe ratio of the forecast-weighted portfolio — the CT link between
$`R^2`$ and Sharpe ratios survives the move to many predictors.

### Corollary 2 (a test of the restriction itself)

Let $`r = m + \varepsilon`$ be the realised returns of the period after the forecast and
$`G = \lVert r - f\rVert^2 - \lVert r - P_Cf\rVert^2`$ the realised squared-error gain,
$`D = \lVert f-P_Cf\rVert^2`$ (known ex ante). Then
$`G - D = 2\langle P_Cf - f,\ r - P_Cf\rangle`$ and, if $`m\in C`$,
$`\mathbb E[G - D \mid f] \ge 0`$.

*Proof.* Expanding the squares gives the identity. Since $`f`$ and $`P_Cf`$ are known
before $`r`$ is realised, $`\mathbb E[G-D\mid f]=2\langle P_Cf-f,\,m-P_Cf\rangle`$, which
is $`\ge0`$ by the variational inequality $`\langle f-P_Cf,\,c-P_Cf\rangle\le0`$
($`c=m\in C`$) used in the proof of Proposition 1. $`\square`$

**Remark (soft restrictions).** For $`\alpha\in[0,1]`$ the partial projection
$`g_\alpha=(1-\alpha)f+\alpha P_Cf`$ also cannot hurt when $`m\in C`$: by convexity of
the squared norm, $`\lVert g_\alpha-m\rVert^2\le(1-\alpha)\lVert f-m\rVert^2+\alpha\lVert P_Cf-m\rVert^2\le\lVert f-m\rVert^2`$.
When the theory may be wrong, $`\alpha`$ can be chosen on a validation sample — a
cheap version of the soft restrictions of Pettenuzzo et al. (2014) and of the
bagged restrictions of Hillebrand, Lee and Medeiros. (The 50/50 blend of R5 and R6
in the ladder is a different object: R5 is a separately fitted model, not the
projection of R6.)

Interpretation for the two CT restrictions:

* CT2: $`G-D = 2\,r_{t+1}\,|f_t|\,\mathbf 1\{f_t<0\}`$. The restriction is rejected if
  returns are on average *negative* precisely when the model predicts a negative
  premium (weighted by how negative).
* Cross-sectional cones $`\{g:\langle g,a_j\rangle\ge0\}`$: with KKT multipliers
  $`\lambda_j\ge 0`$, $`P_Cf = f + \sum_j\lambda_j a_j`$ and complementary slackness gives
  $`G-D = 2\sum_j\lambda_j\langle a_j, r\rangle`$: twice the $`\lambda`$-weighted
  *realised return of the theory portfolios whose constraints bind*. "When the ML
  model bets against an anomaly, does the anomaly pay next month?"

A one-sided HAC $`t`$-test on the time series of $`G_t-D_t`$ is implemented in
`ctml.restrictions.restriction_test_terms` and used in experiments 3, 4 and 6.

---

## 4. What does "the theory sign" mean when there are many predictors?

The published evidence behind a JKP sign is (almost always) a **marginal**
statement: sort stocks on $`x_j`$ alone and the high-minus-low portfolio earns a
positive average return. A sign constraint inside a joint model is a **partial**
statement: holding every other characteristic fixed, a higher $`x_j`$ never lowers
the forecast. They coincide only in special cases.

**Lemma 2 (linear Gaussian case).** If $`m(x)=\beta'x`$ and $`x`$ has covariance $`\Sigma`$,
the marginal slope of $`m`$ on $`x_j`$ is $`b_j=(\Sigma\beta)_j/\Sigma_{jj} = \beta_j + \sum_{k\ne j}\beta_k\Sigma_{jk}/\Sigma_{jj}`$.

So the marginal sign is $`\mathrm{sign}(\beta_j + \text{spill-over})`$. With two
unit-variance predictors and $`\beta=(1,\beta_2)`$, the sort on $`x_2`$ is positive iff
$`\rho+\beta_2>0`$ (figure below). Both disagreements occur:

![Marginal vs partial sign](../outputs/figures/02_marginal_vs_partial.png)


* **sort right, partial wrong** ("hedge"): two value measures with $`\rho=0.8`$,
  $`\beta_2=-0.3`$: both sorts are positive, but holding measure A fixed a higher
  measure B is *worse*. A monotone constraint on B is then biased. The same algebra
  is the research update's two-factor portfolio: tangency weights $`\Sigma^{-1}\mu`$
  are partial coefficients of the SDF, premia $`\mu`$ are marginal (Section 9).
* **partial right, sort wrong** ("weak size"): a characteristic with a small
  positive partial effect that is negatively correlated with strong ones
  (signed size vs momentum, quality, low risk in JKP: $`-0.40, -0.30, -0.41`$) has a
  negative univariate premium. A marginal restriction is then biased.

Neither concept nests the other. A theory statement has to say which one it means;
the published sorts mean the marginal one.

---

## 5. Five translations of CT into a multivariate, nonlinear model

All five sets below are **closed convex cones** in the space of forecast
functions (or of forecast vectors for a month), so Corollaries 1–2 apply to their
projections.

| | restriction | set $`C`$ | what it says | implementation |
|---|---|---|---|---|
| $`C_{\text{part}}`$ | partial monotonicity | $`s_j f`$ non-decreasing in $`x_j`$ holding $`x_{-j}`$ | ceteris paribus sign, everywhere | LightGBM/XGBoost `monotone_constraints` (R5), additive version (R4) |
| $`C_{\text{dir}}`$ | theme-directional | $`f(x+\delta\,s_{g})\ge f(x)`$, $`\delta>0`$, for each theme $`g`$ | moving a stock up on *all* measures of a theme helps | reparametrisation (Lemma 4) + standard monotone constraint (rung T) |
| $`C_{\text{cov}}`$ | marginal sign (CT1 in the cross section) | $`\langle f, s_j(x_j-\bar x_j)\rangle\ge 0\ \forall j`$ | forecast's univariate FM slope has the theory sign | NNLS projection (P-cov) |
| $`C_{\text{spr}}`$ | factor premia $`\ge0`$ (CT2 on JKP factors) | $`\langle f, a^{\text{spr}}_j\rangle \ge 0`$, $`a^{\text{spr}}_j=s_j(\mathbf 1_{\text{top}}/w_{\text{top}}-\mathbf 1_{\text{bot}}/w_{\text{bot}})`$ | forecast premium of every signed tercile factor $`\ge 0`$ | NNLS projection (P-spr) |
| $`C_{\text{mono}}`$ | monotone sorts | quintile means of $`f`$ along each $`x_j`$ are $`s_j`$-monotone | the model's univariate sorts look like the papers' | Dykstra projection (P-mono) |

**Proposition 2 (CT1 = CT2 in the cross section).** The univariate cross-sectional
(Fama–MacBeth) slope of a forecast $`f`$ on characteristic $`j`$ is
$`\langle f, x_j-\bar x_j\rangle/\lVert x_j-\bar x_j\rVert^2`$, i.e. the forecast return of
the portfolio with weights $`\propto (x_j-\bar x_j)`$ (Fama, 1976). Requiring the slope
to have the theory sign (CT1) is requiring that portfolio's forecast premium to be
non-negative (CT2). *Proof.* Definition of the OLS slope. $`\square`$

So in the cross section both CT restrictions collapse into one family: *linear
inequality constraints on the forecast vector*, one per theory portfolio. The
projection onto $`\{g: A'Wg\ge 0\}`$ has the dual
$`\lambda^\star=\arg\min_{\lambda\ge0}\lVert f + A\lambda\rVert_W^2`$ (non-negative
least squares) and $`P_Cf = f + A\lambda^\star`$ (`restrictions.project_cone`): the
restricted forecast adds the smallest tilt toward each violated theory portfolio
that brings its forecast premium back to zero — CT1's "use the historical mean
(zero premium) when the sign is wrong", portfolio by portfolio.

**Lemma 3 (projection onto one monotone-sort constraint).** For
$`C_j=\{g:\ \text{bin means of } g \text{ along } x_j \text{ are monotone}\}`$,
$`P_{C_j}g = g - \mu_j(g) + \mathrm{iso}(\mu_j(g))`$ where $`\mu_j(g)`$ broadcasts the
bin means and iso is weighted isotonic regression of the bin means (bin weight =
bin mass). *Proof.* The constraint depends on $`g`$ only through its bin means, the
decomposition $`g = \mu_j(g) + (g-\mu_j(g))`$ is orthogonal, and the closest vector
with given bin means shifts every member of a bin equally. $`\square`$
The intersection over $`j`$ is computed with Dykstra's algorithm (Boyle and Dykstra,
1986), which converges to the projection onto the intersection.

**Lemma 4 (directional monotonicity by reparametrisation).** With oriented
characteristics $`z_j`$, theme score $`u_g=\frac1{|g|}\sum_{j\in g}z_j`$ and deviations
$`e_j = z_j-u_g`$, moving a stock by $`\delta`$ along the theme direction raises $`u_g`$ by
$`\delta`$ and leaves all $`e_j`$ unchanged. Hence "$`f`$ non-decreasing in $`u_g`$ holding
$`(u_{-g},e)`$ fixed" is equivalent to $`f\in C_{\text{dir}}`$. *Proof.* Direct
substitution. $`\square`$ Any library monotone constraint on $`u_g`$ alone therefore
imposes the theme's claim while leaving the model free to use differences between
measures of the same theme (hedges) and interactions.

---

## 6. "Paths first, join later" (the architecture in the email)

**Proposition 3.** Let $`\varphi_j:\mathbb R\to\mathbb R`$ be $`s_j`$-monotone and let
$`g:\mathbb R^p\to\mathbb R`$ be non-decreasing in each argument. Then
$`F(x)=g(\varphi_1(x_1),\dots,\varphi_p(x_p))\in C_{\text{part}}`$.
Conversely, if each $`\varphi_j`$ is strictly monotone and $`g`$ is a sum of regression
trees with monotone constraints, the class of such $`F`$ equals the class of
monotone-constrained tree ensembles on $`x`$ directly.

*Proof.* Composition of monotone maps. For the converse: a tree split
$`\varphi_j(x_j)\le c`$ is the split $`x_j \le \varphi_j^{-1}(c)`$ (or $`\ge`$ for
$`s_j=-1`$), so trees are invariant to strictly monotone input transformations, and
the monotone constraint carries over. $`\square`$

Consequences. With trees, the "paths" add nothing unless they *coarsen* the
inputs (isotonic paths with flat segments, R7) or the join is *restricted*
(additive: R4; non-negative linear: R7c). Any joiner that can produce gains beyond
the monotone ensemble R5 must be able to reverse some partial sign — the
"learner messes up the sign restriction" worry in the email is not a side effect,
it is the only source of extra flexibility. The way out is to change which sign
the theory constrains: keep the paths/joiner free and restrict the marginal or
directional behaviour ($`C_{\text{cov}}, C_{\text{spr}}, C_{\text{mono}}, C_{\text{dir}}`$).
For neural networks the same structure is the deep lattice network of You et al.
(2017) (calibrators = paths, monotone lattices = joiner).

![Paths first, join later](../outputs/figures/02_architecture.png)

---

## 7. How much can a sign restriction buy? Statistical complexity

Proposition 1 says when a restriction cannot hurt; how much it *helps* depends on
how much variance it removes, i.e. on the size of the cone.

* **Additive / univariate monotone** classes are small: isotonic least squares
  attains the rate $`n^{-2/3}`$ for the squared error, and adapts to piecewise
  constant truths with $`k`$ pieces at rate $`k\log(n)/n`$ (Chatterjee, Guntuboyina
  and Sen, 2015). Shape restrictions on additive components behave like strong
  regularisers — this is why R4 (additive + monotone) helps in small or noisy
  samples (experiments 1 and 3).
* **Fully multivariate monotone** classes are huge: the minimax rate of isotonic
  regression in $`d`$ dimensions is $`n^{-\min\{2/(d+2),1/d\}}`$ up to logs (Han, Wang,
  Chatterjee and Samworth, 2019) — essentially no regularisation once $`d`$ is large.
  Equivalently: a partial-sign restriction compares two stocks only if one
  dominates the other in *every* characteristic. With JKP correlations the share of
  comparable stock pairs is 11% at $`p=5`$, 0.9% at $`p=10`$, 0.005% at $`p=20`$ and zero
  in 20,000 draws for $`p\ge30`$ (figure at the end of this section). At the
  observed data points a 153-dimensional monotone constraint restricts almost
  nothing; in a boosted tree it bites only through the axis-aligned way trees
  extrapolate between data points (the split-level rule of Section 3 of
  `models/trees.py`), which is where its cost comes from.
* **Marginal cones** $`C_{\text{cov}}, C_{\text{spr}}`$ are finite intersections of
  half-spaces ($`p`$ constraints): at most $`p`$ directions are corrected. They cannot
  remove much variance, but they also cannot be biased when the published sorts
  are right.

The bias–variance logic of the research update — restrictions pay when variance
dominates (short samples, noisy targets, CT's 936 months) and cost when bias
dominates (millions of stock-months, Geertsema's large `min_child_samples`) — is
therefore sharpened: the *partial* restriction's variance reduction shrinks with
the number of interacting characteristics while its bias does not.

![Share of comparable stock pairs](../outputs/figures/02_partial_order_comparability.png)

---

## 8. From $`R^2`$ to Sharpe ratios in the cross section

Let the period's demeaned returns be $`r_i = m_i+\varepsilon_i`$, $`i=1..N`$, with
idiosyncratic $`\varepsilon_i`$ (variance $`\sigma^2`$) after the portfolio is made
factor-neutral, and trade $`w_i \propto f_i`$. Conditional on $`(f,m)`$:
$`\mathbb E[\pi]=\langle f,m\rangle`$, $`\mathrm{Var}(\pi)=\sigma^2\lVert f\rVert^2/N`$, so

```math
SR = \sqrt N\,\rho_{f,m}\,\frac{\lVert m\rVert}{\sigma}
\quad\Rightarrow\quad
SR^2 = N\,\frac{R^2_\star}{1-R^2_m}, \qquad (8.1)
```

where $`R^2_m = \lVert m\rVert^2/(\lVert m\rVert^2+\sigma^2)`$ is the infeasible $`R^2`$ and
$`R^2_\star=\rho^2_{f,m}R^2_m`$ the $`R^2`$ of the optimally scaled forecast. This is
CT's (2.1) with $`s_0=0`$ summed over $`N`$ independent bets — Grinold's (1989)
"fundamental law" $`IR = IC\sqrt{\text{breadth}}`$. It shows (i) why tiny
cross-sectional $`R^2`$s support large Sharpe ratios, (ii) why the effective breadth
(residual correlation, turnover) and not $`N`$ governs the realised number, and
(iii) via Corollary 1, that a true cone restriction raises $`\rho_{f,m}`$ and hence the
Sharpe ratio. `ctml.evaluation.fl_sharpe` implements (8.1).

![From R² to Sharpe ratios](../outputs/figures/02_r2_to_sharpe.png)

---

## 9. Non-negativity: weights or forecasts?

Theory signs JKP factors so that each *premium* $`\mu_j`$ is positive; it says
nothing about tangency weights $`w\propto\Sigma^{-1}\mu`$, which are partial
(multiple-regression) coefficients of the SDF. A non-negative-weight constraint is
therefore *not* implied by theory: it rules out hedges between correlated factors
(two factors with $`\mu=(0.5,0.3)`$, unit volatilities and correlation 0.9 have
tangency weights $`(0.61,-0.39)`$ at unit gross and Sharpe ratio 0.61; with $`w\ge0`$
the Sharpe ratio falls to 0.50). The faithful translation of CT2 is a
restriction on the premia, $`\mu\ge 0`$, after which weights are unrestricted. The
weight constraint can still *help* out of sample for a different reason — it acts
like shrinkage of the covariance matrix (Jagannathan and Ma, 2003) — so whether W+
beats the unconstrained tangency portfolio is an empirical question about
estimation error, not a test of theory (experiment 5).

**In which metric?** With true premia $`\mu_0`$ and covariance $`\Sigma`$, the tangency
portfolio built from a premium estimate $`m`$, $`w=\Sigma^{-1}m`$, has Sharpe ratio

```math
SR(m)=\frac{\mu_0'\Sigma^{-1}m}{\sqrt{m'\Sigma^{-1}m}}=\lVert\mu_0\rVert_{\Sigma^{-1}}\cos_{\Sigma^{-1}}(m,\mu_0).
```

**Proposition 4.** Let $`\hat\mu`$ be any premium estimate with
$`\langle\hat\mu,\mu_0\rangle_{\Sigma^{-1}}>0`$ and
$`m^\star=\arg\min_{m\ge0}(m-\hat\mu)'\Sigma^{-1}(m-\hat\mu)`$. If $`\mu_0\ge0`$ then
$`SR(m^\star)\ge SR(\hat\mu)`$. Substituting $`m=\Sigma w`$, the problem is mean–variance
subject to non-negative *implied* premia $`\Sigma w\ge0`$ (reverse optimisation),
not to non-negative weights.

*Proof.* Corollary 1 in the Hilbert space $`(\mathbb R^n,\langle\cdot,\cdot\rangle_{\Sigma^{-1}})`$
with the cone $`\{m\ge0\}`$. $`\square`$

Coordinate-wise truncation $`\max(\hat\mu,0)`$ is the *Euclidean* projection and has
no such guarantee: in 1,947 random draws with $`\mu_0\ge0`$ ($`n=10`$) it lowered the
population Sharpe ratio in 2.0% of cases (average gain +0.26), the $`\Sigma^{-1}`$
projection in none (average gain +0.22) — a worst-case guarantee rather than a
better average. On the JKP factors the difference is large (experiment 5).
Implemented in `restrictions.tangency_premia_nonneg`; the long-only tangency
portfolio is computed exactly as an NNLS problem in `tangency_long_only`.

---

## 10. Neural networks

The same cones can be imposed by network architecture. The full treatment, with the
literature, training details and evidence, is [NEURAL_NETS.md](NEURAL_NETS.md); the
formal statements are:

* **Lemma N1 (monotone by construction).** Non-decreasing activations, non-negative
  weights on the restricted inputs in the first layer and non-negative weights in
  every later layer give a network that is non-decreasing in every restricted input,
  for every value of the free inputs. Seed averages of such networks and $`\max(f,0)`$
  stay in the cone; a blend with an unrestricted network does not.
* **Lemma N2 (convexity trap).** If, in addition, all activations are convex (ReLU),
  the network is convex in its inputs and cannot fit a concave or S-shaped monotone
  effect. Mixed convex, concave and saturated units avoid this (Runje and
  Shankaranarayana, 2023).
* **Lemma N3 (Lipschitz construction).** If $`|g(x)-g(y)|\le\lambda\lVert x-y\rVert_1`$,
  then $`f=g+\lambda\sum_{j\in M}z_j`$ is non-decreasing in every $`z_j`$, $`j\in M`$
  (Nolte et al., 2023). Norm-capped weights with MaxMin units give the bound.
* **Expressiveness.** Monotone additive paths (N2) span the additive isotone class.
  Min–max networks are universal within the monotone cone (Sill, 1998) and its partial
  version (Daniels and Velikova, 2010), and mixed-unit networks like N3 are universal for
  monotone functions (Runje and Shankaranarayana, 2023). Paths followed by a monotone
  joiner (NP) stay in $`C_{\text{part}}`$ (Proposition 3) and, since monotone calibrators
  can approximate the identity, represent at least what the joiner can. A *partially*
  monotone universal approximator on theme coordinates is dense in $`C_{\text{dir}}`$
  (Lemma 4); whether NT's mixed-unit network qualifies depends on whether Runje and
  Shankaranarayana's theorem covers partial monotonicity, which we could not verify.
* **Post-processing.** Proposition 1 does not depend on how $`f`$ was produced, so every
  projection (P-cov, P-spr, P-mono, CT2) applies to a network forecast with the same
  guarantee. CT2 *inside* the training loss is a different estimator, not a projection.

---

## 11. Summary

| restriction | cone? | contains $`m`$ when | variance removed | bias risk | where it sits in the code |
|---|---|---|---|---|---|
| CT2 (premium $`\ge0`$) | yes | conditional premia are non-negative | moderate (only when the forecast is negative) | conditional premia can be negative (e.g. momentum crashes) | `ct_truncate`, `+ct2` models |
| partial monotone (R5) | yes | every ceteris-paribus effect has the theory sign everywhere | small for large $`p`$ | hedges, interactions | `lgbm_params('mono')` |
| additive + monotone (R4) | yes | $`m`$ additive with monotone components | large | interactions, hedges | `lgbm_params('additive_mono')` |
| theme-directional (T) | yes | theme composites help, holding within-theme spreads fixed | moderate | cross-theme interactions | `theme_coordinates` |
| marginal cov / spread (P) | yes | univariate sorts have the theory sign | small ($`\le p`$ directions) | weak premia correlated with strong ones (weak size) | `project_cone` |
| monotone sorts (P-mono) | yes | univariate sorts are monotone | small–moderate | non-monotone sorts | `project_marginal_monotone` |
| $`w\ge0`$ in the tangency portfolio | yes (in weights) | never implied by theory | covariance shrinkage | hedges | `tangency_long_only` |
| premia $`\ge0`$ in the $`\Sigma^{-1}`$ metric (Prop. 4) | yes | all premia non-negative | small | negative premia | `tangency_premia_nonneg` |
