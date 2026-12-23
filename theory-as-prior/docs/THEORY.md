# Theory

Every statement below has a numerical check in `tests/`. The name of the test is given at the end of each part.

## Setup

There are $N$ predictors. Predictor $i$ gives a long-short return, signed so that a positive mean is what the published
paper claims, and scaled to unit volatility. In month $t$ the returns are $F_t$, with mean $\mu$ and covariance matrix
$\Sigma$. The portfolio with the highest Sharpe ratio is $w=\Sigma^{-1}\mu$. We see $T$ months, with sample mean $\hat\mu$.

$$\hat\mu\mid w\sim N\left(\Sigma w,\ \tfrac1T\Sigma\right)$$

The theory portfolio $w_0=(1,\dots,1)'$ holds every published predictor on its published side with the same risk.

$$w=c\,w_0+u,\qquad u\sim N(0,\sigma^2I)$$

The number $c$ says how much of the truth is the theory portfolio. The number $\sigma$ says how far the truth may be from it.

**Why the prior is put on $w$ and not on $\mu$.** A prior $u\sim N(0,\sigma^2 I)$ on weights is a prior
$\mu\sim N(c\Sigma w_0,\sigma^2\Sigma^2)$ on means. High means are then only plausible for portfolios with high risk. That is
the absence of near-arbitrage of Kozak, Nagel and Santosh (2020), who use exactly this prior with $c=0$.

## 1. Prior, residual learning and fine-tuning are one estimator

**Posterior mean.** With $\gamma=1/(T\sigma^2)$, Gaussian conditioning gives

$$\hat w = c\,w_0+\sigma^2\Sigma\left(\sigma^2\Sigma^2+\tfrac1T\Sigma\right)^{-1}(\hat\mu-c\Sigma w_0)
        = c\,w_0+(\Sigma+\gamma I)^{-1}(\hat\mu-c\,\Sigma w_0)$$

Read from right to left: take the average returns, subtract what the theory portfolio already explains, run a ridge
regression on what is left, add the theory portfolio back. So the **prior mean is residual learning**.

**The iteration of Francke and van de Minne (2024).** They fit the structural model, train the machine on its
residuals, refit the structural model on what the machine leaves, and repeat. In this setting the loss is

$$L(c,u)=\frac1T\sum_t\left(1-(c\,w_0+u)'F_t\right)^2+\gamma\,u'u$$

and each step minimises $L$ over one block while the other is fixed. With $M=\frac1T\sum_tF_tF_t'$

$$c_{k+1}=\frac{w_0'(\hat\mu-Mu_k)}{w_0'Mw_0},\qquad u_{k+1}=(M+\gamma I)^{-1}(\hat\mu-c_{k+1}Mw_0)$$

Substituting the second line into the first, the error in $c$ is multiplied in every round by

$$\rho=\frac{w_0'M(M+\gamma I)^{-1}Mw_0}{w_0'Mw_0}<1$$

because all eigenvalues of $(M+\gamma I)^{-1}M$ lie below one. The iteration converges to the joint minimum, which is the
formula above with $M$ in place of $\Sigma$.

**Fine-tuning (transfer learning).** Start gradient descent on the loss at $c\,w_0$, step size $\eta$, and stop after $k$
steps. In the direction of an eigenvector of $M$ with eigenvalue $d$, the share of the distance between theory and data
that has been travelled is

$$s_{\text{fine-tune}}(d)=1-(1-\eta d)^k\qquad\text{against}\qquad s_{\text{ridge}}(d)=\frac{d}{d+\gamma}$$

Both start at zero for $d=0$ and rise towards one. Stopping early and shrinking are the same thing with a slightly different
curve. So "theory as a prior", "theory first, machine on the residual" and "train on theory, fine-tune on data" are not three
competing ideas. They differ in convenience.

*Tests: `test_posterior_mean_brute_force`, `test_three_literatures_one_estimator`, `test_fine_tuning_is_ridge_like`.*

## 2. When theory helps

Take any fixed truth $w$ and compare the theory-anchored portfolio with plain ridge at the same penalty. With expected
utility $U(\hat w)=\hat w'\mu-\frac12\hat w'\Sigma\hat w$

$$U(\hat w)=\tfrac12w'\Sigma w-\tfrac12(\hat w-w)'\Sigma(\hat w-w)$$

Both estimators have the same noise term. Their bias is $-\gamma(\Sigma+\gamma I)^{-1}w$ for ridge and
$-\gamma(\Sigma+\gamma I)^{-1}(w-c\,w_0)$ for the anchored one. Hence, with $Q=\gamma^2\Sigma(\Sigma+\gamma I)^{-2}$

$$E[U(\text{anchored})]-E[U(\text{ridge})]=\tfrac12\left[w'Qw-(w-c\,w_0)'Q(w-c\,w_0)\right]$$

Three consequences:

* **It helps if and only if** $0<c<2\,\dfrac{w'Qw_0}{w_0'Qw_0}$. Theory needs to point roughly the right way, it does not need
  to be right. The best $c$ gives a gain of $\frac12 w'Qw\cdot\cos^2_Q(w,w_0)$: what ridge misses, times how well theory is
  aligned with the truth.
* **It fades fast.** $Q$ is of order $\gamma^2=1/(T\sigma^2)^2$. The gain falls like $1/T^2$, while estimation noise falls like
  $1/T$. With enough data theory is not wrong, it is redundant.
* **What matters is what the data have not learned.** The share of the theory portfolio that ridge has not yet learned is

$$\varphi=\frac{w_0'Qw_0}{w_0'\Sigma w_0}\in[0,1]$$

  It can be computed before any out-of-sample return is seen. If $\varphi$ is close to zero, theory cannot help.

*Test: `test_gain_formula`.*

## 3. A sign constraint on weights is not the theory

The literature says that a predictor earns a positive premium, $\mu_i>0$. The constraint used in practice says that its weight
is positive, $w_i>0$. These differ as soon as predictors are correlated. With equal correlation $\rho$ among $N$ predictors

$$w_i\ \propto\ \mu_i-\frac{\rho N}{1+\rho(N-1)}\,\bar\mu$$

For many predictors the fraction goes to one, so $w_i>0$ requires $\mu_i>\bar\mu$: a predictor needs an *above-average* premium
to get a positive weight. **Even if every published sign is right, about half of the best weights are negative**, because a
weak predictor is useful as a hedge for a strong one that it moves with. The constraint $w\ge0$ forbids those hedges. It is a
statement about the portfolio, not about the economics.

Why it can still help: Jagannathan and Ma (2003) show that a no-short-sale constraint acts like shrinking the covariance matrix.
If the covariance matrix is badly estimated, any constraint that keeps weights small helps, whether or not it is economically
right. The experiment with random signs separates the two.

*Test: `test_equicorrelation_signs`.*

## 4. Why the published sign may contain no new information

The published sign of predictor $i$ is the sign of its average return in the original sample. If the estimation window
contains that sample, the sign is a function of data the machine already has, so for the posterior distribution

$$p(\mu\mid\text{window},\ \text{sign})=p(\mu\mid\text{window})$$

If the window starts after the original sample, the sign is information from outside the window. It is then one bit about
older data. This predicts that (i) signs help with short windows and not with long ones, and (ii) older returns used directly
do at least as well as published signs. Both can be tested.

## 5. Two details that decide whether any of this works

**Covariance matrix.** With $N$ close to $T$ the small sample eigenvalues are far too small. A portfolio that looks riskless
in the window then gets a huge weight, and the likelihood reads its average return as a huge Sharpe ratio. The eigenvalues are
therefore replaced by the variance that each eigenvector portfolio had in months not used to compute it.

**Tuning.** $c$ and $\sigma^2$ are estimated by marginal likelihood. In principal components, with $z=Q'\hat\mu$, $a=Q'w_0$ and
eigenvalues $d_j$

$$z_j\sim N\left(c\,d_ja_j,\ \tfrac{d_j}{T}+\sigma^2d_j^2\right)$$

For given $\sigma^2$ the best $c$ is a weighted regression coefficient, so only $\sigma^2$ needs a numerical search. The
$z$-statistic of $c$ tests, inside the window, whether the published direction carries information beyond no near-arbitrage.
