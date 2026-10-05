# One-page brief for the supervisor meeting

**Question.** Can Campbell–Thompson's two restrictions (CT1: slope has the theory
sign; CT2: forecast premium ≥ 0) be imposed on ML models with many interacting
predictors (LightGBM/XGBoost), do they help, and is there a smarter way?

**Answer in six points.**

1. Both CT restrictions are *projections onto convex cones*. If the truth satisfies
   the restriction, projecting any forecast onto it lowers the squared error in
   every period by at least the distance moved and cannot lower the correlation
   with the truth (hence not the Sharpe ratio). The same inequality gives a test of
   the restriction: realised gain − distance moved = 2 × the next-period return of
   the theory portfolios the model bets against.
2. In the cross-section CT1 = CT2: a univariate cross-sectional slope *is* a
   long-short portfolio return. So "respect the sign of every anomaly" is 153
   linear inequalities on the month's forecast vector — an NNLS projection that keeps
   all interactions (P-cov / P-spr).
3. Published signs are *marginal* (sorts); tree monotone constraints are *partial*
   (ceteris paribus). In the JKP factors 50 of the 138 positive-premium factors get a
   negative tangency weight, 53 a negative alpha against their own theme. That is why
   R5 (monotone + interactions) loses to R6 while R3 ≈ R4 (additive). With many
   interacting characteristics a partial constraint removes little variance (two
   stocks are ordered in all of 20 characteristics with probability 5e-5) but adds bias.
4. "Paths first, join later" with a sign-preserving joiner spans exactly the monotone
   tree class (Prop. 3): any extra flexibility must break a partial sign. The way out
   is to restrict marginal behaviour (projections) or theme directions (rung T).
5. Portfolio non-negativity: theory signs premia, not weights. The CT-consistent
   restriction is on implied premia in the Σ⁻¹ metric (Prop. 4); w ≥ 0 is a statistical
   regulariser whose effect flips with the setup (helped here, hurt in the update).
6. Neural networks (the professor's suggestion) can impose every rung by construction:
   non-negative weights after restricted inputs (partial sign with interactions),
   monotone additive paths, a Lipschitz construction, theme coordinates; projections
   and CT2 apply after any network. Pitfalls: non-negative weights + ReLU only fit
   convex shapes (mixed units fix it); CT2 inside the loss is not the CT2 projection.
   Details: `docs/NEURAL_NETS.md`. Evidence: the network ladder reproduces the tree
   ladder on the same simulated panels, and on the factor premia CT2 turns unstable
   networks into the best forecasters (monotone network + CT2: R²_OS 1.13%).

**Evidence produced (public JKP data + simulation).**

| | result |
|---|---|
| CT on 153 JKP factor premia, 1975–2024 (capped VW) | R²_OS vs HA: 0.08% → 0.14% (CT1) → **0.42%** (CT1+CT2), CW t 2.3; 82% of factors positive. Equal-weighted factors: 0.8% with or without the restrictions |
| CT2 in 8 multivariate models | VW: raises R²_OS of all 8, also post-publication; EW: helps the unrestricted models, *hurts* the monotone ones (CT2 test t ≈ −2.2 post-publication) — restrictions are substitutes; no single gain significant |
| CT2 test, 1975–1999 vs 2000–2024 | negative early (premia sometimes negative), positive later |
| Monotone (partial) constraints, factor timing | VW: help LightGBM, hurt XGBoost; EW: help every tree model |
| Factor portfolio (153 factors, 1990–2024) | tangency 1.67; w ≥ 0 1.82; truncated μ 1.50; Σ⁻¹-projected μ 1.64; ridge SDF 1.92 |
| Tree audit | LightGBM `advanced` (and sometimes `intermediate`) leak monotonicity with NaN; `basic`/XGBoost exact |
| Monte Carlo (6 DGPs × right/wrong partial/marginal signs, 5 reps) | partial monotone: big gains with little data, losses once interactions reverse signs (crossover); theme-directional most robust; 50/50 blend best insurance; marginal projections ≈ 0 when sorts right, very costly when wrong; the restriction test flags exactly those cells |
| Same Monte Carlo with neural networks (first 3 of the 5 reps, same panels) | same pattern as trees: restricted-minus-free gains have the same sign in 32/33 (partial monotone), all (additive monotone, blend, P-cov) and 23/29 (theme-directional) cells with non-negligible gains; hard networks monotone up to float rounding; networks beat their tree analogues on average on these smooth truths |
| Networks on the 153 factors | free network R²_OS −2.1% (2.1% in 1975–1999, −4.0% after 2000, like pooled OLS); + CT2 0.62%; monotone + CT2 **1.13%** (best of all models, CW t 3.9; best tree + CT2 0.52%); CT2 significant post-publication for 3 of 5 networks (DM t −2.7 to −3.4), via shrinking large negative forecasts; CT2 inside the loss: about equal for the free network, worse for the monotone one; timed portfolios still below the HA portfolio |

**What needs WRDS (ready to run).** `notebooks/stock_ladder_wrds_colab.ipynb`: the
ladder R1–R7 + T, X5/X6, P-cov/P-spr/P-mono, blend, restriction test, exact audit,
`es` (early-stopping) benchmark, sign-source robustness, locked holdout, and (section
6b) the network rungs. The repository is private: the notebook's first cell explains
the one-time GitHub-token setup in Colab Secrets.

**Questions for the supervisor.**

* Which sign does the theory paper mean for each characteristic — the sort or the
  partial effect with controls? (`factor_details.xlsx` has a `controls` column.)
* Should the paper target the stock-level ladder (needs the WRDS run) or the cleaner
  factor-premium setting (all public), or both?
* Sharpe-ratio angle: Prop. 4 / Corollary 1 tie restrictions to Sharpe ratios
  directly — worth developing toward the Sharpe-ratio papers?
* Soft versions (partial projections tuned on validation; Bayesian as in
  Pettenuzzo–Timmermann–Valkanov) as the next step?
