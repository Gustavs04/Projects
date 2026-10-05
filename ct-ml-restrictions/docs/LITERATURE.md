# Literature — what each paper establishes and how this project uses it

Entries were checked against the publisher/indexing record (journal, volume,
pages) during the project; items marked † could not be verified from this
environment and should be checked before submission. BibTeX: `docs/references.bib`.

## A. Economic restrictions on return forecasts (time series)

| paper | what it shows | used for |
|---|---|---|
| **Campbell & Thompson (2008)**, *RFS* 21(4), 1509–1531 | Out of sample, predictive regressions beat the historical average once the slope sign (CT1) and a non-negative premium forecast (CT2) are imposed; maps $`R^2_{OS}`$ into Sharpe-ratio / utility gains, $`s_1^2=(s_0^2+R^2)/(1-R^2)`$. | The two restrictions we generalise; the $`R^2\to`$Sharpe mapping (THEORY §2, §8); experiment 4 replicates CT on JKP factors. |
| **Welch & Goyal (2008)**, *RFS* 21(4), 1455–1508; **Goyal, Welch & Zafirov (2024)**, *RFS* 37(11), 3490–3557 | Most equity-premium predictors fail out of sample against the historical average. | The benchmark CT answer; loader for the predictor file (`public_jkp.welch_goyal`). |
| **Rapach, Strauss & Zhou (2010)**, *RFS* 23(2), 821–862 | Equal-weight combinations of univariate forecasts are stable and beat the HA. | R2 / TS-CT combine CT-filtered univariate forecasts equally. |
| **Pettenuzzo, Timmermann & Valkanov (2014)**, *JFE* 114(3), 517–553 | Bayesian imposition of non-negative premia and of bounds on the conditional Sharpe ratio; constraints reduce parameter uncertainty and improve OOS performance, the Sharpe bound most. | Shows restrictions can be imposed on the *distribution* (soft) rather than by truncation; motivates the Sharpe-ratio-bound / ridge-SDF variant in experiment 5 and the "soft restriction" discussion. |
| **Hillebrand, Lee & Medeiros**, "Bagging constrained equity premium predictors" (working paper, 2012/2014)† | CT constraints are hard thresholds; bagging smooths them and lowers asymptotic MSE further. | Discussion: smoothing / soft versions of the restrictions (limitations §). |
| **Lee, Tu & Ullah (2014)**, *J. Econometrics* 182(1), 196–210 | Nonparametric / semiparametric predictive regressions under monotonicity constraints (via bagging) improve equity-premium forecasts. | Closest precedent for *monotone nonlinear* return prediction; single-predictor setting. |
| **Li, Li, Lyu & Yu (2025)**, *RFS* 38(10), 3086–3116 | A conservative constant slope dominates the HA in theory and data (lower bias, same variance). | Another "economic prior on the slope" device; related to shrinkage toward the restricted model. |
| Zhang et al. (2019), *Int. Rev. Financial Analysis*; Pan, Pettenuzzo & Wang (2020), *J. Empirical Finance*† | Alternative constraint devices (truncating extreme forecasts; constraining the predictor). | Context: the family of "economic constraint" methods. |

## B. Machine learning and the cross-section

| paper | what it shows | used for |
|---|---|---|
| **Gu, Kelly & Xiu (2020)**, *RFS* 33(5), 2223–2273 | Trees and neural nets beat linear models for stock returns; gains from nonlinear interactions; small monthly $`R^2`$ but large Sharpe ratios. | The ML benchmark class; the small-$`R^2`$/large-Sharpe pattern (THEORY §8). |
| **Jensen, Kelly & Pedersen (2023)**, *JF* 78(5), 2465–2518 | 153 factors, signed by the original papers, grouped into 13 themes; most replicate. | Data (signs, themes, factor returns); the meaning of "theory sign". |
| **Hellum, Jensen, Kelly & Pedersen (2025)**, "The power of the common task framework", SSRN 5242901 | Argues for a common-task framework (shared data, metric, leaderboard) in asset pricing; JKP data as the platform. | The setting the professor points to; XGBoost/LightGBM leaderboard models. |
| Geertsema (2026)† | LightGBM on JKP ranks with an arctan-z target and a tangency-minus-GMV portfolio (as implemented in the project notebook). | R6 baseline specification (`MODES` in experiment 6). |
| **Avramov, Cheng & Metzker (2023)**, *Management Science* 69(5), 2587–2619 | ML profits concentrate in hard-to-arbitrage stocks and volatile states; excluding microcaps/distressed firms or adding costs erodes them. | "Economic restrictions" in a different sense (investability); size-group breakdown in experiment 6. |
| **Freyberger, Neuhierl & Weber (2020)**, *RFS* 33(5), 2326–2377 | Adaptive group LASSO on additive nonparametric characteristic effects: many characteristics are redundant; nonlinearity matters. | Evidence that additive (GAM-type) models capture much of the cross-section — R3/R4. |
| **Kozak, Nagel & Santosh (2020)**, *JFE* 135(2), 271–292 | An economically motivated prior (bounded Sharpe ratios, shrink low-variance PCs) makes high-dimensional SDF estimation robust. | Cross-sectional analogue of a Sharpe-ratio bound; ridge-SDF variant in experiment 5. |
| **Kelly, Malamud & Zhou (2024)**, *JF* 79(1), 459–503 | Complex (over-parameterised) models can raise out-of-sample Sharpe ratios even with tiny/negative $`R^2`$. | Caveat: MSE gains and Sharpe gains need not coincide; why we report both. |
| Chen, Pelger & Zhu (2024), *Management Science* 70(2), 714–750 | Deep SDF with no-arbitrage conditions. | Economic restrictions inside a neural net (moment conditions rather than signs). |

## C. Anomalies, factor timing and publication effects

| paper | what it shows | used for |
|---|---|---|
| **McLean & Pontiff (2016)**, *JF* 71(1), 5–32 | Anomaly returns fall ~26% out of sample and ~58% after publication. | Post-sample / post-publication predictors (sign −) in experiment 4; look-ahead discussion (signs known only after publication). |
| **Gupta & Kelly (2019)**, *J. Portfolio Management* 45(3), 13–36 | Factor returns are positively autocorrelated; time-series factor momentum works across 65 factors. | Signed predictor (+) for factor timing. |
| **Ehsani & Linnainmaa (2022)**, *JF* 77(3), 1877–1919 | Factors earn 6 bp/month after a losing year vs 51 bp after a winning year; momentum times other factors. | Signed predictor (+). |
| Moreira & Muir (2017), *JF* 72(4), 1611–1644 | Volatility-managed factors: expected returns do not rise one-for-one with volatility. | Volatility predictor left unsigned. |
| Haddad, Kozak & Santosh (2020), *RFS* 33(5), 1980–2018 | Factor premia are predictable from valuation spreads of PC portfolios. | Extension (needs stock data): spread-based predictors for experiment 4. |
| Daniel & Moskowitz (2016), *JFE* 122(2), 221–247 | Momentum's conditional premium is negative in panic states. | Why CT2 ("premium ≥ 0 always") can be biased for factors. |
| Harvey, Liu & Zhu (2016), *RFS* 29(1), 5–68 | Multiple-testing hurdles for factors. | Context for sign reliability. |

## D. Portfolios and covariance

| paper | what it shows | used for |
|---|---|---|
| **Jagannathan & Ma (2003)**, *JF* 58(4), 1651–1683 | Imposing no-short-sale constraints is equivalent to shrinking large covariance entries; "wrong" constraints can reduce risk. | Why $`w\ge0`$ can help or hurt for reasons unrelated to theory (THEORY §9, experiment 5). |
| Ledoit & Wolf (2004), *J. Multivariate Analysis* 88(2), 365–411 | Shrinkage of the sample covariance to a scaled identity. | Covariance in experiment 5 and Geertsema's portfolio. |
| Ledoit & Wolf (2008), *J. Empirical Finance* 15(5), 850–859 | HAC test for Sharpe-ratio differences. | `evaluation.sharpe_diff`. |
| DeMiguel, Garlappi & Uppal (2009), *RFS* 22(5), 1915–1953 | 1/N is hard to beat out of sample. | 1/N benchmark. |
| Fama (1976), *Foundations of Finance*; Grinold (1989), *J. Portfolio Management* 15(3), 30–37 | Cross-sectional regression slopes are portfolio returns; IR = IC·√breadth. | Proposition 2 (CT1 = CT2 in the cross-section); THEORY §8. |

## E. Forecast evaluation

Clark & West (2007), *J. Econometrics* 138(1), 291–311 (nested-model MSPE test);
Diebold & Mariano (1995), *JBES* 13(3), 253–263; Newey & West (1987),
*Econometrica* 55(3), 703–708.

## F. Monotone machine learning and shape-restricted statistics

| paper | what it shows | used for |
|---|---|---|
| Chen & Guestrin (2016), KDD; Ke et al. (2017), NeurIPS | XGBoost, LightGBM. | Implementations. |
| **Auguste, Malory & Smirnov (2020)**, arXiv:2011.00986 | Greedy monotone splitting is far from optimal; the "intermediate"/"advanced" methods implemented in LightGBM reduce the loss of monotone trees. | Methods compared in the tree audit. LightGBM GitHub issues #3621, #5358, #6155 report violations with `advanced`; we reproduce and attribute them to missing-value handling. |
| **You, Ding, Canini, Pfeifer & Gupta (2017)**, NeurIPS 30 | Deep lattice networks: per-feature monotone calibrators → monotone lattice layers; partial monotonicity with guarantees. | Neural-net version of the professor's "paths then join" (THEORY §6). |
| Gupta et al. (2016), *JMLR* 17; Sill (1998), NeurIPS | Monotone calibrated lattices; monotonic networks. | Same. |
| Lou, Caruana, Gehrke & Hooker (2013), KDD | GA²M: additive models plus selected pairwise interactions. | Middle ground between R4 and R6 (extension). |
| Friedman (2001), *Ann. Statist.* 29(5); Goldstein et al. (2015), *JCGS* 24(1) | Partial dependence; ICE curves. | Violation-share diagnostic. |
| **Chatterjee, Guntuboyina & Sen (2015)**, *Ann. Statist.* 43(4), 1774–1800 | Isotonic LSE risk between $`\log n/n`$ (flat truth) and $`n^{-2/3}`$; adaptive. | Why additive monotone restrictions regularise strongly (THEORY §7). |
| **Han, Wang, Chatterjee & Samworth (2019)**, *Ann. Statist.* 47(5), 2440–2471 | Minimax rate of isotonic regression in $`d`$ dimensions $`n^{-\min\{2/(d+2),1/d\}}`$. | Why multivariate monotone restrictions regularise weakly when $`p`$ is large. |
| Guntuboyina & Sen (2018), *Statistical Science* 33(4), 568–594 | Survey of shape-restricted regression. | Background. |
| Bauschke & Combettes (2017), Springer, 2nd ed.; Boyle & Dykstra (1986), *Lecture Notes in Statistics* 37 | Projections onto convex sets; Dykstra's algorithm for intersections. | Proposition 1; `project_marginal_monotone`. |

## G. Neural networks and economic restrictions

Verified through publisher, proceedings or index pages (the research log of each
entry, including what could not be verified, is summarised in `docs/NEURAL_NETS.md`
and in the notes of `references.bib`; entries marked † still need a detail checked).

**Networks for returns**

| paper | what it shows | used for |
|---|---|---|
| **Gu, Kelly & Xiu (2020)**, *RFS* 33(5), 2223–2273 | NN1–NN5 (32 … 32-16-8-4-2 ReLU), L1 penalty, Adam, early stopping, batch normalisation, 10-seed ensembles; NN3 has the best monthly stock R² (0.40%); gains come from interactions. | N0 is NN3; training recipe (`docs/NEURAL_NETS.md` §6). |
| Gu, Kelly & Xiu (2021), *J. Econometrics* 222(1), 429–450 | Conditional autoencoder: betas from a characteristic network, factors from managed portfolios; no-arbitrage built into the architecture. | Economic structure imposed by architecture (as in this project). |
| Chen, Pelger & Zhu (2024), *Management Science* 70(2), 714–750 | SDF network estimated through no-arbitrage moment conditions (GAN); beats return-forecasting networks out of sample. | Restrictions inside the loss rather than on the forecast. |
| Bianchi, Büchner & Tamoni (2021), *RFS* 34(2), 1046–1089 | Bond risk premia: trees and networks find strong predictability; networks that process groups of predictors (forward rates, macro groups) in separate sub-networks joined at the output are among the architectures compared.† | Finance precedent for "paths first, join later". |
| Feng, He, Polson & Xu (2024), *JFQA* 59(7), 3001–3036 | Deep characteristics are sorted into long–short factors inside the network. | Sorting as a network layer (marginal-sign view). |
| Avramov, Cheng & Metzker (2023), *Management Science* 69(5), 2587–2619 | Network profits concentrate in microcaps and distressed firms and fade with costs. | Interpreting stock-level network gains. |
| Kelly, Malamud & Zhou (2024), *JF* 79(1), 459–503; Nagel (2025), NBER WP 34104 | Complex random-feature timing strategies become long-only (CT2-like) without imposing it; Nagel shows the forecast is then volatility-timed momentum. | Why learned CT2-like behaviour is not evidence for the theory (§5). |
| Li & Tsiakas (2017), *J. Financial Markets* 36, 56–75 | Slope-sign and non-negative-forecast constraints combined with shrinkage in a kitchen-sink premium regression give statistically and economically significant out-of-sample predictability. | CT with many predictors, linear benchmark. |
| Dugas, Bengio, Bélisle, Nadeau & Garcia (2009), *JMLR* 10, 1239–1262 | A class built from softplus and sigmoid units with exp-positive weights is monotone (and convex in chosen inputs) and universal, on compact domains, for Lipschitz functions with these shape properties; softplus outputs are universal for positive functions. Option pricing. | The softplus version of CT2 (§5); an early economic application. |
| Garcia & Gençay (2000), *J. Econometrics* 94, 93–115; Aït-Sahalia & Duarte (2003), *J. Econometrics* 116, 9–47 | Homogeneity hints and shape restrictions (monotone, convex) make nonparametric option pricing work in small samples. | Precedents for shape restrictions in finance. |

**Monotone and structured networks**

| paper | what it shows | used for |
|---|---|---|
| Sill (1998), NeurIPS 10; Sill & Abu-Mostafa (1997), NeurIPS 9 | Min–max networks with positive weights are monotone and universal for monotone functions; "monotonicity hints" are a soft penalty. | Lemma N1; NS. |
| Daniels & Velikova (2010), *IEEE TNN* 21(6), 906–917 | Generalise min–max monotone networks to partially monotone functions (universality claimed; theorem not checked in the full text†). | Partial monotonicity with free inputs (N3). |
| **Runje & Shankaranarayana (2023)**, ICML, PMLR 202, 29338–29353 | Non-negative weights with ReLU give only convex functions; mixing the activation, its point reflection and a saturated version restores universality. | N2, N3, NT, NP use this construction (Lemma N2). |
| **Nolte, Kitouni & Williams (2023)**, ICLR | f = g + λ Σ x_j with g λ-Lipschitz in the ℓ1 norm is monotone, with slopes in [0, 2λ] on restricted inputs; with GroupSort networks the class is dense in such functions. | N3L (Lemma N3). |
| Anil, Lucas & Grosse (2019), ICML | GroupSort (MaxMin) activations with norm-constrained weights approximate Lipschitz functions. | The activation of N3L. |
| Igel (2024), ICML, PMLR 235, 20908–20923 | Hard min–max networks get stuck (silent units); smooth min–max fixes it. | Why we use mixed units, not min–max. |
| Wehenkel & Louppe (2019), NeurIPS 32, 1543–1553; Kim & Lee (2024), ICLR | Monotone networks as integrals of positive networks (monotone up to quadrature error); scalable monotone networks with monotone, free and merging units. | Alternatives not run. |
| Sartor, Sinigaglia & Susto (2025), ICML; Mikulincer & Reichman (2022), NeurIPS 35; Bakaev, Brunck, Hertrich, Reichman & Yehudayoff (2025), arXiv:2505.06169 | Non-negative weights with activations saturating on alternating sides are universal for monotone functions; depth 4 suffices for monotone threshold networks (size can blow up); non-negative ReLU networks cannot even approximate the maximum of their inputs. | Expressiveness of N3 and the convexity trap (Lemma N2). |
| **You et al. (2017)**, NeurIPS 30; Gupta et al. (2016), *JMLR* 17; Milani Fard et al. (2016), NeurIPS 29 | Calibrators + monotone lattices (deep lattice networks); ensembles of small lattices. | NP; Proposition 3. |
| **Agarwal et al. (2021)**, NeurIPS 34, 4699–4711; Chang, Caruana & Goldenberg (2022), ICLR; Radenovic, Dubey & Mahajan (2022), NeurIPS 35 | Neural additive models (one sub-network per feature); NODE-GAM; neural basis models. | N1, N2. |
| Yang, Zhang & Sudjianto (2021), *Pattern Recognition* 120; Tsang, Cheng & Liu (2018), ICLR; Enouen & Liu (2022), NeurIPS 35 | Additive networks with selected interactions (GAMI-Net); detecting interactions from weights; sparse interaction additive networks. | Extensions between N2 and N3. |
| Chen & Ye (2022), ICAIF; Chen & Ye (2023), ICML, PMLR 202 | Monotone NAMs for credit scoring; individual vs pairwise monotonicity. | Regulated-finance precedent. |
| Amos, Xu & Kolter (2017), ICML, PMLR 70, 146–155; Hoedt & Klambauer (2023), NeurIPS 36 | Non-negative weights + convex activations give convex networks; initialisation for non-negative weights. | Lemma N2; our initialisation. |
| Liu, Han, Zhang & Liu (2020), NeurIPS 33; Sivaraman et al. (2020), NeurIPS 33; Gupta et al. (2019), arXiv:1909.10662; Monteiro et al. (2022), UAI, PMLR 180 | Certifying monotonicity by MILP; counterexample-guided monotone envelopes; gradient penalties and where to evaluate them. | Soft rung NS and its limits (§3). |

**Shape-restricted statistics used by the network chapter**

| paper | what it shows | used for |
|---|---|---|
| Mammen & Yu (2007), IMS Lecture Notes 55, 179–195 | Additive isotone regression: each component as good as with the others known (oracle). | Why N2/R4 regularise strongly. |
| Mammen (1991), *Ann. Statist.* 19(2), 724–740† | Smoothing-then-isotonising and isotonising-then-smoothing are first-order equivalent; with the truth's slope bounded away from zero, both match the plain smoother to first order. | Gains from restrictions are finite-sample (§4). |
| Chernozhukov, Fernández-Val & Galichon (2009), *Biometrika*†; Chen, Chernozhukov, Fernández-Val, Kostyshak & Luo (2021), *JMLR* 22(220) | Rearrangement and shape-enforcing operators improve any estimate of a shape-restricted function, including ML estimates; "range" = CT2. | Model-agnostic post-processing (§4). |
| Chetverikov, Santos & Shaikh (2018), *Annual Review of Economics* 10, 31–63; Fang & Seo (2021), *Econometrica* 89(5), 2439–2458 | Econometrics of shape restrictions; projection-based tests of convex-cone restrictions. | The restriction test in a broader frame. |
| Schmidt-Hieber (2020), *Ann. Statist.* 48(4), 1875–1897; Farrell, Liang & Misra (2021), *Econometrica* 89(1), 181–213 | Convergence rates of deep ReLU least squares. | No analogue for monotone networks (limitation). |

## H. What is new here (claims to defend)

1. CT1 and CT2 are both convex projections; in the cross-section they coincide as
   linear inequality constraints on the forecast vector (one per theory portfolio).
   We have not found this formulation in the CT literature.
2. The projection inequality yields a pointwise MSE guarantee, a correlation /
   Sharpe guarantee for cone restrictions, and a *test of the restriction* whose
   statistic is the realised return of the anomalies the model bets against.
3. The distinction between marginal and partial theory signs explains why
   monotone constraints are nearly free in additive models and costly with
   interactions, and the reverse "weak size" case shows marginal restrictions are
   not universally safe either.
4. Tree implementation facts: the "paths then join" architecture spans the same
   class as monotone trees; LightGBM's advanced/intermediate methods leak with
   missing values.
5. The same ladder built from networks (monotone by construction, theme-directional
   through the reparametrisation, projections after any network), with the convexity
   trap and the Lipschitz prior as the practical pitfalls.

Claims 1–2 rest on textbook convex analysis; their novelty is the application.
A full literature search on SSRN/Google Scholar (not reachable from this
environment) should confirm there is no prior statement before submission.
