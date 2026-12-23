# Literature and what this project takes from it

"(not read in full)" marks papers where only the abstract, a summary or parts were read for this project. Read them before
citing a detail.

## Combining econometrics with machine learning

* [Francke and van de Minne 2024](https://doi.org/10.1111/1540-6229.12483), *Real Estate Economics*. Property prices. A structural
  model first (a random effects model with time and location trends), machine learning on its residual, refit, repeat. The
  combination has an out-of-sample error of 0.109, against 0.139 for the neural network alone and 0.147 for the
  econometric model alone. **Taken from it:** the form "structural model first" and the iteration, which section 1 of
  `THEORY.md` shows to be the same as a prior mean.
* [Chen, Cheng, Liu and Tang 2026](https://www.nber.org/papers/w34713), *Teaching Economics to the Machines*, NBER. Option pricing. The network is first trained on
  data simulated from an economic model, then fine-tuned on real prices. Theory helps most in small samples and unstable
  markets, and a bad theory can hurt. **Taken from it:** fine-tuning as a third form, and the prediction about small samples.
* [Fessler and Kasy 2019](https://doi.org/10.1162/rest_a_00795) (not read in full), *REStat*. Shrink an unrestricted estimate towards the restriction implied by
  theory instead of imposing it, with the amount chosen by the data. **Taken from it:** the general principle.
* [Grammig, Hanenberg, Schlag and Sönksen 2025](https://doi.org/10.1093/jjfinec/nbaf005) (not read in full), *JFEC*. Theory-based against machine-learned stock risk premia;
  combining them by learning the errors of the theory-based model is promising.

## Economic restrictions in asset pricing

* [Campbell and Thompson 2008](https://doi.org/10.1093/rfs/hhm055) (not read in full), *RFS*. Sign restrictions rescue forecasts from a single noisy predictor. The
  starting point of the first phase.
* [Kozak, Nagel and Santosh 2020](https://doi.org/10.1016/j.jfineco.2019.06.008), *JFE*. No near-arbitrage as a prior: ridge on SDF weights. **Taken from it:** the benchmark model, replicated
  from the authors' own files in `scripts/01_replicate_kns.py`. Their prior mean is zero; ours is the theory portfolio.
* [Pástor 2000](https://doi.org/10.1111/0022-1082.00204) (not read in full), *JF*. An asset pricing model as the prior mean of a portfolio problem. The oldest relative of our anchor.
* [Jagannathan and Ma 2003](https://doi.org/10.1111/1540-6261.00580) (not read in full), *JF*. Why imposing wrong constraints helps: a no-short-sale constraint works like
  shrinking the covariance matrix. **Taken from it:** the question whether sign restrictions are economics or shrinkage.
* [McLean and Pontiff 2016](https://doi.org/10.1111/jofi.12365) (not read in full), *JF*. Predictor returns fall after publication. Used in A-D.
* [Jensen, Kelly and Pedersen 2023](https://doi.org/10.1111/jofi.13249) (not read in full), *JF*. World factor data with signs and themes; hierarchical shrinkage across
  related factors. Used for D3 and the idea of A-H.
* [Chen and Zimmermann 2022](https://doi.org/10.1561/104.00000112) (not read in full), *Critical Finance Review*. The US predictor data (D1). The explanations risk, mispricing and
  none come from the public code of Chen, Lopez-Lira and Zimmermann, *Does Peer-Reviewed Research Help Predict Stock Returns?* (not read in full).

## Machine learning models used at stock level

* [Gu, Kelly and Xiu 2020](https://doi.org/10.1093/rfs/hhaa009) (not read in full), *RFS*. The standard comparison of machine learning models for returns. Our small network follows
  their architecture.
* [Kelly, Malamud and Zhou 2024](https://doi.org/10.1111/jofi.13298) (not read in full), *JF*, and Didisheim, Ke, Kelly and Malamud, *APT or AIPT?*, NBER w33012 (not read in full). Models with far more
  parameters than months can work better, shown with random Fourier features.
* Kelly, Kuznetsov, Malamud and Xu 2025, *Artificial Intelligence Asset Pricing Models*, NBER w33351 (not read in full). A transformer in the pricing kernel.

## Inference

* [Ledoit and Wolf 2008](https://doi.org/10.1016/j.jempfin.2008.03.002) (not read in full), *Journal of Empirical Finance*. Test for the difference of two Sharpe ratios.
* [Barendse and Cheng 2026](https://arxiv.org/abs/2611.29747), *Sharpe Ratio Inference after Machine Learning*. Corrects the Sharpe ratio for the error in the machine-learned
  forecast. Implemented in `src/theoryprior/debiased.py` from the paper's formulas and tested on known truth; the authors' own code was not available.
* [Ledoit and Wolf 2020](https://doi.org/10.1214/19-AOS1921) (not read in full), *Annals of Statistics*, and [Abadir, Distaso and Zikes](https://doi.org/10.2139/ssrn.1907266) (not read in full). Two ways to repair the eigenvalues of
  a sample covariance matrix. The second is used.
* [Britten-Jones 1999](https://doi.org/10.1111/0022-1082.00120) (not read in full), *JF*. Best portfolio weights as a regression, the loss of all stock-level models.

## Related work found late, to read before a paper is written

Bruno et al. 2026 on q-theory signs in machine learning; Niu et al. 2026, arXiv 2611.25420, on fine-tuning under economic
restrictions; Peng et al. 2026 on residual learning in asset pricing; Cao et al. 2026 on structure-informed networks. All
seen as abstracts only. They show that the topic is active, and that a claim to be the first to combine theory and machine
learning in asset pricing would be wrong.
