# The project as a critical supervisor would read it

Each point: the question, the answer, and what was done about it.

## Logic

**"You found nothing. Why is that a result?"** A zero with an interval of plus or minus 0.03 in Sharpe ratio is informative, and the reason is identified: the formula says that theory can only add what the data have
not taught yet, and with 240 months that share is 0.1% to 1.7%. The same formula predicts where the answer changes, and it does.

**"Is the prior too weak to matter?"** No. The likelihood gives theory about half of the prior squared Sharpe ratio on US data, and the test of c = 0 has an average z of 4. The portfolio is the same because the machine finds the
same direction alone.

**"Ridge is a straw man in short windows."** Partly true, and now in the report. At 60 months on US data, ridge is worse than Markowitz with the repaired covariance matrix. *Added:* the comparison with Markowitz in every window. The gain is then 0.14 with
p = 0.06, not 0.17 with p below 0.001.

**"The sign constraint wins on the 50 anomalies."** 0.52 against 0.29, t = 1.4. With the same leverage and no signs the free portfolio gets 0.40, and the difference is again not significant. Random signs give 0.30 on average. This is the one place where the published signs might
help as a constraint; the data cannot decide it.

**"You say published signs are old data. Then why do they beat random signs?"** Because old data are informative. The claim is not that signs are useless, it is that they are redundant once the machine has the data.

**"Decay should help. Why does it hurt?"** The correction cuts the premia of recently published predictors relative to old ones. *Checked:* in their first five years after publication predictors have an average Sharpe ratio of 0.33, those older than fifteen years 0.22, and within the same year the difference is not significant (t = 0.2). The assumption behind the correction does not hold here (`outputs/tables/age_since_publication.csv`). A general fall of all premia would not change the weights at all, only the leverage.

## Statistics

**"You changed the covariance matrix until it worked."** Changed twice. Criterion: realised against planned volatility and a simulation with known truth, not the comparison being tested. All three runs are in `outputs/tables`. The main conclusion is the same in all three.

**"Many tests."** One primary hypothesis. Five secondary ones with Holm correction. The rest is marked exploratory.

**"Three data sets, three confirmations?"** No. Correlations of 0.67 to 0.87 between the theory portfolios. *Added* to the report. The pooled test uses the joint time series, so the overlap is in its standard error.

**"21 cells and a rank correlation of 0.89 are not 21 independent points."** Correct. Windows overlap and data sets overlap. No p-value is given for that reason.

**"Does the code look into the future?"** Test: all returns from 2005 on are replaced by noise, nothing before changes. The universe, the scaling and the tuning use the window only.

**"Short windows with more predictors than months?"** The final check found that the covariance estimate then depended on an arbitrary choice inside the eigenvalue routine. *Fixed*, with a test. Numbers moved in the second decimal.

**"The transformer gains from theory with t = 2.4. Why not celebrate?"** It is one of eight model comparisons (corrected p = 0.14), on 123 months of a biased panel, with three random starts per model. It fits the story, which is a reason to be more careful. The WRDS run decides.

## Data

**"Why trust a GitHub copy?"** Because it can be checked: names, signs, in-sample t-statistics and the fall after publication match the official documentation and the literature. It must still be replaced by the official file before submission.

**"A Sharpe ratio of 3.5?"** Before costs, many small stocks, equal weights, 11 dollars of positions per dollar. With 20 basis points a month per dollar of position it is 1.35. The world factors with capped value weights give 1.86 before costs and nothing at 20 basis points. The report compares models, it does not offer a strategy.

**"The stock panel is biased."** Yes. It is only used to compare models on the same stocks, returns are measured against the average stock, and the report says so at the figure. The real test needs WRDS.

## Novelty

**"What is new?"** Honestly: the prior itself is a small extension of Kozak, Nagel and Santosh (a non-zero mean), and others work on theory plus machine learning right now. New, as far as the search went: (1) random signs as a placebo for economic restrictions, (2) the unlearned share as a check
before the test, (3) the comparison of published signs with older returns, (4) the observation that prior, residual learning and fine-tuning are one estimator in this setting. A proper literature search on these four points is needed before claiming them.

## Still open

1. WRDS stock panel: code ready, not run.
2. Official US file.
3. Costs at stock level inside each long-short portfolio are unknown for the factor data.
4. A theory from outside the return data. This is the test that the conclusions ask for.
5. Emerging markets or new predictors as a setting with truly little data.
