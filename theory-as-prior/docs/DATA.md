# Data: source, use, checks

No data file is stored in the repository. `scripts/00_get_data.py` downloads the public files and checks them against the
fingerprints below.

| | What | Where from | Used for |
|---|---|---|---|
| D1 | Monthly long-short returns of 212 US stock predictors, 1926-2025, each long the published side, built as in the original papers (Chen and Zimmermann) | Official documentation and code: github.com/OpenSourceAP/CrossSection. The return file itself was taken from a public GitHub copy of the official release (`peter-ilyin-1812/ese4020-factor-timing`), because the official download sits on Google Drive | main test |
| D2 | 50 US anomaly portfolios, daily and monthly, 1963-2017 | Authors' replication files, github.com/serhiykozak/SCS | replication, second test |
| D3 | 153 factors, world, capped value weights, 1926-2025 (Jensen, Kelly and Pedersen) | jkpfactors.com, files you uploaded; signs from github.com/bkelly-lab/jkp-data | third test |
| D4 | 1,207 US stocks, 93 characteristics, 1998-2019 (Coqueret and Guida) | github.com/shokru/mlfactor.github.io | comparing machine learning models |
| D5 | JKP stock panel | WRDS, yearly files already on your Drive | notebook is ready, not run |

## Checks done

**D1, because the return file is a copy.** All 212 names match the official documentation. 98.6% of the predictors have a
positive average return in the sample of the original paper, 95% have a t-statistic above 1.5, and the rank correlation with
the t-statistics in the official documentation is 0.64. The average return falls from 0.69% a month in the original samples to
0.31% after publication, in line with McLean and Pontiff (2016). A corrupted or relabelled file would fail these checks. Still,
before a paper is submitted the official file should be downloaded and compared.

**D2 against D1.** 35 of the 50 anomalies have a counterpart in D1. The two sources agree on the publication year for 34 of them
(value: 1985 against 1980). Signed returns are positively correlated for 32 of the 35 (composite issuance only 0.01). The three exceptions:
growth in long-term net operating assets (-0.25), where the two sources use opposite signs, asset turnover (0.00), where one uses the level and the other the change, and beta, next point.

**A sign that looks wrong in D1.** The Frazzini-Pedersen beta is documented with a positive sign, although the paper claims that low
beta earns more after adjusting for risk. The file is used as it is; flipping the sign changes nothing (`robustness.csv`).

**D3.** The signs in the two official JKP files are identical. A factor counts only when both legs hold at least ten stocks. Eleven factors have no
citation and are treated as published in 2023.

**D4 has survivorship bias.** Almost no stock leaves the panel before 2016 and the average stock earns 1.27% a month. The levels of
Sharpe ratios on this panel mean nothing. Returns are measured against the average stock of the month, which removes the common part of the bias, and
201 monthly returns above 100% are cut to 100%.

## No look-ahead

* A predictor enters in January of the year after publication, and only with a full return history in the window.
* Scaling, covariance matrix, penalty, prior strength and decay ratio use the window only.
* `tests/test_backtest.py::test_no_look_ahead` replaces all returns from 2005 on by random numbers and checks that nothing before
  2005 and no weight set in January 2005 changes.
* What cannot be removed: databases are revised, so returns computed today for 1995 are not exactly what an investor saw in 1995.

## How independent are the three tests?

Not very. All three contain US stocks. The equal-weighted theory portfolios of D1, D2 and D3 have correlations of 0.67 to 0.87, the
learned portfolios 0.25 to 0.47 (`independence.csv`). They are three views on related data, not three independent replications.

## Fingerprints (SHA-256) and versions

```
fc01df25d4383153cb3ae9e0dd730cc34b6d15a5207abeff09f34beda45bca58  cz/PredictorLSretWide.parquet
0ceb11020c2138c2477b732948beaac2e67ccaad8428753e3a79af2bb5ea0178  cz/SignalDoc.csv
7bbd6a778d36c0506db54b8f6e9f07fa6073607b3d1c26dec219766380dd857d  cz/SignalsTheoryChecked.csv
c6940d8231d38147788af08fa4ec601eae65ab8c0941e8bcf742ad2d7e474ef8  kns/managed_portfolios_anom_50.csv
27799b2e79571c0e4939a34da9ac0d5fad30d71ab7c81be7102742c73dbb9cef  kns/managed_portfolios_anom_d_50.csv
ec6da55d283652b69b56f3ec9c9cf808b6c344bd3cdadcff97787495d95dd79d  kns/F-F_Momentum_Factor_daily.csv
fe59b633ea69de8bfb356a389b458b6a35f9ef821c46f354ffb14d8dc4ef2d12  kns/F-F_Research_Data_5_Factors_2x3_daily.csv
b30d1eb30e53b91f019554f8cd38264e31547d9bd18c19ba2b07fc69b6acc461  jkp/[world]_[all_factors]_[monthly]_[vw_cap].csv
4c579e4dcb93eed0897941d8f5f84e9cc784a2d3fc696be68a29a24e68206141  jkp/factor_details.xlsx
eb561b24eeae60de9c3f335f0d388dcd1ed9b04243790aef3ce88d616a44b774  stock/data_ml.RData
```

Commits: OpenSourceAP/CrossSection 9f05339, serhiykozak/SCS f0959e9, chenandrewy/flex-mining ffc5c53, peter-ilyin-1812/ese4020-factor-timing 2ae5087.
