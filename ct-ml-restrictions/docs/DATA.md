# Data

## 1. Public JKP factor data (used in experiments 2, 4, 5)

Source: the public S3 bucket behind [jkpfactors.com](https://jkpfactors.com),
`https://jkpfactors.s3.amazonaws.com` (no login). Downloaded by
`scripts/00_download_public_data.py` into `data/raw/` (git-ignored):

| file | content |
|---|---|
| `[usa]_[all_factors]_[monthly]_[vw_cap].zip` | 153 US factor returns, capped value weights, 1926-01 .. 2024-12 (vintage Feb 2025) |
| `[usa]_[all_factors]_[monthly]_[ew].zip`, `[vw]` | same, equal / value weights |
| `[usa]_[all_themes]_[monthly]_[vw_cap].zip` | 13 theme (cluster) returns |
| `[usa]_[mkt]_[monthly]_[vw_cap].zip`, `market_returns.csv` | market returns (all countries) |
| `Documentation.pdf` | JKP documentation (factor construction, Table 9 = signs and clusters) |
| `factor_details.xlsx` | from `github.com/bkelly-lab/jkp-data` (`src/jkp/data/resources/`), the file the project notebook already uses |

Facts checked on the files (not assumed):

* **Returns are already signed.** `ret` is the high-minus-low tercile return times
  the published sign (`direction`): e.g. asset growth (`at_gr1`, sign −1) has mean
  +0.23%/month, market equity (sign −1) +0.18%/month. 136 of 153 factors have a
  positive full-sample mean.
* **Construction.** Terciles with non-micro (above NYSE 20th percentile)
  breakpoints, one-month holding period, capped value weights (Documentation §2).
* **Themes.** A theme return is the equal-weighted mean of its signed factors.
  `factor_details.xlsx` carries the older 7-group HXZ classification, not the 13
  JKP themes, and parsing Table 9 of the PDF mis-assigns 4 factors (page-break
  artefacts). The exact membership was recovered by regressing
  `theme_return × n_factors` on the 153 factor returns over the full history:
  coefficients are 0/1 to 1e-14 (`public_jkp.theme_membership`). Result shipped in
  `src/ctml/data/resources/jkp_factor_meta.csv` (theme counts: accruals 6, debt
  issuance 7, investment 22, low leverage 11, low risk 18, momentum 8, profit
  growth 12, profitability 11, quality 17, seasonality 12, short-term reversal 6,
  size 5, value 18).
* **Publication years.** Parsed from the citation; 11 JKP-constructed variants
  have no citation and are dated 2021 (the JKP working paper). 142 dated; 131 of
  them were published after 1990.

## 2. JKP stock-level panel (experiment 6; needs WRDS)

`contrib.global_factor`, US, the four standard screens (`common=1`, `exch_main=1`,
`primary_sec=1`, `obs_main=1`), 1926–2025, 153 characteristics + `ret_exc_lead1m`,
`me`, `size_grp`, `permno`. About 4.1 million stock-months. Preparation follows
the project notebook: within-month percentile ranks; target
$`y=\arctan(z)`$ with $`z`$ the within-month z-score of next month's excess return;
development sample = target months before 2011, holdout from 2011 in its own file.
Code: `src/ctml/data/wrds_jkp.py`, run book: `docs/WRDS_RUNBOOK.md`.

## 3. Goyal–Welch predictors (optional)

The time-series replication of CT uses the Goyal–Welch file
(`PredictorData20xx.xlsx`, Amit Goyal's website). That host was not reachable
from the environment that produced this repository; drop the file into
`data/raw/` and `public_jkp.welch_goyal()` will read it.

## 4. Synthetic data

* `ctml.data.synthetic.Simulator` — Monte Carlo panels with a known conditional
  mean, JKP-calibrated theme correlations (experiment 3).
* `ctml.data.wrds_jkp.synthetic_raw` — a fake panel in the exact WRDS schema with
  real characteristic names, signs and themes, used only to test experiment 6.
