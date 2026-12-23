# Theory as a prior: what does economics add to a machine that learns from returns?

Many published predictors are combined by machine learning into one portfolio. Which economic knowledge improves it out of sample, and in which form
should it enter: as a constraint, as a prior, or as a starting model that the machine corrects?

**Short answer**

| | |
|---|---|
| Sign restrictions | mostly repair a bad covariance matrix. Random signs help too. With a good covariance matrix they stop helping. |
| Theory as a prior, 20 years of data | adds nothing (Sharpe difference -0.003, 95% interval -0.03 to 0.03 on US data) |
| Theory as a prior, 3 to 5 years of data | adds 0.13 to 0.17 to the Sharpe ratio of ridge, random-sign priors do not |
| When to expect a gain | when the "unlearned share" is large. It is computed from the estimation window alone |
| Why | the published sign is a summary of older returns, so it is not news to a machine that has the data |
| Bigger models | random features, boosted trees and a neural network do not change the answer. A transformer gains 0.26 from theory (t = 2.4), but not after correcting for the number of models tried |

![signs](outputs/figures/1_sign_constraint_or_shrinkage.png)
![windows](outputs/figures/2_value_of_theory_by_window.png)

## Where to find what

| | |
|---|---|
| Report | `report/report.pdf`, source `report/report.tex` |
| Walk through the code, step by step, with explanations | `notebooks/walkthrough.ipynb` |
| Theory with proofs | `docs/THEORY.md` |
| The machine learning methods in simple words | `docs/METHODS_EXPLAINED.md` |
| Plan written before the first estimate, and every later change | `docs/PLAN.md` |
| Data, checks, fingerprints | `docs/DATA.md` |
| Questions of a critical supervisor | `docs/SUPERVISOR_REVIEW.md` |
| Literature | `docs/LITERATURE.md`, `references.bib` |
| First phase (sign restrictions) | `archive_sign_restrictions/` |

## Run it

```bash
pip install -e ".[ml,dev]"
python scripts/00_get_data.py --jkp "/path/to/[world]_[all_factors]_[monthly]_[vw_cap].csv"
python -m pytest -q tests
python scripts/01_replicate_kns.py            # published benchmark from the authors' files
python scripts/02_main_test.py                # main out-of-sample test
python scripts/03_main_tables.py
python scripts/04_simulation.py 60            # covariance estimates, known truth
python scripts/04b_simulation_mechanism.py 60
python scripts/05_mechanism.py                # windows, placebos, robustness
python scripts/06_stock_level.py features     # then: trees, mlp 5, transformer 3
python scripts/07_review_checks.py
python scripts/07b_stock_summary.py
python scripts/08_figures.py
```

Set `OMP_NUM_THREADS=1` when two scripts run at the same time. The factor-level part takes about ten minutes on two cores, the transformer about an hour.

`notebooks/theory_as_prior_wrds_colab.ipynb` runs the stock-level models on the JKP panel from WRDS. It has been tested on made-up files only.

## Code

| File | Content |
|---|---|
| `src/theoryprior/estimators.py` | ridge, theory prior, hierarchical prior, empirical Bayes, covariance repair, residual learning, fine-tuning |
| `src/theoryprior/backtest.py` | real-time backtest, random-sign placebo |
| `src/theoryprior/inference.py` | Sharpe ratio tests, block bootstrap, Holm |
| `src/theoryprior/stock.py`, `nets.py` | random features, neural network, transformer |
| `src/theoryprior/debiased.py` | debiased Sharpe ratio of Barendse and Cheng (2026) |
| `tests/` | every formula against brute force or known truth, no look-ahead |
