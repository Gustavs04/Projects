# ct-ml-restrictions

**Campbell–Thompson economic restrictions in multivariate machine-learning return
forecasts — theory, code and evidence on the JKP data.**

Research-assistant project (UvA). Question from the supervisor: Campbell and
Thompson (2008) improve return forecasts by imposing two restrictions from
economic theory — the slope must have the theoretically expected sign (CT1) and the
forecast premium must be non-negative (CT2). How can these restrictions be imposed
on models with many interacting predictors (XGBoost, LightGBM, neural nets), do
they still help, and is there a smarter way?

| | |
|---|---|
| Paper (draft, 34 pp.) | PDF [`paper/paper.pdf`](paper/paper.pdf) · [`paper/paper.md`](paper/paper.md) · Word [`paper/paper.docx`](paper/paper.docx) · LaTeX [`paper/paper.tex`](paper/paper.tex) |
| One-page brief for the supervisor | [`docs/BRIEF.md`](docs/BRIEF.md) |
| Theory with proofs | [`docs/THEORY.md`](docs/THEORY.md) |
| Plain-language guide | [`docs/INTUITION_GUIDE.md`](docs/INTUITION_GUIDE.md) |
| Everything tried, incl. failures | [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md) |
| Literature (verified references) | [`docs/LITERATURE.md`](docs/LITERATURE.md), [`docs/references.bib`](docs/references.bib) |
| Data notes | [`docs/DATA.md`](docs/DATA.md) |
| Running the stock-level study on WRDS | [`docs/WRDS_RUNBOOK.md`](docs/WRDS_RUNBOOK.md), [`notebooks/stock_ladder_wrds_colab.ipynb`](notebooks/stock_ladder_wrds_colab.ipynb) |

## Main points

1. **Both CT restrictions are projections onto convex cones.** If the truth satisfies
   the restriction, projecting *any* forecast onto it lowers the squared error in
   every period, by at least the distance moved, and (for cones) raises the
   correlation with the true expected return — hence the Sharpe ratio. This gives a
   **test of the restriction**: the realised gain minus the distance moved equals
   the next-period return of the theory portfolios the model was betting against.
2. **In the cross-section, CT1 and CT2 coincide.** A univariate cross-sectional
   slope is a long-short portfolio return, so "the forecast's slope on value is
   positive" and "the forecast premium of the value factor is non-negative" are the
   same linear constraint on the forecast vector — one per published anomaly. The
   projection is a small NNLS problem per month and keeps every interaction.
3. **"The theory sign" must be read as marginal, not partial.** Published signs come
   from univariate sorts; LightGBM/XGBoost monotone constraints impose ceteris-paribus
   signs. In the JKP factors, 50 of the 138 factors with a positive premium get a
   negative tangency weight and 53 have a negative alpha against their own
   theme-mates. Monotone constraints are biased exactly there; the reverse case
   (weak, correlated size premium: partial right, sort wrong) also exists.
4. **Partial sign constraints regularise little when predictors interact.** With
   JKP correlations, two stocks are ordered in all of 20 characteristics with
   probability 5e-5; a 153-dimensional monotone constraint compares almost no pairs
   of real stocks. In additive models it is a strong regulariser and nearly free.
5. **The "paths first, join later" architecture** (one sign-restricted path per
   predictor, then a joiner) spans the same function class as monotone trees when
   the joiner is monotone; any extra flexibility requires breaking a partial sign.
   The way out is to restrict marginal or theme-directional behaviour instead.
6. **Software:** LightGBM's `advanced` (and occasionally `intermediate`) monotone
   method leaks with missing values; `basic` and XGBoost were exact in every test.

Evidence (all reproducible here except experiment 6):

* **Experiment 1** (trees): exact audit; two-value-measure toy and a bias–variance
  sweep — restrictions win when data are scarce/noisy and lose when data are
  plentiful and the partial sign is wrong.
* **Experiment 3** (Monte Carlo, JKP-calibrated correlations, 6 DGPs covering every
  combination of right/wrong partial and marginal signs, 5 replications): partial
  monotonicity shows the bias–variance crossover (+0.17 R² vs the truth with 24
  months, −0.10 with 384 months when interactions reverse signs); the
  theme-directional restriction is the most robust; a 50/50 blend is the best
  insurance; marginal projections change nothing when the published sorts are right
  and cost 0.1–0.9 when they are wrong — exactly where the restriction test is
  negative.
* **Experiment 4** (153 JKP factors, 1975–2024): for capped value-weighted factors
  CT replicates on factor premia — per-factor CT regressions go from R²_OS +0.08%
  (raw) to +0.42% with CT1+CT2 — and CT2 improves every multivariate model (e.g.
  pooled OLS −2.98% → +0.29%), also post-publication. Equal-weighted factors are
  more predictable (0.8%), the literal CT restrictions add nothing there, CT2 still
  helps every *unrestricted* model but hurts already-monotone ones (the restriction
  test rejects, t ≈ −2.2): restrictions are substitutes. No single gain is
  significant on its own.
* **Experiment 5** (portfolio): non-negativity on weights vs on forecasts.
* **Experiment 6** (stock level, WRDS): code and notebook ready; to be run with WRDS
  access.
* **Experiment 7** (equity premium, Goyal–Welch predictors — the thesis setting with
  many predictors): ready; needs the Goyal–Welch file.

## Layout

```
src/ctml/            package
  restrictions.py    CT1/CT2, cone projections (NNLS, Dykstra), theme coordinates, restriction test
  ladder.py          the restriction ladder R1–R7, T, X5/X6 and projections (shared by sim and WRDS run)
  models/            linear (ridge, CT combination, sign-LS), trees (specs + exact audit), isotonic join
  evaluation.py      R2_OS, Clark–West, DM, Sharpe tests, CT and fundamental-law mappings
  data/              public JKP (S3), WRDS pull/prep, synthetic panels; resources/jkp_factor_meta.csv
  plotting.py        figure style, tree renderer (no graphviz)
scripts/             00 download · 01 tree mechanics (+01b missing-value audit) · 02 theory figures
                     03 Monte Carlo (+03b figures) · 04 CT on JKP factors (--weighting ew for robustness)
                     05 factor portfolio non-negativity · 06 WRDS stock ladder
                     07 thesis setting: CT on the equity premium with the Goyal–Welch predictors
                        (needs PredictorData20xx.xlsx in data/raw/; tested with --synthetic)
outputs/figures      all figures used in the paper
outputs/tables       all tables (csv)
tests/               unit tests (projection inequality, feasibility, QP cross-check, Dykstra, theme coordinates)
```

## Reproduce

```bash
cd ct-ml-restrictions
pip install -e ".[dev]"
python scripts/00_download_public_data.py      # public JKP files (no login)
python scripts/01_tree_mechanics.py            # ~6 min
python scripts/02_theory_figures.py            # ~1 min
CTML_NJOBS=4 python scripts/03_simulation.py --reps 5 && python scripts/03b_simulation_figures.py   # ~1 h
python scripts/04_factor_timing_ct.py          # ~20 min
python scripts/05_factor_portfolio_nonneg.py   # ~30 min
python scripts/06_wrds_stock_ladder.py smoke   # pipeline test; real run: docs/WRDS_RUNBOOK.md
python scripts/07_timeseries_ct_welch_goyal.py  # needs data/raw/PredictorData20xx.xlsx (or --synthetic)
python paper/build.py                          # paper/src/*.md -> paper.md/.pdf/.html/.tex/.docx
pytest -q
```

The paper is assembled from `paper/src/*.md` (figure and table numbers are
resolved automatically); edit those files, not `paper/paper.md`. The `.tex` file
uses Unicode symbols and relative figure paths (`../outputs/figures/`): compile it
with XeLaTeX or LuaLaTeX and upload the figures folder alongside (e.g. on Overleaf).

Never run two LightGBM jobs that together use more threads than cores (OpenMP
oversubscription slows them by an order of magnitude); set `CTML_NJOBS`.
