# Run book — the stock-level experiment on WRDS data

The stock-level ladder (experiment 6) needs the JKP characteristics from WRDS,
which the environment that built this repository could not access. Everything
else is ready: the code was run end to end on a synthetic panel in the exact
`contrib.global_factor` schema (`python scripts/06_wrds_stock_ladder.py smoke`).

## Option A — Colab (recommended)

1. **Open the current notebook from the branch**, not an old downloaded copy: in Colab,
   *File* → *Open notebook* → *GitHub*, tick *Include private repos*, choose
   `Gustavs04/Projects`, branch `claude/gallant-volta-wx8j2e`, file
   `ct-ml-restrictions/notebooks/stock_ladder_wrds_colab.ipynb`.
2. **One-time token setup.** The repository is private, so Colab cannot download it
   anonymously (that caused the earlier `cd: /content/Projects: No such file or
   directory` error). Create a fine-grained GitHub token with read-only *Contents*
   access to this repository and store it in Colab's *Secrets* (key icon) as
   `GITHUB_TOKEN` with *Notebook access* on. The first code cell explains each step.
   Alternatively, upload the repository folder to Google Drive and point `CODE_DIR` at it.
3. Run the cells in order. The notebook installs the package, mounts Google Drive and
   stores data and checkpoints there, so a disconnect loses at most one refit. The
   first cell prints the commit it is using.

## Option B — local / server

```bash
git clone -b claude/gallant-volta-wx8j2e https://github.com/Gustavs04/Projects.git
cd Projects/ct-ml-restrictions
pip install -e ".[wrds]"
export CTML_WRDS_DIR=/big/disk/jkp       # optional: where the panel is stored
python scripts/06_wrds_stock_ladder.py pull --wrds-user YOUR_USER   # password + Duo push
python scripts/06_wrds_stock_ladder.py prep
python scripts/06_wrds_stock_ladder.py run --mode fast --signs jkp
python scripts/06_wrds_stock_ladder.py evaluate --tag fast_jkp
python scripts/06_wrds_stock_ladder.py diagnose --mode fast --signs jkp
# optional: the neural-network rungs (needs PyTorch; a GPU helps), own tag fast_jkp_nn
python scripts/06_wrds_stock_ladder.py run --mode fast --signs jkp --nn --rungs "R1 ridge" "R5 mono" "R6 free"
python scripts/06_wrds_stock_ladder.py evaluate --mode fast --signs jkp --nn --base "N0 mlp"
```

## What each stage does

| stage | output | notes |
|---|---|---|
| `pull` | `raw_YYYY.parquet` per year | ~100 queries, skips finished years |
| `prep` | `panel_dev.parquet`, `panel_holdout.parquet` | ranks, arctan-z target; holdout (2011–) in its own file |
| `run` | `outputs/wrds/<tag>/ckpt_*.parquet`, `preds.parquet`, `postprocess_diag.parquet`, `signs.csv`, `info_*.json` | expanding window over 1990–2010; checkpoint per refit |
| `evaluate` | `ladder.csv`, `by_period.csv`, `by_size.csv`, `restriction_tests.csv` | IC, decile Sharpe (EW/VW, net of costs), tests vs R6, restriction test |
| `diagnose` | `diag_violation_share.csv` | exact monotonicity audit of R4/R5; share of R6's fitted variation against each sign |
| `final --unlock-holdout` | `<tag>_final/` | only after the design is frozen; stamped to `HOLDOUT_OPENED.txt` |

## Modes

| mode | trees × lr | refit | early stopping | use |
|---|---|---|---|---|
| `fast` | 300 × 1/30 | 5 years | no | development (default) |
| `full` | 1000 × 0.01 | 1 year | no | Geertsema's exact spec (~14× the compute of `fast`: 21 refits × 1000 trees vs 5 × 300) |
| `es` | up to 2000 × 0.02 | 5 years | 50 rounds on last 20% of training months | the statistical-regularisation benchmark: a restriction should be credited only for gains beyond this |
| `smoke` | 60 × 1/6 | 5 years | no | synthetic test |

## Choices that matter (and their defaults)

* `--mono-method basic` (default). Our audit (`outputs/tables/tree_audit*.csv`)
  found LightGBM 4.7's `advanced` method violates monotonicity whenever the data
  contain missing values (worst step ≈ 6% of the prediction s.d.), and
  `intermediate` leaks slightly in 3 of 8 seeds with missing values. `basic` and
  XGBoost were exact in every test. `diagnose` re-checks on the real panel.
* `--impute none` (default) keeps NaN, as in the notebook and Geertsema. `all`
  fills missing ranks with 0.5 for every rung (exact monotonicity for every
  method, same information for every model).
* `--signs jkp | insample | pubdate | reliable`: published sign (look-ahead inside
  1990–2010: 131 of 142 dated characteristics were published after 1990), sign of
  the univariate slope on pre-1990 data, published sign switched on only after
  publication, or published sign only where the original result was significant
  and the pre-1990 data agree (others unrestricted).
* Rung `R5c mono-controls` imposes partial (monotone) signs only on characteristics
  whose original evidence controlled for other characteristics (JKP
  `factor_details.xlsx` column `controls` = 2; our reading of that undocumented
  column is an assumption to verify) — the partial restriction where the theory
  claim is partial.
* Rungs can be subset with `--rungs "R5 mono" "R6 free" ...` to save time.
* `--nn` adds the network rungs N0–NS, the projections of N0 and the blend NB
  (`docs/NEURAL_NETS.md`). The networks hold out the last 20% of training months for
  early stopping; the `fast`/`full` tree modes do not, so compare networks with
  `--mode es` trees when the training window matters. Memory: the validation loss is
  computed in chunks and the inputs are kept in float32, but the additive networks
  (N1, N2, NP) still need several GB on a ~3M × 150 panel; use a High-RAM or GPU
  runtime, or subset the rungs.

## Resources

The prepared development panel is ~3–4 GB in memory (float32). Colab Pro (High-RAM)
or a 32 GB machine is comfortable; on 12 GB, start the data in 1963
(`pull --start-year 1963`, which also avoids the thin early Compustat years).
Per refit in `fast` mode expect minutes per LightGBM rung on 2–4 cores; the
isotonic rungs and projections are cheap; `P-mono` costs ~seconds per month.

## What to look at first

1. `diagnose`: the audit line must read worst wrong-way step ≈ 0 for R4/R5.
2. `ladder.csv`: R3 vs R4 (additive: does the sign cost anything?), R5 vs R6
   (interactions), T vs R5 (directional vs partial), P-cov/P-spr vs R6 (marginal
   projections), X5/X6 vs R5/R6 (library).
3. `restriction_tests.csv`: `mean_G_minus_D` and its t-statistic. Positive ⇒ when
   the free model bets against a published anomaly, the anomaly tends to win
   (theory right, restriction helps); negative ⇒ the model knew better.
4. `by_size.csv`: restrictions should help most where variance is largest
   (nano/micro caps), per the bias–variance argument.
