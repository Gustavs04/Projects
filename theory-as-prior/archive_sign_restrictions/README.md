# Record of the first phase: sign restrictions

What was tried between September and November 2026, what came out, and why the project moved on. Everything else of the first
phase was removed from the working tree and is still in the git history (last commit with the full folder: `ceda5fe`).

**Question.** Campbell and Thompson (2008) improve a forecast from one predictor by forcing its slope to have the published
sign. Does the same work for machine learning with many predictors?

**Answer.** No. The restricted model lost, and where it won the reason was leverage.

| Test | Free | Sign-restricted | Remark |
|---|---|---|---|
| Stock level, US, WRDS, 1990-2010, equal-weighted decile long-short, Sharpe | 4.25 | 2.59 | LightGBM, all size groups the same way |
| Same, value-weighted | 1.80 | 1.25 | |
| Same, net of 20 bp one-way costs, equal-weighted | 3.93 | 2.34 | turnover 63.7% and 62.2% of names a month |
| Zero-profit cost, one-way | 259 bp | 209 bp | |
| Tangency minus minimum variance | 5.66 | 3.85 | correlation 0.78, no gain from combining |
| Factor level, 153 world factors, 1995-2025 | 2.67 | 2.46 | t of the difference -2.8 |
| Same, only published factors | 2.01 | 1.83 | t = -2.0 |

Three lessons that the second phase builds on:

1. **The published sign is about one predictor at a time, the constraint is about a predictor given all the others.** A good
   predictor can deserve a negative weight because it hedges another one. Section 3 of `docs/THEORY.md` makes this precise.
2. **After costs the restricted factor portfolio wins, but not because of the signs.** A free portfolio with a limit on
   leverage and no signs at all does equally well. The second phase repeats this on US data with the same result
   (`outputs/tables/leverage_costs.csv`).
3. **Mixing the free and the restricted portfolio does not help on real data.** It does in a simulation with short samples and
   mostly correct signs. That is where the idea of a prior instead of a constraint comes from.

One point has to be corrected. The first phase always used a ridge penalty in the "free" factor portfolio. That penalty is
itself a piece of economics, the no near-arbitrage prior of Kozak, Nagel and Santosh. The "free" model was never free of theory.

Files: `EXPERIMENT_LOG.md` (all attempts, including failures), `THEORY_restrictions_as_projections.md` (proofs),
`references_phase1.bib`, `figures/`.
