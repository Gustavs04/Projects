"""ctml: Campbell-Thompson economic restrictions in multivariate machine-learning
return forecasts.

Modules
-------
config        paths shared by scripts
data          public JKP factor data (S3), WRDS stock-level pull, synthetic panels
restrictions  CT restriction 1 and 2, projection-based (cone) restrictions,
              theme-directional reparametrisation
models        linear (ridge, CT combination, sign-constrained LS), tree ensembles
              (LightGBM / XGBoost spec builders and exact monotonicity checks),
              isotonic separate-then-join
evaluation    out-of-sample R2, Clark-West, Diebold-Mariano, Sharpe-ratio tests,
              CT and fundamental-law Sharpe mappings
plotting      figure style and a matplotlib tree renderer
"""

__version__ = "0.1.0"
