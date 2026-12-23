"""Main out-of-sample test on the three data sets. Writes returns and yearly diagnostics to outputs/."""
import sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import warnings
warnings.filterwarnings("ignore", message="Sorting by default")
import pandas as pd

from theoryprior import backtest as B, data as D

OUT = ROOT / "outputs" / "tables"
P, doc = D.load_cz()
K, mkt = D.load_kns()
L, meta = D.load_jkp_world()
sets = {
    "D1": (P, doc, B.MAIN),
    "D2": (K * 100, D.kns_doc(K.columns), ["T", "M", "M+", "R", "R+", "A"]),
    "D3": (L, meta, [m for m in B.MAIN if m != "A-D"]),
}
for k, (F, d, m) in sets.items():
    t = time.time()
    r = B.run(F, d, window=240, start=1990, methods=m)
    r["ret"].to_parquet(OUT / f"returns_{k}.parquet")
    r["info"].to_csv(OUT / f"yearly_{k}.csv")
    print(k, f"{r['ret'].index[0]:%Y-%m}..{r['ret'].index[-1]:%Y-%m}", len(r["ret"]), "months, predictors",
          int(r["info"].n.min()), "to", int(r["info"].n.max()), f"{time.time() - t:.0f}s")
