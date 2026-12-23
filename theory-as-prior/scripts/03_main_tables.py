"""Statistics of the main test: Sharpe ratios, the primary hypothesis, Holm-adjusted secondary tests."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pandas as pd

from theoryprior import inference as I

OUT = ROOT / "outputs" / "tables"
SEC = [("R", "M"), ("R+", "R"), ("A", "T"), ("A-H", "A"), ("A-D", "A")]
rows, tests = [], []
for k in ("D1", "D2", "D3"):
    R = pd.read_parquet(OUT / f"returns_{k}.parquet")
    info = pd.read_csv(OUT / f"yearly_{k}.csv")
    for m in R:
        x = R[m]
        cum = x.cumsum()
        rows.append(dict(data=k, model=m, months=len(x), sharpe=I.sharpe(x), se=I.sharpe_se(x), mean=12 * x.mean(),
                         vol=np.sqrt(12) * x.std(), maxdd=(cum - cum.cummax()).min(), skew=x.skew(), worst=x.min(),
                         gross=info[f"gross_{m}"].mean(), turnover=info[f"turn_{m}"].mean(), short=info[f"neg_{m}"].mean()))

    def test(a, b, kind):
        d, se, t = I.sharpe_diff(R[a], R[b])
        al, ta = I.spanning_alpha(R[a], R[b])
        tests.append(dict(data=k, kind=kind, a=a, b=b, diff=d, se=se, t=t, p=I.two_sided(t),
                          p_boot=I.bootstrap_pvalue(R[a], R[b], B=4999), alpha=al, t_alpha=ta, corr=R[a].corr(R[b])))
    test("A", "R", "primary")
    s0 = len(tests)
    for a, b in SEC:
        if a in R and b in R:
            test(a, b, "secondary")
    q = I.holm([t["p"] for t in tests[s0:]])
    for t, v in zip(tests[s0:], q):
        t["p_holm"] = v
T = pd.DataFrame(rows).set_index(["data", "model"])
S = pd.DataFrame(tests)
T.to_csv(OUT / "main_sharpe.csv"); S.to_csv(OUT / "main_tests.csv", index=False)
pd.set_option("display.width", 220)
print(T.round(2).to_string()); print(S.round(3).to_string())
