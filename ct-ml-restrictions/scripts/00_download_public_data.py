"""Download the public JKP files used by experiments 2, 4 and 5 and rebuild the
factor -> theme map from the theme return files (an exact check of the shipped
resource file)."""
from __future__ import annotations

import urllib.request

import numpy as np
import pandas as pd

from ctml.config import RAW, ensure_dirs
from ctml.data import public_jkp as J

ensure_dirs()
J.download(["public/[usa]_[all_factors]_[monthly]_[vw_cap].zip",
            "public/[usa]_[all_factors]_[monthly]_[ew].zip",
            "public/[usa]_[all_factors]_[monthly]_[vw].zip",
            "public/[usa]_[all_themes]_[monthly]_[vw_cap].zip",
            "public/[usa]_[mkt]_[monthly]_[vw_cap].zip",
            "other_data/market_returns.csv",
            "documents/Documentation.pdf"])
fd = RAW / "factor_details.xlsx"
if not fd.exists():
    try:
        urllib.request.urlretrieve(J.FACTOR_DETAILS_URL, fd)
    except Exception as e:  # optional: the shipped meta file already holds what we need
        print("factor_details.xlsx not downloaded:", e)

F = J.load_factors()
T = J.load_themes()
import io
import zipfile
with zipfile.ZipFile(RAW / "[usa]_[all_themes]_[monthly]_[vw_cap].zip") as z:
    th = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])))
th["date"] = pd.to_datetime(th["date"])
N = th.pivot(index="date", columns="name", values="n_factors")
m = J.theme_membership(F, T, N)
shipped = J.factor_meta()["theme"].str.lower().str.replace(" ", "_").str.replace("-", "_")
agree = (m.reindex(shipped.index) == shipped).mean()
print(f"factors: {F.shape[1]}, months {F.index.min():%Y-%m}..{F.index.max():%Y-%m}; "
      f"theme map agrees with shipped resource for {agree:.0%} of factors")
print(f"signed factors with positive full-sample mean: {(F.mean() > 0).sum()} of {F.shape[1]}")
