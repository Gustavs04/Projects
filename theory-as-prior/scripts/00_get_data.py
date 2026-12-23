"""Download the public data and check fingerprints. Target folder: $THEORYPRIOR_DATA or ./data.

The JKP world factor file cannot be downloaded by script. Get it from jkpfactors.com (region World, all factors, monthly,
capped value weights) and pass its path:   python scripts/00_get_data.py --jkp "/path/to/[world]_[all_factors]_[monthly]_[vw_cap].csv" """
import argparse
import hashlib
import os
import shutil
import urllib.request
from pathlib import Path

ROOT = Path(os.environ.get("THEORYPRIOR_DATA", Path(__file__).resolve().parents[1] / "data"))
G = "https://raw.githubusercontent.com/"
F = {
    "cz/PredictorLSretWide.parquet": (G + "peter-ilyin-1812/ese4020-factor-timing/2ae508742b8788a5c8b244d7c804e1462635062f/PredictorLSretWide.parquet", "fc01df25d4383153cb3ae9e0dd730cc34b6d15a5207abeff09f34beda45bca58"),
    "cz/SignalDoc.csv": (G + "OpenSourceAP/CrossSection/9f053398c4995651d822e90d81526d0644c6f3e5/SignalDoc.csv", "0ceb11020c2138c2477b732948beaac2e67ccaad8428753e3a79af2bb5ea0178"),
    "cz/SignalsTheoryChecked.csv": (G + "chenandrewy/flex-mining/ffc5c5318013b44ed43e80a2182e4cd51fb0b1c9/code/DataInput/SignalsTheoryChecked.csv", "7bbd6a778d36c0506db54b8f6e9f07fa6073607b3d1c26dec219766380dd857d"),
    "kns/managed_portfolios_anom_50.csv": (G + "serhiykozak/SCS/f0959e98c0b4022e24dcede00f48f40789d7ab27/Data/Instruments/managed_portfolios_anom_50.csv", "c6940d8231d38147788af08fa4ec601eae65ab8c0941e8bcf742ad2d7e474ef8"),
    "kns/managed_portfolios_anom_d_50.csv": (G + "serhiykozak/SCS/f0959e98c0b4022e24dcede00f48f40789d7ab27/Data/Instruments/managed_portfolios_anom_d_50.csv", "27799b2e79571c0e4939a34da9ac0d5fad30d71ab7c81be7102742c73dbb9cef"),
    "kns/F-F_Research_Data_5_Factors_2x3_daily.csv": (G + "serhiykozak/SCS/f0959e98c0b4022e24dcede00f48f40789d7ab27/Data/F-F_Research_Data_5_Factors_2x3_daily.csv", "fe59b633ea69de8bfb356a389b458b6a35f9ef821c46f354ffb14d8dc4ef2d12"),
    "kns/F-F_Momentum_Factor_daily.csv": (G + "serhiykozak/SCS/f0959e98c0b4022e24dcede00f48f40789d7ab27/Data/F-F_Momentum_Factor_daily.csv", "ec6da55d283652b69b56f3ec9c9cf808b6c344bd3cdadcff97787495d95dd79d"),
    "jkp/factor_details.xlsx": (G + "bkelly-lab/jkp-data/main/src/jkp/data/resources/factor_details.xlsx", "4c579e4dcb93eed0897941d8f5f84e9cc784a2d3fc696be68a29a24e68206141"),
    "stock/data_ml.RData": (G + "shokru/mlfactor.github.io/master/material/data_ml.RData", "eb561b24eeae60de9c3f335f0d388dcd1ed9b04243790aef3ce88d616a44b774"),
}
JKP = "b30d1eb30e53b91f019554f8cd38264e31547d9bd18c19ba2b07fc69b6acc461"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("--jkp"); a = a.parse_args()
    for f, (u, h) in F.items():
        p = ROOT / f
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            urllib.request.urlretrieve(u, p)
        print("ok      " if sha(p) == h else "CHANGED ", f)
    if a.jkp:
        p = ROOT / "jkp" / "[world]_[all_factors]_[monthly]_[vw_cap].csv"
        shutil.copy(a.jkp, p); print("ok      " if sha(p) == JKP else "CHANGED ", p.name)
    q = ROOT / "stock" / "data_ml.parquet"
    if not q.exists():
        import pyreadr
        d = pyreadr.read_r(str(ROOT / "stock" / "data_ml.RData")); d[list(d)[0]].to_parquet(q); print("written ", q.name)
