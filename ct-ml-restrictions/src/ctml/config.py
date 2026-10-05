"""Project paths. Every script imports these so outputs land in one place."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("CTML_ROOT", Path(__file__).resolve().parents[2]))
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
WRDS_DIR = DATA / "wrds"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
TAB = OUT / "tables"
LOG = OUT / "logs"
CACHE = OUT / "cache"


def ensure_dirs() -> None:
    for d in (RAW, INTERIM, WRDS_DIR, FIG, TAB, LOG, CACHE):
        d.mkdir(parents=True, exist_ok=True)
