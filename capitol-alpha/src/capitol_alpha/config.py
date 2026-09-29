"""Project-wide paths and tunable parameters.

Every "magic number" used by the signals lives here so that it is visible,
documented and easy to change. The references in brackets point to
docs/REFERENCES.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Paths:
    root: Path = PROJECT_ROOT
    raw: Path = PROJECT_ROOT / "data" / "raw"
    interim: Path = PROJECT_ROOT / "data" / "interim"
    prices: Path = PROJECT_ROOT / "data" / "prices"
    outputs: Path = PROJECT_ROOT / "outputs"

    @property
    def figures(self) -> Path:
        return self.outputs / "figures"

    @property
    def tables(self) -> Path:
        return self.outputs / "tables"

    def ensure(self) -> "Paths":
        for p in (self.raw, self.interim, self.prices, self.figures, self.tables):
            p.mkdir(parents=True, exist_ok=True)
        return self


# Glob patterns used to discover each Quiver export inside data/raw.
# Any of .xlsx / .csv / .parquet is accepted.
DATASET_PATTERNS: dict[str, str] = {
    "congress": "*congress*",
    "lobbying": "*lobbying*",
    "contracts": "*contract*",
    "wsb": "*wsb*",
    "fear_greed": "*fear*greed*",
    "patents": "*patent*",
}


@dataclass(frozen=True)
class CongressParams:
    # STOCK Act: a Periodic Transaction Report is due within 45 days of the trade.
    late_filing_days: int = 45
    # A member with more than this many disclosed trade events in the trailing
    # 365 days is treated as running a (professionally) managed, high-turnover
    # account whose trades carry little private information
    # (analogue of "routine" insiders in Cohen, Malloy & Pomorski 2012).
    high_activity_events_per_year: int = 150
    # Cohen-Malloy-Pomorski routine definition: traded in the same calendar
    # month in each of the previous N years.
    cmp_routine_years: int = 3
    # Cluster window (Alldredge & Blank 2019 use +-2 days for insiders; for
    # Congress the disclosure lag is ~1 month so we use a wider window).
    cluster_window_days: int = 30
    # Days after the public disclosure date inside which a same-ticker
    # congressional trade is used as a price probe (see er_probe.py).
    probe_window_days: int = 5
    # Days after filing within which the Quiver upload time is trusted as the
    # real publication time (older uploads are Quiver back-fills).
    upload_trust_days: int = 7


@dataclass(frozen=True)
class ScreenParams:
    # Look-back windows for the per-ticker screen.
    windows_days: tuple[int, ...] = (30, 90, 365)
    # Exponential decay half-life (days) applied to congressional signals.
    # Informational content of disclosed trades is front-loaded
    # (Karadas 2019 one-week; Alldredge & Blank 2019 one-month).
    signal_half_life_days: float = 45.0
    # Weight of trades from high-activity / routine members relative to
    # opportunistic ones.
    routine_member_weight: float = 0.25
    # Data older than this (days) relative to the screen date is considered
    # stale and gets zero weight in the composite.
    staleness_days: int = 45


@dataclass(frozen=True)
class Settings:
    paths: Paths = field(default_factory=Paths)
    congress: CongressParams = field(default_factory=CongressParams)
    screen: ScreenParams = field(default_factory=ScreenParams)
    random_seed: int = 7


SETTINGS = Settings()
