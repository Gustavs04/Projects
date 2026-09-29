import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def make_raw_congress(rows: list[dict]) -> pd.DataFrame:
    """Build a raw Quiver-style congressional frame from partial dicts."""
    base = {
        "Ticker": "AAPL", "TickerType": "ST", "Company": "APPLE INC. - COMMON STOCK", "Traded": "2024-01-02",
        "Transaction": "Purchase", "Trade_Size_USD": "$1,001 - $15,000", "Status": "NEW", "Subholding": None,
        "Description": None, "Name": "Jane Doe", "BioGuideID": "D000001", "Filed": "2024-01-20",
        "Party": "Democratic", "District": 1.0, "Chamber": "House", "Comments": None,
        "Quiver_Upload_Time": "2024-01-21", "excess_return": 5.0, "State": "Ohio", "last_modified": "2024-01-21",
    }
    return pd.DataFrame([{**base, **r} for r in rows])


@pytest.fixture
def rng():
    return np.random.default_rng(0)
