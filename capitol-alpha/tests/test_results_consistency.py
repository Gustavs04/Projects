"""The evidence numbers hard-coded in model.EVIDENCE (and quoted in REPORT.md)
must match what the pipeline actually produced. Skipped when outputs are absent."""
import json
from pathlib import Path

import pytest

from capitol_alpha.model import DEFAULT_WEIGHTS, EVIDENCE

RESULTS = Path(__file__).resolve().parents[1] / "outputs" / "results.json"
pytestmark = pytest.mark.skipif(not RESULTS.exists(), reason="run `capitol-alpha research` first")


@pytest.fixture(scope="module")
def res():
    return json.loads(RESULTS.read_text())


def test_breadth_evidence(res):
    ic = res["stock_flow"]["ic"]["log_activity"]
    assert EVIDENCE["congress_breadth"]["measured_ic"] == pytest.approx(ic["mean_ic"], abs=0.0015)
    assert EVIDENCE["congress_breadth"]["ic_t"] == pytest.approx(ic["ic_t"], abs=0.05)


def test_net_flow_evidence(res):
    ic = res["stock_flow"]["ic"]["net_members_90d"]
    assert EVIDENCE["congress_net_flow"]["measured_ic"] == pytest.approx(ic["mean_ic"], abs=0.0015)
    assert abs(ic["ic_t"]) < 2  # the reason its weight is zero
    assert DEFAULT_WEIGHTS["congress_net_flow"] == 0


def test_lobbying_evidence(res):
    ic = res["lobbying"]["ic"]["log_lobby"]
    assert EVIDENCE["lobbying_intensity"]["measured_ic"] == pytest.approx(ic["mean_ic"], abs=0.0015)
    assert EVIDENCE["lobbying_intensity"]["ic_t"] == pytest.approx(ic["ic_t"], abs=0.05)


def test_wsb_spike_evidence(res):
    ic = res["wsb"]["ic"]["abn_attention_7d | mentioned only"]
    assert EVIDENCE["wsb_attention"]["measured_ic"] == pytest.approx(ic["mean_ic"], abs=0.0015)
    assert EVIDENCE["wsb_attention"]["ic_t"] == pytest.approx(ic["ic_t"], abs=0.05)
    assert DEFAULT_WEIGHTS["wsb_attention"] < 0  # contrarian sign follows the evidence


def test_headline_spread(res):
    s = res["spread_all"]
    assert s["mean_spread"] == pytest.approx(-0.0071, abs=0.0005)
    assert abs(s["t_nw"]) < 2
