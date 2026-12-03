"""The dashboard reads only what the export provides; this keeps the two in step."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = ["who", "matters", "interest", "product", "when", "action"]


def _check(data: dict) -> None:
    for key in ["meta", "taxonomy", "world", "customers", "evaluation"]:
        assert key in data, key
    for step in STEPS:
        assert "model" in data["evaluation"][step], step
    n_stages = len(data["taxonomy"]["stages"])
    assert len(data["evaluation"]["when"]["transitions"]) == n_stages
    for c in data["customers"]:
        for key in ["id", "profile", "segment", "goals", "concerns", "explanation", "matching", "events", "stage_now", "nba"]:
            assert key in c, (c.get("id"), key)
        for e in c["events"]:
            assert abs(sum(e["posterior"].values()) - 1) < 0.02


def test_sample_matches_contract():
    _check(json.loads((ROOT / "dashboard" / "sample_data.json").read_text(encoding="utf-8")))


def test_export_matches_contract_when_present():
    path = ROOT / "exports" / "dashboard_data.json"
    if path.exists():
        _check(json.loads(path.read_text(encoding="utf-8")))
