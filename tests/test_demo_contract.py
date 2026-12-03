"""The demo's World and Model performance tabs read the run-data block; keep it loadable."""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLOCK = re.compile(r'<script type="application/json" id="run-data">(.*?)</script>', re.DOTALL)


def _block(path: Path) -> dict:
    found = BLOCK.findall(path.read_text(encoding="utf-8"))
    assert len(found) == 1, "exactly one run-data block"
    return json.loads(found[0].replace("<\\/", "</"))


def test_demo_has_run_block():
    data = _block(ROOT / "demo" / "wow-goals-demo.html")
    for key in ["meta", "taxonomy", "world", "evaluation"]:
        assert key in data


def test_loaded_demo_when_present():
    path = ROOT / "exports" / "wow-goals-demo.html"
    if path.exists():
        data = _block(path)
        assert data["meta"]["run_id"] != "sample"
        assert len(data["evaluation"]["planted_vs_recovered"]) >= 1
