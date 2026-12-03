"""Load a synthetic world run into the WoW demo page (World and Model performance tabs).

Usage: python demo/load_run.py exports/dashboard_data.json exports/wow-goals-demo.html

Replaces only the JSON inside <script type="application/json" id="run-data"> … </script> in
demo/wow-goals-demo.html. Customers are dropped (the demo's step pages use their own examples).
Stdlib only. The page displays the run; it never computes model results.
"""

import json
import re
import sys
from pathlib import Path

DEMO = Path(__file__).parent / "wow-goals-demo.html"
BLOCK = re.compile(r'(<script type="application/json" id="run-data">)(.*?)(</script>)', re.DOTALL)
NEEDED = {
    "meta": ["run_id", "seed", "generated_at", "counts"],
    "taxonomy": ["segments", "concerns", "stages", "l2"],
    "world": ["segment_share", "concern_prevalence", "l2_takeup", "stage_occupancy"],
    "evaluation": ["who", "matters", "interest", "product", "when", "action", "targets", "planted_vs_recovered"],
}


def check(data: dict) -> None:
    missing = [f"{k}.{f}" for k, fields in NEEDED.items() for f in fields if f not in data.get(k, {})]
    if missing:
        raise SystemExit(f"Export is missing fields the demo needs: {missing} (see docs/dashboard-spec.md)")
    if data["meta"]["run_id"] == "sample":
        raise SystemExit("run_id is 'sample': load a real run, not the sample data")


def load(data_path: str, out_path: str) -> None:
    data = json.loads(Path(data_path).read_text(encoding="utf-8"))
    check(data)
    data = {k: v for k, v in data.items() if k != "customers"}
    html = DEMO.read_text(encoding="utf-8")
    if len(BLOCK.findall(html)) != 1:
        raise SystemExit("Expected exactly one run-data block in demo/wow-goals-demo.html")
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    Path(out_path).write_text(BLOCK.sub(lambda m: m.group(1) + payload + m.group(3), html, count=1), encoding="utf-8")
    print(f"Wrote {out_path} with run {data['meta']['run_id']}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    load(sys.argv[1], sys.argv[2])
