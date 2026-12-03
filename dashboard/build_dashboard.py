"""Embed a run's dashboard JSON into the template: one self-contained HTML file.

Usage: python dashboard/build_dashboard.py exports/dashboard_data.json exports/dashboard.html
Stdlib only. The dashboard displays the export; it never computes model results.
"""

import json
import sys
from pathlib import Path

REQUIRED = ["meta", "taxonomy", "world", "customers", "evaluation"]


def build(data_path: str, out_path: str) -> None:
    data = json.loads(Path(data_path).read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED if k not in data]
    if missing:
        raise SystemExit(f"Export is missing top-level keys: {missing} (see docs/dashboard-spec.md)")
    template = (Path(__file__).parent / "template.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    Path(out_path).write_text(template.replace("__DATA__", payload, 1), encoding="utf-8")
    print(f"Wrote {out_path} ({len(data['customers'])} customers)")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    build(sys.argv[1], sys.argv[2])
