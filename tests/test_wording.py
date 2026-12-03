"""Wording rules (docs/wording.md) hold in code, configs, docs, reports and exports.

Regulatory: the bank does not "recommend". The two tracks are rule-based and AI-based, not engines.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BANNED = [
    (re.compile(r"\brecommend\w*", re.IGNORECASE), "say match, matching or show"),
    (re.compile(r"\bengines?\b", re.IGNORECASE), "say rule-based or AI-based"),
    (re.compile(r"\bclients?\b", re.IGNORECASE), "say customer"),
    (re.compile(r"\bexpert map\b", re.IGNORECASE), "say expert model"),
    (re.compile(r"\bphase [12]\b", re.IGNORECASE), "rule-based logic is available immediately"),
    (re.compile(r"\bGenAI\b"), "no separate GenAI label"),
]
ALLOWED_PHRASES = ["Premier Private Client"]  # a tier name
SCANNED = ["src", "configs", "docs", "reports", "exports", "tests", "prompts", "README.md", "CLAUDE.md",
           "dashboard/build_dashboard.py", "demo/load_run.py"]
SUFFIXES = {".py", ".md", ".yaml", ".json", ".toml", ".txt"}
SKIP = {
    ROOT / "docs" / "wording.md",  # states the rules
    Path(__file__).resolve(),
}


def _files() -> list[Path]:
    out: list[Path] = []
    for entry in SCANNED:
        path = ROOT / entry
        if path.is_file():
            out.append(path)
        elif path.is_dir():
            out.extend(p for p in path.rglob("*") if p.suffix in SUFFIXES and "__pycache__" not in p.parts)
    return [p for p in out if p.resolve() not in SKIP]


def test_no_banned_wording() -> None:
    hits = []
    for path in _files():
        for n, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if "wording.md" in line:  # a line that cites the wording rules may name what they ban
                continue
            text = line
            for phrase in ALLOWED_PHRASES:
                text = text.replace(phrase, "")
            for pattern, fix in BANNED:
                for m in pattern.finditer(text):
                    hits.append(f"{path.relative_to(ROOT)}:{n}: {m.group(0)!r} ({fix})")
    assert not hits, "Wording rules broken:\n" + "\n".join(hits)
