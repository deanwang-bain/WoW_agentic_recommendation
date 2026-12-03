"""Disk cache for GenAI responses so runs stay reproducible and the API is called at most once
per distinct prompt."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from wow_nba.config import repo_root


class ResponseCache:
    def __init__(self, cache_dir: str) -> None:
        self.dir = repo_root() / cache_dir
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, model: str, prompt: str) -> Path:
        h = hashlib.sha256(f"{model}\n{prompt}".encode()).hexdigest()[:32]
        return self.dir / f"{h}.json"

    def get(self, model: str, prompt: str) -> str | None:
        p = self._path(model, prompt)
        if p.exists():
            return json.loads(p.read_text())["text"]
        return None

    def put(self, model: str, prompt: str, text: str) -> None:
        self._path(model, prompt).write_text(json.dumps({"model": model, "text": text}))
