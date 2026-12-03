"""Shared fixtures: a tiny world in a temporary data directory, so tests never touch data/."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

REPO = Path(__file__).parents[1]


@pytest.fixture()
def tmp_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point WOW_NBA_ROOT at a temp dir that has a copy of configs/."""
    shutil.copytree(REPO / "configs", tmp_path / "configs")
    monkeypatch.setenv("WOW_NBA_ROOT", str(tmp_path))
    monkeypatch.delenv("WOW_NBA_CONFIG_DIR", raising=False)
    return tmp_path


def small_overrides(n: int = 600, weeks: int = 10, forward: int = 3) -> dict:
    return {
        "world": {
            "clients": {"n": n, "beta_subsample": 50},
            "calendar": {"history_weeks": weeks, "forward_weeks": forward},
        }
    }


os.environ.setdefault("PYTHONHASHSEED", "0")
