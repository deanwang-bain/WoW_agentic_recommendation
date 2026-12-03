"""M1-M2: a tiny world builds, every table passes its contract, and the same seed gives
byte-identical outputs."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from tests.conftest import small_overrides
from wow_nba import contracts
from wow_nba.config import load_config


def _build(root: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    import shutil

    shutil.copytree(Path(__file__).parents[1] / "configs", root / "configs", dirs_exist_ok=True)
    monkeypatch.setenv("WOW_NBA_ROOT", str(root))
    from wow_nba.evaluation.data import measure
    from wow_nba.simulator.run import make_world

    cfg = load_config(overrides=small_overrides(n=400, weeks=6, forward=2))
    _, counts = make_world(cfg)
    measure(cfg)
    return counts


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("world")
    mp = pytest.MonkeyPatch()
    _build(root, mp)
    yield root
    mp.undo()


def test_tables_exist_and_validate(world: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WOW_NBA_ROOT", str(world))
    for name in contracts.OBSERVABLE:
        df = contracts.read(name)
        contracts.validate(name, df)
        if name not in ("utterance_labels", "session_labels"):
            assert len(df) > 0, name


def test_logging_policy_is_randomised_and_logged(world: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WOW_NBA_ROOT", str(world))
    d = contracts.read("decisions")
    pol = d[d["policy"] == "P0_wow_today_proxy"]
    assert pol["logging_propensity"].between(0, 1).all()
    assert 0.1 < pol["explored"].mean() < 0.35
    assert set(pol["holdout_flag"]) == {"none", "global", "local"}
    assert not pol.loc[pol["holdout_flag"] == "global", "delivered"].any()
    rm = d[d["policy"] == "rm_discretion"]
    assert rm["logging_propensity"].isna().all()


def test_truth_lives_apart(world: Path) -> None:
    assert (world / "data" / "truth" / "history" / "truth_effects.parquet").exists()
    assert not (world / "data" / "history" / "truth_effects.parquet").exists()


def _digest(root: Path, table: str) -> str:
    return hashlib.sha256((root / "data" / "history" / f"{table}.parquet").read_bytes()).hexdigest()


def test_same_seed_same_bytes(world: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    other = tmp_path / "again"
    other.mkdir()
    _build(other, monkeypatch)
    for t in ("decisions", "transactions", "sessions", "holdings", "outcomes"):
        assert _digest(world, t) == _digest(other, t), t


def test_outcomes_cover_every_decision(world: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WOW_NBA_ROOT", str(world))
    d = contracts.read("decisions")
    o = contracts.read("outcomes")
    assert set(o["rec_id"]) == set(d["rec_id"])
    assert pd.api.types.is_bool_dtype(o["exposure_hit"])
