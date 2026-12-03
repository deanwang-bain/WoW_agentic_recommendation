"""M0: configs validate, contracts validate on write, truth reads are refused outside allowed code."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from wow_nba import contracts
from wow_nba.config import load_config


def test_all_configs_load() -> None:
    cfg = load_config()
    assert len(cfg.exposures.ids) == 29
    assert cfg.policies.holdouts.global_ == pytest.approx(0.10)
    assert set(cfg.world.planted_effects) >= {"P1_sure_things", "P10_confounded_history"}
    for need, window in cfg.policies.need_windows.items():
        assert window in cfg.policies.windows_days, need


def test_bad_config_fails_loudly() -> None:
    with pytest.raises(ValueError):
        load_config(overrides={"world": {"clients": {"segment_mix": {"AD": 1.0}}}})


def test_every_design_table_has_a_contract() -> None:
    design_tables = {
        "clients", "exposures", "products", "product_exposures", "house_views", "market_events",
        "client_events", "holdings", "transactions", "sessions", "utterances", "decisions",
        "outcomes",
    }
    assert design_tables <= set(contracts.OBSERVABLE)
    assert {"truth_clients", "truth_utterances", "truth_sessions", "truth_effects"} <= set(
        contracts.TRUTH
    )


def _exposures_df() -> pd.DataFrame:
    cfg = load_config()
    return pd.DataFrame(
        [
            {
                "exposure_id": e.id, "asset_class": e.asset_class, "region": e.region,
                "currency": e.currency, "duration": e.duration, "credit": e.credit,
                "style": e.style, "risk_rating": e.risk,
            }
            for e in cfg.exposures.exposures
        ]
    )


def test_write_validates_and_roundtrips(tmp_root: Path) -> None:
    df = _exposures_df()
    path = contracts.write("exposures", df)
    assert path.is_relative_to(tmp_root)
    back = contracts.read("exposures")
    assert list(back["exposure_id"]) == list(df["exposure_id"])


def test_write_rejects_contract_violations(tmp_root: Path) -> None:
    df = _exposures_df()
    df.loc[0, "risk_rating"] = 9
    with pytest.raises(SchemaErrors):
        contracts.write("exposures", df)
    with pytest.raises(SchemaErrors):
        contracts.write("exposures", df.assign(unexpected=1))


def test_truth_is_refused_outside_allowed_modules(tmp_root: Path) -> None:
    truth = pd.DataFrame({"session_id": ["S1"], "stage": ["Learn"], "anxious": [False]})
    with pytest.raises(contracts.TruthAccessError):
        contracts.write("truth_sessions", truth)
    with pytest.raises(contracts.TruthAccessError):
        contracts.read("truth_sessions")
