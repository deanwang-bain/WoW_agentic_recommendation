"""Tables are validated on write, and the configs and contracts agree on the fields they share."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from conftest import run_as, sample_tables, sample_truth
from pandera.errors import SchemaErrors

from wow_hp import contracts
from wow_hp.config import Config
from wow_hp.contracts import truth

DESIGN_TABLES = {  # design section 4
    "customers", "profile_features", "stated_goals", "concerns_rule", "holdings", "transactions",
    "products_l1", "products_l2", "products_l3", "takeup", "app_events", "decisions", "outcomes",
}
TRUTH_TABLES = {"truth_customers", "truth_concerns", "truth_goals", "truth_stages", "truth_effects"}


def test_every_design_table_has_a_contract(cfg: Config) -> None:
    assert DESIGN_TABLES <= set(contracts.schemas(cfg))
    assert set(contracts.schemas(cfg)) - DESIGN_TABLES == {"rm_notes"}  # added: text for rule-less concerns
    assert set(truth.truth_schemas(cfg)) == TRUTH_TABLES


@pytest.mark.parametrize("name", sorted(DESIGN_TABLES | {"rm_notes"}))
def test_valid_table_round_trips(name: str, cfg: Config, tmp_root: Path) -> None:
    df = sample_tables(cfg)[name]
    path = contracts.write(name, df, cfg=cfg)
    assert path == tmp_root / "data" / "history" / f"{name}.parquet"
    back = contracts.read(name, cfg=cfg)
    assert len(back) == len(df)
    contracts.validate(name, back, cfg)  # what was written still passes


def test_unknown_category_fails(cfg: Config, tmp_root: Path) -> None:
    df = sample_tables(cfg)["app_events"].assign(event="opened_widget")
    with pytest.raises(SchemaErrors, match="opened_widget"):
        contracts.write("app_events", df, cfg=cfg)
    assert not contracts.exists("app_events")  # nothing is written when validation fails


def test_extra_column_fails(cfg: Config, tmp_root: Path) -> None:
    df = sample_tables(cfg)["customers"].assign(segment="delegator")  # truth must never leak into a table
    with pytest.raises(SchemaErrors, match="segment"):
        contracts.write("customers", df, cfg=cfg)


def test_missing_logging_field_fails(cfg: Config, tmp_root: Path) -> None:
    df = sample_tables(cfg)["decisions"].drop(columns="propensity")
    with pytest.raises(SchemaErrors, match="propensity"):
        contracts.write("decisions", df, cfg=cfg)


def test_holdout_is_never_delivered(cfg: Config, tmp_root: Path) -> None:
    df = sample_tables(cfg)["decisions"].assign(holdout=True, delivered=True)
    with pytest.raises(SchemaErrors, match="holdout"):
        contracts.write("decisions", df, cfg=cfg)


def test_duplicate_snapshot_fails(cfg: Config, tmp_root: Path) -> None:
    df = sample_tables(cfg)["profile_features"]
    with pytest.raises(SchemaErrors):
        contracts.write("profile_features", pd.concat([df, df]), cfg=cfg)


def test_concern_rules_read_only_contract_fields(cfg: Config) -> None:
    """Each variable a rule in taxonomy.yaml names is a column of concerns_rule, so rules run as written."""
    columns = set(contracts.schema("concerns_rule", cfg).columns)
    assert cfg.taxonomy.rule_variables() <= columns
    df = contracts.validate("concerns_rule", sample_tables(cfg)["concerns_rule"], cfg)
    for c in cfg.taxonomy.concerns:
        if c.rule:
            df.eval(c.rule)  # every rule evaluates on the contract as written


def test_step1_features_and_e5_signals_are_observable(cfg: Config) -> None:
    columns = set(contracts.schema("profile_features", cfg).columns)
    assert set(cfg.models.who.features) - columns <= set(contracts.DERIVED_FEATURES)  # tenure: ablation only
    signals = {s for v in cfg.world.planted_effects.E5_unstated_goals.signals.values() for s in v}
    assert signals - columns == set(contracts.DERIVED_SIGNALS)


def test_observable_io_refuses_truth_names(cfg: Config, tmp_root: Path) -> None:
    df = sample_truth(cfg)["truth_customers"]
    with pytest.raises(KeyError, match="simulator"):
        contracts.write("truth_customers", df, cfg=cfg)
    with pytest.raises(KeyError):
        contracts.read("truth_customers", cfg=cfg)


def test_only_simulator_writes_truth(cfg: Config, tmp_root: Path) -> None:
    df = sample_truth(cfg)["truth_customers"]
    with pytest.raises(truth.TruthAccessError):
        truth.write_truth("truth_customers", df, cfg=cfg)  # from a test: refused
    with pytest.raises(truth.TruthAccessError):
        run_as("models/segmentation.py", truth.write_truth, "truth_customers", df, cfg=cfg)
    with pytest.raises(truth.TruthAccessError):
        run_as("evaluation/truth_check.py", truth.write_truth, "truth_customers", df, cfg=cfg)
    path = run_as("simulator/customers.py", truth.write_truth, "truth_customers", df, cfg=cfg)
    assert path == tmp_root / "data" / "truth" / "history" / "truth_customers.parquet"


def test_only_allowed_modules_read_truth(cfg: Config, tmp_root: Path) -> None:
    for name, df in sample_truth(cfg).items():
        run_as("simulator/world.py", truth.write_truth, name, df, cfg=cfg)
    for reader in ("simulator/world.py", "evaluation/truth_check.py", "export/dashboard.py"):
        assert len(run_as(reader, truth.read_truth, "truth_customers")) == 1
    for blocked in ("models/stage.py", "features/profile.py", "decision/pipeline.py", "cli.py"):
        with pytest.raises(truth.TruthAccessError):
            run_as(blocked, truth.read_truth, "truth_customers")
    with pytest.raises(truth.TruthAccessError):
        truth.read_truth("truth_customers")


def test_truth_tables_validate(cfg: Config, tmp_root: Path) -> None:
    bad = sample_truth(cfg)["truth_stages"].assign(stage="browsing")
    with pytest.raises(SchemaErrors, match="browsing"):
        run_as("simulator/events.py", truth.write_truth, "truth_stages", bad, cfg=cfg)
