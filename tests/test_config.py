"""Every config file loads, and the files agree with each other. A typo must fail here, not in a model."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from wow_hp.config import PRODUCT_TYPES, Config, load_config, parse_target


def _broken(tmp_root: Path, file: str, edit) -> Path:
    """Copy of the configs with one file edited by `edit(data)`."""
    path = tmp_root / "configs" / f"{file}.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    edit(data)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return tmp_root / "configs"


def test_all_configs_load(cfg: Config) -> None:
    tx, pr = cfg.taxonomy, cfg.products
    assert (len(tx.goals), len(tx.concerns), len(tx.segments), len(tx.stages), len(tx.events)) == (7, 10, 5, 5, 13)
    assert (len(pr.l1), len(pr.l2), len(pr.l3)) == (9, 19, 24)
    assert cfg.world.planted_effects.ids() == [f"E{i}" for i in range(1, 12)]
    assert cfg.genai.enabled is False  # tests and default runs never call a language model


def test_stage_anchors_and_hub(cfg: Config) -> None:
    tx = cfg.taxonomy
    assert tx.hub == "monitor_review"
    anchors = {e.id: e.anchor for e in tx.events if e.anchor}
    assert anchors == {"use_goal_planner": "plan", "submit_order": "transact", "idle_7d": "monitor_review"}


def test_three_concerns_have_no_rule(cfg: Config) -> None:
    no_rule = {c.id for c in cfg.taxonomy.concerns if c.rule is None}
    assert no_rule == {"retirement_short", "currency_mismatch", "spread_across_banks"}


def test_product_names_with_commas_survive_yaml(cfg: Config) -> None:
    """Unquoted commas inside a flow mapping used to cut these names short."""
    names = {x.id: x.name for x in cfg.products.l3}
    assert names["tl_20y"] == "Term life, 20 years"
    assert names["bl_sgd_govt"] == "SGD government bond ladder, 2–5 years"


def test_l3_type_falls_back_to_l2(cfg: Config) -> None:
    pr = cfg.products
    types = {x.id: pr.l3_type(x) for x in pr.l3}
    assert types["geq_index_etf"] == "etf" and types["geq_quality"] == "fund"
    assert set(types.values()) <= set(PRODUCT_TYPES)


def test_e6_rows_sum_to_one(cfg: Config) -> None:
    tr = cfg.world.planted_effects.E6_stage_dynamics.transitions
    assert set(tr) == set(cfg.taxonomy.stage_ids)
    for row in tr.values():
        assert sum(row.values()) == pytest.approx(1.0)


def test_unknown_key_fails(tmp_root: Path) -> None:
    path = _broken(tmp_root, "policies", lambda d: d.update(concentraton_limit=0.2))
    with pytest.raises(ValueError, match="concentraton_limit"):
        load_config(path)


def test_unknown_concern_in_expert_link_fails(tmp_root: Path) -> None:
    path = _broken(tmp_root, "products", lambda d: d["l2"][0]["expert"].append("idle_money"))
    with pytest.raises(ValueError, match="idle_money"):
        load_config(path)


def test_transition_row_must_sum_to_one(tmp_root: Path) -> None:
    def edit(d: dict) -> None:
        d["planted_effects"]["E6_stage_dynamics"]["transitions"]["plan"]["plan"] = 0.9

    with pytest.raises(ValueError, match=r"E6 transitions\.plan"):
        load_config(_broken(tmp_root, "world", edit))


def test_segment_ids_must_match_everywhere(tmp_root: Path) -> None:
    def edit(d: dict) -> None:
        d["pushes"]["materiality_threshold"]["saver"] = d["pushes"]["materiality_threshold"].pop("planner")

    with pytest.raises(ValueError, match="materiality_threshold"):
        load_config(_broken(tmp_root, "policies", edit))


def test_parse_target() -> None:
    assert parse_target(">= 0.35") == (">=", 0.35, False)
    assert parse_target("<= 15") == ("<=", 15.0, False)
    assert parse_target("== 0").met(0) and not parse_target("== 0").met(1)
    spec = parse_target("+2 pts or better")
    assert spec.op == ">=" and spec.value == pytest.approx(0.02) and spec.vs_baseline
    assert parse_target("+15 pts").value == pytest.approx(0.15)
    for bad in ("better than before", "0.35"):
        with pytest.raises(ValueError):
            parse_target(bad)


def test_every_target_states_its_direction(cfg: Config) -> None:
    """A bare number is ambiguous (precision_min is a minimum, trigger_to_message_p95_min is in minutes)."""
    m = cfg.models
    for targets in (m.who.targets, m.who.sim_only, m.matters.targets, m.interest.targets, m.product.targets,
                    m.action.targets):
        for text in targets.values():
            assert parse_target(text).op in (">=", "<=", "==")
    assert parse_target(m.action.targets["trigger_to_message_p95_min"]).op == "<="


def test_target_without_direction_fails(tmp_root: Path) -> None:
    path = _broken(tmp_root, "models", lambda d: d["who"]["targets"].update(silhouette=0.35))
    with pytest.raises(ValueError, match="silhouette"):  # a bare number is not text with a direction
        load_config(path)
