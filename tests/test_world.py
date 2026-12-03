"""M1–M2: a small world is deterministic, matches its contracts and holds the planted structure."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import ROOT

from wow_hp import contracts
from wow_hp.config import Config, load_config, with_overrides
from wow_hp.contracts.truth import TruthAccessError, read_truth, truth_path
from wow_hp.simulator.world import CUSTOMER_COLUMNS, build_world, make_world

N = 600


@pytest.fixture(scope="module")
def small_cfg() -> Config:
    return with_overrides(load_config(ROOT / "configs"), {"world.customers.n": N})


@pytest.fixture(scope="module")
def world(small_cfg: Config):
    return build_world(small_cfg)


def test_same_seed_same_world(small_cfg: Config, world) -> None:
    again = build_world(small_cfg)
    pd.testing.assert_frame_equal(world.people, again.people)
    pd.testing.assert_frame_equal(world.history.holdings, again.history.holdings)
    pd.testing.assert_frame_equal(world.history.transactions, again.history.transactions)
    pd.testing.assert_frame_equal(world.history.concerns_rule, again.history.concerns_rule)


def test_other_seed_other_world(small_cfg: Config, world) -> None:
    other = build_world(with_overrides(small_cfg, {"world.seed": small_cfg.world.seed + 1}))
    assert not world.people["segment"].equals(other.people["segment"])


def test_written_tables_match_contracts(tmp_root: Path, small_cfg: Config) -> None:
    make_world(small_cfg, log=lambda _msg: None)
    for name in contracts.observable_schemas(small_cfg):
        df = contracts.read(name, cfg=small_cfg)
        contracts.validate(name, df, cfg=small_cfg)
        assert len(df), name
    for name in ["truth_customers", "truth_concerns", "truth_goals", "truth_stages", "truth_effects"]:
        assert truth_path(name).exists()
    assert (tmp_root / "reports" / "m1_world.md").exists()
    m2 = (tmp_root / "reports" / "m2_truth.md").read_text(encoding="utf-8")
    assert "Illustrative, synthetic data" in m2
    assert all(f"### E{i} " in m2 for i in range(1, 12))
    # Tests are not allowed to read truth: the guard holds at runtime too.
    with pytest.raises(TruthAccessError):
        read_truth("truth_customers")


def test_observable_customers_hide_segment_and_traits(world) -> None:
    assert "segment" not in CUSTOMER_COLUMNS
    assert not set(CUSTOMER_COLUMNS) & set(world.cfg.world.segment_traits)


def test_stated_goals_only_for_customers_with_a_fact_find(tmp_root: Path, small_cfg: Config) -> None:
    make_world(small_cfg, log=lambda _msg: None)
    cust = contracts.read("customers", cfg=small_cfg)
    stated = contracts.read("stated_goals", cfg=small_cfg)
    with_ff = set(cust.loc[cust["fact_find_date"].notna(), "customer_id"])
    assert set(stated["customer_id"]) <= with_ff
    share = cust["fact_find_date"].notna().mean()
    assert abs(share - small_cfg.world.customers.fact_find_share) < 0.06


def test_holdings_add_up(world) -> None:
    h = world.history
    assert (h.holdings["value_sgd"] >= 0).all()
    assert (h.transactions["amount_sgd"] > 0).all()
    held = h.holdings.groupby(["customer_id", "as_of"])["value_sgd"].sum()
    cr = h.concerns_rule.set_index(["customer_id", "as_of"])
    aum = cr["aum"].reindex(held.index)
    assert (aum + 1e-6 >= held).all(), "AUM includes cash, so it is never below the holdings"
    assert cr["cash_share"].between(0, 1).all()
    assert len(h.returns) == 12 * world.cfg.world.calendar.history_years


def test_rules_evaluate_on_concerns_rule(world) -> None:
    d = world.history.concerns_rule
    last = d[d["as_of"] == d["as_of"].max()]
    for con in world.cfg.taxonomy.concerns:
        if con.rule:
            fires = last.eval(con.rule).fillna(False).astype(bool)
            assert 0 < fires.mean() < 1, con.id


def test_measurable_inputs_follow_true_intensity(world) -> None:
    d = world.history.concerns_rule
    last = d[d["as_of"] == d["as_of"].max()].set_index("customer_id")
    c = world.intensity.loc[last.index]
    pairs = {"concentration": "max_exposure_share", "risk_above_profile": "portfolio_risk"}
    for concern, column in pairs.items():
        x = last[column] - (last["risk_profile"] if concern == "risk_above_profile" else 0)
        assert np.corrcoef(c[concern], x)[0, 1] > 0.2, concern


def test_traders_trade_more_and_use_the_app(world) -> None:
    t = world.history.transactions
    trades = t[t["side"].isin(["buy", "sell"]) & (t["channel"] != "auto")]
    seg = world.people.set_index("customer_id")["segment"]
    per = trades.groupby("customer_id").size().reindex(seg.index).fillna(0).groupby(seg).mean()
    assert per["trader"] > 3 * per["delegator"]
    app = (trades["channel"] == "app").groupby(trades["customer_id"].map(seg)).mean()
    assert app["trader"] > app["delegator"]
