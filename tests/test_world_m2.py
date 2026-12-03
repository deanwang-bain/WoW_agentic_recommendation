"""M2: take-up, events, logged decisions and responses hold their logging rules and the planted mechanics."""

from __future__ import annotations

import ast

import numpy as np
import pandas as pd
import pytest
from conftest import PACKAGE_ROOT, ROOT

from wow_hp.config import Config, load_config, with_overrides
from wow_hp.decision.logging_policy import week_of
from wow_hp.simulator.stages import transition_matrix
from wow_hp.simulator.streams import history_end
from wow_hp.simulator.world import build_world, decisions_table

N = 600


@pytest.fixture(scope="module")
def small_cfg() -> Config:
    return with_overrides(load_config(ROOT / "configs"), {"world.customers.n": N})


@pytest.fixture(scope="module")
def world(small_cfg: Config):
    return build_world(small_cfg)


@pytest.fixture(scope="module")
def dec(world) -> pd.DataFrame:
    return decisions_table(world)


def test_same_seed_same_m2_tables(small_cfg: Config, world) -> None:
    again = build_world(small_cfg)
    for name in ["takeup", "decisions", "maturity"]:
        pd.testing.assert_frame_equal(getattr(world.history, name), getattr(again.history, name), obj=name)
    for name in ["events", "notes", "profile", "outcomes", "effects"]:
        pd.testing.assert_frame_equal(getattr(world, name), getattr(again, name), obj=name)
    assert np.array_equal(world.activity.stage, again.activity.stage)


def test_decisions_log_policy_propensity_holdout_and_tracking(world, dec: pd.DataFrame) -> None:
    lg = world.cfg.policies.logging
    assert dec["tracking_id"].is_unique and dec["tracking_id"].str.fullmatch(r"D\d{8}").all()
    assert dec["policy"].str.fullmatch(rf"{world.cfg.policies.logged_policy.name}:cap\d+").all()
    assert ((dec["propensity"] > 0) & (dec["propensity"] <= 1)).all()
    assert not (dec["holdout"] & dec["delivered"]).any()
    assert dec.groupby("customer_id")["holdout"].nunique().max() == 1, "the holdout is per customer"
    assert abs(dec["explored"].mean() - lg.exploration_epsilon) < 0.02
    assert abs(world.history.arms.holdout.mean() - lg.global_holdout) < 0.04
    assert dec["stage"].isin(world.cfg.taxonomy.stage_ids).all()


def test_weekly_push_cap_holds_across_month_ends(dec: pd.DataFrame) -> None:
    push = dec[(dec["channel"] == "push") & dec["delivered"]]
    per_week = push.groupby(["customer_id", week_of(push["ts"].to_numpy())]).size()
    cap = push.groupby(["customer_id", week_of(push["ts"].to_numpy())])["policy"].first().str.extract(
        r"cap(\d+)")[0].astype(int)
    assert (per_week <= cap).all()


def test_responses_follow_delivery(world) -> None:
    d = world.history.decisions
    assert not (d["opened"] & ~d["delivered"]).any()
    assert not (d["engaged"] & ~d["opened"]).any()
    assert not (d["opted_out"] & ~((d["channel"] == "push") & d["delivered"])).any()


def test_tracking_ids_carry_into_takeup_and_transactions(world, dec: pd.DataFrame) -> None:
    t, tx = world.history.takeup, world.history.transactions
    known = set(dec["tracking_id"])
    assert set(t["tracking_id"].dropna()) <= known
    assert set(tx["tracking_id"].dropna()) <= known
    assert (t["tracking_id"].notna() == (t["source"] == "wow")).all()
    holdout_ids = set(dec.loc[dec["holdout"], "tracking_id"])
    assert not holdout_ids & set(t["tracking_id"].dropna()), "the holdout never books through WoW"
    assert t["takeup_id"].is_unique


def test_outcomes_one_row_per_decision(world, dec: pd.DataFrame) -> None:
    o = world.outcomes
    assert list(o["tracking_id"]) == list(dec["tracking_id"])
    assert o.loc[~o["booked"], "booked_channel"].isna().all()
    assert o.loc[~o["booked"], "early_redemption"].isna().all()
    assert (o["days_to_booking"].dropna() >= 0).all()
    tracked = set(world.history.takeup["tracking_id"].dropna())
    product = dec["action"].isin(["show_products", "rm_handoff", "nudge_to_execute"])
    assert o.loc[product & dec["tracking_id"].isin(tracked), "booked"].all()


def test_early_redemptions_show_as_sales(world) -> None:
    t, tx = world.history.takeup, world.history.transactions
    types = {x.id: x.type for x in world.cfg.products.l2}
    holdable = t[t["held_90d"].eq(False) & ~t["l2"].map(types).isin(["insurance", "service"])]
    holdable = holdable.assign(i=np.arange(len(holdable)))
    out = tx[tx["side"].isin(["sell", "maturity"])][["cust", "l3", "ts"]].rename(columns={"ts": "s_ts"})
    m = holdable.merge(out, on=["cust", "l3"])
    m = m[(m["s_ts"] > m["ts"]) & (m["s_ts"] <= m["ts"] + pd.Timedelta(days=90))]
    assert len(holdable) > 20
    assert holdable["i"].isin(m["i"]).mean() > 0.95


def test_outcome_windows_close_before_the_history_ends(world) -> None:
    t = world.history.takeup
    end = history_end(world.cfg) + pd.Timedelta(days=1)
    late = t["ts"] + pd.Timedelta(days=world.cfg.world.takeup_process.outcome_days) > end
    assert t.loc[late, "held_90d"].isna().all() and t.loc[~late, "held_90d"].notna().all()


def test_events_cover_only_the_event_months(world) -> None:
    ev = world.events
    end = history_end(world.cfg) + pd.Timedelta(days=1)
    assert (ev["ts"] >= world.activity.event_start).all() and (ev["ts"] < end).all()
    assert ev["event"].isin(world.cfg.taxonomy.event_ids).all()
    avatar = ev["channel"] == "avatar"
    assert ev.loc[avatar, "text"].notna().all() and avatar.any()
    assert (world.notes["ts"] < end).all() and len(world.notes)


def test_true_stages_follow_the_planted_transitions(world) -> None:
    s = world.activity.stage
    k = len(world.cfg.taxonomy.stage_ids)
    counts = np.zeros((k, k))
    np.add.at(counts, (s[:, :-1].ravel(), s[:, 1:].ravel()), 1)
    emp = counts / counts.sum(axis=1, keepdims=True)
    assert np.abs(emp - transition_matrix(world.cfg)).max() < 0.02


def test_profile_shows_held_away_only_with_consent(world) -> None:
    pf = world.profile.merge(world.people[["customer_id", "consent_data_sharing"]], on="customer_id")
    assert (pf["held_away_share"].notna() == pf["consent_data_sharing"]).all()
    assert pf["self_direction_share"].between(0, 1).all()


def test_truth_effects_cover_every_planted_effect(world) -> None:
    planted = {e.split("_")[0] for e in world.cfg.world.planted_effects.model_dump()}
    assert planted == set(world.effects["effect"])


def test_logging_policy_reads_no_truth() -> None:
    tree = ast.parse((PACKAGE_ROOT / "decision" / "logging_policy.py").read_text(encoding="utf-8"))
    names = [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    names += [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    assert not [x for x in names if "simulator" in x or "truth" in x]


def test_concerns_only_fall_and_respect_the_floor(world) -> None:
    ch = world.history.concern_changes
    assert len(ch)
    start = world.intensity.to_numpy()[ch["cust"].to_numpy(dtype=int), ch["k"].to_numpy(dtype=int)]
    assert (ch["intensity"].to_numpy() <= start + 1e-12).all()
    lvl = ch["intensity"].to_numpy()
    assert ((lvl == 0) | (lvl >= world.cfg.world.concern_floor)).all()
    steps = ch.sort_values("ts").groupby(["cust", "k"])["intensity"].diff().dropna()
    assert (steps <= 1e-12).all()
    end = history_end(world.cfg) + pd.Timedelta(days=1)
    assert (ch["ts"] >= world.history.holdings["as_of"].min() - pd.Timedelta(days=31)).all() and (ch["ts"] < end).all()


def test_idle_cash_measurement_tracks_the_truth_before_the_logged_months(world) -> None:
    from wow_hp.simulator.history import intensity_at

    cr = world.history.concerns_rule
    ends = sorted(cr["as_of"].unique())
    when = pd.Timestamp(ends[len(ends) - world.cfg.world.calendar.decision_log_months - 1])
    d = cr[(cr["as_of"] == when) & cr["planned_cash_share"].notna()].set_index("customer_id")
    c = intensity_at(world.intensity, world.history.concern_changes, when + pd.Timedelta(days=1))["idle_cash"]
    above = d["cash_share"] - d["planned_cash_share"]
    implied = world.cfg.world.measurement["idle_cash"].coef[1] * c.reindex(d.index)
    assert above.rank().corr(implied.rank()) > 0.5  # maturities paid to cash make a few large outliers
    assert (above - implied).abs().median() < 0.01
