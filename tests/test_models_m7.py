"""M7, step 6: next best action end to end on a small world, plus unit checks on the rules, wording and inputs."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pandas as pd
import pytest
from conftest import ROOT

from wow_hp import contracts
from wow_hp.config import Config, load_config, with_overrides
from wow_hp.contracts.outputs import RUN
from wow_hp.decision.latency import lognormal
from wow_hp.decision.wording import Shelf, check_messages, compose
from wow_hp.evaluation.run import Context, evaluate_step_6, load_metrics, save_metrics
from wow_hp.features import tables as T
from wow_hp.features.decisions import anxiety_scores, maturity_lead, pushes_before_in_week
from wow_hp.features.events import event_store
from wow_hp.models.train import train_steps_1_2
from wow_hp.models.train_action import STEP6, train_step_6
from wow_hp.models.train_matching import train_step_3
from wow_hp.models.train_product import train_step_4
from wow_hp.models.train_stage import train_step_5
from wow_hp.rules.guardrails import after_cooling_off, consent_ok, cooled_off
from wow_hp.rules.push_limits import after_quiet_hours, in_quiet_hours, under_weekly_limit
from wow_hp.rules.stage_gate import gated_action

N = 1500


def _quiet(_msg: str) -> None:
    pass


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from wow_hp.simulator.world import make_world

    root = tmp_path_factory.mktemp("m7")
    shutil.copytree(ROOT / "configs", root / "configs")
    mp = pytest.MonkeyPatch()
    mp.setenv("WOW_HP_ROOT", str(root))
    cfg = with_overrides(load_config(root / "configs"), {"world.customers.n": N})
    make_world(cfg, log=_quiet)
    for step in (train_steps_1_2, train_step_3, train_step_4, train_step_5, train_step_6):
        step(cfg, log=_quiet)
    ctx = Context(tables=T.load(cfg, list(STEP6)), inputs=None, segments=None, goal_scores=None,
                  concern_scores=None, segment_variants={})
    results = {"action": evaluate_step_6(cfg, ctx, log=_quiet)}
    yield cfg, results, ctx
    mp.undo()


def _nba(cfg: Config) -> pd.DataFrame:
    return contracts.read("next_actions", run=RUN, cfg=cfg)


def test_one_action_per_customer_within_the_rules(run) -> None:
    cfg, results, _ = run
    po = cfg.policies
    nba = _nba(cfg)
    contracts.validate("next_actions", nba, cfg=cfg)
    assert len(nba) == N and nba["tracking_id"].is_unique
    assert (nba["policy"] == "wow_v1").all()
    push = nba["channel"] == "push"
    assert not (nba["holdout"] & nba["delivered"]).any()
    assert not in_quiet_hours(cfg, nba.loc[push, "send_at"]).any()
    assert not (push & nba["opted_out"]).any()
    assert not (push & (nba["pushes_this_week"] >= po.pushes.max_per_week)).any()
    assert nba.loc[nba["cooled_off"], "products"].isna().all()
    assert ((nba["channel"] == "rm_brief") == (nba["action"] == "rm_handoff")).all()
    # products only where the stage allows them
    no_products = [s for s, g in po.stage_gate.items() if g.show_products is False]
    assert nba.loc[nba["stage"].isin(no_products), "products"].isna().all()
    # logged exploration: a propensity on every decision; explored ones below one
    assert (nba.loc[nba["explored"], "propensity"] < 1).all()
    assert nba.loc[nba["uplift"].isna(), "propensity"].eq(1).all()
    # maturity reminders due after the best lead band wait for it, and count the days from the send date
    later = push & (nba["send_at"] > nba["decided_at"] + pd.Timedelta(days=1))
    assert (nba.loc[later, "action"] == "nudge_to_execute").all() and (nba.loc[later, "trigger"] == "maturity").all()
    lo, hi = (int(x) for x in results["action"]["lead"]["best_band"].split("–"))
    assert nba.loc[later, "message"].str.contains(f"in {round((lo + hi) / 2)} days", regex=False).all()


def test_actions_follow_the_stage_gate(run) -> None:
    cfg, _, _ = run
    nba = _nba(cfg)
    for s, g in cfg.policies.stage_gate.items():
        ok = {g.does, g.on_trigger, "portfolio_update", "rm_handoff"} - {None}
        got = set(nba.loc[nba["stage"] == s, "action"])
        assert got <= ok, (s, got - ok)
        quiet = nba[(nba["stage"] == s) & ~nba["material"]]
        if g.on_trigger:  # quiet unless something matters
            assert (quiet["action"] == g.does).all()


def test_every_message_passes_and_the_checks_catch_faults(run) -> None:
    cfg, results, _ = run
    nba = _nba(cfg)
    assert nba["compliant"].all() and nba["grounded"].all()
    risk = cfg.models.action.risk_statement
    named = nba["products"].notna()
    assert nba.loc[named, "message"].str.contains(risk, regex=False).all()
    for f in results["action"]["next_best_action"]["faults"]:
        assert f["n"] > 0 and f["caught"] == 1.0 and f["flagged_clean"] == 0.0, f
    ctx = json.loads(nba["context"].iloc[0])
    assert {"stage", "segment", "tone", "concerns", "products_to_mention", "must", "facts"} <= set(ctx)


def test_targets_reported_and_delays_simulated(run) -> None:
    cfg, results, _ = run
    a = results["action"]
    assert {t["metric"] for t in a["targets"]} == set(cfg.models.action.targets)
    assert a["next_best_action"]["delays_simulated"] is True
    nba = _nba(cfg)
    lat = cfg.world.latency
    assert np.median(nba["trigger_to_message_min"]) == pytest.approx(lat.trigger_to_message_minutes.median, rel=0.1)
    assert len(a["lead"]["model_bands"]) == len(cfg.models.action.lead_bands)
    assert a["fatigue"]["knee"] in cfg.models.action.fatigue_knees


def test_training_is_deterministic(run) -> None:
    cfg, _, _ = run
    before = _nba(cfg)
    train_step_6(cfg, log=_quiet)
    pd.testing.assert_frame_equal(before, _nba(cfg))


def test_sim_only_checks_and_report(run) -> None:
    from wow_hp.evaluation.report_m7 import write_report
    from wow_hp.evaluation.truth_check import check_action

    cfg, results, ctx = run
    sim = check_action(cfg, results["action"], ctx.action)
    for e in ("e7", "e8", "e10"):
        assert sim[e]["status"] in {"recovered", "partial", "missed"}
    assert 0 <= sim["e8"]["anxiety_auc"] <= 1
    save_metrics({**results, "sim_only": {"action": sim}})
    text = write_report(cfg, load_metrics()).read_text(encoding="utf-8")
    for s in ("Illustrative, synthetic data", "simulation only", "E7", "E8", "E10", "simulated"):
        assert s in text


# ---------------------------------------------------------------------------------------------- unit checks


def test_stage_gate_and_push_limits(cfg: Config) -> None:
    stages = np.array(["monitor_review", "monitor_review", "plan", "understand", "optimize", "transact"], dtype=object)
    live = np.array([False, True, False, True, False, False])
    assert gated_action(cfg, stages, live).tolist() == [
        "quiet", "portfolio_update", "planning_help", "portfolio_update", "show_products", "nudge_to_execute"]
    ts = pd.to_datetime(pd.Series(["2027-01-01 23:30", "2027-01-02 03:00", "2027-01-02 12:00", "2027-01-02 08:00"]))
    assert in_quiet_hours(cfg, ts).tolist() == [True, True, False, False]
    moved = pd.to_datetime(after_quiet_hours(cfg, ts))
    assert [str(x) for x in moved] == ["2027-01-02 08:00:00", "2027-01-02 08:00:00", "2027-01-02 12:00:00",
                                       "2027-01-02 08:00:00"]
    assert under_weekly_limit(cfg, np.array([0, 1, 2, 3])).tolist() == [True, True, False, False]


def test_guardrails(cfg: Config) -> None:
    thr = cfg.policies.pushes.cooling_off_anxiety
    cooled = cooled_off(cfg, np.array([thr + 0.1, thr + 0.1, thr - 0.1]), np.array([True, False, True]))
    assert cooled.tolist() == [True, False, False]
    acts = after_cooling_off(np.array(["show_products", "nudge_to_execute", "rm_handoff"], dtype=object),
                             np.array([True, True, True]))
    assert acts.tolist() == ["portfolio_update", "nudge_to_execute", "portfolio_update"]
    need = cfg.policies.consent_needed[0]
    assert consent_ok(cfg, np.array([need, need, "fd_ladder"]), np.array([True, False, False])).tolist() == [
        True, False, True]


def test_wording_and_checks_on_a_hand_made_message(cfg: Config) -> None:
    l3 = pd.DataFrame({"l3": ["a1", "b1", "c1"], "name": ["Alpha fund", "Beta 5-year bond", "Gamma note"]})
    shelf = Shelf.from_tables(l3)
    ctx = {"stage": "optimize", "stage_name": "Optimize", "rule_stage": "monitor_review", "segment": "preserver",
           "tone": "", "risk_profile": 3, "cka_passed": True,
           "concerns": [{"concern": "idle_cash", "name": "Too much idle cash", "score": 0.9, "rule": True}],
           "goal": None, "trigger": None, "holdings_to_mention": [],
           "products_to_mention": [{"l3": "b1", "name": "Beta 5-year bond", "l2": "single_bonds", "reason": "x"}],
           "must": ["risk_statement"], "facts": {"tracking_id": "W20270101-C1"}}
    risk = cfg.models.action.risk_statement
    msg = compose(cfg, ctx, "show_products", risk)
    assert msg.startswith(cfg.models.action.tones["preserver"].opener) and "Beta 5-year bond" in msg and risk in msg
    row = {"context": json.dumps(ctx), "channel": "push", "send_at": pd.Timestamp("2027-01-01 08:00"),
           "delivered": True, "holdout": False, "opted_out": False, "pushes_this_week": 0, "consent_data_sharing": True}
    variants = {
        "clean": msg,
        "unlisted": msg + " Or Gamma note.",
        "no_risk": msg.replace(risk, ""),
        "promise": msg + " A guaranteed win.",
        "ungrounded": msg + " It paid 9% last year.",
    }
    d = pd.DataFrame([{**row, "message": m} for m in variants.values()], index=list(variants))
    c = check_messages(cfg, d, shelf)
    assert c.loc["clean"].all()
    assert not c.loc["unlisted", "check_only_listed_products"] and not c.loc["no_risk", "check_risk_statement"]
    assert not c.loc["promise", "check_no_return_promises"] and not c.loc["ungrounded", "grounded"]
    assert c.loc["ungrounded", "compliant"]  # grounded is reported beside compliance, not inside it
    late = d.loc[["clean"]].assign(send_at=pd.Timestamp("2027-01-01 23:00"))
    assert not check_messages(cfg, late, shelf)["check_quiet_hours_consent_limits"].iloc[0]


def test_lognormal_matches_its_spread(cfg: Config) -> None:
    spread = cfg.world.latency.trigger_to_message_minutes
    x = lognormal(spread, 200_000, np.random.default_rng(0))
    assert np.median(x) == pytest.approx(spread.median, rel=0.02)
    assert np.quantile(x, 0.95) == pytest.approx(spread.p95, rel=0.03)


def test_decision_inputs(cfg: Config) -> None:
    ts = pd.to_datetime(["2026-12-28 09:00", "2026-12-29 09:00", "2026-12-30 09:00", "2027-01-04 09:00"])
    d = pd.DataFrame({"customer_id": ["A", "A", "A", "A"], "ts": ts, "channel": ["push", "push", "in_app", "push"],
                      "delivered": [True, True, True, True], "trigger_type": ["money_moving"] * 4,
                      "action": ["nudge_to_execute"] * 4, "l2": ["fd_ladder", None, None, None]})
    assert pushes_before_in_week(d).tolist() == [0, 1, 2, 0]  # a new week starts on Monday 4 Jan
    tx = pd.DataFrame({"customer_id": ["A"], "l2": ["fd_ladder"], "side": ["maturity"],
                       "ts": pd.to_datetime(["2027-01-27 09:00"])})
    lead = maturity_lead(d, tx)
    assert lead[0] == pytest.approx(30.0) and np.isnan(lead[1:]).all()

    days = pd.date_range("2026-01-01", periods=120)
    quiet = [("A", str(day.date()) + " 10:00:00", f"S{i}", "open_alert") for i, day in enumerate(days[:100:10])]
    burst = [("A", str(days[110].date()) + f" 1{k}:00:00", f"B{k}", "open_alert") for k in range(6)]
    ev = pd.DataFrame(quiet + burst, columns=["customer_id", "ts", "session_id", "event"])
    ev["ts"] = pd.to_datetime(ev["ts"])
    st = event_store(cfg, ev.assign(channel="app", text=""), pd.Index(["A"], name="customer_id"), days[-1])
    a = anxiety_scores(cfg, st)
    assert a.shape == (1, len(st.days) + 1)
    assert a[0, 112] > cfg.policies.pushes.cooling_off_anxiety > a[0, 100]  # the burst counts from the next day
    assert a[0, 110] < cfg.policies.pushes.cooling_off_anxiety < a[0, 111]  # nothing from the day itself
