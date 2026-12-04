"""M6, step 5: the stage model end to end on a small world, plus unit checks on the event store and filter."""

from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest
from conftest import ROOT

from wow_hp import contracts
from wow_hp.config import Config, load_config, with_overrides
from wow_hp.contracts.outputs import RUN
from wow_hp.evaluation.run import Context, evaluate_step_5, load_metrics, save_metrics
from wow_hp.features import tables as T
from wow_hp.features.events import event_store, rule_stage_days, rule_stage_events
from wow_hp.models.stage import _poisson, day_matrix, filter_customers, forward
from wow_hp.models.train_stage import STEP5, load_store, train_step_5

N = 1500


def _quiet(_msg: str) -> None:
    pass


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from wow_hp.simulator.world import make_world

    root = tmp_path_factory.mktemp("m6")
    shutil.copytree(ROOT / "configs", root / "configs")
    mp = pytest.MonkeyPatch()
    mp.setenv("WOW_HP_ROOT", str(root))
    cfg = with_overrides(load_config(root / "configs"), {"world.customers.n": N})
    make_world(cfg, log=_quiet)
    train_step_5(cfg, log=_quiet)
    ctx = Context(tables=T.load(cfg, list(STEP5)), inputs=None, segments=None, goal_scores=None,
                  concern_scores=None, segment_variants={})
    results = {"when": evaluate_step_5(cfg, ctx, log=_quiet)}
    yield cfg, results, ctx
    mp.undo()


def test_outputs_match_their_contracts(run) -> None:
    cfg, _, _ = run
    stages = contracts.read("stages", run=RUN, cfg=cfg)
    contracts.validate("stages", stages, cfg=cfg)
    assert len(stages) == N
    p = stages[[f"p_{s}" for s in cfg.taxonomy.stage_ids]].to_numpy()
    assert np.allclose(p.sum(axis=1), 1, atol=1e-5)
    assert (stages["stage"].to_numpy() == np.array(cfg.taxonomy.stage_ids)[p.argmax(axis=1)]).all()
    ev = contracts.read("stage_events", run=RUN, cfg=cfg)
    contracts.validate("stage_events", ev, cfg=cfg)
    assert ev.groupby("customer_id").size().max() == cfg.models.when.events_kept
    assert ev.groupby("customer_id")["ts"].apply(lambda s: s.is_monotonic_increasing).all()


def test_states_are_named_once_each(run) -> None:
    cfg, results, _ = run
    w = results["when"]
    assert sorted(w["seeded_as"]) == sorted(cfg.taxonomy.stage_ids)  # a permutation of the seeds
    for row in w["naming"]:
        anchor = next((e.id for e in cfg.taxonomy.events if e.anchor == row["stage"]), None)
        if anchor:
            assert row["named_by"] == f"anchor {anchor}" and row[f"lift_{anchor}"] > 1
        else:
            assert row["named_by"] == "stage cycle"
    assert np.allclose(np.asarray(w["transitions"]).sum(axis=1), 1, atol=1e-3)


def test_checks_meet_the_label_free_targets(run) -> None:
    cfg, results, _ = run
    w = results["when"]
    assert {t["metric"] for t in w["targets"]} == set(cfg.models.when.targets)
    assert w["loglik_gain"] > 0 and w["next_action_lift"] > 1
    assert 0 <= w["switches_per_session"] <= 1
    assert w["stage_before_order"] > w["stage_before_order_base"]
    assert len(w["example"]["events"]) > 0


def test_forward_filter_agrees_with_hmmlearn(run) -> None:
    _, _, ctx = run
    ev = ctx.stage
    model, store = ev.model, ev.store
    rows = ev.test_rows[:5]
    h = model.hmm
    _, alpha, loglik = forward(h.startprob_, h.transmat_, h.emissionprob_, h.rate_, store.counts(rows),
                                   store.sessions[rows], store.base[rows])
    for i, r in enumerate(rows):
        x = day_matrix(store, np.array([r]))
        assert loglik[i] == pytest.approx(h.score(x), rel=1e-9)
        assert np.allclose(alpha[i, -1], h.predict_proba(x)[-1], atol=1e-5)  # filtered = smoothed on the last day


def test_event_probabilities_add_up_to_the_day(run) -> None:
    """After a day's last event, adding the session count gives the end-of-day stage."""
    _, _, ctx = run
    ev = ctx.stage
    st, f, h = ev.store, ev.filtered, ev.model.hmm
    seen = st.seen[st.code[f.pos]]
    key = st.cust[f.pos].astype(np.int64) * len(st.days) + st.day[f.pos]
    last = seen & np.r_[key[1:] != key[:-1], True]
    local = np.full(len(st.ids), -1)
    local[f.rows] = np.arange(len(f.rows))
    c, d = local[st.cust[f.pos[last]]], st.day[f.pos[last]]
    pois = _poisson(st.sessions[st.cust[f.pos[last]], d].astype(float), st.base[st.cust[f.pos[last]]], h.rate_)
    got = f.after[last] * np.exp(pois - pois.max(axis=1, keepdims=True))
    got /= got.sum(axis=1, keepdims=True)
    assert np.allclose(got, f.alpha[c, d], atol=1e-4)


def test_training_is_deterministic(run) -> None:
    cfg, _, _ = run
    before = {n: contracts.read(n, run=RUN, cfg=cfg) for n in ("stages", "stage_events")}
    train_step_5(cfg, log=_quiet)
    for n, df in before.items():
        pd.testing.assert_frame_equal(df, contracts.read(n, run=RUN, cfg=cfg), obj=n)


def test_sim_only_checks_and_report(run) -> None:
    from wow_hp.evaluation.report_m6 import write_report
    from wow_hp.evaluation.truth_check import check_when

    cfg, results, ctx = run
    sim = check_when(cfg, results["when"], ctx.stage)
    assert sim["e6"]["status"] in {"recovered", "partial", "missed"}
    cm = np.asarray(sim["confusion"]["filtered"])
    assert cm.shape == (5, 5) and np.allclose(cm.sum(axis=1), 1, atol=1e-3)  # stored to four decimals
    save_metrics({**results, "sim_only": {"when": sim}})
    text = write_report(cfg, load_metrics()).read_text(encoding="utf-8")
    assert "Illustrative, synthetic data" in text and "simulation only" in text and "E6" in text


def test_whole_store_filters_like_blocks(run) -> None:
    cfg, _, ctx = run
    store, _ = load_store(cfg, ctx.tables)
    rows = np.arange(10)
    one = filter_customers(ctx.stage.model, store, rows)
    two = [filter_customers(ctx.stage.model, store, rows[i:i + 1]) for i in range(len(rows))]
    assert np.allclose(one.loglik, [t.loglik[0] for t in two])
    assert np.allclose(one.after, np.concatenate([t.after for t in two]))


# ------------------------------------------------------------------ unit checks on a hand-made event store


def _events(rows: list[tuple[str, str, str, str]]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["customer_id", "ts", "session_id", "event"])
    df["ts"] = pd.to_datetime(df["ts"], format="%Y-%m-%d %H:%M:%S")
    return df.assign(channel="app", text="")


def test_event_store_and_rule_stage(cfg: Config) -> None:
    ev = _events([
        ("A", "2026-01-01 09:00:00", "S1", "open_overview"),
        ("A", "2026-01-01 09:01:00", "S1", "use_goal_planner"),
        ("A", "2026-01-04 10:00:00", "S2", "compare_products"),
        ("A", "2026-01-09 10:00:00", "S3", "open_overview"),
        ("A", "2026-01-16 09:00:00", "I1", "idle_7d"),
        ("B", "2026-01-02 23:59:30", "S4", "submit_order"),
        ("B", "2026-01-03 00:00:30", "S4", "open_overview"),  # same session past midnight
    ])
    ids = pd.Index(["A", "B"], name="customer_id")
    st = event_store(cfg, ev, ids, pd.Timestamp("2026-01-20"))
    assert len(st.days) == 20 and st.days[0] == pd.Timestamp("2026-01-01")
    assert st.sessions[0].tolist()[:9] == [1, 0, 0, 1, 0, 0, 0, 0, 1] and st.sessions[1].sum() == 1
    assert st.sessions[1, 1] == 1  # B's session counts on the day it started
    counts = st.counts(np.array([0, 1]))
    assert counts.sum() == 6  # the idle event is not among the day's events
    assert counts[1, 1].sum() == 2
    assert st.base[0] == pytest.approx(3 / 20)

    stages = cfg.taxonomy.stage_ids
    days = rule_stage_days(cfg, st, np.array([0, 1]))
    plan, transact, hub = stages.index("plan"), stages.index("transact"), stages.index(cfg.taxonomy.hub)
    assert days[0, :7].tolist() == [plan] * 7 and days[0, 7] == hub  # anchor_days = 7
    assert days[1, 0] == hub and days[1, 1:8].tolist() == [transact] * 7 and days[1, 8] == hub
    before = rule_stage_events(cfg, st, st.select(np.array([0, 1])))
    assert [stages[i] for i in before] == ["monitor_review", "monitor_review", "plan", "monitor_review",
                                           "monitor_review", "monitor_review", "transact"]
