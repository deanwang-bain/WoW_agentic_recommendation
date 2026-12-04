"""M3, steps 1–2: segments, goals and concerns, end to end on a small world in a scratch root."""

from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest
from conftest import ROOT, sample_tables

from wow_hp import contracts
from wow_hp.config import Config, load_config, with_overrides
from wow_hp.contracts.outputs import RUN
from wow_hp.evaluation.matters import ece
from wow_hp.evaluation.run import evaluate_steps_1_2, load_metrics, save_metrics
from wow_hp.evaluation.who import matched_agreement, separation
from wow_hp.features.goals import MENTION_PREFIX, RULE_PREFIX
from wow_hp.features.text import match_texts
from wow_hp.models.common import models_dir
from wow_hp.models.train import GOALS, train_steps_1_2
from wow_hp.rules.concerns import evaluable, rule_inputs
from wow_hp.rules.segment import life_stage

N = 1500


def _quiet(_msg: str) -> None:
    pass


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from wow_hp.simulator.world import make_world

    root = tmp_path_factory.mktemp("m3")
    shutil.copytree(ROOT / "configs", root / "configs")
    mp = pytest.MonkeyPatch()
    mp.setenv("WOW_HP_ROOT", str(root))
    cfg = with_overrides(load_config(root / "configs"), {"world.customers.n": N})
    make_world(cfg, log=_quiet)
    train_steps_1_2(cfg, log=_quiet)
    results, ctx = evaluate_steps_1_2(cfg, log=_quiet)
    yield cfg, results, ctx
    mp.undo()


def test_outputs_match_their_contracts_and_cover_everyone(run) -> None:
    cfg, _, _ = run
    sizes = {"segments": 1, "goal_scores": len(cfg.taxonomy.goal_ids), "concern_scores": len(cfg.taxonomy.concern_ids)}
    for name, per in sizes.items():
        df = contracts.read(name, run=RUN, cfg=cfg)
        contracts.validate(name, df, cfg=cfg)
        assert len(df) == N * per, name


def test_segments_named_one_to_one_with_memberships(run) -> None:
    cfg, _, ctx = run
    seg = ctx.segments
    p = seg[[f"p_{s}" for s in cfg.taxonomy.segment_ids]]
    assert np.allclose(p.sum(axis=1), 1)
    assert np.allclose(seg["ai_conf"], p.max(axis=1))
    named = p.idxmax(axis=1).str.removeprefix("p_")
    assert (named == seg["ai_segment"]).mean() > 0.99  # predict and the largest membership agree
    assert seg["ai_segment"].nunique() == cfg.models.who.k


def test_training_is_deterministic(run) -> None:
    cfg, _, _ = run
    before = {n: contracts.read(n, run=RUN, cfg=cfg) for n in ("segments", "goal_scores", "concern_scores")}
    train_steps_1_2(cfg, log=_quiet)
    for n, df in before.items():
        pd.testing.assert_frame_equal(df, contracts.read(n, run=RUN, cfg=cfg), obj=n)


def test_split_follows_the_fact_finds(run) -> None:
    cfg, _, ctx = run
    gs = ctx.goal_scores.drop_duplicates("customer_id").set_index("customer_id")["split"]
    ff = contracts.read("customers", cfg=cfg).set_index("customer_id")["fact_find_date"].notna()
    assert ((gs == "unlabelled") == ~ff.reindex(gs.index)).all()
    test_share = (gs == "test").sum() / ff.sum()
    assert abs(test_share - cfg.models.matters.holdout_share) < 0.06
    stated = contracts.read("stated_goals", cfg=cfg)
    on_file = set(zip(stated["customer_id"], stated["goal"], strict=True))
    flagged = ctx.goal_scores[ctx.goal_scores["stated"]]
    assert set(zip(flagged["customer_id"], flagged["goal"], strict=True)) == on_file


def test_models_never_see_fact_find_only_inputs_or_their_own_weak_label(run) -> None:
    import joblib

    _, _, ctx = run
    assert {"planned_cash_share", "stated_income_need"} <= set(ctx.inputs.fact_find_only)
    assert not set(ctx.inputs.fact_find_only) & set(ctx.inputs.x.columns)
    assert not [c for c in ctx.inputs.x.columns if c in {f"{RULE_PREFIX}idle_cash", f"{RULE_PREFIX}income_shortfall"}]
    models = joblib.load(models_dir() / GOALS)["models"]
    for concern, cols in models.concern_features.items():
        assert RULE_PREFIX + concern not in cols and (
            concern in ctx.inputs.rule.columns or MENTION_PREFIX + concern not in cols), concern


def test_concern_weak_labels_are_unknown_where_the_rule_cannot_judge(run) -> None:
    _, _, ctx = run
    cs = ctx.concern_scores
    idle = cs[cs["concern"] == "idle_cash"].set_index("customer_id")
    ff = ctx.inputs.fact_find.reindex(idle.index)
    assert idle.loc[~ff, "weak_label"].isna().all() and idle.loc[~ff, "rule"].isna().all()
    no_rule = cs[cs["concern"] == "spread_across_banks"]
    assert no_rule["rule"].isna().all() and no_rule["weak_label"].notna().all()
    assert (no_rule["weak_label"] == (no_rule["mentions"] > 0)).all()
    assert (cs["evidence"].notna() == (cs["mentions"] > 0)).all()


def test_checks_report_every_target(run) -> None:
    cfg, results, _ = run
    for step in ("who", "matters"):
        names = {t["metric"] for t in results[step]["targets"]}
        assert names == set(getattr(cfg.models, step).targets), step
    who = results["who"]
    assert 0 < who["stability"] <= 1 and who["smallest_share"] >= 0.01
    assert {c["covariance"] for c in who["covariance_compared"]} == set(cfg.models.who.covariance_compared)
    assert len(results["matters"]["per_goal"]) == len(cfg.taxonomy.goal_ids)
    assert results["matters"]["coverage"] > 0.5


def test_sim_only_checks_and_report(run) -> None:
    from wow_hp.config import repo_root
    from wow_hp.evaluation.report_m3 import write_report
    from wow_hp.evaluation.truth_check import steps_1_2

    cfg, results, ctx = run
    sim = steps_1_2(cfg, ctx.tables, ctx.inputs, ctx.segments, ctx.goal_scores, ctx.concern_scores,
                    ctx.segment_variants)
    assert sim["who"]["ari_vs_truth"] > 0.3  # small world; the full run is in reports/m3_models.md
    assert {e["goal"] for e in sim["matters"]["e5"]} == set(cfg.world.planted_effects.E5_unstated_goals.signals)
    assert all(e["rule_recall"] in (None, 0.0) for e in sim["matters"]["e5"])  # rules never see these goals
    save_metrics({**results, "sim_only": sim})
    assert set(load_metrics()) >= {"who", "matters", "sim_only"}
    text = write_report(cfg, load_metrics()).read_text(encoding="utf-8")
    assert "Illustrative, synthetic data" in text and "simulation only" in text
    assert (repo_root() / "data" / "eval" / "metrics.json").exists()


# ------------------------------------------------------------------ unit checks


def test_life_stage_first_match_wins(cfg: Config) -> None:
    stages = cfg.models.who.rule_based.life_stages
    got = life_stage(stages, np.array([70, 58, 40, 28, 45, 30]), np.array([2, 0, 1, 0, 0, 3]))
    assert list(got) == ["retired", "pre_retirement", "family", "young", "established", "family"]


def test_rule_inputs_and_evaluable(cfg: Config) -> None:
    cr = sample_tables(cfg)["concerns_rule"]
    need = rule_inputs(cfg, cr)
    assert need["idle_cash"] == ["cash_share", "planned_cash_share"]
    assert set(need["legacy_unplanned"]) == {"age", "no_nominee_or_trust"}
    ok = evaluable(cfg, cr)
    assert list(ok["idle_cash"]) == [True, False] and ok["concentration"].all()


def test_keywords_find_concerns_without_false_friends(cfg: Config) -> None:
    texts = pd.Series(["Will I have enough to retire at 62?", ("Can someone check whether my family is covered "
                       "if something happens to me?"), "How do I transfer money to my other account?",
                       "Mentions savings held at two other banks; open to bringing them over.",
                       "No will or nominations in place; wants to discuss passing on wealth."])
    hit = match_texts(cfg, texts)
    assert list(hit.columns[hit.iloc[0]]) == ["retirement_short"]
    assert list(hit.columns[hit.iloc[1]]) == ["protection_short"]
    assert not hit.iloc[2].any()
    assert list(hit.columns[hit.iloc[3]]) == ["spread_across_banks"]
    assert list(hit.columns[hit.iloc[4]]) == ["legacy_unplanned"]


def test_metric_helpers() -> None:
    assert matched_agreement(np.array([0, 0, 1, 1, 2]), np.array([2, 2, 0, 0, 1])) == 1.0
    z = np.vstack([np.zeros((50, 2)), np.ones((50, 2)) * 10]) + np.random.default_rng(0).normal(0, 1, (100, 2))
    assert separation(z, np.repeat([0, 1], 50)) > 5
    p = np.array([0.1, 0.1, 0.9, 0.9])
    assert ece(p, np.array([0, 0, 1, 1.0]), 10) == pytest.approx(0.1)
