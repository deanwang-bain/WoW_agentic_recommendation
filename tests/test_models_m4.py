"""M4, step 3: matching, end to end on a small world in a scratch root, plus unit checks."""

from __future__ import annotations

import shutil
from itertools import pairwise

import numpy as np
import pandas as pd
import pytest
from conftest import ROOT

from wow_hp import contracts
from wow_hp.config import Config, load_config, with_overrides
from wow_hp.contracts.outputs import RUN
from wow_hp.evaluation.interest import METHODS
from wow_hp.evaluation.run import evaluate_step_3, evaluate_steps_1_2, load_metrics, save_metrics
from wow_hp.features import tables as T
from wow_hp.features.interactions import GOOD, RAW, cutoffs, label_matrix, window_takeups
from wow_hp.models.matching import expert_matrix, expert_scores, top_n
from wow_hp.models.train import train_steps_1_2
from wow_hp.models.train_matching import train_step_3

N = 1500


def _quiet(_msg: str) -> None:
    pass


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from wow_hp.simulator.world import make_world

    root = tmp_path_factory.mktemp("m4")
    shutil.copytree(ROOT / "configs", root / "configs")
    mp = pytest.MonkeyPatch()
    mp.setenv("WOW_HP_ROOT", str(root))
    cfg = with_overrides(load_config(root / "configs"), {"world.customers.n": N})
    make_world(cfg, log=_quiet)
    train_steps_1_2(cfg, log=_quiet)
    train_step_3(cfg, log=_quiet)
    results, ctx = evaluate_steps_1_2(cfg, log=_quiet, tables=T.load(cfg, [*T.STEP12, "takeup"]))
    results["interest"] = evaluate_step_3(cfg, ctx, log=_quiet)
    yield cfg, results, ctx
    mp.undo()


def test_matching_matches_its_contract_and_ranks_every_product(run) -> None:
    cfg, _, _ = run
    l2 = [x.id for x in cfg.products.l2]
    mt = contracts.read("matching", run=RUN, cfg=cfg)
    contracts.validate("matching", mt, cfg=cfg)
    assert len(mt) == N * len(l2)
    ranks = mt.pivot(index="customer_id", columns="l2", values="rank")
    assert (np.sort(ranks.to_numpy(), axis=1) == np.arange(1, len(l2) + 1)).all()  # a permutation per customer
    first = mt[mt["rank"] == 1].set_index("customer_id")["score"]
    assert (first >= mt.groupby("customer_id")["score"].max().reindex(first.index) - 1e-12).all()
    parts = mt["affinity"] + mt["people_like_you"] + mt["combination"]
    assert np.allclose(parts.clip(0, 1), mt["score"])
    thr = cfg.models.matters.threshold
    assert (mt.loc[mt["expert"], "expert_score"] >= thr).all()  # flagged: a linked concern the customer has
    assert (mt.loc[~mt["expert"], "expert_score"] < thr).all()
    unlinked = [x.id for x in cfg.products.l2 if not x.expert]
    assert (mt.loc[mt["l2"].isin(unlinked), "expert_score"] == 0).all()  # no link, no rule-based score


def test_training_is_deterministic(run) -> None:
    cfg, _, _ = run
    before = contracts.read("matching", run=RUN, cfg=cfg)
    train_step_3(cfg, log=_quiet)
    pd.testing.assert_frame_equal(before, contracts.read("matching", run=RUN, cfg=cfg))


def test_held_out_customers_never_train_and_tuning_stays_inside(run) -> None:
    cfg, _, ctx = run
    art = ctx.matching
    split = art["split"]
    assert set(split.unique()) == {"train", "test"}
    assert abs((split == "test").mean() - cfg.models.interest.holdout_share) < 0.05
    train = (split.reindex(art["examples"]["customer_id"]) == "train").to_numpy()
    for model in art["models"].values():
        assert len(model.neighbours.profiles) == train.sum()  # neighbours come from training customers only
    assert art["tuning"]["k"] in cfg.models.interest.tuning.k_neighbours
    assert art["tuning"]["weight"] in cfg.models.interest.tuning.people_like_you_weight
    held = ctx.held_out
    assert set(held.examples["customer_id"]) <= set(split.index[split == "test"])
    assert len(held.examples) == (~train).sum() and held.score.shape == (len(held.examples), len(held.l2))


def test_methods_in_dashboard_order_with_targets(run) -> None:
    cfg, results, _ = run
    it = results["interest"]
    assert [m["name"] for m in it["methods"]] == list(METHODS)
    assert METHODS[-1] == "Filtering weighted by outcome" and METHODS[2] == "Filtering on raw sales"
    assert {t["metric"] for t in it["targets"]} == set(cfg.models.interest.targets)
    for m in it["methods"]:
        assert 0 <= m["hit_at_3"] <= 1 and 0 <= m["precision_at_3"] <= 1 and 0 <= m["pushed_share"] <= 1
    assert it["methods"][1]["pushed_share"] == 0  # the expert model links no concern to a campaign product
    assert it["methods"][2]["pushed_share"] > it["methods"][3]["pushed_share"]  # outcome weighting drops pushes
    assert len(it["lift"]["values"]) == len(cfg.products.l2)
    assert {"held_away", "profiles", "in_top3"} <= set(it["consolidation"][0])


def test_sim_only_checks_and_report(run) -> None:
    from wow_hp.evaluation.report_m4 import write_report
    from wow_hp.evaluation.truth_check import check_interest

    cfg, results, ctx = run
    sim = check_interest(cfg, results["interest"], ctx.matching, ctx.held_out)
    assert set(sim) == {"e1", "e2", "e3", "e11"}
    statuses = {"recovered", "partial", "missed"}
    assert {sim["e1"]["status"], sim["e2"]["status"], sim["e3"]["status"]} <= statuses
    assert sim["e3"]["campaign_list_matches"]
    assert len(sim["e2"]["pairs"]) == len(cfg.world.planted_effects.E2_concern_combinations.links)
    assert {k["kind"] for k in sim["e1"]["by_kind"]} == {"expert", "secondary", "background"}
    save_metrics({**results, "sim_only": {"interest": sim}})
    text = write_report(cfg, load_metrics()).read_text(encoding="utf-8")
    assert "Illustrative, synthetic data" in text and "simulation only" in text
    assert "E2" in text and "Filtering weighted by outcome" in text


# ------------------------------------------------------------------ unit checks


def test_top_n_breaks_ties_by_popularity() -> None:
    scores = np.array([[0.2, 0.5, 0.5, 0.1], [0.0, 0.0, 0.0, 0.0]])
    pop = np.array([1.0, 2.0, 9.0, 5.0])
    assert top_n(scores, pop, 2).tolist() == [[2, 1], [2, 3]]


def test_expert_scores_take_the_strongest_linked_concern(cfg: Config) -> None:
    l2 = [x.id for x in cfg.products.l2]
    concerns = cfg.taxonomy.concern_ids
    e = expert_matrix(cfg, l2)
    j = l2.index("bond_ladder")
    linked = [concerns[i] for i in np.flatnonzero(e[:, j])]
    assert set(linked) == set(next(x.expert for x in cfg.products.l2 if x.id == "bond_ladder"))
    assert len(linked) == 2
    p = np.zeros((1, len(concerns)))
    p[0, concerns.index(linked[0])] = 0.3
    p[0, concerns.index(linked[1])] = 0.8
    p[0, next(i for i, c in enumerate(concerns) if c not in linked)] = 1.0  # strong, but not linked
    assert expert_scores(cfg, p, l2)[0, j] == pytest.approx(0.8)


def test_window_takeups_count_organic_only_and_label_kept_ones(cfg: Config) -> None:
    c = pd.Timestamp("2025-03-31")
    tk = pd.DataFrame({
        "customer_id": ["A", "A", "B", "B", "C"],
        "ts": pd.to_datetime(["2025-04-01 09:00", "2025-05-10 10:00", "2025-04-20 10:00", "2025-06-01 10:00",
                             "2025-08-01 10:00"]),
        "l2": ["mca", "dci", "mca", "mca", "mca"],
        "tracking_id": [None, None, "D1", None, None],  # B's first take-up followed a WoW decision
        "resolved": [True, False, True, True, True],
        "held_90d": [True, True, True, False, True],
    })
    w = window_takeups(cfg, {"takeup": tk}, [c])
    assert set(map(tuple, w[["customer_id", "l2"]].to_numpy())) == {("A", "mca"), ("A", "dci"), ("B", "mca")}
    got = w.set_index(["customer_id", "l2"])[GOOD].to_dict()
    assert got == {("A", "mca"): True, ("A", "dci"): False, ("B", "mca"): False}  # C's is after the window
    ex = pd.DataFrame({"customer_id": ["A", "B", "C"], "cutoff": [c, c, c]})
    l2 = ["mca", "dci"]
    assert label_matrix(ex, w, l2, RAW).tolist() == [[1, 1], [1, 0], [0, 0]]
    assert label_matrix(ex, w, l2, GOOD).tolist() == [[1, 0], [0, 0], [0, 0]]


def test_cutoffs_stop_before_open_outcomes(cfg: Config) -> None:
    ends = pd.date_range("2024-01-31", periods=12, freq="ME")
    pf = pd.DataFrame({"as_of": ends})
    tk = pd.DataFrame({"ts": pd.to_datetime(["2024-03-15", "2024-11-01"]), "resolved": [True, None]})
    got = cutoffs(cfg, {"profile_features": pf, "takeup": tk})
    every = cfg.models.interest.cutoff_every_months
    assert got[0] == ends[2] and all(b == a + pd.offsets.MonthEnd(every) for a, b in pairwise(got))
    assert all(T.window_end(x) + pd.Timedelta(days=cfg.models.interest.window_days) <= pd.Timestamp("2024-11-01")
               for x in got)
