"""M5, step 4: rules, L3 products and type preference, end to end on a small world, plus unit checks per rule."""

from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest
from conftest import ROOT, sample_tables

from wow_hp import contracts
from wow_hp.config import PRODUCT_TYPES, Config, load_config, with_overrides
from wow_hp.contracts.outputs import RUN
from wow_hp.evaluation.run import (
    evaluate_step_3,
    evaluate_step_4,
    evaluate_steps_1_2,
    load_metrics,
    save_metrics,
)
from wow_hp.features import tables as T
from wow_hp.models.train import train_steps_1_2
from wow_hp.models.train_matching import train_step_3
from wow_hp.models.train_product import step3_matrices, train_step_4
from wow_hp.rules.suitability import RuleInputs, Shelf, fit_products, order_scores

N = 1500
AS_OF = pd.Timestamp("2026-12-31")


def _quiet(_msg: str) -> None:
    pass


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from wow_hp.simulator.world import make_world

    root = tmp_path_factory.mktemp("m5")
    shutil.copytree(ROOT / "configs", root / "configs")
    mp = pytest.MonkeyPatch()
    mp.setenv("WOW_HP_ROOT", str(root))
    cfg = with_overrides(load_config(root / "configs"), {"world.customers.n": N})
    make_world(cfg, log=_quiet)
    train_steps_1_2(cfg, log=_quiet)
    train_step_3(cfg, log=_quiet)
    train_step_4(cfg, log=_quiet)
    results, ctx = evaluate_steps_1_2(cfg, log=_quiet, tables=T.load(cfg, [*T.STEP12, "takeup"]))
    results["interest"] = evaluate_step_3(cfg, ctx, log=_quiet)
    results["product"] = evaluate_step_4(cfg, ctx, log=_quiet)
    yield cfg, results, ctx
    mp.undo()


def test_outputs_match_their_contracts(run) -> None:
    cfg, _, _ = run
    fit = contracts.read("fit", run=RUN, cfg=cfg)
    contracts.validate("fit", fit, cfg=cfg)
    assert len(fit) == N * len(cfg.products.l2)
    tp = contracts.read("type_preference", run=RUN, cfg=cfg)
    contracts.validate("type_preference", tp, cfg=cfg)
    assert len(tp) == N * len(PRODUCT_TYPES)
    assert np.allclose(tp.groupby("customer_id")["share"].sum(), 1)


def test_picks_follow_the_rules(run) -> None:
    cfg, _, _ = run
    fit = contracts.read("fit", run=RUN, cfg=cfg)
    picks = fit[fit["pick"].notna()]
    assert set(picks["outcome"]) <= {"pick", "route"}
    assert set(fit.loc[fit["pick"].isna(), "outcome"]) <= {"blocked", "held", "down", "route", "pass"}
    assert (picks.groupby("customer_id").size() <= cfg.models.interest.top_n).all()
    assert (picks.groupby(["customer_id", "l1"]).size() <= cfg.policies.diversity.max_per_l1_in_top3).all()
    numbers = picks.groupby("customer_id")["pick"].apply(lambda s: sorted(s.astype(int)))
    assert all(n == list(range(1, len(n) + 1)) for n in numbers)  # 1, 2, 3 without gaps
    l3_of = contracts.read("products_l3", cfg=cfg).set_index("l3")["l2"]
    assert (l3_of.reindex(picks["l3"]).to_numpy() == picks["l2"].to_numpy()).all()
    assert picks["risk_ok"].all() and picks["concentration_ok"].all() and picks["ticket_ok"].all()
    assert picks["consent_ok"].all()
    assert (fit.loc[~fit["risk_ok"], "outcome"] == "blocked").all()


def test_checks_meet_the_rule_targets(run) -> None:
    cfg, results, _ = run
    pr = results["product"]
    assert pr["breaches"] == 0 and pr["replay_identical"] == 1.0
    assert {t["metric"] for t in pr["targets"]} == set(cfg.models.product.targets)
    assert 0 < pr["pref_top1"] <= 1 and 0 < pr["pref_top1_popular"] <= 1
    assert pr["pref_top2"] >= pr["pref_top1"]
    assert len(pr["ordering"]["methods"]) == 4


def test_training_is_deterministic(run) -> None:
    cfg, _, _ = run
    before = {n: contracts.read(n, run=RUN, cfg=cfg) for n in ("fit", "type_preference")}
    train_step_4(cfg, log=_quiet)
    for n, df in before.items():
        pd.testing.assert_frame_equal(df, contracts.read(n, run=RUN, cfg=cfg), obj=n)


def test_preference_never_decides_pass_or_block(run) -> None:
    cfg, _, ctx = run
    t = ctx.tables
    as_of = T.latest_as_of(t)
    score, rank = step3_matrices(contracts.read("matching", run=RUN, cfg=cfg))
    inp = RuleInputs.at(t["customers"], t["concerns_rule"], as_of)
    shelf = Shelf.at(cfg, t["products_l2"], t["products_l3"], as_of)
    with_pref = contracts.read("fit", run=RUN, cfg=cfg)
    without = fit_products(cfg, shelf, inp, score, rank, None, None, as_of=as_of)
    for col in ("risk_ok", "concentration_ok", "cka_ok", "consent_ok", "ticket_ok"):
        assert (with_pref[col].to_numpy() == without[col].to_numpy()).all(), col
    assert ((with_pref["outcome"] == "blocked") == (without["outcome"] == "blocked")).all()


def test_sim_only_checks_and_report(run) -> None:
    from wow_hp.evaluation.report_m5 import write_report
    from wow_hp.evaluation.truth_check import check_product

    cfg, results, ctx = run
    sim = check_product(cfg, results["product"], ctx.preference, ctx.tables)
    assert sim["e4"]["status"] in {"recovered", "partial", "missed"}
    assert 0 < sim["ceiling"]["pref_top1"] <= 1
    save_metrics({**results, "sim_only": {"product": sim}})
    text = write_report(cfg, load_metrics()).read_text(encoding="utf-8")
    assert "Illustrative, synthetic data" in text and "simulation only" in text and "E4" in text


# ------------------------------------------------------------------ unit checks, one rule at a time


def _shelf(cfg: Config) -> Shelf:
    s = sample_tables(cfg)
    l3 = s["products_l3"].assign(launch_date=pd.NaT)
    return Shelf.at(cfg, s["products_l2"], l3, AS_OF)


def _inputs(rows: list[dict]) -> RuleInputs:
    df = pd.DataFrame(rows)
    return RuleInputs(ids=pd.Index(df["id"], name="customer_id"), risk_profile=df["risk"].to_numpy(),
                      cka=df["cka"].to_numpy(dtype=bool), has_rm=df["rm"].to_numpy(dtype=bool),
                      consent=df["consent"].to_numpy(dtype=bool), cash=df["cash"].to_numpy(dtype=float),
                      max_exposure=df["exposure"].to_numpy(dtype=object),
                      max_exposure_share=df["share"].to_numpy(dtype=float))


def _run(cfg: Config, inp: RuleInputs, top: list[str] | None = None) -> pd.DataFrame:
    l2 = [x.id for x in cfg.products.l2]
    top = top or []
    order = top + [x for x in l2 if x not in top]
    score = pd.DataFrame([[1.0 - order.index(x) / 100 for x in l2]] * len(inp.ids), index=inp.ids, columns=l2)
    rank = pd.DataFrame([[order.index(x) + 1 for x in l2]] * len(inp.ids), index=inp.ids, columns=l2)
    return fit_products(cfg, _shelf(cfg), inp, score, rank, as_of=AS_OF).set_index(["customer_id", "l2"])


BASE = {"risk": 5, "cka": True, "rm": True, "consent": True, "cash": 1e7, "exposure": "cash", "share": 0.0}


def test_rule_blocks_routes_and_holds(cfg: Config) -> None:
    inp = _inputs([
        {**BASE, "id": "A", "risk": 3, "cka": False, "consent": False, "exposure": "us_tech", "share": 0.30},
        {**BASE, "id": "B", "cka": False, "rm": False},
        {**BASE, "id": "C", "cash": 5_000, "exposure": "geq_quality", "share": 0.25},
    ])
    f = _run(cfg, inp, top=["autocall_note", "global_eq_fund", "dci", "consolidation"])
    assert f.loc[("A", "global_eq_fund"), "outcome"] == "blocked"  # risk 4 above profile 3
    reason = f.loc[("A", "autocall_note"), "reason"]
    assert "Risk rating 5" in reason and "the US tech theme" in reason  # risk and concentration both noted
    assert f.loc[("A", "dci"), "outcome"] == "route" and f.loc[("A", "dci"), "pick"] == 1  # shown with the RM
    assert f.loc[("A", "consolidation"), "outcome"] == "held"  # no data-sharing consent
    assert f.loc[("B", "dci"), "outcome"] == "blocked"  # no CKA and no RM to complete it
    # C: the largest position is the house-preferred equity fund, so the index ETF is shown instead
    assert f.loc[("C", "global_eq_fund"), "l3"] == "geq_index_etf"
    assert f.loc[("C", "bond_ladder"), "outcome"] == "held"  # every L3 above investable cash


def test_diversity_and_house_view(cfg: Config) -> None:
    inp = _inputs([{**BASE, "id": "A"}])
    f = _run(cfg, inp, top=["mca", "dci", "asia_income_eq", "sd_bond_fund", "term_life"])
    assert f.loc[("A", "mca"), "pick"] == 1
    assert f.loc[("A", "dci"), "outcome"] == "held" and "diversity" in f.loc[("A", "dci"), "reason"]  # both fx
    assert f.loc[("A", "asia_income_eq"), "house_view_down"]
    assert f.loc[("A", "asia_income_eq"), "order_score"] == pytest.approx(
        f.loc[("A", "asia_income_eq"), "score"] * cfg.policies.house_view.underweight_multiplier)
    assert int(f["pick"].notna().sum()) == cfg.models.interest.top_n


def test_preference_ratio_is_clipped(cfg: Config) -> None:
    shelf = _shelf(cfg)
    n = len(shelf.l2)
    score = np.full((1, n), 0.1)
    pref = pd.DataFrame([[0.0] * len(PRODUCT_TYPES)], columns=list(PRODUCT_TYPES))
    pref["fund"] = 1.0
    base = pd.Series(1 / len(PRODUCT_TYPES), index=list(PRODUCT_TYPES))
    out = order_scores(cfg, shelf, score, pref, base)[0]
    lo, hi = cfg.models.product.preference_ratio_bounds
    uw = np.where(shelf.l2["house_view"].to_numpy() == "UW", cfg.policies.house_view.underweight_multiplier, 1.0)
    fund = (shelf.l2["type"] == "fund").to_numpy()
    assert np.allclose(out[fund], 0.1 * uw[fund] * hi) and np.allclose(out[~fund], 0.1 * uw[~fund] * lo)
