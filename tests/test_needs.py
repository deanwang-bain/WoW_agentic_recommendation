"""Unit tests for deterministic need detection and the rules gate (no world simulation needed).

Each test builds a tiny hand-made observable view, so the expected need is obvious by inspection.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wow_nba.config import load_config
from wow_nba.features.state import ObservableView
from wow_nba.needs.detect import NeedDetector, drift, heuristic_held_away_band
from wow_nba.rules.gate import evaluate

EXPOSURES = pd.DataFrame({
    "exposure_id": ["cash_sgd", "sg_bonds", "us_equity", "gold"],
    "asset_class": ["cash", "bond", "equity", "commodity"],
    "risk_rating": [1, 2, 4, 3],
})
CASH, BOND, EQ, GOLD = range(4)


@pytest.fixture(scope="module")
def cfg():  # noqa: ANN201
    return load_config()


def make_view(weights: list[list[float]], day: int = 10, **kw) -> ObservableView:  # noqa: ANN003
    """A view over len(weights) clients; keyword arguments override any field."""
    w = np.array(weights, dtype=float)
    n = len(w)
    clients = pd.DataFrame({
        "client_id": [f"C{i:06d}" for i in range(n)],
        "risk_profile": kw.pop("risk_profile", [3] * n),
        "declared_wealth_band": kw.pop("declared_wealth_band", [2] * n),
        "consent_data_sharing": kw.pop("consent", [True] * n),
        "cka_passed": [True] * n,
    })
    aum = np.asarray(kw.pop("aum", [500_000.0] * n), dtype=float)
    empty_ev = pd.DataFrame(columns=["type", "exposure_idx", "magnitude"])
    fields = dict(
        day=day, ts=pd.Timestamp("2026-01-01") + pd.Timedelta(days=day), clients=clients, exposures=EXPOSURES,
        products=pd.DataFrame(), lookthrough=np.eye(4), weights=w, aum=aum,
        cash_sgd=aum * w[:, CASH], dd10=np.zeros(n), live_products=np.ones(0, dtype=bool),
        stance=np.zeros(4), conviction=np.zeros(4), market_events_today=empty_ev,
        hv_changes_today=pd.DataFrame(columns=["exposure_idx", "delta"]),
        client_events_today=pd.DataFrame(columns=["client_idx", "type", "amount_sgd"]),
        upcoming_maturities=pd.DataFrame(columns=["key", "client_idx", "product_idx", "exposure_idx",
                                                  "mat_day", "amount"]),
        pushes_7d=np.zeros(n, dtype=int), opted_out=np.zeros(n, dtype=bool), linked=np.zeros(n, dtype=bool),
        recent=lambda table, days: pd.DataFrame(),
    )
    fields.update(kw)
    return ObservableView(**fields)


BALANCED = [0.10, 0.35, 0.40, 0.15]  # close to the risk-3 model portfolio, no single exposure > 0.4


def needs_of(opps: pd.DataFrame, need: str) -> set[int]:
    return set(opps.loc[opps["need"] == need, "client_idx"].astype(int))


def test_event_exposure_respects_materiality_and_cooldown(cfg) -> None:  # noqa: ANN001
    ev = pd.DataFrame({"type": ["price_move"], "exposure_idx": [EQ], "magnitude": [-0.05]})
    v = make_view([[0.1, 0.4, 0.5, 0.0], [0.6, 0.35, 0.05, 0.0]], market_events_today=ev)
    det = NeedDetector(cfg)
    opps = det.detect(v, materiality=np.full(2, 0.01))
    assert needs_of(opps, "event_exposure") == {0}  # 0.5 x 5% = 2.5% impact vs 0.25%
    row = opps[opps["need"] == "event_exposure"].iloc[0]
    assert row["need_exposure"] == EQ and row["magnitude"] == pytest.approx(0.025)
    v2 = make_view([[0.1, 0.4, 0.5, 0.0], [0.6, 0.35, 0.05, 0.0]], day=11, market_events_today=ev)
    assert needs_of(det.detect(v2, materiality=np.full(2, 0.01)), "event_exposure") == set()


def test_house_view_change_only_for_holders(cfg) -> None:  # noqa: ANN001
    hv = pd.DataFrame({"exposure_idx": [GOLD], "delta": [1]})
    v = make_view([BALANCED, [0.2, 0.4, 0.4, 0.0]], hv_changes_today=hv)
    opps = NeedDetector(cfg).detect(v, materiality=np.ones(2))
    assert needs_of(opps, "house_view_change_on_holding") == {0}
    assert opps.loc[opps["need"] == "house_view_change_on_holding", "hv_delta"].tolist() == [1]


def test_maturity_within_45_days_carries_lead(cfg) -> None:  # noqa: ANN001
    um = pd.DataFrame({"key": ["L1", "L2"], "client_idx": [0, 1], "product_idx": [0, 0],
                       "exposure_idx": [BOND, BOND], "mat_day": [10 + 21, 10 + 60], "amount": [50_000.0, 80_000.0]})
    v = make_view([BALANCED, BALANCED], upcoming_maturities=um)
    opps = NeedDetector(cfg).detect(v, materiality=np.ones(2))
    m = opps[opps["need"] == "maturity"]
    assert m["client_idx"].tolist() == [0] and m["lead_days"].tolist() == [21.0]


def test_idle_cash_reviewed_weekly_or_on_inflow(cfg) -> None:  # noqa: ANN001
    cashy = [0.5, 0.2, 0.3, 0.0]
    det = NeedDetector(cfg)
    assert needs_of(det.detect(make_view([cashy, BALANCED]), np.ones(2)), "idle_cash") == set()
    assert needs_of(det.detect(make_view([cashy, BALANCED], is_week_start=True), np.ones(2)), "idle_cash") == {0}
    inflow = pd.DataFrame({"client_idx": [0], "type": ["inflow"], "amount_sgd": [100_000.0]})
    det2 = NeedDetector(cfg)
    assert needs_of(det2.detect(make_view([cashy, BALANCED], client_events_today=inflow), np.ones(2)),
                    "idle_cash") == {0}
    small = make_view([cashy], aum=[15_000.0], is_week_start=True)  # S$7.5k cash: below S$10k floor
    assert needs_of(NeedDetector(cfg).detect(small, np.ones(1)), "idle_cash") == set()


def test_drift_value_and_quarterly_review(cfg) -> None:  # noqa: ANN001
    v = make_view([[0.10, 0.35, 0.35, 0.05], [0.0, 0.0, 1.0, 0.0]], risk_profile=[3, 3])
    d = drift(v, cfg)
    # Risk-3 target: cash .10, bond .35, equity .35, multi .15, commodity .05.
    assert d[0] == pytest.approx(0.5 * 0.15)
    assert d[1] == pytest.approx(0.5 * (0.10 + 0.35 + 0.65 + 0.15 + 0.05))
    det = NeedDetector(cfg)
    assert needs_of(det.detect(v, np.ones(2)), "allocation_drift") == set()
    vq = make_view([[0.10, 0.35, 0.35, 0.05], [0.0, 0.0, 1.0, 0.0]], is_quarter_start=True)
    assert needs_of(det.detect(vq, np.ones(2)), "allocation_drift") == {1}


def test_concentration_ignores_cash(cfg) -> None:  # noqa: ANN001
    v = make_view([[0.9, 0.05, 0.05, 0.0], [0.1, 0.1, 0.8, 0.0], BALANCED], is_week_start=True)
    opps = NeedDetector(cfg).detect(v, np.ones(3))
    conc = opps[opps["need"] == "concentration"]
    assert set(conc["client_idx"]) == {1, 2}  # cash-heavy client 0 is not "concentrated"
    assert conc.set_index("client_idx").loc[1, "need_exposure"] == EQ


def test_held_away_gap_needs_consent_and_unlinked(cfg) -> None:  # noqa: ANN001
    v = make_view([BALANCED] * 4, is_month_start=True, consent=[True, False, True, True],
                  linked=np.array([False, False, True, False]))
    band = np.array([3, 3, 3, 1])
    opps = NeedDetector(cfg).detect(v, np.ones(4), held_away_band=band)
    assert needs_of(opps, "held_away_gap") == {0}


def test_goal_milestone_and_opt_out(cfg) -> None:  # noqa: ANN001
    goal = pd.DataFrame({"client_idx": [0, 1], "type": ["goal_milestone"] * 2, "amount_sgd": [0.0, 0.0]})
    v = make_view([BALANCED, BALANCED], client_events_today=goal, opted_out=np.array([False, True]))
    assert needs_of(NeedDetector(cfg).detect(v, np.ones(2)), "goal_gap") == {0}


def test_cooldown_blocks_repeat_but_not_maturity(cfg) -> None:  # noqa: ANN001
    det = NeedDetector(cfg)
    um = pd.DataFrame({"key": ["L1"], "client_idx": [0], "product_idx": [0], "exposure_idx": [BOND],
                       "mat_day": [40], "amount": [50_000.0]})
    v = make_view([[0.1, 0.1, 0.8, 0.0]], is_week_start=True, upcoming_maturities=um)
    first = det.detect(v, np.ones(1))
    assert {"concentration", "maturity"} <= set(first["need"])
    det.mark_raised(first, v.day)
    v2 = make_view([[0.1, 0.1, 0.8, 0.0]], day=17, is_week_start=True, upcoming_maturities=um)
    again = det.detect(v2, np.ones(1))
    assert "concentration" not in set(again["need"]) and "maturity" in set(again["need"])
    v3 = make_view([[0.1, 0.1, 0.8, 0.0]], day=10 + cfg.pushes.need_cooldown_days, is_week_start=True)
    assert "concentration" in set(det.detect(v3, np.ones(1))["need"])


def test_heuristic_held_away_band() -> None:
    # Declared band 2 (mid S$750k): AUM 500k -> 33% away -> band 1; AUM 150k -> 80% -> band 4.
    v = make_view([BALANCED] * 2, aum=[500_000.0, 150_000.0])
    assert heuristic_held_away_band(v).tolist() == [1, 4]


def test_rules_gate(cfg) -> None:  # noqa: ANN001
    v = make_view([BALANCED, [0.1, 0.1, 0.15, 0.0]], risk_profile=[2, 5], consent=[False, True],
                  pushes_7d=np.array([0, 9]), opted_out=np.array([False, True]))
    cands = pd.DataFrame({
        "client_idx": [0, 1, 0, 1, 1, 1],
        "action": ["idea", "idea", "link_accounts", "show_impact", "execute", "execute"],
        "exposure_idx": [EQ, EQ, -1, EQ, EQ, GOLD],
    })
    cands.loc[2, "exposure_idx"] = CASH
    out = evaluate(cands, v, cfg, enabled={"concentration", "cooling_off", "fatigue"},
                   anxiety=np.array([0.0, 0.9]), ticket_share=0.10)
    assert not out.loc[0, "suitability"]  # risk-4 equity for a risk-2 client
    assert out.loc[1, "suitability"]
    assert not out.loc[2, "consent"]  # linking without data-sharing consent
    assert not out.loc[3, "opt_out"] and not out.loc[3, "fatigue"]  # push to an opted-out, fatigued client
    assert not out.loc[4, "concentration"]  # 0.15 + 0.10 > 0.20
    assert not out.loc[4, "cooling_off"]  # anxious client: no trades
    assert not out["allowed"].any()
    relaxed = evaluate(cands, v, cfg, enabled=set(), anxiety=np.array([0.0, 0.9]), ticket_share=0.10)
    assert relaxed.loc[5, "concentration"] and relaxed.loc[5, "cooling_off"]  # quality rules off
    assert not relaxed.loc[0, "allowed"]  # regulatory rules always on
