"""Shared fixtures: a temporary repo root (configs copied, empty data folder) and small valid tables."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
import pytest

from wow_hp.config import Config, load_config

ROOT = Path(__file__).resolve().parents[1]
PACKAGE_ROOT = ROOT / "src" / "wow_hp"


@pytest.fixture
def tmp_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point the package at a scratch copy of the repo so tests never write into data/."""
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    monkeypatch.setenv("WOW_HP_ROOT", str(tmp_path))
    return tmp_path


@pytest.fixture
def cfg() -> Config:
    return load_config(ROOT / "configs")


def run_as(module: str, fn, *args, **kwargs):
    """Call `fn` from code whose filename is `src/wow_hp/<module>`, to test the runtime truth guard."""
    code = compile("result = fn(*args, **kwargs)", str(PACKAGE_ROOT / module), "exec")
    ns = {"fn": fn, "args": args, "kwargs": kwargs}
    exec(code, ns)  # noqa: S102 - test helper, fixed code
    return ns["result"]


def sample_tables(cfg: Config) -> dict[str, pd.DataFrame]:
    """One or two rows per observable table, valid against the contracts."""
    pr = cfg.products
    end = "2026-12-31"
    return {
        "customers": pd.DataFrame({
            "customer_id": ["C00001", "C00002"], "tier": ["premier", "emerging_affluent"],
            "birth_year": [1968, 1990], "dependants": [2, 0], "risk_profile": [3, 4],
            "cka_passed": [True, False], "consent_data_sharing": [True, False], "rm_id": ["RM01", None],
            "customer_since": ["2012-03-01", "2021-07-15"], "fact_find_date": ["2024-05-01", None],
        }),
        "profile_features": pd.DataFrame({
            "customer_id": ["C00001", "C00002"], "as_of": [end, end], "self_direction_share": [0.2, 0.9],
            "trades_per_month": [1.0, 18.0], "app_sessions_week": [3.0, 11.0], "rm_contacts_month": [2.0, 0.1],
            "family_spend_share": [0.3, 0.02], "held_away_share": [0.4, None],
            "new_dependant": [True, False], "foreign_tuition_payments": [False, False],
        }),
        "stated_goals": pd.DataFrame({
            "customer_id": ["C00001", "C00001"], "goal": ["retirement", "education_milestones"], "priority": [1, 2],
        }),
        "concerns_rule": pd.DataFrame({
            "customer_id": ["C00001", "C00002"], "as_of": [end, end], "age": [58, 36],
            "annual_income": [240_000.0, 120_000.0], "aum": [1_500_000.0, 300_000.0],
            "cash_share": [0.35, 0.05], "planned_cash_share": [0.10, None], "max_exposure_share": [0.22, 0.48],
            "max_exposure": ["bonds", "us_tech"], "portfolio_risk": [2.4, 4.6], "risk_profile": [3, 4],
            "portfolio_yield": [0.025, 0.004], "stated_income_need": [0.04, None],
            "maturing_90d": [300_000.0, 0.0], "sum_assured": [500_000.0, 0.0], "no_nominee_or_trust": [True, True],
        }),
        "holdings": pd.DataFrame({
            "customer_id": ["C00001", "C00002"], "as_of": [end, end], "l3": ["fd_sgd_3612", "ac_us_tech"],
            "l2": ["fd_ladder", "autocall_note"], "value_sgd": [300_000.0, 120_000.0],
            "maturity_date": ["2027-02-15", "2027-06-30"],
        }),
        "transactions": pd.DataFrame({
            "txn_id": ["T1", "T2"], "customer_id": ["C00001", "C00002"],
            "ts": ["2026-11-03 10:15", "2026-11-20 21:40"], "l3": ["sdb_sgd", "ac_us_tech"],
            "l2": ["sd_bond_fund", "autocall_note"], "side": ["buy", "buy"], "amount_sgd": [50_000.0, 120_000.0],
            "channel": ["app", "rm"], "tracking_id": ["D1", None],
        }),
        "products_l1": pd.DataFrame({"l1": [x.id for x in pr.l1], "name": [x.name for x in pr.l1]}),
        "products_l2": pd.DataFrame([
            {"l2": x.id, "l1": x.l1, "name": x.name, "risk": x.risk, "complex": x.complex,
             "house_view": x.house_view, "type": x.type, "adds_to": x.adds_to} for x in pr.l2
        ]),
        "products_l3": pd.DataFrame([
            {"l3": x.id, "l2": x.l2, "name": x.name, "type": pr.l3_type(x), "house_preferred": x.house_preferred,
             "min_ticket": float(x.min_ticket), "launch_date": None, "tenor_months": None} for x in pr.l3
        ]),
        "takeup": pd.DataFrame({
            "takeup_id": ["U1", "U2"], "customer_id": ["C00001", "C00002"],
            "ts": ["2026-11-03 10:15", "2026-11-20 21:40"], "l2": ["sd_bond_fund", "autocall_note"],
            "l3": ["sdb_sgd", "ac_us_tech"], "channel": ["app", "rm"], "tracking_id": ["D1", None],
            "amount_sgd": [50_000.0, 120_000.0], "resolved": [None, False], "held_90d": [None, True],
        }),
        "app_events": pd.DataFrame({
            "customer_id": ["C00001", "C00001"], "ts": ["2026-11-02 20:01", "2026-11-02 20:03"],
            "session_id": ["S1", "S1"], "event": ["use_goal_planner", "ask_education_ret"],
            "channel": ["app", "avatar"], "text": [None, "How much should I put aside for university fees?"],
        }),
        "rm_notes": pd.DataFrame({
            "customer_id": ["C00001"], "ts": ["2026-10-12 15:00"], "rm_id": ["RM01"],
            "text": ["Mentions savings held at two other banks; open to bringing them over."],
        }),
        "decisions": pd.DataFrame({
            "tracking_id": ["D1", "D2"], "customer_id": ["C00001", "C00002"],
            "ts": ["2026-11-02 20:05", "2026-11-04 09:00"], "policy": ["logging_v1", "logging_v1"],
            "trigger_type": ["portfolio_health", None], "stage": ["optimize", "monitor_review"],
            "action": ["show_products", "quiet"], "channel": ["in_app", "push"], "l2": ["sd_bond_fund", None],
            "l3": ["sdb_sgd", None], "explored": [False, True], "propensity": [0.85, 0.15],
            "holdout": [False, True], "delivered": [True, False],
        }),
        "outcomes": pd.DataFrame({
            "tracking_id": ["D1", "D2"], "customer_id": ["C00001", "C00002"], "window_days": [30, 30],
            "opened": [True, False], "engaged": [True, False], "booked": [True, False],
            "booked_channel": ["app", None], "days_to_booking": [1, None], "opted_out": [False, False],
            "early_redemption": [False, None],
        }),
    }


def sample_truth(cfg: Config) -> dict[str, pd.DataFrame]:
    traits = {t: [0.5] for t in cfg.world.segment_traits}
    return {
        "truth_customers": pd.DataFrame({"customer_id": ["C00001"], "segment": ["delegator"], **traits}),
        "truth_concerns": pd.DataFrame({
            "customer_id": ["C00001"], "as_of": ["2026-12-31"], "concern": ["maturity_coming"], "intensity": [0.6],
        }),
        "truth_goals": pd.DataFrame({
            "customer_id": ["C00001", "C00001"], "goal": ["retirement", "legacy"], "has_goal": [True, False],
            "priority": [1, None],
        }),
        "truth_stages": pd.DataFrame({
            "customer_id": ["C00001"], "date": ["2026-12-31"], "stage": ["plan"], "anxious_after_drawdown": [False],
        }),
        "truth_effects": pd.DataFrame({
            "effect": ["E1"], "key_1": ["idle_cash"], "key_2": ["sd_bond_fund"], "key_3": [None], "value": [0.4],
            "note": [None],
        }),
    }
