"""Pandera schemas for every observable table in design section 4.

These are the seam between synthetic and real data. The simulator fills them today; bank loaders fill
them later, and nothing downstream changes. Category checks take their ids from `configs/`, so a table
can never carry a goal, stage, event or product the configs do not define.

Columns beyond the table names in design section 4 are listed with their reason in
`reports/m0_scaffold.md`. Changing any column is a contract change: ask first.
"""

from __future__ import annotations

from pandera.pandas import Check, Column, DataFrameSchema

from wow_hp.config import PRODUCT_TYPES, Config

# Fixed vocabularies that are not in the configs. Each is part of the contract.
SIDES = ("buy", "sell", "maturity", "transfer_in", "transfer_out")
BOOKING_CHANNELS = ("app", "rm", "branch")
TRANSACTION_CHANNELS = (*BOOKING_CHANNELS, "auto")  # auto: maturities and scheduled flows
EVENT_CHANNELS = ("app", "avatar")
DECISION_CHANNELS = ("push", "in_app", "rm_brief")
ACTIONS = (  # what WoW does, one per stage-gate behaviour, plus the RM hand-off for complex products
    "quiet", "planning_help", "portfolio_update", "show_products", "nudge_to_execute", "rm_handoff",
)
HOUSE_VIEWS = ("OW", "N", "UW")

# Step 1 features from models.yaml that are derived from other tables, not stored in profile_features.
DERIVED_FEATURES = {"product_mix": "holdings (L1 shares)", "tenure": "customers.customer_since"}
# E5 signals derived from other tables, not stored in profile_features.
DERIVED_SIGNALS = {"age_over_50_no_pension": "customers.birth_year and holdings (no retirement plan)"}

TS = "datetime64[ns]"


def _id(unique: bool = False) -> Column:
    return Column(str, Check.str_length(min_value=1), unique=unique)


def _cat(values: list[str] | tuple[str, ...], nullable: bool = False) -> Column:
    return Column(str, Check.isin(list(values)), nullable=nullable)


def _share(nullable: bool = False) -> Column:
    return Column(float, Check.in_range(0, 1), nullable=nullable)


def _amount(nullable: bool = False, positive: bool = False) -> Column:
    check = Check.gt(0) if positive else Check.ge(0)
    return Column(float, check, nullable=nullable)


def _ts(nullable: bool = False) -> Column:
    return Column(TS, nullable=nullable)


def _schema(columns: dict[str, Column], unique: list[str] | None = None,
            checks: list[Check] | None = None) -> DataFrameSchema:
    """Strict: an unexpected column is an error, so a contract change is always deliberate."""
    return DataFrameSchema(columns, strict=True, coerce=True, unique=unique, checks=checks)


def observable_schemas(cfg: Config) -> dict[str, DataFrameSchema]:
    tx, pr = cfg.taxonomy, cfg.products
    tiers = list(cfg.world.customers.tiers)
    l1 = [x.id for x in pr.l1]
    l2 = [x.id for x in pr.l2]

    customers = _schema({
        "customer_id": _id(unique=True),
        "tier": _cat(tiers),
        "birth_year": Column(int, Check.in_range(1920, 2010)),
        "dependants": Column(int, Check.ge(0)),
        "risk_profile": Column(int, Check.in_range(1, 5)),
        "cka_passed": Column(bool),
        "consent_data_sharing": Column(bool),
        "rm_id": Column(str, nullable=True),
        "customer_since": _ts(),
        "fact_find_date": _ts(nullable=True),  # null: no fact-find, so no stated goals on file
    })

    # 90-day behaviour aggregates at each month end: the inputs to step 1 and the E5 signals.
    profile_features = _schema({
        "customer_id": _id(),
        "as_of": _ts(),
        "self_direction_share": _share(),
        "trades_per_month": _amount(),
        "app_sessions_week": _amount(),
        "rm_contacts_month": _amount(),
        "family_spend_share": _share(),
        "held_away_share": _share(nullable=True),  # visible only with data-sharing consent
        "new_dependant": Column(bool),  # in the last 12 months
        "foreign_tuition_payments": Column(bool),  # in the last 12 months
    }, unique=["customer_id", "as_of"])

    stated_goals = _schema({
        "customer_id": _id(),
        "goal": _cat(tx.goal_ids),
        "priority": Column(int, Check.ge(1)),
    }, unique=["customer_id", "goal"])

    # The inputs each concern rule in taxonomy.yaml reads, measured at each month end.
    concerns_rule = _schema({
        "customer_id": _id(),
        "as_of": _ts(),
        "age": Column(int, Check.in_range(18, 110)),
        "annual_income": _amount(),
        "aum": _amount(),
        "cash_share": _share(),
        "planned_cash_share": _share(nullable=True),
        "max_exposure_share": _share(),
        "max_exposure": Column(str, nullable=True),  # which exposure: an L1 id or a theme such as us_tech
        "portfolio_risk": Column(float, Check.in_range(1, 5), nullable=True),  # null when nothing is invested
        "risk_profile": Column(int, Check.in_range(1, 5)),
        "portfolio_yield": _amount(),
        "stated_income_need": _amount(nullable=True),  # from the fact-find only
        "maturing_90d": _amount(),
        "sum_assured": _amount(),
        "no_nominee_or_trust": Column(bool),
    }, unique=["customer_id", "as_of"])

    holdings = _schema({
        "customer_id": _id(),
        "as_of": _ts(),
        "l3": _id(),
        "l2": _cat(l2),
        "value_sgd": _amount(),
        "maturity_date": _ts(nullable=True),
    }, unique=["customer_id", "as_of", "l3"])

    transactions = _schema({
        "txn_id": _id(unique=True),
        "customer_id": _id(),
        "ts": _ts(),
        "l3": _id(),
        "l2": _cat(l2),
        "side": _cat(SIDES),
        "amount_sgd": _amount(positive=True),
        "channel": _cat(TRANSACTION_CHANNELS),
        "tracking_id": Column(str, nullable=True),  # set when the booking follows a WoW decision
    })

    products_l1 = _schema({"l1": _id(unique=True), "name": _id()})
    products_l2 = _schema({
        "l2": _id(unique=True),
        "l1": _cat(l1),
        "name": _id(),
        "risk": Column(int, Check.in_range(1, 5)),
        "complex": Column(bool),
        "house_view": _cat(HOUSE_VIEWS),
        "type": _cat(PRODUCT_TYPES),
        "adds_to": Column(str, nullable=True),
    })
    products_l3 = _schema({
        "l3": _id(unique=True),
        "l2": _cat(l2),
        "name": _id(),
        "type": _cat(PRODUCT_TYPES),  # resolved: the L3's own type, otherwise its L2's
        "house_preferred": Column(bool),
        "min_ticket": _amount(),
        "launch_date": _ts(nullable=True),  # weekly note launches; null for the standing shelf
        "tenor_months": Column("Int64", Check.gt(0), nullable=True),
    })

    takeup = _schema({
        "takeup_id": _id(unique=True),
        "customer_id": _id(),
        "ts": _ts(),
        "l2": _cat(l2),
        "l3": _id(),
        "channel": _cat(BOOKING_CHANNELS),
        "tracking_id": Column(str, nullable=True),
        "amount_sgd": _amount(positive=True),
        "resolved": Column("boolean", nullable=True),  # null until the outcome window has closed
        "held_90d": Column("boolean", nullable=True),
    })

    app_events = _schema({
        "customer_id": _id(),
        "ts": _ts(),
        "session_id": _id(),
        "event": _cat(tx.event_ids),
        "channel": _cat(EVENT_CHANNELS),
        "text": Column(str, nullable=True),  # what the customer typed or said to the avatar
    })

    # Free-text RM notes: weak labels for concerns that have no rule (design: keyword text features).
    rm_notes = _schema({
        "customer_id": _id(),
        "ts": _ts(),
        "rm_id": _id(),
        "text": _id(),
    })

    decisions = _schema({
        "tracking_id": _id(unique=True),
        "customer_id": _id(),
        "ts": _ts(),
        "policy": _id(),
        "trigger_type": _cat(tx.trigger_types, nullable=True),
        "stage": _cat(tx.stage_ids),
        "action": _cat(ACTIONS),
        "channel": _cat(DECISION_CHANNELS),
        "l2": _cat(l2, nullable=True),
        "l3": Column(str, nullable=True),
        "explored": Column(bool),
        "propensity": Column(float, Check.in_range(0, 1, include_min=False)),
        "holdout": Column(bool),
        "delivered": Column(bool),
    }, checks=[Check(lambda d: ~(d["holdout"] & d["delivered"]), error="a holdout decision is never delivered")])

    outcomes = _schema({
        "tracking_id": _id(unique=True),
        "customer_id": _id(),
        "window_days": Column(int, Check.gt(0)),
        "opened": Column(bool),
        "engaged": Column(bool),
        "booked": Column(bool),
        "booked_channel": _cat(BOOKING_CHANNELS, nullable=True),
        "days_to_booking": Column("Int64", Check.ge(0), nullable=True),
        "opted_out": Column(bool),
        "early_redemption": Column("boolean", nullable=True),
    })

    return {
        "customers": customers, "profile_features": profile_features, "stated_goals": stated_goals,
        "concerns_rule": concerns_rule, "holdings": holdings, "transactions": transactions,
        "products_l1": products_l1, "products_l2": products_l2, "products_l3": products_l3,
        "takeup": takeup, "app_events": app_events, "rm_notes": rm_notes, "decisions": decisions,
        "outcomes": outcomes,
    }


__all__ = ["ACTIONS", "DERIVED_FEATURES", "DERIVED_SIGNALS", "observable_schemas"]
