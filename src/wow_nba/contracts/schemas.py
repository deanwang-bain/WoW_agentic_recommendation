"""Pandera schemas for every table in design section 5, plus truth and annotation tables.

These are the seam between synthetic and real data: the simulator fills them today, bank loaders
would fill them tomorrow. Fields beyond the design's "key fields" are marked `# added:` with the
reason, so they can be reviewed as contract changes.
"""

from __future__ import annotations

import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema

from wow_nba.config import INTENTS, SEGMENTS, SENTIMENTS, STAGES

WRAPPERS = [
    "deposit", "bond", "unit_trust", "etf", "listed_stock", "structured_note", "dci",
    "metal_account",
]
TIERS = ["premier_private", "premier", "emerging_affluent"]
NEEDS = [
    "allocation_drift", "concentration", "idle_cash", "maturity", "event_exposure",
    "house_view_change_on_holding", "goal_gap", "held_away_gap", "conversation",
]
ACTIONS = [
    "explain", "show_impact", "idea", "reinvest", "rm_handoff", "hold_for_brief",
    "link_accounts", "execute",
]
MODES = ["batch", "event", "conversation", "rm"]
HOLDOUT_FLAGS = ["none", "global", "local"]
CLIENT_EVENT_TYPES = [
    "maturity", "inflow", "goal_milestone", "quarter_end",
    "opt_out", "complaint", "accounts_linked",  # added: observable signals the hit ladder needs
]
SIDES = ["buy", "sell", "transfer_in", "transfer_out", "maturity"]

_ts = "datetime64[ns]"


def _cat(values: list[str], nullable: bool = False) -> Column:
    return Column(str, Check.isin(values), nullable=nullable)


# ------------------------------------------------------------------ observable tables
clients = DataFrameSchema(
    {
        "client_id": Column(str, unique=True),
        "tier": _cat(TIERS),
        "age_band": _cat(["25-34", "35-44", "45-54", "55-64", "65+"]),
        "risk_profile": Column(int, Check.in_range(1, 5)),
        "cka_passed": Column(bool),
        "consent_data_sharing": Column(bool),
        "rm_id": Column(str),
        "language": _cat(["en", "zh", "ms"]),
        # added: KYC-declared total investable wealth band (0-4); the bank collects this at
        # onboarding and the share-of-wallet model needs it.
        "declared_wealth_band": Column(int, Check.in_range(0, 4)),
    },
    strict=True, coerce=True,
)

exposures = DataFrameSchema(
    {
        "exposure_id": Column(str, unique=True),
        "asset_class": Column(str),
        "region": Column(str),
        "currency": Column(str),
        "duration": Column(str, nullable=True),
        "credit": Column(str, nullable=True),
        "style": Column(str, nullable=True),  # added: present in exposures.yaml
        "risk_rating": Column(int, Check.in_range(1, 5)),
    },
    strict=True, coerce=True,
)

products = DataFrameSchema(
    {
        "product_id": Column(str, unique=True),
        "name": Column(str),  # added: synthetic display name (never a real product)
        "wrapper": _cat(WRAPPERS),
        "primary_exposure": Column(str),  # added: largest look-through weight, for mapping
        "risk_rating": Column(int, Check.in_range(1, 5)),
        "requires_cka": Column(bool),
        "tenor_days": Column(float, Check.ge(0), nullable=True),
        "currency": Column(str),
        "min_ticket_sgd": Column(float, Check.gt(0)),
        "margin_bps": Column(float, Check.ge(0)),
        "house_preferred": Column(bool),
        "launch": Column(_ts),
        "expiry": Column(_ts, nullable=True),  # end of shelf life (note offer window end)
    },
    strict=True, coerce=True,
)

product_exposures = DataFrameSchema(
    {
        "product_id": Column(str),
        "exposure_id": Column(str),
        "weight": Column(float, Check.in_range(0, 1)),
    },
    strict=True, coerce=True, unique=["product_id", "exposure_id"],
)

house_views = DataFrameSchema(
    {
        "exposure_id": Column(str),
        "date": Column(_ts),  # effective from this date until the next row for the exposure
        "stance": _cat(["UW", "N", "OW"]),
        "conviction": Column(int, Check.in_range(1, 3)),
    },
    strict=True, coerce=True, unique=["exposure_id", "date"],
)

market_events = DataFrameSchema(
    {
        "event_id": Column(str),
        "type": _cat(["price_move", "house_view_change", "rate_move", "news"]),
        "exposure_id": Column(str),  # one row per affected exposure
        "magnitude": Column(float),
        "ts": Column(_ts),
    },
    strict=True, coerce=True,
)

client_events = DataFrameSchema(
    {
        "event_id": Column(str, unique=True),
        "client_id": Column(str),
        "type": _cat(CLIENT_EVENT_TYPES),
        "amount_sgd": Column(float, nullable=True),
        "ts": Column(_ts),
        "known_ts": Column(_ts),  # added: when the bank knew (maturities are known at booking)
        "product_id": Column(str, nullable=True),  # added: the maturing product
    },
    strict=True, coerce=True,
)

holdings = DataFrameSchema(
    {
        "client_id": Column(str),
        "product_id": Column(str),
        "date": Column(_ts),  # weekly end-of-week snapshot
        "units": Column(float, Check.ge(0)),
        "value_sgd": Column(float, Check.ge(0)),
    },
    strict=True, coerce=True,
)

transactions = DataFrameSchema(
    {
        "txn_id": Column(str, unique=True),
        "client_id": Column(str),
        "product_id": Column(str),
        "side": _cat(SIDES),
        "amount_sgd": Column(float, Check.ge(0)),
        "channel": _cat(["app", "rm"]),
        "ts": Column(_ts),
        "rec_id": Column(str, nullable=True),
    },
    strict=True, coerce=True,
)

sessions = DataFrameSchema(
    {
        "session_id": Column(str, unique=True),
        "client_id": Column(str),
        "channel": _cat(["voice", "text"]),
        "triggered_by": _cat(["push", "organic"]),
        "start": Column(_ts),
        "n_turns": Column(int, Check.ge(1)),
        "rec_id": Column(str, nullable=True),  # added: the push that opened the session
        "cta": _cat(["none", "options", "rm_call"]),  # added: UI call-to-action taken
    },
    strict=True, coerce=True,
)

utterances = DataFrameSchema(
    {
        "session_id": Column(str),
        "turn": Column(int, Check.ge(1)),
        "text": Column(str),
    },
    strict=True, coerce=True, unique=["session_id", "turn"],
)

decisions = DataFrameSchema(
    {
        "rec_id": Column(str, unique=True),
        "client_id": Column(str),
        "ts": Column(_ts),
        "mode": _cat(MODES),
        "moment_pred": _cat(list(STAGES), nullable=True),
        "need": _cat(NEEDS),
        "action": _cat(ACTIONS),
        "exposure_id": Column(str),
        "wrapper": _cat(WRAPPERS, nullable=True),
        "products_shown": Column(str),  # comma-separated product ids
        "scores": Column(str),  # JSON: top candidates and their policy scores
        # Probability the acting policy gave the chosen (action, exposure). Null only for
        # RM-discretion rows, which are not policy decisions (P10).
        "logging_propensity": Column(float, Check.in_range(0, 1), nullable=True),
        "policy": Column(str),
        "holdout_flag": _cat(HOLDOUT_FLAGS),
        "rule_outcomes": Column(str),  # JSON: rule -> pass | block:<reason> | route:<reason>
        "message": Column(str),
        "snapshot_hash": Column(str),
        # added: needed to analyse the log without re-deriving policy internals
        "delivered": Column(bool),
        "explored": Column(bool),
        "segment_pred": _cat(list(SEGMENTS), nullable=True),
        "session_id": Column(str, nullable=True),
        "lead_days": Column(float, nullable=True),  # days to maturity for maturity decisions
        "context": Column(str),  # JSON snapshot of the observable inputs used
    },
    strict=True, coerce=True,
)

outcomes = DataFrameSchema(
    {
        "rec_id": Column(str, unique=True),
        "engaged": Column(bool),
        "interested": Column(bool),
        "exposure_hit": Column(bool),
        "hit_channel": _cat(["app", "rm", "none"]),
        "hit_value": Column(float, Check.ge(0)),
        "quality_ok": Column("boolean", nullable=True),
        "opt_out": Column(bool),
        # added: the attribution report (P3) compares these
        "hit_rec_id": Column(bool),  # a transaction carrying this rec_id hit the exposure
        "hit_app_last_touch": Column(bool),  # app trade in the exposure within the window only
        "window_days": Column(int),
    },
    strict=True, coerce=True,
)

# Hand-labelled sample: in a bank this is an annotation exercise on a few % of sessions.
# added: the supervised intent and moment models need labels from somewhere observable.
utterance_labels = DataFrameSchema(
    {
        "session_id": Column(str),
        "turn": Column(int),
        "intent": _cat(list(INTENTS)),
        "sentiment": _cat(list(SENTIMENTS)),
    },
    strict=True, coerce=True, unique=["session_id", "turn"],
)

session_labels = DataFrameSchema(
    {"session_id": Column(str, unique=True), "stage": _cat(list(STAGES))},
    strict=True, coerce=True,
)

# ------------------------------------------------------------------------ truth tables
truth_clients = DataFrameSchema(
    {
        "client_id": Column(str, unique=True),
        "segment": _cat(list(SEGMENTS)),
        "self_direction": Column(float),
        "risk_appetite": Column(float),
        "digital_affinity": Column(float),
        "anxiety_baseline": Column(float),
        "held_away_share": Column(float, Check.in_range(0, 1)),
        "yield_enhancement_taste": Column(float),
        "trade_rate": Column(float, Check.ge(0)),
        "total_wealth_sgd": Column(float, Check.gt(0)),
        "aff__.+": Column(float, regex=True),
    },
    strict=True, coerce=True,
)

truth_utterances = DataFrameSchema(
    {
        "session_id": Column(str),
        "turn": Column(int),
        "intent": _cat(list(INTENTS)),
        "sentiment": _cat(list(SENTIMENTS)),
    },
    strict=True, coerce=True,
)

truth_sessions = DataFrameSchema(
    {
        "session_id": Column(str, unique=True),
        "stage": _cat(list(STAGES)),
        "anxious": Column(bool),
    },
    strict=True, coerce=True,
)

truth_effects = DataFrameSchema(
    {
        "rec_id": Column(str, unique=True),
        "segment": _cat(list(SEGMENTS)),
        "anxious": Column(bool),
        "p0": Column(float, Check.in_range(0, 1)),  # P(exposure hit | no contact)
        "p1": Column(float, Check.in_range(0, 1)),  # P(exposure hit | this action, delivered)
        "true_cate": Column(float),  # p1 - p0 (zero effect when not delivered)
        "p_engage": Column(float, Check.in_range(0, 1)),
        "effects": Column(str),  # planted effects that applied, e.g. "P2,P9"
        "stage": _cat(list(STAGES), nullable=True),
    },
    strict=True, coerce=True,
)

truth_trades = DataFrameSchema(
    {
        "txn_id": Column(str, unique=True),
        "cause": _cat(["organic", "induced", "reinvest", "consolidation", "rm_discretion",
                       "early_redemption", "maturity", "inflow"]),
        "cause_rec_id": Column(str, nullable=True),
    },
    strict=True, coerce=True,
)

OBSERVABLE: dict[str, DataFrameSchema] = {
    "clients": clients,
    "exposures": exposures,
    "products": products,
    "product_exposures": product_exposures,
    "house_views": house_views,
    "market_events": market_events,
    "client_events": client_events,
    "holdings": holdings,
    "transactions": transactions,
    "sessions": sessions,
    "utterances": utterances,
    "decisions": decisions,
    "outcomes": outcomes,
    "utterance_labels": utterance_labels,
    "session_labels": session_labels,
}

TRUTH: dict[str, DataFrameSchema] = {
    "truth_clients": truth_clients,
    "truth_utterances": truth_utterances,
    "truth_sessions": truth_sessions,
    "truth_effects": truth_effects,
    "truth_trades": truth_trades,
}

ALL: dict[str, DataFrameSchema] = {**OBSERVABLE, **TRUTH}


def schema(name: str) -> DataFrameSchema:
    if name not in ALL:
        raise KeyError(f"no contract named {name!r}")
    return ALL[name]


def is_restricted(name: str) -> bool:
    return name in TRUTH


__all__ = ["ALL", "OBSERVABLE", "TRUTH", "schema", "is_restricted", "pa"]
