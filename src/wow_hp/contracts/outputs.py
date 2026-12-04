"""Pandera schemas for model outputs: what steps 1–5 produce for every customer (M3–M6).

These are derived tables, not inputs: they are the same whether the inputs are synthetic or real. They sit
under `data/models/` and go through the same validated read and write as the observable tables. Rule-based
and AI-based results sit side by side in each table; neither replaces the other.
"""

from __future__ import annotations

from pandera.pandas import Check, Column, DataFrameSchema

from wow_hp.config import PRODUCT_TYPES, Config

RUN = "models"  # data/models/
SPLITS = ("train", "test", "unlabelled")
OUTCOMES = ("pick", "route", "blocked", "held", "down", "pass")  # step 4, per customer and L2 (see rules/suitability.py)  # goal scores: fact-finds used in training, held out, or none on file


def _schema(columns: dict[str, Column], unique: list[str] | None = None) -> DataFrameSchema:
    return DataFrameSchema(columns, strict=True, coerce=True, unique=unique)


def _share(nullable: bool = False) -> Column:
    return Column(float, Check.in_range(0, 1), nullable=nullable)


def output_schemas(cfg: Config) -> dict[str, DataFrameSchema]:
    tx = cfg.taxonomy
    segs = tx.segment_ids
    stages = [s.id for s in cfg.models.who.rule_based.life_stages]

    segments = _schema({
        "customer_id": Column(str, unique=True),
        "as_of": Column("datetime64[ns]"),
        "rule_segment": Column(str, Check.str_length(min_value=1)),  # tier · life stage · main holding
        "life_stage": Column(str, Check.isin(stages)),
        "ai_segment": Column(str, Check.isin(segs)),  # Gaussian mixture, named without labels
        "ai_conf": _share(),  # membership probability of the assigned segment
        "baseline_segment": Column(str, Check.isin(segs)),  # k-means baseline, named the same way
        **{f"p_{s}": _share() for s in segs},
    })

    goal_scores = _schema({
        "customer_id": Column(str),
        "as_of": Column("datetime64[ns]"),
        "goal": Column(str, Check.isin(tx.goal_ids)),
        "stated": Column(bool),  # on file from the fact-find
        "priority": Column("Int64", Check.ge(1), nullable=True),
        "score": _share(),  # AI-based probability; out-of-fold for fact-finds used in training
        "split": Column(str, Check.isin(list(SPLITS))),
    }, unique=["customer_id", "goal"])

    concern_scores = _schema({
        "customer_id": Column(str),
        "as_of": Column("datetime64[ns]"),
        "concern": Column(str, Check.isin(tx.concern_ids)),
        "rule": Column("boolean", nullable=True),  # rule-based result; null with no rule or missing inputs
        "weak_label": Column("boolean", nullable=True),  # what the AI-based model learnt from; null if unknown
        "score": _share(),  # AI-based probability
        "mentions": Column(int, Check.ge(0)),  # keyword matches in avatar asks and RM notes in the window
        "evidence": Column(str, nullable=True),  # the latest matching text
    }, unique=["customer_id", "concern"])

    l2 = [x.id for x in cfg.products.l2]
    matching = _schema({
        "customer_id": Column(str),
        "as_of": Column("datetime64[ns]"),
        "l2": Column(str, Check.isin(l2)),
        "score": _share(),  # AI-based, weighted by outcome: affinity + people_like_you + combination
        "affinity": _share(),
        "people_like_you": _share(),
        "combination": Column(float, Check.in_range(-1, 1)),  # concern pairs can lower a product as well
        "rank": Column(int, Check.ge(1)),  # by score, ties to the more popular product
        "raw_score": _share(),  # the same model trained on raw sales, for comparison
        "expert_score": _share(),  # rule-based: the strongest linked concern in the profile
        "expert": Column(bool),  # the expert model links the product to a concern the customer has
    }, unique=["customer_id", "l2"])

    type_preference = _schema({
        "customer_id": Column(str),
        "as_of": Column("datetime64[ns]"),
        "type": Column(str, Check.isin(list(PRODUCT_TYPES))),
        "share": _share(),  # AI-based: predicted share of the customer's take-ups in this product type
    }, unique=["customer_id", "type"])

    l1 = [x.id for x in cfg.products.l1]
    fit = _schema({
        "customer_id": Column(str),
        "as_of": Column("datetime64[ns]"),
        "l2": Column(str, Check.isin(l2)),
        "l1": Column(str, Check.isin(l1)),
        "step3_rank": Column(int, Check.ge(1)),
        "score": _share(),  # step 3 score
        "order_score": Column(float, Check.ge(0)),  # step 3 score x house view x type preference
        "risk_ok": Column(bool),  # rule-based checks, as of the month end
        "concentration_ok": Column(bool),
        "cka_ok": Column(bool),
        "consent_ok": Column(bool),
        "ticket_ok": Column(bool),
        "house_view_down": Column(bool),
        "outcome": Column(str, Check.isin(list(OUTCOMES))),
        "pick": Column("Int64", Check.in_range(1, cfg.models.interest.top_n), nullable=True),  # shown, in order
        "l3": Column(str, nullable=True),  # the L3 product shown
        "reason": Column(str, Check.str_length(min_value=1)),
    }, unique=["customer_id", "l2"])

    stage_ids = tx.stage_ids
    stage_probs = {f"p_{s}": _share() for s in stage_ids}  # AI-based, forward-filtered: events up to then only
    stages_now = _schema({
        "customer_id": Column(str, unique=True),
        "as_of": Column("datetime64[ns]"),
        "rule_stage": Column(str, Check.isin(stage_ids)),  # the latest anchor event within anchor_days, else the hub
        "stage": Column(str, Check.isin(stage_ids)),  # AI-based: the most likely stage at the end of the day
        "conf": _share(),
        **stage_probs,
    })

    stage_events = _schema({
        "customer_id": Column(str),
        "ts": Column("datetime64[ns]"),
        "session_id": Column(str),
        "event": Column(str, Check.isin(tx.event_ids)),
        "rule_stage": Column(str, Check.isin(stage_ids)),  # after the event
        "stage": Column(str, Check.isin(stage_ids)),  # AI-based, after the event
        **stage_probs,
    })

    return {"segments": segments, "goal_scores": goal_scores, "concern_scores": concern_scores,
            "matching": matching, "type_preference": type_preference, "fit": fit, "stages": stages_now,
            "stage_events": stage_events}


__all__ = ["OUTCOMES", "RUN", "SPLITS", "output_schemas"]
