"""Pandera schemas for model outputs: what steps 1–2 produce for every customer (added in M3).

These are derived tables, not inputs: they are the same whether the inputs are synthetic or real. They sit
under `data/models/` and go through the same validated read and write as the observable tables. Rule-based
and AI-based results sit side by side in each table; neither replaces the other.
"""

from __future__ import annotations

from pandera.pandas import Check, Column, DataFrameSchema

from wow_hp.config import Config

RUN = "models"  # data/models/
SPLITS = ("train", "test", "unlabelled")  # goal scores: fact-finds used in training, held out, or none on file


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

    return {"segments": segments, "goal_scores": goal_scores, "concern_scores": concern_scores}


__all__ = ["RUN", "SPLITS", "output_schemas"]
