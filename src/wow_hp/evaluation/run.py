"""`wow evaluate`: steps 1–2 (label-free and fact-find checks), step 3 (held-out take-ups), step 4 (rules,
replay, preference), step 5 (label-free stage checks) and step 6 (uplift, timing, fatigue, message checks),
targets from `models.yaml`, saved results.

Results go to `data/eval/metrics.json`, one key per step, so the dashboard export reads numbers and never
computes them. Simulation-only checks live in `truth_check.py` and are added by the CLI when truth exists.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd

from wow_hp import contracts
from wow_hp.config import Config, parse_target
from wow_hp.contracts.outputs import RUN
from wow_hp.decision.wording import Shelf
from wow_hp.evaluation.action import ActionEval, action_checks
from wow_hp.evaluation.interest import HeldOut, interest_checks
from wow_hp.evaluation.matters import matters_checks
from wow_hp.evaluation.product import product_checks
from wow_hp.evaluation.stage import StageEval, example_stream, when_checks
from wow_hp.evaluation.who import who_checks
from wow_hp.features import tables as T
from wow_hp.features.decisions import anxiety_scores, decision_frame
from wow_hp.features.goals import GoalInputs, goal_inputs
from wow_hp.models.common import models_dir, seed_for
from wow_hp.models.train import SEGMENTATION
from wow_hp.models.train_action import ACTION, STEP6
from wow_hp.models.train_matching import MATCHING
from wow_hp.models.train_product import PREFERENCE, STEP4
from wow_hp.models.train_stage import STAGE, STEP5, load_store

METRICS = "metrics.json"
# models.yaml target name -> where the measured value sits in the step's results
TARGET_VALUES = {
    "who": {"silhouette": "silhouette", "month_on_month_stability": "stability",
            "smallest_segment_share": "smallest_share"},
    "matters": {"precision_min": "precision_min", "calibration_error_max": "calibration_error",
                "coverage": "coverage"},
    "interest": {"hit_at_3_vs_expert_model": "hit_vs_expert", "pushed_share_in_top3_max": "pushed_share"},
    "product": {"suitability_breaches": "breaches", "replay_identical": "replay_identical",
                "preference_top1_vs_popular": "pref_top1_vs_popular"},
    "when": {"loglik_gain": "loglik_gain", "next_action_lift": "next_action_lift",
             "switches_per_session": "switches_per_session"},
    "action": {"trigger_to_message_p95_min": "trigger_to_message_p95_min", "reply_p95_s": "reply_p95_s",
               "grounded_share": "grounded", "compliance_pass": "compliance", "opt_out_monthly_max": "opt_out_monthly"},
}


@dataclass
class Context:
    """What the simulation-only checks need, so they reuse the same inputs instead of rebuilding them."""

    tables: T.Tables
    inputs: GoalInputs
    segments: pd.DataFrame
    goal_scores: pd.DataFrame
    concern_scores: pd.DataFrame
    segment_variants: dict[str, pd.Series]  # cluster labels from the input ablation
    matching: dict | None = None  # step 3: the fitted models, profiles and split (`matching.joblib`)
    held_out: HeldOut | None = None  # step 3: held-out profiles and the chosen model's scores
    preference: dict | None = None  # step 4: the fitted preference model, examples and split
    stage: StageEval | None = None  # step 5: the event store, fitted model and held-out filtering
    action: ActionEval | None = None  # step 6: the decision frame, uplift model and anxiety scores


def eval_dir() -> Path:
    return contracts.data_dir() / "eval"


def target_checks(cfg: Config, step: str, results: dict) -> list[dict]:
    targets = getattr(cfg.models, step).targets
    out = []
    for name, text in targets.items():
        value = results[TARGET_VALUES[step][name]]
        out.append({"metric": name, "value": value, "target": text, "met": bool(parse_target(text).met(value))})
    return out


def evaluate_steps_1_2(cfg: Config, log: Callable[[str], None] = print,
                       tables: T.Tables | None = None) -> tuple[dict, Context]:
    t = T.load(cfg) if tables is None else tables
    as_of = T.latest_as_of(t)
    seg = contracts.read("segments", run=RUN, cfg=cfg)
    gs = contracts.read("goal_scores", run=RUN, cfg=cfg)
    cs = contracts.read("concern_scores", run=RUN, cfg=cfg)
    fitted = joblib.load(models_dir() / SEGMENTATION)
    if pd.Timestamp(fitted["as_of"]) != as_of:
        raise ValueError("the fitted models are from another run; run `uv run wow train` first")

    log("Checks, step 1: Who you are")
    who, variant_labels = who_checks(cfg, t, fitted["gaussian_mixture"], fitted["kmeans"], log=log)
    who["targets"] = target_checks(cfg, "who", who)

    log("Checks, step 2: What matters to you")
    inputs = goal_inputs(cfg, t, as_of)
    matters = matters_checks(cfg, inputs, t["stated_goals"], gs, cs, log=log)
    matters["targets"] = target_checks(cfg, "matters", matters)
    return {"who": who, "matters": matters}, Context(t, inputs, seg, gs, cs, variant_labels)


def evaluate_step_3(cfg: Config, ctx: Context, log: Callable[[str], None] = print) -> dict:
    """Step 3 on held-out customers. Fills `ctx.matching` and `ctx.held_out` for the simulation-only check."""
    t = ctx.tables
    if "takeup" not in t:
        t["takeup"] = contracts.read("takeup", run="history", cfg=cfg)
    art = joblib.load(models_dir() / MATCHING)
    if pd.Timestamp(art["as_of"]) != T.latest_as_of(t):
        raise ValueError("the fitted models are from another run; run `uv run wow train` first")
    log("Checks, step 3: What may interest you")
    interest, held = interest_checks(cfg, t, art, log=log)
    interest["targets"] = target_checks(cfg, "interest", interest)
    ctx.matching, ctx.held_out = art, held
    return interest


def evaluate_step_4(cfg: Config, ctx: Context, log: Callable[[str], None] = print) -> dict:
    """Step 4: audit, replay, preference and ordering. Uses `ctx.held_out` from step 3 when it is there."""
    t = ctx.tables
    for name in STEP4:
        if name not in t:
            t[name] = contracts.read(name, run="history", cfg=cfg)
    art = joblib.load(models_dir() / PREFERENCE)
    if pd.Timestamp(art["as_of"]) != T.latest_as_of(t):
        raise ValueError("the fitted models are from another run; run `uv run wow train` first")
    log("Checks, step 4: Which product fits")
    fit = contracts.read("fit", run=RUN, cfg=cfg)
    matching = contracts.read("matching", run=RUN, cfg=cfg)
    step4 = {name: t[name] for name in STEP4}
    product = product_checks(cfg, step4, fit, matching, art, ctx.held_out, seed_for(cfg, "product.replay"), log=log)
    product["targets"] = target_checks(cfg, "product", product)
    ctx.preference = art
    return product


def evaluate_step_5(cfg: Config, ctx: Context, log: Callable[[str], None] = print) -> dict:
    """Step 5: label-free stage checks on held-out customers."""
    t = ctx.tables
    for name in STEP5:
        if name not in t:
            t[name] = contracts.read(name, run="history", cfg=cfg)
    art = joblib.load(models_dir() / STAGE)
    if pd.Timestamp(art["as_of"]) != T.latest_as_of(t):
        raise ValueError("the fitted models are from another run; run `uv run wow train` first")
    log("Checks, step 5: When to engage")
    store, _ = load_store(cfg, t)
    when, ctx.stage = when_checks(cfg, store, art["model"], art["split"], art["train_ids"], log=log)
    when["targets"] = target_checks(cfg, "when", when)
    when["example"] = example_stream(cfg, ctx.stage)
    return when


def evaluate_step_6(cfg: Config, ctx: Context, log: Callable[[str], None] = print) -> dict:
    """Step 6: uplift, maturity timing, anxiety, fatigue and stage gate on the logged decisions; the next best
    action's checks and simulated delays."""
    t = ctx.tables
    for name in STEP6:
        if name not in t:
            t[name] = contracts.read(name, run="history", cfg=cfg)
    art = joblib.load(models_dir() / ACTION)
    if pd.Timestamp(art["as_of"]) != T.latest_as_of(t):
        raise ValueError("the fitted models are from another run; run `uv run wow train` first")
    log("Checks, step 6: Next best action")
    store = ctx.stage.store if ctx.stage is not None else load_store(cfg, t)[0]
    model = ctx.stage.model if ctx.stage is not None else joblib.load(models_dir() / STAGE)["model"]
    anxiety = anxiety_scores(cfg, store)
    frame = decision_frame(cfg, t, store, model, anxiety)
    nba = contracts.read("next_actions", run=RUN, cfg=cfg)
    action, ctx.action = action_checks(cfg, frame, art["split"], art, store, anxiety, nba, t["customers"],
                                       Shelf.from_tables(t["products_l3"]), log=log)
    action["targets"] = target_checks(cfg, "action", action)
    return action


def _clean(x):
    """JSON without NaN: missing values become null."""
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return None
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_clean(v) for v in x]
    if hasattr(x, "item"):  # numpy scalars
        return _clean(x.item())
    return x


def save_metrics(results: dict) -> Path:
    """Merge this run's results into data/eval/metrics.json, step by step."""
    path = eval_dir() / METRICS
    path.parent.mkdir(parents=True, exist_ok=True)
    current = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for key, value in _clean(results).items():
        if isinstance(value, dict) and isinstance(current.get(key), dict):
            current[key].update(value)
        else:
            current[key] = value
    path.write_text(json.dumps(current, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_metrics() -> dict:
    path = eval_dir() / METRICS
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
