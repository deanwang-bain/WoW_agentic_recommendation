"""`wow evaluate`, steps 1–2: the label-free and fact-find checks, targets from `models.yaml`, saved results.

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
from wow_hp.evaluation.matters import matters_checks
from wow_hp.evaluation.who import who_checks
from wow_hp.features import tables as T
from wow_hp.features.goals import GoalInputs, goal_inputs
from wow_hp.models.common import models_dir
from wow_hp.models.train import SEGMENTATION

METRICS = "metrics.json"
# models.yaml target name -> where the measured value sits in the step's results
TARGET_VALUES = {
    "who": {"silhouette": "silhouette", "month_on_month_stability": "stability",
            "smallest_segment_share": "smallest_share"},
    "matters": {"precision_min": "precision_min", "calibration_error_max": "calibration_error",
                "coverage": "coverage"},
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


def eval_dir() -> Path:
    return contracts.data_dir() / "eval"


def target_checks(cfg: Config, step: str, results: dict) -> list[dict]:
    targets = getattr(cfg.models, step).targets
    out = []
    for name, text in targets.items():
        value = results[TARGET_VALUES[step][name]]
        out.append({"metric": name, "value": value, "target": text, "met": bool(parse_target(text).met(value))})
    return out


def evaluate_steps_1_2(cfg: Config, log: Callable[[str], None] = print) -> tuple[dict, Context]:
    t = T.load(cfg)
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
