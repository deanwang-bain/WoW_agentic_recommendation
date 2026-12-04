"""`wow train`, steps 1–2: fit the segment and goal models and write their outputs through the contracts.

Writes `data/models/segments`, `goal_scores` and `concern_scores` (validated, `contracts/outputs.py`)
and the fitted models (`segmentation.joblib`, `goals.joblib`) for the checks and the dashboard.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from wow_hp import contracts
from wow_hp.config import Config
from wow_hp.contracts.outputs import RUN
from wow_hp.features import tables as T
from wow_hp.features.goals import goal_inputs
from wow_hp.features.segment import MIX_PREFIX, naming_profile, segment_features
from wow_hp.models.common import models_dir
from wow_hp.models.goals import fit_goal_models, split_fact_finds, stated_matrix, weak_labels
from wow_hp.models.segmentation import SegmentModel, fit_segments
from wow_hp.rules.segment import rule_segments

SEGMENTATION = "segmentation.joblib"
GOALS = "goals.joblib"


def segments_table(cfg: Config, t: T.Tables, as_of: pd.Timestamp, x: pd.DataFrame, gmm: SegmentModel,
                   km: SegmentModel) -> pd.DataFrame:
    ids = x.index
    mem = gmm.membership(x)
    named = pd.DataFrame(mem, index=ids, columns=[f"p_{n}" for n in gmm.names])
    named = named[[f"p_{s}" for s in cfg.taxonomy.segment_ids]]
    cu = t["customers"].set_index("customer_id")
    mix = x[[c for c in x.columns if c.startswith(MIX_PREFIX)]].rename(columns=lambda c: c[len(MIX_PREFIX):])
    rules = rule_segments(cfg, cu, T.ages(t, as_of, ids), mix)
    return pd.concat([
        pd.DataFrame({"customer_id": ids, "as_of": as_of}, index=ids),
        rules,
        pd.DataFrame({"ai_segment": gmm.segments(x), "ai_conf": mem.max(axis=1),
                      "baseline_segment": km.segments(x)}, index=ids),
        named,
    ], axis=1).reset_index(drop=True)


def _long(scores: pd.DataFrame, key: str, as_of: pd.Timestamp) -> pd.DataFrame:
    out = scores.rename_axis("customer_id").reset_index().melt(id_vars="customer_id", var_name=key, value_name="score")
    return out.assign(as_of=as_of)


def train_steps_1_2(cfg: Config, log: Callable[[str], None] = print) -> dict[str, Path]:
    t = T.load(cfg)
    as_of = T.latest_as_of(t)
    out: dict[str, Path] = {}
    models_dir().mkdir(parents=True, exist_ok=True)

    log(f"Step 1, Who you are: segments as of {as_of.date()}")
    x = segment_features(cfg, t, as_of)
    profile = naming_profile(cfg, t, as_of, x)
    gmm = fit_segments(cfg, x, profile)
    km = fit_segments(cfg, x, profile, kind="kmeans", transform=gmm.transform)
    seg = segments_table(cfg, t, as_of, x, gmm, km)
    out["segments"] = contracts.write("segments", seg, run=RUN, cfg=cfg)
    joblib.dump({"gaussian_mixture": gmm, "kmeans": km, "as_of": as_of}, models_dir() / SEGMENTATION)
    shares = seg["ai_segment"].value_counts(normalize=True).reindex(cfg.taxonomy.segment_ids).fillna(0)
    log("  AI-based segments: " + ", ".join(f"{s} {v:.0%}" for s, v in shares.items()))

    log("Step 2, What matters to you: goals and concerns")
    inputs = goal_inputs(cfg, t, as_of)
    split = split_fact_finds(cfg, inputs)
    models, goal_scores, concern_scores = fit_goal_models(cfg, inputs, t["stated_goals"], split)
    ids = inputs.x.index

    stated = stated_matrix(cfg, t["stated_goals"], ids)
    prio = t["stated_goals"].set_index(["customer_id", "goal"])["priority"]
    g = _long(goal_scores, "goal", as_of)
    key = pd.MultiIndex.from_arrays([g["customer_id"], g["goal"]])
    g["stated"] = stated.stack().reindex(key).to_numpy(dtype=bool)
    g["priority"] = pd.array(prio.reindex(key).to_numpy(), dtype="Int64")
    g["split"] = split.reindex(g["customer_id"]).to_numpy()
    out["goal_scores"] = contracts.write("goal_scores", g, run=RUN, cfg=cfg)

    c = _long(concern_scores, "concern", as_of)
    key = pd.MultiIndex.from_arrays([c["customer_id"], c["concern"]])
    rule = inputs.rule.astype("boolean").where(inputs.evaluable, pd.NA)
    rule = rule.reindex(columns=cfg.taxonomy.concern_ids)  # no rule: null
    c["rule"] = pd.array(rule.stack().reindex(key).to_numpy(), dtype="boolean")
    weak = weak_labels(cfg, inputs)
    c["weak_label"] = pd.array(weak.stack().reindex(key).to_numpy(), dtype="boolean")
    c["mentions"] = inputs.mentions.stack().reindex(key).to_numpy(dtype=int)
    c["evidence"] = inputs.evidence.stack().reindex(key).to_numpy(dtype=object)
    out["concern_scores"] = contracts.write("concern_scores", c, run=RUN, cfg=cfg)
    joblib.dump({"models": models, "split": split, "as_of": as_of}, models_dir() / GOALS)

    shown = (goal_scores >= cfg.models.matters.threshold) | stated.astype(bool)
    log(f"  {int((split == 'train').sum()):,} fact-finds train, {int((split == 'test').sum()):,} held out, "
        f"{int((split == 'unlabelled').sum()):,} without a fact-find; "
        f"{np.mean(shown.any(axis=1)):.0%} of customers have at least one goal")
    for name, path in out.items():
        log(f"  {name}: {path}")
    return out
