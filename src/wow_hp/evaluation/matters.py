"""Step 2 checks that need no truth: precision, recall and calibration per goal on held-out fact-finds,
coverage, and how the AI-based concern scores relate to their weak labels.

- precision and recall: at `matters.threshold`, on the fact-finds held out from training;
- calibration error: expected calibration error, `matters.calibration_bins` equal-width bins, per goal and
  pooled over all goals (the target reads the pooled value);
- coverage: share of customers with at least one goal shown, stated or AI-based at the threshold; also
  reported for customers without a fact-find, where only the AI-based model can show goals;
- text ablation: the goal models refitted on the same split without the keyword text features, to show
  what the text adds.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from wow_hp.config import Config
from wow_hp.features.goals import MENTION_PREFIX, GoalInputs
from wow_hp.features.text import VOLUME_COLUMNS
from wow_hp.models.goals import fit_goal_models, stated_matrix


def ece(p: np.ndarray, y: np.ndarray, bins: int) -> float:
    if len(p) == 0:
        return float("nan")
    b = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[b == i].mean() - y[b == i].mean()) * (b == i).mean() for i in range(bins) if (b == i).any()))


def _pr(p: np.ndarray, y: np.ndarray, thr: float) -> tuple[float, float]:
    shown = p >= thr
    prec = float(y[shown].mean()) if shown.any() else float("nan")
    rec = float(shown[y == 1].mean()) if (y == 1).any() else float("nan")
    return prec, rec


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if 0 < y.mean() < 1 else float("nan")


def goal_table(cfg: Config, scores: pd.DataFrame, y: pd.DataFrame, rows: np.ndarray) -> tuple[list[dict], float]:
    m = cfg.models.matters
    per, ps, ys = [], [], []
    for g in cfg.taxonomy.goal_ids:
        p, yy = scores.loc[rows, g].to_numpy(), y.loc[rows, g].to_numpy()
        prec, rec = _pr(p, yy, m.threshold)
        per.append({"goal": g, "precision": prec, "recall": rec, "auc": _auc(yy, p),
                    "calibration_error": ece(p, yy, m.calibration_bins), "prevalence": float(yy.mean()), "n": len(yy)})
        ps.append(p)
        ys.append(yy)
    return per, ece(np.concatenate(ps), np.concatenate(ys), m.calibration_bins)


def matters_checks(cfg: Config, inputs: GoalInputs, stated: pd.DataFrame, goal_scores: pd.DataFrame,
                   concern_scores: pd.DataFrame, log=print) -> dict:
    m = cfg.models.matters
    g = goal_scores.pivot(index="customer_id", columns="goal", values="score").reindex(inputs.x.index)
    split = goal_scores.drop_duplicates("customer_id").set_index("customer_id")["split"].reindex(inputs.x.index)
    y = stated_matrix(cfg, stated, inputs.x.index)
    test = (split == "test").to_numpy()
    per, pooled = goal_table(cfg, g, y, test)
    shown = (g >= m.threshold) | y.astype(bool)
    unl = (split == "unlabelled").to_numpy()
    out = {
        "model": "LightGBM, one per goal and concern (multi-label, one-vs-rest)",
        "as_of": str(goal_scores["as_of"].iloc[0].date()),
        "threshold": m.threshold,
        "per_goal": per,
        "precision_min": float(np.nanmin([r["precision"] for r in per])),
        "calibration_error": pooled,
        "coverage": float(shown.any(axis=1).mean()),
        "coverage_without_fact_find": float(shown.loc[unl].any(axis=1).mean()),
        "split": {k: int(v) for k, v in split.value_counts().items()},
        "fact_find_only_inputs": inputs.fact_find_only,
        "features": len(inputs.x.columns),
    }

    log("  step 2: goal models without text features (ablation)")
    no_text = copy.copy(inputs)
    no_text.x = inputs.x[[c for c in inputs.x.columns if not c.startswith(MENTION_PREFIX) and c not in VOLUME_COLUMNS]]
    _, g2, _ = fit_goal_models(cfg, no_text, stated, split)
    per2, pooled2 = goal_table(cfg, g2, y, test)
    out["without_text"] = {"per_goal": per2, "calibration_error": pooled2}

    c = concern_scores
    rows = []
    for k in cfg.taxonomy.concern_ids:
        ck = c[c["concern"] == k]
        known = ck["weak_label"].notna().to_numpy()
        wl = ck["weak_label"].fillna(False).to_numpy(dtype=int)
        has_rule = ck["rule"].notna().any() or any(x.id == k and x.rule for x in cfg.taxonomy.concerns)
        rows.append({
            "concern": k,
            "has_rule": bool(has_rule),
            "weak_label": "rule" if has_rule else "keyword mention",
            "judged_share": float(known.mean()),  # customers whose weak label is known
            "rule_share": float(ck["rule"].fillna(False).mean()) if has_rule else None,
            "ai_share": float((ck["score"] >= m.threshold).mean()),
            "mention_share": float((ck["mentions"] > 0).mean()),
            "auc_vs_weak_label": _auc(wl[known], ck["score"].to_numpy()[known]),
        })
    out["concerns"] = rows
    return out
