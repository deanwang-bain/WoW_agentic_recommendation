"""Simulation only: what the models recovered, checked against what the simulator planted.

The only evaluation module that reads truth (`tests/test_truth_isolation.py`). Real data has no truth, so
everything here drops out when `simulator/` is replaced by loaders; every other check stays.

Steps 1–2 (M3):
- segments: adjusted Rand index of the AI-based, k-means and rule-based segments against the true segment,
  and how often the label-free name matches the true segment;
- goals: AI-based goals against true goals for customers without a fact-find (the models never saw them),
  with the goals implied by rule-based concerns as the baseline;
- E5: goals implied only by behaviour (no linked concern present), found by the AI-based model vs rules;
- concerns: rule-based and AI-based concerns against the true concerns at the as-of date, and the rules
  also at the month end before the logged months (true concerns fall as take-ups resolve them).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, roc_auc_score

from wow_hp.config import Config, parse_target
from wow_hp.contracts.truth import read_truth
from wow_hp.evaluation.matters import ece
from wow_hp.features import tables as T
from wow_hp.features.goals import GoalInputs
from wow_hp.rules.concerns import fired


def concerns_at(cfg: Config, when: pd.Timestamp, ids: pd.Index) -> pd.DataFrame:
    """Customers x concerns: true intensity at the end of `when` (starting rows plus dated changes)."""
    tc = read_truth("truth_concerns")
    tc = tc[tc["as_of"] < T.window_end(when)].sort_values("as_of", kind="stable")
    last = tc.groupby(["customer_id", "concern"])["intensity"].last().unstack()
    return last.reindex(index=ids, columns=cfg.taxonomy.concern_ids).fillna(0.0)


def starting_concerns(cfg: Config, ids: pd.Index) -> pd.DataFrame:
    tc = read_truth("truth_concerns")
    first = tc[tc["as_of"] == tc["as_of"].min()]
    return first.pivot(index="customer_id", columns="concern", values="intensity").reindex(
        index=ids, columns=cfg.taxonomy.concern_ids).fillna(0.0)


def _pr(flag: np.ndarray, truth: np.ndarray) -> dict:
    return {"precision": float(truth[flag].mean()) if flag.any() else None,
            "recall": float(flag[truth].mean()) if truth.any() else None}


def _auc(truth: np.ndarray, score: np.ndarray) -> float | None:
    return float(roc_auc_score(truth, score)) if 0 < truth.mean() < 1 else None


def check_who(cfg: Config, segments: pd.DataFrame, variants: dict[str, pd.Series] | None = None) -> dict:
    seg = segments.set_index("customer_id")
    truth = read_truth("truth_customers").set_index("customer_id")["segment"].reindex(seg.index)
    ari = {name: float(adjusted_rand_score(truth, seg[col]))
           for name, col in [("ai", "ai_segment"), ("baseline", "baseline_segment"), ("rule", "rule_segment"),
                             ("life_stage", "life_stage")]}
    for name, labels in (variants or {}).items():
        ari[name] = float(adjusted_rand_score(truth, labels.reindex(seg.index)))
    target = parse_target(cfg.models.who.sim_only["adjusted_rand_vs_truth"])
    confusion = pd.crosstab(seg["ai_segment"], truth).reindex(index=cfg.taxonomy.segment_ids,
                                                              columns=cfg.taxonomy.segment_ids).fillna(0)
    return {
        "ari_vs_truth": ari["ai"],
        "ari": ari,
        "rule_segments": int(seg["rule_segment"].nunique()),
        "named_agreement": float((seg["ai_segment"] == truth).mean()),
        "named_agreement_baseline": float((seg["baseline_segment"] == truth).mean()),
        "true_share": truth.value_counts(normalize=True).reindex(cfg.taxonomy.segment_ids).fillna(0).to_dict(),
        "confusion": {"rows_ai": cfg.taxonomy.segment_ids, "cols_truth": cfg.taxonomy.segment_ids,
                      "values": confusion.astype(int).to_numpy().tolist()},
        "target": cfg.models.who.sim_only["adjusted_rand_vs_truth"],
        "met": bool(target.met(ari["ai"])),
    }


def check_matters(cfg: Config, t: T.Tables, inputs: GoalInputs, goal_scores: pd.DataFrame,
                  concern_scores: pd.DataFrame) -> dict:
    m = cfg.models.matters
    tx = cfg.taxonomy
    ids = inputs.x.index
    thr = m.threshold
    as_of = pd.Timestamp(goal_scores["as_of"].iloc[0])
    g = goal_scores.pivot(index="customer_id", columns="goal", values="score").reindex(ids)
    split = goal_scores.drop_duplicates("customer_id").set_index("customer_id")["split"].reindex(ids)
    tg = read_truth("truth_goals").pivot(index="customer_id", columns="goal", values="has_goal")
    tg = tg.reindex(index=ids, columns=tx.goal_ids).fillna(False).astype(bool)
    start = starting_concerns(cfg, ids)
    unl = (split == "unlabelled").to_numpy()

    linked = {goal: [c.id for c in tx.concerns if c.goal == goal] for goal in tx.goal_ids}
    rule_goal = pd.DataFrame({goal: inputs.rule[[c for c in cs if c in inputs.rule.columns]].any(axis=1)
                              if any(c in inputs.rule.columns for c in cs) else False
                              for goal, cs in linked.items()}, index=ids).astype(bool)

    goals = []
    for goal in tx.goal_ids:
        truth = tg[goal].to_numpy()[unl]
        p = g[goal].to_numpy()[unl]
        goals.append({"goal": goal, "prevalence": float(truth.mean()),
                      "ai": _pr(p >= thr, truth),
                      "ai_calibration_error": ece(p, truth.astype(float), m.calibration_bins),
                      "ai_auc": _auc(truth, g[goal].to_numpy()[unl]),
                      "rule_implied": _pr(rule_goal[goal].to_numpy()[unl], truth)})

    signals = cfg.world.planted_effects.E5_unstated_goals.signals
    e5 = []
    for goal, sigs in signals.items():
        implied = tg[goal].to_numpy() & (start[linked[goal]].max(axis=1).to_numpy() == 0) & unl
        e5.append({"goal": goal, "signals": list(sigs), "customers": int(implied.sum()),
                   "ai_recall": float((g[goal].to_numpy()[implied] >= thr).mean()) if implied.any() else None,
                   "rule_recall": float(rule_goal[goal].to_numpy()[implied].mean()) if implied.any() else None})
    target = parse_target(m.sim_only["unstated_goal_recall"])
    ai_min = min(r["ai_recall"] for r in e5 if r["ai_recall"] is not None)
    rule_max = max(r["rule_recall"] for r in e5 if r["rule_recall"] is not None)
    e5_status = "recovered" if target.met(ai_min) and rule_max < ai_min else (
        "partial" if any(target.met(r["ai_recall"] or 0) for r in e5) else "missed")

    now = concerns_at(cfg, as_of, ids)
    c = concern_scores.set_index(["customer_id", "concern"])
    concerns = []
    for k in tx.concern_ids:
        truth = (now[k] > 0).to_numpy()
        score = c.xs(k, level="concern")["score"].reindex(ids).to_numpy()
        said = c.xs(k, level="concern")["mentions"].reindex(ids).to_numpy() > 0
        row = {"concern": k, "prevalence": float(truth.mean()), "ai_auc": _auc(truth, score),
               "ai": _pr(score >= thr, truth), "ai_or_text": _pr((score >= thr) | said, truth),
               "rule": _pr(inputs.rule[k].to_numpy(), truth) if k in inputs.rule.columns else None}
        concerns.append(row)

    # Rules at the month end before the logged months, when fewer concerns had been resolved.
    ends = T.month_ends(t)
    before = ends[len(ends) - cfg.world.calendar.decision_log_months - 1]
    cr = t["concerns_rule"]
    cr_b = cr[cr["as_of"] == before].set_index("customer_id").reindex(ids)
    rule_b = fired(cfg, cr_b)
    then = concerns_at(cfg, before, ids)
    rules_before = [{"concern": k, **_pr(rule_b[k].to_numpy(), (then[k] > 0).to_numpy())} for k in rule_b.columns]

    return {
        "as_of": str(as_of.date()),
        "goals_without_fact_find": goals,
        "customers_without_fact_find": int(unl.sum()),
        "e5": e5,
        "e5_status": e5_status,
        "e5_target": m.sim_only["unstated_goal_recall"],
        "concerns": concerns,
        "rules_before": {"as_of": str(before.date()), "concerns": rules_before},
    }


def steps_1_2(cfg: Config, t: T.Tables, inputs: GoalInputs, segments: pd.DataFrame, goal_scores: pd.DataFrame,
              concern_scores: pd.DataFrame, variants: dict[str, pd.Series] | None = None) -> dict:
    return {"who": check_who(cfg, segments, variants),
            "matters": check_matters(cfg, t, inputs, goal_scores, concern_scores)}
