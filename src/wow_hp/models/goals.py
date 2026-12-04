"""Step 2 (What matters to you), AI-based: one LightGBM classifier per goal and per concern.

Goals are supervised by the fact-find: a customer with a fact-find on file has each goal stated or not.
`matters.holdout_share` of those customers is held out for the checks; the rest train the models, with
out-of-fold scores (`matters.folds`) so no stored score comes from a model that saw its own label.

Concerns have no labels. Each concern model learns from a weak label:
- a concern with a rule learns the rule's result, on customers whose rule inputs are all on file. It then
  scores everyone, including customers the rule cannot judge (no fact-find, so no planned cash share);
- a concern without a rule learns from keyword mentions in avatar asks and RM notes. Its own mention count
  is left out of its inputs, so it learns which behaviour goes with the mention and can score customers
  who never said anything.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold

from wow_hp.config import Config
from wow_hp.features.goals import MENTION_PREFIX, RULE_PREFIX, GoalInputs
from wow_hp.models.common import lgbm, seed_for


@dataclass
class GoalModels:
    features: list[str]
    goals: dict[str, LGBMClassifier]
    concerns: dict[str, LGBMClassifier]
    concern_features: dict[str, list[str]]


def split_fact_finds(cfg: Config, inputs: GoalInputs) -> pd.Series:
    """train, test or unlabelled per customer. The held-out share is drawn once, seeded."""
    ids = inputs.x.index
    ff = inputs.fact_find.to_numpy(dtype=bool)
    rng = np.random.default_rng(seed_for(cfg, "matters.split"))
    test = ff & (rng.random(len(ids)) < cfg.models.matters.holdout_share)
    return pd.Series(np.where(~ff, "unlabelled", np.where(test, "test", "train")), index=ids, name="split")


def stated_matrix(cfg: Config, stated: pd.DataFrame, ids: pd.Index) -> pd.DataFrame:
    """Customers x goals: 1 when stated on the fact-find."""
    m = pd.crosstab(stated["customer_id"], stated["goal"]).clip(upper=1)
    return m.reindex(index=ids, columns=cfg.taxonomy.goal_ids).fillna(0).astype(int)


def _fit_oof(cfg: Config, name: str, x: pd.DataFrame, y: np.ndarray, rows: np.ndarray,
             score_rows: np.ndarray) -> tuple[LGBMClassifier, np.ndarray]:
    """Fit on `rows`; out-of-fold scores for `rows`, final-model scores for `score_rows` outside them."""
    out = np.full(len(x), np.nan)
    xi, yi = x.iloc[rows], y[rows]
    folds = StratifiedKFold(cfg.models.matters.folds, shuffle=True, random_state=seed_for(cfg, f"{name}.folds"))
    idx = np.flatnonzero(rows)
    if yi.min() == yi.max():  # one class only: nothing to learn, the score is that class
        out[:] = float(yi[0]) if len(yi) else 0.0
        return None, out  # type: ignore[return-value]
    for a, b in folds.split(xi, yi):
        m = lgbm(cfg, name).fit(xi.iloc[a], yi[a])
        out[idx[b]] = m.predict_proba(xi.iloc[b])[:, 1]
    final = lgbm(cfg, name).fit(xi, yi)
    rest = score_rows & ~rows
    if rest.any():
        out[rest] = final.predict_proba(x.loc[rest])[:, 1]
    return final, out


def fit_goal_models(cfg: Config, inputs: GoalInputs, stated: pd.DataFrame,
                    split: pd.Series) -> tuple[GoalModels, pd.DataFrame, pd.DataFrame]:
    """Return (models, goal scores, concern scores): scores are customers x goals and customers x concerns."""
    x = inputs.x
    ids = x.index
    y = stated_matrix(cfg, stated, ids)
    train = (split == "train").to_numpy()
    everyone = np.ones(len(ids), dtype=bool)
    goal_models, goal_scores = {}, {}
    for g in cfg.taxonomy.goal_ids:
        goal_models[g], goal_scores[g] = _fit_oof(cfg, f"matters.goal.{g}", x, y[g].to_numpy(), train, everyone)

    concern_models, concern_scores, concern_features = {}, {}, {}
    weak = weak_labels(cfg, inputs)
    for c in cfg.taxonomy.concern_ids:
        drop = [RULE_PREFIX + c] if c in inputs.rule.columns else [MENTION_PREFIX + c]
        cols = [f for f in x.columns if f not in drop]
        known = weak[c].notna().to_numpy()
        label = weak[c].fillna(False).to_numpy(dtype=int)
        model, score = _fit_oof(cfg, f"matters.concern.{c}", x[cols], label, known, everyone)
        concern_models[c], concern_scores[c], concern_features[c] = model, score, cols

    models = GoalModels(features=list(x.columns), goals=goal_models, concerns=concern_models,
                        concern_features=concern_features)
    return models, pd.DataFrame(goal_scores, index=ids), pd.DataFrame(concern_scores, index=ids)


def weak_labels(cfg: Config, inputs: GoalInputs) -> pd.DataFrame:
    """Customers x concerns: the rule's result where it can be judged, otherwise a keyword mention."""
    out = {}
    for c in cfg.taxonomy.concern_ids:
        if c in inputs.rule.columns:
            out[c] = inputs.rule[c].astype("boolean").where(inputs.evaluable[c], pd.NA)
        else:
            out[c] = (inputs.mentions[c] > 0).astype("boolean")
    return pd.DataFrame(out, index=inputs.x.index)
