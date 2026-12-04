"""`wow train`, step 3: concern profiles over time, the matching models, and matches for every customer.

1. Concern profiles at each cutoff (`features/interactions.py: cutoffs`), from the step 2 models;
2. what each profile was followed by: take-ups in the window, raw and good (resolved and held 90 days);
3. customers split: `interest.holdout_share` held out for the checks; k and the neighbour weight chosen
   on validation customers inside the rest; models fitted on raw sales and weighted by outcome;
4. matches as of the last month end for every customer, written to `data/models/matching`.
The fitted models, the profiles and the split go to `matching.joblib` for the checks.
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
from wow_hp.features.interactions import GOOD, RAW, cutoffs, label_matrix, window_takeups
from wow_hp.models.common import models_dir, seed_for
from wow_hp.models.goals import GoalModels
from wow_hp.models.matching import expert_matrix, expert_scores, fit_matching, top_n, tune
from wow_hp.models.profile import concern_profile, concern_scores_at

MATCHING = "matching.joblib"
GOALS = "goals.joblib"


def profiles_at(cfg: Config, t: T.Tables, models: GoalModels, when: list[pd.Timestamp]) -> pd.DataFrame:
    """customer_id, cutoff and one column per concern: the concern profile at each month end."""
    out = []
    for c in when:
        inputs = goal_inputs(cfg, t, c)
        prof = concern_profile(cfg, inputs, concern_scores_at(cfg, inputs, models))
        out.append(prof.rename_axis("customer_id").reset_index().assign(cutoff=c))
    cols = ["customer_id", "cutoff", *cfg.taxonomy.concern_ids]
    return pd.concat(out, ignore_index=True)[cols]


def customer_split(cfg: Config, customers: pd.Index) -> pd.Series:
    rng = np.random.default_rng(seed_for(cfg, "interest.split"))
    test = rng.random(len(customers)) < cfg.models.interest.holdout_share
    return pd.Series(np.where(test, "test", "train"), index=customers, name="split")


def train_step_3(cfg: Config, log: Callable[[str], None] = print) -> dict[str, Path]:
    ic = cfg.models.interest
    concerns = cfg.taxonomy.concern_ids
    l2 = [x.id for x in cfg.products.l2]
    t = T.load(cfg, [*T.STEP12, "takeup"])
    as_of = T.latest_as_of(t)
    goal_models = joblib.load(models_dir() / GOALS)["models"]

    log("Step 3, What may interest you: concern profiles and what followed them")
    cuts = cutoffs(cfg, t)
    ex = profiles_at(cfg, t, goal_models, cuts)
    takeups = window_takeups(cfg, t, cuts)
    y = {kind: label_matrix(ex, takeups, l2, kind).astype(np.uint8) for kind in (RAW, GOOD)}
    split = customer_split(cfg, T.customer_ids(t))
    train = (split.reindex(ex["customer_id"]) == "train").to_numpy()
    p = ex[concerns].to_numpy(dtype=float)
    popularity = y[RAW][train].sum(axis=0).astype(float)
    log(f"  {len(cuts)} cutoffs ({cuts[0].date()} to {cuts[-1].date()}), {len(ex):,} profiles; "
        f"{y[RAW].any(axis=1).mean():.1%} followed by a take-up within {ic.window_days} days, "
        f"{y[GOOD].any(axis=1).mean():.1%} by a good one")

    k, w, grid = tune(cfg, p[train], y[GOOD][train].astype(float), ex["customer_id"].to_numpy()[train], popularity,
                      seed_for(cfg, "interest.validation"))
    log(f"  chosen on validation customers: {k} neighbours, weight {w} on people like you")
    models = {kind: fit_matching(cfg, p[train], y[kind][train].astype(float), kind, l2, k, w) for kind in (RAW, GOOD)}

    log(f"  matches as of {as_of.date()}")
    inputs = goal_inputs(cfg, t, as_of)
    prof = concern_profile(cfg, inputs, concern_scores_at(cfg, inputs, goal_models))
    pe = prof[concerns].to_numpy(dtype=float)
    idx = models[GOOD].neighbours.neighbours(pe)  # the same training profiles for both models
    parts = models[GOOD].parts(pe, idx)
    ranks = np.empty_like(parts["score"], dtype=int)
    order = top_n(parts["score"], popularity, len(l2))
    np.put_along_axis(ranks, order, np.arange(1, len(l2) + 1)[None, :].repeat(len(pe), 0), axis=1)
    linked = (pe >= cfg.models.matters.threshold).astype(float) @ expert_matrix(cfg, l2) > 0
    n, m = pe.shape[0], len(l2)
    table = pd.DataFrame({
        "customer_id": np.repeat(prof.index.to_numpy(), m), "as_of": as_of, "l2": np.tile(l2, n),
        "score": parts["score"].ravel().clip(0, 1), "affinity": parts["affinity"].ravel(),
        "people_like_you": parts["people_like_you"].ravel(), "combination": parts["combination"].ravel(),
        "rank": ranks.ravel(), "raw_score": models[RAW].score(pe, idx).ravel().clip(0, 1),
        "expert_score": expert_scores(cfg, pe, l2).ravel(), "expert": linked.ravel(),
    })
    out = {"matching": contracts.write("matching", table, run=RUN, cfg=cfg)}
    joblib.dump({"models": models, "examples": ex, "labels": y, "split": split, "popularity": popularity,
                 "l2": l2, "cutoffs": cuts, "tuning": {"k": k, "weight": w, "grid": grid}, "as_of": as_of,
                 "profile_now": prof}, models_dir() / MATCHING)
    log(f"  matching: {out['matching']}")
    return out
