"""`wow train`, step 5: the stage model, then every customer's stage now and their latest events.

1. The event store up to the last month end (`features/events.py`): one step per customer-day;
2. customers split (`when.holdout_share` held out for the checks); Baum–Welch on up to
   `when.train_customers` of the training customers (`models/stage.py`);
3. forward filtering for every customer, in time order as WoW would run it: the stage at the end of the
   last day (`stages`) and the stage probabilities after each of their latest `when.events_kept` events
   (`stage_events`). The rule-based stage sits alongside in both.
The fitted model, the split and the training sample go to `stage.joblib` for the checks.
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
from wow_hp.features.events import EventStore, anchor_codes, event_store, rule_stage_days, rule_stage_events
from wow_hp.models.common import models_dir, seed_for
from wow_hp.models.stage import BLOCK, StageModel, filter_customers, fit_stage_model

STAGE = "stage.joblib"
STEP5 = ("customers", "profile_features", "app_events")


def stage_split(cfg: Config, ids: pd.Index) -> pd.Series:
    rng = np.random.default_rng(seed_for(cfg, "when.split"))
    test = rng.random(len(ids)) < cfg.models.when.holdout_share
    return pd.Series(np.where(test, "test", "train"), index=ids, name="split")


def training_rows(cfg: Config, split: pd.Series) -> np.ndarray:
    """Rows of the training sample: up to `when.train_customers` training customers, seeded."""
    rows = np.flatnonzero(split.to_numpy() == "train")
    n = min(cfg.models.when.train_customers, len(rows))
    rng = np.random.default_rng(seed_for(cfg, "when.sample"))
    return np.sort(rng.choice(rows, n, replace=False))


def load_store(cfg: Config, t: T.Tables) -> tuple[EventStore, pd.Timestamp]:
    as_of = T.latest_as_of(t)
    return event_store(cfg, t["app_events"], T.customer_ids(t), as_of), as_of


def stage_outputs(cfg: Config, model: StageModel, store: EventStore,
                  as_of: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(stages, stage_events) for every customer, filtered in blocks."""
    stages = np.array(model.stages, dtype=object)
    anchor = anchor_codes(cfg, store)
    keep = cfg.models.when.events_kept
    now, recent = [], []
    for lo in range(0, len(store.ids), BLOCK):
        rows = np.arange(lo, min(lo + BLOCK, len(store.ids)))
        f = filter_customers(model, store, rows)
        last = f.alpha[:, -1].astype(float)
        last /= last.sum(axis=1, keepdims=True)
        rule_now = rule_stage_days(cfg, store, rows)[:, -1]
        now.append(pd.DataFrame({"customer_id": store.ids[rows], "as_of": as_of, "rule_stage": stages[rule_now],
                                 "stage": stages[last.argmax(axis=1)], "conf": last.max(axis=1),
                                 **{f"p_{s}": last[:, i] for i, s in enumerate(model.stages)}}))
        # the latest events per customer: rank from the end within each customer
        c = store.cust[f.pos]
        from_end = np.zeros(len(c), dtype=np.int64)
        if len(c):
            ends = np.r_[np.flatnonzero(c[1:] != c[:-1]), len(c) - 1]
            sizes = np.diff(np.r_[-1, ends])
            from_end = np.concatenate([np.arange(n)[::-1] for n in sizes])
        sel = from_end < keep
        pos = f.pos[sel]
        before_rule = rule_stage_events(cfg, store, f.pos)[sel]
        a = anchor[store.code[pos]]
        after = f.after[sel].astype(float)
        after /= after.sum(axis=1, keepdims=True)
        recent.append(pd.DataFrame({
            "customer_id": store.ids[store.cust[pos]], "ts": store.ts[pos], "session_id": store.session_id[pos],
            "event": np.array(store.events, dtype=object)[store.code[pos]],
            "rule_stage": stages[np.where(a >= 0, a, before_rule)], "stage": stages[after.argmax(axis=1)],
            **{f"p_{s}": after[:, i] for i, s in enumerate(model.stages)}}))
    return pd.concat(now, ignore_index=True), pd.concat(recent, ignore_index=True)


def train_step_5(cfg: Config, log: Callable[[str], None] = print) -> dict[str, Path]:
    t = T.load(cfg, list(STEP5))
    store, as_of = load_store(cfg, t)
    split = stage_split(cfg, store.ids)
    rows = training_rows(cfg, split)
    log("Step 5, When to engage: hidden Markov model on unlabelled event streams")
    log(f"  {len(store.code):,} events over {len(store.days)} days; {len(rows):,} training customers in the "
        f"Baum–Welch sample, {int((split == 'test').sum()):,} held out")
    model = fit_stage_model(cfg, store, rows, log=log)
    log("  states named: " + ", ".join(f"{s} ({h})" for s, h in zip(model.stages, model.naming["named_by"],
                                                                     strict=True)))
    now, recent = stage_outputs(cfg, model, store, as_of)
    out = {"stages": contracts.write("stages", now, run=RUN, cfg=cfg),
           "stage_events": contracts.write("stage_events", recent, run=RUN, cfg=cfg)}
    log("  stage now: " + ", ".join(f"{k} {v:.0%}" for k, v in now["stage"].value_counts(normalize=True).items()))
    joblib.dump({"model": model, "split": split, "train_ids": store.ids[rows], "as_of": as_of},
                models_dir() / STAGE)
    for name, path in out.items():
        log(f"  {name}: {path}")
    return out
