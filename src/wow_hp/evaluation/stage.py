"""Step 5 checks without labels: they run the same on a bank's event store.

On customers held out from Baum–Welch, with the model run forward in time (events up to then only):
- held-out log-likelihood gain: the stage model against one state (no stage), nats per in-session event;
- next-action lift: how often the most likely next event, given the stage, is the event that came, against
  always naming the most common event; the rule-based stage alongside;
- stage before an order: share of orders where the model already had the customer in an order-ready stage
  (`when.order_ready`), against that share over all events, and the rule-based stage; also for first orders
  (no order in the anchor window before), where the rule-based stage cannot know yet;
- stability: changes of the most likely stage between events of one session (a session sits in one stage),
  and stage changes per customer per 30 days.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from wow_hp.config import Config
from wow_hp.features.events import EventStore, anchor_codes, rule_stage_days, rule_stage_events
from wow_hp.models.stage import Filtered, StageModel, filter_customers, no_stage_loglik


@dataclass
class StageEval:
    """What the simulation-only checks reuse."""

    store: EventStore
    model: StageModel
    test_rows: np.ndarray
    filtered: Filtered
    rule_days: np.ndarray  # test customers x days: rule-based stage code


def _event_mix_by_rule(cfg: Config, store: EventStore, rows: np.ndarray) -> np.ndarray:
    """Stages x session events: the event mix just after each rule-based stage, on training customers."""
    pos = store.select(rows)
    rule = rule_stage_events(cfg, store, pos)
    seen = store.seen[store.code[pos]]
    code_map = np.cumsum(store.seen) - 1
    k, e = len(cfg.taxonomy.stage_ids), int(store.seen.sum())
    mix = np.zeros((k, e))
    np.add.at(mix, (rule[seen], code_map[store.code[pos[seen]]]), 1)
    return (mix + 1) / (mix + 1).sum(axis=1, keepdims=True)


def _switches(session: np.ndarray, stage: np.ndarray) -> tuple[int, int]:
    """(stage changes between consecutive events of a session, sessions with two or more events)."""
    same = session[1:] == session[:-1]
    changes = int(((stage[1:] != stage[:-1]) & same).sum())
    _, n = np.unique(session, return_counts=True)
    return changes, int((n >= 2).sum())


def when_checks(cfg: Config, store: EventStore, model: StageModel, split: pd.Series, train_ids: pd.Index,
                log: Callable[[str], None] = print) -> tuple[dict, StageEval]:
    wc = cfg.models.when
    stages = model.stages
    test = np.flatnonzero(split.reindex(store.ids).to_numpy() == "test")
    f = filter_customers(model, store, test)
    rule_days = rule_stage_days(cfg, store, test)

    code = store.code[f.pos]
    seen = store.seen[code]
    code_map = np.cumsum(store.seen) - 1
    n_events = int(seen.sum())

    # held-out log-likelihood against no stage
    ll1 = no_stage_loglik(model, store, test)
    gain = float((f.loglik.sum() - ll1.sum()) / n_events)

    # next action
    actual = code_map[code[seen]]
    before = f.before[seen].astype(float)
    pred = before @ model.emission
    acc_model = float((pred.argmax(axis=1) == actual).mean())
    p_model = float(np.log(pred[np.arange(len(actual)), actual]).mean())
    popular = int(model.no_stage.argmax())
    acc_pop = float((actual == popular).mean())
    p_pop = float(np.log(model.no_stage[actual]).mean())
    rule_before = rule_stage_events(cfg, store, f.pos)
    mix = _event_mix_by_rule(cfg, store, store.rows(train_ids))
    rule_pred = mix[rule_before[seen]]
    acc_rule = float((rule_pred.argmax(axis=1) == actual).mean())
    p_rule = float(np.log(rule_pred[np.arange(len(actual)), actual]).mean())

    # stage before an order
    ready = np.isin(np.arange(len(stages)), [stages.index(s) for s in wc.order_ready])
    order = seen & (code == store.events.index(wc.order_event))
    top_before = f.before.argmax(axis=1)
    before_order = float(ready[top_before[order]].mean()) if order.any() else 0.0
    before_any = float(ready[top_before[seen]].mean())
    rule_before_order = float(ready[rule_before[order]].mean()) if order.any() else 0.0
    mass_before_order = float(f.before[order][:, ready].sum(axis=1).mean()) if order.any() else 0.0
    # first orders: no order in the anchor window before, so the rule-based stage cannot be Transact yet
    first = order & ~ready[rule_before]
    before_first = float(ready[top_before[first]].mean()) if first.any() else 0.0

    # stability within sessions, and from day to day
    anchor = anchor_codes(cfg, store)
    sess = store.session[f.pos][seen]
    top_after = f.after[seen].argmax(axis=1)
    ch, n_multi = _switches(sess, top_after)
    a = anchor[code[seen]]
    rule_after = np.where(a >= 0, a, rule_before[seen])
    rule_ch, _ = _switches(sess, rule_after)
    daily = f.alpha.argmax(axis=2)
    per30 = float((daily[:, 1:] != daily[:, :-1]).sum() / len(test) / (daily.shape[1] - 1) * 30)
    rule_per30 = float((rule_days[:, 1:] != rule_days[:, :-1]).sum() / len(test) / (daily.shape[1] - 1) * 30)

    occupancy = {s: float((daily == i).mean()) for i, s in enumerate(stages)}
    rule_occupancy = {s: float((rule_days == i).mean()) for i, s in enumerate(stages)}

    out = {
        "model": f"Hidden Markov model, {len(stages)} states, Baum–Welch on unlabelled events (one step per day)",
        "as_of": str(store.days[-1].date()), "first_day": str(store.days[0].date()),
        "customers_test": len(test), "customers_train": len(train_ids), "days": len(store.days),
        "events_test": n_events, "orders_test": int(order.sum()),
        "iterations": len(model.history), "converged": model.converged,
        "loglik_per_day_train": model.history[-1] / (len(train_ids) * len(store.days)),
        "loglik_gain": gain,
        "next_action_lift": acc_model / acc_pop, "next_action_lift_rule": acc_rule / acc_pop,
        "next_action": {"model": acc_model, "rule": acc_rule, "popular": acc_pop, "popular_event": model.events[popular],
                        "logp_model": p_model, "logp_rule": p_rule, "logp_popular": p_pop},
        "stage_before_order": before_order, "stage_before_order_base": before_any,
        "stage_before_order_rule": rule_before_order, "ready_mass_before_order": mass_before_order,
        "first_orders": int(first.sum()), "stage_before_first_order": before_first,
        "switches_per_session": ch / max(n_multi, 1), "switches_per_session_rule": rule_ch / max(n_multi, 1),
        "sessions_multi": n_multi, "changes_per_30d": per30, "changes_per_30d_rule": rule_per30,
        "occupancy": occupancy, "occupancy_rule": rule_occupancy,
        "transitions": model.transmat.round(4).tolist(), "stationary": model.stationary.tolist(),
        "session_rate": model.rate.tolist(), "start": model.hmm.startprob_.tolist(),
        "emission": {s: dict(zip(model.events, model.emission[i].round(4).tolist(), strict=True))
                     for i, s in enumerate(stages)},
        "naming": model.naming.reset_index().to_dict(orient="records"),
        "seeded_as": model.seeded_as,
    }
    log(f"  held-out log-likelihood gain {gain:.3f} nats per event; next-action top-1 {acc_model:.1%} "
        f"(rule-based {acc_rule:.1%}, most common event {acc_pop:.1%}); before an order "
        f"{before_order:.0%} in {'/'.join(wc.order_ready)} (all events {before_any:.0%}); "
        f"{out['switches_per_session']:.2f} switches per session")
    return out, StageEval(store=store, model=model, test_rows=test, filtered=f, rule_days=rule_days)


def example_stream(cfg: Config, ev: StageEval, n: int = 12) -> dict:
    """One held-out customer's latest events with the stage after each: the first held-out customer whose
    latest `n` events include an order and pass through three or more AI-based stages."""
    st = ev.store
    f = ev.filtered
    order = st.events.index(cfg.models.when.order_event)
    cust = st.cust[f.pos]
    top = f.after.argmax(axis=1)
    for r in ev.test_rows:
        idx = np.flatnonzero(cust == r)[-n:]
        if len(idx) == n and (st.code[f.pos[idx]] == order).any() and len(set(top[idx])) >= 3:
            break
    rule = rule_stage_events(cfg, st, f.pos)
    anchor = anchor_codes(cfg, st)
    a = anchor[st.code[f.pos[idx]]]
    rule_after = np.where(a >= 0, a, rule[idx])
    return {"customer_id": str(st.ids[r]), "events": [
        {"ts": str(pd.Timestamp(st.ts[f.pos[i]])), "event": st.events[st.code[f.pos[i]]],
         "rule_stage": ev.model.stages[rule_after[j]],
         "posterior": dict(zip(ev.model.stages, (f.after[i] / f.after[i].sum()).round(3).tolist(), strict=True))}
        for j, i in enumerate(idx)]}
