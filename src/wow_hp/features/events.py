"""Event streams for step 5, When to engage, from `app_events` only.

The stage model takes one step per customer and day of the event store. What it sees each day: how many
sessions the customer opened, and each event in those sessions. Events logged without a session
(`when.outside_sessions`, the idle event) stay out of the day's events: they only say there was no session
for a while, which the session counts already show. They still set the rule-based stage and name a state.

`EventStore` keeps the events as flat arrays in (customer, time) order, so twelve months of events for every
customer fit in memory; daily counts are built per block of customers when needed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from wow_hp.config import Config


@dataclass
class EventStore:
    ids: pd.Index  # customers, sorted
    days: pd.DatetimeIndex  # every day of the event store, first to last
    events: list[str]  # every event, taxonomy order
    seen: np.ndarray  # per event code: in a session, so the model sees it
    cust: np.ndarray  # per event, in (customer, time) order: customer row
    day: np.ndarray  # day number (a session's events count on the day it started)
    code: np.ndarray  # event code in `events`
    session: np.ndarray  # session number, -1 outside sessions
    ts: np.ndarray  # datetime64[ns]
    session_id: np.ndarray  # as logged
    sessions: np.ndarray  # customers x days: sessions opened
    base: np.ndarray  # customers: sessions per day over the store, the customer's own rate

    @property
    def session_events(self) -> list[str]:
        return [e for e, s in zip(self.events, self.seen, strict=True) if s]

    def rows(self, ids: pd.Index) -> np.ndarray:
        """Customer rows for `ids`."""
        pos = self.ids.get_indexer(ids)
        if (pos < 0).any():
            raise KeyError("customers missing from the event store")
        return pos

    def counts(self, rows: np.ndarray) -> np.ndarray:
        """Customers x days x session events: how many of each event, for the customers at `rows`."""
        local = np.full(len(self.ids), -1)
        local[rows] = np.arange(len(rows))
        sel = (local[self.cust] >= 0) & self.seen[self.code]
        code_map = np.cumsum(self.seen) - 1  # event code -> column among session events
        n_d, n_e = len(self.days), int(self.seen.sum())
        flat = (local[self.cust[sel]] * n_d + self.day[sel]) * n_e + code_map[self.code[sel]]
        out = np.bincount(flat, minlength=len(rows) * n_d * n_e)
        return out.reshape(len(rows), n_d, n_e).astype(np.int16)

    def select(self, rows: np.ndarray) -> np.ndarray:
        """Positions of the events of the customers at `rows`, in (customer order of `rows`, time) order."""
        local = np.full(len(self.ids), -1)
        local[rows] = np.arange(len(rows))
        pos = np.flatnonzero(local[self.cust] >= 0)
        return pos[np.argsort(local[self.cust[pos]], kind="stable")]


def event_store(cfg: Config, app_events: pd.DataFrame, ids: pd.Index, as_of: pd.Timestamp) -> EventStore:
    """Events up to the end of `as_of`, for the customers in `ids` (sorted)."""
    events = cfg.taxonomy.event_ids
    outside = set(cfg.models.when.outside_sessions)
    e = app_events[app_events["ts"] < as_of + pd.Timedelta(days=1)]
    cust = ids.get_indexer(e["customer_id"])
    keep = cust >= 0
    e, cust = e[keep], cust[keep]
    ts = e["ts"].to_numpy(dtype="datetime64[ns]")
    sid_code, sid = pd.factorize(e["session_id"].to_numpy())
    order = np.lexsort((sid_code, ts, cust))
    cust, ts, sid_code = cust[order], ts[order], sid_code[order]
    code = pd.Categorical(e["event"].to_numpy()[order], categories=events).codes.astype(np.int16)
    first = pd.Timestamp(ts.min()).normalize() if len(ts) else as_of
    days = pd.date_range(first, as_of, freq="D").as_unit("ns")
    day = ((ts - days[0].to_datetime64()) // np.timedelta64(1, "D")).astype(np.int32)

    seen = np.array([x not in outside for x in events])
    in_session = seen[code]
    session = np.where(in_session, sid_code, -1).astype(np.int64)
    start_day = np.full(len(sid), np.iinfo(np.int32).max, dtype=np.int32)
    np.minimum.at(start_day, sid_code[in_session], day[in_session])
    day[in_session] = start_day[sid_code[in_session]]  # a session past midnight stays on the day it started

    s_cust = np.full(len(sid), -1, dtype=np.int64)
    s_cust[sid_code[in_session]] = cust[in_session]
    opened = s_cust >= 0
    sessions = np.zeros((len(ids), len(days)), dtype=np.int16)
    np.add.at(sessions, (s_cust[opened], start_day[opened]), 1)
    base = sessions.sum(axis=1) / len(days)
    return EventStore(ids=ids, days=days, events=events, seen=seen, cust=cust, day=day, code=code, session=session,
                      ts=ts, session_id=np.asarray(sid, dtype=object)[sid_code], sessions=sessions, base=base)


def rule_stage_days(cfg: Config, store: EventStore, rows: np.ndarray) -> np.ndarray:
    """Customers x days: rule-based stage code at the end of each day (taxonomy order).

    The latest anchor event within `logged_policy.anchor_days` sets the stage; otherwise the hub."""
    stages = cfg.taxonomy.stage_ids
    n_d = len(store.days)
    anchor = anchor_codes(cfg, store)
    pos = store.select(rows)
    pos = pos[anchor[store.code[pos]] >= 0]
    local = np.full(len(store.ids), -1)
    local[rows] = np.arange(len(rows))
    key = local[store.cust[pos]] * n_d + store.day[pos]
    last = len(key) - 1 - np.unique(key[::-1], return_index=True)[1]  # the day's last anchor (time order)
    day_stage = np.full(len(rows) * n_d, -1, dtype=np.int8)
    day_stage[key[last]] = anchor[store.code[pos[last]]]
    day_stage = day_stage.reshape(len(rows), n_d)
    # carry each day's anchor forward for anchor_days
    idx = np.maximum.accumulate(np.where(day_stage >= 0, np.arange(n_d)[None, :], -1), axis=1)
    live = (idx >= 0) & (np.arange(n_d)[None, :] - idx < cfg.policies.logged_policy.anchor_days)
    out = np.full((len(rows), n_d), stages.index(cfg.taxonomy.hub), dtype=np.int8)
    carried = np.take_along_axis(day_stage, np.maximum(idx, 0), axis=1)
    out[live] = carried[live]
    return out


def rule_stage_events(cfg: Config, store: EventStore, pos: np.ndarray) -> np.ndarray:
    """Rule-based stage code just before each event at `pos` (taxonomy order): anchors before it only.

    `pos` must be in (customer, time) order, as `EventStore.select` gives."""
    stages = cfg.taxonomy.stage_ids
    anchor = anchor_codes(cfg, store)
    cust, ts, a = store.cust[pos], store.ts[pos], anchor[store.code[pos]]
    latest = np.maximum.accumulate(np.where(a >= 0, np.arange(len(pos)), -1))
    prev = np.concatenate([[-1], latest[:-1]])  # the latest anchor strictly before each event
    ok = prev >= 0
    ok[ok] = cust[prev[ok]] == cust[ok]
    window = np.timedelta64(cfg.policies.logged_policy.anchor_days, "D")
    live = ok.copy()
    live[ok] = ts[ok] - ts[prev[ok]] < window
    out = np.full(len(pos), stages.index(cfg.taxonomy.hub), dtype=np.int8)
    out[live] = a[prev[live]]
    return out


def anchor_codes(cfg: Config, store: EventStore) -> np.ndarray:
    """Per event code: the stage code it anchors, or -1."""
    stages = cfg.taxonomy.stage_ids
    by_id = {e.id: e.anchor for e in cfg.taxonomy.events}
    return np.array([stages.index(by_id[e]) if by_id[e] else -1 for e in store.events], dtype=np.int8)
