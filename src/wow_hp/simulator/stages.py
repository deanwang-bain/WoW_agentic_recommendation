"""True journey stages (E6), the anxious state (E8), app sessions and events, RM contacts and notes.

Every customer has one true stage per day, moving by the E6 transition matrix. How often they open the app
depends on their trait and their stage; what they do in a session is drawn from that stage's events
(world.yaml: stage_process.emissions). After a month in which equities fell while sitting more than the
drawdown threshold below their peak, anxiety-prone customers become anxious for the next month: they open
the app more, check alerts and ask why things moved.

Only the last `app_event_months` of events are written, as the bank's event store would hold. Session counts
and RM contacts cover the whole history, since behaviour features and RM-led sales need them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from wow_hp.config import Config
from wow_hp.simulator.market import drawdown
from wow_hp.simulator.streams import Streams, history_end, history_start, month_ends
from wow_hp.simulator.strings import ids, take

MINUTE = np.timedelta64(1, "m")
SECOND = np.timedelta64(1, "s")
DAY_CHUNK = 92


@dataclass
class Activity:
    days: pd.DatetimeIndex  # every day of the history
    stage: np.ndarray  # customers x days: true stage code, taxonomy order
    anxious: np.ndarray  # customers x days: the E8 state
    sessions: np.ndarray  # customers x days: app sessions
    anxious_months: list[pd.Timestamp]  # first day of each month with an anxious episode
    contacts: pd.DataFrame  # RM contacts: cust (row number), ts; sorted by ts
    event_start: pd.Timestamp  # first day of the event store

    def day(self, ts: np.ndarray) -> np.ndarray:
        """Day index of each timestamp, clipped to the history."""
        d = (np.asarray(ts, dtype="datetime64[D]") - np.datetime64(self.days[0].date(), "D")).astype(int)
        return np.clip(d, 0, len(self.days) - 1)


def transition_matrix(cfg: Config) -> np.ndarray:
    st = cfg.taxonomy.stage_ids
    tr = cfg.world.planted_effects.E6_stage_dynamics.transitions
    return np.array([[tr[a][b] for b in st] for a in st])


def stationary(p: np.ndarray) -> np.ndarray:
    vals, vecs = np.linalg.eig(p.T)
    v = np.real(vecs[:, np.argmin(np.abs(vals - 1))])
    return v / v.sum()


def _month_number(days: pd.DatetimeIndex) -> np.ndarray:
    return (days.year - days[0].year) * 12 + days.month - days[0].month


def simulate_activity(cfg: Config, streams: Streams, people: pd.DataFrame, returns: pd.DataFrame) -> Activity:
    w, sp = cfg.world, cfg.world.stage_process
    n = len(people)
    days = pd.date_range(history_start(cfg), history_end(cfg), freq="D").as_unit("ns")
    p = transition_matrix(cfg)
    cum = p.cumsum(axis=1)
    cum[:, -1] = 1.0
    pi = stationary(p)

    rng = streams("stages")
    stage = np.empty((n, len(days)), dtype=np.int8)
    s = rng.choice(len(pi), size=n, p=pi)
    stage[:, 0] = s
    for d in range(1, len(days)):
        s = (rng.random(n)[:, None] > cum[s]).sum(axis=1)
        stage[:, d] = s

    # E8: an anxious month follows a month in which equities fell while beyond the drawdown threshold.
    anxious = np.zeros_like(stage, dtype=bool)
    months: list[pd.Timestamp] = []
    if "equities" in returns:
        eq = returns["equities"]
        dd = drawdown(eq)
        hit = (eq.to_numpy() < 0) & (dd.to_numpy() > w.market.drawdown_threshold)
        month_no = _month_number(days)
        a_rng = streams("anxiety")
        p_anx = np.clip(people["anxiety_baseline"].to_numpy() * w.anxiety_state.scale, 0, 1)
        for m in np.flatnonzero(hit[:-1]) + 1:
            who = a_rng.random(n) < p_anx
            cols = np.flatnonzero(month_no == m)
            anxious[np.ix_(who, cols)] = True
            months.append(days[cols[0]])

    # Sessions: the trait sets the average; the stage and anxiety move it day to day.
    mult = np.array([sp.session_multiplier[x] for x in cfg.taxonomy.stage_ids])
    base = people["app_sessions_week"].to_numpy() / 7 / float(pi @ mult)
    s_rng = streams("sessions")
    sessions = np.empty(stage.shape, dtype=np.int16)
    for lo in range(0, len(days), DAY_CHUNK):
        sl = slice(lo, lo + DAY_CHUNK)
        lam = base[:, None] * mult[stage[:, sl]] * np.where(anxious[:, sl], w.anxiety_state.session_multiplier, 1.0)
        sessions[:, sl] = s_rng.poisson(lam)

    # RM contacts: customers with an RM, at their trait rate, on working hours of any day.
    c_rng = streams("rm_contacts")
    ends = month_ends(cfg)
    starts = ends - pd.offsets.MonthBegin(1)
    rate = people["rm_contacts_month"].to_numpy() * people["rm_id"].notna().to_numpy()
    counts = c_rng.poisson(rate[:, None], size=(n, len(ends)))
    cust, month = np.nonzero(counts)
    k = counts[cust, month]
    cust, month = np.repeat(cust, k), np.repeat(month, k)
    span = (ends - starts).days.to_numpy() + 1
    offset = c_rng.integers(0, span[month]) * np.timedelta64(1, "D") + c_rng.integers(9 * 60, 18 * 60, len(cust)) * MINUTE
    ts = starts.to_numpy()[month] + offset
    contacts = pd.DataFrame({"cust": cust, "ts": ts}).sort_values(["ts", "cust"], kind="stable").reset_index(drop=True)

    first = ends[-cfg.world.calendar.app_event_months] - pd.offsets.MonthBegin(1)
    return Activity(days=days, stage=stage, anxious=anxious, sessions=sessions, anxious_months=months,
                    contacts=contacts, event_start=first)


def app_events(cfg: Config, streams: Streams, people: pd.DataFrame, intensity: np.ndarray,
               act: Activity) -> pd.DataFrame:
    """App and avatar events in the event store. Keeps a `cust` column (row number) for the simulator."""
    tx, sp, ts_cfg = cfg.taxonomy, cfg.world.stage_process, cfg.world.text_signals
    rng = streams("app_events")
    n_stage = len(tx.stage_ids)
    session_events = [e for e in tx.event_ids if e != sp.idle_event]
    w0 = int(np.searchsorted(act.days, act.event_start))

    cust, day = np.nonzero(act.sessions[:, w0:])
    k = act.sessions[:, w0:][cust, day]
    cust, day = np.repeat(cust, k), np.repeat(day, k) + w0
    order = np.lexsort((rng.random(len(cust)), day, cust))
    cust, day = cust[order], day[order]
    n_s = len(cust)
    start = act.days.to_numpy()[day] + rng.integers(7 * 60, 23 * 60 + 30, n_s) * MINUTE
    avatar = rng.random(n_s) < sp.avatar_share
    n_ev = 1 + rng.poisson(sp.extra_events_per_session, n_s)
    group = act.stage[cust, day].astype(int) * 2 + act.anxious[cust, day]

    probs = np.zeros((2 * n_stage, len(session_events)))
    tilt = np.array([cfg.world.anxiety_state.event_tilt.get(e, 1.0) for e in session_events])
    for i, s in enumerate(tx.stage_ids):
        row = np.array([sp.emissions[s].get(e, 0.0) for e in session_events])
        probs[2 * i] = row / row.sum()
        probs[2 * i + 1] = row * tilt / (row * tilt).sum()
    cum = probs.cumsum(axis=1)
    cum[:, -1] = 1.0

    sess = np.repeat(np.arange(n_s), n_ev)
    first = np.cumsum(n_ev) - n_ev
    pos = np.arange(len(sess)) - np.repeat(first, n_ev)
    code = np.empty(len(sess), dtype=np.int16)
    for lo in range(0, len(sess), 2_000_000):
        sl = slice(lo, lo + 2_000_000)
        code[sl] = (rng.random(len(code[sl]))[:, None] > cum[group[sess[sl]]]).sum(axis=1)
    ev_ts = start[sess] + pos * MINUTE + rng.integers(0, 60, len(sess)) * SECOND
    ev_name = np.array(session_events, dtype=object)[code]

    # Text: asks in avatar sessions. When the customer has a concern that fits the ask, it usually comes up.
    vocab: list[str] = []
    text_code = np.full(len(sess), -1, dtype=np.int64)
    texted = avatar[sess] & np.isin(ev_name, list(ts_cfg.generic_asks))
    who_all = cust[sess]
    for ev, generic in ts_cfg.generic_asks.items():
        rows = np.flatnonzero(texted & (ev_name == ev))
        if not len(rows):
            continue
        fits = [c for c, a in ts_cfg.asks.items() if a.event == ev]
        cols = [tx.concern_ids.index(c) for c in fits]
        weight = intensity[who_all[rows]][:, cols] if cols else np.zeros((len(rows), 0))
        signal = (weight.sum(axis=1) > 0) & (rng.random(len(rows)) < ts_cfg.ask_signal)
        g_base = len(vocab)
        vocab += generic
        text_code[rows] = g_base + rng.integers(0, len(generic), len(rows))
        if signal.any():
            pick = _choose(weight[signal], rng)
            for j, c in enumerate(fits):
                sel = rows[signal][pick == j]
                if len(sel):
                    t = ts_cfg.asks[c].texts
                    base_c = len(vocab)
                    vocab += t
                    text_code[sel] = base_c + rng.integers(0, len(t), len(sel))
    channel = np.where(texted, "avatar", "app")

    # idle_7d: every idle_days without a session, at 09:00.
    since = np.zeros(len(people), dtype=np.int32)
    idle_c, idle_d = [], []
    for d in range(len(act.days)):
        since = np.where(act.sessions[:, d] > 0, 0, since + 1)
        if d >= w0:
            hit = np.flatnonzero((since > 0) & (since % sp.idle_days == 0))
            idle_c.append(hit)
            idle_d.append(np.full(len(hit), d))
    idle_c, idle_d = np.concatenate(idle_c), np.concatenate(idle_d)
    idle_ts = act.days.to_numpy()[idle_d] + np.timedelta64(9, "h")

    out = pd.DataFrame({
        "cust": np.concatenate([who_all, idle_c]),
        "ts": np.concatenate([ev_ts, idle_ts]),
        "session_no": np.concatenate([sess, n_s + np.arange(len(idle_c))]),
        "event": np.concatenate([ev_name, np.full(len(idle_c), sp.idle_event, dtype=object)]),
        "channel": np.concatenate([channel, np.full(len(idle_c), "app", dtype=object)]),
        "text_code": np.concatenate([text_code, np.full(len(idle_c), -1)]),
    }).sort_values(["ts", "cust"], kind="stable").reset_index(drop=True)
    out["customer_id"] = take(people["customer_id"].to_numpy(), out["cust"].to_numpy())
    is_idle = out["session_no"].to_numpy() >= n_s
    out["session_id"] = ids("S", out["session_no"].to_numpy(), 8).where(~is_idle, ids("I", out["session_no"], 8))
    out["text"] = take(vocab or [""], out.pop("text_code").to_numpy())
    out["event"] = out["event"].astype("str")
    out["channel"] = out["channel"].astype("str")
    return out


def _choose(weight: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One column per row, with probability proportional to the row's weights."""
    cum = weight.cumsum(axis=1)
    u = rng.random(len(weight)) * cum[:, -1]
    return np.minimum((u[:, None] > cum).sum(axis=1), weight.shape[1] - 1)


def rm_notes(cfg: Config, streams: Streams, people: pd.DataFrame, intensity: np.ndarray, act: Activity) -> pd.DataFrame:
    """Notes RMs leave after some contacts. Concerns without a rule show up here and in avatar asks."""
    tx, ts_cfg = cfg.taxonomy, cfg.world.text_signals
    rng = streams("rm_notes")
    c = act.contacts[rng.random(len(act.contacts)) < ts_cfg.note_share].reset_index(drop=True)
    who = c["cust"].to_numpy()
    concerns = list(ts_cfg.notes)
    weight = intensity[who][:, [tx.concern_ids.index(x) for x in concerns]]
    signal = (weight.sum(axis=1) > 0) & (rng.random(len(who)) < ts_cfg.note_signal)
    vocab = list(ts_cfg.generic_notes)
    code = rng.integers(0, len(vocab), len(who))
    if signal.any():
        pick = _choose(weight[signal], rng)
        rows = np.flatnonzero(signal)
        for j, x in enumerate(concerns):
            sel = rows[pick == j]
            if len(sel):
                base = len(vocab)
                vocab += ts_cfg.notes[x]
                code[sel] = base + rng.integers(0, len(ts_cfg.notes[x]), len(sel))
    return pd.DataFrame({
        "customer_id": take(people["customer_id"].to_numpy(), who),
        "ts": c["ts"].to_numpy(),
        "rm_id": people["rm_id"].to_numpy()[who],
        "text": take(vocab, code),
    })


def truth_stages(cfg: Config, people: pd.DataFrame, act: Activity) -> pd.DataFrame:
    """Daily true stage and E8 state over the event store's months."""
    w0 = int(np.searchsorted(act.days, act.event_start))
    n, d = len(people), len(act.days) - w0
    return pd.DataFrame({
        "customer_id": take(people["customer_id"].to_numpy(), np.repeat(np.arange(n), d)),
        "date": np.tile(act.days.to_numpy()[w0:], n),
        "stage": take(cfg.taxonomy.stage_ids, act.stage[:, w0:].ravel()),
        "anxious_after_drawdown": act.anxious[:, w0:].ravel(),
    })
