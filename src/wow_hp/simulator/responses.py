"""How customers respond to logged WoW decisions: opens, engagement, bookings and opt-outs (truth side).

- Opens depend on the channel and, for pushes, on how self-directed the customer is.
- Engagement and bookings depend on the true stage that day (world.yaml: response_process), the true fit of
  the product to the customer's concerns (E1, E2) and their type preference (E4).
- E8: product pushes to anxious customers lose engagement, and what they book is redeemed early more often.
- E9: delegators and preservers with an RM book through the RM, days later, carrying the tracking ID.
- E10: each delivered push beyond the free number in a week raises the chance of opting out of pushes.
- E11: consolidation is booked in proportion to held-away wealth, and only with data-sharing consent.
- E7 (maturity timing) acts at the maturity itself, in the portfolio loop.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from wow_hp.config import Config
from wow_hp.decision.logging_policy import week_of

MINUTE = np.timedelta64(1, "m")
DAY = np.timedelta64(1, "D")


@dataclass
class Customers:
    """Per-customer arrays the responses read. Truth lives here; the policy never sees it."""

    self_direction: np.ndarray
    sessions_week: np.ndarray
    has_rm: np.ndarray
    rm_channel: np.ndarray  # E9: books through the RM
    consent: np.ndarray
    fit: np.ndarray  # customers x L2
    preference: np.ndarray  # customers x L2 (E4)


def respond(cfg: Config, d: pd.DataFrame, who: Customers, stage: np.ndarray, anxious: np.ndarray,
            held_share: np.ndarray, l2_ids: list[str], transfer_j: int, opted_out: np.ndarray,
            before: tuple[int, np.ndarray], rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add opened, engaged and opted_out to the month's decisions; return them and the booking requests.

    `stage` and `anxious` are each decision's true stage code and E8 state on its day. `opted_out` is
    updated in place as customers opt out during the month. `before` is (week, pushes delivered in that week
    last month): a week that straddles two months is one week for E10.
    """
    rp, pe = cfg.world.response_process, cfg.world.planted_effects
    k = len(d)
    cust = d["cust"].to_numpy()
    ts = d["ts"].to_numpy()
    action = d["action"].to_numpy(dtype=object)
    channel = d["channel"].to_numpy(dtype=object)
    delivered = d["delivered"].to_numpy(dtype=bool).copy()

    # E10: opt-outs week by week. Pushes to a customer who has already opted out are not delivered.
    week = week_of(ts)
    opted = np.zeros(k, dtype=bool)
    e10 = pe.E10_fatigue

    def p_out(count: np.ndarray) -> np.ndarray:
        extra = np.maximum(count - e10.free_pushes_per_week, 0)
        return np.where(count > 0, np.clip(rp.opt_out_weekly + e10.opt_out_per_extra_push * extra, 0, 1), 0.0)

    for wk in np.unique(week):
        sel = np.flatnonzero((week == wk) & (channel == "push") & delivered)
        blocked = sel[opted_out[cust[sel]]]
        delivered[blocked] = False
        sel = sel[~opted_out[cust[sel]]]
        if not len(sel):
            continue
        counts = np.bincount(cust[sel], minlength=len(opted_out))
        active = np.flatnonzero(counts)
        earlier = before[1][active] if wk == before[0] else np.zeros(len(active), dtype=int)
        # Earlier pushes that week were drawn on last month: draw the rest, given no opt-out so far.
        p0, p1 = p_out(earlier), p_out(earlier + counts[active])
        p = np.divide(p1 - p0, 1 - p0, out=np.ones(len(active)), where=p0 < 1)
        out = active[rng.random(len(active)) < np.clip(p, 0, 1)]
        if len(out):
            last = pd.Series(sel).groupby(cust[sel]).last()
            opted[last.loc[out].to_numpy()] = True
            opted_out[out] = True

    st_engage = np.array([rp.stage_engage[s] for s in cfg.taxonomy.stage_ids])
    st_book = np.array([rp.stage_book[s] for s in cfg.taxonomy.stage_ids])
    a, b = rp.open_push
    p_open = np.select(
        [channel == "push", channel == "in_app", channel == "rm_brief"],
        [a + b * who.self_direction[cust],
         np.where(d["trigger_type"].isna().to_numpy(), 1.0, 1 - np.exp(-who.sessions_week[cust])),
         rp.open_rm_brief * who.has_rm[cust]], 0.0)
    p_engage = np.clip(rp.engage * st_engage[stage], 0, 1)
    idea_push = (action == "show_products") & (channel == "push")
    hit = idea_push & anxious  # E8
    total = np.maximum(p_open * p_engage + pe.E8_anxiety_backfire.idea_push_engagement_uplift, 0)
    p_engage = np.where(hit, np.divide(total, p_open, out=np.zeros(k), where=p_open > 0), p_engage)
    opened = delivered & (rng.random(k) < p_open)
    engaged = opened & (rng.random(k) < np.clip(p_engage, 0, 1))

    # Booking requests. Maturity reminders act at the maturity itself (E7), not here.
    l2 = d["l2"].to_numpy(dtype=object)
    j_of = {x: j for j, x in enumerate(l2_ids)}
    j = np.array([j_of.get(x, -1) if x is not None else -1 for x in l2])
    is_mat = d["mrow"].to_numpy() >= 0
    product = np.isin(action, ["show_products", "rm_handoff"]) & (j >= 0)
    consolidation = product & (j == transfer_j)
    ba, bb = rp.book
    jj = np.maximum(j, 0)
    p_book = np.clip((ba + bb * who.fit[cust, jj]) * who.preference[cust, jj] * st_book[stage], 0, 0.95)
    book = product & ~consolidation & engaged & (rng.random(k) < p_book)
    e11 = pe.E11_held_away
    gate = who.consent[cust] if e11.requires_consent else np.ones(k, dtype=bool)
    p_cons = rp.consolidation_base + e11.consolidation_uplift_per_held_away_share * held_share[cust] * gate
    cons_book = consolidation & delivered & (rng.random(k) < np.clip(p_cons, 0, 1))
    opened |= cons_book
    engaged |= cons_book
    execute = (action == "nudge_to_execute") & ~is_mat & engaged
    exec_book = execute & (rng.random(k) < np.clip(rp.execute * st_book[stage], 0, 1))
    any_book = book | cons_book | exec_book

    # When and where the booking happens (E9).
    rm = who.rm_channel[cust] & who.has_rm[cust]
    lo, hi = pe.E9_rm_channel.rm_booking_lag_days
    a_lo, a_hi = rp.app_booking_days
    lag = np.where(rm, rng.integers(lo, hi + 1, k), rng.integers(a_lo, a_hi + 1, k))
    when = ts + lag * DAY + rng.integers(0, 120, k) * MINUTE
    r = np.flatnonzero(any_book)
    requests = pd.DataFrame({
        "cust": cust[r], "ts": when[r], "l2": np.where(exec_book[r], -1, j[r]), "l3": d["l3"].to_numpy(dtype=object)[r],
        "channel": np.where(rm[r], "rm", "app"), "tracking_id": d["tracking_id"].to_numpy(dtype=object)[r],
        "source": "wow", "anxious_idea": hit[r],
    })
    out = d.assign(delivered=delivered, opened=opened, engaged=engaged, opted_out=opted)
    return out, requests
