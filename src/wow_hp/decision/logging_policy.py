"""logging_v1: the rule-based policy behind the six logged months of WoW decisions.

It sees only what the bank sees: the customer table, the month-end `concerns_rule` snapshot, holdings, app
events, the visible held-away share and market data. It never reads truth; the isolation tests enforce that.

What it does (policies.yaml: logged_policy):
- **Triggers.** Maturities (a reminder before each maturity), money moving (idle cash, visible held-away
  wealth), portfolio health (a concern rule fires), market moving (a market note to customers with market
  positions, more often after a falling month), life and calendar (a new dependant, the fact-find
  anniversary), execution (an order ticket opened but not submitted), and one in-app decision at the first
  session of each week.
- **Rule-based stage.** The latest anchor event within `anchor_days`, otherwise monitor and review. It is
  logged, not used to gate: logging_v1 shows products in every stage, so the stage gate can be evaluated.
- **Default action.** Products from the expert model for the concern behind the trigger, if one passes
  suitability (risk, CKA, ticket size); complex products go to the RM as a hand-off.
- **Exploration.** With probability epsilon the action (and product) is drawn uniformly from every option
  that passes the rules; maturity reminders explore the lead time instead. Propensities are logged.
- **Holdout and caps.** A global holdout of customers gets nothing delivered. Each customer has a
  randomized weekly push cap; pushes beyond it are logged but not delivered.
No cooling-off, no quiet-hour shifting (triggers fire in the day) and no materiality threshold: those are
the step 6 rules (M7) this log lets us evaluate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from wow_hp.config import Config
from wow_hp.contracts.schemas import ACTIONS
from wow_hp.rules.concerns import fired

HOUSE_ORDER = {"OW": 0, "N": 1, "UW": 2}
MINUTE = np.timedelta64(1, "m")
DAY = np.timedelta64(1, "D")
NOT_MARKET = ("deposit", "insurance", "service")
BASE_OPTIONS = ("quiet", "portfolio_update", "planning_help")
CONSOLIDATION_CONCERN = "spread_across_banks"  # the concern the visible held-away share measures


@dataclass
class Arms:
    """Customer-level assignments, drawn once at the start of the logged months."""

    holdout: np.ndarray  # bool per customer
    push_cap: np.ndarray  # weekly push cap per customer


@dataclass
class PolicyInputs:
    customers: pd.DataFrame  # observable customers table, row order = customer number
    concerns_rule: pd.DataFrame  # month-end snapshot, one row per customer, same order
    holdings: pd.DataFrame  # month-end holdings with a `cust` column
    events: pd.DataFrame  # app events with `cust`, ts sorted, up to the end of the month being decided
    held_away_share: np.ndarray  # visible held-away share (NaN without consent)
    new_dependant: np.ndarray  # profile flag at this month end
    new_dependant_before: np.ndarray  # profile flag a month earlier
    opted_out: np.ndarray  # customers who opted out of pushes
    equity_return: float  # last month's equity return (market data)
    pushes_this_week: np.ndarray  # pushes delivered last month in the week this month starts in (for the cap)


WEEK_ORIGIN = np.datetime64("1970-01-05")  # a Monday: weeks run Monday to Sunday


def week_of(ts: np.ndarray) -> np.ndarray:
    return ((np.asarray(ts, dtype="datetime64[ns]") - WEEK_ORIGIN) // np.timedelta64(7, "D")).astype(int)


class Shelf:
    """The observable product tables the policy picks from."""

    def __init__(self, cfg: Config, l2: pd.DataFrame, l3: pd.DataFrame) -> None:
        self.l2 = l2.reset_index(drop=True)
        self.l3 = l3.reset_index(drop=True)
        self.l2_ids = self.l2["l2"].tolist()
        self.risk = self.l2["risk"].to_numpy()
        self.complex = self.l2["complex"].to_numpy(dtype=bool)
        self.house = self.l2["house_view"].map(HOUSE_ORDER).to_numpy()
        standing = self.l3["launch_date"].isna()
        self.standing_l3 = {}
        self.cheapest = np.zeros(len(self.l2))
        for j, x in enumerate(self.l2_ids):
            s = self.l3[standing & (self.l3["l2"] == x)].sort_values(["house_preferred", "min_ticket"],
                                                                        ascending=[False, True])
            self.standing_l3[x] = s["l3"].tolist()
            self.cheapest[j] = s["min_ticket"].min()
        notes = self.l3[~standing].sort_values("launch_date")
        self.notes = {x: (g["launch_date"].to_numpy(dtype="datetime64[ns]"), g["l3"].to_numpy(dtype=object))
                      for x, g in notes.groupby("l2")}
        self.moves_with_markets = ~self.l2["type"].isin(NOT_MARKET).to_numpy()
        # Expert model: concern -> L2 products in house-view order.
        self.expert = {c.id: sorted([j for j, x in enumerate(cfg.products.l2) if c.id in x.expert],
                                    key=lambda j: self.house[j]) for c in cfg.taxonomy.concerns}

    def l3_for(self, j: np.ndarray, ts: np.ndarray) -> np.ndarray:
        """The SKU to show: the latest launched note for note products, else the house-preferred SKU."""
        out = np.array([self.standing_l3[self.l2_ids[k]][0] for k in j], dtype=object)
        for x, (launch, l3) in self.notes.items():
            sel = np.flatnonzero(np.array(self.l2_ids, dtype=object)[j] == x)
            if len(sel):
                k = np.searchsorted(launch, ts[sel], side="right") - 1
                out[sel] = np.where(k >= 0, l3[np.maximum(k, 0)], out[sel])
        return out


def assign_arms(cfg: Config, n: int, rng: np.random.Generator) -> Arms:
    lp = cfg.policies.logged_policy
    return Arms(holdout=rng.random(n) < cfg.policies.logging.global_holdout,
                push_cap=rng.choice(lp.push_cap_arms, size=n))


def maturity_leads(cfg: Config, k: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Lead days for k maturity reminders, whether each was explored, and its propensity."""
    eps = cfg.policies.logging.exploration_epsilon
    md = cfg.policies.logged_policy.maturity_lead_days
    lo, hi = md.explore
    explored = rng.random(k) < eps
    lead = np.where(explored, rng.integers(lo, hi + 1, k), md.default)
    n_opt = hi - lo + 1
    in_range = (lead >= lo) & (lead <= hi)
    prop = np.where(lead == md.default, 1 - eps, 0.0) + np.where(in_range, eps / n_opt, 0.0)
    return lead, explored, prop


def _random_times(rng: np.random.Generator, k: int, start: pd.Timestamp, days: int) -> np.ndarray:
    return (np.datetime64(start) + rng.integers(0, days, k) * DAY
            + rng.integers(8 * 60, 22 * 60, k) * MINUTE).astype("datetime64[ns]")


def _poisson_triggers(rng: np.random.Generator, rate: np.ndarray, start: pd.Timestamp, days: int,
                      ) -> tuple[np.ndarray, np.ndarray]:
    counts = rng.poisson(rate * days / 7)
    who = np.repeat(np.arange(len(rate)), counts)
    return who, _random_times(rng, len(who), start, days)


def decide(cfg: Config, shelf: Shelf, inp: PolicyInputs, arms: Arms, maturity: pd.DataFrame,
           start: pd.Timestamp, end: pd.Timestamp, rng: np.random.Generator) -> pd.DataFrame:
    """All logged decisions with timestamps in [start, end]. `maturity`: reminders due in the month."""
    lp, po = cfg.policies.logged_policy, cfg.policies
    eps = po.logging.exploration_epsilon
    n = len(inp.customers)
    days = (end - start).days + 1
    cr = inp.concerns_rule
    fire = fired(cfg, cr)
    rows: list[pd.DataFrame] = []

    def add(who: np.ndarray, ts: np.ndarray, trigger: str | None, concern: object, kind: str) -> None:
        if len(who):
            rows.append(pd.DataFrame({"cust": who, "ts": ts, "trigger_type": trigger,
                                      "concern": np.broadcast_to(np.asarray(concern, dtype=object), len(who)),
                                      "kind": kind, "mrow": -1}))

    # Market moving: a note to customers with market positions, more often after a falling month.
    held_market = np.zeros(n, dtype=bool)
    h = inp.holdings
    j_of = {x: j for j, x in enumerate(shelf.l2_ids)}
    mk = h[shelf.moves_with_markets[h["l2"].map(j_of).to_numpy()]]
    held_market[mk["cust"].to_numpy()] = True
    falling = inp.equity_return < -lp.market_move
    rate = lp.falling_market_pushes_per_week if falling else lp.pushes_per_week.get("market_moving", 0.0)
    add(*_poisson_triggers(rng, np.where(held_market, rate, 0.0), start, days), "market_moving", None, "note")

    # Portfolio health: each firing concern rule, other than the money-moving ones.
    money = ("idle_cash", "maturity_coming")
    for c in fire.columns:
        if c in money:
            continue
        live = fire[c].to_numpy()
        add(*_poisson_triggers(rng, np.where(live, lp.pushes_per_week.get("portfolio_health", 0.0), 0.0),
                               start, days), "portfolio_health", c, "concern")

    # Money moving: idle cash, and visible held-away wealth (consolidation).
    mm = lp.pushes_per_week.get("money_moving", 0.0)
    if "idle_cash" in fire:
        add(*_poisson_triggers(rng, np.where(fire["idle_cash"].to_numpy(), mm, 0.0), start, days),
            "money_moving", "idle_cash", "concern")
    away = np.nan_to_num(inp.held_away_share, nan=0.0) > lp.held_away_show
    add(*_poisson_triggers(rng, np.where(away, mm, 0.0), start, days), "money_moving", CONSOLIDATION_CONCERN,
        "consolidation")

    # Life and calendar: a new dependant on file, and the fact-find anniversary.
    new_dep = np.flatnonzero(inp.new_dependant & ~inp.new_dependant_before)
    add(new_dep, _random_times(rng, len(new_dep), start, days), "life_and_calendar", None, "life")
    ff = pd.to_datetime(inp.customers["fact_find_date"])
    anniv = np.flatnonzero(ff.notna().to_numpy() & (ff.dt.month == start.month).to_numpy()
                           & (ff.dt.year < start.year).to_numpy())
    if len(anniv):
        day = np.minimum(ff.dt.day.to_numpy()[anniv], days) - 1
        ts = (np.datetime64(start) + day * DAY + rng.integers(8 * 60, 22 * 60, len(anniv)) * MINUTE)
        add(anniv, ts.astype("datetime64[ns]"), "life_and_calendar", None, "life")

    # Execution: an order ticket opened in a session that ended without a submitted order.
    ev = inp.events[(inp.events["ts"] >= start) & (inp.events["ts"] <= end + pd.Timedelta(days=1))]
    by_session = ev.assign(opened=ev["event"] == "open_order_ticket", submitted=ev["event"] == "submit_order").groupby(
        "session_id", sort=False).agg(cust=("cust", "first"), ts=("ts", "max"), first_ts=("ts", "min"),
                                       opened=("opened", "max"), submitted=("submitted", "max"))
    ex = by_session[by_session["opened"] & ~by_session["submitted"]]
    ex_ts = (ex["ts"] + pd.Timedelta(days=1)).dt.normalize() + pd.Timedelta(hours=10)
    keep = (ex_ts >= start) & (ex_ts <= end + pd.Timedelta(hours=23))
    ex = ex[keep.to_numpy()].drop_duplicates("cust")
    add(ex["cust"].to_numpy(), ex_ts[keep].loc[ex.index].to_numpy(dtype="datetime64[ns]"), "execution", None, "execute")

    # In-app: the first session of each week (the events reach back far enough to see a week's earlier days).
    if lp.in_app_per_week:
        sess = by_session[by_session["first_ts"] <= end].copy()
        sess["ts"] = sess["first_ts"]
        sess["week"] = week_of(sess["ts"].to_numpy())
        sess = sess.sort_values("ts").groupby(["cust", "week"]).head(lp.in_app_per_week)
        sess = sess[sess["ts"] >= start]
        add(sess["cust"].to_numpy(), sess["ts"].to_numpy(dtype="datetime64[ns]"), None, None, "in_app")

    if len(maturity):
        m = maturity
        rows.append(pd.DataFrame({"cust": m["cust"].to_numpy(), "ts": m["ts"].to_numpy(),
                                  "trigger_type": "money_moving", "concern": "maturity_coming", "kind": "maturity",
                                  "mrow": np.arange(len(m))}))
    if not rows:
        return pd.DataFrame()
    d = pd.concat(rows, ignore_index=True).sort_values(["ts", "cust"], kind="stable").reset_index(drop=True)
    d["ts"] = d["ts"].astype("datetime64[ns]")
    return _choose(cfg, shelf, inp, arms, d, maturity, fire, eps, start, rng)


def _passes(cfg: Config, shelf: Shelf, inp: PolicyInputs) -> np.ndarray:
    """customers x L2: the product passes suitability, CKA (or an RM hand-off) and ticket size."""
    su = cfg.policies.suitability
    c, cr = inp.customers, inp.concerns_rule
    profile = c["risk_profile"].to_numpy()
    cka = c["cka_passed"].to_numpy(dtype=bool)
    has_rm = c["rm_id"].notna().to_numpy()
    cash = cr["aum"].to_numpy() * cr["cash_share"].to_numpy()
    ok = shelf.risk[None, :] <= profile[:, None] + su.max_risk_above_profile
    if su.complex_requires_cka:
        ok &= ~shelf.complex[None, :] | (cka & has_rm)[:, None]
    if cfg.policies.ticket_size.use_investable_cash:
        ok &= shelf.cheapest[None, :] <= cash[:, None]
    return ok


def _choose(cfg: Config, shelf: Shelf, inp: PolicyInputs, arms: Arms, d: pd.DataFrame, maturity: pd.DataFrame,
            fire: pd.DataFrame, eps: float, start: pd.Timestamp, rng: np.random.Generator) -> pd.DataFrame:
    lp, po = cfg.policies.logged_policy, cfg.policies
    who = d["cust"].to_numpy()
    k = len(d)
    ok = _passes(cfg, shelf, inp)[who]
    j_of = {x: j for j, x in enumerate(shelf.l2_ids)}

    # Default product: the expert model's first passing product for the concern behind the decision.
    concern = d["concern"].to_numpy(dtype=object).copy()
    kind = d["kind"].to_numpy(dtype=object)
    in_app = kind == "in_app"
    if in_app.any():  # in-app: the first firing concern (taxonomy order) with a passing product
        f = fire.to_numpy()[who[in_app]]
        pick = np.full(in_app.sum(), None, dtype=object)
        for ci, c in enumerate(fire.columns):
            if c == "maturity_coming":
                continue
            js = shelf.expert.get(c, [])
            has = f[:, ci] & ok[in_app][:, js].any(axis=1) if js else np.zeros(len(pick), dtype=bool)
            pick = np.where(pd.isna(pick) & has, c, pick)
        concern[in_app] = pick
    default_l2 = np.full(k, -1)
    for c, js in shelf.expert.items():
        sel = np.flatnonzero(concern == c)
        for j in reversed(js):  # the earliest in house-view order wins
            passing = sel[ok[sel, j]]
            default_l2[passing] = j
    consol = kind == "consolidation"
    default_l2[consol] = shelf.expert.get(CONSOLIDATION_CONCERN, [-1])[0]

    default_action = np.full(k, "portfolio_update", dtype=object)
    default_action[np.isin(kind, ["concern", "in_app", "consolidation"]) & (default_l2 >= 0)] = "show_products"
    default_action[kind == "life"] = "planning_help"
    default_action[kind == "execute"] = "nudge_to_execute"
    is_mat = kind == "maturity"
    default_action[is_mat] = "nudge_to_execute"

    # Options for exploration: the base actions, a nudge where there is something to execute, and every
    # passing product. Maturity reminders explore their lead time instead (set in `maturity_leads`).
    nudge = np.isin(kind, ["execute"])
    n_prod = ok.sum(axis=1)
    n_opt = len(BASE_OPTIONS) + nudge + n_prod
    explored = (rng.random(k) < eps) & ~is_mat
    draw = (rng.random(k) * n_opt).astype(int)
    action = default_action.copy()
    l2 = default_l2.copy()
    base_pick = explored & (draw < len(BASE_OPTIONS))
    action[base_pick] = np.array(BASE_OPTIONS, dtype=object)[draw[base_pick]]
    l2[base_pick] = -1
    nudge_pick = explored & nudge & (draw == len(BASE_OPTIONS))
    action[nudge_pick] = "nudge_to_execute"
    l2[nudge_pick] = -1
    prod_pick = explored & ~base_pick & ~nudge_pick
    if prod_pick.any():
        r = draw[prod_pick] - len(BASE_OPTIONS) - nudge[prod_pick]
        cum = np.cumsum(ok[prod_pick], axis=1)
        l2[prod_pick] = np.argmax(cum > r[:, None], axis=1)
        action[prod_pick] = "show_products"
    show = (action == "show_products") & (l2 >= 0)
    rm_handoff = show & shelf.complex[np.maximum(l2, 0)]
    action[rm_handoff] = "rm_handoff"

    # Propensity of the logged option under logging_v1.
    same = (action == default_action) & (l2 == default_l2)
    same |= (action == "rm_handoff") & (default_action == "show_products") & (l2 == default_l2)
    prop = np.where(same, 1 - eps, 0.0) + eps / n_opt
    ts = d["ts"].to_numpy()
    mrow = d["mrow"].to_numpy()[is_mat]
    if is_mat.any():
        m = maturity.iloc[mrow]
        prop[is_mat] = m["propensity"].to_numpy()
        explored[is_mat] = m["explored"].to_numpy(dtype=bool)
        l2[is_mat] = m["l2"].map(j_of).to_numpy()
        lead = m["lead_days"].to_numpy()
    l3 = np.full(k, None, dtype=object)
    has_l2 = (l2 >= 0) & ~is_mat
    l3[has_l2] = shelf.l3_for(l2[has_l2], ts[has_l2])
    if is_mat.any():  # the maturing SKU, or the latest launch for a note
        same_sku = m["l3"].to_numpy(dtype=object)
        latest = shelf.l3_for(l2[is_mat], ts[is_mat])
        is_note = np.isin(np.array(shelf.l2_ids, dtype=object)[l2[is_mat]], list(shelf.notes))
        l3[is_mat] = np.where(is_note, latest, same_sku)

    # Channel, holdout and the randomized weekly push cap.
    trigger = d["trigger_type"].to_numpy(dtype=object)
    channel = np.where(in_app, "in_app", np.where(inp.opted_out[who], "in_app", "push")).astype(object)
    channel[action == "rm_handoff"] = "rm_brief"
    holdout = arms.holdout[who]
    delivered = ~holdout & (action != "quiet")
    push = channel == "push"
    week = week_of(ts)
    frame = pd.DataFrame({"cust": who, "week": week, "push": push & delivered})
    rank = frame[frame["push"]].groupby(["cust", "week"]).cumcount() + 1
    first = int(week_of(np.array([np.datetime64(start)]))[0])
    before = np.where(week == first, inp.pushes_this_week[who], 0)  # a week can start in the previous month
    over = np.zeros(k, dtype=bool)
    over[rank.index] = rank.to_numpy() + before[rank.index] > arms.push_cap[who[rank.index]]
    delivered &= ~over

    window = np.array([po.windows_days.get(t, lp.in_app_window_days) if t else lp.in_app_window_days
                       for t in trigger])
    out = pd.DataFrame({
        "cust": who, "ts": ts, "policy": [f"{lp.name}:cap{c}" for c in arms.push_cap[who]],
        "trigger_type": trigger, "action": action, "channel": channel,
        "l2": np.where(l2 >= 0, np.array(shelf.l2_ids, dtype=object)[np.maximum(l2, 0)], None),
        "l3": l3, "explored": explored, "propensity": prop, "holdout": holdout, "delivered": delivered,
        "window_days": window, "lead_days": np.nan, "mrow": -1,
    })
    if is_mat.any():
        out.loc[is_mat, "lead_days"] = lead
        out.loc[is_mat, "mrow"] = mrow
    out["stage"] = rule_stage(cfg, inp.events, who, ts)
    assert set(out["action"]) <= set(ACTIONS)
    return out


def rule_stage(cfg: Config, events: pd.DataFrame, who: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """Rule-based stage: the latest anchor event within anchor_days before ts, else the hub stage."""
    anchors = {e.id: e.anchor for e in cfg.taxonomy.events if e.anchor}
    hub = next(s.id for s in cfg.taxonomy.stages if s.hub)
    a = events[events["event"].isin(list(anchors))][["cust", "ts", "event"]].sort_values("ts")
    q = pd.DataFrame({"cust": who, "ts": ts, "i": np.arange(len(who))}).sort_values("ts")
    if not len(a):
        return np.full(len(who), hub, dtype=object)
    m = pd.merge_asof(q, a.rename(columns={"ts": "anchor_ts"}), left_on="ts", right_on="anchor_ts", by="cust",
                      direction="backward", allow_exact_matches=False,
                      tolerance=pd.Timedelta(days=cfg.policies.logged_policy.anchor_days))
    stage = m["event"].map(anchors).fillna(hub).to_numpy(dtype=object)
    out = np.empty(len(who), dtype=object)
    out[m["i"].to_numpy()] = stage
    return out
