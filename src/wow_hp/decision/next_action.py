"""Step 6, Next best action: what WoW does and says for every customer, decided at the start of the day after
the last month end (policy `wow_v1`).

1. **Live triggers** from observable tables at that moment, most urgent first: an order ticket opened and not
   submitted (execution); a maturity within `maturity_lookahead_days`, idle cash, held-away wealth (money
   moving); a new dependant or the fact-find anniversary (life and calendar); a concern rule that fired at
   the last month end and not the one before (portfolio health). Market moving needs market data, which is not among the contracts, so it is not live
   here. A money-moving trigger is material when the money at stake, as a share of the portfolio, reaches
   the customer's `materiality_threshold` (by AI-based segment); the others are material when live.
2. **Stage gate** (`rules/stage_gate.py`) on the AI-based stage now (step 5); the rule-based stage's action
   sits alongside. Products come from step 4's picks; a complex product that step 3 matched in its top
   `interest.top_n` but step 4 routed (no CKA on file) goes to the customer's RM instead (`rm_handoff`).
3. **Guardrails** (`rules/guardrails.py`): cooling-off, consent, opt-outs, holdout.
4. **Push or not.** A material trigger makes a push a candidate; it goes out when the rules allow it (weekly
   limit, opt-out, quiet hours) and the T-learner's uplift is positive; otherwise the message waits in the
   app. Maturity reminders due later than the best lead band are scheduled for the middle of it.
5. **Exploration.** Where a push is allowed, `exploration_epsilon` of decisions pick push or in-app at
   random; the propensity of what was chosen is logged.
6. **Wording and checks** (`decision/wording.py`), **simulated delays** (`decision/latency.py`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from wow_hp.config import Config
from wow_hp.decision.latency import simulated_delays
from wow_hp.decision.wording import Shelf, check_messages, compose, day_text, money, pct, then_text
from wow_hp.features import tables as T
from wow_hp.features.decisions import customer_inputs, design_matrix, week_number
from wow_hp.models.common import seed_for
from wow_hp.models.uplift import Uplift
from wow_hp.rules.concerns import fired
from wow_hp.rules.guardrails import after_cooling_off, consent_ok, cooled_off
from wow_hp.rules.push_limits import after_quiet_hours, under_weekly_limit
from wow_hp.rules.stage_gate import gated_action

POLICY = "wow_v1"
TABLES = ("customers", "profile_features", "app_events", "decisions", "outcomes", "holdings", "concerns_rule",
          "products_l2", "products_l3")
MODEL_OUTPUTS = ("segments", "concern_scores", "goal_scores", "fit", "stages")
HEALTH = ("concentration", "risk_above_profile", "income_shortfall", "protection_short", "legacy_unplanned")
PRIORITY = ("execution", "maturity", "idle_cash", "consolidation", "new_dependant", "fact_find", *HEALTH)
TRIGGER_TYPE = {"execution": "execution", "maturity": "money_moving", "idle_cash": "money_moving",
                "consolidation": "money_moving", "new_dependant": "life_and_calendar",
                "fact_find": "life_and_calendar", **dict.fromkeys(HEALTH, "portfolio_health")}
CONCERNS_TOP = 3
CONCERN_MIN = 0.5  # AI-based concern scores at or above this go into the context
SCHEDULE_HOUR = 10


@dataclass
class Band:
    lo: int
    hi: int

    @property
    def mid(self) -> int:
        return round((self.lo + self.hi) / 2)


def decision_day(as_of: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(as_of).normalize() + pd.Timedelta(days=1)


# ------------------------------------------------------------------------------------------------ live triggers


def live_triggers(cfg: Config, t: T.Tables, ids: pd.Index, as_of: pd.Timestamp, segment: np.ndarray) -> pd.DataFrame:
    """The most urgent live trigger per customer at the start of the decision day (one row per customer)."""
    day = decision_day(as_of)
    po = cfg.policies
    thr = np.array([po.pushes.materiality_threshold[s] for s in segment])
    l3_name = t["products_l3"].set_index("l3")["name"].astype(str)
    found: list[pd.DataFrame] = []

    def add(rows: np.ndarray, what: str, facts: list[dict], share: np.ndarray | None = None,
            lead: np.ndarray | None = None, l2: np.ndarray | None = None, l3: np.ndarray | None = None) -> None:
        if not len(rows):
            return
        material = np.ones(len(rows), dtype=bool) if share is None else share >= thr[rows]
        found.append(pd.DataFrame({
            "row": rows, "what": what, "facts": facts, "material": material,
            "share": np.full(len(rows), np.nan) if share is None else share,
            "lead_days": np.full(len(rows), np.nan) if lead is None else lead,
            "trigger_l2": np.full(len(rows), None, dtype=object) if l2 is None else l2,
            "trigger_l3": np.full(len(rows), None, dtype=object) if l3 is None else l3}))

    # execution: an order ticket opened in a session without a submitted order, and no order since
    ev = t["app_events"]
    ev = ev[ev["ts"] >= day - pd.Timedelta(days=po.windows_days["execution"])]
    s = ev.assign(opened=ev["event"] == "open_order_ticket", submitted=ev["event"] == "submit_order").groupby(
        "session_id", sort=False).agg(customer_id=("customer_id", "first"), ts=("ts", "max"),
                                       opened=("opened", "max"), submitted=("submitted", "max"))
    last_submit = s[s["submitted"]].groupby("customer_id")["ts"].max()
    ab = s[s["opened"] & ~s["submitted"]]
    ab = ab[~(ab["ts"] < ab["customer_id"].map(last_submit))].sort_values("ts").drop_duplicates("customer_id", keep="last")
    add(ids.get_indexer(ab["customer_id"]), "execution", [{"ticket_date": day_text(x)} for x in ab["ts"]])

    # maturity: the earliest holding maturing within the lookahead; material by its share of the portfolio
    h = t["holdings"][t["holdings"]["as_of"] == as_of]
    total = h.groupby("customer_id")["value_sgd"].sum()
    lookahead = day + pd.Timedelta(days=cfg.models.action.maturity_lookahead_days)
    m = h[(h["maturity_date"] >= day) & (h["maturity_date"] <= lookahead)].sort_values(["maturity_date", "l3"])
    m = m.drop_duplicates("customer_id")
    lead = ((m["maturity_date"] - day).dt.days).to_numpy()
    add(ids.get_indexer(m["customer_id"]), "maturity",
        [{"maturing_product": l3_name.get(a, str(a)), "maturity_amount": money(v), "maturity_date": day_text(d),
          "maturity_days": str(k)} for a, v, d, k in zip(m["l3"], m["value_sgd"], m["maturity_date"], lead, strict=True)],
        share=(m["value_sgd"] / m["customer_id"].map(total)).to_numpy(), lead=lead.astype(float),
        l2=m["l2"].astype(str).to_numpy(dtype=object), l3=m["l3"].astype(str).to_numpy(dtype=object))

    # idle cash and the other concern rules, on the month-end snapshots
    ends = T.month_ends(t)
    cr = T.at(t["concerns_rule"], as_of, ids)
    fire = fired(cfg, cr.reset_index())
    fire.index = ids
    cr_before = T.at(t["concerns_rule"], ends[-2], ids) if len(ends) > 1 else cr.iloc[:0].reindex(ids)
    fire_before = fired(cfg, cr_before.reset_index())
    fire_before.index = ids
    if "idle_cash" in fire:
        r = np.flatnonzero(fire["idle_cash"].to_numpy())
        gap = (cr["cash_share"] - cr["planned_cash_share"]).to_numpy()[r]
        add(r, "idle_cash", [{"cash_share": pct(a), "planned_cash_share": pct(b), "idle_amount": money(g * u)}
                             for a, b, g, u in zip(cr["cash_share"].to_numpy()[r], cr["planned_cash_share"].to_numpy()[r],
                                                   gap, cr["aum"].to_numpy()[r], strict=True)], share=gap)

    # held-away wealth the customer shared (consent), above the share the logged policy acted on
    pf_now = T.at(t["profile_features"], as_of, ids)
    away = pf_now["held_away_share"].to_numpy(dtype=float)
    r = np.flatnonzero(np.nan_to_num(away, nan=0.0) > po.logged_policy.held_away_show)
    add(r, "consolidation", [{"held_away_share": pct(a)} for a in away[r]], share=away[r])

    # life and calendar
    before = T.at(t["profile_features"], ends[-2], ids) if len(ends) > 1 else pf_now.iloc[:0].reindex(ids)
    dep_now = pf_now["new_dependant"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    dep_before = before["new_dependant"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    r = np.flatnonzero(dep_now & ~dep_before)
    add(r, "new_dependant", [{} for _ in r])
    cust = t["customers"].set_index("customer_id").reindex(ids)
    ff = pd.to_datetime(cust["fact_find_date"])
    r = np.flatnonzero((ff.dt.month == day.month).to_numpy() & (ff.dt.year < day.year).to_numpy())
    add(r, "fact_find", [{"fact_find_date": day_text(x)} for x in ff.iloc[r]])

    for c in HEALTH:
        if c not in fire:
            continue
        r = np.flatnonzero(fire[c].to_numpy() & ~fire_before[c].to_numpy())  # newly fired
        x = cr.iloc[r]
        facts = {
            "concentration": lambda x: [{"max_exposure_share": pct(v)} for v in x["max_exposure_share"]],
            "risk_above_profile": lambda x: [{"portfolio_risk": f"{a:.1f}", "risk_profile": f"{b:.0f}"}
                                             for a, b in zip(x["portfolio_risk"], x["risk_profile"], strict=True)],
            "income_shortfall": lambda x: [{"portfolio_yield": pct(a), "income_need": pct(b)}
                                           for a, b in zip(x["portfolio_yield"], x["stated_income_need"], strict=True)],
            "protection_short": lambda x: [{"sum_assured": money(v)} for v in x["sum_assured"]],
            "legacy_unplanned": lambda x: [{} for _ in range(len(x))],
        }[c](x)
        add(r, c, facts)

    names = {c.id: c.name for c in cfg.taxonomy.concerns} | {
        "execution": "Order not submitted", "maturity": "Maturity coming", "consolidation": "Wealth at other banks",
        "new_dependant": "New dependant", "fact_find": "Fact-find anniversary"}
    out = pd.DataFrame({"row": np.arange(len(ids))})
    if found:
        f = pd.concat(found, ignore_index=True)
        f["priority"] = f["what"].map({w: i for i, w in enumerate(PRIORITY)})
        f = f.sort_values(["row", "priority"], kind="stable").drop_duplicates("row")
        out = out.merge(f, on="row", how="left")
    else:
        out = out.assign(what=None, facts=None, material=False, share=np.nan, lead_days=np.nan, trigger_l2=None,
                         trigger_l3=None)
    out["material"] = out["material"].astype("boolean").fillna(False).astype(bool)
    out["trigger_type"] = out["what"].map(TRIGGER_TYPE)
    out["name"] = out["what"].map(names)
    out.index = ids
    return out.drop(columns=["row", "priority"], errors="ignore")


# ------------------------------------------------------------------------------------------------- the decision


def _picks(fit: pd.DataFrame, ids: pd.Index) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(picks in order, the best-matched routed product) per customer from step 4."""
    picks = fit[fit["outcome"] == "pick"].sort_values(["customer_id", "pick"])
    routed = fit[fit["outcome"] == "route"].sort_values(["customer_id", "step3_rank"])
    return picks, routed.drop_duplicates("customer_id").set_index("customer_id").reindex(ids)


def _top_concerns(cfg: Config, cs: pd.DataFrame, ids: pd.Index) -> dict[str, list[dict]]:
    names = {c.id: c.name for c in cfg.taxonomy.concerns}
    top = cs[cs["score"] >= CONCERN_MIN].sort_values(["customer_id", "score"], ascending=[True, False])
    top = top.groupby("customer_id").head(CONCERNS_TOP)
    out: dict[str, list[dict]] = {c: [] for c in ids}
    for c, k, s, r in zip(top["customer_id"], top["concern"], top["score"], top["rule"], strict=True):
        out[c].append({"concern": k, "name": names[k], "score": round(float(s), 3),
                       "rule": None if pd.isna(r) else bool(r)})
    return out


def _top_goal(cfg: Config, gs: pd.DataFrame, ids: pd.Index) -> pd.Series:
    names = {g.id: g.name for g in cfg.taxonomy.goals}
    g = gs.assign(order=np.where(gs["stated"] & (gs["priority"] == 1), 2.0, gs["score"].astype(float)))
    g = g.sort_values(["customer_id", "order"], ascending=[True, False]).drop_duplicates("customer_id")
    return g.set_index("customer_id")["goal"].map(names).reindex(ids)


def holdout_customers(cfg: Config, decisions: pd.DataFrame, ids: pd.Index) -> np.ndarray:
    """The logged global holdout; customers with no logged decision get a seeded draw at the same share."""
    logged = decisions.groupby("customer_id")["holdout"].first().reindex(ids)
    rng = np.random.default_rng(seed_for(cfg, "action.holdout"))
    draw = rng.random(len(ids)) < cfg.policies.logging.global_holdout
    return np.where(logged.isna().to_numpy(), draw, logged.fillna(False).to_numpy(dtype=bool))


def next_actions(cfg: Config, t: T.Tables, out: T.Tables, anxiety_now: np.ndarray, uplift: Uplift,
                 band: Band, as_of: pd.Timestamp) -> pd.DataFrame:
    """One next best action per customer, with wording, checks and simulated delays."""
    ac, po = cfg.models.action, cfg.policies
    ids = T.customer_ids(t)
    day = decision_day(as_of)
    stage_name = {s.id: s.name for s in cfg.taxonomy.stages}
    st = out["stages"].set_index("customer_id").reindex(ids)
    segment = out["segments"].set_index("customer_id")["ai_segment"].reindex(ids).to_numpy(dtype=object)
    cust = t["customers"].set_index("customer_id").reindex(ids)
    l2 = t["products_l2"].set_index("l2")
    shelf = Shelf.from_tables(t["products_l3"])
    trig = live_triggers(cfg, t, ids, as_of, segment)

    # opted out, pushes already delivered this week, holdout: from the logs
    o = t["outcomes"]
    opted_out = o.groupby("customer_id")["opted_out"].any().reindex(ids).fillna(False).to_numpy(dtype=bool)
    d = t["decisions"]
    this_week = d[(week_number(d["ts"]) == week_number(pd.Series([day]))[0]) & (d["channel"] == "push")
                  & d["delivered"] & (d["ts"] < day)]
    pushes_week = this_week.groupby("customer_id").size().reindex(ids).fillna(0).to_numpy(dtype=np.int64)
    holdout = holdout_customers(cfg, d, ids)

    # stage gate, rule-based and AI-based side by side
    material = trig["material"].to_numpy(dtype=bool)
    stage = st["stage"].to_numpy(dtype=object)
    rule_stage = st["rule_stage"].to_numpy(dtype=object)
    action = gated_action(cfg, stage, material)
    rule_action = gated_action(cfg, rule_stage, material)

    # products: step 4 picks; a routed complex product among step 3's top matches goes to the RM
    picks, routed = _picks(out["fit"], ids)
    by_cust = {c: g for c, g in picks.groupby("customer_id", sort=False)}
    what = trig["what"].to_numpy(dtype=object)
    own_money = np.isin(what, ["execution", "maturity"])
    top_match = (routed["step3_rank"] <= cfg.models.interest.top_n).fillna(False).to_numpy(dtype=bool)
    to_rm = ((action == "show_products") | ((action == "nudge_to_execute") & ~own_money)) & top_match \
        & routed["l3"].notna().to_numpy() & cust["rm_id"].notna().to_numpy()
    action = np.where(to_rm, "rm_handoff", action).astype(object)
    consent = cust["consent_data_sharing"].to_numpy(dtype=bool)

    products: list[list[dict]] = []
    for i, c in enumerate(ids):
        a = action[i]
        if a == "rm_handoff":
            rr = routed.loc[c]
            chosen = [(str(rr["l3"]), str(rr["l2"]), str(rr["reason"]))]
        else:
            g = by_cust.get(c)
            rows = [] if g is None else list(zip(g["l3"].astype(str), g["l2"].astype(str), g["reason"].astype(str),
                                                 strict=True))
            rows = [r for r in rows if consent_ok(cfg, np.array([r[1]]), np.array([consent[i]]))[0]]
            k = {"show_products": 3, "planning_help": 1, "nudge_to_execute": 0 if what[i] == "execution" else 1}.get(a, 0)
            chosen = rows[:k]
        products.append([{"l3": a3, "name": shelf.l3_name[a3], "l2": b2, "reason": r} for a3, b2, r in chosen])
    names_products = np.array([bool(p) for p in products])
    anxiety = np.asarray(anxiety_now, dtype=float)
    cooled = cooled_off(cfg, anxiety, names_products)
    action = after_cooling_off(action, cooled)
    products = [[] if cooled[i] else p for i, p in enumerate(products)]
    # a product action with no product left (nothing passed the rules, or cooled off) explains instead
    left = np.array([bool(p) for p in products])
    action[~left & ((action == "show_products") | ((action == "nudge_to_execute") & ~own_money))] = "portfolio_update"

    # push candidates and the uplift of pushing
    lead = trig["lead_days"].to_numpy(dtype=float)
    maturity = what == "maturity"
    late = maturity & (lead > band.hi) & (action == "nudge_to_execute")  # a reminder due later is scheduled
    lead_at_send = np.where(late, band.mid, lead)
    candidate = material & ~np.isin(action, ["quiet", "rm_handoff"])
    allowed = candidate & ~opted_out & under_weekly_limit(cfg, pushes_week)
    l2_for = np.array([trig["trigger_l2"].iloc[i] if (maturity[i] and action[i] == "nudge_to_execute")
                       else (products[i][0]["l2"] if products[i] else None) for i in range(len(ids))], dtype=object)
    known = pd.Series(l2_for).where(pd.Series(l2_for).notna(), None)
    frame = pd.DataFrame({
        "action": action, "trigger_type": trig["trigger_type"].fillna("in_app").to_numpy(dtype=object),
        "product_type": known.map(l2["type"]).fillna("none").to_numpy(dtype=object),
        "complex": known.map(l2["complex"]).astype("boolean").fillna(False).to_numpy(dtype=bool),
        "house_view_uw": (known.map(l2["house_view"]) == "UW").to_numpy(),
        "lead_days": np.where(maturity & (action == "nudge_to_execute"), lead_at_send, np.nan),
        "pushes_before_in_week": pushes_week, "rule_stage": rule_stage, "anxiety": anxiety,
        **{f"p_{s}": st[f"p_{s}"].to_numpy() for s in cfg.taxonomy.stage_ids},
    })
    frame = pd.concat([frame, customer_inputs(t, ids, pd.Series(np.full(len(ids), day)))], axis=1)
    up = np.full(len(ids), np.nan)
    if allowed.any():
        up[allowed] = uplift.uplift(design_matrix(cfg, frame[allowed]))
    greedy = allowed & (up > 0)

    rng = np.random.default_rng(seed_for(cfg, "action.explore"))
    eps = po.logging.exploration_epsilon
    explored = allowed & (rng.random(len(ids)) < eps)
    coin = rng.random(len(ids)) < 0.5
    push = np.where(explored, coin, greedy)
    propensity = np.where(allowed, np.where(push == greedy, 1 - eps / 2, eps / 2), 1.0)
    channel = np.where(action == "rm_handoff", "rm_brief", np.where(push, "push", "in_app")).astype(object)

    # timing and delays
    t2m, reply = simulated_delays(cfg, len(ids))
    ready = pd.Series(day + pd.to_timedelta(t2m, unit="m"))
    send_at = np.where(channel == "push", after_quiet_hours(cfg, ready), ready.to_numpy(dtype="datetime64[ns]"))
    scheduled = (channel == "push") & late
    wait = pd.to_timedelta(np.where(late, lead - band.mid, 0), unit="D")
    sched_ts = pd.Series(day + wait + pd.Timedelta(hours=SCHEDULE_HOUR))
    send_at = np.where(scheduled, sched_ts.to_numpy(dtype="datetime64[ns]"), send_at).astype("datetime64[ns]")
    delivered = (action != "quiet") & ~holdout

    tracking = np.array([f"W{day:%Y%m%d}-{c}" for c in ids], dtype=object)
    tones = {s: tn.tone for s, tn in ac.tones.items()}
    concerns = _top_concerns(cfg, out["concern_scores"], ids)
    goal = _top_goal(cfg, out["goal_scores"], ids)
    rows = []
    for i, c in enumerate(ids):
        tr = None
        if isinstance(what[i], str):
            tr = {"type": trig["trigger_type"].iloc[i], "what": what[i], "name": trig["name"].iloc[i],
                  "material": bool(material[i]), "facts": dict(trig["facts"].iloc[i])}
            if scheduled[i]:  # the message is sent later: count the days from then
                tr["facts"]["maturity_days"] = str(band.mid)
        facts = {"tracking_id": tracking[i], **(tr["facts"] if tr else {})}
        ctx = {
            "stage": stage[i], "stage_name": stage_name[stage[i]], "rule_stage": rule_stage[i],
            "segment": segment[i], "tone": tones[segment[i]], "risk_profile": int(cust["risk_profile"].iloc[i]),
            "cka_passed": bool(cust["cka_passed"].iloc[i]), "concerns": concerns[c],
            "goal": None if pd.isna(goal.iloc[i]) else {"name": goal.iloc[i]},
            "trigger": tr, "products_to_mention": products[i],
            "holdings_to_mention": ([{"l3": trig["trigger_l3"].iloc[i], "name": tr["facts"]["maturing_product"]}]
                                    if what[i] == "maturity" else []),
            "must": ["risk_statement"] if products[i] else [], "facts": facts,
        }
        msg = compose(cfg, ctx, action[i], ac.risk_statement)
        when = day_text(pd.Timestamp(send_at[i])) if scheduled[i] else None
        rows.append((json.dumps(ctx, ensure_ascii=False), msg,
                     then_text(action[i], channel[i], ctx, bool(holdout[i]), when)))
    ctx_json, message, then = (list(x) for x in zip(*rows, strict=True))

    nba = pd.DataFrame({
        "customer_id": ids.to_numpy(), "as_of": as_of, "decided_at": day, "tracking_id": tracking, "policy": POLICY,
        "segment": segment, "tone": [tones[s] for s in segment], "rule_stage": rule_stage, "rule_action": rule_action,
        "stage": stage, "stage_conf": st["conf"].to_numpy(), "trigger_type": trig["trigger_type"].to_numpy(dtype=object),
        "trigger": trig["what"].to_numpy(dtype=object), "material": material, "action": action, "channel": channel,
        "products": ["|".join(p["l3"] for p in ps) or None for ps in products], "message": message, "then": then,
        "context": ctx_json, "anxiety": anxiety, "cooled_off": cooled, "uplift": up, "explored": explored,
        "propensity": propensity, "holdout": holdout, "opted_out": opted_out, "pushes_this_week": pushes_week,
        "delivered": delivered, "send_at": send_at, "trigger_to_message_min": t2m, "reply_s": reply,
    })
    checks = check_messages(cfg, nba.assign(consent_data_sharing=consent), shelf)
    nba = pd.concat([nba, checks], axis=1)
    nba["reason"] = _reasons(cfg, nba, trig, stage_name)
    return nba


def _reasons(cfg: Config, nba: pd.DataFrame, trig: pd.DataFrame, stage_name: dict[str, str]) -> list[str]:
    cap = cfg.policies.pushes.max_per_week
    out = []
    for r, (_, tr) in zip(nba.itertuples(index=False), trig.iterrows(), strict=True):
        parts = [f"Stage {stage_name[r.stage]} (AI-based, {r.stage_conf:.2f}; rule-based {stage_name[r.rule_stage]})."]
        if isinstance(r.trigger, str):
            mat = "material" if r.material else "below the materiality threshold"
            share = f", {tr['share']:.1%} of the portfolio" if pd.notna(tr["share"]) else ""
            parts.append(f"Trigger: {tr['name'].lower()} ({r.trigger_type.replace('_', ' ')}{share}), {mat}.")
        else:
            parts.append("No live trigger.")
        if r.cooled_off:
            parts.append(f"Cooling-off: anxiety score {r.anxiety:.2f}, no product named.")
        if r.channel == "push":
            how = "explored" if r.explored else f"uplift {100 * r.uplift:+.1f} pts"
            parts.append(f"Push ({how}; {r.pushes_this_week} of {cap} this week before it).")
        elif not np.isnan(r.uplift):
            parts.append(f"In-app ({'explored' if r.explored else f'uplift {100 * r.uplift:+.1f} pts, not pushed'}).")
        elif r.material and r.action not in ("quiet", "rm_handoff"):
            why = "opted out of pushes" if r.opted_out else f"{r.pushes_this_week} pushes already this week"
            parts.append(f"In-app: {why}.")
        if r.holdout:
            parts.append("Holdout: not sent.")
        out.append(" ".join(parts))
    return out


__all__ = ["POLICY", "Band", "decision_day", "live_triggers", "next_actions"]
