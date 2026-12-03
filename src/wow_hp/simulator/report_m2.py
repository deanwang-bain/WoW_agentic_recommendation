"""reports/m2_truth.md: each planted effect, shown in the data the world generated. Simulation only.

Where the logged months randomize something (exploration, the holdout, lead times, push caps), the effect is
read from that randomization; otherwise from the sales history.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from wow_hp.config import DISCLAIMER, repo_root
from wow_hp.simulator.history import intensity_at, present_at
from wow_hp.simulator.report import _rule_check, table
from wow_hp.simulator.stages import stationary, transition_matrix
from wow_hp.simulator.streams import month_ends

PRODUCT_ACTIONS = ["show_products", "rm_handoff"]


def _rate(x: pd.Series) -> str:
    return f"{x.mean():.3f} (n={len(x):,})"


def _with_truth(world) -> pd.DataFrame:
    """Decisions joined with their outcomes and the truth the effects depend on."""
    d = world.history.decisions.reset_index(drop=True)
    o = world.outcomes.reset_index(drop=True)
    d = pd.concat([d, o[["booked", "booked_channel", "days_to_booking", "early_redemption"]]], axis=1)
    day = world.activity.day(d["ts"].to_numpy())
    d["true_stage"] = np.array(world.cfg.taxonomy.stage_ids, dtype=object)[world.activity.stage[d["cust"], day]]
    d["anxious"] = world.activity.anxious[d["cust"], day]
    d["segment"] = world.people["segment"].to_numpy()[d["cust"]]
    return d


def _present(world, cust: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """True concerns each customer had just before each time (a take-up's own resolution comes after it)."""
    ts = np.asarray(ts, dtype="datetime64[ns]") - np.timedelta64(1, "m")
    return present_at(world.intensity.to_numpy(), world.history.resolved_at, np.asarray(cust), ts)


def _link_kind(world, d: pd.DataFrame) -> np.ndarray:
    """Strongest true link between the decision's product and any concern the customer has that day."""
    fit = world.fit
    present = _present(world, d["cust"].to_numpy(), d["ts"].to_numpy())
    j = d["l2"].map({x: i for i, x in enumerate(fit.l2)}).to_numpy()
    order = {"background": 0, "secondary": 1, "expert": 2}
    rank = np.vectorize(order.get)(fit.kind)
    best = np.where(present, rank[:, j].T, 0).max(axis=1)
    return np.array(["background", "secondary", "expert"], dtype=object)[best]


def truth_report(world) -> Path:
    cfg, p, h = world.cfg, world.people, world.history
    w, pe, tx = cfg.world, cfg.world.planted_effects, cfg.taxonomy
    lines: list[str] = []
    add = lines.append
    d = _with_truth(world)
    t = h.takeup
    t_seg = p["segment"].to_numpy()[t["cust"].to_numpy()]

    add("# M2: take-up, events, decisions and the planted effects\n")
    add(f"*{DISCLAIMER}* Simulation only: this report reads the planted truth.\n")
    add("## What was generated")
    win = d["ts"].min(), d["ts"].max()
    add(f"- Take-up over three years: {len(t):,} rows "
        + ", ".join(f"{k} {v:,}" for k, v in t["source"].value_counts().items())
        + " (source is simulation only: RM-led, self-directed in the app, pushed by the RM, after a WoW decision).")
    add(f"- App and avatar events: {len(world.events):,} over {w.calendar.app_event_months} months; "
        f"{int((world.events['channel'] == 'avatar').sum()):,} said to the avatar with text. "
        f"RM notes: {len(world.notes):,}.")
    add(f"- Logged decisions ({cfg.policies.logged_policy.name}): {len(d):,} from {win[0].date()} to {win[1].date()}; "
        f"{d['explored'].mean():.1%} explored, {d['holdout'].mean():.1%} in the holdout, "
        f"{d['delivered'].mean():.1%} delivered.")
    add(f"- Holdout customers: {h.arms.holdout.mean():.1%} (planted {cfg.policies.logging.global_holdout:.0%}). "
        f"Every decision has a tracking ID, a propensity in (0, 1] and a holdout flag.\n")
    mix = pd.crosstab(d["trigger_type"].fillna("in_app (session)"), d["action"])
    add("Decisions by trigger and action:\n")
    add(table(mix, label="trigger") + "\n")

    # World tab fields.
    add("## L2 take-up, raw and resolved (World tab)")
    known = t[t["resolved"].notna()]
    tk = pd.DataFrame({"take-ups": t["l2"].value_counts(), "resolved share": known.groupby("l2")["resolved"].mean(),
                       "held 90 days": known.groupby("l2")["held_90d"].mean()}).reindex([x.id for x in cfg.products.l2])
    add(table(tk.fillna(0), label="L2") + "\n")
    add("Resolved and held are known 90 days after the take-up, so the last three months are open.\n")

    add("## Planted effects in the data")
    # E1
    add("### E1 True fit beyond the expert model")
    ex = d[d["explored"] & (d["action"] == "show_products") & d["l2"].notna()].copy()
    ex["link"] = _link_kind(world, ex)
    e1 = ex.groupby(["link", "delivered"])["booked"].agg(["mean", "size"]).unstack("delivered")
    add("Explored product decisions (the product is drawn at random from what passes the rules). Booking rate "
        "by the strongest true link between the product and the customer's concerns; undelivered rows are the "
        "holdout and pushes over the cap.\n")
    e1.columns = [f"{a} ({'delivered' if b else 'not delivered'})" for a, b in e1.columns]
    add(table(e1.reindex(["expert", "secondary", "background"]), label="link") + "\n")
    sec = list(zip(*np.nonzero(world.fit.kind == "secondary"), strict=True))
    add("Secondary links the expert model does not know: "
        + "; ".join(f"{world.fit.concerns[c]} → {world.fit.l2[j]} ({world.fit.matrix[c, j]:.2f})" for c, j in sec)
        + ".\n")

    # E2
    add("### E2 Concern combinations")
    rows = []
    shows = d[d["action"].isin(PRODUCT_ACTIONS) & d["delivered"] & d["l2"].notna()]
    for a, b, j, lift in world.fit.combos:
        sel = shows[shows["l2"] == world.fit.l2[j]]
        ps = _present(world, sel["cust"].to_numpy(), sel["ts"].to_numpy())
        pa, pb = ps[:, a], ps[:, b]
        hist = t[t["l2"] == world.fit.l2[j]]
        ph = _present(world, hist["cust"].to_numpy(), hist["ts"].to_numpy())
        rows.append({"combination": f"{world.fit.concerns[a]} + {world.fit.concerns[b]} → {world.fit.l2[j]}",
                     "lift": lift, "booked, both": sel["booked"][pa & pb].mean(),
                     "booked, one": sel["booked"][pa ^ pb].mean(), "shows, both": int((pa & pb).sum()),
                     "resolved, both": hist["resolved"][ph[:, a] & ph[:, b]].mean()})
    add("Delivered shows of the combination product (all decisions, not only explored ones), and resolved share of "
        "its take-ups when both concerns are present.\n")
    add(table(pd.DataFrame(rows), index=False) + "\n")

    # E3
    add("### E3 Products pushed without resolving concerns")
    rows = []
    hist = t[t["source"] != "wow"]
    product = d[d["action"].isin(PRODUCT_ACTIONS) & d["delivered"] & d["explored"] & d["l2"].notna()]
    for prod, spec in pe.E3_sales_push_bias.pushed.items():
        cols = [tx.concern_ids.index(c) for c in spec.push_from]
        fromc = _present(world, hist["cust"].to_numpy(), hist["ts"].to_numpy())[:, cols].any(axis=1)
        share = (hist["l2"] == prod)[fromc].mean()
        res = hist[(hist["l2"] == prod)]["resolved"].dropna().mean()
        shown = product[product["l2"] == prod]
        rows.append({"product": prod, "share of take-ups, customers it is pushed to": share,
                     "share of take-ups, others": (hist["l2"] == prod)[~fromc].mean(),
                     "resolved": res, "planted resolve rate": spec.resolve_rate,
                     "explored WoW shows: booked": shown["booked"].mean(), "shows": len(shown)})
    pushed = list(pe.E3_sales_push_bias.pushed)
    other = hist[~hist["l2"].isin(pushed)]["resolved"].dropna().mean()
    other_shown = product[~product["l2"].isin(pushed)]["booked"].mean()
    add("Sales history outside WoW (first four columns), and explored WoW shows of the product (last two).\n")
    add(table(pd.DataFrame(rows), index=False) + "\n")
    add(f"Other products in the history resolve {other:.2f} of the time, and explored shows of other products book "
        f"{other_shown:.3f}. Raw take-up favours the pushed products; outcomes do not.\n")

    # E4
    add("### E4 Type preference")
    seeker = p["yield_taste"].to_numpy() > float(np.median(p["yield_taste"]))
    l3_type = world.shelf.l3.set_index("l3")["type"]
    typ = t["l3"].map(l3_type)
    pref_s = set(pe.E4_type_preference.yield_seekers_prefer)
    pref_o = set(pe.E4_type_preference.others_prefer)
    ts_ = pd.DataFrame({"seeker": seeker[t["cust"]], "type": typ})
    e4 = pd.crosstab(ts_["seeker"].map({True: "yield seekers", False: "others"}), ts_["type"], normalize="index")
    add(table(e4, label="customers") + "\n")
    s_share = ts_[ts_["seeker"]]["type"].isin(pref_s).mean()
    o_share = ts_[~ts_["seeker"]]["type"].isin(pref_s).mean()
    add(f"{', '.join(sorted(pref_s))} make up {s_share:.1%} of yield seekers' take-ups and {o_share:.1%} of others'; "
        f"{', '.join(sorted(pref_o))} {ts_[~ts_['seeker']]['type'].isin(pref_o).mean():.1%} of others' and "
        f"{ts_[ts_['seeker']]['type'].isin(pref_o).mean():.1%} of yield seekers'.\n")

    # E5
    add("### E5 Unstated goals visible in behaviour")
    g = world.goals
    pf_last = world.profile[world.profile["as_of"] == world.profile["as_of"].max()].set_index("customer_id")
    sig = {"life_protection": pf_last["family_spend_share"] > w.population.family_spend_goal_share,
           "education_milestones": pf_last["foreign_tuition_payments"]}
    rows = []
    for goal, s in sig.items():
        gg = g[g["goal"] == goal].set_index("customer_id")["has_goal"].reindex(s.index)
        rows.append({"goal": goal, "held, signal on": gg[s].mean(), "held, signal off": gg[~s].mean(),
                     "signal only (no concern)": g[(g["goal"] == goal) & g["has_goal"]]["implied_only"].mean()})
    add(table(pd.DataFrame(rows), index=False) + "\n")
    add("The rules see concerns, never goals; these goals show up in `profile_features` and the customer table.\n")

    # E6
    add("### E6 Stage dynamics")
    act = world.activity
    w0 = int(np.searchsorted(act.days, act.event_start))
    s = act.stage[:, w0:]
    n_st = len(tx.stage_ids)
    counts = np.zeros((n_st, n_st))
    np.add.at(counts, (s[:, :-1].ravel(), s[:, 1:].ravel()), 1)
    emp = counts / counts.sum(axis=1, keepdims=True)
    planted = transition_matrix(cfg)
    add(f"Daily transitions over the event months, from the true stages: largest gap to the planted matrix "
        f"{np.abs(emp - planted).max():.4f}.\n")
    occ = pd.DataFrame({"planted long-run share": stationary(planted),
                        "realised share of days": np.bincount(s.ravel(), minlength=n_st) / s.size,
                        "sessions per customer-day": [act.sessions[:, w0:][s == i].mean() for i in range(n_st)]},
                       index=tx.stage_ids)
    add(table(occ, label="stage") + "\n")
    ev = world.events
    day_e = act.day(ev["ts"].to_numpy())
    st_e = np.array(tx.stage_ids, dtype=object)[act.stage[ev["cust"], day_e]]
    top = pd.crosstab(ev["event"], st_e, normalize="columns")[tx.stage_ids]
    add("Events by true stage (share of each stage's events):\n")
    add(table(top, label="event") + "\n")

    # E7
    add("### E7 Maturity timing")
    mt = h.maturity[h.maturity["reinvested"].notna()].copy()
    mt["reinvested"] = mt["reinvested"].astype(bool)
    hold = mt[~mt["delivered"].astype(bool)]
    sent = mt[mt["delivered"].astype(bool)]
    bands = [0, 7, 15, 25, 36, 46]
    labels = ["1–6", "7–14", "15–24", "25–35", "36–45"]
    sent = sent.assign(lead=pd.cut(sent["lead_days"], bands, right=False, labels=labels))
    e7 = sent.groupby("lead", observed=False)["reinvested"].agg(["mean", "size"])
    e7.loc["not contacted (holdout, over cap)"] = [hold["reinvested"].mean(), len(hold)]
    add(f"Maturities inside the logged months with a reminder. Lead times other than the default "
        f"({cfg.policies.logged_policy.maturity_lead_days.default} days) come from exploration. Planted: base "
        f"{pe.E7_maturity_timing.base_reinvest_no_contact}, +{pe.E7_maturity_timing.push_25_35d_uplift} at 25–35 days, "
        f"+{pe.E7_maturity_timing.push_under_7d_uplift} under 7 days.\n")
    add(table(e7.rename(columns={"mean": "reinvested", "size": "maturities"}), label="lead days") + "\n")

    # E8
    add("### E8 Anxiety after a drawdown")
    ip = d[(d["action"] == "show_products") & (d["channel"] == "push") & d["delivered"]]
    add("Anxious months (equities fell while beyond the drawdown threshold the month before): "
        + ", ".join(str(x.date())[:7] for x in act.anxious_months) + ".\n")
    rows = [{"state": "anxious" if k else "calm", "idea pushes": len(g), "engaged": g["engaged"].mean(),
             "booked": g["booked"].mean(), "bookings with a known 90 days": int(g["early_redemption"].notna().sum()),
             "redeemed within 90 days": g["early_redemption"].dropna().mean()}
            for k, g in ip.groupby("anxious")]
    add("Delivered product pushes, by the customer's true E8 state that day. Early redemption is read from the "
        "booking that carries the push's tracking ID where there is one; bookings in the last three months are "
        "still open.\n")
    add(table(pd.DataFrame(rows), index=False) + "\n")
    add(f"Planted: engagement {pe.E8_anxiety_backfire.idea_push_engagement_uplift:+.2f} and early redemption "
        f"{pe.E8_anxiety_backfire.early_redemption_uplift:+.2f} for product pushes to anxious customers. Anxious "
        "customers also differ in segment, so the calm row is a comparison, not a control.\n")

    # E9
    add("### E9 Bookings through the RM")
    wow = t[t["source"] == "wow"].copy()
    wow["segment"] = t_seg[t["source"].to_numpy() == "wow"]
    dec_ts = d.set_index("tracking_id")["ts"]
    wow["lag"] = (wow["ts"] - wow["tracking_id"].map(dec_ts)).dt.days
    e9 = wow.groupby("segment").agg(bookings=("channel", "size"), rm_share=("channel", lambda s: (s == "rm").mean()),
                                    lag_days_rm=("lag", lambda s: s[wow.loc[s.index, "channel"] == "rm"].median()),
                                    lag_days_app=("lag", lambda s: s[wow.loc[s.index, "channel"] == "app"].median()))
    rm_seg = p["rm_id"].notna().to_numpy()
    e9["share with an RM"] = pd.Series(rm_seg).groupby(p["segment"].to_numpy()).mean()
    add(table(e9.reindex(list(w.segment_mix)), label="segment") + "\n")
    add(f"Bookings that follow a WoW decision. Planted: {', '.join(pe.E9_rm_channel.segments)} book through the RM "
        f"{pe.E9_rm_channel.rm_booking_lag_days[0]}–{pe.E9_rm_channel.rm_booking_lag_days[1]} days later; every one "
        "carries the decision's tracking ID, so attribution does not depend on the channel.\n")

    # E10
    add("### E10 Push fatigue")
    pushes = d[(d["channel"] == "push") & d["delivered"]].copy()
    pushes["week"] = (pushes["ts"] - pd.Timestamp("1970-01-05")).dt.days // 7
    wk = pushes.groupby(["cust", "week"]).agg(pushes=("tracking_id", "size"), opted=("opted_out", "max"))
    wk["pushes"] = wk["pushes"].clip(upper=6)
    e10 = wk.groupby("pushes")["opted"].agg(["mean", "size"]).rename(columns={"mean": "opt-out rate",
                                                                             "size": "customer-weeks"})
    add("Opt-outs per customer-week by delivered pushes that week (6 = six or more):\n")
    add(table(e10, label="pushes") + "\n")
    arm = d.groupby("policy").agg(customers=("cust", "nunique"), opted=("opted_out", "sum"))
    arm["opt-outs per customer"] = arm["opted"] / arm["customers"]
    add("By the randomized weekly cap:\n")
    add(table(arm[["customers", "opt-outs per customer"]], label="policy") + "\n")
    add(f"Planted: +{pe.E10_fatigue.opt_out_per_extra_push} opt-out per push beyond "
        f"{pe.E10_fatigue.free_pushes_per_week} a week, on a base of {w.response_process.opt_out_weekly} a week.\n")

    # E11
    add("### E11 Consolidation, held-away wealth and consent")
    cons = d[(d["l2"] == "consolidation") & d["delivered"]].copy()
    month = np.searchsorted(month_ends(cfg).to_numpy(), cons["ts"].to_numpy()) - 1  # the snapshot the policy used
    hs = h.held_share[cons["cust"].to_numpy(), month]
    cons["held-away band"] = pd.cut(hs, [0, 0.2, 0.35, 0.5, 1.0], include_lowest=True,
                                    labels=["0–0.20", "0.20–0.35", "0.35–0.50", "above 0.50"])
    cons["consent"] = p["consent_data_sharing"].to_numpy()[cons["cust"]]
    e11 = cons.pivot_table(index="held-away band", columns="consent", values="booked", aggfunc=["mean", "size"],
                           observed=False)
    e11.columns = [f"{'booked' if a == 'mean' else 'decisions'}, {'consent' if c else 'no consent'}" for a, c in e11.columns]
    add("Booking rate of delivered consolidation decisions by consent and the true held-away share at the "
        "month end before the decision (consolidation is offered when the visible share is above "
        f"{cfg.policies.logged_policy.held_away_show}, otherwise only by exploration):\n")
    add(table(e11, label="held-away share") + "\n")
    add(f"Planted: +{pe.E11_held_away.consolidation_uplift_per_held_away_share} per unit of held-away share, consent "
        f"required; base {w.response_process.consolidation_base}.\n")

    # Response mechanics that the stage gate (M7) will rely on.
    add("## Responses by true stage")
    shows = d[d["delivered"] & d["action"].isin(["show_products", "rm_handoff"])]
    st = shows.groupby("true_stage").agg(decisions=("booked", "size"), engaged=("engaged", "mean"),
                                         booked=("booked", "mean")).reindex(tx.stage_ids)
    add("Delivered product decisions by the customer's true stage on the day (logging_v1 does not gate by stage):\n")
    add(table(st, label="true stage") + "\n")
    rs = pd.crosstab(d["stage"], d["true_stage"], normalize="index")[tx.stage_ids]
    add("Rule-based stage logged with each decision against the true stage (row shares):\n")
    add(table(rs, label="rule-based stage") + "\n")

    add("## Choices made in M2")
    for line in _choices(cfg):
        add(line)
    _open_items(world, add)
    path = repo_root() / "reports" / "m2_truth.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _idle_above_plan(world, when: pd.Timestamp) -> tuple[float, float, float]:
    """Median cash above plan for customers with a fact-find who truly have idle cash, the median the truth
    implies, and the median for the others."""
    h, cr = world.history, world.history.concerns_rule
    ff = cr[cr["planned_cash_share"].notna() & (cr["as_of"] == when)].set_index("customer_id")
    c = intensity_at(world.intensity, h.concern_changes, when + pd.Timedelta(days=1))["idle_cash"].reindex(ff.index)
    idle = c.to_numpy() > 0
    above = (ff["cash_share"] - ff["planned_cash_share"]).to_numpy()
    b = world.cfg.world.measurement["idle_cash"].coef[1]
    return float(np.median(above[idle])), float(np.median(b * c.to_numpy()[idle])), float(np.median(above[~idle]))


def _open_items(world, add) -> None:
    """How take-ups change the truth and what the rules can measure, and what is still open."""
    cfg, h = world.cfg, world.history
    cr = h.concerns_rule
    end = cr["as_of"].max()
    ends = sorted(cr["as_of"].unique())
    before = pd.Timestamp(ends[len(ends) - cfg.world.calendar.decision_log_months - 1])
    now = intensity_at(world.intensity, h.concern_changes, end + pd.Timedelta(days=1))
    tc = cfg.world.portfolio.cash_topup
    start_n = (world.intensity > 0).sum()
    gone = pd.Series((~np.isnat(h.resolved_at)).sum(axis=0), index=world.intensity.columns)
    lowered = h.concern_changes.groupby("k")["cust"].nunique().reindex(range(len(gone)), fill_value=0)
    res = pd.DataFrame({"present at the start": start_n, "lowered by a take-up": lowered.to_numpy(),
                        "gone": gone, "present at the end": (now > 0).sum(),
                        "mean intensity, start": world.intensity.where(world.intensity > 0).mean(),
                        "mean intensity, end": now.where(now > 0).mean()})
    add("\n## Concerns over time")
    add("Kept take-ups lower true concerns from their date (`truth_concerns` holds the starting rows plus a dated "
        "row for each change, so the rules can be compared with the truth on the same date):\n")
    add("- A take-up that resolves a concern lowers the best-fitting concern the customer has (both for a "
        "combination product, E2): a position by its share of AUM over the concern's `resolve_full_share`, "
        "matched to how fast that concern's measured input moves; an estate referral fully.")
    add("- The protection gap and wealth held elsewhere are states: any kept cover lowers the first by the years "
        "of income it adds, and any kept consolidation lowers the second by the share of wealth moved in, each "
        "over its measurement slope.")
    add("- Idle cash is a tendency: purchases spend the cash and income rebuilds it, "
        f"{tc.gap_share:.0%} of the shortfall below the cash target a month, at most {tc.income_share:.0%} of "
        "the month's income. Only a take-up that resolves idle cash lowers the tendency.")
    add(f"- Below the concern floor ({cfg.world.concern_floor}) a concern is gone.\n")
    add(table(res, label="concern") + "\n")
    chk = pd.concat({f"{before.date()}, before the logged months": _rule_check(world, before),
                     f"{end.date()}, end": _rule_check(world, end)}, axis=1)
    chk.columns = [f"{b} ({a.split(',')[0]})" for a, b in chk.columns]
    add("Rules against the truth on the same date:\n")
    add(table(chk, label="concern") + "\n")
    b0, t0, o0 = _idle_above_plan(world, before)
    b1, t1, o1 = _idle_above_plan(world, end)
    add(f"Cash above plan, customers with a fact-find: on {before.date()} a median {b0:+.3f} of AUM for those who "
        f"truly have idle cash (the truth implies {t0:+.3f}), {o0:+.3f} for the others; at the end {b1:+.3f} "
        f"(truth {t1:+.3f}) and {o1:+.3f}. During the logged months WoW bookings spend cash faster than income "
        "rebuilds it, so the idle-cash rule finds fewer of them by the end. The customers who still have a "
        "concern at the end are those with milder gaps (the larger ones were closed), which also lowers recall "
        "for protection and legacy.\n")
    add("\n## Open items")
    add("1. **Text and events use the starting concerns.** App events, avatar asks and RM notes are drawn before "
        "the history, so a customer can still ask about a concern a take-up resolved. Fine for M3 weak labels; "
        "worth knowing when reading text features against `truth_concerns` late in the history.")
    add("2. **Target mixes do not change.** Redeploys still head for the starting mix, so a lowered "
        "concentration can drift back a little in the measured inputs.")
    add("3. **When to evaluate the rules in M3.** At the month before the logged months the measured inputs "
        "track the truth best; at the end WoW has just spent idle cash. Report both.")
    add("4. **Sample sizes for M7.** Exploration gives about 250 maturity reminders per lead band and a few hundred "
        "customer-weeks above three pushes: enough to see E7 and E10, noisy for fine-grained curves.")


def _choices(cfg) -> list[str]:
    w, lp = cfg.world, cfg.policies.logged_policy
    tp = w.takeup_process
    return [
        ("These fill gaps the design leaves open. Values are in `configs/world.yaml` (world) and "
        "`configs/policies.yaml: logged_policy` (the logged policy).\n"),
        (f"1. **True fit (E1):** each expert link draws a fit in {list(w.true_fit.expert)}; each concern gets "
        f"{w.true_fit.secondary_per_concern} secondary links in {list(w.true_fit.secondary)}, never to a pushed "
        f"product or a service; every other pair is {w.true_fit.background}."),
        (f"2. **Sales outside WoW:** RM-led sales at RM contacts ({tp.rm_sale_per_contact:.0%} of contacts) and "
        f"self-directed take-up in the app ({tp.app_monthly:.0%} a month times self-direction), pulled by the "
        f"customer's concerns times the true fit, with E4 weights of {tp.type_preference}. Pushed products (E3) are "
        "sold by RMs to customers with the listed concerns at the listed yearly rates."),
        (f"3. **Resolved and held:** resolved with probability {tp.resolve[0]} + {tp.resolve[1]} × fit (pushed sales "
        f"use their planted resolve rate); redeemed within 90 days with probability {tp.redeemed_90d.resolved} if "
        f"resolved, {tp.redeemed_90d.unresolved} if not. Early redemptions show up as sales. Term life adds cover "
        "(no money moves), consolidation moves held-away wealth in, the estate referral records nominations."),
        (f"4. **E7 throughout:** M1's fixed rollover share is gone. Every maturity is reinvested with the planted "
        f"base rate plus the E7 uplift of a contact. Before the logged months {w.maturity_contact.rm_share:.0%} of "
        "customers with an RM get an RM call at a random lead; inside them only a delivered WoW reminder counts. "
        f"The uplift is linear between the planted points and fades back by {w.maturity_contact.fade_days} days."),
        ("5. **Stages and events:** one true stage per customer per day (E6); session rates by stage are scaled so "
        "the app-session trait holds on average; events in a session come from the stage's emission table. Events "
        "are not tied one-to-one to transactions: app trades in the history are not replayed as order events."),
        (f"6. **Anxiety (E8):** after a month in which equities fell while more than "
        f"{w.market.drawdown_threshold:.0%} below their peak, each customer is anxious for the next month with "
        f"probability anxiety_baseline × {w.anxiety_state.scale}; anxious customers open the app more and check "
        "alerts and ask why things moved."),
        (f"7. **logging_v1:** triggers as in `logged_policy`; the rule-based stage is the latest anchor in "
        f"{lp.anchor_days} days; products from the expert model that pass suitability, CKA and ticket size; "
        f"exploration over every passing option (maturities: over the lead, {list(lp.maturity_lead_days.explore)} "
        f"days); customer-level holdout; a weekly push cap randomized over {lp.push_cap_arms} (in the policy name). "
        "It does not gate by stage, cool off or apply materiality: those are step 6 rules to evaluate in M7."),
        ("8. **Responses:** opens by channel; engagement and bookings scale with the true stage (world.yaml: "
        "response_process); bookings by true fit and E4. A decision's outcome is the booking that carries its "
        "tracking ID, or else an organic booking (no tracking ID) of the same product in its window, so delivered "
        "minus holdout is WoW's effect and no booking counts for two decisions. Windows running past the end of "
        "the history are censored."),
        ("9. **Text:** avatar asks name a fitting true concern most of the time; RM notes name a true concern "
        "more often than not. These are the only text sources for the three concerns without a rule."),
        ("10. **Held-away wealth (E11):** a true share driven by spread_across_banks; visible in "
        "`profile_features` with consent only, with noise. Consolidation moves part of it in."),
        ("11. **Cash is refilled from income** towards each customer's cash target (plan plus the idle-cash "
         "measurement), so take-ups paid from cash do not wipe out the idle-cash signal."),
        ("12. **Concerns change over time:** kept take-ups lower true concerns (see Concerns over time), and the "
         "customer's pull towards products, E3 pushes and cash target follow from that day."),
    ]
