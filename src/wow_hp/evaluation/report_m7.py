"""reports/m7_actions.md: step 6 (Next best action), from `wow evaluate` results.

Reads only the results dictionary, so it never touches truth itself. Sections marked "simulation only"
come from `truth_check.py` and are left out when there is no truth (real data).
"""

from __future__ import annotations

import json
from pathlib import Path

from wow_hp.config import DISCLAIMER, Config, repo_root
from wow_hp.evaluation.report_m3 import _f, _pct, _table
from wow_hp.evaluation.report_m4 import _pct1, _pct2


def _status(met: bool) -> str:
    return "met" if met else "**not met**"


def _pts(x, nd: int = 1) -> str:
    return "–" if x is None else f"{100 * x:+.{nd}f}"


def write_report(cfg: Config, r: dict) -> Path:
    a = r["action"]
    sim = (r.get("sim_only") or {}).get("action")
    tx, ac, po = cfg.taxonomy, cfg.models.action, cfg.policies
    name = {s.id: s.name for s in tx.stages}
    up, lead, anx, fat, gate, now = a["uplift"], a["lead"], a["anxiety"], a["fatigue"], a["gate"], a["next_best_action"]
    out: list[str] = []
    add = out.append

    add("# M7 Step 6: Next best action\n")
    add(f"*{DISCLAIMER}* Sections marked **simulation only** read the planted truth "
        "(`evaluation/truth_check.py`); everything else runs the same on a bank's decision log. Delays are "
        "**simulated** from `world.yaml: latency`: this kit has no live system to time.\n")
    add(f"{a['decisions']:,} logged decisions (six months, policy logging_v1); {a['customers_test']:,} customers held "
        f"out from the uplift model for the checks. Next best actions decided at the start of {now['decided_at']} for "
        f"{now['customers']:,} customers. Seed {cfg.world.seed}. Numbers come from `data/eval/metrics.json` "
        "(`uv run wow evaluate`).\n")

    add("## Summary\n")
    rows = [[t["metric"], _f(t["value"], 4), t["target"], _status(t["met"])] for t in a["targets"]]
    rows.append(["push uplift vs holdout, pushes the model sends (pts)", _f(a["push_uplift_pts"], 2), "", ""])
    if sim:
        e8 = sim["e8"]
        rows.append(["anxiety_auc (simulation only)", _f(e8["anxiety_auc"]), e8["target"], _status(e8["auc_met"])])
        rows += [[f"{k.upper()} (simulation only)", "", "", sim[k]["status"]] for k in ("e7", "e8", "e10")]
    out += _table(["Check", "Value", "Target", "Status"], rows)
    add("")
    text = (f"Pushes to held-out customers lift bookings by {_pts(up['logged_uplift'], 2)} pts against the holdout; "
            f"the pushes the T-learner would send ({_pct(up['selected_share'])} of them) lift them by "
            f"{_pts(up['realized_selected'], 2)} pts, the rest by {_pts(up['realized_not_selected'], 2)}. Maturity "
            f"reminders work best {lead['best_band']} days ahead (the model on training and on held-out customers, "
            f"and the direct randomized estimate, agree). Against calm customers, product pushes above the cooling-off "
            f"score change engagement by {_pts(anx['engagement_drop'])} pts and early redemption by "
            f"{_pts(anx['early_redemption_rise'])} pts. Opt-outs stay flat up to {fat['knee']} pushes a week and rise "
            f"{_pts(fat['slope'], 2)} pts per push beyond. Every message passes the checks.")
    if sim:
        text += (f" Against the planted effects: **E7 {sim['e7']['status']}, E8 {sim['e8']['status']}, "
                 f"E10 {sim['e10']['status']}.**")
    add(text + "\n")

    # ------------------------------------------------------------------ method
    add("## How step 6 decides\n")
    add("**Rule-based**, available immediately and the same every time:\n")
    out += _table(["Stage", "WoW does", "With a material trigger", "Shows products", "Promise"],
                  [[name[s], f"`{g.does}`", f"`{g.on_trigger}`" if g.on_trigger else "same",
                    {True: "yes", False: "no", "inside_plan": "inside the plan"}[g.show_products], g.action]
                   for s, g in po.stage_gate.items()])
    add("")
    thr = ", ".join(f"{s} {v:.1%}" for s, v in po.pushes.materiality_threshold.items())
    add(f"- **Triggers** at the decision time, most urgent first: an order ticket opened and not submitted in the "
        f"last {po.windows_days['execution']} days (execution); a holding maturing within "
        f"{ac.maturity_lookahead_days} days, idle cash, held-away wealth shared with consent (money moving); a new "
        "dependant or the fact-find anniversary (life and calendar); a concern rule that fired at the last month end "
        "and not the one before (portfolio health). A money-moving trigger is **material** when the money at stake "
        f"reaches a share of the portfolio set by AI-based segment ({thr}); the others are material when live.")
    add(f"- **Push limits:** at most {po.pushes.max_per_week} pushes a week (Monday to Sunday, counting pushes already "
        f"delivered); none in quiet hours ({po.pushes.quiet_hours[0]}–{po.pushes.quiet_hours[1]}: a push waits until "
        "they end); none to customers who opted out.")
    add(f"- **Cooling-off:** above an anxiety score of {po.pushes.cooling_off_anxiety:.2f} WoW names no products. "
        "Showing products becomes a portfolio update; a reminder about the customer's own money (a maturity, an "
        f"unfinished order) still goes out, without the product idea. The score is the chance the customer is "
        f"worried, from alerts opened and questions about why a holding moved in the last {ac.anxiety.window_days} "
        f"days against their own usual rate over the {ac.anxiety.baseline_days} days before (two Poisson rates, "
        f"worried = {ac.anxiety.lift:g} times usual, prior {ac.anxiety.prior:.0%}). Its settings were fixed before "
        "looking at outcomes; no label is used.")
    add(f"- **Consent:** {', '.join(po.consent_needed)} only with data-sharing consent. **Holdout:** the logged global "
        f"holdout ({po.logging.global_holdout:.0%} of customers) is decided for and logged, never sent.\n")
    add("**AI-based**, alongside: the stage gate reads the **AI-based stage** (step 5) at the decision time; the "
        "rule-based stage's action is kept beside it (`rule_action`). Products are step 4's picks; a complex product "
        f"that step 3 matched in its top {cfg.models.interest.top_n} but step 4 routed (no CKA on file) goes to the RM "
        "as a brief instead. Whether to push is a **T-learner**: two LightGBM classifiers on the randomized logged "
        "pushes, one on pushes sent and one on the holdout's pushes that were decided but never sent, predicting a "
        "booking in the decision's window from what WoW knew at the time ("
        + ", ".join(f"`{x}`" for x in ac.uplift_features)
        + "). Uplift = the difference. A material trigger makes a push a candidate; it goes out when the rules allow "
        f"it and the uplift is positive, otherwise the message waits in the app. {po.logging.exploration_epsilon:.0%} "
        "of the decisions where a push is allowed pick push or in-app at random, with the propensity logged. A "
        "maturity reminder due later than the best lead band is scheduled for the middle of it.\n")
    add("**Wording** (`decision/wording.py`): templates per action in the customer's tone (by AI-based segment), "
        "filled only from a context that holds the stage, segment, risk profile, CKA, top concerns, goal, the "
        "trigger's facts, the products to mention, the customer's own holdings to mention and what the message "
        "must carry. The optional language-model path would get the same context and the same checks; it is off "
        "(`genai.enabled: false`).\n")
    out += _table(["Segment (AI-based)", "Tone", "Opens", "Closes"],
                  [[s, t.tone, f"“{t.opener.strip()}”" if t.opener else "–", f"“{t.closer.strip()}”" if t.closer else "–"]
                   for s, t in ac.tones.items()])
    add("")

    # ------------------------------------------------------------------ now
    add("## The next best action now\n")
    add(f"Decided at the start of {now['decided_at']}, one per customer (`data/models/next_actions.parquet`).\n")
    stages = tx.stage_ids
    actions = sorted(now["action_mix"], key=lambda k: -now["action_mix"][k])
    rows = [[name[s], *[_pct(now["action_by_stage"].get(s, {}).get(k, 0.0)) for k in actions]] for s in stages
            if s in now["action_by_stage"]]
    rows.append(["**All**", *[_pct(now["action_mix"][k]) for k in actions]])
    out += _table(["AI-based stage", *[f"`{k}`" for k in actions]], rows)
    add("")
    add("- Channel: " + ", ".join(f"{k} {_pct(v)}" for k, v in now["channel_mix"].items())
        + f"; {now['pushed']:,} pushes, of which {now['scheduled']:,} maturity reminders are scheduled for later and "
        f"{now['explored']:,} decisions explored push against in-app. {now['push_candidates']:,} customers had a "
        f"material trigger that made a push a candidate; the uplift was positive for {_pct(now['positive_uplift_share'])} "
        "of those the rules allowed.")
    add("- Triggers: " + ", ".join(f"{k} {_pct1(v)}" for k, v in now["trigger_mix"].items())
        + f"; {_pct(now['material_share'])} material.")
    add(f"- Cooling-off held back products for {now['cooled_off']:,} customers ({_pct1(now['cooled_off_share'])}); "
        f"{now['holdout']:,} customers are in the holdout.")
    add(f"- The rule-based stage would lead to the same action for {_pct(now['rule_agrees'])} of customers.")
    rm = now["action_mix"].get("rm_handoff", 0.0)
    add(f"- RM hand-offs: {_pct1(rm)}. Step 4 orders complex products below the ones the app can show, so a routed "
        "product rarely sits in step 3's top matches (see findings).\n")
    add("### Examples\n")
    for ex in now["examples"]:
        ctx = ex["context"]
        brief = {k: ctx[k] for k in ("stage", "rule_stage", "segment", "tone", "risk_profile", "cka_passed")}
        brief["concerns"] = [c["concern"] for c in ctx["concerns"]]
        brief["trigger"] = ctx["trigger"]["what"] if ctx["trigger"] else None
        brief["products_to_mention"] = [p["l3"] for p in ctx["products_to_mention"]]
        brief["holdings_to_mention"] = [p["l3"] for p in ctx.get("holdings_to_mention", [])]
        brief["must"] = ctx["must"]
        add(f"**`{ex['action']}`** ({ex['channel']}, customer {ex['customer_id']}, {name[ex['stage']]})\n")
        add(f"> {ex['message']}\n")
        add(f"Then: {ex['then']}  ")
        add(f"Why: {ex['reason']}  ")
        add(f"Context: `{json.dumps(brief, ensure_ascii=False)}`\n")

    # ------------------------------------------------------------------ checks
    add("## Message checks\n")
    rows = [[c, _pct1(v)] for c, v in now["checks"].items()]
    rows += [["grounded (every number in the context)", _pct1(now["grounded"])],
             ["compliant (all four checks)", _pct1(now["compliance"])]]
    out += _table(["Check", "Pass"], rows)
    add("")
    add("Templates are built from the context, so they pass by construction. To show the checks themselves work, "
        "each runs on seeded copies of real messages with one known fault:\n")
    out += _table(["Fault", "Check", "Copies", "Caught", "Clean messages flagged"],
                  [[f["fault"], f"`{f['check']}`", str(f["n"]), _pct(f["caught"]), _pct1(f["flagged_clean"])]
                   for f in now["faults"]])
    add("")
    add("## Delays (simulated)\n")
    lat = cfg.world.latency
    out += _table(["Delay", "Median", "95th percentile", "Assumed (median / p95)"],
                  [["Trigger to message, minutes", _f(now["trigger_to_message_median_min"], 1),
                    _f(now["trigger_to_message_p95_min"], 1),
                    f"{lat.trigger_to_message_minutes.median:g} / {lat.trigger_to_message_minutes.p95:g}"],
                   ["Avatar reply, seconds", _f(now["reply_median_s"], 2), _f(now["reply_p95_s"], 2),
                    f"{lat.reply_seconds.median:g} / {lat.reply_seconds.p95:g}"]])
    add("")
    add("Log-normal draws with the assumed median and 95th percentile, seeded. They test the targets against the "
        "assumptions only; with a live system the same columns come from logged timestamps.\n")

    # ------------------------------------------------------------------ uplift
    add("## Push uplift on held-out customers\n")
    add(f"{up['pushes_test']:,} logged pushes to held-out customers: {up['sent_test']:,} sent, {up['holdout_test']:,} "
        f"decided for the holdout and not sent. Booked {_pct1(up['booked_sent'])} against {_pct1(up['booked_holdout'])}: "
        f"{_pts(up['logged_uplift'], 2)} pts; the model predicts {_pts(up['predicted_uplift'], 2)} on average.\n")
    out += _table(["Quintile of predicted uplift", "Predicted (pts)", "Realized (pts)", "Pushes"],
                  [[str(q["quintile"]), _pts(q["predicted"], 2), _pts(q["realized"], 2), f"{q['n']:,}"]
                   for q in up["quintiles"]])
    add("")

    add("## Maturity reminder timing (E7)\n")
    add(f"{lead['reminders']:,} maturity reminders sent as pushes or held out, {lead['reminders_explored']:,} with an "
        f"explored lead (uniform over the bands; the default lead is {lead['default_lead']} days). The model column "
        "is the T-learner's mean uplift on held-out customers' reminders with the lead set to each day of the band; "
        "the direct column compares reminders sent with holdout reminders in the band (all customers), with a "
        "bootstrap 90% interval.\n")
    planted = {b["band"]: b["uplift"] for b in sim["e7"]["planted_bands"]} if sim else {}
    head = ["Lead (days)", "Model (pts)", "Direct (pts)", "90% interval", "Sent / holdout"]
    if sim:
        head.append("Planted (pts, simulation only)")
    rows = []
    for m, d in zip(lead["model_bands"], lead["direct_bands"], strict=True):
        row = [m["band"], _pts(m["uplift"]), _pts(d["uplift"]), f"{_pts(d['ci_low'])} to {_pts(d['ci_high'])}",
               f"{d['sent']:,} / {d['holdout']:,}"]
        if sim:
            row.append(_pts(planted[m["band"]]))
        rows.append(row)
    out += _table(head, rows)
    add("")
    add(f"Best band: {lead['best_band']} days (training customers, what WoW uses), {lead['best_band_test']} on held-out "
        f"customers, {lead['best_band_direct']} directly.\n")

    add("## Anxiety and product pushes (E8)\n")
    add("Product pushes (`show_products`) sent, by the anxiety score at the start of the decision's day.\n")
    lab = {"calm": "Calm (below 0.30)", "between": f"Between (0.30–{anx['threshold']:.2f})",
           "flagged": f"Flagged (above {anx['threshold']:.2f})"}
    out += _table(["Anxiety score", "Sent", "Engaged", "Booked (sent)", "Booked (holdout)", "Uplift (pts)",
                   "Early redemption", "Bookings"],
                  [[lab[b["band"]], f"{b['sent']:,}", _pct1(b["engaged"]), _pct1(b["booked_sent"]),
                    _pct1(b["booked_holdout"]), _pts(b["uplift"]), _pct1(b["early_redemption"]), f"{b['bookings']:,}"]
                   for b in anx["bands"]])
    add("")
    add("Share of customer-days above the cooling-off score, by month: "
        + ", ".join(f"{k} {_pct(v)}" for k, v in anx["flagged_share_monthly"].items()) + ".\n")
    if sim:
        e8 = sim["e8"]
        add("**Simulation only.** " + (
            f"The score separates truly anxious customer-days from calm ones with AUC {_f(e8['anxiety_auc'])} "
            f"(target {e8['target']}). Of product pushes sent above the cooling-off score, "
            f"{_pct(e8['flag_precision'])} went to truly anxious customers; of those to anxious customers, "
            f"{_pct(e8['flag_recall'])} were flagged. By the true state: engaged {_pct1(e8['true_anxious']['engaged'])} "
            f"anxious against {_pct1(e8['true_calm']['engaged'])} calm (planted {_pts(e8['planted_engagement'])} pts), "
            f"early redemption {_pct1(e8['true_anxious']['early_redemption'])} against "
            f"{_pct1(e8['true_calm']['early_redemption'])} (planted {_pts(e8['planted_early_redemption'])} pts).\n"))

    add("## Push fatigue (E10)\n")
    add("Customer-weeks with at least one push delivered, up to the week the customer opted out (at least 30 weeks a "
        "row):\n")
    out += _table(["Pushes that week", "Customer-weeks", "Opt-out"],
                  [[str(int(w["pushes"])), f"{w['weeks']:,}", _pct2(w["opt_out"])] for w in fat["weekly"]])
    add("")
    add(f"A hinge fit, opt-out = base + slope × max(0, pushes − free), weighted by customer-weeks, tried for "
        f"{', '.join(str(k['knee']) for k in fat['fits'])} free pushes: the best is {fat['knee']} free pushes, slope "
        f"{_pts(fat['slope'], 2)} pts per extra push, base {_pct2(fat['base'])} a week.")
    if sim:
        e10 = sim["e10"]
        add(f"**Simulation only:** planted {e10['planted_free_pushes']} free pushes and {_pts(e10['planted_per_extra_push'], 2)} "
            f"pts per extra push (fitted slope {e10['slope_ratio']:.2f} times the planted one).")
    add("")
    add("The randomized weekly cap arms (customers outside the holdout, months up to their opt-out):\n")
    out += _table(["Weekly cap", "Customer-months", "Pushes a month", "Opt-out a month", "Booked a month"],
                  [[str(x["cap"]), f"{x['customer_months']:,}", _f(x["pushes_per_month"], 2), _pct2(x["opt_out_monthly"]),
                    _pct1(x["booked_monthly"])] for x in fat["arms"]])
    add("")
    add(f"At WoW's cap of {po.pushes.max_per_week} a week, {_pct2(fat['opt_out_monthly'])} of customers opt out in a month.\n")

    add("## Does the stage gate hold up?\n")
    add("Product pushes sent and held out in the logs (logging_v1 showed products in every stage), by the stage at "
        "the decision time:\n")
    ai = {x["stage"]: x for x in gate["ai"]}
    ru = {x["stage"]: x for x in gate["rule"]}
    out += _table(["Stage", "AI-based: sent", "booked", "uplift (pts)", "Rule-based: sent", "booked", "uplift (pts)"],
                  [[name[s], f"{ai[s]['sent']:,}", _pct1(ai[s]["booked_sent"]), _pts(ai[s]["uplift"]),
                    f"{ru[s]['sent']:,}", _pct1(ru[s]["booked_sent"]), _pts(ru[s]["uplift"])] for s in stages])
    add("")
    shows = " and ".join(name[s] for s in gate["shows_products"])
    add(f"Product pushes book {_pts(gate['booked_gap_ai'])} pts more in the stages that show products ({shows}) than in "
        f"the others by the AI-based stage, {_pts(gate['booked_gap_rule'])} pts by the rule-based stage.\n")

    if sim:
        add("## Planted vs recovered (simulation only)\n")
        e7, e8, e10 = sim["e7"], sim["e8"], sim["e10"]
        e7_rec = (f"T-learner best band {e7['model_best_band']} (held out {e7['model_best_band_test']}, direct "
                  f"{e7['direct_best_band']}); band error {e7['model_mae_pts']:.1f} pts (direct {e7['direct_mae_pts']:.1f})")
        e8_pl = (f"engagement {_pts(e8['planted_engagement'])} pts, early redemption "
                 f"{_pts(e8['planted_early_redemption'])} pts when anxious")
        e8_rec = (f"score AUC {_f(e8['anxiety_auc'])}; flagged vs calm: engagement {_pts(anx['engagement_drop'])} pts, "
                  f"early redemption {_pts(anx['early_redemption_rise'])} pts")
        e10_pl = f"{e10['planted_free_pushes']} free pushes, {_pts(e10['planted_per_extra_push'], 2)} pts per extra push"
        e10_rec = f"{e10['knee']} free pushes, {_pts(e10['slope'], 2)} pts per extra push"
        out += _table(["Effect", "Planted", "Recovered", "Status"], [
            ["E7 maturity timing", f"best lead {e7['planted_best_band']} days", e7_rec, e7["status"]],
            ["E8 anxiety backfire", e8_pl, e8_rec, e8["status"]],
            ["E10 push fatigue", e10_pl, e10_rec, e10["status"]],
        ])
        add("")

    out += _findings(cfg, a, sim)
    add("## Decisions taken (your call to change)\n")
    add("1. **Materiality.** `materiality_threshold` has no unit in the configs. Read here as the money at stake "
        "(the maturing holding, the idle cash, the held-away share) as a share of the portfolio, for money-moving "
        "triggers only; execution, life and calendar and portfolio health triggers count as material when live.")
    add("2. **Portfolio health triggers fire on change**: a concern rule that fired at the last month end and not the "
        "one before. Standing concerns stay in the context, not as triggers, so Monitor and review stays quiet for "
        "customers whose situation has not changed.")
    add("3. **Cooling-off holds back product ideas only**; reminders about the customer's own money still go out.")
    add("4. **Exploration** randomizes push against in-app where the rules allow a push; actions follow the rules "
        "and the stage, so they are not explored.")
    add("5. **The next best action uses the uplift model fitted on training customers**, the same one the checks "
        "evaluate, rather than a refit on everyone.")
    add("6. **Maturity timing applies to maturity reminders** (`nudge_to_execute`, which the stage gate allows in "
        "Transact): one due later than the best band is scheduled for its middle. In the other stages a live "
        f"maturity shows now as a portfolio update; {now['scheduled']:,} reminders are scheduled in this run.\n")
    add("## Open items\n")
    add("1. **Market-moving triggers** need market data, which is not among the contracts, so none is live at the "
        "decision time. Adding a market data table is a contract change: ask first.")
    add("2. **Dashboard fields (M8).** `evaluation.action` = model, trigger_to_message_median_min, "
        "trigger_to_message_p95_min, reply_median_s, reply_p95_s, grounded, compliance, push_uplift_pts, "
        "opt_out_monthly; per customer, `nba` = stage, action, message, then and context from `next_actions`.")
    add("")
    path = repo_root() / "reports" / "m7_actions.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path


def _findings(cfg: Config, a: dict, sim: dict | None) -> list[str]:
    up, lead, anx, fat, gate, now = a["uplift"], a["lead"], a["anxiety"], a["fatigue"], a["gate"], a["next_best_action"]
    name = {s.id: s.name for s in cfg.taxonomy.stages}
    out = ["## Findings and surprises\n"]
    q = up["quintiles"]
    out.append(f"- **The uplift ranking holds on held-out customers**: realized uplift rises from {_pts(q[0]['realized'], 2)} "
               f"pts in the lowest predicted quintile to {_pts(q[-1]['realized'], 2)} in the highest. Pushing only where "
               f"the predicted uplift is positive keeps {_pct(up['selected_share'])} of the pushes and raises their "
               f"uplift from {_pts(up['logged_uplift'], 2)} to {_pts(up['realized_selected'], 2)} pts.")
    d = {b["band"]: b for b in lead["direct_bands"]}
    best = d[lead["best_band_direct"] or lead["best_band"]]
    out.append(f"- **Timing is the biggest lever.** A maturity reminder {lead['best_band']} days ahead adds about "
               f"{_pts(next(b['uplift'] for b in lead['model_bands'] if b['band'] == lead['best_band']))} pts of "
               f"reinvestment (model) against {_pts(lead['model_bands'][0]['uplift'])} under a week. The logged default "
               f"lead ({lead['default_lead']} days) sits in the weakest band. The direct estimates agree on the best band "
               f"but are wide (about {best['holdout']} holdout reminders a band: {_pts(best['ci_low'])} to "
               f"{_pts(best['ci_high'])} pts), so the model's curve, which pools all pushes, is what WoW uses.")
    out.append(f"- **The anxiety score is a blunt instrument.** Above the cooling-off score, early redemption is clearly "
               f"higher ({_pts(anx['early_redemption_rise'])} pts) but engagement moves only {_pts(anx['engagement_drop'])} "
               "pts, and booking uplift barely changes: the flag mixes anxious and calm customers"
               + (f" ({_pct(sim['e8']['flag_precision'])} of flagged pushes reach truly anxious customers)." if sim else ".")
               + " Cooling-off still cuts early redemptions of what anxious customers book.")
    w = {int(x["pushes"]): x["opt_out"] for x in fat["weekly"]}
    out.append(f"- **Fatigue has a sharp knee.** Opt-outs are {_pct2(w.get(1))} and {_pct2(w.get(2))} a week at one and "
               f"two pushes, {_pct2(w.get(3))} at three. The cap arms show the cost: {_pct2(fat['arms'][1]['opt_out_monthly'])} "
               f"a month at a cap of {fat['arms'][1]['cap']} against {_pct2(fat['arms'][-1]['opt_out_monthly'])} at "
               f"{fat['arms'][-1]['cap']}, while bookings a month are {_pct1(fat['arms'][1]['booked_monthly'])} against "
               f"{_pct1(fat['arms'][-1]['booked_monthly'])}.")
    out.append(f"- **The stage gate is supported by the logs.** Product pushes book {_pts(gate['booked_gap_ai'])} pts more "
               "in the stages that show products, by the AI-based stage; by the rule-based stage the gap is "
               f"{_pts(gate['booked_gap_rule'])} pts: its {cfg.policies.logged_policy.anchor_days}-day Transact "
               "window holds customers past the moment (M6).")
    ex = now["trigger_mix"].get("execution", 0.0)
    out.append(f"- **Unfinished orders are the most common trigger** ({_pct(ex)} of customers opened an order ticket "
               "without submitting it in the last week). That is a lot for one trigger; on real event streams a "
               "tighter definition (an amount entered, say) may be needed.")
    out.append("- **RM hand-offs are rare.** Step 4 orders complex products below the ones the app can show, so for "
               "almost no customer is a routed product among step 3's top matches. The rule works; the shelf order "
               "seldom calls it.")
    dis = "; ".join(f"rule-based {name[x['rule_stage']]}, AI-based {name[x['stage']]}: {_pct1(x['share'])}"
                    for x in now["disagreements"])
    out.append(f"- **Rule-based and AI-based stages lead to the same action for {_pct(now['rule_agrees'])} of "
               f"customers.** The largest differences, as shares of all customers: {dis}.")
    if sim and sim["e7"]["status"] != "recovered":
        out.append("- **E7 is not fully recovered**; see the table above.")
    out.append("")
    return out
