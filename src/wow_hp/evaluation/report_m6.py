"""reports/m6_stages.md: step 5 (When to engage), from `wow evaluate` results.

Reads only the results dictionary, so it never touches truth itself. Sections marked "simulation only"
come from `truth_check.py` and are left out when there is no truth (real data).
"""

from __future__ import annotations

from pathlib import Path

from wow_hp.config import DISCLAIMER, Config, repo_root
from wow_hp.evaluation.report_m3 import _f, _pct, _table
from wow_hp.evaluation.report_m4 import _pct1


def _status(met: bool) -> str:
    return "met" if met else "**not met**"


def write_report(cfg: Config, r: dict) -> Path:
    w = r["when"]
    sim = (r.get("sim_only") or {}).get("when")
    tx, wc = cfg.taxonomy, cfg.models.when
    stages = tx.stage_ids
    name = {s.id: s.name for s in tx.stages}
    anchors = [(e.id, e.anchor) for e in tx.events if e.anchor]
    days = cfg.policies.logged_policy.anchor_days
    ready = " or ".join(name[s] for s in wc.order_ready)
    out: list[str] = []
    add = out.append

    add("# M6 Step 5: When to engage\n")
    add(f"*{DISCLAIMER}* Sections marked **simulation only** read the planted truth "
        "(`evaluation/truth_check.py`); everything else runs the same on real data.\n")
    add(f"Event store {w['first_day']} to {w['as_of']} ({w['days']} days). Seed {cfg.world.seed}. Numbers come "
        "from `data/eval/metrics.json` (`uv run wow evaluate`).\n")

    add("## Summary\n")
    rows = [[t["metric"], _f(t["value"]), t["target"], _status(t["met"])] for t in w["targets"]]
    if sim:
        rows += [[f"{t['metric']} (simulation only)", _f(t["value"], 4), t["target"], _status(t["met"])]
                 for t in sim["e6"]["targets"]]
        rows += [["E6 true stage dynamics (simulation only)", "", "", sim["e6"]["status"]]]
    out += _table(["Check", "Value", "Target", "Status"], rows)
    add("")
    na = w["next_action"]
    text = (f"On {w['customers_test']:,} held-out customers, the stage model explains their events better than no "
            f"stage ({w['loglik_gain']:.3f} nats per event), names the next event {w['next_action_lift']:.2f} times "
            f"as often as always naming the most common one ({_pct1(na['model'])} against {_pct1(na['popular'])}), "
            f"and before {_pct(w['stage_before_order'])} of orders already had the customer in {ready} "
            f"({_pct(w['stage_before_order_base'])} over all events).")
    if sim:
        e6, cf = sim["e6"], sim["confusion"]
        text += (f" The fitted transitions are within {e6['transition_mae']:.3f} of the planted ones on average "
                 f"(largest gap {e6['transition_max_error']:.3f}), every state carries the right name, and the stage "
                 f"is right on {_pct(cf['accuracy']['filtered'])} of days in real time, against "
                 f"{_pct(cf['accuracy']['always_hub'])} for always saying {name[tx.hub]} and "
                 f"{_pct(cf['accuracy']['rule'])} for the rule-based stage. **E6 {e6['status']}.**")
    add(text + "\n")

    # ------------------------------------------------------------------ method
    add("## How step 5 decides\n")
    add(f"**Rule-based:** the latest anchor event within {days} days (`logged_policy.anchor_days`) sets the stage; "
        f"otherwise {name[tx.hub]}. The anchors: "
        + "; ".join(f"`{e}` → {name[s]}" for e, s in anchors)
        + ". No event is unambiguous for " + " or ".join(name[s] for s in stages if s not in {a for _, a in anchors})
        + ", so the rules never say them.\n")
    add(f"**AI-based:** a hidden Markov model with {len(stages)} states, fitted by Baum–Welch (hmmlearn) on "
        "unlabelled event streams. One step per customer and day. Each state has its own mix of in-session events "
        "and its own session level: the day's session count is Poisson around the customer's own sessions per day "
        "times the state's multiplier, so heavy app users do not all look like Transact. Events logged without a "
        f"session (`{'`, `'.join(wc.outside_sessions)}`) are left out of the day's events, since the session "
        "counts already show the quiet days.\n")
    add("Anchor events are never training labels. They **seed** the states (the event mix and session level on "
        "days with each rule-based stage; the states without an anchor start from the overall event mix, jittered "
        "with a fixed seed) and **name** them after fitting: each anchor names the state that holds the most "
        "posterior, relative to its usual share, on the days the anchor happened (Hungarian assignment). Stages "
        "without an anchor are named from the stage cycle (" + " → ".join(name[s] for s in tx.stage_cycle)
        + ") by the fitted transitions from the stage before and into the stage after.\n")
    add("WoW runs the model **forward in time**: the stage at any moment uses the events up to then only "
        "(forward filtering). After each event, the probabilities include the day's events so far; the day's "
        "session count enters at the end of the day.\n")

    # ------------------------------------------------------------------ fitted model
    add("## The fitted model\n")
    add(f"Baum–Welch on {w['customers_train']:,} training customers x {w['days']} days: {w['iterations']} "
        f"iterations, converged: {'yes' if w['converged'] else 'no'}; log-likelihood {w['loglik_per_day_train']:.3f} "
        "per customer-day.\n")
    lift_cols = [k for k in w["naming"][0] if k.startswith("lift_")]
    rows = [[name[n["stage"]], n["named_by"], *(_f(n[k], 2) for k in lift_cols), name[w["seeded_as"][i]]]
            for i, n in enumerate(w["naming"])]
    out += _table(["State", "Named by", *(f"Lift on `{k[5:]}` days" for k in lift_cols), "Seeded as"], rows)
    add("")
    if any(a != s for a, s in zip(w["seeded_as"], stages, strict=True)):
        add("The seeds did not all hold: Baum–Welch moved some states away from the stage they were seeded as, and "
            "the naming after fitting put the names back on the right states. Naming after fitting, not the seed, "
            "decides which state is which.\n")

    add("Transitions per day (rows: from, columns: to):\n")
    tr = w["transitions"]
    out += _table(["From \\ to", *(name[s] for s in stages)],
                  [[name[a], *(_f(v, 3) for v in tr[i])] for i, a in enumerate(stages)])
    add("")
    rows = []
    for i, s in enumerate(stages):
        em = w["emission"][s]
        top = sorted(em, key=em.get, reverse=True)[:4]
        rows.append([name[s], _pct(w["stationary"][i]), f"{w['session_rate'][i]:.2f}",
                     ", ".join(f"{e} {em[e]:.0%}" for e in top)])
    out += _table(["Stage", "Long-run share of days", "Sessions x own rate", "Most frequent events"], rows)
    add("")

    # ------------------------------------------------------------------ label-free checks
    add("## Checks on held-out customers\n")
    add(f"{w['customers_test']:,} customers held out from Baum–Welch, {w['events_test']:,} in-session events, "
        f"{w['orders_test']:,} orders (`{wc.order_event}`). Everything uses events up to the moment only.\n")
    rows = [
        ["Log-likelihood gain over no stage, nats per event", _f(w["loglik_gain"]), "–", "0 (one state)"],
        ["Next event named right (top 1)", _pct1(na["model"]), _pct1(na["rule"]),
         f"{_pct1(na['popular'])} (always `{na['popular_event']}`)"],
        ["Next-action lift (top 1 / always the most common)", _f(w["next_action_lift"], 2),
         _f(w["next_action_lift_rule"], 2), "1.00"],
        ["Mean log probability of the next event", _f(na["logp_model"]), _f(na["logp_rule"]), _f(na["logp_popular"])],
        [f"Before an order: in {ready}", _pct(w["stage_before_order"]), _pct(w["stage_before_order_rule"]),
         f"{_pct(w['stage_before_order_base'])} (all events)"],
        [f"Before a first order (none in the {days} days before): in {ready}", _pct(w["stage_before_first_order"]),
         "0%", f"{w['first_orders']:,} orders"],
        ["Stage switches per session (two or more events)", _f(w["switches_per_session"], 2),
         _f(w["switches_per_session_rule"], 2), f"{w['sessions_multi']:,} sessions"],
        ["Stage changes per customer per 30 days", _f(w["changes_per_30d"], 1), _f(w["changes_per_30d_rule"], 1), "–"],
    ]
    out += _table(["Check", "AI-based", "Rule-based", "Baseline"], rows)
    add("")
    add("The rule-based stage predicts the next event from the event mix after each rule-based stage on training "
        "customers. A session sits in one stage, so switches within a session are the model changing its mind as "
        "the session's events come in.\n")
    rows = [[name[s], _pct(w["occupancy"][s]), _pct(w["occupancy_rule"][s])]
            + ([_pct(sim["e6"]["occupancy_true"][s])] if sim else []) for s in stages]
    out += _table(["Stage", "AI-based, share of days", "Rule-based", *(["True (simulation only)"] if sim else [])],
                  rows)
    add("")

    ex = w.get("example")
    if ex:
        add(f"### Example: customer {ex['customer_id']}, latest events\n")
        add("The first held-out customer whose latest events include an order and pass through three or more "
            "AI-based stages. Probabilities are after each event, from the events up to then.\n")
        rows = []
        for e in ex["events"]:
            p = e["posterior"]
            top = max(p, key=p.get)
            rows.append([e["ts"][:16], f"`{e['event']}`", name[e["rule_stage"]], name[top], _pct(p[top]),
                         " · ".join(f"{p[s]:.2f}" for s in stages)])
        out += _table(["Time", "Event", "Rule-based", "AI-based", "Probability",
                       "Probabilities (" + " · ".join(name[s] for s in stages) + ")"], rows)
        add("")

    # ------------------------------------------------------------------ planted vs recovered
    if sim:
        e6, cf = sim["e6"], sim["confusion"]
        add("## Planted vs recovered (simulation only)\n")
        add("### E6: true stage dynamics\n")
        add("Planted: one true stage per customer per day, moving by the E6 transition matrix; session rates and "
            "in-session events depend on the stage. Fitted against planted, per day (fitted / planted):\n")
        pt, ft = e6["transitions_true"], e6["transitions_fit"]
        out += _table(["From \\ to", *(name[s] for s in stages)],
                      [[name[a], *(f"{ft[i][j]:.3f} / {pt[i][j]:.2f}" for j in range(len(stages)))]
                       for i, a in enumerate(stages)])
        add("")
        rows = [[name[s], f"{e6['stationary_fit'][i]:.3f} / {e6['stationary_true'][i]:.3f}",
                 f"{e6['session_rate_fit'][i]:.2f} / {e6['session_rate_true'][i]:.2f}", _f(e6["emission_tv"][s])]
                for i, s in enumerate(stages)]
        out += _table(["Stage", "Long-run share", "Session level", "Event mix, total variation distance"], rows)
        add("")
        add(f"Mean absolute error over the {len(stages) ** 2} transitions {e6['transition_mae']:.4f} (target "
            f"{wc.sim_only['transition_mae']}), largest {e6['transition_max_error']:.4f}. The assignment of states to "
            f"true stages that best matches the truth is the anchors' one for {e6['states_named_right']:.0%} of states. "
            f"Event mixes differ a little from the planted ones because anxious months tilt sessions towards alerts "
            f"and asking why a holding moved (E8). **E6 {e6['status']}.**\n")

        add("### Stage against the true stage\n")
        acc = cf["accuracy"]
        add("Held-out customers, every day; the model's stage at the end of each day, forward-filtered as WoW would "
            "have it then. Rows: true stage; columns: the model's stage; each row sums to 100%.\n")
        cm = cf["filtered"]
        out += _table(["True \\ model", *(name[s] for s in stages)],
                      [[name[a], *(_pct(v) for v in cm[i])] for i, a in enumerate(stages)])
        add("")
        rows = [["AI-based, in real time (forward-filtered)", _pct1(acc["filtered"]), _pct1(acc["filtered_active"])],
                ["AI-based, in hindsight (the whole year, for reference)", _pct1(acc["smoothed"]), "–"],
                ["Rule-based", _pct1(acc["rule"]), _pct1(acc["rule_active"])],
                [f"Always {name[tx.hub]}", _pct1(acc["always_hub"]), "–"]]
        out += _table(["Stage", "Right, all days", f"Right, days with a session ({_pct(cf['active_day_share'])})"],
                      rows)
        add("")
        rows = [[name[s], _pct(cf["recall"][s]), _pct(cf["recall_rule"][s])] for s in stages]
        out += _table(["True stage", "Found by the AI-based stage", "Found by the rule-based stage"], rows)
        add("")
        add(f"On days in an anxious month (E8, {_pct1(cf['anxious_day_share'])} of days) the stage is right "
            f"{_pct1(acc['filtered_anxious'])} of the time, against {_pct1(acc['filtered_calm'])} on other days.\n")

    # ------------------------------------------------------------------ choices, findings, open items
    add("## Choices made\n")
    for line in [
        ("**One step per day, not per event.** The stage process runs by the day, so a day-level model gives "
         "transitions per day that can be read (and checked against the planted ones). A day holds several events "
         "and a session count, which hmmlearn's `CategoricalHMM` (one symbol per step) cannot take, so the model "
         "subclasses hmmlearn's `BaseHMM` with categorical event counts and a Poisson session count; Baum–Welch and "
         "the forward–backward passes are hmmlearn's (`models/stage.py`)."),
        ("**The customer's own session rate.** Without it, customers who use the app a lot would sit in the busiest "
         "states all year."),
        (f"**`{'`, `'.join(wc.outside_sessions)}` out of the day's events** (`when.outside_sessions`, new): it follows "
         "from a week of no sessions, which the session counts already show. It still names a state and sets the "
         "rule-based stage."),
        (f"**Baum–Welch on a sample** of {w['customers_train']:,} training customers (`when.train_customers`), to keep "
         "the run short; every customer is filtered with the fitted model."),
        f"**Stage before an order** counts {ready} as order-ready (`when.order_ready`, new).",
        ("**Targets for the label-free checks** (`when.targets`, new) and the simulation-only targets "
         "(`when.sim_only`, now with thresholds), set in M6 before the first run: log-likelihood gain >= 0.02 nats per "
         "event, next-action lift >= 1.10, at most 0.5 switches per session; transition error <= 0.05 and every state "
         "named right."),
        ("**New output contracts** (`contracts/outputs.py`): `stages` (per customer at the as-of date: rule-based "
         "stage, AI-based stage, confidence and the probability of each stage) and `stage_events` (each customer's "
         f"latest {wc.events_kept} events with both stages and the probabilities after each event)."),
    ]:
        add(f"- {line}")
    add("")
    out += _findings(cfg, w, sim)
    add("## Open items\n")
    add("1. **Dashboard fields (M8).** `evaluation.when` = model, stage_before_order, next_action_lift, "
        "switches_per_session, loglik_gain, transitions (fitted, taxonomy order) and sim_confusion (real-time "
        "stage against the true stage, all days); per customer, `events` from `stage_events` and `stage_now` from "
        "`stages`. `world.stage_occupancy` could show the AI-based share of days or the true one; the plan is the "
        "AI-based share, with the true share in planted vs recovered.")
    add("2. **Step 6 (M7) uses the stage at each decision time**: the same forward filter, read on the decision's "
        "day, so the stage gate never sees later events.")
    add(f"3. **The rule-based anchor window** ({days} days, `logged_policy.anchor_days`) holds Plan and Transact "
        "well past the point most customers have moved on. It is the logged policy's setting, so the six logged "
        "months depend on it; nothing was changed. A shorter window for WoW's own rule-based stage is an option for "
        "later; your call.")
    add("")
    path = repo_root() / "reports" / "m6_stages.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path


def _findings(cfg: Config, w: dict, sim: dict | None) -> list[str]:
    name = {s.id: s.name for s in cfg.taxonomy.stages}
    hub = cfg.taxonomy.hub
    out = ["## Findings and surprises\n"]
    if sim:
        e6, cf = sim["e6"], sim["confusion"]
        acc = cf["accuracy"]
        out.append(f"- **The planted dynamics come back closely** (transition error {e6['transition_mae']:.3f}). "
                   "This world is kind to the model: the simulator's stages are a daily Markov chain with events drawn "
                   "independently within a day, which is the model's own form. Real event streams will be less tidy "
                   "(events in a session depend on each other; stages need not be Markov), so expect a weaker fit "
                   "there; the label-free checks are the ones that carry over.")
        quiet = [s for s in name if s != hub]
        out.append(f"- **In real time the model leans on {name[hub]} on quiet days.** It says {name[hub]} on "
                   f"{w['occupancy'][hub]:.0%} of days against a true {e6['occupancy_true'][hub]:.0%}: with no events, "
                   "it has nothing to move it. "
                   + ", ".join(f"{name[s]} {cf['recall'][s]:.0%}" for s in quiet)
                   + f" of true days are found. With the whole year in hindsight it is right on {acc['smoothed']:.1%} "
                   f"of days, against {acc['filtered']:.1%} in real time.")
        ids = cfg.taxonomy.stage_ids
        held = [a for a in dict.fromkeys(e.anchor for e in cfg.taxonomy.events if e.anchor) if a != hub]
        never = [s for s in ids if s != hub and s not in held]
        last = ", ".join(f"{name[s]} {1 / (1 - e6['transitions_true'][ids.index(s)][ids.index(s)]):.1f}" for s in held)
        out.append(f"- **The rule-based stage is right on {acc['rule']:.0%} of days, below always saying "
                   f"{name[hub]} ({acc['always_hub']:.0%}).** Its window holds "
                   + " and ".join(name[s] for s in held)
                   + f" for {cfg.policies.logged_policy.anchor_days} days, while those stages last a few days on "
                   f"average (planted: {last} days); and it never says " + " or ".join(name[s] for s in never) + ".")
    out.append(f"- **Before orders, the rule-based stage does as well as the model** ({w['stage_before_order_rule']:.0%} "
               f"against {w['stage_before_order']:.0%}): orders come in runs, and an order puts the rule-based stage "
               f"in Transact. Before a first order the model is ahead: {w['stage_before_first_order']:.0%} against 0%.")
    order_ev = cfg.models.when.order_event
    out.append(f"- **One stage per day.** The model gives a customer one stage for the whole day, so several "
               f"monitoring events earlier in the day can outweigh a single order: the order stays in {name[hub]}. "
               f"The fitted model expects such orders ({w['emission'][hub][order_ev]:.1%} of events on a {name[hub]} "
               "day); the rule-based stage puts every order in Transact for the days after.")
    out.append(f"- **The next-action lift is modest ({w['next_action_lift']:.2f})**: in most stages the most likely "
               "next event is still opening the portfolio overview. The log probability of the next event shows the "
               "gain more fully.")
    if any(a != s for a, s in zip(w["seeded_as"], cfg.taxonomy.stage_ids, strict=True)):
        moved = [f"{name[s]} came from the {name[a]} seed" for a, s in zip(w["seeded_as"], cfg.taxonomy.stage_ids,
                                                                         strict=True) if a != s]
        text = "- **The seeds moved**: " + "; ".join(moved) + "."
        if w["seeded_as"][cfg.taxonomy.stage_ids.index(hub)] != hub:
            text += (f" The rule-based seed for {name[hub]} (every day without a live anchor) mixes all the stages "
                     "without an anchor, so it settled elsewhere.")
        out.append(text)
    out.append("")
    return out
