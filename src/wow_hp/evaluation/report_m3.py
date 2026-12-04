"""reports/m3_models.md: steps 1–2 (Who you are, What matters to you), from `wow evaluate` results.

Reads only the results dictionary, so it never touches truth itself. Sections marked "simulation only"
come from `truth_check.py` and are left out when there is no truth (real data).
"""

from __future__ import annotations

from pathlib import Path

from wow_hp.config import DISCLAIMER, Config, repo_root


def _f(x, nd: int = 3) -> str:
    return "–" if x is None else f"{x:.{nd}f}"


def _pct(x) -> str:
    return "–" if x is None else f"{x:.0%}"


def _table(head: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(r) + " |" for r in rows)]


def write_report(cfg: Config, r: dict) -> Path:
    who, mat = r["who"], r["matters"]
    sim = r.get("sim_only")
    sw, sm = (sim or {}).get("who"), (sim or {}).get("matters")
    out: list[str] = []
    add = out.append

    add("# M3 Steps 1–2: segments, goals and concerns\n")
    add(f"*{DISCLAIMER}* Sections marked **simulation only** read the planted truth "
        "(`evaluation/truth_check.py`); everything else runs the same on real data.\n")
    add(f"As of {who['as_of']}, {who['customers']:,} customers. Seed {cfg.world.seed}. "
        "Numbers come from `data/eval/metrics.json` (`uv run wow evaluate`).\n")

    add("## Summary\n")
    rows = [[f"Step 1 {t['metric']}", _f(t["value"]), t["target"], "met" if t["met"] else "**not met**"]
            for t in who["targets"]]
    rows += [[f"Step 2 {t['metric']}", _f(t["value"]), t["target"], "met" if t["met"] else "**not met**"]
             for t in mat["targets"]]
    if sim:
        rows.append(["Step 1 adjusted Rand vs truth (simulation only)", _f(sw["ari_vs_truth"]), sw["target"],
                     "met" if sw["met"] else "**not met**"])
        lo = min(e["ai_recall"] for e in sm["e5"] if e["ai_recall"] is not None)
        rows.append(["E5 unstated goals found, lowest goal (simulation only)", _f(lo), sm["e5_target"],
                     sm["e5_status"]])
    out += _table(["Check", "Value", "Target", "Status"], rows)
    add("")
    missed = [t["metric"] for t in who["targets"] + mat["targets"] if not t["met"]]
    if missed:
        add(f"Not met: {', '.join(missed)}. See the findings below; nothing in the simulator was changed to "
            "move these numbers.\n")

    # ------------------------------------------------------------------ step 1
    add("## Step 1, Who you are\n")
    add("**Rule-based:** tier, life stage and the main holding, as the RM tool shows them "
        "(`models.yaml: who.rule_based`). **AI-based:** "
        f"{who['model']} on {_inputs(cfg)}. "
        "Counts enter as log(1 + x), the product mix (nine L1 shares) as its first "
        f"{cfg.models.who.mix_components} principal components, and every input is standardized. "
        "No labels are used. Segments are then named without labels: each segment's average profile is "
        "scored against the business description in `who.names` and names are matched one to one.\n")
    b = who["baseline"]
    rows = [["Silhouette", _f(who["silhouette"]), _f(b["silhouette"]), cfg.models.who.targets["silhouette"]],
            ["Month-on-month stability", _f(who["stability"]), _f(b["stability"]),
             cfg.models.who.targets["month_on_month_stability"]],
            ["Smallest segment share", _f(who["smallest_share"]), _f(b["smallest_share"]),
             cfg.models.who.targets["smallest_segment_share"]],
            ["Separation (closest centres, in within-segment spreads)", _f(who["separation"], 2),
             _f(b["separation"], 2), "–"],
            ["Mean membership probability of the assigned segment", _f(who["membership_conf_mean"]), "–", "–"]]
    if sim:
        rows += [["Adjusted Rand vs truth (simulation only)", _f(sw["ari"]["ai"]), _f(sw["ari"]["baseline"]),
                  sw["target"]],
                 ["Named segment = true segment (simulation only)", _pct(sw["named_agreement"]),
                  _pct(sw["named_agreement_baseline"]), "–"]]
    out += _table(["Check", "Gaussian mixture", "k-means baseline", "Target"], rows)
    add("")
    add("Stability refits the model at each month end and matches consecutive fits by overlap: "
        + ", ".join(f"{p['to']} {p['kept']:.1%}" for p in who["stability_pairs"]) + ".\n")

    add("### Segment profiles\n")
    p = who["profiles"]
    cols = ["self_direction_share", "trades_per_month", "app_sessions_week", "rm_contacts_month",
            "family_spend_share", "mix_deposits", "mix_equities", "age", "has_rm"]
    idx = [p["columns"].index(c) for c in cols]
    head = ["AI-based segment", "Share", *(["True share (sim only)"] if sim else []), "Self-direction", "Trades/month",
            "Sessions/week", "RM contacts/month", "Family spend", "Deposits", "Equities", "Age", "Has an RM"]
    rows = []
    for s, vals in zip(p["segments"], p["values"], strict=True):
        row = [s, _pct(who["segment_share"][s])]
        if sim:
            row.append(_pct(sw["true_share"][s]))
        row += [_f(vals[i], 2) for i in idx[:-2]] + [f"{vals[idx[-2]]:.0f}", _pct(vals[idx[-1]])]
        rows.append(row)
    ov = p["overall"]
    rows.append(["All", "100%", *(["100%"] if sim else []), *[_f(ov[i], 2) for i in idx[:-2]],
                 f"{ov[idx[-2]]:.0f}", _pct(ov[idx[-1]])])
    out += _table(head, rows)
    add("")

    add("### Covariance and inputs (label-free choices)\n")
    rows = [[c["covariance"] + (" (chosen)" if c["chosen"] else ""), _f(c["silhouette"]), f"{c['bic']:,.0f}",
             _pct(c["smallest_share"])] for c in who["covariance_compared"]]
    out += _table(["Covariance", "Silhouette", "BIC", "Smallest segment"], rows)
    add("")
    add("Full and diagonal covariance win on BIC but put whole components on the spikes at zero in the "
        "count features (no trades, no RM contact), so their segments do not separate (silhouette below 0.1). "
        "Tied covariance was chosen on silhouette, without looking at the truth.\n")
    rows = [["chosen inputs", _f(who["silhouette"]), _pct(who["smallest_share"]),
             *([_f(sw["ari"]["ai"])] if sim else [])]]
    rows += [[v["variant"], _f(v["silhouette"]), _pct(v["smallest_share"]),
              *([_f(sw["ari"].get(v["variant"]))] if sim else [])] for v in who["variants"]]
    out += _table(["Inputs", "Silhouette", "Smallest segment", *(["ARI vs truth (sim only)"] if sim else [])], rows)
    add("")

    add("### Rule-based segment\n")
    rb = cfg.models.who.rule_based
    add("Life stage, first match wins: " + "; ".join(
        f"{s.name}" + (f" (age {s.min_age}+)" if s.min_age is not None else "")
        + (f" (up to {s.max_age})" if s.max_age is not None else "")
        + (f" ({s.min_dependants}+ dependants)" if s.min_dependants is not None else "")
        for s in rb.life_stages) + f". Main holding: the largest L1 class at {rb.main_holding_share:.0%} or more "
        "of holdings, otherwise Diversified. Example: “Premier · Family · Equities”.\n")
    if sim:
        add(f"Simulation only: {sw['rule_segments']} distinct rule-based segments; adjusted Rand vs the true "
            f"behavioural segment {sw['ari']['rule']:.3f} (life stage alone {sw['ari']['life_stage']:.3f}). "
            "Tier and life stage describe the customer but not how they behave; that is what the AI-based "
            "segment adds.\n")
        add("### AI-based vs true segment (simulation only)\n")
        cm = sw["confusion"]
        rows = [[a, *[f"{v:,}" for v in vals]] for a, vals in zip(cm["rows_ai"], cm["values"], strict=True)]
        out += _table(["AI-based \\ true", *cm["cols_truth"]], rows)
        add("")

    # ------------------------------------------------------------------ step 2
    add("## Step 2, What matters to you\n")
    sp = mat["split"]
    add("**Rule-based:** the concern rules in `taxonomy.yaml`, evaluated on `concerns_rule`. **AI-based:** "
        f"{mat['model']}, on {mat['features']} inputs per customer: who they are, 90-day behaviour, what the "
        "rules read and the rule results, holdings (L1 mix, a retirement plan held, age over "
        f"{cfg.models.matters.pension.older_than} with no pension), app events by type, and keyword text features "
        f"from avatar asks and RM notes over {cfg.models.matters.text_window_days} days.\n")
    add(f"Goal models learn from stated goals: {sp.get('train', 0):,} fact-finds train them (scores out of fold), "
        f"{sp.get('test', 0):,} are held out for the checks, and {sp.get('unlabelled', 0):,} customers have no "
        f"fact-find. Inputs that only a fact-find fills are left out ({', '.join(mat['fact_find_only_inputs'])}): "
        "with them the model would learn “has a fact-find” and fail on everyone else.\n")

    add(f"### Goals on held-out fact-finds (threshold {mat['threshold']})\n")
    nt = {x["goal"]: x for x in mat["without_text"]["per_goal"]}
    rows = [[g["goal"], _pct(g["prevalence"]), _f(g["precision"]), _f(g["recall"]), _f(g["auc"]),
             _f(g["calibration_error"]), _f(nt[g["goal"]]["precision"]), _f(nt[g["goal"]]["recall"])]
            for g in mat["per_goal"]]
    out += _table(["Goal", "Stated", "Precision", "Recall", "AUC", "Calibration error", "Precision without text",
                   "Recall without text"], rows)
    add("")
    add(f"Calibration error pooled over goals: {mat['calibration_error']:.3f} "
        f"(without text {mat['without_text']['calibration_error']:.3f}). Coverage, at least one goal shown "
        f"(stated or AI-based): {mat['coverage']:.1%} of customers; {mat['coverage_without_fact_find']:.1%} of "
        "customers without a fact-find, where only the AI-based model can show goals.\n")

    if sim:
        add("### Goals for customers without a fact-find (simulation only)\n")
        add("The models never saw these customers' goals. Baseline: a goal shown when one of its rule-based "
            "concerns fires (rules see concerns, never goals).\n")
        rows = [[g["goal"], _pct(g["prevalence"]), _f(g["ai"]["precision"]), _f(g["ai"]["recall"]),
                 _f(g["ai_calibration_error"]), _f(g["rule_implied"]["precision"]), _f(g["rule_implied"]["recall"])]
                for g in sm["goals_without_fact_find"]]
        out += _table(["Goal", "True share", "AI-based precision", "AI-based recall", "AI-based calibration error",
                       "Rule-implied precision", "Rule-implied recall"], rows)
        add("")
        add("### E5: goals visible only in behaviour (simulation only)\n")
        add("Customers without a fact-find who hold the goal only because of a behavioural signal "
            "(no linked concern present).\n")
        rows = [[e["goal"], ", ".join(e["signals"]), f"{e['customers']:,}", _pct(e["ai_recall"]),
                 _pct(e["rule_recall"])] for e in sm["e5"]]
        out += _table(["Goal", "Signal", "Customers", "Found by the AI-based model", "Found by rules"], rows)
        add("")
        add(f"E5 status: **{sm['e5_status']}** (target: AI-based recall {sm['e5_target']} for every E5 goal, "
            "and above the rules).\n")

    add("### Concerns\n")
    add("Concerns have no labels. Each concern model learns from a weak label: the rule's result where all its "
        "inputs are on file, or, for the three concerns with no rule, a keyword mention (its own mention count "
        "is left out of its inputs). “Judged” is the share of customers whose weak label is known.\n")
    rows = [[c["concern"], c["weak_label"], _pct(c["judged_share"]), _pct(c["rule_share"]), _pct(c["ai_share"]),
             _pct(c["mention_share"]), _f(c["auc_vs_weak_label"])] for c in mat["concerns"]]
    out += _table(["Concern", "Weak label", "Judged", "Rule-based shows", "AI-based shows", "Mentioned",
                   "AUC vs weak label"], rows)
    add("")
    if sim:
        add(f"### Concerns against the truth at {sm['as_of']} (simulation only)\n")
        rows = []
        for c in sm["concerns"]:
            rule = c["rule"] or {}
            rows.append([c["concern"], _pct(c["prevalence"]), _f(rule.get("precision")), _f(rule.get("recall")),
                         _f(c["ai"]["precision"]), _f(c["ai"]["recall"]), _f(c["ai_or_text"]["precision"]),
                         _f(c["ai_or_text"]["recall"]), _f(c["ai_auc"])])
        out += _table(["Concern", "True share", "Rule precision", "Rule recall", "AI precision", "AI recall",
                       "AI or text precision", "AI or text recall", "AI AUC"], rows)
        add("")
        rb_ = {c["concern"]: c for c in sm["rules_before"]["concerns"]}
        now = {c["concern"]: c["rule"] for c in sm["concerns"] if c["rule"]}
        rows = [[k, _f(rb_[k]["precision"]), _f(rb_[k]["recall"]), _f(now[k]["precision"]), _f(now[k]["recall"])]
                for k in rb_]
        add(f"Rule-based concerns at {sm['rules_before']['as_of']} (before the logged months) and at {sm['as_of']}:\n")
        out += _table(["Concern", "Precision before", "Recall before", f"Precision {sm['as_of']}",
                       f"Recall {sm['as_of']}"], rows)
        add("")

    out += _choices(cfg)
    out += _findings(r)
    add("## Open items\n")
    add("1. **Silhouette below target (decided after M3).** Tenure was dropped from `who.features`: it is not "
        "behaviour and carries no segment structure. The 0.35 target stays and is reported as not met. RM "
        "coverage was not added as an input: it would segment by service model, not behaviour.")
    add("2. **The language-model text path** (`genai.yaml`) is not built; the keyword fallback runs. The keywords "
        "were written knowing the synthetic phrasing, so text results here are an upper bound.")
    add("3. **Dashboard fields (M8).** For goals, `value` = AI-based score and `conf` = the same probability; "
        "stated goals show value 1 with their priority. For concerns, a rule that fires is shown as rule-based; "
        "otherwise the AI-based score, with the latest matching text as evidence. Agreed; built at M8.")
    add("")
    path = repo_root() / "reports" / "m3_models.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path


def _inputs(cfg: Config) -> str:
    """The segment inputs in words, from `who.features`."""
    derived = {"product_mix": "the product mix", "tenure": "tenure"}
    feats = cfg.models.who.features
    parts = ["90 days of behaviour (`profile_features`)"] + [derived[f] for f in feats if f in derived]
    return ", ".join(parts[:-1]) + " and " + parts[-1] if len(parts) > 1 else parts[0]


def _choices(cfg: Config) -> list[str]:
    m, w = cfg.models.matters, cfg.models.who
    return [
        "## Choices made in M3\n",
        ("1. **Model outputs are contract tables.** New schemas in `contracts/outputs.py` for `segments`, "
        "`goal_scores` and `concern_scores` (`data/models/`), validated on write like every other table. "
        "No existing contract changed."),
        ("2. **Inputs to the segment model.** As listed in `who.features`; counts as log(1 + x), the "
        f"product mix as {w.mix_components} principal components, all standardized. Tenure was in the list at "
        "first and was dropped after the first M3 run (open item 1)."),
        (f"3. **Covariance: {w.covariance_type}**, chosen on silhouette among {', '.join(w.covariance_compared)} "
        "(table above). The truth was not used to choose."),
        ("4. **Naming without labels.** `who.names` writes each segment's business description in observable "
        "terms (higher or lower than other segments); age is used for naming only, never as an input."),
        "5. **Rule-based segment** = tier · life stage · main holding (`who.rule_based`).",
        ("6. **Fact-find-only inputs are left out** of the goal and concern models, found from the data "
        "(columns never filled without a fact-find)."),
        ("7. **Concern models learn from weak labels**: the rule where it can be judged, keyword mentions where "
        "there is no rule. A concern model never sees its own weak label as an input."),
        (f"8. **Keyword fallback** (`matters.keywords`), over {m.text_window_days} days of avatar asks and RM notes. "
        "Written as a bank analyst would, but knowing the synthetic phrasing."),
        (f"9. **Held-out fact-finds**: {m.holdout_share:.0%}, seeded; training fact-finds get out-of-fold scores "
        f"({m.folds} folds), so no stored score comes from a model that saw its label."),
        (f"10. **One threshold** ({m.threshold}) for showing a goal or concern; calibration error in "
        f"{m.calibration_bins} equal-width bins."),
        ("11. **Settings added to `models.yaml`** (model settings, not truth): covariance, naming, rule-based "
        "segment, split, folds, threshold, text window, pension definition, LightGBM settings, keywords, and "
        "the E5 recall target (simulation only)."),
        "",
    ]


def _findings(r: dict) -> list[str]:
    who, mat = r["who"], r["matters"]
    sim = r.get("sim_only")
    out = ["## Findings and surprises\n"]
    p = who["profiles"]
    rm = p["columns"].index("has_rm")
    has_rm = dict(zip(p["segments"], [v[rm] for v in p["values"]], strict=True))
    low = min(has_rm, key=has_rm.get)
    out.append(f"- **RM coverage splits the RM-led customers.** The segment named {low} has an RM for "
               f"{has_rm[low]:.0%} of customers, against {max(has_rm.values()):.0%} in the best-covered segment. "
               "Without an RM, delegators and preservers look alike in behaviour (low app use, few trades, no RM "
               "contact), so the mixture separates RM coverage rather than the two true segments."
               + (" The confusion table shows the effect." if sim else ""))
    refits = "; ".join(f"{v['variant']} {v['silhouette']:.2f}" for v in who["variants"])
    out.append(f"- **Silhouette {who['silhouette']:.2f}.** Refits on other inputs: {refits}. The product mix stays "
               "although it lowers silhouette: what customers choose to hold is behaviour. Behaviour is continuous "
               "and segments overlap at the edges, so a silhouette of 0.35 may be out of reach; stability is high"
               + (" and so is agreement with the truth." if sim else "."))
    nt = {x["goal"]: x for x in mat["without_text"]["per_goal"]}
    worst = min(nt.values(), key=lambda x: x["recall"])
    out.append(f"- **Goal models are near perfect because the synthetic text is clean.** Avatar asks and RM notes "
               "name true concerns, and every goal follows from a concern or a behavioural signal. Without text, "
               f"the lowest recall is {worst['recall']:.2f} ({worst['goal']}); real text will sit in between.")
    out.append("- **AI-based concerns add value only where the rule cannot judge.** Where every rule input is on "
               "file, the concern model reproduces the rule (AUC vs the rule 1.0). The gain is for customers "
               "without a fact-find (idle cash, income shortfall) and for the three concerns with no rule.")
    if sim:
        sm = sim["matters"]
        c = {x["concern"]: x for x in sm["concerns"]}
        stale = [k for k, v in c.items() if v["ai_or_text"]["precision"] is not None
                 and v["ai_or_text"]["precision"] < 0.6]
        if stale:
            out.append(f"- **Old mentions go stale.** For {', '.join(stale)}, adding text mentions to the AI-based "
                       "flag raises recall but cuts precision: customers said it when they had the concern, then "
                       "a take-up resolved it (the text uses the starting concerns, as agreed in M2).")
    out.append("")
    return out
