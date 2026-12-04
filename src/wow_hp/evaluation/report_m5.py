"""reports/m5_product.md: step 4 (Which product fits), from `wow evaluate` results.

Reads only the results dictionary, so it never touches truth itself. Sections marked "simulation only"
come from `truth_check.py` and are left out when there is no truth (real data).
"""

from __future__ import annotations

from pathlib import Path

from wow_hp.config import DISCLAIMER, PRODUCT_TYPES, Config, repo_root
from wow_hp.evaluation.report_m3 import _f, _table
from wow_hp.evaluation.report_m4 import _pct1, _pts


def _status(met: bool) -> str:
    return "met" if met else "**not met**"


def write_report(cfg: Config, r: dict) -> Path:
    pr = r["product"]
    sim = (r.get("sim_only") or {}).get("product")
    po = cfg.policies
    pc = cfg.models.product
    out: list[str] = []
    add = out.append

    add("# M5 Step 4: Which product fits\n")
    add(f"*{DISCLAIMER}* Sections marked **simulation only** read the planted truth "
        "(`evaluation/truth_check.py`); everything else runs the same on real data.\n")
    add(f"As of {pr['as_of']}, {pr['audit']['customers']:,} customers. Seed {cfg.world.seed}. Numbers come from "
        "`data/eval/metrics.json` (`uv run wow evaluate`).\n")

    add("## Summary\n")
    rows = [[t["metric"], _f(t["value"]), t["target"], _status(t["met"])] for t in pr["targets"]]
    if sim:
        e4, ce = sim["e4"], sim["ceiling"]
        rows += [["E4 yield seekers vs the rest, AUC (simulation only)", _f(e4["auc"]), e4["target"], e4["status"]],
                 ["Preference ceiling with the true traits, vs most popular (simulation only)",
                  _f(ce["vs_popular"]), pc.targets["preference_top1_vs_popular"], "for reference"]]
    out += _table(["Check", "Value", "Target", "Status"], rows)
    add("")
    add(f"Every pick passes an independent audit ({pr['breaches']} breaches in {pr['audit']['picks']:,} picks) and "
        f"a replay on shuffled inputs gives the same answer for {pr['replay_identical']:.0%} of customers. The "
        f"type-preference model names the right product type for {pr['pref_top1']:.1%} of held-out take-ups, "
        f"against {pr['pref_top1_popular']:.1%} for always naming the most common type ({pr['popular_type']}): "
        f"{_pts(pr['pref_top1_vs_popular'])}, short of the {pc.targets['preference_top1_vs_popular']} target"
        + (f"; with the true traits and concerns the same model reaches {_pts(sim['ceiling']['vs_popular'])}, so "
           "the target is out of reach in this world" if sim else "") + ".\n")

    # ------------------------------------------------------------------ method
    add("## How step 4 decides\n")
    add("Step 4 takes the step 3 matches (`matching`) and decides, for every customer and L2 product, whether it "
        "may be shown and with which L3 product. **Rule-based** (`policies.yaml`), from what the bank has on file at "
        "the month end:\n")
    rows = [
        ["Blocked", (f"Product risk above the customer's risk profile (suitability, {po.suitability.max_risk_above_profile} "
                    "levels allowed above)")],
        ["Blocked", (f"A purchase adds to the largest position or theme, already above {po.concentration_limit:.0%} of "
                    "the portfolio (concentration)")],
        ["Blocked", "A complex product without CKA, and no RM to complete it"],
        ["Route", "A complex product without CKA: shown with the RM, who completes the CKA"],
        ["Held", "Data-sharing consent needed first (" + ", ".join(po.consent_needed) + ")"],
        ["Held", "No L3 product within investable cash (AUM x cash share)"],
        ["Held", (f"Same L1 asset class as a higher pick (at most {po.diversity.max_per_l1_in_top3} per L1 in the top "
                 f"{cfg.models.interest.top_n})")],
        ["Down", f"House view underweight: the ordering score x {po.house_view.underweight_multiplier}"],
    ]
    out += _table(["Outcome", "Rule"], rows)
    add("")
    lo, hi = pr["ratio_bounds"]
    add(f"**AI-based, type preference:** {pc.preference_model.replace('_', ' ')} (LightGBM) on take-ups outside WoW. "
        "The label is the product type taken up; the inputs are behaviour, who the customer is, the portfolio and "
        "the share of holdings in each product type, at the month end before the take-up. Concerns are left out: "
        "step 3 already matches on them.\n")
    add(f"**Ordering:** step 3 score x house view x (preference for the product's type / the type's base rate)"
        f"^{pc.preference_weight:g}, with the ratio clipped to [{lo:g}, {hi:g}] so preference reorders but cannot "
        f"veto. Products are taken in this order until {cfg.models.interest.top_n} are picked. Preference never "
        "decides pass or block.\n")
    add("**L3 product:** on the shelf at the month end (for notes, the latest launch), within investable cash, and "
        "not the position already above the concentration limit; house-preferred first, then the customer's "
        "preference for the L3 type, then the smaller ticket.\n")

    # ------------------------------------------------------------------ what is shown
    add("## What WoW would show\n")
    add(f"{pr['picks_per_customer']:.2f} picks per customer; {pr['customers_fewer_than_three']:,} customers get fewer "
        f"than three. Routed to the RM: {_pct1(pr['routed_share'])} of picks.\n")
    rows = [[k, _pct1(v)] for k, v in sorted(pr["outcomes"].items(), key=lambda kv: -kv[1])]
    out += _table(["Outcome (all customer x L2 rows)", "Share"], rows)
    add("")
    out += _table(["Reason", "Rows"], [[k, f"{v:,}"] for k, v in pr["reasons"].items()])
    add("")
    add("Picks by L2 product: " + ", ".join(f"{k} {v:,}" for k, v in pr["picks_by_l2"].items()) + ".\n")
    ex = pr["example"]
    add(f"### Example: customer {ex['customer_id']}\n")
    rows = [[x["l1"], x["l2"], str(x["step3_rank"]), _f(x["score"], 4), _f(x["order_score"], 4), x["outcome"],
             "–" if x["pick"] is None else str(x["pick"]), x["l3"] or "–", x["reason"]] for x in ex["rows"]]
    out += _table(["L1", "L2", "Step 3 rank", "Step 3 score", "Order score", "Outcome", "Pick", "L3", "Reason"], rows)
    add("")

    # ------------------------------------------------------------------ checks
    add("## Checks\n")
    add("### Suitability audit\n")
    add("Every pick re-checked from the raw tables (`customers`, `concerns_rule`, `products_l2`, `products_l3`), "
        "independently of the rules code.\n")
    out += _table(["Rule", "Breaches"], [[k, str(v)] for k, v in pr["audit"]["by_rule"].items()])
    add("")
    rp = pr["replay"]
    add(f"### Replay\n\nStep 4 rerun with every input table's rows shuffled: {rp['identical']:.1%} of "
        f"{rp['customers']:,} customers identical (outcome, pick, L3, reason and ordering score); "
        f"{rp['rows_different']} rows differ.\n")

    add("### Type preference on held-out take-ups\n")
    add(f"{pr['takeups_test']:,} take-ups by held-out customers (the same customers held out in step 3), "
        f"{pr['takeups_train']:,} by training customers. Top-1 {pr['pref_top1']:.1%}, top-2 {pr['pref_top2']:.1%}; "
        f"always naming {pr['popular_type']}: {pr['pref_top1_popular']:.1%}.\n")
    rows = [[x["type"], _pct1(x["share"]), _pct1(x["predicted_share"]), _f(x["precision"], 2), _f(x["recall"], 2)]
            for x in pr["per_type"]]
    out += _table(["Product type", "Share of take-ups", "Mean predicted share", "Precision (top-1)", "Recall (top-1)"],
                  rows)
    add("")
    add("Inputs by share of the model's gain: " + ", ".join(f"{x['input']} {x['share_of_gain']:.0%}"
                                                            for x in pr["importance"]) + ".\n")

    if "ordering" in pr:
        od = pr["ordering"]
        add("### Ordering on held-out profiles\n")
        add("The step 3 check carried on: the same held-out profiles and kept take-ups, top 3 by each ordering, and "
            "what step 4 would show after the rules (at each profile's month end).\n")
        out += _table(["Ordering", "Hit rate, top 3"], [[x["name"], _pct1(x["hit_at_3"])] for x in od["methods"]])
        add("")
        add(f"Of {od['kept_takeups']:,} kept take-ups in the window, {od['kept_takeups_blocked_by_rules']:,} "
            f"({od['kept_takeups_blocked_by_rules'] / max(od['kept_takeups'], 1):.0%}) were of products the rules "
            "block for that customer: " + ", ".join(f"{k} {v:,}" for k, v in od["blocked_by"].items())
            + " (a take-up can break more than one). That is the gap between the last two rows.\n")

    # ------------------------------------------------------------------ simulation only
    if sim:
        e4, ce = sim["e4"], sim["ceiling"]
        add("## Planted vs recovered (simulation only)\n")
        add("### E4: type preference\n")
        add(f"Planted: customers whose yield taste is above the median ({e4['yield_taste_median']:.2f}) prefer "
            f"{' and '.join(e4['seekers_prefer'])}; the rest prefer {', '.join(e4['others_prefer'])}.\n")
        rows = []
        for typ in PRODUCT_TYPES:
            rows.append([typ, _pct1(e4["realised"]["yield seekers"].get(typ, 0.0)),
                         _pct1(e4["realised"]["others"].get(typ, 0.0)),
                         _pct1(e4["predicted"]["yield seekers"].get(typ)), _pct1(e4["predicted"]["others"].get(typ))])
        out += _table(["Product type", "Take-ups, yield seekers", "Take-ups, others", "Predicted, yield seekers",
                       "Predicted, others"], rows)
        add("")
        wrong = [typ for typ in e4["seekers_prefer"]
                 if e4["predicted"]["yield seekers"][typ] <= e4["predicted"]["others"][typ]]
        wrong += [typ for typ in e4["others_prefer"]
                  if e4["predicted"]["others"][typ] <= e4["predicted"]["yield seekers"][typ]]
        add(f"The planted effect is in the take-ups. Taken together, the model's preferred types lean the right way "
            f"({'yes' if e4['direction_right'] else 'no'})"
            + (f", though {' and '.join(wrong)} on {'its' if len(wrong) == 1 else 'their'} own "
               f"lean{'s' if len(wrong) == 1 else ''} the wrong way" if wrong else "")
            + f"; the lean (preferred minus other types) separates the true groups with AUC {_f(e4['auc'], 2)} "
            f"(target {e4['target']}). **E4 {e4['status']}.**\n")
        add("### Ceiling\n")
        add(f"The same model, also given {', '.join(ce['inputs_added'])}, on the same split: top-1 "
            f"{ce['pref_top1']:.1%} ({_pts(ce['vs_popular'])} over the most common type). The type of the next "
            "take-up is mostly chance once everything is known, so top-1 accuracy cannot reach the target here.\n")

    out += _choices(cfg)
    out += _findings(pr, sim)
    add("## Open items\n")
    add(f"1. **Preference target not met ({_pts(pr['pref_top1_vs_popular'])} against "
        f"{pc.targets['preference_top1_vs_popular']}; decided after M5: the target stays and is reported as not "
        "met).**"
        + (f" The ceiling is {_pts(sim['ceiling']['vs_popular'])}." if sim else "")
        + " The other options were to measure the preference in a way that suits an eight-way choice (top-2 "
        "accuracy, or the log-loss gain over base rates) or to set the target from the ceiling. Nothing in the "
        "simulator was changed.")
    if sim and sim["e4"]["status"] != "recovered":
        add(f"2. **E4 {sim['e4']['status']} (AUC {_f(sim['e4']['auc'], 2)}).** Yield taste shows only through what "
            "customers held and took up, and CKA explains more of the type choice than taste does. An input that "
            "tracks yield taste more directly (for example, the yield of past take-ups) could be tried.")
    add("3. **Routed share is " + _pct1(pr["routed_share"]) + ".** The complex products are DCI and the notes, "
        "which outcome weighting in step 3 moves down (M4, E3), so they rarely reach a top three. The demo's "
        "\"Routed to the RM\" figure will show this run's value.")
    add("4. **Dashboard fields (M8).** `matching[].outcome` = this table's outcome; `pick` and `l3` from the picks; "
        "`preference` = the customer's predicted share per product type; `evaluation.product` = breaches, "
        "replay_identical, pref_top1, pref_top1_popular, routed_share.")
    add("")
    path = repo_root() / "reports" / "m5_product.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path


def _choices(cfg: Config) -> list[str]:
    return [
        "## Choices made\n",
        ("- **Consent rule for consolidation** (`policies.yaml: consent_needed`, new): consolidation is held back "
        "without data-sharing consent, since the bank cannot see the wealth to move (E11 needs consent)."),
        "- **No RM, no route.** A complex product without CKA is routed to the RM; with no RM it is blocked.",
        ("- **Investable cash = AUM x cash share**, as in the logged policy. A planned cash level is only on file "
        "after a fact-find."),
        "- **Notes: the latest launch** on or before the month end, as the simulator sells them.",
        ("- **Preference ratio clipped** (`product.preference_ratio_bounds`, new). Customers without CKA never took "
        "up complex products, so an unclipped ratio sank every product routed to the RM."),
        "- **Same customer split as step 3**, so the ordering check runs on customers neither model saw.",
        ("- **New output contracts** (`contracts/outputs.py`): `fit` (per customer and L2: rule results, ordering "
        "score, outcome, pick, L3 product, reason) and `type_preference` (per customer and product type)."),
        "",
    ]


def _findings(pr: dict, sim: dict | None) -> list[str]:
    out = ["## Findings and surprises\n"]
    imp = pr["importance"][0]
    out.append(f"- **CKA drives the type choice most** ({imp['input']} {imp['share_of_gain']:.0%} of the gain): "
               "without it, a customer cannot take up structured products. Preference learns that from the history; "
               "the clip keeps it from overriding the route-to-RM rule.")
    if "ordering" in pr:
        m = {x["name"]: x["hit_at_3"] for x in pr["ordering"]["methods"]}
        names = [x["name"] for x in pr["ordering"]["methods"]]
        out.append(f"- **Type preference improves the order**: {m[names[0]]:.1%} with the step 3 order, "
                   f"{m[names[1]]:.1%} with the house view, {m[names[2]]:.1%} with house view and preference.")
        out.append(f"- **The house view costs a little hit rate** ({abs(m[names[1]] - m[names[0]]) * 100:.1f} pts): customers do "
                   "take up and keep the underweight product. That is the bank's call, not a model error.")
        od = pr["ordering"]
        out.append(f"- **The rules cost {abs(m[names[3]] - m[names[2]]) * 100:.1f} pts of hit rate.** In the synthetic history, "
                   f"{od['kept_takeups_blocked_by_rules'] / max(od['kept_takeups'], 1):.0%} of kept take-ups were of "
                   "products the rules block for that customer, mostly above their risk profile: take-ups outside "
                   "WoW were never checked against it. WoW will not show those.")
    out.append("")
    return out
