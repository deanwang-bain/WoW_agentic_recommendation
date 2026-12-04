"""reports/m4_matching.md: step 3 (What may interest you), from `wow evaluate` results.

Reads only the results dictionary, so it never touches truth itself. Sections marked "simulation only"
come from `truth_check.py` and are left out when there is no truth (real data).
"""

from __future__ import annotations

from pathlib import Path

from wow_hp.config import DISCLAIMER, Config, repo_root
from wow_hp.evaluation.report_m3 import _f, _pct, _table


def _status(met: bool) -> str:
    return "met" if met else "**not met**"


def _pts(x, nd: int = 1) -> str:
    return "–" if x is None else f"{x * 100:+.{nd}f} pts"


def write_report(cfg: Config, r: dict) -> Path:
    it = r["interest"]
    sim = (r.get("sim_only") or {}).get("interest")
    ic = cfg.models.interest
    out: list[str] = []
    add = out.append
    m = {x["name"]: x for x in it["methods"]}
    names = [x["name"] for x in it["methods"]]
    expert, raw, chosen = m[names[1]], m[names[2]], m[names[3]]

    add("# M4 Step 3: What may interest you\n")
    add(f"*{DISCLAIMER}* Sections marked **simulation only** read the planted truth "
        "(`evaluation/truth_check.py`); everything else runs the same on real data.\n")
    add(f"Matches as of {it['as_of']}. Seed {cfg.world.seed}. Numbers come from `data/eval/metrics.json` "
        "(`uv run wow evaluate`).\n")

    add("## Summary\n")
    rows = [[t["metric"], _f(t["value"]), t["target"], _status(t["met"])] for t in it["targets"]]
    if sim:
        e1, e2, e3 = sim["e1"], sim["e2"], sim["e3"]
        rows += [["E1 secondary links found (simulation only)", _f(e1["secondary_found"]), e1["secondary_target"],
                  e1["status"]],
                 [f"E2 planted pairs ranked in the top {_rank_max(e2)} for their product (simulation only)",
                  f"{e2['found']} of {len(e2['pairs'])}", f"rank {e2['target']}", e2["status"]],
                 ["E3 pushed share in the top 3, weighted by outcome (simulation only)", _f(e3["weighted_by_outcome"]),
                  ic.targets["pushed_share_in_top3_max"], e3["status"]]]
    out += _table(["Check", "Value", "Target", "Status"], rows)
    add("")
    add(f"The model WoW uses, filtering weighted by outcome, finds a kept take-up in the top 3 for "
        f"{chosen['hit_at_3']:.1%} of held-out profiles that had one, against {expert['hit_at_3']:.1%} for the "
        f"expert model ({_pts(it['hit_vs_expert'])}). Filtering on raw sales does no better than the expert model "
        f"({raw['hit_at_3']:.1%}) and puts a campaign product in the top 3 for {raw['pushed_share']:.0%} of "
        f"profiles; weighting by outcome brings that to {chosen['pushed_share']:.1%}.\n")

    # ------------------------------------------------------------------ method
    add("## How step 3 matches\n")
    add("**Rule-based, the expert model** (`products.yaml: l2.expert`): a product scores the customer's strongest "
        "concern it is linked to; products with no linked concern score 0. **Baseline:** the most popular products "
        "(take-ups among training customers). Ties go to the more popular product in every method.\n")
    tu = it["tuning"]
    add(f"**AI-based:** {it['model'].lower()}. The score has three parts, and the dashboard shows each:\n")
    add(f"- *people like you*: the share of the {tu['k']} nearest training profiles that took the product up in "
        f"the window, pulled toward the product's base rate by {ic.neighbour_prior:g} neighbours "
        f"(weight {tu['weight']});")
    add(f"- *affinity*: a logistic regression per product on the ten concerns (weight {1 - tu['weight']:g});")
    add("- *combination*: the same regression's 45 concern-pair terms, which raise (or lower) a product when two "
        "concerns come together.\n")
    add("The two filtering methods are the same model trained on different labels: **raw sales** counts every "
        "take-up; **weighted by outcome** counts only take-ups that resolved a concern and were held 90 days.\n")
    p = it["profiles"]
    add(f"**Training data.** A concern profile is taken for every customer at {len(it['cutoffs'])} month ends, "
        f"every {ic.cutoff_every_months} months from {it['cutoffs'][0]} to {it['cutoffs'][-1]} (later month ends "
        f"would have take-ups whose outcome is not yet known). The profile is the step 2 result at that month end: "
        "the AI-based concern score, set to 1 where the rule fires (with all its inputs on file) or where a concern "
        f"with no rule was named in an avatar ask or an RM note. Take-ups in the next {it['window_days']} days "
        "are what followed; take-ups that followed a WoW decision are left out (they reflect what the logged "
        "policy chose to show; step 6 uses them).\n")
    add(f"**Split.** {ic.holdout_share:.0%} of customers are held out with all their profiles: "
        f"{p['train']:,} training profiles, {p['test']:,} held out, {p['test_with_good_takeup']:,} of them followed "
        f"by a kept take-up. The neighbour count and weight were chosen on validation customers inside the "
        f"training {1 - ic.holdout_share:.0%} ({ic.tuning.validation_share:.0%} of them), never on the held-out "
        "customers.\n")

    # ------------------------------------------------------------------ held-out results
    add("## Held-out customers\n")
    add("Hit rate: share of profiles followed by a kept take-up whose top 3 holds one. Precision: share of the "
        "top 3 that was taken up and kept. Pushed share: share of all profiles whose top 3 holds a campaign "
        f"product ({', '.join(ic.campaign_products)}). Last column: hit rate counting any take-up.\n")
    rows = [[x["name"], _pct1(x["hit_at_3"]), _pct1(x["precision_at_3"]), _pct1(x["pushed_share"]),
             _pct1(x["hit_at_3_any_takeup"])] for x in it["methods"]]
    out += _table(["Method", "Hit rate, top 3", "Precision, top 3", "Pushed share", "Hit rate, any take-up"], rows)
    add("")
    add("Filtering on raw sales has the best hit rate on *any* take-up, because it learns what was sold, campaign "
        "products included; on kept take-ups it falls behind. That is the gap outcome weighting closes.\n")

    add("### By month end\n")
    rows = [[c["cutoff"], f"{c['profiles']:,}", _pct1(c["chosen"]), _pct1(c["expert"]),
             _pts(c["chosen"] - c["expert"])] for c in it["by_cutoff"]]
    out += _table(["Month end", "Profiles with a kept take-up", "Weighted by outcome", "Expert model",
                   "Difference"], rows)
    add("")
    wins = sum(c["chosen"] > c["expert"] for c in it["by_cutoff"])
    add(f"The model beats the expert model at {wins} of {len(it['by_cutoff'])} month ends.\n")

    add("### The three parts\n")
    rows = [[x["name"], _pct1(x["hit_at_3"]), _pct1(x["precision_at_3"]), _pct1(x["pushed_share"])]
            for x in it["ablation"]]
    out += _table(["Parts used", "Hit rate, top 3", "Precision, top 3", "Pushed share"], rows)
    add("")
    grid = sorted(tu["grid"], key=lambda g: (g["k"], g["weight"]))
    ks = sorted({g["k"] for g in grid})
    ws = sorted({g["weight"] for g in grid})
    hit = {(g["k"], g["weight"]): g["hit"] for g in grid}
    add("Validation hit rate by neighbour count and weight on people like you (weight 0 is the regression "
        "alone):\n")
    out += _table(["Neighbours", *[f"weight {w:g}" for w in ws]],
                  [[str(k), *[_pct1(hit[(k, w)]) for w in ws]] for k in ks])
    add("")

    # ------------------------------------------------------------------ lift
    add("## Lift heatmap\n")
    add("For each product and concern: the kept take-up rate among training profiles with the concern minus "
        f"the rate among those without it (concern present: profile {cfg.models.matters.threshold} or more), "
        "in percentage points. The full grid is in `metrics.json` (`interest.lift`); the dashboard draws it. "
        "Below, the two strongest concerns per product, with the expert model's links for comparison.\n")
    lift = it["lift"]
    links = {x.id: list(x.expert) for x in cfg.products.l2}
    rows = []
    for prod, vals in zip(lift["l2"], lift["values"], strict=True):
        top = sorted(zip(lift["concerns"], vals, strict=True), key=lambda kv: -kv[1])[:2]
        rows.append([prod, ", ".join(links.get(prod, [])) or "–",
                     "; ".join(f"{c} {v:+.2f}" + ("" if c in links.get(prod, []) else " (not linked)")
                               for c, v in top)])
    out += _table(["Product", "Expert model links", "Strongest lift (pts)"], rows)
    add("")

    add("## Concern pairs the combination signal learned\n")
    add("Each pair's own term: how much it raises the product's score, on average, for training profiles with "
        "both concerns (percentage points). Rank: among the pairs learned for that product.\n")
    rows = [[c["l2"], f"{c['concern_a']} + {c['concern_b']}", f"{c['profiles']:,}", f"{c['lift_pts']:+.2f}",
             _f(c["coef"], 2), str(c["rank_for_l2"])] for c in it["combinations"]]
    out += _table(["Product", "Concerns", "Profiles with both", "Lift (pts)", "Pair weight", "Rank"], rows)
    add("")

    add("## Campaign products\n")
    cg = it["campaign_good_share"]
    add("Share of take-ups outside WoW (closed outcomes) that resolved a concern and were held 90 days: "
        + ", ".join(f"{k} {v:.0%}" for k, v in cg.items() if k != "other_products")
        + f"; every other product {cg['other_products']:.0%}. The campaign list is the bank's own "
        "(`interest.campaign_products`); it is used to measure pushed share, never as a model input.\n")

    add("## Consolidation and held-away wealth (E11, observable)\n")
    add("Held-out profiles by the held-away share the bank can see, which needs data-sharing consent. "
        "Consolidation's score, how often it is in the top 3, and its kept take-up rate in the window.\n")
    rows = [[c["held_away"], f"{c['profiles']:,}", _f(c["score"], 4), _pct(c["in_top3"]), _pct2(c["good_takeup"])]
            for c in it["consolidation"]]
    out += _table(["Held-away share seen", "Profiles", "Mean score", "In the top 3", "Kept take-up"], rows)
    add("")
    add("The matching side works: consolidation rises with the held-away share. The consent rule (step 4, M5) "
        "and the consolidation uplift (step 6, M7) come later.\n")

    # ------------------------------------------------------------------ simulation only
    if sim:
        add("## Planted vs recovered (simulation only)\n")
        e1 = sim["e1"]
        add("### E1: true concern-to-product fit\n")
        add("The expert model knows the main links only. The simulator also planted secondary links. Found: a "
            "positive concern weight in the outcome-weighted model (affinity). Lift: the heatmap value.\n")
        rows = [[k["kind"], str(k["links"]), _pct(k["positive_weight"]), _pct(k["positive_lift"]),
                 f"{k['mean_lift_pts']:+.2f}"] for k in e1["by_kind"]]
        out += _table(["Planted link", "Links", "Positive weight", "Positive lift", "Mean lift (pts)"], rows)
        add("")
        add(f"Secondary links found: {e1['secondary_found']:.0%} (target {e1['secondary_target']}); background "
            f"pairs with a positive weight: {_pct(next(k for k in e1['by_kind'] if k['kind'] == 'background')['positive_weight'])}. "
            f"The weight separates secondary links from background pairs with AUC {_f(e1['secondary_vs_background_auc'], 2)}. "
            f"Rank correlation of lift with the true fit over all pairs: {_f(e1['spearman_lift_vs_fit'], 2)}. "
            f"Hit rate vs the expert model met: {'yes' if e1['hit_vs_expert_met'] else 'no'}. "
            f"**E1 {e1['status']}.**\n")
        missed = [x for x in e1["secondary_links"] if x["weight"] <= 0]
        if missed:
            add("Secondary links not found (weight 0 or below): "
                + "; ".join(f"{x['concern']} → {x['l2']} (fit {x['fit']:.2f})" for x in missed) + ".\n")

        e2 = sim["e2"]
        add("### E2: concern combinations\n")
        rows = [[f"{x['concern_a']} + {x['concern_b']}", x["l2"], f"+{x['planted_lift']:.2f}",
                 f"{x['profiles_with_both']:,}", f"{x['rank_for_l2']} of {x['pairs_for_l2']}",
                 f"{x['learned_lift_pts']:+.2f}", _pct2(x["good_rate_both"]), _pct2(x["good_rate_a_only"]),
                 _pct2(x["good_rate_b_only"]), _pct2(x["good_rate_neither"]), _pct2(x["good_rate_main_effects_only"]),
                 "found" if x["met"] else "not found"] for x in e2["pairs"]]
        out += _table(["Planted pair", "Product", "Planted fit lift", "Profiles with both", "Rank for product",
                       "Learned lift (pts)", "Kept take-up, both", "First only", "Second only", "Neither",
                       "Both, from main effects alone", "Status"], rows)
        add("")
        add(f"Target: rank {e2['target']} among the pairs learned for the product. **E2 {e2['status']}** "
            f"({e2['found']} of {len(e2['pairs'])}). In every planted pair, customers with both concerns take the "
            "product up and keep it more often than with either concern alone, so the signal is in the data. "
            "“From main effects alone” is first only x second only / neither: the rate a model with no pair term "
            "already gives. Where the observed rate is at or below it, a pair term has nothing to add.\n")

        e3 = sim["e3"]
        add("### E3: sales push\n")
        rows = [[prod, _pct(e3["planted_resolve_rate"].get(prod)), _pct(e3["observed_good_share"].get(prod))]
                for prod in e3["planted_pushed"]]
        out += _table(["Pushed product", "Planted resolve rate, pushed sales", "Kept and resolved, all sales"], rows)
        add("")
        rows = [[k, _pct1(v)] for k, v in e3["pushed_share"].items()]
        out += _table(["Method", "Pushed share in the top 3"], rows)
        add("")
        add(f"The campaign list in `models.yaml` matches the planted pushed products: "
            f"{'yes' if e3['campaign_list_matches'] else 'no'}. **E3 {e3['status']}.**\n")

        e11 = sim["e11"]
        add("### E11: held-away wealth, matching side\n")
        add(f"Held-out profiles whose true concern list includes spread across banks ({e11['true_spread_share']:.0%}): "
            f"consolidation is in the top 3 for {_pct(e11['in_top3_with_true_concern'])}, against "
            f"{_pct1(e11['in_top3_without'])} for the rest (AUC of the score {_f(e11['score_auc_vs_true_concern'], 2)}). "
            f"Planted uplift: +{e11['planted_uplift_per_held_away_share']:.2f} consolidation response per unit of "
            f"held-away share, with consent. Status: {e11['status']}.\n")

    out += _choices(cfg, it)
    out += _findings(it, sim)
    add("## Open items\n")
    if sim and sim["e2"]["status"] != "recovered":
        low = [f"{x['concern_a']} + {x['concern_b']} → {x['l2']} (rank {x['rank_for_l2']})"
               for x in sim["e2"]["pairs"] if not x["met"]]
        add(f"1. **E2 partial: {', '.join(low)}.** Options: (a) accept and report as partial, since the model "
            "already scores these customers high through the main effects; (b) measure E2 as the model's joint "
            "effect (score with both concerns minus the sum of each alone), which credits main effects too; "
            "(c) fit pair terms on the probability scale, as the simulator adds them. Nothing was changed to move "
            "this number; your call.")
    bc = it["by_cutoff"]
    half = len(bc) // 2
    gap = [sum(c["chosen"] - c["expert"] for c in part) / len(part) * 100 for part in (bc[:half], bc[half:])]
    add("2. **Customer split, not a time split.** Held-out customers' profiles span all month ends, the same as "
        f"training. The model in use is steady across month ends ({min(c['chosen'] for c in bc):.0%}–"
        f"{max(c['chosen'] for c in bc):.0%}); the expert model is not ({min(c['expert'] for c in bc):.0%}–"
        f"{max(c['expert'] for c in bc):.0%}): the gap averages {gap[0]:+.1f} pts over the first half of the "
        f"month ends and {gap[1]:+.1f} pts over the second. A strict time split (train on early "
        "month ends, test on late) can be added if you want it.")
    add("3. **Design default k = 25** (`interest.k_neighbours`) is kept in the config; tuning picked "
        f"{it['tuning']['k']}. With 25 neighbours the rates are too sparse to help.")
    add("4. **Dashboard fields (M8).** Step 3 methods in this order: " + ", ".join(names)
        + ". The demo reads the raw-sales entry for its pushed share and the last entry as the model in use.")
    add("")
    path = repo_root() / "reports" / "m4_matching.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    return path


def _pct1(x) -> str:
    return "–" if x is None else f"{x:.1%}"


def _pct2(x) -> str:
    return "–" if x is None else f"{x:.2%}"


def _rank_max(e2: dict) -> str:
    return e2["target"].replace("<=", "").strip()


def _choices(cfg: Config, it: dict) -> list[str]:
    ic = cfg.models.interest
    return [
        "## Choices made\n",
        (f"- **Profiles over time, not one snapshot.** {len(it['cutoffs'])} month ends give "
        f"{it['profiles']['train'] + it['profiles']['test']:,} profiles, so the model learns from what followed "
        "a profile, never from a take-up that came before it."),
        ("- **Take-ups outside WoW only.** Take-ups after a WoW decision carry a tracking ID and reflect the logged "
        "policy; they are kept for step 6."),
        ("- **Weighted by outcome means kept and resolved.** A take-up counts if it resolved a concern and was held "
        "90 days, both on file in `takeup`. Raw sales counts every take-up."),
        (f"- **Campaign list in config.** `interest.campaign_products` ({', '.join(ic.campaign_products)}) is the "
        "bank's own list of campaign-sold products. It measures pushed share and is never a model input."),
        ("- **Neighbour count and weight tuned on validation customers** inside the training set "
        f"(neighbours {ic.tuning.k_neighbours}, weights {ic.tuning.people_like_you_weight})."),
        ("- **New output contract `matching`** (`contracts/outputs.py`): per customer and product, the score and its "
        "three parts, the rank, the raw-sales score, the expert model's score and whether the expert model links "
        "the product to one of the customer's concerns. Rule-based and AI-based side by side."),
        "",
    ]


def _findings(it: dict, sim: dict | None) -> list[str]:
    abl = {x["name"]: x["hit_at_3"] for x in it["ablation"]}
    grid = it["tuning"]["grid"]
    w0 = max(g["hit"] for g in grid if g["weight"] == 0)
    best = max(g["hit"] for g in grid)
    m = {x["name"]: x for x in it["methods"]}
    names = [x["name"] for x in it["methods"]]
    out = ["## Findings and surprises\n"]
    out.append(f"- **People like you adds little.** On validation the best blend beats the regression alone by "
               f"{(best - w0) * 100:.1f} pts; on held-out customers, people like you alone reaches "
               f"{abl['People like you only']:.1%} against {abl['All three (chosen)']:.1%} for all three. Ten concern "
               "values per profile leave little for neighbours to add beyond the regression.")
    out.append(f"- **The combination signal earns its place**: affinity alone {abl['Affinity only']:.1%}, with "
               f"concern pairs {abl['Affinity and combination']:.1%}.")
    out.append(f"- **Raw sales is the trap the design expects.** Filtering on raw sales puts a campaign product in "
               f"the top 3 for {m[names[2]]['pushed_share']:.0%} of profiles, and its hit rate on kept take-ups "
               f"({m[names[2]]['hit_at_3']:.1%}) is no better than the expert model's.")
    if sim:
        low = [x for x in sim["e2"]["pairs"] if not x["met"]]
        if low:
            out.append("- **Why some planted pairs rank low.** The simulator adds a pair's lift to appeal, on the "
                       "probability scale; the regression works on the logit scale, where two main effects already "
                       "multiply. For " + " and ".join(
                           f"{x['l2']} (kept take-up with both {x['good_rate_both']:.2%}, main effects alone "
                           f"{x['good_rate_main_effects_only']:.2%})" for x in low)
                       + ", the main effects already cover the joint rate, so the pair term has nothing left to "
                       "learn. On held-out profiles with both concerns, the product is in the top 3 for "
                       + " and ".join(f"{x['l2']} {x['in_top3_both']:.0%} (one concern only {x['in_top3_one']:.0%})"
                                      for x in low)
                       + "; the rank above measures only the pair term.")
        out.append("- **Unplanned pairs score high too**, mostly with income shortfall (for example income shortfall "
                   "+ retirement short on the bond ladder). Customers with both concerns take up more of everything, "
                   "so the pair term partly carries take-up volume. These lifts are learned from the take-ups, but they "
                   "are not planted fit.")
    out.append("")
    return out
