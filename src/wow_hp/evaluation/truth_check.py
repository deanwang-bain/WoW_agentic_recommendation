"""Simulation only: what the models recovered, checked against what the simulator planted.

The only evaluation module that reads truth (`tests/test_truth_isolation.py`). Real data has no truth, so
everything here drops out when `simulator/` is replaced by loaders; every other check stays.

Steps 1–2 (M3):
- segments: adjusted Rand index of the AI-based, k-means and rule-based segments against the true segment,
  and how often the label-free name matches the true segment;
- goals: AI-based goals against true goals for customers without a fact-find (the models never saw them),
  with the goals implied by rule-based concerns as the baseline;
- E5: goals implied only by behaviour (no linked concern present), found by the AI-based model vs rules;
- concerns: rule-based and AI-based concerns against the true concerns at the as-of date, and the rules
  also at the month end before the logged months (true concerns fall as take-ups resolve them).

Step 3 (M4):
- E1: the learned concern-product links against the true fit; are the secondary links the expert model
  does not know found (positive weight in the outcome-weighted model, positive lift in the data)?
- E2: where each planted concern pair ranks among the 45 pairs the combination signal learned for its product;
- E3: the planted pushed products, their pushed share in the top 3 with raw sales and with outcome weighting;
- E11: matching side only, consolidation against the true "spread across banks" concern. The consent rule is
  step 4 (M5) and the consolidation uplift is step 6 (M7).

Step 4 (M5):
- E4: does the type preference separate the true yield seekers (yield taste above the median) from the rest,
  in the direction planted (seekers: structured and deposits; others: funds, ETFs and bonds)?
- ceiling: the same preference model, also given the true yield taste, segment and concern intensities, on
  the same split. How much top-1 accuracy the world allows; the bank never has these inputs.

Step 5 (M6):
- E6 confusion: the true daily stage against the model's stage at the end of each day (forward-filtered, as
  WoW runs it) on held-out customers, on all days and on days with a session; the rule-based stage and the
  smoothed stage (the whole year, for reference) alongside;
- E6 transition recovery: fitted transitions, long-run shares, event mixes and session levels against the
  planted ones; are the states named right (the assignment that best matches the truth is the anchors' one)?

Step 6 (M7):
- E7: the T-learner's uplift by maturity reminder lead band against the planted uplift by lead; is the best
  band the planted one (recovered), or do long leads at least beat short ones (partial)?
- E8: the observable anxiety score against the true anxious-after-drawdown state (AUC), and engagement and
  early redemption of product pushes by true state and by the score's flag;
- E10: the fitted number of free pushes a week and the opt-out slope beyond it against the planted ones.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, roc_auc_score

from wow_hp.config import Config, parse_target
from wow_hp.contracts.truth import read_truth
from wow_hp.evaluation.action import ActionEval
from wow_hp.evaluation.interest import HeldOut
from wow_hp.evaluation.matters import ece
from wow_hp.evaluation.stage import StageEval
from wow_hp.features import tables as T
from wow_hp.features.decisions import day_index
from wow_hp.features.goals import GoalInputs
from wow_hp.features.preference import inputs_for, preference_inputs
from wow_hp.models.preference import fit_preference
from wow_hp.models.stage import day_matrix
from wow_hp.models.uplift import push_rows
from wow_hp.rules.concerns import fired


def concerns_at(cfg: Config, when: pd.Timestamp, ids: pd.Index, tc: pd.DataFrame | None = None) -> pd.DataFrame:
    """Customers x concerns: true intensity at the end of `when` (starting rows plus dated changes)."""
    tc = read_truth("truth_concerns") if tc is None else tc
    tc = tc[tc["as_of"] < T.window_end(when)].sort_values("as_of", kind="stable")
    last = tc.groupby(["customer_id", "concern"])["intensity"].last().unstack()
    return last.reindex(index=ids, columns=cfg.taxonomy.concern_ids).fillna(0.0)


def starting_concerns(cfg: Config, ids: pd.Index) -> pd.DataFrame:
    tc = read_truth("truth_concerns")
    first = tc[tc["as_of"] == tc["as_of"].min()]
    return first.pivot(index="customer_id", columns="concern", values="intensity").reindex(
        index=ids, columns=cfg.taxonomy.concern_ids).fillna(0.0)


def _pr(flag: np.ndarray, truth: np.ndarray) -> dict:
    return {"precision": float(truth[flag].mean()) if flag.any() else None,
            "recall": float(flag[truth].mean()) if truth.any() else None}


def _auc(truth: np.ndarray, score: np.ndarray) -> float | None:
    return float(roc_auc_score(truth, score)) if 0 < truth.mean() < 1 else None


def check_who(cfg: Config, segments: pd.DataFrame, variants: dict[str, pd.Series] | None = None) -> dict:
    seg = segments.set_index("customer_id")
    truth = read_truth("truth_customers").set_index("customer_id")["segment"].reindex(seg.index)
    ari = {name: float(adjusted_rand_score(truth, seg[col]))
           for name, col in [("ai", "ai_segment"), ("baseline", "baseline_segment"), ("rule", "rule_segment"),
                             ("life_stage", "life_stage")]}
    for name, labels in (variants or {}).items():
        ari[name] = float(adjusted_rand_score(truth, labels.reindex(seg.index)))
    target = parse_target(cfg.models.who.sim_only["adjusted_rand_vs_truth"])
    confusion = pd.crosstab(seg["ai_segment"], truth).reindex(index=cfg.taxonomy.segment_ids,
                                                              columns=cfg.taxonomy.segment_ids).fillna(0)
    return {
        "ari_vs_truth": ari["ai"],
        "ari": ari,
        "rule_segments": int(seg["rule_segment"].nunique()),
        "named_agreement": float((seg["ai_segment"] == truth).mean()),
        "named_agreement_baseline": float((seg["baseline_segment"] == truth).mean()),
        "true_share": truth.value_counts(normalize=True).reindex(cfg.taxonomy.segment_ids).fillna(0).to_dict(),
        "confusion": {"rows_ai": cfg.taxonomy.segment_ids, "cols_truth": cfg.taxonomy.segment_ids,
                      "values": confusion.astype(int).to_numpy().tolist()},
        "target": cfg.models.who.sim_only["adjusted_rand_vs_truth"],
        "met": bool(target.met(ari["ai"])),
    }


def check_matters(cfg: Config, t: T.Tables, inputs: GoalInputs, goal_scores: pd.DataFrame,
                  concern_scores: pd.DataFrame) -> dict:
    m = cfg.models.matters
    tx = cfg.taxonomy
    ids = inputs.x.index
    thr = m.threshold
    as_of = pd.Timestamp(goal_scores["as_of"].iloc[0])
    g = goal_scores.pivot(index="customer_id", columns="goal", values="score").reindex(ids)
    split = goal_scores.drop_duplicates("customer_id").set_index("customer_id")["split"].reindex(ids)
    tg = read_truth("truth_goals").pivot(index="customer_id", columns="goal", values="has_goal")
    tg = tg.reindex(index=ids, columns=tx.goal_ids).fillna(False).astype(bool)
    start = starting_concerns(cfg, ids)
    unl = (split == "unlabelled").to_numpy()

    linked = {goal: [c.id for c in tx.concerns if c.goal == goal] for goal in tx.goal_ids}
    rule_goal = pd.DataFrame({goal: inputs.rule[[c for c in cs if c in inputs.rule.columns]].any(axis=1)
                              if any(c in inputs.rule.columns for c in cs) else False
                              for goal, cs in linked.items()}, index=ids).astype(bool)

    goals = []
    for goal in tx.goal_ids:
        truth = tg[goal].to_numpy()[unl]
        p = g[goal].to_numpy()[unl]
        goals.append({"goal": goal, "prevalence": float(truth.mean()),
                      "ai": _pr(p >= thr, truth),
                      "ai_calibration_error": ece(p, truth.astype(float), m.calibration_bins),
                      "ai_auc": _auc(truth, g[goal].to_numpy()[unl]),
                      "rule_implied": _pr(rule_goal[goal].to_numpy()[unl], truth)})

    signals = cfg.world.planted_effects.E5_unstated_goals.signals
    e5 = []
    for goal, sigs in signals.items():
        implied = tg[goal].to_numpy() & (start[linked[goal]].max(axis=1).to_numpy() == 0) & unl
        e5.append({"goal": goal, "signals": list(sigs), "customers": int(implied.sum()),
                   "ai_recall": float((g[goal].to_numpy()[implied] >= thr).mean()) if implied.any() else None,
                   "rule_recall": float(rule_goal[goal].to_numpy()[implied].mean()) if implied.any() else None})
    target = parse_target(m.sim_only["unstated_goal_recall"])
    ai_min = min(r["ai_recall"] for r in e5 if r["ai_recall"] is not None)
    rule_max = max(r["rule_recall"] for r in e5 if r["rule_recall"] is not None)
    e5_status = "recovered" if target.met(ai_min) and rule_max < ai_min else (
        "partial" if any(target.met(r["ai_recall"] or 0) for r in e5) else "missed")

    now = concerns_at(cfg, as_of, ids)
    c = concern_scores.set_index(["customer_id", "concern"])
    concerns = []
    for k in tx.concern_ids:
        truth = (now[k] > 0).to_numpy()
        score = c.xs(k, level="concern")["score"].reindex(ids).to_numpy()
        said = c.xs(k, level="concern")["mentions"].reindex(ids).to_numpy() > 0
        row = {"concern": k, "prevalence": float(truth.mean()), "ai_auc": _auc(truth, score),
               "ai": _pr(score >= thr, truth), "ai_or_text": _pr((score >= thr) | said, truth),
               "rule": _pr(inputs.rule[k].to_numpy(), truth) if k in inputs.rule.columns else None}
        concerns.append(row)

    # Rules at the month end before the logged months, when fewer concerns had been resolved.
    ends = T.month_ends(t)
    before = ends[len(ends) - cfg.world.calendar.decision_log_months - 1]
    cr = t["concerns_rule"]
    cr_b = cr[cr["as_of"] == before].set_index("customer_id").reindex(ids)
    rule_b = fired(cfg, cr_b)
    then = concerns_at(cfg, before, ids)
    rules_before = [{"concern": k, **_pr(rule_b[k].to_numpy(), (then[k] > 0).to_numpy())} for k in rule_b.columns]

    return {
        "as_of": str(as_of.date()),
        "goals_without_fact_find": goals,
        "customers_without_fact_find": int(unl.sum()),
        "e5": e5,
        "e5_status": e5_status,
        "e5_target": m.sim_only["unstated_goal_recall"],
        "concerns": concerns,
        "rules_before": {"as_of": str(before.date()), "concerns": rules_before},
    }


def steps_1_2(cfg: Config, t: T.Tables, inputs: GoalInputs, segments: pd.DataFrame, goal_scores: pd.DataFrame,
              concern_scores: pd.DataFrame, variants: dict[str, pd.Series] | None = None) -> dict:
    return {"who": check_who(cfg, segments, variants),
            "matters": check_matters(cfg, t, inputs, goal_scores, concern_scores)}


def _status(met: list[bool]) -> str:
    return "recovered" if all(met) else ("partial" if any(met) else "missed")


def check_interest(cfg: Config, interest: dict, art: dict, held: HeldOut) -> dict:
    """E1, E2, E3 and the matching side of E11, from the step 3 results and the fitted models."""
    ic = cfg.models.interest
    thr = cfg.models.matters.threshold
    concerns = list(cfg.taxonomy.concern_ids)
    l2 = list(art["l2"])
    eff = read_truth("truth_effects")
    sim = {k: parse_target(v) for k, v in ic.sim_only.items()}

    # E1: true fit vs the learned links. kind: expert (in products.yaml), secondary (planted, unknown to it).
    e1 = eff[(eff["effect"] == "E1") & eff["key_2"].notna()]
    background = float(eff.loc[(eff["effect"] == "E1") & (eff["key_1"] == "background"), "value"].iloc[0])
    fit = pd.DataFrame(background, index=concerns, columns=l2)
    kind = pd.DataFrame("background", index=concerns, columns=l2)
    for r in e1.itertuples():
        fit.loc[r.key_1, r.key_2] = r.value
        kind.loc[r.key_1, r.key_2] = r.key_3
    lift = pd.DataFrame(interest["lift"]["values"], index=interest["lift"]["l2"],
                        columns=interest["lift"]["concerns"]).T.reindex(index=concerns, columns=l2)
    weight = pd.DataFrame(art["models"]["good"].regression.main.T, index=concerns, columns=l2)
    links = pd.DataFrame({"fit": fit.stack(), "kind": kind.stack(), "lift_pts": lift.stack(),
                          "weight": weight.stack()}).rename_axis(["concern", "l2"]).reset_index()
    by_kind = []
    for k in ("expert", "secondary", "background"):
        m = links[links["kind"] == k]
        by_kind.append({"kind": k, "links": len(m), "positive_weight": float((m["weight"] > 0).mean()),
                        "positive_lift": float((m["lift_pts"] > 0).mean()),
                        "mean_lift_pts": float(m["lift_pts"].mean())})
    sec = next(r for r in by_kind if r["kind"] == "secondary")
    hit_met = next(r["met"] for r in interest["targets"] if r["metric"] == "hit_at_3_vs_expert_model")
    sec_met = bool(sim["secondary_links_found"].met(sec["positive_weight"]))
    not_bg = links["kind"] != "background"
    e1_out = {
        "by_kind": by_kind,
        "secondary_found": sec["positive_weight"],
        "secondary_target": ic.sim_only["secondary_links_found"],
        "secondary_met": sec_met,
        "secondary_vs_background_auc": _auc((links["kind"] == "secondary").to_numpy()[
            (links["kind"] != "expert").to_numpy()], links["weight"].to_numpy()[(links["kind"] != "expert").to_numpy()]),
        "spearman_lift_vs_fit": float(spearmanr(links["lift_pts"], links["fit"]).statistic),
        "spearman_weight_vs_fit_links": float(spearmanr(links.loc[not_bg, "weight"], links.loc[not_bg, "fit"]).statistic),
        "secondary_links": links[links["kind"] == "secondary"].sort_values(["concern", "l2"]).to_dict("records"),
        "hit_vs_expert_met": bool(hit_met),
        "status": _status([bool(hit_met), sec_met]),
    }

    # E2: rank of each planted pair among the pairs learned for its product, and the excess in the data.
    table = pd.DataFrame(interest["combination_table"])
    ex, y = art["examples"], art["labels"]["good"]
    train = (art["split"].reindex(ex["customer_id"]) == "train").to_numpy()
    present = ex[concerns].to_numpy(dtype=float)[train] >= thr
    yt = y[train]
    h_present = held.examples[concerns].to_numpy(dtype=float) >= thr
    e2 = []
    for r in eff[eff["effect"] == "E2"].itertuples():
        a, b, prod = r.key_1, r.key_2, r.key_3
        row = table[(table["l2"] == prod) & (((table["concern_a"] == a) & (table["concern_b"] == b))
                                             | ((table["concern_a"] == b) & (table["concern_b"] == a)))]
        ia, ib, j = concerns.index(a), concerns.index(b), l2.index(prod)
        both = present[:, ia] & present[:, ib]
        only_a, only_b = present[:, ia] & ~present[:, ib], ~present[:, ia] & present[:, ib]
        neither = ~present[:, ia] & ~present[:, ib]
        rate = {name: float(yt[m, j].mean()) if m.any() else None
                for name, m in (("both", both), ("a_only", only_a), ("b_only", only_b), ("neither", neither))}
        # What main effects alone give on the logit scale (odds multiply), approximately for small rates.
        mult = (rate["a_only"] * rate["b_only"] / rate["neither"]
                if None not in (rate["a_only"], rate["b_only"]) and rate["neither"] else None)
        rank = int(row["rank_for_l2"].iloc[0]) if len(row) else None
        # Held-out profiles: is the product in the top 3 with both concerns, and with one of them?
        top = (held.score > held.score[:, [held.l2.index(prod)]]).sum(axis=1) < ic.top_n
        h_both = h_present[:, ia] & h_present[:, ib]
        h_one = h_present[:, ia] ^ h_present[:, ib]
        e2.append({"concern_a": a, "concern_b": b, "l2": prod, "planted_lift": float(r.value),
                   "profiles_with_both": int(both.sum()),
                   "rank_for_l2": rank, "pairs_for_l2": int((table["l2"] == prod).sum()),
                   "learned_lift_pts": float(row["lift_pts"].iloc[0]) if len(row) else None,
                   "coef": float(row["coef"].iloc[0]) if len(row) else None,
                   "good_rate_both": rate["both"], "good_rate_a_only": rate["a_only"],
                   "good_rate_b_only": rate["b_only"], "good_rate_neither": rate["neither"],
                   "good_rate_main_effects_only": mult,
                   "in_top3_both": float(top[h_both].mean()) if h_both.any() else None,
                   "in_top3_one": float(top[h_one].mean()) if h_one.any() else None,
                   "met": rank is not None and bool(sim["combination_rank_max"].met(rank))})
    e2_out = {"pairs": e2, "target": ic.sim_only["combination_rank_max"],
              "found": int(sum(p["met"] for p in e2)), "status": _status([p["met"] for p in e2])}

    # E3: the planted pushed products, and their share of top 3s with each method.
    e3 = eff[eff["effect"] == "E3"]
    pushed = sorted(e3["key_1"].unique())
    resolve = e3[e3["key_3"] == "resolve_rate"].set_index("key_1")["value"].to_dict()
    methods = {m["name"]: m["pushed_share"] for m in interest["methods"]}
    raw, chosen = interest["methods"][2]["pushed_share"], interest["methods"][3]["pushed_share"]
    limit = parse_target(ic.targets["pushed_share_in_top3_max"])
    e3_out = {
        "planted_pushed": pushed,
        "campaign_list_matches": sorted(ic.campaign_products) == pushed,
        "planted_resolve_rate": resolve,
        "observed_good_share": interest["campaign_good_share"],
        "pushed_share": methods,
        "raw_sales": raw, "weighted_by_outcome": chosen,
        "status": _status([sorted(ic.campaign_products) == pushed, raw > chosen, bool(limit.met(chosen))]),
    }

    # E11, matching side: consolidation for held-out profiles with and without the true concern.
    tc = read_truth("truth_concerns")
    hx = held.examples
    true_spread = np.zeros(len(hx), dtype=bool)
    for c in hx["cutoff"].unique():
        m = (hx["cutoff"] == c).to_numpy()
        ids = pd.Index(hx.loc[m, "customer_id"])
        true_spread[m] = (concerns_at(cfg, pd.Timestamp(c), ids, tc)["spread_across_banks"] > 0).to_numpy()
    j = held.l2.index("consolidation")
    rank = (held.score > held.score[:, [j]]).sum(axis=1) + 1
    in_top = rank <= ic.top_n
    e11_out = {
        "profiles": len(hx), "true_spread_share": float(true_spread.mean()),
        "in_top3_with_true_concern": float(in_top[true_spread].mean()) if true_spread.any() else None,
        "in_top3_without": float(in_top[~true_spread].mean()) if (~true_spread).any() else None,
        "score_auc_vs_true_concern": _auc(true_spread, held.score[:, j]),
        "planted_uplift_per_held_away_share": float(eff.loc[
            (eff["effect"] == "E11") & (eff["key_1"] == "consolidation_uplift_per_held_away_share"), "value"].iloc[0]),
        "status": "matching side only: the consent rule is step 4 (M5), the uplift step 6 (M7)",
    }
    return {"e1": e1_out, "e2": e2_out, "e3": e3_out, "e11": e11_out}


def check_product(cfg: Config, product: dict, art: dict, t: T.Tables) -> dict:
    """E4 and the preference ceiling, from the fitted preference model (`preference.joblib`)."""
    pe = cfg.world.planted_effects.E4_type_preference
    eff = read_truth("truth_effects")
    median = float(eff.loc[(eff["effect"] == "E4") & (eff["key_1"] == "yield_taste_median"), "value"].iloc[0])
    tcust = read_truth("truth_customers").set_index("customer_id")
    model = art["model"]
    as_of = pd.Timestamp(art["as_of"])
    pref = model.predict(preference_inputs(cfg, t, as_of))
    seeker = (tcust["yield_taste"].reindex(pref.index) > median).to_numpy()
    lean = (pref[list(pe.yield_seekers_prefer)].sum(axis=1) - pref[list(pe.others_prefer)].sum(axis=1)).to_numpy()
    groups = {"yield seekers": seeker, "others": ~seeker}
    predicted = {g: {k: float(v) for k, v in pref[m].mean().items()} for g, m in groups.items()}

    ex = art["examples"]
    owner_seeker = (tcust["yield_taste"].reindex(ex["customer_id"]) > median).to_numpy()
    realised = {g: {k: float(v) for k, v in ex.loc[m, "type"].value_counts(normalize=True).items()}
                for g, m in (("yield seekers", owner_seeker), ("others", ~owner_seeker))}

    def share(d: dict, types: list[str]) -> float:
        return float(sum(d.get(x, 0.0) for x in types))

    sp, op = list(pe.yield_seekers_prefer), list(pe.others_prefer)
    direction = (share(predicted["yield seekers"], sp) > share(predicted["others"], sp)
                 and share(predicted["others"], op) > share(predicted["yield seekers"], op))
    auc = _auc(seeker, lean)
    target = parse_target(cfg.models.product.sim_only["yield_seeker_auc"])
    met = auc is not None and bool(target.met(auc))
    status = "recovered" if met and direction else ("partial" if direction else "missed")

    # Ceiling: the same model with the true traits and concern intensities at each take-up's month end.
    split = art["split"].reindex(ex["customer_id"]).to_numpy()
    x = inputs_for(cfg, t, ex)
    tc = read_truth("truth_concerns")
    intensity = pd.DataFrame(index=ex.index, columns=cfg.taxonomy.concern_ids, dtype=float)
    for when, grp in ex.groupby("as_of"):
        now = concerns_at(cfg, pd.Timestamp(when), pd.Index(grp["customer_id"].unique()), tc)
        intensity.loc[grp.index] = now.reindex(grp["customer_id"]).to_numpy()
    seg = {s: i for i, s in enumerate(cfg.taxonomy.segment_ids)}
    x_true = x.assign(true_yield_taste=tcust["yield_taste"].reindex(ex["customer_id"]).to_numpy(),
                      true_segment=tcust["segment"].reindex(ex["customer_id"]).map(seg).to_numpy(),
                      **{f"true_{c}": intensity[c].astype(float).to_numpy() for c in cfg.taxonomy.concern_ids})
    tr, te = split == "train", split == "test"
    ceiling = fit_preference(cfg, x_true[tr], ex.loc[tr, "type"])
    top1 = float((ceiling.predict(x_true[te]).idxmax(axis=1).to_numpy() == ex.loc[te, "type"].to_numpy()).mean())
    return {
        "e4": {"yield_taste_median": median, "seeker_share": float(seeker.mean()), "auc": auc,
               "target": cfg.models.product.sim_only["yield_seeker_auc"], "direction_right": bool(direction),
               "predicted": predicted, "realised": realised,
               "seekers_prefer": sp, "others_prefer": op, "status": status},
        "ceiling": {"pref_top1": top1, "pref_top1_popular": product["pref_top1_popular"],
                    "vs_popular": top1 - product["pref_top1_popular"],
                    "inputs_added": ["true yield taste", "true segment", "true concern intensities"]},
    }


def _confusion(truth: np.ndarray, pred: np.ndarray, k: int) -> np.ndarray:
    """Rows: true stage; columns: model stage; each row sums to 1."""
    m = np.zeros((k, k))
    np.add.at(m, (truth, pred), 1)
    return m / np.maximum(m.sum(axis=1, keepdims=True), 1)


def check_when(cfg: Config, when: dict, ev: StageEval) -> dict:
    """E6: the stage model against the true stages and the planted stage dynamics."""
    tx = cfg.taxonomy
    stages = tx.stage_ids
    k = len(stages)
    st, model = ev.store, ev.model
    ids = st.ids[ev.test_rows]
    ts = read_truth("truth_stages")
    ts = ts[ts["customer_id"].isin(ids)]
    day = ((ts["date"].to_numpy(dtype="datetime64[ns]") - st.days[0].to_datetime64()) // np.timedelta64(1, "D"))
    ok = (day >= 0) & (day < len(st.days))
    truth = np.full((len(ids), len(st.days)), -1, dtype=np.int8)
    truth[ids.get_indexer(ts["customer_id"])[ok], day[ok]] = pd.Categorical(ts["stage"], categories=stages).codes[ok]
    anxious = np.zeros_like(truth, dtype=bool)
    anxious[ids.get_indexer(ts["customer_id"])[ok], day[ok]] = ts["anxious_after_drawdown"].to_numpy()[ok]
    valid = truth >= 0
    active = valid & (st.sessions[ev.test_rows] > 0)

    filtered = ev.filtered.alpha.argmax(axis=2)
    x = day_matrix(st, ev.test_rows)
    smoothed = model.hmm.predict_proba(x, np.full(len(ids), len(st.days))).argmax(axis=1).reshape(len(ids), -1)
    rule = ev.rule_days

    def acc(pred: np.ndarray, where: np.ndarray) -> float:
        return float((pred[where] == truth[where]).mean())

    conf = _confusion(truth[valid], filtered[valid], k)
    conf_active = _confusion(truth[active], filtered[active], k)
    conf_rule = _confusion(truth[valid], rule[valid], k)
    rr, cc = linear_sum_assignment(-conf_active)
    named_right = float((cc[np.argsort(rr)] == np.arange(k)).mean())

    tr = cfg.world.planted_effects.E6_stage_dynamics.transitions
    p_true = np.array([[tr[a][b] for b in stages] for a in stages])
    vals, vecs = np.linalg.eig(p_true.T)
    pi_true = np.real(vecs[:, np.argmin(np.abs(vals - 1))])
    pi_true = pi_true / pi_true.sum()
    p_fit = np.asarray(when["transitions"])
    err = np.abs(p_fit - p_true)
    sp = cfg.world.stage_process
    mult = np.array([sp.session_multiplier[s] for s in stages])
    rate_true = mult / float(pi_true @ mult)
    em_true = np.array([[sp.emissions[s].get(e, 0.0) for e in model.events] for s in stages])
    em_true = em_true / em_true.sum(axis=1, keepdims=True)
    tv = 0.5 * np.abs(model.emission - em_true).sum(axis=1)

    targets = cfg.models.when.sim_only
    mae = float(err.mean())
    checks = {"transition_mae": mae, "states_named_right": named_right}
    met = {m: bool(parse_target(t).met(checks[m])) for m, t in targets.items()}
    hub = stages.index(tx.hub)
    return {"e6": {
        "transition_mae": mae, "transition_max_error": float(err.max()),
        "transitions_true": p_true.round(4).tolist(), "transitions_fit": p_fit.tolist(),
        "stationary_true": pi_true.tolist(), "stationary_fit": when["stationary"],
        "occupancy_true": {s: float((truth[valid] == i).mean()) for i, s in enumerate(stages)},
        "session_rate_true": rate_true.tolist(), "session_rate_fit": when["session_rate"],
        "emission_tv": dict(zip(stages, tv.round(4).tolist(), strict=True)),
        "states_named_right": named_right, "best_match": [stages[c] for c in cc[np.argsort(rr)]],
        "targets": [{"metric": m, "value": checks[m], "target": t, "met": met[m]} for m, t in targets.items()],
        "status": _status(list(met.values())),
    }, "confusion": {
        "filtered": conf.round(4).tolist(), "filtered_active": conf_active.round(4).tolist(),
        "rule": conf_rule.round(4).tolist(),
        "accuracy": {"filtered": acc(filtered, valid), "filtered_active": acc(filtered, active),
                     "smoothed": acc(smoothed, valid), "rule": acc(rule, valid), "rule_active": acc(rule, active),
                     "always_hub": float((truth[valid] == hub).mean()),
                     "filtered_anxious": acc(filtered, valid & anxious),
                     "filtered_calm": acc(filtered, valid & ~anxious)},
        "recall": dict(zip(stages, np.diag(conf).round(4).tolist(), strict=True)),
        "recall_rule": dict(zip(stages, np.diag(conf_rule).round(4).tolist(), strict=True)),
        "active_day_share": float(active.sum() / valid.sum()), "anxious_day_share": float(anxious[valid].mean()),
    }}


# ------------------------------------------------------------------------------------------------------ step 6

AUC_SAMPLE = 1_000_000


def planted_lead_bands(cfg: Config, eff: pd.DataFrame) -> pd.DataFrame:
    """E7: the planted reinvestment uplift of a contact, averaged over the days of each lead band."""
    pts = eff[(eff["effect"] == "E7") & (eff["key_1"] == "uplift")]
    x = pts["key_2"].astype(float).to_numpy()
    order = np.argsort(x)
    x, y = x[order], pts["value"].to_numpy(dtype=float)[order]
    return pd.DataFrame([{"band": f"{lo}–{hi}", "uplift": float(np.interp(np.arange(lo, hi + 1), x, y).mean())}
                         for lo, hi in cfg.models.action.lead_bands])


def check_action(cfg: Config, action: dict, ev: ActionEval) -> dict:
    """E7, E8, E10: the step 6 measures against the planted effects."""
    eff = read_truth("truth_effects")

    # E7: maturity timing
    planted = planted_lead_bands(cfg, eff)
    best_planted = planted.iloc[int(planted["uplift"].argmax())]["band"]
    model = pd.DataFrame(action["lead"]["model_bands"]).set_index("band")["uplift"].reindex(planted["band"])
    direct = pd.DataFrame(action["lead"]["direct_bands"]).set_index("band")["uplift"].reindex(planted["band"])
    bands = cfg.models.action.lead_bands
    long = [f"{lo}–{hi}" for lo, hi in bands if lo >= 15]
    short = [f"{lo}–{hi}" for lo, hi in bands if hi < 15]
    best_model = action["lead"]["best_band"]
    long_beats_short = bool(model[long].min() > model[short].max())
    e7_status = "recovered" if best_model == best_planted else ("partial" if long_beats_short else "missed")
    e7 = {"planted_bands": planted.to_dict(orient="records"), "planted_best_band": best_planted,
          "model_best_band": best_model, "model_best_band_test": action["lead"]["best_band_test"],
          "direct_best_band": action["lead"]["best_band_direct"], "long_beats_short": long_beats_short,
          "model_mae_pts": float(100 * (model - planted["uplift"].to_numpy()).abs().mean()),
          "direct_mae_pts": float(100 * (direct - planted["uplift"].to_numpy()).abs().mean()),
          "status": e7_status}

    # E8: anxiety after a drawdown
    st = ev.store
    ts = read_truth("truth_stages")
    day = ((ts["date"].to_numpy(dtype="datetime64[ns]") - st.days[0].to_datetime64()) // np.timedelta64(1, "D"))
    rows = st.ids.get_indexer(ts["customer_id"])
    ok = (day >= 0) & (day < len(st.days)) & (rows >= 0)
    anxious = np.zeros((len(st.ids), len(st.days)), dtype=bool)
    anxious[rows[ok], day[ok]] = ts["anxious_after_drawdown"].to_numpy(dtype=bool)[ok]
    f = ev.frame
    first = pd.Timestamp(f["ts"].min()).normalize()
    d0 = int((first - st.days[0]).days)
    score = ev.anxiety[:, d0: len(st.days)]
    truth = anxious[:, d0:]
    rng = np.random.default_rng(cfg.world.seed)
    pick = rng.choice(score.size, min(AUC_SAMPLE, score.size), replace=False)
    auc = _auc(truth.ravel()[pick], score.ravel()[pick])
    thr = cfg.policies.pushes.cooling_off_anxiety
    treated, _ = push_rows(f)
    idea = treated & (f["action"] == "show_products").to_numpy()
    fr = st.rows(pd.Index(f["customer_id"]))
    fd = day_index(st, f["ts"])
    true_anx = anxious[fr, fd]
    flagged = f["anxiety"].to_numpy(dtype=float) > thr
    eng = f["engaged"].to_numpy(dtype=float)
    red = f["early_redemption"]
    has_red = red.notna().to_numpy()
    redv = red.astype(float).to_numpy()

    def by(mask: np.ndarray) -> dict:
        return {"engaged": float(np.nanmean(eng[idea & mask])) if (idea & mask).any() else None,
                "early_redemption": float(np.nanmean(redv[idea & mask & has_red])) if (idea & mask & has_red).any()
                else None, "n": int((idea & mask).sum())}

    target = cfg.models.action.sim_only["anxiety_auc"]
    auc_met = auc is not None and bool(parse_target(target).met(auc))
    an = action["anxiety"]
    met = [auc_met, an["engagement_drop"] < 0, an["early_redemption_rise"] > 0]
    e8 = {"anxiety_auc": auc, "target": target, "auc_met": auc_met,
          "true_anxious": by(true_anx), "true_calm": by(~true_anx),
          "flag_precision": float(true_anx[idea & flagged].mean()) if (idea & flagged).any() else None,
          "flag_recall": float(flagged[idea & true_anx].mean()) if (idea & true_anx).any() else None,
          "true_anxious_share_decisions": float(true_anx[idea].mean()) if idea.any() else None,
          "planted_engagement": float(eff.loc[(eff["effect"] == "E8") & (eff["key_1"] == "idea_push_engagement_uplift"),
                                              "value"].iloc[0]),
          "planted_early_redemption": float(eff.loc[(eff["effect"] == "E8")
                                                    & (eff["key_1"] == "early_redemption_uplift"), "value"].iloc[0]),
          "status": _status(met)}

    # E10: push fatigue
    free = int(eff.loc[(eff["effect"] == "E10") & (eff["key_1"] == "free_pushes_per_week"), "value"].iloc[0])
    per = float(eff.loc[(eff["effect"] == "E10") & (eff["key_1"] == "opt_out_per_extra_push"), "value"].iloc[0])
    fat = action["fatigue"]
    knee_ok = fat["knee"] == free
    ratio = fat["slope"] / per if per else float("nan")
    slope_ok = 0.5 <= ratio <= 2.0
    e10 = {"planted_free_pushes": free, "planted_per_extra_push": per, "knee": fat["knee"], "slope": fat["slope"],
           "slope_ratio": ratio, "knee_ok": bool(knee_ok), "slope_ok": bool(slope_ok),
           "status": "recovered" if knee_ok and slope_ok else ("partial" if knee_ok or slope_ok else "missed")}
    return {"e7": e7, "e8": e8, "e10": e10}

