"""Step 3 checks on held-out customers. No truth: outcomes are the bank's own take-up records.

For every held-out customer and cutoff, each method lists its top `interest.top_n` L2 products. Against the
good take-ups that followed (resolved and held 90 days):
- hit rate in the top 3: share of profiles with a good take-up whose top 3 contains one;
- precision in the top 3: share of the top 3 that were taken up and kept;
- pushed share: share of profiles whose top 3 holds a campaign product (`interest.campaign_products`).
Methods, in the order the dashboard shows them: most popular, expert model (rule-based), filtering on raw
sales, filtering weighted by outcome (the AI-based model WoW uses).

Also: the lift heatmap (concern x L2, percentage points, training customers), the concern pairs the
combination signal learned (each pair's own term, in points, for training customers with both concerns), the chosen model's parts one at a time, and consolidation by visible held-away
share (E11 needs consent to see it).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pandas as pd
from scipy.special import expit

from wow_hp.config import Config
from wow_hp.features import tables as T
from wow_hp.features.interactions import GOOD, RAW
from wow_hp.models.matching import expert_scores, top_n

METHODS = ("Most popular products", "Expert model (rule-based)", "Filtering on raw sales",
           "Filtering weighted by outcome")


def _metrics(scores: np.ndarray, y_good: np.ndarray, y_raw: np.ndarray, popularity: np.ndarray, n: int,
             campaign: np.ndarray) -> dict:
    top = top_n(scores, popularity, n)
    good, raw = np.take_along_axis(y_good, top, 1), np.take_along_axis(y_raw, top, 1)
    has, has_raw = y_good.sum(axis=1) > 0, y_raw.sum(axis=1) > 0
    return {"hit_at_3": float(good[has].max(axis=1).mean()), "precision_at_3": float(good[has].mean(axis=1).mean()),
            "pushed_share": float(campaign[top].any(axis=1).mean()),
            "hit_at_3_any_takeup": float(raw[has_raw].max(axis=1).mean())}


@dataclass
class HeldOut:
    """The held-out profiles and the chosen model's scores on them, for the simulation-only check."""

    examples: pd.DataFrame  # customer_id, cutoff, one column per concern
    score: np.ndarray  # profiles x L2
    l2: list[str]
    good: np.ndarray  # profiles x L2: a kept take-up followed in the window
    popularity: np.ndarray  # L2: take-ups among training customers (the tie-break)


def interest_checks(cfg: Config, t: T.Tables, art: dict, log=print) -> tuple[dict, HeldOut]:
    ic = cfg.models.interest
    thr = cfg.models.matters.threshold
    concerns = cfg.taxonomy.concern_ids
    ex, y, l2, pop = art["examples"], art["labels"], art["l2"], art["popularity"]
    models = art["models"]
    split = art["split"].reindex(ex["customer_id"]).to_numpy()
    test, train = split == "test", split == "train"
    p = ex[concerns].to_numpy(dtype=float)
    campaign = np.isin(l2, ic.campaign_products)
    yg, yr = y[GOOD].astype(float), y[RAW].astype(float)

    log("  step 3: held-out customers, four methods")
    pt = p[test]
    idx = models[GOOD].neighbours.neighbours(pt)
    parts = models[GOOD].parts(pt, idx)
    scores = {METHODS[0]: np.tile(pop, (len(pt), 1)), METHODS[1]: expert_scores(cfg, pt, l2),
              METHODS[2]: models[RAW].score(pt, idx), METHODS[3]: parts["score"]}
    methods = [{"name": name, **_metrics(s, yg[test], yr[test], pop, ic.top_n, campaign)}
               for name, s in scores.items()]
    ablation = [{"name": name, **_metrics(s, yg[test], yr[test], pop, ic.top_n, campaign)} for name, s in {
        "People like you only": parts["people_like_you"],
        "Affinity only": parts["affinity"],
        "Affinity and combination": parts["affinity"] + parts["combination"],
        "All three (chosen)": parts["score"]}.items()]
    chosen, expert = methods[3], methods[1]

    cut = ex["cutoff"].to_numpy()[test]
    top_c = top_n(parts["score"], pop, ic.top_n)
    top_e = top_n(scores[METHODS[1]], pop, ic.top_n)
    has = yg[test].sum(axis=1) > 0
    by_cutoff = []
    for c in np.unique(cut):
        m = (cut == c) & has
        by_cutoff.append({"cutoff": str(pd.Timestamp(c).date()), "profiles": int(m.sum()),
                          "chosen": float(np.take_along_axis(yg[test][m], top_c[m], 1).max(axis=1).mean()),
                          "expert": float(np.take_along_axis(yg[test][m], top_e[m], 1).max(axis=1).mean())})

    present = p[train] >= thr
    rate_in = np.array([[yg[train][present[:, j], i].mean() if present[:, j].any() else np.nan
                         for j in range(len(concerns))] for i in range(len(l2))])
    rate_out = np.array([[yg[train][~present[:, j], i].mean() if (~present[:, j]).any() else np.nan
                          for j in range(len(concerns))] for i in range(len(l2))])
    lift = (rate_in - rate_out) * 100

    # Each pair's own term: how much the score drops for customers with both concerns if that term is removed.
    reg, w = models[GOOD].regression, models[GOOD].weight
    main, pairs = reg.logits(p[train])
    full = expit(main + pairs)
    pair_rows = []
    for k, (a, b) in enumerate(reg.pairs):
        both = present[:, a] & present[:, b]
        if not both.any():
            continue
        term = (p[train][both, a] * p[train][both, b])[:, None] * reg.pair[None, :, k]
        mean = ((1 - w) * (full[both] - expit(main[both] + pairs[both] - term))).mean(axis=0)
        for i, prod in enumerate(l2):
            pair_rows.append({"concern_a": concerns[a], "concern_b": concerns[b], "l2": prod,
                              "profiles": int(both.sum()), "lift_pts": float(mean[i] * 100),
                              "coef": float(reg.pair[i, k])})
    pairs_df = pd.DataFrame(pair_rows)
    pairs_df["rank_for_l2"] = pairs_df.groupby("l2")["lift_pts"].rank(ascending=False, method="min").astype(int)

    out = {
        "model": "Neighbourhood filtering on concern profiles plus concern affinity and concern pairs, "
                 "weighted by outcome",
        "as_of": str(pd.Timestamp(art["as_of"]).date()),
        "cutoffs": [str(pd.Timestamp(c).date()) for c in art["cutoffs"]],
        "window_days": ic.window_days,
        "profiles": {"train": int(train.sum()), "test": int(test.sum()),
                     "test_with_good_takeup": int(has.sum())},
        "tuning": art["tuning"],
        "methods": methods,
        "hit_vs_expert": chosen["hit_at_3"] - expert["hit_at_3"],
        "pushed_share": chosen["pushed_share"],
        "ablation": ablation,
        "by_cutoff": by_cutoff,
        "lift": {"concerns": list(concerns), "l2": l2, "values": np.round(lift, 2).tolist()},
        "combinations": pairs_df.sort_values("lift_pts", ascending=False).head(12).to_dict("records"),
        "combination_table": pairs_df.to_dict("records"),
        "campaign_products": list(ic.campaign_products),
        "campaign_good_share": _campaign_outcomes(t, ic.campaign_products),
        "consolidation": _consolidation(cfg, t, ex[test], parts["score"], yg[test], l2, pop),
    }
    return out, HeldOut(ex[test].reset_index(drop=True), parts["score"], list(l2), yg[test], pop)


def _campaign_outcomes(t: T.Tables, products: list[str]) -> dict:
    """Share of each product's closed take-ups (outside WoW) that resolved a concern and were held."""
    tk = t["takeup"]
    tk = tk[tk["tracking_id"].isna() & tk["resolved"].notna()]
    good = tk["resolved"].astype(bool) & tk["held_90d"].astype(bool)
    by = good.groupby(tk["l2"]).mean()
    others = good[~tk["l2"].isin(products)].mean()
    return {**{p: float(by.get(p, np.nan)) for p in products}, "other_products": float(others)}


def _consolidation(cfg: Config, t: T.Tables, ex: pd.DataFrame, scores: np.ndarray, yg: np.ndarray, l2: list[str],
                   pop: np.ndarray) -> list[dict]:
    """E11, observable: consolidation by the held-away share the bank can see (consent only)."""
    j = l2.index("consolidation") if "consolidation" in l2 else None
    if j is None:
        return []
    pf = t["profile_features"][["customer_id", "as_of", "held_away_share"]]
    seen = ex[["customer_id", "cutoff"]].merge(pf, left_on=["customer_id", "cutoff"],
                                               right_on=["customer_id", "as_of"], how="left")["held_away_share"]
    rank = (scores > scores[:, [j]]).sum(axis=1) + 1
    edges = [0.0, *cfg.models.interest.held_away_bands, 1.0 + 1e-9]
    rows = []
    no = seen.isna().to_numpy()
    groups = [("no consent", no)] + [
        (f"{lo:.2f}–{hi:.2f}" if hi <= 1 else f"{lo:.2f} and above",
         (~no) & (seen.to_numpy() >= lo) & (seen.to_numpy() < hi)) for lo, hi in pairwise(edges)]
    for name, m in groups:
        if not m.any():
            continue
        rows.append({"held_away": name, "profiles": int(m.sum()), "score": float(scores[m, j].mean()),
                     "in_top3": float((rank[m] <= cfg.models.interest.top_n).mean()),
                     "good_takeup": float(yg[m, j].mean())})
    return rows
