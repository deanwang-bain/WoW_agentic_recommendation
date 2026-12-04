"""Step 4 checks. No truth: rules are audited against the bank's own tables; preference against take-ups.

- **Suitability breaches**: every pick re-checked from the raw tables, independently of `rules/suitability.py`
  (risk above profile, complex without CKA and not routed, routed without an RM, a concentrated exposure,
  an L3 product not on the shelf, a ticket above investable cash, consent missing, more than one pick per L1,
  more than three picks). Target 0.
- **Replay**: step 4 rerun on the same inputs with every table's rows shuffled; share of customers whose
  outcomes, picks, L3 products and reasons come back identical. Target 1.0.
- **Preference**: top-1 accuracy of the product type on held-out customers' take-ups, against always
  naming the most common type.
- **Ordering on held-out profiles** (the step 3 check, carried on): hit rate in the top 3 with the step 3 order,
  with the house view, with type preference, and for what step 4 would show after the rules.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from wow_hp.config import PRODUCT_TYPES, Config
from wow_hp.evaluation.interest import HeldOut
from wow_hp.features import tables as T
from wow_hp.features.preference import inputs_for, preference_inputs
from wow_hp.models.matching import top_n
from wow_hp.models.preference import PreferenceModel
from wow_hp.models.train_product import run_step_4, step3_matrices
from wow_hp.rules.suitability import RuleInputs, Shelf, fit_products, order_scores

DECISION_COLUMNS = ["outcome", "pick", "l3", "reason"]


def audit(cfg: Config, fit: pd.DataFrame, t: T.Tables) -> dict:
    """Re-check every pick from the raw tables. Returns breach counts by rule."""
    po = cfg.policies
    as_of = pd.Timestamp(fit["as_of"].iloc[0])
    picks = fit[fit["pick"].notna()].reset_index(drop=True)
    cu = t["customers"].set_index("customer_id").loc[picks["customer_id"]].reset_index(drop=True)
    cr = t["concerns_rule"]
    cr = cr[cr["as_of"] == as_of].set_index("customer_id").loc[picks["customer_id"]].reset_index(drop=True)
    l2 = t["products_l2"].set_index("l2").loc[picks["l2"]].reset_index(drop=True)
    l3 = t["products_l3"].set_index("l3").reindex(picks["l3"]).reset_index(drop=True)
    cash = cr["aum"] * cr["cash_share"]
    over = cr["max_exposure_share"] > po.concentration_limit
    routed = picks["outcome"] == "route"
    complex_ = l2["complex"].astype(bool)
    by_pick = {
        "risk above profile": l2["risk"] > cu["risk_profile"] + po.suitability.max_risk_above_profile,
        "complex without CKA, not routed": complex_ & ~cu["cka_passed"].astype(bool) & ~routed,
        "routed without an RM": routed & cu["rm_id"].isna(),
        "routed although CKA passed": routed & cu["cka_passed"].astype(bool),
        "adds to a concentrated exposure": over & ((l2["adds_to"] == cr["max_exposure"])
                                                   | (picks["l3"] == cr["max_exposure"])),
        "L3 product not on the shelf": l3["l2"].isna() | (l3["l2"] != picks["l2"])
                                      | (l3["launch_date"] > as_of),
        "ticket above investable cash": l3["min_ticket"] > cash,
        "consent missing": picks["l2"].isin(po.consent_needed) & ~cu["consent_data_sharing"].astype(bool),
    }
    if not po.ticket_size.use_investable_cash:
        by_pick["ticket above investable cash"] = pd.Series(False, index=picks.index)
    per_l1 = picks.groupby(["customer_id", "l1"]).size()
    per_customer = picks.groupby("customer_id").size()
    by_customer = {
        "more than the allowed picks per L1": int((per_l1 > po.diversity.max_per_l1_in_top3).sum()),
        "more than three picks": int((per_customer > cfg.models.interest.top_n).sum()),
    }
    counts = {k: int(v.fillna(False).astype(bool).sum()) for k, v in by_pick.items()} | by_customer
    any_pick = np.column_stack([v.fillna(False).astype(bool).to_numpy() for v in by_pick.values()]).any(axis=1)
    return {"picks": len(picks), "customers": int(fit["customer_id"].nunique()),
            "breaches": int(any_pick.sum()) + sum(by_customer.values()), "by_rule": counts}


def replay(cfg: Config, t: T.Tables, fit: pd.DataFrame, matching: pd.DataFrame, model: PreferenceModel,
           seed: int) -> dict:
    """Step 4 again on the same inputs, every table's rows shuffled. Compares decisions per customer."""
    rng = np.random.default_rng(seed)
    shuffled = {k: v.sample(frac=1.0, random_state=int(rng.integers(2**31 - 1))).reset_index(drop=True)
                for k, v in t.items()}
    m = matching.sample(frac=1.0, random_state=int(rng.integers(2**31 - 1)))
    score, rank = step3_matrices(m)
    again, _ = run_step_4(cfg, shuffled, pd.Timestamp(fit["as_of"].iloc[0]), score, rank, model)
    key = ["customer_id", "l2"]
    a = fit.sort_values(key).reset_index(drop=True)
    b = again.sort_values(key).reset_index(drop=True)
    same = np.ones(len(a), dtype=bool)
    for c in DECISION_COLUMNS:
        same &= (a[c].astype("string").fillna("<missing>") == b[c].astype("string").fillna("<missing>")).to_numpy()
    numeric = np.isclose(a["order_score"], b["order_score"], rtol=1e-9, atol=1e-12)
    per_customer = pd.Series(same & numeric).groupby(a["customer_id"]).all()
    return {"customers": len(per_customer), "identical": float(per_customer.mean()),
            "rows_different": int((~(same & numeric)).sum())}


def preference_checks(cfg: Config, t: T.Tables, art: dict) -> dict:
    model: PreferenceModel = art["model"]
    ex = art["examples"]
    test = (art["split"].reindex(ex["customer_id"]) == "test").to_numpy()
    held = ex[test]
    p = model.predict(inputs_for(cfg, t, held))
    truth = held["type"].to_numpy()
    order = np.argsort(-p.to_numpy(), axis=1)
    cols = np.array(p.columns)
    top1 = cols[order[:, 0]]
    top2 = (cols[order[:, :2]] == truth[:, None]).any(axis=1)
    popular = model.base.idxmax()
    per_type = []
    for typ in PRODUCT_TYPES:
        is_t, said = truth == typ, top1 == typ
        per_type.append({"type": typ, "share": float(is_t.mean()), "predicted_share": float(p[typ].mean()),
                         "precision": float(is_t[said].mean()) if said.any() else None,
                         "recall": float(said[is_t].mean()) if is_t.any() else None})
    acc = float((top1 == truth).mean())
    pop_acc = float((truth == popular).mean())
    return {"takeups_test": len(held), "takeups_train": int((~test).sum()), "pref_top1": acc,
            "pref_top1_popular": pop_acc, "pref_top1_vs_popular": acc - pop_acc, "pref_top2": float(top2.mean()),
            "popular_type": popular, "per_type": per_type,
            "importance": _importance(model)}


def _importance(model: PreferenceModel, n: int = 10) -> list[dict]:
    gain = model.model.booster_.feature_importance("gain")
    s = pd.Series(gain / gain.sum(), index=model.features).sort_values(ascending=False).head(n)
    return [{"input": k, "share_of_gain": float(v)} for k, v in s.items()]


def ordering_checks(cfg: Config, t: T.Tables, held: HeldOut, model: PreferenceModel,
                    log: Callable[[str], None] = print) -> dict:
    """Hit rate in the top 3 on held-out profiles: step 3 order, house view, type preference, what step 4 shows."""
    n = cfg.models.interest.top_n
    ex = held.examples
    l2 = held.l2
    hits = {k: [] for k in ("step3", "house_view", "preference", "shown")}
    blocked_kept, kept, routed, shown_n = 0, 0, 0, 0
    blocked_by = {"risk above profile": 0, "concentration": 0, "needs CKA, no RM": 0}
    for c in sorted(ex["cutoff"].unique()):
        m = (ex["cutoff"] == c).to_numpy()
        when = pd.Timestamp(c)
        ids = pd.Index(ex.loc[m, "customer_id"].to_numpy(), name="customer_id")
        sc = pd.DataFrame(held.score[m], index=ids, columns=l2)
        order = top_n(held.score[m], held.popularity, len(l2))
        rk = np.empty_like(order)
        np.put_along_axis(rk, order, np.arange(1, len(l2) + 1)[None, :].repeat(len(order), 0), axis=1)
        rank = pd.DataFrame(rk, index=ids, columns=l2)
        inp = RuleInputs.at(t["customers"], t["concerns_rule"], when, ids)
        shelf = Shelf.at(cfg, t["products_l2"], t["products_l3"], when)
        pref = model.predict(preference_inputs(cfg, t, when, inp.ids))
        good = pd.DataFrame(held.good[m], index=ids, columns=l2).loc[inp.ids].to_numpy(dtype=bool)
        s3 = sc.loc[inp.ids].to_numpy()
        has = good.any(axis=1)
        variants = {"step3": s3, "house_view": order_scores(cfg, shelf, s3, None, None),
                    "preference": order_scores(cfg, shelf, s3, pref, model.base)}
        for k, v in variants.items():
            top = top_n(v, held.popularity, n)
            hits[k].append(np.take_along_axis(good, top, 1).any(axis=1)[has])
        fit = fit_products(cfg, shelf, inp, sc, rank, pref, model.base, as_of=when)
        picked = fit.pivot(index="customer_id", columns="l2", values="pick").reindex(index=inp.ids, columns=l2).notna()
        hits["shown"].append((picked.to_numpy() & good).any(axis=1)[has])
        blocked = fit.pivot(index="customer_id", columns="l2", values="outcome").reindex(
            index=inp.ids, columns=l2).to_numpy() == "blocked"
        blocked_kept += int((blocked & good).sum())
        for name, col in (("risk above profile", "risk_ok"), ("concentration", "concentration_ok")):
            ok = fit.pivot(index="customer_id", columns="l2", values=col).reindex(index=inp.ids, columns=l2).to_numpy()
            blocked_by[name] += int((~ok.astype(bool) & good).sum())
        no_rm = fit.assign(x=fit["reason"].str.contains("no RM to complete")).pivot(
            index="customer_id", columns="l2", values="x").reindex(index=inp.ids, columns=l2).to_numpy(dtype=bool)
        blocked_by["needs CKA, no RM"] += int((no_rm & good).sum())
        kept += int(good.sum())
        outc = fit.loc[fit["pick"].notna(), "outcome"]
        routed += int((outc == "route").sum())
        shown_n += len(outc)
    names = {"step3": "Step 3 order (filtering weighted by outcome)", "house_view": "With the house view",
             "preference": "With house view and type preference", "shown": "What step 4 shows, after the rules"}
    return {"methods": [{"name": names[k], "hit_at_3": float(np.concatenate(v).mean())} for k, v in hits.items()],
            "kept_takeups": kept, "kept_takeups_blocked_by_rules": blocked_kept, "blocked_by": blocked_by,
            "routed_share_of_shown": routed / shown_n if shown_n else None}


def _example(fit: pd.DataFrame, rows: int = 10) -> dict:
    """The first customer (by ID) with three picks, a blocked product and a held one: their rows in order."""
    g = fit.assign(blocked=fit["outcome"] == "blocked", held=fit["outcome"] == "held").groupby("customer_id")
    full = g["pick"].count() == 3
    blocked, held = g["blocked"].any(), g["held"].any()
    pool = full[full & blocked & held].index
    cid = pool[0] if len(pool) else fit["customer_id"].iloc[0]
    mine = fit[fit["customer_id"] == cid].sort_values(["order_score", "step3_rank"], ascending=[False, True])
    cols = ["l1", "l2", "step3_rank", "score", "order_score", "outcome", "pick", "l3", "reason"]
    return {"customer_id": cid, "rows": mine[cols].head(rows).astype(object).where(mine[cols].head(rows).notna(), None)
            .to_dict("records")}


def product_checks(cfg: Config, t: T.Tables, fit: pd.DataFrame, matching: pd.DataFrame, art: dict,
                   held: HeldOut | None, seed: int, log: Callable[[str], None] = print) -> dict:
    model: PreferenceModel = art["model"]
    log("  step 4: audit, replay, preference on held-out take-ups")
    au = audit(cfg, fit, t)
    rp = replay(cfg, t, fit, matching, model, seed)
    pc = preference_checks(cfg, t, art)
    picks = fit[fit["pick"].notna()]
    per_customer = picks.groupby("customer_id").size().reindex(fit["customer_id"].unique(), fill_value=0)
    reasons = {
        "blocked: risk above profile": int((~fit["risk_ok"]).sum()),
        "blocked: concentration": int((~fit["concentration_ok"]).sum()),
        "blocked: needs CKA, no RM": int(fit["reason"].str.contains("no RM to complete").sum()),
        "route: needs CKA": int(fit["reason"].str.contains("shown with the RM").sum()),
        "held: consent needed": int((~fit["consent_ok"]).sum()),
        "held: no L3 within investable cash": int((~fit["ticket_ok"]).sum()),
        "held: same asset class as a higher pick": int(fit["reason"].str.contains("for diversity").sum()),
        "down: house view underweight": int(fit["house_view_down"].sum()),
    }
    out = {
        "model": "Rules for every pass or block; multiclass gradient boosting for product-type preference",
        "as_of": str(pd.Timestamp(fit["as_of"].iloc[0]).date()),
        "breaches": au["breaches"], "audit": au,
        "replay_identical": rp["identical"], "replay": rp,
        **pc,
        "routed_share": float((picks["outcome"] == "route").mean()) if len(picks) else None,
        "picks_per_customer": float(per_customer.mean()),
        "customers_fewer_than_three": int((per_customer < cfg.models.interest.top_n).sum()),
        "outcomes": {k: float(v) for k, v in fit["outcome"].value_counts(normalize=True).items()},
        "reasons": reasons,
        "picks_by_l2": {k: int(v) for k, v in picks["l2"].value_counts().items()},
        "preference_mean": {k: float(v) for k, v in
                            art["model"].predict(preference_inputs(cfg, t, pd.Timestamp(fit["as_of"].iloc[0])))
                            .mean().items()},
        "ratio_bounds": list(cfg.models.product.preference_ratio_bounds),
        "example": _example(fit),
    }
    if held is not None:
        log("  step 4: ordering and rules on held-out profiles")
        out["ordering"] = ordering_checks(cfg, t, held, model, log)
    return out
