"""Step 4 (Which product fits), rule-based: what may be shown, and which L3 product (`policies.yaml`).

For every customer and L2 product, from what the bank has on file at the month end:
- **blocked**: product risk above the customer's risk profile (suitability); a purchase adds to an exposure
  already above `concentration_limit` of the portfolio; a complex product without CKA and no RM to complete it;
- **route**: a complex product without CKA: shown with the RM, who completes the CKA;
- **down**: house view underweight: the ordering score is multiplied by `house_view.underweight_multiplier`;
- **held**: data-sharing consent needed first (`consent_needed`); no L3 product within investable cash
  (`ticket_size`); or, while picking, the same L1 asset class as a higher pick (`diversity`).
Products are then taken in order of the ordering score (step 3 score x house view x type preference, see
`order_scores`) until `top_n` are picked, each with one L3 product. The type preference only orders; it
never decides pass or block. Same inputs, same answer, whatever the row order.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from wow_hp.config import Config
from wow_hp.contracts.outputs import OUTCOMES

__all__ = ["OUTCOMES", "RuleInputs", "Shelf", "check", "fit_products", "order_scores", "select_l3"]


@dataclass
class Shelf:
    """Products on the shelf at one month end, from `products_l2` and `products_l3`."""

    l2: pd.DataFrame  # indexed by l2 id, in products.yaml order
    l3: dict[str, pd.DataFrame]  # l2 id -> L3 candidates: l3, name, type, house_preferred, min_ticket
    l3_names: pd.Series  # every L3 id -> name

    @classmethod
    def at(cls, cfg: Config, products_l2: pd.DataFrame, products_l3: pd.DataFrame, as_of: pd.Timestamp) -> Shelf:
        order = [x.id for x in cfg.products.l2]
        l2 = products_l2.set_index("l2").loc[order]
        l3 = products_l3.copy()
        launched = l3["launch_date"].notna()
        cutoff = as_of + pd.Timedelta(days=1)
        out = {}
        for x in order:
            mine = l3[l3["l2"] == x]
            notes = mine[launched.loc[mine.index] & (mine["launch_date"] < cutoff)]
            if len(notes):  # notes: the latest launch on the shelf, as the simulator sells them
                pick = notes[notes["launch_date"] == notes["launch_date"].max()]
            else:
                pick = mine[~launched.loc[mine.index]]
            out[x] = pick[["l3", "name", "type", "house_preferred", "min_ticket"]].sort_values("l3").reset_index(
                drop=True)
        return cls(l2=l2, l3=out, l3_names=products_l3.set_index("l3")["name"])


@dataclass
class RuleInputs:
    """Per customer at one month end, in customer_id order."""

    ids: pd.Index
    risk_profile: np.ndarray
    cka: np.ndarray
    has_rm: np.ndarray
    consent: np.ndarray
    cash: np.ndarray  # investable cash: AUM x cash share
    max_exposure: np.ndarray  # the largest position or theme (an L3 id or a theme such as us_tech)
    max_exposure_share: np.ndarray

    @classmethod
    def at(cls, customers: pd.DataFrame, concerns_rule: pd.DataFrame, as_of: pd.Timestamp,
           ids: pd.Index | None = None) -> RuleInputs:
        cu = customers.set_index("customer_id")
        ids = pd.Index(sorted(cu.index), name="customer_id") if ids is None else pd.Index(sorted(ids), name="customer_id")
        cu = cu.loc[ids]
        cr = concerns_rule[concerns_rule["as_of"] == as_of].set_index("customer_id").reindex(ids)
        return cls(ids=ids, risk_profile=cu["risk_profile"].to_numpy(dtype=int),
                   cka=cu["cka_passed"].to_numpy(dtype=bool), has_rm=cu["rm_id"].notna().to_numpy(),
                   consent=cu["consent_data_sharing"].to_numpy(dtype=bool),
                   cash=(cr["aum"] * cr["cash_share"]).fillna(0.0).to_numpy(dtype=float),
                   max_exposure=cr["max_exposure"].to_numpy(dtype=object),
                   max_exposure_share=cr["max_exposure_share"].fillna(0.0).to_numpy(dtype=float))


def _exposure_name(shelf: Shelf, x: str) -> str:
    if x in shelf.l3_names.index:
        return str(shelf.l3_names[x])
    return "the " + " ".join(w.upper() if len(w) <= 2 else w for w in str(x).split("_")) + " theme"


def check(cfg: Config, shelf: Shelf, inp: RuleInputs) -> dict[str, np.ndarray]:
    """Customers x L2 rule results, before ordering and picking."""
    po = cfg.policies
    l2 = shelf.l2
    risk = l2["risk"].to_numpy(dtype=int)
    complex_ = l2["complex"].to_numpy(dtype=bool)
    over = inp.max_exposure_share > po.concentration_limit
    adds = l2["adds_to"].to_numpy(dtype=object)
    risk_ok = risk[None, :] <= inp.risk_profile[:, None] + po.suitability.max_risk_above_profile
    theme_block = over[:, None] & (adds[None, :] == inp.max_exposure[:, None]) & pd.notna(adds)[None, :]
    needs_cka = complex_[None, :] & ~inp.cka[:, None] if po.suitability.complex_requires_cka else np.zeros_like(risk_ok)
    route = needs_cka & inp.has_rm[:, None]
    no_rm = needs_cka & ~inp.has_rm[:, None]
    consent_ok = ~np.isin(l2.index.to_numpy(), po.consent_needed)[None, :] | inp.consent[:, None]
    down = (l2["house_view"].to_numpy() == "UW")[None, :].repeat(len(inp.ids), 0)
    return {"risk_ok": risk_ok, "theme_block": theme_block, "route": route, "no_rm": no_rm, "consent_ok": consent_ok,
            "down": down}


def select_l3(cfg: Config, shelf: Shelf, inp: RuleInputs, preference: pd.DataFrame | None) -> dict[str, np.ndarray]:
    """Customers x L2: the L3 product to show (None if none fits), and why none fits.

    Candidates: on the shelf, within investable cash, and not the position already above the concentration limit.
    Order: house-preferred first, then the customer's preference for the L3 type, then the smaller ticket, then id.
    """
    n, m = len(inp.ids), len(shelf.l2)
    l3 = np.full((n, m), None, dtype=object)
    ticket_ok = np.zeros((n, m), dtype=bool)
    position_block = np.zeros((n, m), dtype=bool)
    over = inp.max_exposure_share > cfg.policies.concentration_limit
    for j, x in enumerate(shelf.l2.index):
        cand = shelf.l3[x]
        if not len(cand):
            continue
        fits_cash = cand["min_ticket"].to_numpy(dtype=float)[None, :] <= inp.cash[:, None]
        if not cfg.policies.ticket_size.use_investable_cash:
            fits_cash[:] = True
        adds = over[:, None] & (cand["l3"].to_numpy(dtype=object)[None, :] == inp.max_exposure[:, None])
        ok = fits_cash & ~adds
        pref = (preference.reindex(columns=cand["type"]).to_numpy(dtype=float) if preference is not None
                else np.zeros((n, len(cand))))
        # sort key per candidate: house-preferred, preference, smaller ticket, id (candidates are in id order)
        key = (cand["house_preferred"].to_numpy(dtype=float)[None, :] * 10.0 + np.nan_to_num(pref)
               - cand["min_ticket"].to_numpy(dtype=float)[None, :] * 1e-9)
        key = np.where(ok, key, -np.inf)
        best = np.argmax(key, axis=1)  # first maximum: the lower id on a tie
        has = ok.any(axis=1)
        l3[has, j] = cand["l3"].to_numpy(dtype=object)[best[has]]
        ticket_ok[:, j] = fits_cash.any(axis=1)
        position_block[:, j] = fits_cash.any(axis=1) & ~has  # every affordable L3 adds to the largest position
    return {"l3": l3, "ticket_ok": ticket_ok, "position_block": position_block}


def order_scores(cfg: Config, shelf: Shelf, score: np.ndarray, preference: pd.DataFrame | None,
                 base: pd.Series | None) -> np.ndarray:
    """Step 3 score x house view x (type preference / the type's base rate) ^ `product.preference_weight`.

    The ratio is clipped to `product.preference_ratio_bounds`, so preference reorders but cannot veto a product
    (customers without CKA never took up complex products, which would otherwise sink every routed product)."""
    uw = np.where(shelf.l2["house_view"].to_numpy() == "UW", cfg.policies.house_view.underweight_multiplier, 1.0)
    out = score * uw[None, :]
    if preference is not None and base is not None and cfg.models.product.preference_weight > 0:
        types = shelf.l2["type"].to_numpy()
        ratio = preference.reindex(columns=types).to_numpy(dtype=float) / base.reindex(types).to_numpy(dtype=float)
        lo, hi = cfg.models.product.preference_ratio_bounds
        out = out * np.power(np.clip(np.nan_to_num(ratio, nan=1.0), lo, hi), cfg.models.product.preference_weight)
    return out


def fit_products(cfg: Config, shelf: Shelf, inp: RuleInputs, score: pd.DataFrame, rank: pd.DataFrame,
                 preference: pd.DataFrame | None = None, base: pd.Series | None = None,
                 as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """One row per customer and L2: rule results, ordering, outcome, pick number, L3 product and the reason.

    score, rank: customers x L2 from step 3 (`matching`); preference: customers x product type; base: type shares.
    """
    ids = inp.ids
    order = list(shelf.l2.index)
    s = score.reindex(index=ids, columns=order).to_numpy(dtype=float)
    r = rank.reindex(index=ids, columns=order).to_numpy(dtype=float)
    pref = preference.reindex(ids) if preference is not None else None
    rules = check(cfg, shelf, inp)
    l3 = select_l3(cfg, shelf, inp, pref)
    ordering = order_scores(cfg, shelf, s, pref, base)
    blocked = ~rules["risk_ok"] | rules["theme_block"] | l3["position_block"] | rules["no_rm"]
    held_fixed = ~rules["consent_ok"] | ~l3["ticket_ok"]
    l1 = shelf.l2["l1"].to_numpy(dtype=object)
    top_n = cfg.models.interest.top_n
    per_l1 = cfg.policies.diversity.max_per_l1_in_top3

    n, m = s.shape
    outcome = np.full((n, m), "pass", dtype=object)
    pick = np.zeros((n, m), dtype=int)
    diversity = np.zeros((n, m), dtype=bool)
    seq = np.lexsort((r, -ordering), axis=1)  # by ordering score, ties to the better step 3 rank
    for i in range(n):
        shown, used = 0, {}
        for j in seq[i]:
            if blocked[i, j]:
                outcome[i, j] = "blocked"
            elif shown < top_n and not held_fixed[i, j]:
                if used.get(l1[j], 0) >= per_l1:
                    outcome[i, j], diversity[i, j] = "held", True
                else:
                    shown += 1
                    used[l1[j]] = used.get(l1[j], 0) + 1
                    pick[i, j] = shown
                    outcome[i, j] = "route" if rules["route"][i, j] else "pick"
            elif held_fixed[i, j]:
                outcome[i, j] = "held"
            elif rules["route"][i, j]:
                outcome[i, j] = "route"
            elif rules["down"][i, j]:
                outcome[i, j] = "down"

    reason = _reasons(cfg, shelf, inp, rules, l3, blocked, diversity, pick)
    shown = pick > 0
    return pd.DataFrame({
        "customer_id": np.repeat(ids.to_numpy(), m),
        "as_of": as_of,
        "l2": np.tile(order, n),
        "l1": np.tile(l1, n),
        "step3_rank": r.ravel().astype(int),
        "score": s.ravel(),
        "order_score": ordering.ravel(),
        "risk_ok": rules["risk_ok"].ravel(),
        "concentration_ok": ~(rules["theme_block"] | l3["position_block"]).ravel(),
        "cka_ok": ~(rules["route"] | rules["no_rm"]).ravel(),
        "consent_ok": rules["consent_ok"].ravel(),
        "ticket_ok": l3["ticket_ok"].ravel(),
        "house_view_down": rules["down"].ravel(),
        "outcome": outcome.ravel(),
        "pick": pd.Series(pick.ravel()).astype("Int64").mask(~shown.ravel()),
        "l3": np.where(shown, l3["l3"], None).ravel(),
        "reason": reason.ravel(),
    })


def _reasons(cfg: Config, shelf: Shelf, inp: RuleInputs, rules: dict, l3: dict, blocked: np.ndarray,
             diversity: np.ndarray, pick: np.ndarray) -> np.ndarray:
    po = cfg.policies
    n, m = blocked.shape
    risk = shelf.l2["risk"].to_numpy(dtype=int)
    out = np.empty((n, m), dtype=object)
    for i in range(n):
        for j in range(m):
            notes = []
            if not rules["risk_ok"][i, j]:
                notes.append(f"Risk rating {risk[j]} above the customer's risk profile {inp.risk_profile[i]}")
            if rules["theme_block"][i, j] or l3["position_block"][i, j]:
                notes.append(f"Adds to {_exposure_name(shelf, inp.max_exposure[i])}, already "
                             f"{inp.max_exposure_share[i]:.0%} of the portfolio (limit {po.concentration_limit:.0%})")
            if rules["no_rm"][i, j]:
                notes.append("Needs CKA, and there is no RM to complete it")
            if rules["route"][i, j]:
                notes.append("Needs CKA: shown with the RM, who completes it")
            if not rules["consent_ok"][i, j]:
                notes.append("Needs data-sharing consent first, to see wealth at other banks")
            if not l3["ticket_ok"][i, j]:
                notes.append(f"No L3 product within investable cash (SGD {inp.cash[i]:,.0f})")
            if diversity[i, j]:
                notes.append("Same asset class as a higher pick, for diversity")
            if rules["down"][i, j]:
                notes.append("House view underweight: down-ranked")
            if not notes:
                notes.append("Suitable, eligible, on the shelf" if pick[i, j] else
                             "Suitable, eligible, on the shelf; ranked below the picks")
            out[i, j] = "; ".join(notes)
    return out
