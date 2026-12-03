"""Portfolios: the product catalogue, starting holdings and the month-end snapshots.

`history.py` runs the months: market returns, maturities, sales, WoW decisions, redeployed cash and trades.
Month-end snapshots give the holdings table and the inputs the concern rules read (`concerns_rule`).

How true concerns show up in what the bank can measure (world.yaml: measurement):
- idle cash: cash share sits above the customer's plan by a + b x intensity;
- concentration: one market-priced position takes a + b x intensity of investments (measured on AUM);
- maturity coming: fixed-term products take the mix's own share plus a + b x intensity of investments;
- risk above profile: the risk profile on file sits below portfolio risk by a + b x intensity;
- income shortfall: the income need on file sits above portfolio yield by a + b x intensity.
The plan and the income need are on file only after the customer's fact-find.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wow_hp.config import Config
from wow_hp.simulator.shelf import Shelf
from wow_hp.simulator.streams import Streams
from wow_hp.simulator.strings import ids, take

DAY = np.timedelta64(1, "D")
MONTH_DAYS = 30.44


class _Catalogue:
    """Per-L3 attributes as arrays indexed by L3 code (the row number in the shelf's L3 table)."""

    def __init__(self, cfg: Config, shelf: Shelf) -> None:
        l3, l2 = shelf.l3.reset_index(drop=True), shelf.l2.set_index("l2")
        w = cfg.world
        self.ids = l3["l3"].to_numpy(dtype=object)
        self.l2 = l3["l2"].to_numpy(dtype=object)
        self.l1 = l2.loc[self.l2, "l1"].to_numpy(dtype=object)
        self.risk = l2.loc[self.l2, "risk"].to_numpy(dtype=float)
        self.type = l3["type"].to_numpy(dtype=object)
        self.min_ticket = l3["min_ticket"].to_numpy(dtype=float)
        self.yield_ = np.array([w.market.income_yield.get(x, 0.0) for x in self.l2])
        self.fixed_term = np.isin(self.l2, list(w.shelf.tenor_months))
        self.insurance = self.type == "insurance"
        # Concentration is measured on market-priced positions (world.yaml: portfolio.concentration_excludes).
        self.in_concentration = ~np.isin(self.type, w.portfolio.concentration_excludes)
        # Products a customer can hold for value: everything except insurance and services.
        self.l2_ids = np.array([x.id for x in cfg.products.l2 if x.type not in ("insurance", "service")], dtype=object)
        self.l2_index = np.array([int(np.flatnonzero(self.l2_ids == x)[0]) if x in self.l2_ids else -1
                                  for x in self.l2])
        self.tradable = np.isin(self.type, w.portfolio.tradable_types) & ~self.fixed_term
        adds_to = l2.loc[self.l2, "adds_to"].to_numpy(dtype=object)
        exposure = np.where(pd.isna(adds_to), self.ids, adds_to)
        self.exposure_ids, self.exposure = np.unique(exposure.astype(str), return_inverse=True)
        self.launch = l3["launch_date"].to_numpy(dtype="datetime64[ns]")
        self.note_tenor = l3["tenor_months"].astype("float").to_numpy()
        self.standing = np.isnat(self.launch)
        self.notes = {k: np.flatnonzero((self.l2 == k) & ~self.standing) for k in w.shelf.note_l2_mix}
        for k, idx in self.notes.items():
            self.notes[k] = idx[np.argsort(self.launch[idx], kind="stable")]
        self.tenor_range = w.shelf.tenor_months
        # Where cash goes when a customer has nothing suitable to add to: the lowest-risk tradable SKU.
        house = l3["house_preferred"].to_numpy(dtype=bool)
        self.house = house
        open_ = np.flatnonzero(self.standing & self.tradable)
        self.default_code = int(open_[np.lexsort((self.min_ticket[open_], ~house[open_], self.risk[open_]))[0]])
        # The SKU a customer gets when opening a product: house-preferred standing SKU first, then cheapest.
        self.l2_default = np.array([
            int(np.flatnonzero(self.standing & (self.l2 == x))[
                np.lexsort((self.min_ticket[self.standing & (self.l2 == x)], ~house[self.standing & (self.l2 == x)]))[0]])
            for x in self.l2_ids])
        self.l2_cheapest = np.array([self.min_ticket[self.standing & (self.l2 == x)].min() for x in self.l2_ids])
        self.l2_fixed_term = np.isin(self.l2_ids, list(w.shelf.tenor_months))


def _lerp(cfg: Config, concern: str, c: np.ndarray) -> np.ndarray:
    a, b = cfg.world.measurement[concern].coef
    return a + b * c


def _noise(cfg: Config, concern: str, rng: np.random.Generator, n: int) -> np.ndarray:
    return rng.normal(0, cfg.world.measurement[concern].noise_sd, n)


def _pick_within(groups: np.ndarray, weights: np.ndarray, who: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """For each entry of `who`, pick one row of its group with probability proportional to weight.

    `groups` must be sorted. Returns row positions, or -1 where the group is empty or has no weight.
    """
    n = int(max(groups.max(initial=-1), who.max(initial=-1))) + 1
    first = np.searchsorted(groups, np.arange(n), side="left")
    count = np.bincount(groups, minlength=n)
    total = np.bincount(groups, weights=weights, minlength=n)
    cum = np.cumsum(weights)
    before = np.concatenate([[0.0], cum])[first]
    u = before[who] + rng.random(len(who)) * total[who]
    pos = np.searchsorted(cum, u, side="right")
    pos = np.clip(pos, first[who], first[who] + np.maximum(count[who], 1) - 1)
    return np.where((count[who] > 0) & (total[who] > 0), pos, -1)


def _start(cfg: Config, streams: Streams, people: pd.DataFrame, c: pd.DataFrame, cat: _Catalogue,
           start: pd.Timestamp) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Starting lots, cash and each customer's target mix across L2 products.

    Also sets each customer's risk profile and true income need on `people`.
    """
    w, pf = cfg.world, cfg.world.portfolio
    rng = streams("portfolio_start")
    n = len(people)
    aum = people["aum_start"].to_numpy()
    seg = people["segment"].to_numpy()

    idle = people["planned_cash_true"].to_numpy() + _lerp(cfg, "idle_cash", c["idle_cash"].to_numpy())
    cash_share = np.clip(idle + _noise(cfg, "idle_cash", rng, n), 0.01, 0.9)
    plan_l2 = [x.id for x in cfg.products.l2 if x.type == "insurance" and "retirement_short" in x.expert]
    ins_value = np.where(people["holds_retirement_plan"], pf.retirement_plan_share * aum, 0.0)
    cash = cash_share * aum
    invested = np.maximum(aum - cash - ins_value, 0.05 * aum)
    cash = aum - invested - ins_value

    # Candidate L2 products for starting positions: everything held for value except insurance.
    l2s = [x for x in cfg.products.l2 if x.type not in ("insurance", "service")]
    l2_ids = np.array([x.id for x in l2s], dtype=object)
    l2_l1 = np.array([x.l1 for x in l2s], dtype=object)
    cheapest = np.array([cat.min_ticket[cat.standing & (cat.l2 == x)].min() for x in l2_ids])
    per_l1 = pd.Series(l2_l1).value_counts()
    mix = np.array([[pf.l1_mix[s].get(l1, 0.0) / per_l1[l1] for l1 in l2_l1] for s in pf.l1_mix])
    seg_row = {s: i for i, s in enumerate(pf.l1_mix)}
    p = mix[[seg_row[s] for s in seg]]
    lo, hi = pf.positions
    n_pos = rng.integers(lo, hi + 1, n)
    eligible = (cheapest[None, :] <= (invested / n_pos)[:, None]) & (p > 0)
    with np.errstate(divide="ignore"):
        score = np.where(eligible, np.log(p) + rng.gumbel(size=p.shape), -np.inf)
    rank = np.argsort(np.argsort(-score, axis=1), axis=1)
    chosen = (rank < n_pos[:, None]) & np.isfinite(score)
    weight = np.where(chosen, rng.gamma(pf.dirichlet_alpha, size=p.shape) * p, 0.0)  # follows the L1 mix

    # Maturity coming: fixed-term products take a share of investments that rises with the intensity.
    ft = np.isin(l2_ids, list(w.shelf.tenor_months))
    own = (weight * ft[None, :]).sum(axis=1) / np.maximum(weight.sum(axis=1), 1e-12)  # the mix's own share
    f = np.clip(own + _lerp(cfg, "maturity_coming", c["maturity_coming"].to_numpy())
                + _noise(cfg, "maturity_coming", rng, n), 0, 0.95)
    no_ft = ~(chosen & ft[None, :]).any(axis=1)
    ft_cheapest = np.where(ft, cheapest, np.inf)
    add = no_ft & (f > 0.05) & (ft_cheapest.min() <= f * invested)
    j_add = int(np.argmin(ft_cheapest))
    chosen[add, j_add] = True
    weight[add, j_add] = rng.gamma(pf.dirichlet_alpha, size=int(add.sum()))
    w_ft = np.where(ft[None, :], weight, 0.0)
    w_other = np.where(~ft[None, :], weight, 0.0)
    s_ft, s_other = w_ft.sum(axis=1), w_other.sum(axis=1)
    f_eff = np.where(s_ft == 0, 0.0, np.where(s_other == 0, 1.0, f))
    weight = (w_ft / np.where(s_ft > 0, s_ft, 1)[:, None]) * f_eff[:, None] + (
        w_other / np.where(s_other > 0, s_other, 1)[:, None]) * (1 - f_eff)[:, None]

    # Concentration: one higher-risk, non-fixed-term position takes a share that rises with the intensity.
    cc = c["concentration"].to_numpy()
    s = np.clip(_lerp(cfg, "concentration", cc) + _noise(cfg, "concentration", rng, n), 0, 0.95)
    risk = np.array([x.risk for x in l2s], dtype=float)
    focus_score = np.where(chosen & ~ft[None, :], risk[None, :] + rng.random(p.shape), -np.inf)
    focus = np.argmax(focus_score, axis=1)
    has_focus = (cc > 0) & np.isfinite(focus_score.max(axis=1))
    w_focus = weight[np.arange(n), focus]
    lift = has_focus & (s > w_focus) & (w_focus < 1)
    scale = np.where(lift, (1 - s) / np.where(w_focus < 1, 1 - w_focus, 1), 1.0)
    weight = weight * scale[:, None]
    weight[np.arange(n)[lift], focus[lift]] = s[lift]

    # Positions below the cheapest ticket are dropped; the rest are scaled back up.
    value = weight * invested[:, None]
    keep = chosen & (value >= cheapest[None, :])
    weight = np.where(keep, weight, 0.0)
    total = weight.sum(axis=1)
    fallback = int(np.flatnonzero(l2_ids == cat.l2[cat.default_code])[0])
    weight[total == 0, fallback] = 1.0
    weight = weight / weight.sum(axis=1, keepdims=True)
    value = weight * invested[:, None]

    rows, cols = np.nonzero(value > 0)
    amount = value[rows, cols]
    code = np.empty(len(rows), dtype=int)
    for j, l2 in enumerate(l2_ids):
        sel = cols == j
        if not sel.any():
            continue
        skus = np.flatnonzero(cat.standing & (cat.l2 == l2))
        affordable = cat.min_ticket[skus][None, :] <= amount[sel][:, None]
        pick = np.argmax(np.where(affordable, rng.random((int(sel.sum()), len(skus))), -1), axis=1)
        code[sel] = skus[pick]
    maturity = np.full(len(rows), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    is_ft = cat.fixed_term[code]
    for l2, (_, t_hi) in cat.tenor_range.items():
        sel = is_ft & (cat.l2[code] == l2)
        days = rng.uniform(1, t_hi * MONTH_DAYS, int(sel.sum()))
        maturity[sel] = np.datetime64(start) + (days * DAY).astype("timedelta64[ns]")

    if plan_l2:
        plan_code = int(np.flatnonzero(cat.standing & (cat.l2 == plan_l2[0]))[0])
        holders = np.flatnonzero(ins_value > 0)
        rows = np.concatenate([rows, holders])
        code = np.concatenate([code, np.full(len(holders), plan_code)])
        amount = np.concatenate([amount, ins_value[holders]])
        maturity = np.concatenate([maturity, np.full(len(holders), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")])

    lots = {"cust": rows.astype(int), "code": code, "value": amount.astype(float), "maturity": maturity}

    # The risk profile on file and the true income need are set against the starting portfolio.
    port_risk = np.bincount(rows, weights=amount * cat.risk[code], minlength=n) / np.maximum(
        np.bincount(rows, weights=amount, minlength=n), 1e-9)
    m = cfg.world.measurement
    gap = _lerp(cfg, "risk_above_profile", c["risk_above_profile"].to_numpy())
    gap += rng.normal(0, m["risk_above_profile"].noise_sd, n)
    people["risk_profile"] = np.clip(np.rint(port_risk - gap), 1, 5).astype(int)
    income = np.bincount(rows, weights=amount * cat.yield_[code], minlength=n) + cash * w.market.cash_yield
    y0 = income / aum
    need = y0 + _lerp(cfg, "income_shortfall", c["income_shortfall"].to_numpy())
    need += rng.normal(0, m["income_shortfall"].noise_sd, n)
    people["income_need_true"] = np.maximum(need, 0.0)
    people["cash_target_share"] = idle
    target = weight.copy()  # the mix the customer keeps coming back to when investing new cash
    return lots, cash, target


def _no_maturity(k: int) -> np.ndarray:
    return np.full(k, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")


class LotIds:
    """Every lot gets an id, so a take-up can be found again (early redemption, maturity reminders)."""

    def __init__(self) -> None:
        self.next = 0

    def new(self, k: int) -> np.ndarray:
        out = np.arange(self.next, self.next + k, dtype=np.int64)
        self.next += k
        return out


def _append(lots: dict[str, np.ndarray], who: np.ndarray, code: np.ndarray, value: np.ndarray,
            maturity: np.ndarray, lot: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "cust": np.concatenate([lots["cust"], who]),
        "code": np.concatenate([lots["code"], code]),
        "value": np.concatenate([lots["value"], value]),
        "maturity": np.concatenate([lots["maturity"], maturity.astype("datetime64[ns]")]),
        "lot": np.concatenate([lots["lot"], lot]),
    }


def _by_customer(lots: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    order = np.argsort(lots["cust"], kind="stable")
    return {k: v[order] for k, v in lots.items()}


def _fresh_term(cat: _Catalogue, code: np.ndarray, when: np.ndarray,
                rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """A new term of the same fixed-term product: the latest launched note for notes, else the same SKU."""
    new_code = code.copy()
    tenor = np.zeros(len(code))
    for l2, (t_lo, t_hi) in cat.tenor_range.items():
        sel = cat.l2[code] == l2
        if not sel.any():
            continue
        launches = cat.notes.get(l2)
        if launches is not None and len(launches):
            k = np.searchsorted(cat.launch[launches], when[sel], side="right") - 1
            new_code[sel] = launches[np.maximum(k, 0)]
            tenor[sel] = cat.note_tenor[new_code[sel]]
        else:
            tenor[sel] = rng.integers(t_lo, t_hi + 1, int(sel.sum()))
    maturity = when.astype("datetime64[ns]") + (tenor * MONTH_DAYS * DAY).astype("timedelta64[ns]")
    return new_code, maturity


def _holdings(lots: dict[str, np.ndarray], end: pd.Timestamp, people: pd.DataFrame, cat: _Catalogue) -> pd.DataFrame:
    df = pd.DataFrame({"cust": lots["cust"], "code": lots["code"], "value_sgd": lots["value"],
                       "maturity_date": lots["maturity"]})
    df = df[df["value_sgd"] > 0.005]
    g = df.groupby(["cust", "code"], sort=True).agg(value_sgd=("value_sgd", "sum"),
                                                     maturity_date=("maturity_date", "min")).reset_index()
    return pd.DataFrame({
        "cust": g["cust"].to_numpy(),
        "customer_id": people["customer_id"].to_numpy()[g["cust"]],
        "as_of": end,
        "l3": cat.ids[g["code"]],
        "l2": cat.l2[g["code"]],
        "value_sgd": g["value_sgd"].round(2),
        "maturity_date": g["maturity_date"],
    })


def _rule_inputs(cfg: Config, lots: dict[str, np.ndarray], cash: np.ndarray, end: pd.Timestamp,
                 people: pd.DataFrame, cat: _Catalogue, fact_find: np.ndarray, sum_assured: np.ndarray,
                 no_nominee: np.ndarray) -> pd.DataFrame:
    n = len(people)
    cust, code, value = lots["cust"], lots["code"], lots["value"]
    held = np.bincount(cust, weights=value, minlength=n)
    aum = cash + held
    inv = cat.in_concentration[code]
    exp = pd.DataFrame({"cust": cust[inv], "exposure": cat.exposure[code[inv]], "value": value[inv]})
    exp = exp.groupby(["cust", "exposure"], sort=False)["value"].sum().reset_index()
    exp = exp.sort_values(["cust", "value"], ascending=[True, False]).drop_duplicates("cust")
    top = np.zeros(n)
    top[exp["cust"]] = exp["value"]
    top_id = np.full(n, None, dtype=object)
    top_id[exp["cust"]] = cat.exposure_ids[exp["exposure"]]
    risk = np.bincount(cust, weights=value * cat.risk[code], minlength=n)
    income = np.bincount(cust, weights=value * cat.yield_[code], minlength=n) + cash * cfg.world.market.cash_yield
    soon = ~np.isnat(lots["maturity"]) & (lots["maturity"] <= np.datetime64(end + pd.Timedelta(days=90)))
    maturing = np.bincount(cust[soon], weights=value[soon], minlength=n)
    on_file = ~np.isnat(fact_find) & (fact_find <= np.datetime64(end))
    return pd.DataFrame({
        "customer_id": people["customer_id"].to_numpy(),
        "as_of": end,
        "age": (end.year - people["birth_year"]).to_numpy(),
        "annual_income": people["annual_income"].round(2).to_numpy(),
        "aum": aum.round(2),
        "cash_share": np.clip(cash / aum, 0, 1),
        "planned_cash_share": np.where(on_file, people["planned_cash_true"], np.nan),
        "max_exposure_share": (top / aum).clip(0, 1),
        "max_exposure": top_id,
        "portfolio_risk": np.where(held > 0, risk / np.maximum(held, 1e-9), np.nan),
        "risk_profile": people["risk_profile"].to_numpy(),
        "portfolio_yield": np.maximum(income / aum, 0),
        "stated_income_need": np.where(on_file, people["income_need_true"], np.nan),
        "maturing_90d": maturing.round(2),
        "sum_assured": sum_assured.round(2),
        "no_nominee_or_trust": no_nominee.copy(),
    })


def _transactions(txns: list[dict[str, np.ndarray]], people: pd.DataFrame, cat: _Catalogue) -> pd.DataFrame:
    df = pd.concat([pd.DataFrame(t) for t in txns], ignore_index=True)
    df = df.sort_values(["ts", "cust", "code"], kind="stable").reset_index(drop=True)
    return pd.DataFrame({
        "cust": df["cust"].to_numpy(),
        "txn_id": ids("T", np.arange(1, len(df) + 1), 8),
        "customer_id": take(people["customer_id"].to_numpy(), df["cust"].to_numpy()),
        "ts": df["ts"],
        "l3": cat.ids[df["code"]],
        "l2": cat.l2[df["code"]],
        "side": df["side"],
        "amount_sgd": df["amount"].round(2),
        "channel": df["channel"],
        "tracking_id": df.get("tracking"),
    })
