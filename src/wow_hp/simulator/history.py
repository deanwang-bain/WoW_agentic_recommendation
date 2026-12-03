"""The monthly history: portfolios, sales, maturities, WoW decisions and what customers do with them.

Each month, in order:
1. Market returns for market-priced positions; fixed-term products accrue their yield.
2. Maturities (E7). A maturity is reinvested with probability `base_reinvest_no_contact`, plus the E7 uplift
   for the lead time of a contact. Before the six logged months the contact is an RM call (some customers
   with an RM); inside them it is a delivered WoW reminder. Otherwise the money goes to cash.
3. Sales: RM-led sales at RM contacts and self-directed take-up in the app, both pulled by the true fit to
   the customer's concerns (E1, E2) and their type preference (E4); products the RM pushes (E3); bookings
   that follow WoW decisions. Each take-up is resolved or not (true fit) and held 90 days or not.
4. Early redemptions of take-ups that were not held.
5. Cash above plan put back to work: by the customer, or by the RM at a contact.
6. Trades: switches between tradable positions.
7. Month-end snapshots: holdings and `concerns_rule`.
8. Inside the logged months: logging_v1 decides the next month from the snapshot, and customers respond.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from wow_hp.config import Config
from wow_hp.decision.logging_policy import PolicyInputs, assign_arms, decide, maturity_leads, week_of
from wow_hp.decision.logging_policy import Shelf as PolicyShelf
from wow_hp.simulator.fit import TrueFit, customer_fit, type_preference
from wow_hp.simulator.portfolio import (
    DAY,
    LotIds,
    _append,
    _by_customer,
    _Catalogue,
    _fresh_term,
    _holdings,
    _lerp,
    _no_maturity,
    _pick_within,
    _rule_inputs,
    _start,
    _transactions,
)
from wow_hp.simulator.responses import Customers, respond
from wow_hp.simulator.shelf import Shelf
from wow_hp.simulator.stages import Activity, _choose
from wow_hp.simulator.streams import Streams, history_end, month_ends
from wow_hp.simulator.strings import ids

MINUTE = np.timedelta64(1, "m")
CUSTOMER_COLUMNS = ["customer_id", "tier", "birth_year", "dependants", "risk_profile", "cka_passed",
                    "consent_data_sharing", "rm_id", "customer_since", "fact_find_date"]


@dataclass
class History:
    holdings: pd.DataFrame
    transactions: pd.DataFrame
    concerns_rule: pd.DataFrame
    returns: pd.DataFrame
    takeup: pd.DataFrame  # with internal columns: cust, source, fit, anxious_idea
    decisions: pd.DataFrame  # with internal columns: cust, opened, engaged, opted_out, window_days, lead_days, ...
    maturity: pd.DataFrame  # one row per maturity reminder: lead, delivered, reinvested
    held_share: np.ndarray  # customers x months: true held-away share of total wealth
    resolved_at: np.ndarray  # customers x concerns: when take-ups brought the concern to zero (NaT: never)
    concern_changes: pd.DataFrame  # cust, k (concern number), ts, intensity: each change a take-up made
    seen_noise: np.ndarray  # customers x months: noise on the visible held-away share
    arms: object


def present_at(start: np.ndarray, resolved_at: np.ndarray, cust: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """True concerns for each (customer, time): there at the start of the history and not resolved by then."""
    r = resolved_at[cust]
    t = np.asarray(ts, dtype="datetime64[ns]").reshape(-1, 1)
    return (start[cust] > 0) & (np.isnat(r) | (r > t))


def intensity_at(intensity: pd.DataFrame, changes: pd.DataFrame, when: pd.Timestamp) -> pd.DataFrame:
    """True intensity on a date: the starting intensity, or the latest level take-ups left it at by then."""
    out = intensity.to_numpy().copy()
    ch = changes[changes["ts"] <= when].groupby(["cust", "k"]).tail(1)
    out[ch["cust"].to_numpy(dtype=int), ch["k"].to_numpy(dtype=int)] = ch["intensity"].to_numpy()
    return pd.DataFrame(out, index=intensity.index, columns=intensity.columns)


class _Roles:
    """Every L2 by what a take-up does: buy a position, add cover, move money in, or refer."""

    def __init__(self, cfg: Config, cat: _Catalogue) -> None:
        l2 = cfg.products.l2
        self.ids = [x.id for x in l2]
        self.j = {x: j for j, x in enumerate(self.ids)}
        typ = np.array([x.type for x in l2], dtype=object)
        self.cover = (typ == "insurance") & np.array(["protection_short" in x.expert for x in l2])
        self.transfer = (typ == "service") & np.array(["spread_across_banks" in x.expert for x in l2])
        self.referral = (typ == "service") & ~self.transfer
        self.holdable = ~(self.cover | (typ == "service"))
        self.complex = np.array([x.complex for x in l2])
        self.standing = [np.flatnonzero(cat.standing & (cat.l2 == x)) for x in self.ids]
        self.cheapest = np.array([cat.min_ticket[s].min() for s in self.standing])
        self.transfer_j = int(np.flatnonzero(self.transfer)[0]) if self.transfer.any() else -1


def _uplift(cfg: Config, lead: np.ndarray) -> np.ndarray:
    """E7 uplift of a contact by its lead time in days (piecewise linear between the planted points)."""
    e7, mc = cfg.world.planted_effects.E7_maturity_timing, cfg.world.maturity_contact
    lo, best = e7.push_under_7d_uplift, e7.push_25_35d_uplift
    b0, b1 = mc.best_days
    x = [mc.under_days, b0, b1, mc.fade_days]
    y = [lo, best, best, lo]
    out = np.interp(lead, x, y)
    return np.where(lead < mc.under_days, lo, out)


def simulate_history(cfg: Config, streams: Streams, people: pd.DataFrame, intensity: pd.DataFrame, shelf: Shelf,
                     returns: pd.DataFrame, act: Activity, events: pd.DataFrame, fit: TrueFit,
                     held_sgd: np.ndarray) -> History:
    w, pf, tp = cfg.world, cfg.world.portfolio, cfg.world.takeup_process
    pe, mc = w.planted_effects, w.maturity_contact
    cat = _Catalogue(cfg, shelf)
    roles = _Roles(cfg, cat)
    ends = month_ends(cfg)
    starts = ends - pd.offsets.MonthBegin(1)
    end_of_history = history_end(cfg) + pd.Timedelta(days=1)
    c = intensity.reset_index(drop=True)
    n = len(people)
    lots, cash, target = _start(cfg, streams, people, c, cat, starts[0])
    lot_ids = LotIds()
    lots["lot"] = lot_ids.new(len(lots["cust"]))

    rng = streams("portfolio_months")
    s_rng, m_rng = streams("sales"), streams("maturities")
    p_rng, r_rng = streams("logging_policy"), streams("responses")

    self_dir = people["self_direction"].to_numpy()
    has_rm = people["rm_id"].notna().to_numpy()
    cka = people["cka_passed"].to_numpy(dtype=bool)
    consent = people["consent_data_sharing"].to_numpy(dtype=bool)
    trades_rate = people["trades_per_month"].to_numpy()
    planned_cash = people["planned_cash_true"].to_numpy()
    cash_target = people["cash_target_share"].to_numpy()
    income = people["annual_income"].to_numpy()
    ff = people["fact_find_date"].to_numpy(dtype="datetime64[ns]")
    nd_date = people["new_dependant_date"].to_numpy(dtype="datetime64[ns]")
    r_a, r_b = pf.redeploy_monthly
    p_self_redeploy = np.clip(r_a + r_b * self_dir, 0, 1)
    rm_channel = people["segment"].isin(pe.E9_rm_channel.segments).to_numpy()

    # True concern intensity now: a take-up that resolves a concern (and is kept) lowers it to zero.
    c_now = c.to_numpy().copy()
    resolved_at = np.full(c_now.shape, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    changes: list[pd.DataFrame] = []
    full_share = np.array([tp.resolve_full_share[x] for x in cfg.taxonomy.concern_ids])
    prot_col = cfg.taxonomy.concern_ids.index("protection_short")
    cover_slope = abs(w.measurement["protection_short"].coef[1])  # years of income per unit of the gap
    away_col = cfg.taxonomy.concern_ids.index("spread_across_banks")
    away_slope = w.held_away_process.share[1]  # held-away share per unit of intensity
    idle_col = cfg.taxonomy.concern_ids.index("idle_cash")
    pushed_from = np.zeros((len(roles.ids), c_now.shape[1]))  # E3: a pushed sale resolves a concern it was pushed for
    for p_l2, spec in pe.E3_sales_push_bias.pushed.items():
        for con in spec.push_from:
            pushed_from[roles.j[p_l2], cfg.taxonomy.concern_ids.index(con)] = 1.0
    appeal, best = customer_fit(fit, c_now)
    pref, _, _ = type_preference(cfg, people)
    background = float(cfg.world.true_fit.background)
    present = c_now > 0
    who_resp = Customers(self_direction=self_dir, sessions_week=people["app_sessions_week"].to_numpy(), has_rm=has_rm,
                         rm_channel=rm_channel, consent=consent, fit=best, preference=pref)
    st_book = np.array([w.response_process.stage_book[s] for s in cfg.taxonomy.stage_ids])

    sum_assured = people["sum_assured"].to_numpy(dtype=float).copy()
    no_nominee = people["no_nominee_or_trust"].to_numpy(dtype=bool).copy()
    held = held_sgd.astype(float).copy()
    held_share = np.zeros((n, len(ends)))
    seen_noise = streams("held_away_seen").normal(0, w.held_away_process.observed_noise_sd, (n, len(ends)))

    n_win = w.calendar.decision_log_months
    win_first = len(ends) - n_win
    window_start = starts[win_first]
    _, lead_hi = cfg.policies.logged_policy.maturity_lead_days.explore
    arms = assign_arms(cfg, n, p_rng)
    p_shelf = PolicyShelf(cfg, shelf.l2, shelf.l3)
    customers_obs = people[CUSTOMER_COLUMNS].copy()
    code_of = {x: i for i, x in enumerate(cat.ids)}
    ev_ts = events["ts"].to_numpy()
    anchor_days = pd.Timedelta(days=cfg.policies.logged_policy.anchor_days)

    txns: list[dict[str, np.ndarray]] = []
    holdings: list[pd.DataFrame] = []
    rules: list[pd.DataFrame] = []
    takeups: list[pd.DataFrame] = []
    decisions: list[pd.DataFrame] = []
    pending: list[pd.DataFrame] = []
    early: list[pd.DataFrame] = []
    mat_table = pd.DataFrame()
    registry = pd.Series(dtype=np.int64)  # lot id -> row in the maturity table, or -1 when the reminder was missed
    opted_out = np.zeros(n, dtype=bool)
    carry = (-1, np.zeros(n, dtype=np.int64))  # pushes delivered in the week the next month starts in
    n_decisions = 0

    def channel(who: np.ndarray) -> np.ndarray:
        app = rng.random(len(who)) < self_dir[who]
        return np.where(app | ~has_rm[who], "app", "rm")

    def log(who: np.ndarray, ts: np.ndarray, code: np.ndarray, side: str, amount: np.ndarray, chan,
            tracking=None) -> None:
        if len(who):
            txns.append({"cust": who, "ts": ts, "code": code, "side": np.full(len(who), side, dtype=object),
                         "amount": amount, "channel": np.broadcast_to(np.asarray(chan, dtype=object), len(who)),
                         "tracking": np.broadcast_to(np.asarray(tracking, dtype=object), len(who))})

    for m, end in enumerate(ends):
        month_start = starts[m]
        span = (end - month_start).days + 1
        month_end = end + pd.Timedelta(days=1)  # exclusive

        def when(k: int, base: pd.Timestamp = month_start, days: int = span) -> np.ndarray:
            offset = rng.integers(0, days, k) * DAY + rng.integers(8 * 60, 21 * 60, k) * MINUTE
            return np.datetime64(base) + offset.astype("timedelta64[ns]")

        # 1. Market returns; fixed-term products accrue their yield to maturity.
        r = returns.iloc[m].reindex(cat.l1[lots["code"]]).to_numpy()
        growth = np.where(cat.fixed_term[lots["code"]], cat.yield_[lots["code"]] / 12, r)
        lots["value"] = lots["value"] * (1 + growth)
        cash = cash * (1 + w.market.cash_yield / 12)

        # 2. Maturities (E7).
        due = ~np.isnat(lots["maturity"]) & (lots["maturity"] < np.datetime64(month_end))
        if due.any():
            who, code, amt, mat = lots["cust"][due], lots["code"][due], lots["value"][due], lots["maturity"][due]
            lot = lots["lot"][due]
            log(who, mat, code, "maturity", amt, "auto")
            row = registry.reindex(lot).fillna(-1).to_numpy(dtype=np.int64)
            wow = row >= 0
            sent = np.zeros(len(who), dtype=bool)
            lead = np.zeros(len(who))
            if wow.any():
                sent[wow] = mat_table["delivered"].to_numpy(dtype=bool)[row[wow]]
                lead[wow] = mat_table["lead_days"].to_numpy()[row[wow]]
            before = mat < np.datetime64(window_start + pd.Timedelta(days=lead_hi))
            rm_call = ~wow & before & has_rm[who] & (m_rng.random(len(who)) < mc.rm_share)
            lead = np.where(rm_call, m_rng.integers(mc.lead_days[0], mc.lead_days[1] + 1, len(who)), lead)
            contacted = sent | rm_call
            p_roll = pe.E7_maturity_timing.base_reinvest_no_contact + _uplift(cfg, lead) * contacted
            roll = m_rng.random(len(who)) < p_roll
            chan = np.where(sent, np.where(rm_channel[who] & has_rm[who], "rm", "app"),
                            np.where(rm_call, "rm", "auto")).astype(object)
            if wow.any():
                mat_table.loc[row[wow], "reinvested"] = roll[wow]
                mat_table.loc[row[wow], "reinvest_channel"] = np.where(roll[wow] & (chan[wow] != "auto"), chan[wow],
                                                                       None)
                mat_table.loc[row[wow], "maturity_ts"] = mat[wow]
            new_code, new_mat = _fresh_term(cat, code[roll], mat[roll], m_rng)
            tracking = np.full(len(who), None, dtype=object)
            if wow.any():
                tid = mat_table["tracking_id"].to_numpy(dtype=object)[row[wow]]
                tracking[wow] = np.where(sent[wow], tid, None)
            log(who[roll], mat[roll] + MINUTE, new_code, "buy", amt[roll], chan[roll], tracking[roll])
            np.add.at(cash, who[~roll], amt[~roll])
            lots = {k: v[~due] for k, v in lots.items()}
            lots = _append(lots, who[roll], new_code, amt[roll], new_mat, lot_ids.new(int(roll.sum())))
        lots = _by_customer(lots)
        aum = cash + np.bincount(lots["cust"], weights=lots["value"], minlength=n)

        # 3. Sales and bookings.
        lo_i, hi_i = act.contacts["ts"].searchsorted([month_start, month_end])
        cm = act.contacts.iloc[lo_i:hi_i]
        req: list[pd.DataFrame] = []
        sale = s_rng.random(len(cm)) < tp.rm_sale_per_contact
        req.append(_requests(cm["cust"].to_numpy()[sale], cm["ts"].to_numpy()[sale], -1, "rm", "rm"))
        go = np.flatnonzero(s_rng.random(n) < tp.app_monthly * self_dir)
        if len(go):
            d0 = int(act.day(np.array([np.datetime64(month_start)]))[0])
            dd = np.arange(d0, d0 + span)
            weight = st_book[act.stage[np.ix_(go, dd)]] * (act.sessions[np.ix_(go, dd)] > 0) + 1e-6
            day = dd[_choose(weight, s_rng)]
            ts = act.days.to_numpy()[day] + s_rng.integers(7 * 60, 23 * 60, len(go)) * MINUTE
            req.append(_requests(go, ts, -1, "app", "app"))
        for p_l2, spec in pe.E3_sales_push_bias.pushed.items():
            cols = [cfg.taxonomy.concern_ids.index(x) for x in spec.push_from]
            rates = np.array(list(spec.push_from.values()))
            yearly = 1 - np.prod(1 - present[:, cols] * rates[None, :], axis=1)
            monthly = 1 - (1 - yearly) ** (1 / 12)
            go = np.flatnonzero(has_rm & cka & (s_rng.random(n) < monthly))
            req.append(_requests(go, when(len(go)), roles.j[p_l2], "rm", "push"))
        if pending:
            queue = pd.concat(pending, ignore_index=True)
            now = queue["ts"] < np.datetime64(month_end)
            req.append(queue[now])
            pending = [queue[~now]] if (~now).any() else []
        books = pd.concat([x for x in req if len(x)], ignore_index=True) if any(len(x) for x in req) else None
        if books is not None:
            books = books.sort_values(["ts", "cust"], kind="stable").reset_index(drop=True)
            cust_b = books["cust"].to_numpy()
            j = books["l2"].to_numpy().astype(int)
            need = j < 0
            if need.any():
                cb = cust_b[need]
                feasible = ((~roles.complex)[None, :] | cka[cb][:, None]) & (
                    ~roles.holdable[None, :] | (roles.cheapest[None, :] <= cash[cb][:, None])) & (
                    ~roles.transfer[None, :] | (held[cb] > 0)[:, None])
                weight = (appeal[cb] + background) * pref[cb] * feasible
                pick = _choose(weight, s_rng)
                j[need] = np.where(weight.sum(axis=1) > 0, pick, -1)
            ok = j >= 0
            books, j, cust_b = books[ok].reset_index(drop=True), j[ok], cust_b[ok]
            code = np.array([code_of.get(x, -1) if isinstance(x, str) else -1 for x in books["l3"]], dtype=int)
            missing = code < 0
            if missing.any():
                code[missing] = _pick_sku(cfg, cat, roles, j[missing], books["ts"].to_numpy()[missing],
                                          cash[cust_b[missing]], s_rng)
            ts_b = books["ts"].to_numpy()
            base_amt = s_rng.uniform(*tp.amount_share, len(books)) * aum[cust_b]
            amount = np.select(
                [roles.holdable[j], roles.cover[j], roles.transfer[j]],
                [np.maximum(base_amt, cat.min_ticket[code]),
                 s_rng.uniform(*tp.cover_years, len(books)) * income[cust_b],
                 s_rng.uniform(*w.held_away_process.moved_share, len(books)) * held[cust_b]], base_amt)
            spend = np.where(roles.holdable[j], amount, 0.0)
            cum = pd.Series(spend).groupby(cust_b).cumsum().to_numpy()
            accept = (cum <= cash[cust_b]) & (amount > 0)
            books, j, cust_b, code, ts_b, amount = (books[accept].reset_index(drop=True), j[accept], cust_b[accept],
                                                    code[accept], ts_b[accept], amount[accept])
            source = books["source"].to_numpy(dtype=object)
            p_res = np.clip(tp.resolve[0] + tp.resolve[1] * best[cust_b, j], 0, 1)
            for p_l2, spec in pe.E3_sales_push_bias.pushed.items():
                p_res = np.where((source == "push") & (j == roles.j[p_l2]), spec.resolve_rate, p_res)
            resolved = s_rng.random(len(books)) < p_res
            anx_idea = books["anxious_idea"].to_numpy(dtype=bool)
            p_red = np.where(resolved, tp.redeemed_90d.resolved, tp.redeemed_90d.unresolved)
            p_red = p_red + anx_idea * pe.E8_anxiety_backfire.early_redemption_uplift
            kept = ~(s_rng.random(len(books)) < np.clip(p_red, 0, 1))
            chan_b = books["channel"].to_numpy(dtype=object)
            track = books["tracking_id"].to_numpy(dtype=object)

            hold = np.flatnonzero(roles.holdable[j])
            np.subtract.at(cash, cust_b[hold], amount[hold])
            ft = cat.fixed_term[code[hold]]
            new_code, new_mat = code[hold].copy(), _no_maturity(len(hold))
            if ft.any():
                new_code[ft], new_mat[ft] = _fresh_term(cat, code[hold][ft], ts_b[hold][ft], s_rng)
            code[hold] = new_code
            new_lots = lot_ids.new(len(hold))
            lots = _by_customer(_append(lots, cust_b[hold], new_code, amount[hold], new_mat, new_lots))
            log(cust_b[hold], ts_b[hold], new_code, "buy", amount[hold], chan_b[hold], track[hold])
            cov = np.flatnonzero(roles.cover[j])
            np.add.at(sum_assured, cust_b[cov], amount[cov])
            ref = np.flatnonzero(roles.referral[j] & resolved)
            no_nominee[cust_b[ref]] = False
            tr = np.flatnonzero(roles.transfer[j])
            np.add.at(cash, cust_b[tr], amount[tr])
            np.subtract.at(held, cust_b[tr], amount[tr])
            held = np.maximum(held, 0)
            log(cust_b[tr], ts_b[tr], code[tr], "transfer_in", amount[tr], chan_b[tr], track[tr])

            # Take-ups that are not held are redeemed early (sold, cover cancelled, money moved back out).
            lot_of = np.full(len(books), -1, dtype=np.int64)
            lot_of[hold] = new_lots
            mat_of = np.full(len(books), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
            mat_of[hold] = new_mat
            sale_ts = ts_b + s_rng.integers(7, tp.outcome_days + 1, len(books)) * DAY
            sale_ts = np.where(np.isnat(mat_of) | (mat_of > sale_ts), sale_ts, mat_of - DAY)
            out = np.flatnonzero(~kept)
            early.append(pd.DataFrame({"lot": lot_of[out], "cust": cust_b[out], "ts": sale_ts[out], "j": j[out],
                                       "code": code[out], "amount": amount[out], "channel": chan_b[out]}))
            known = ts_b + tp.outcome_days * DAY <= np.datetime64(end_of_history)
            takeups.append(pd.DataFrame({
                "cust": cust_b, "ts": ts_b, "l2": np.array(roles.ids, dtype=object)[j], "l3": cat.ids[code],
                "channel": chan_b, "tracking_id": track, "amount_sgd": amount.round(2),
                "resolved": pd.array(np.where(known, resolved, pd.NA), dtype="boolean"),
                "held_90d": pd.array(np.where(known, kept, pd.NA), dtype="boolean"),
                "source": source, "fit": best[cust_b, j], "anxious_idea": anx_idea,
            }))

            # Kept, resolving take-ups lower the concern they resolve from their date: the best-fitting one the
            # customer has, both for a combination product (E2). A position lowers it by its share of AUM over
            # resolve_full_share; a referral resolves it. The protection gap and wealth held elsewhere are states:
            # any kept cover lowers the first by the years of income added, and any kept consolidation the second
            # by the share of wealth moved in, each over its slope. Idle cash is a
            # tendency: other purchases spend the cash and income rebuilds it (step 6b). Below the concern floor
            # a concern is gone. The customer's pull towards products and cash target follow.
            ri = np.flatnonzero(resolved & kept)
            rc, rj, rts = cust_b[ri], j[ri], ts_b[ri]
            size = np.where(roles.holdable[rj], amount[ri] / np.maximum(aum[rc], 1.0), np.inf)  # inf: resolves
            score = np.where(present[rc], fit.matrix[:, rj].T + pushed_from[rj], -np.inf)
            top = np.argmax(score, axis=1) if len(ri) else np.zeros(0, dtype=int)
            ok = np.isfinite(score[np.arange(len(ri)), top]) if len(ri) else np.zeros(0, dtype=bool)
            ok &= ~(roles.cover[rj] & (top == prot_col)) & ~(roles.transfer[rj] & (top == away_col))  # below
            done = [pd.DataFrame({"cust": rc[ok], "k": top[ok], "ts": rts[ok],
                                  "drop": np.minimum(size[ok] / full_share[top[ok]], 1.0)})]
            for a, b, jj, _ in fit.combos:
                pair = (rj == jj) & present[rc, a] & present[rc, b]
                for k in (a, b):
                    sel = pair & (top != k)
                    done.append(pd.DataFrame({"cust": rc[sel], "k": k, "ts": rts[sel],
                                              "drop": np.minimum(size[sel] / full_share[k], 1.0)}))
            cov = np.flatnonzero(kept & roles.cover[j] & present[cust_b, prot_col])
            done.append(pd.DataFrame({"cust": cust_b[cov], "k": prot_col, "ts": ts_b[cov],
                                      "drop": amount[cov] / np.maximum(income[cust_b[cov]], 1.0) / cover_slope}))
            moved = np.flatnonzero(kept & roles.transfer[j] & present[cust_b, away_col])
            before = held[cust_b[moved]] + amount[moved] + aum[cust_b[moved]]  # wealth here and elsewhere
            done.append(pd.DataFrame({"cust": cust_b[moved], "k": away_col, "ts": ts_b[moved],
                                      "drop": amount[moved] / np.maximum(before, 1.0) / away_slope}))
            done = [x for x in done if len(x)]
            if done:
                ch = pd.concat(done, ignore_index=True).sort_values("ts", kind="stable")
                ch = ch.groupby(["cust", "k", "ts"], as_index=False)["drop"].sum()
                ch["cum"] = ch.groupby(["cust", "k"])["drop"].cumsum()
                cu, kk = ch["cust"].to_numpy(), ch["k"].to_numpy()
                level = np.maximum(c_now[cu, kk] - ch["cum"].to_numpy(), 0.0)
                level = np.where(level < w.concern_floor, 0.0, level)
                ch["intensity"] = level
                changes.append(ch[["cust", "k", "ts", "intensity"]])
                last = ch.groupby(["cust", "k"]).tail(1)
                lc, lk = last["cust"].to_numpy(), last["k"].to_numpy()
                c_now[lc, lk] = last["intensity"].to_numpy()
                gone = ch[ch["intensity"] == 0].groupby(["cust", "k"], as_index=False)["ts"].min()
                resolved_at[gone["cust"].to_numpy(), gone["k"].to_numpy()] = gone["ts"].to_numpy(dtype="datetime64[ns]")
                present = c_now > 0
                appeal, best = customer_fit(fit, c_now)
                who_resp.fit = best
                cash_target = planned_cash + _lerp(cfg, "idle_cash", c_now[:, idle_col])

        # 4. Early redemptions due this month.
        if early:
            queue = pd.concat(early, ignore_index=True)
            now = queue["ts"].to_numpy() < np.datetime64(month_end)
            early = [queue[~now]] if (~now).any() else []
            q = queue[now]
            pos = pd.Index(lots["lot"]).get_indexer(q["lot"].to_numpy())
            sold = pos >= 0
            if sold.any():
                pp = pos[sold]
                qs = q[sold]
                val = lots["value"][pp]
                log(lots["cust"][pp], qs["ts"].to_numpy(), lots["code"][pp], "sell", val,
                    qs["channel"].to_numpy(dtype=object))
                np.add.at(cash, lots["cust"][pp], val)
                keep = np.ones(len(lots["cust"]), dtype=bool)
                keep[pp] = False
                lots = {k: v[keep] for k, v in lots.items()}
            qj = q["j"].to_numpy()
            back = q[roles.transfer[qj] & ~sold]
            if len(back):
                bc = back["cust"].to_numpy()
                amt = np.minimum(back["amount"].to_numpy(), cash[bc])
                pos_amt = amt > 0
                log(bc[pos_amt], back["ts"].to_numpy()[pos_amt], back["code"].to_numpy()[pos_amt], "transfer_out",
                    amt[pos_amt], back["channel"].to_numpy(dtype=object)[pos_amt])
                np.subtract.at(cash, bc, amt)
                np.add.at(held, bc, amt)
            cancel = q[roles.cover[qj] & ~sold]
            np.subtract.at(sum_assured, cancel["cust"].to_numpy(), cancel["amount"].to_numpy())
            np.maximum(sum_assured, 0, out=sum_assured)
        lots = _by_customer(lots)
        aum = cash + np.bincount(lots["cust"], weights=lots["value"], minlength=n)

        # 5. Cash above plan, put back to work by the customer or by the RM at a contact.
        contacts_now = np.bincount(cm["cust"].to_numpy(), minlength=n)
        p_rm = 1 - (1 - tp.rm_redeploy_per_contact) ** contacts_now
        by_rm = rng.random(n) < p_rm
        by_self = rng.random(n) < p_self_redeploy
        excess = cash - cash_target * aum
        go = np.flatnonzero((excess > pf.redeploy_min_share * aum) & (by_rm | by_self))
        if len(go):
            chan_go = np.where(by_rm[go], "rm", channel(go)).astype(object)
            amt, ts = excess[go], when(len(go))
            held_l2 = cat.l2_index[lots["code"]]
            mine = held_l2 >= 0
            current = np.zeros_like(target)
            np.add.at(current, (lots["cust"][mine], held_l2[mine]), lots["value"][mine])
            gap = target[go] * (current[go].sum(axis=1) + amt)[:, None] - current[go]
            ok = (cat.l2_cheapest[None, :] <= amt[:, None]) & (target[go] > 0)
            jj = np.argmax(np.where(ok, gap, -np.inf), axis=1)
            jj = np.where(ok.any(axis=1), jj, cat.l2_index[cat.default_code])
            term = cat.l2_fixed_term[jj]
            new_code, new_mat = _fresh_term(cat, cat.l2_default[jj[term]], ts[term], rng)
            log(go[term], ts[term], new_code, "buy", amt[term], chan_go[term])
            lots = _append(lots, go[term], new_code, amt[term], new_mat, lot_ids.new(int(term.sum())))
            rest = np.flatnonzero(~term)
            frame = pd.DataFrame({"cust": lots["cust"], "l2i": cat.l2_index[lots["code"]], "value": lots["value"],
                                  "row": np.arange(len(lots["cust"]))})
            frame = frame[(frame["l2i"] >= 0) & ~cat.fixed_term[lots["code"]]]
            largest = frame.sort_values("value").drop_duplicates(["cust", "l2i"], keep="last")
            key = pd.MultiIndex.from_arrays([largest["cust"], largest["l2i"]])
            found = pd.Series(largest["row"].to_numpy(), index=key).reindex(
                pd.MultiIndex.from_arrays([go[rest], jj[rest]])).to_numpy()
            has = ~np.isnan(found)
            rows_ = found[has].astype(int)
            np.add.at(lots["value"], rows_, amt[rest][has])
            log(go[rest][has], ts[rest][has], lots["code"][rows_], "buy", amt[rest][has], chan_go[rest][has])
            fresh = rest[~has]
            if len(fresh):
                code_f = cat.l2_default[jj[fresh]]
                log(go[fresh], ts[fresh], code_f, "buy", amt[fresh], chan_go[fresh])
                lots = _append(lots, go[fresh], code_f, amt[fresh], _no_maturity(len(fresh)), lot_ids.new(len(fresh)))
            lots = _by_customer(lots)
            cash[go] -= amt

        # 6. Trades: switches between two different tradable positions, value-weighted on both sides.
        trad = np.flatnonzero(cat.tradable[lots["code"]] & (lots["value"] > 0))
        t_cust = lots["cust"][trad]
        n_trad = np.bincount(t_cust, minlength=n)
        n_tr = np.where(n_trad >= 2, rng.poisson(trades_rate), 0)
        pairs = n_tr // 2 + ((n_tr % 2 == 1) & (rng.random(n) < 0.5))  # a switch is two trades
        pc = np.repeat(np.arange(n), pairs)
        if len(pc):
            weights = lots["value"][trad]
            sell = _pick_within(t_cust, weights, pc, rng)
            buy = _pick_within(t_cust, weights, pc, rng)
            for _ in range(pf.trade_redraws):
                same = np.flatnonzero(buy == sell)
                if not len(same):
                    break
                buy[same] = _pick_within(t_cust, weights, pc[same], rng)
            ok = buy != sell
            pc, sell, buy = pc[ok], trad[sell[ok]], trad[buy[ok]]
            invested = np.bincount(t_cust, weights=weights, minlength=n)
            cap = np.minimum(lots["value"][sell], lots["value"][buy]) / (2 * pairs[pc])
            amt = np.minimum(pf.trade_size_share * invested[pc], cap)
            np.subtract.at(lots["value"], sell, amt)
            np.add.at(lots["value"], buy, amt)
            ts = when(len(pc))
            chan = channel(pc)
            log(pc, ts, lots["code"][sell], "sell", amt, chan)
            log(pc, ts + np.timedelta64(2, "m"), lots["code"][buy], "buy", amt, chan)

        # 6b. Income refills part of any shortfall below the cash target.
        top_up = np.minimum(pf.cash_topup.gap_share * np.maximum(cash_target * aum - cash, 0),
                            pf.cash_topup.income_share * income / 12)
        cash += top_up

        # 7. Month-end snapshots.
        holdings.append(_holdings(lots, end, people, cat))
        rules.append(_rule_inputs(cfg, lots, cash, end, people, cat, ff, sum_assured, no_nominee))
        aum_end = rules[-1]["aum"].to_numpy()
        held_share[:, m] = held / np.maximum(held + aum_end, 1e-9)

        # 8. The logged months: logging_v1 decides the next month from this snapshot; customers respond.
        nm = m + 1
        if win_first <= nm < len(ends):
            n_start, n_end = starts[nm], ends[nm]
            n_stop = n_end + pd.Timedelta(days=1)
            mat = lots["maturity"]
            upcoming = ~np.isnat(mat) & (mat >= np.datetime64(n_start)) & (
                mat < np.datetime64(n_stop + pd.Timedelta(days=lead_hi)))
            fresh_lot = upcoming & ~np.isin(lots["lot"], registry.index.to_numpy())
            if fresh_lot.any():
                idx = np.flatnonzero(fresh_lot)
                lead, explored, prop = maturity_leads(cfg, len(idx), p_rng)
                due_day = (mat[idx].astype("datetime64[D]") - lead * DAY).astype("datetime64[ns]")
                ts = due_day + p_rng.integers(8 * 60, 22 * 60, len(idx)) * MINUTE
                missed = ts < np.datetime64(n_start)
                new = pd.DataFrame({
                    "cust": lots["cust"][idx], "lot": lots["lot"][idx], "ts": ts, "maturity": mat[idx],
                    "l2": cat.l2[lots["code"][idx]], "l3": cat.ids[lots["code"][idx]], "lead_days": lead,
                    "explored": explored, "propensity": prop, "delivered": False, "tracking_id": None,
                    "reinvested": pd.NA, "reinvest_channel": None, "maturity_ts": pd.NaT,
                })[~missed]
                start_row = len(mat_table)
                mat_table = pd.concat([mat_table, new], ignore_index=True)
                rows_new = np.full(len(idx), -1, dtype=np.int64)
                rows_new[~missed] = start_row + np.arange(int((~missed).sum()))
                registry = pd.concat([registry, pd.Series(rows_new, index=lots["lot"][idx])])
            due_m = mat_table[(mat_table["ts"] >= n_start) & (mat_table["ts"] < n_stop)] if len(mat_table) else mat_table
            lo_e, hi_e = np.searchsorted(ev_ts, [np.datetime64(n_start - anchor_days), np.datetime64(n_stop)])
            seen = np.where(consent, np.clip(held_share[:, m] + seen_noise[:, m], 0, 1), np.nan)
            prev_end = ends[m - 1] if m > 0 else end
            inputs = PolicyInputs(
                customers=customers_obs, concerns_rule=rules[-1].reset_index(drop=True), holdings=holdings[-1],
                events=events.iloc[lo_e:hi_e], held_away_share=seen,
                new_dependant=_recent(nd_date, end), new_dependant_before=_recent(nd_date, prev_end),
                opted_out=opted_out.copy(), equity_return=float(returns["equities"].iloc[m]) if "equities" in returns
                else 0.0, pushes_this_week=carry[1])
            d = decide(cfg, p_shelf, inputs, arms, due_m.reset_index().rename(columns={"index": "table_row"}),
                       n_start, n_end, p_rng)
            if len(d):
                d["tracking_id"] = ids("D", n_decisions + np.arange(1, len(d) + 1), 8).to_numpy(dtype=object)
                n_decisions += len(d)
                day = act.day(d["ts"].to_numpy())
                cust_d = d["cust"].to_numpy()
                d, reqs = respond(cfg, d, who_resp, act.stage[cust_d, day], act.anxious[cust_d, day],
                                  held_share[:, m], roles.ids, roles.transfer_j, opted_out, carry, r_rng)
                is_mat = d["mrow"].to_numpy() >= 0
                if is_mat.any():
                    t_rows = due_m.index.to_numpy()[d["mrow"].to_numpy()[is_mat]]
                    mat_table.loc[t_rows, "delivered"] = d["delivered"].to_numpy()[is_mat]
                    mat_table.loc[t_rows, "tracking_id"] = d["tracking_id"].to_numpy()[is_mat]
                    d.loc[is_mat, "mrow"] = t_rows
                decisions.append(d)
                if len(reqs):
                    pending.append(reqs)
            if nm + 1 < len(ends):
                nw = int(week_of(np.array([np.datetime64(starts[nm + 1])]))[0])
                late = (d["channel"] == "push").to_numpy() & d["delivered"].to_numpy(dtype=bool) & (
                    week_of(d["ts"].to_numpy()) == nw) if len(d) else np.zeros(0, dtype=bool)
                carry = (nw, np.bincount(d["cust"].to_numpy()[late], minlength=n) if len(d) else np.zeros(n, np.int64))

    history = History(
        holdings=pd.concat(holdings, ignore_index=True),
        transactions=_transactions(txns, people, cat),
        concerns_rule=pd.concat(rules, ignore_index=True),
        returns=returns,
        takeup=_takeup_table(takeups, people),
        decisions=pd.concat(decisions, ignore_index=True) if decisions else pd.DataFrame(),
        maturity=mat_table,
        held_share=held_share,
        resolved_at=resolved_at,
        concern_changes=pd.concat(changes, ignore_index=True) if changes else pd.DataFrame(
            {"cust": [], "k": [], "ts": pd.Series([], dtype="datetime64[ns]"), "intensity": []}),
        seen_noise=seen_noise,
        arms=arms,
    )
    return history


def _recent(dates: np.ndarray, end: pd.Timestamp) -> np.ndarray:
    e = np.datetime64(end)
    return ~np.isnat(dates) & (dates <= e) & (dates > e - np.timedelta64(365, "D"))


def _requests(cust: np.ndarray, ts: np.ndarray, j: int, channel: str, source: str) -> pd.DataFrame:
    return pd.DataFrame({"cust": cust, "ts": np.asarray(ts, dtype="datetime64[ns]"), "l2": j, "l3": None,
                         "channel": channel, "tracking_id": None, "source": source, "anxious_idea": False})


def _pick_sku(cfg: Config, cat: _Catalogue, roles: _Roles, j: np.ndarray, ts: np.ndarray, cash: np.ndarray,
              rng: np.random.Generator) -> np.ndarray:
    """The SKU taken up within each L2: the latest launched note for notes, else an affordable standing SKU,
    house-preferred ones more often."""
    out = np.empty(len(j), dtype=int)
    pref_w = cfg.world.takeup_process.house_preferred_weight
    hp = cat.house
    for jj in np.unique(j):
        sel = np.flatnonzero(j == jj)
        l2 = roles.ids[jj]
        launches = cat.notes.get(l2)
        if launches is not None and len(launches):
            k = np.searchsorted(cat.launch[launches], ts[sel], side="right") - 1
            out[sel] = np.where(k >= 0, launches[np.maximum(k, 0)], roles.standing[jj][0])
            continue
        skus = roles.standing[jj]
        weight = np.where(hp[skus], pref_w, 1.0)[None, :] * (cat.min_ticket[skus][None, :] <= cash[sel][:, None])
        weight = np.where(weight.sum(axis=1, keepdims=True) > 0, weight, 1.0)
        out[sel] = skus[_choose(weight, rng)]
    return out


def _takeup_table(parts: list[pd.DataFrame], people: pd.DataFrame) -> pd.DataFrame:
    if not parts:
        return pd.DataFrame()
    t = pd.concat(parts, ignore_index=True).sort_values(["ts", "cust"], kind="stable").reset_index(drop=True)
    t.insert(0, "takeup_id", ids("U", np.arange(1, len(t) + 1), 8))
    t.insert(1, "customer_id", people["customer_id"].to_numpy()[t["cust"].to_numpy()])
    return t
