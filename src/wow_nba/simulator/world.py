"""The simulated world and its daily loop.

History: 52 weeks under the logging policy P0 (epsilon exploration, holdouts, propensities).
Forward: the end-of-history state is resumed and run for 12 weeks under any policy, with the same
market and the same organic random streams, so policies are compared on common random numbers.

Only the simulator sees latent traits and writes truth tables. Policies receive an
`ObservableView` built from what a bank would know.
"""

from __future__ import annotations

import json
import pickle
import random
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from wow_nba import contracts
from wow_nba.config import SEGMENTS, Config
from wow_nba.decision.engine import RecordBuilder, in_holdout, run_conversation_mode, run_event_mode
from wow_nba.features.state import ObservableView, exposure_weights
from wow_nba.genai.understand import extract_exposure
from wow_nba.needs.detect import NeedDetector
from wow_nba.simulator import behaviour as bh
from wow_nba.simulator.language import exposure_label, generate_session, sample_stage
from wow_nba.simulator.market import MarketPath, make_market, product_prices
from wow_nba.simulator.population import Population, make_population, softmax
from wow_nba.simulator.shelf import Shelf, make_shelf

PUSH_ACTIONS = bh.PUSH_ACTIONS
RM_ACTIONS = bh.RM_ACTIONS


def _rng(seed: int, *parts: int) -> np.random.Generator:
    return np.random.default_rng([seed, *parts])


@dataclass
class Book:
    """Position lots in flat arrays (fast daily valuation)."""

    client: list[int] = field(default_factory=list)
    product: list[int] = field(default_factory=list)
    units: list[float] = field(default_factory=list)
    buy_day: list[int] = field(default_factory=list)
    mat_day: list[int] = field(default_factory=list)
    active: list[bool] = field(default_factory=list)
    by_client: dict[int, set[int]] = field(default_factory=lambda: defaultdict(set))

    def add(self, c: int, p: int, units: float, day: int, mat: int) -> int:
        k = len(self.client)
        self.client.append(c)
        self.product.append(p)
        self.units.append(units)
        self.buy_day.append(day)
        self.mat_day.append(mat)
        self.active.append(True)
        self.by_client[c].add(k)
        return k

    def close(self, k: int) -> None:
        self.active[k] = False
        self.by_client[self.client[k]].discard(k)

    def arrays(self) -> tuple[np.ndarray, ...]:
        act = np.array(self.active, dtype=bool)
        idx = np.flatnonzero(act)
        return (idx, np.array(self.client)[idx], np.array(self.product)[idx],
                np.array(self.units)[idx], np.array(self.mat_day)[idx])


class Outputs:
    """Row buffers for every table produced by a run."""

    def __init__(self) -> None:
        self.rows: dict[str, list] = defaultdict(list)
        self.frames: dict[str, list[pd.DataFrame]] = defaultdict(list)

    def add(self, table: str, row: dict | tuple) -> None:
        self.rows[table].append(row)

    def add_frame(self, table: str, df: pd.DataFrame) -> None:
        if len(df):
            self.frames[table].append(df)

    def frame(self, table: str, columns: list[str] | None = None) -> pd.DataFrame:
        parts = list(self.frames.get(table, []))
        if self.rows.get(table):
            parts.append(pd.DataFrame(self.rows[table], columns=columns))
        if not parts:
            return pd.DataFrame(columns=columns)
        return pd.concat(parts, ignore_index=True)


LIQUID_WRAPPERS = {"unit_trust", "etf", "listed_stock", "metal_account", "bond"}
TXN_COLS = ["txn_id", "client_id", "product_id", "side", "amount_sgd", "channel", "ts", "rec_id"]
TT_COLS = ["txn_id", "cause", "cause_rec_id"]
CE_COLS = ["event_id", "client_id", "type", "amount_sgd", "ts", "known_ts", "product_id"]
SESS_COLS = ["session_id", "client_id", "channel", "triggered_by", "start", "n_turns", "rec_id", "cta"]


class World:
    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        w = cfg.world
        self.seed = w.seed
        self.start = pd.Timestamp(w.calendar.start)
        self.history_days = w.calendar.history_weeks * 7
        self.n_days = self.history_days + w.calendar.forward_weeks * 7
        self.pop: Population = make_population(cfg, _rng(self.seed, 1))
        self.shelf: Shelf = make_shelf(cfg, _rng(self.seed, 2), self.n_days)
        self.market: MarketPath = make_market(cfg, _rng(self.seed, 3), self.n_days, self.history_days)
        wr = np.array(self.shelf.wrappers)[self.shelf.wrapper_idx]
        cash_like = np.isin(wr, ["deposit"]) & np.isin(
            self.shelf.products["primary_exposure"].to_numpy(str), ["cash_sgd", "cash_usd"])
        cash_like |= wr == "dci"
        damp = np.where(wr == "structured_note", 0.5, 1.0)
        self.prices = product_prices(self.market.returns, self.shelf.lookthrough, wr, cash_like, damp)
        self.n = w.clients.n
        self.k = len(cfg.exposures.ids)
        self.exposure_ids = cfg.exposures.ids
        self.client_ids = self.pop.clients["client_id"].to_numpy(str)
        self.product_ids = self.shelf.products["product_id"].to_numpy(str)
        self.cka = self.pop.clients["cka_passed"].to_numpy(bool)
        self.consent = self.pop.clients["consent_data_sharing"].to_numpy(bool)
        self.wrapper_u = bh.wrapper_utility(cfg, self.pop.traits["yield_enhancement_taste"],
                                            self.pop.traits["self_direction"], self.shelf.wrappers)
        self.global_holdout = in_holdout(self.client_ids, cfg.policies.holdouts.global_)
        self.book = Book()
        self.cash = np.zeros(self.n)
        self.perf = np.ones((self.n, 11))  # ring of last 11 performance-index values
        self.anx_level = self.pop.traits["anxiety_baseline"].copy()
        self.anxious = np.zeros(self.n, dtype=bool)
        self.opted_out = np.zeros(self.n, dtype=bool)
        self.linked = np.zeros(self.n, dtype=bool)
        self.push_days: dict[int, list[int]] = defaultdict(list)
        self.suppress: dict[tuple[int, int], int] = {}
        self.fragile: dict[tuple[int, int], tuple[int, float]] = {}
        self.queue: dict[int, list[tuple]] = defaultdict(list)
        self.counters: dict[str, int] = defaultdict(int)
        self.prev_weights = np.zeros((self.n, self.k))
        self.detector = NeedDetector(cfg)
        self.prefix = "H"
        self.out = Outputs()
        self._init_book()

    # ------------------------------------------------------------------ helpers
    def _id(self, kind: str, width: int = 8) -> str:
        self.counters[kind] += 1
        return f"{kind}{self.prefix}{self.counters[kind]:0{width}d}"

    def ts(self, day: int, hour: float = 9.0) -> pd.Timestamp:
        return self.start + pd.Timedelta(days=day, hours=hour)

    def aum_now(self, day: int) -> np.ndarray:
        idx, c, p, u, _ = self.book.arrays()
        aum = self.cash.copy()
        np.add.at(aum, c, u * self.prices[min(day, self.n_days - 1), p])
        return aum

    def _available(self, day: int, include_held_notes: bool = False) -> dict[int, np.ndarray]:
        s = self.shelf
        avail = s.live(day)
        if include_held_notes:
            note = np.array(s.wrappers)[s.wrapper_idx] == "structured_note"
            avail = avail | (note & (s.launch_day < day) & (s.maturity_day > day + 14))
        avail &= ~((np.array(s.wrappers)[s.wrapper_idx] == "deposit")
                   & (self.shelf.products["name"].str.contains("Savings").to_numpy()))
        main = s.lookthrough.argmax(axis=1)
        return {j: np.flatnonzero(avail & (main == j)) for j in range(self.k)}

    def choose_product(self, rnd: random.Random, c: int, j: int, avail: dict[int, np.ndarray]) -> int:
        """P7 in action: wrapper by latent taste among available, CKA-eligible products."""
        cand = avail.get(j, np.array([], dtype=int))
        if len(cand) == 0:
            return -1
        if not self.cka[c]:
            cand = cand[~self.shelf.requires_cka[cand]]
            if len(cand) == 0:
                return -1
        wi = self.shelf.wrapper_idx[cand]
        ws = np.unique(wi)
        u = self.wrapper_u[c, ws]
        pw = np.exp(u - u.max())
        w = ws[rnd.choices(range(len(ws)), weights=pw)[0]]
        pool = cand[wi == w]
        weights = np.where(self.shelf.house_preferred[pool], 1.5, 1.0)
        return int(pool[rnd.choices(range(len(pool)), weights=weights)[0]])

    def _lot_maturity(self, p: int, day: int) -> int:
        s = self.shelf
        wr = s.wrappers[s.wrapper_idx[p]]
        if wr == "dci":
            return -1  # DCIs auto-roll; not a maturity moment
        if s.maturity_day[p] >= 0:
            return int(s.maturity_day[p])
        if np.isfinite(s.tenor_days[p]) and wr == "deposit":
            return day + int(s.tenor_days[p])
        return -1

    # -------------------------------------------------------------- initial book
    def _init_book(self) -> None:
        rng = _rng(self.seed, 4)
        rnd = random.Random(self.seed * 7 + 4)
        seg = self.pop.segment
        aum = self.pop.total_wealth * (1 - self.pop.traits["held_away_share"])
        cash_mu = np.array([0.08, 0.12, 0.20, 0.30])[seg]
        cash_share = rng.beta(2, 2 * (1 - cash_mu) / cash_mu)
        self.cash = aum * cash_share
        avail = self._available(0, include_held_notes=True)
        for c in range(self.n):
            m = 3 + min(rng.poisson(2), 5)
            js = rng.choice(self.k, size=min(m, self.k), replace=False, p=self.pop.pi[c])
            split = rng.dirichlet(np.ones(len(js))) * aum[c] * (1 - cash_share[c])
            for j, amt in zip(js, split, strict=True):
                p = self.choose_product(rnd, c, int(j), avail)
                if p < 0 or amt < 1000:
                    self.cash[c] += amt
                    continue
                mat = self._lot_maturity(p, 0)
                if mat >= 0 and self.shelf.maturity_day[p] < 0:  # time deposit: random remaining tenor
                    mat = int(rng.integers(1, max(2, int(self.shelf.tenor_days[p]))))
                bd = -int(rng.integers(1, 365))
                self.book.add(c, p, amt / self.prices[0, p], bd, mat)
                if mat >= 0:
                    self.out.add("client_events", (self._id("CE"), self.client_ids[c], "maturity", float(amt),
                                                   self.ts(mat, 8), self.ts(bd, 8), self.product_ids[p]))

    # --------------------------------------------------------------- observable
    def observe(self, day: int, events_today: pd.DataFrame, client_events_today: pd.DataFrame,
                recent) -> ObservableView:  # noqa: ANN001
        idx, c, p, u, mat = self.book.arrays()
        val = u * self.prices[day, p]
        ci = np.concatenate([c, np.arange(self.n)])
        pi = np.concatenate([p, np.full(self.n, self.shelf.savings_sgd)])
        vi = np.concatenate([val, self.cash])
        weights, aum = exposure_weights(ci, pi, vi, self.shelf.lookthrough, self.n)
        mats = (mat >= day) & (mat <= day + 45)
        um = pd.DataFrame({
            "key": [f"L{k}" for k in idx[mats]], "client_idx": c[mats], "product_idx": p[mats],
            "exposure_idx": self.shelf.primary_idx[p[mats]], "mat_day": mat[mats], "amount": val[mats],
        })
        mk = self.market
        ev = events_today
        hv = ev[ev["type"] == "house_view_change"] if len(ev) else ev
        perf = self.perf
        dd10 = perf[:, -1] / perf.max(axis=1) - 1
        pushes_7d = np.zeros(self.n, dtype=int)
        for cc, days in self.push_days.items():
            pushes_7d[cc] = sum(1 for d in days if day - 7 < d <= day)
        date = self.start + pd.Timedelta(days=day)
        return ObservableView(
            day=day, ts=date, clients=self.pop.clients, exposures=self._exposures_df(),
            products=self.shelf.products, lookthrough=self.shelf.lookthrough, weights=weights,
            aum=aum, cash_sgd=self.cash.copy(), dd10=dd10, live_products=self.shelf.live(day),
            stance=mk.stance[day], conviction=mk.conviction[day],
            market_events_today=ev[["type", "exposure_idx", "magnitude"]] if len(ev) else
            pd.DataFrame(columns=["type", "exposure_idx", "magnitude"]),
            hv_changes_today=pd.DataFrame({"exposure_idx": hv["exposure_idx"].to_numpy(int) if len(hv) else [],
                                           "delta": hv["magnitude"].astype(int).to_numpy() if len(hv) else []}),
            client_events_today=client_events_today, upcoming_maturities=um, pushes_7d=pushes_7d,
            opted_out=self.opted_out.copy(), linked=self.linked.copy(), recent=recent,
            is_quarter_start=date.day == 1 and date.month in (1, 4, 7, 10),
            is_month_start=date.day == 1, is_week_start=date.day_of_week == 0,
        )

    def _exposures_df(self) -> pd.DataFrame:
        if not hasattr(self, "_exp_df"):
            self._exp_df = pd.DataFrame([{
                "exposure_id": e.id, "asset_class": e.asset_class, "region": e.region,
                "currency": e.currency, "duration": e.duration, "credit": e.credit, "style": e.style,
                "risk_rating": e.risk} for e in self.cfg.exposures.exposures])
        return self._exp_df

    # ------------------------------------------------------------- trade engine
    def _txn(self, day: int, c: int, p: int, side: str, amount: float, channel: str,
             rec_id: str | None, cause: str, cause_rec: str | None, hour: float = 11.0) -> str:
        tid = self._id("T")
        self.out.add("transactions", (tid, self.client_ids[c], self.product_ids[p], side,
                                      float(amount), channel, self.ts(day, hour), rec_id))
        self.out.add("truth_trades", (tid, cause, cause_rec))
        return tid

    def _client_event(self, day: int, c: int, typ: str, amount: float | None, known: int | None = None,
                      p: int | None = None) -> None:
        if day == getattr(self, "_today", -1):
            self._ce_today.append((c, typ, amount))
        self.out.add("client_events", (self._id("CE"), self.client_ids[c], typ, amount,
                                       self.ts(day, 8), self.ts(known if known is not None else day, 8),
                                       None if p is None else self.product_ids[p]))

    def buy(self, rnd: random.Random, day: int, c: int, j: int, amount: float, channel: str,
            rec_id: str | None, cause: str, cause_rec: str | None, avail: dict[int, np.ndarray],
            early_p: float) -> int:
        if (c, j) in self.suppress and self.suppress[(c, j)] >= day and cause in ("organic", "reinvest"):
            return -1
        p = self.choose_product(rnd, c, j, avail)
        if p < 0:
            return -1
        min_ticket = float(self.shelf.min_ticket[p])
        amount = max(amount, min_ticket)
        if amount > self.cash[c]:
            amount = self._fund_switch(day, c, j, amount, min_ticket, channel)
        self.cash[c] = max(0.0, self.cash[c] - amount)  # below the minimum ticket: a small top-up
        mat = self._lot_maturity(p, day)
        k = self.book.add(c, p, amount / self.prices[day, p], day, mat)
        frag = self.fragile.get((c, j))
        if frag is not None and frag[0] >= day and cause != "induced":
            early_p = early_p + frag[1]
        hour = 10.0 + 8 * rnd.random()
        self._txn(day, c, p, "buy", amount, channel, rec_id, cause, cause_rec, hour)
        if mat >= 0:
            self._client_event(mat, c, "maturity", amount, known=day, p=p)
        if rnd.random() < early_p:
            self.queue[day + rnd.randint(10, 80)].append(("sell_lot", k, "early_redemption"))
        return p

    def _fund_switch(self, day: int, c: int, j: int, amount: float, min_ticket: float, channel: str) -> float:
        """Size a buy that exceeds cash to what the client can fund, switching out of older holdings.

        Buys are sized as a share of AUM, and AUM includes illiquid holdings, so without this the
        shortfall would be new money and frequent traders would compound without bound. The buy is
        capped at cash plus older liquid holdings (never below the minimum ticket) and the gap is
        sold oldest first. Lots bought in the last 90 days and lots in the exposure being bought
        are left alone, so a switch never looks like an early redemption or nets out the buy.
        No random draws: the seeded streams, and so the analytic p0, are unchanged.
        """
        wr, px = self.shelf.wrappers, self.prices[day]
        lots = sorted(
            (k for k in self.book.by_client.get(c, ())
             if wr[self.shelf.wrapper_idx[self.book.product[k]]] in LIQUID_WRAPPERS
             and self.shelf.primary_idx[self.book.product[k]] != j and day - self.book.buy_day[k] >= 90),
            key=lambda k: (self.book.buy_day[k], k),
        )
        values = [self.book.units[k] * px[self.book.product[k]] for k in lots]
        amount = min(amount, max(self.cash[c] + sum(values), min_ticket))
        short = amount - self.cash[c]
        for k, value in zip(lots, values, strict=True):
            if short <= 1.0:
                break
            if value <= 0:
                continue
            frac = min(1.0, short / value)
            self.sell_lot(day, k, frac, channel, "organic")  # the client's own switch
            short -= value * frac
        return amount

    def sell_lot(self, day: int, k: int, frac: float, channel: str, cause: str) -> None:
        if not self.book.active[k]:
            return
        c, p = self.book.client[k], self.book.product[k]
        value = self.book.units[k] * self.prices[day, p]
        amt = value * frac
        self.cash[c] += amt
        if frac >= 0.999:
            self.book.close(k)
        else:
            self.book.units[k] *= 1 - frac
        self._txn(day, c, p, "sell", amt, channel, None, cause, None)

    # ----------------------------------------------------------------- the day
    def step(self, day: int, policy, builder: RecordBuilder) -> None:  # noqa: ANN001, C901
        cfg, b = self.cfg, self.cfg.world.behaviour
        seed = self.seed
        org = _rng(seed, 10, day)
        rnd = random.Random(seed * 1_000_003 + day)
        prng = _rng(seed, 20, day)
        resp = _rng(seed, 30, day)
        srnd = random.Random(seed * 2_000_003 + day)
        seg = self.pop.segment
        avail = self._available(day)
        self._today = day
        self._ce_today: list[tuple[int, str, float | None]] = []

        # 1. Performance index and anxiety (truth state; drawdown itself is observable).
        r = self.market.returns[day]
        port_ret = (self.prev_weights * r[None, :]).sum(axis=1)
        self.perf = np.roll(self.perf, -1, axis=1)
        self.perf[:, -1] = self.perf[:, -2] * (1 + port_ret)
        dd10 = self.perf[:, -1] / self.perf.max(axis=1) - 1
        thr = cfg.world.market.drawdown_anxiety_threshold
        base = self.pop.traits["anxiety_baseline"]
        ev = self.market.events
        ev_today = ev[(ev["day"] == day) & ev["type"].isin(["price_move", "rate_move"])] if len(ev) else ev
        shock = np.zeros(self.n)
        for j, mag in ev_today[["exposure_idx", "magnitude"]].itertuples(index=False):
            if mag < 0:
                shock = np.maximum(shock, self.prev_weights[:, int(j)] * -float(mag))
        new = (base + b.anxiety_drawdown_gain * np.maximum(0, -dd10 - thr)
               + b.anxiety_event_gain * shock + org.normal(0, 0.03, self.n))
        dec = b.anxiety_decay
        self.anx_level = np.maximum(new, dec * self.anx_level + (1 - dec) * base)
        self.anxious = self.anx_level > b.anxious_threshold

        # 2. Maturities today: proceeds to cash; organic reinvestment or withdrawal.
        reinvest_p = np.array([b.reinvest_no_contact[s] for s in SEGMENTS])
        reinvest_p[SEGMENTS.index("PR")] = float(cfg.world.planted_effects["P4_maturity_timing"]["base_reinvest_no_contact"])
        for k in [k for k in np.flatnonzero(np.array(self.book.mat_day) == day) if self.book.active[k]]:
            c, p = self.book.client[k], self.book.product[k]
            value = self.book.units[k] * self.prices[day, p]
            self.cash[c] += value
            self.book.close(k)
            self._txn(day, c, p, "maturity", value, "app", None, "maturity", None, 8.0)
            j = int(self.shelf.primary_idx[p])
            if org.random() < reinvest_p[seg[c]]:
                self.queue[day + int(org.integers(0, 11))].append(
                    ("buy", c, j, value * org.uniform(0.7, 1.0), "rm" if seg[c] == 2 else "app", None, "reinvest", None, b.early_redemption_base))
            elif org.random() < 0.3:
                self.queue[day + int(org.integers(5, 31))].append(("transfer_out", c, org.uniform(0.5, 1.0) * value))

        # 3. Scheduled actions (induced buys, RM bookings, early redemptions, consolidations...).
        for act in self.queue.pop(day, []):
            kind = act[0]
            if kind == "buy":
                _, c, j, amt, ch, rid, cause, crid, ep = act
                self.buy(rnd, day, c, j, amt, ch, rid, cause, crid, avail, ep)
            elif kind == "sell_lot":
                self.sell_lot(day, act[1], 1.0, "app", act[2])
            elif kind == "transfer_in":
                _, c, amt, cause, crid, tag = act
                self.cash[c] += amt
                self._txn(day, c, self.shelf.savings_sgd, "transfer_in", amt, "app", tag, cause, crid)
                self._client_event(day, c, "inflow", amt)
            elif kind == "transfer_out":
                _, c, amt = act
                amt = min(amt, self.cash[c])
                if amt > 0:
                    self.cash[c] -= amt
                    self._txn(day, c, self.shelf.savings_sgd, "transfer_out", amt, "app", None, "inflow", None)
            elif kind == "link":
                _, c, amt = act
                if not self.linked[c]:
                    self.linked[c] = True
                    self._client_event(day, c, "accounts_linked", amt)
            elif kind == "event":
                _, c, typ = act
                self._client_event(day, c, typ, None)

        # 4. Exogenous client events: large inflows, goal milestones, quarter ends.
        date = self.start + pd.Timedelta(days=day)
        aum = self.aum_now(day)
        inflow = np.flatnonzero(org.random(self.n) < b.large_inflow_rate_per_year / 365)
        for c in inflow:
            c = int(c)
            amt = float(aum[c] * org.uniform(0.1, 0.5))
            self.cash[c] += amt
            self._txn(day, c, self.shelf.savings_sgd, "transfer_in", amt, "app", None, "inflow", None)
            self._client_event(day, c, "inflow", amt)
        goals = np.flatnonzero(org.random(self.n) < 1 / 365)
        for c in goals:
            self._client_event(day, int(c), "goal_milestone", None)
        if date.day == 1 and date.month in (1, 4, 7, 10):
            ce_q = pd.DataFrame({"event_id": [self._id("CE") for _ in range(self.n)],
                                 "client_id": self.client_ids, "type": "quarter_end",
                                 "amount_sgd": np.nan, "ts": self.ts(day, 8), "known_ts": self.ts(day, 8),
                                 "product_id": None})
            self.out.add_frame("client_events", ce_q)

        # 5. Organic trades: constant hazard per client (keeps p0 exact), taste-driven exposure.
        u = org.random(self.n)
        traders = np.flatnonzero(u < self.pop.trade_rate)
        is_buy = org.random(len(traders)) < b.buy_share
        exp_draw = org.random(len(traders))
        amt_draw = org.uniform(0.03, 0.12, len(traders))
        chan_draw = org.random(len(traders))
        self.pending_buy: dict[int, set[int]] = defaultdict(set)
        research: list[tuple[int, int]] = []
        sd = self.pop.traits["self_direction"]
        for i, c in enumerate(traders):
            c = int(c)
            channel = "app" if chan_draw[i] < 0.15 + 0.85 * sd[c] else "rm"
            if is_buy[i]:
                j = int(np.searchsorted(np.cumsum(self.pop.pi[c]), exp_draw[i] * self.pop.pi[c].sum()))
                j = min(j, self.k - 1)
                p = self.buy(rnd, day, c, j, aum[c] * amt_draw[i], channel, None, "organic", None,
                             avail, b.early_redemption_base)
                if p >= 0:
                    self.pending_buy[c].add(j)
                    if channel == "app" and org.random() < 0.4:
                        research.append((c, j))
            else:
                lots = [k for k in self.book.by_client.get(c, ())
                        if self.shelf.wrappers[self.shelf.wrapper_idx[self.book.product[k]]] != "deposit"]
                if lots:
                    k = lots[int(org.integers(0, len(lots)))]
                    self.sell_lot(day, k, float(org.uniform(0.3, 1.0)), channel, "organic")

        # Organic account linking (reveals held-away wealth; sometimes consolidation follows).
        held_away = self.pop.total_wealth * self.pop.traits["held_away_share"]
        org_link = np.flatnonzero((org.random(self.n) < b.organic_link_rate_per_year / 365) & ~self.linked)
        for c in org_link:
            self.queue[day + 1].append(("link", int(c), float(held_away[c])))
            if org.random() < 0.5:
                self.queue[day + int(org.integers(5, 61))].append(
                    ("transfer_in", int(c), float(held_away[c] * org.uniform(0.2, 0.6)), "consolidation", None, None))

        # 6. Observable view, needs, event decisions.
        ev = self.market.events
        ev_today = ev[ev["day"] == day] if len(ev) else ev
        ce_today = self._client_events_today(day)
        view = self.observe(day, ev_today, ce_today, self._recent)
        self.prev_weights = view.weights
        budget = int(round(cfg.pushes.daily_budget_per_1000_clients * self.n / 1000))
        opps = self.detector.detect(view, policy.materiality(view), policy.held_away_band(view))
        dec = run_event_mode(policy, opps, view, cfg, prng, budget, builder, self.global_holdout)
        if len(dec):
            raised = opps.merge(pd.DataFrame({"client_idx": pd.Series(dec["client_id"]).str[1:].astype(int),
                                              "need": dec["need"]}), on=["client_idx", "need"])
            self.detector.mark_raised(raised, day)
        engaged_push = self.respond(day, dec, view, resp, rnd, avail, stage=None)

        # 7. Sessions: organic, push-opened and pre-trade research; then conversation decisions.
        sess, texts = self.sessions(day, srnd, org, engaged_push, research, dec, ev_today, view)
        if len(sess):
            # Policies see observable session metadata only; the true stage stays in the simulator.
            cdec = run_conversation_mode(policy, sess.drop(columns=["stage"]), texts, view, cfg, prng, builder,
                                         self.global_holdout)
            if len(cdec):
                stage = sess.set_index("session_id").loc[cdec["session_id"], "stage"].to_numpy()
                self.respond(day, cdec, view, resp, rnd, avail, stage=stage)

        # 8. RM discretion (P10): RMs call the wealthiest decile on their own, outside any policy.
        if date.day_of_week == 0:
            self.rm_discretion(day, view, resp, rnd, avail, builder)

        # 9. Weekly holdings snapshot.
        if day % 7 == 6:
            self.snapshot(day)

    # -------------------------------------------------------------- responses
    def _p0(self, c: np.ndarray, j: np.ndarray, need: np.ndarray, action: np.ndarray,
            lead: np.ndarray, need_exp: np.ndarray, window: np.ndarray) -> np.ndarray:
        """P(exposure hit with no contact), exactly from the organic processes."""
        b = self.cfg.world.behaviour
        h = self.pop.trade_rate[c] * b.buy_share * self.pop.pi[c, j]
        p_trade = 1 - (1 - h) ** window
        reinvest_p = np.array([b.reinvest_no_contact[s] for s in SEGMENTS])
        reinvest_p[SEGMENTS.index("PR")] = float(self.cfg.world.planted_effects["P4_maturity_timing"]["base_reinvest_no_contact"])
        mat = (need == "maturity") & (j == need_exp)
        p_no = (1 - p_trade) * np.where(mat, 1 - reinvest_p[self.pop.segment[c]], 1.0)
        cash = j == self.exposure_ids.index("cash_sgd")
        lam = b.large_inflow_rate_per_year
        link_org = b.organic_link_rate_per_year * 0.5
        p_no = p_no * np.where(cash, np.exp(-lam * window / 365) * np.exp(-link_org * window / 365), 1.0)
        p0 = 1 - p_no
        pend = np.array([jj in self.pending_buy.get(int(cc), ()) for cc, jj in zip(c, j, strict=True)])
        return np.clip(np.where(pend, 1.0, p0), 0.0, 1.0)

    def respond(self, day: int, dec: pd.DataFrame, view: ObservableView, resp: np.random.Generator,
                rnd: random.Random, avail: dict[int, np.ndarray], stage: np.ndarray | None) -> list[int]:
        """Apply the planted response model to delivered decisions; write truth effects."""
        if dec is None or len(dec) == 0:
            return []
        cfg, b = self.cfg, self.cfg.world.behaviour
        self.out.add_frame("decisions", dec)
        n = len(dec)
        c = dec["client_id"].str[1:].astype(int).to_numpy()
        eidx = {e: i for i, e in enumerate(self.exposure_ids)}
        j = dec["exposure_id"].map(eidx).to_numpy(int)
        action = dec["action"].to_numpy(str)
        need = dec["need"].to_numpy(str)
        mode = dec["mode"].to_numpy(str)
        delivered = dec["delivered"].to_numpy(bool)
        lead = dec["lead_days"].to_numpy(float)
        ctxs = [json.loads(x) for x in dec["context"]]
        need_exp = np.array([x["need_exposure"] for x in ctxs], dtype=int)
        need_mag = np.array([x["need_magnitude"] for x in ctxs], dtype=float)
        is_push = delivered & np.isin(action, list(PUSH_ACTIONS)) & (mode == "event")
        prior_today = pd.Series(is_push.astype(int)).groupby(c).cumsum().to_numpy() - is_push
        pushes_week = view.pushes_7d[c] + prior_today + is_push
        windows = cfg.policies.windows_days
        wname = np.array([cfg.policies.need_windows[x] for x in need])
        window = np.array([windows[w] for w in wname], dtype=float)
        window = np.where(action == "link_accounts", windows["link_accounts"], window)
        window = np.where(need == "maturity", np.nan_to_num(lead) + window, window)
        ctx = {
            "seg": self.pop.segment[c], "anxious": self.anxious[c], "action": action, "need": need,
            "mode": mode, "stage": stage if stage is not None else np.array([""] * n, dtype=object),
            "stance": view.stance[j], "lead": lead, "held_away": self.pop.traits["held_away_share"][c],
            "consent": self.consent[c].astype(float), "pushes_week": pushes_week,
            "digital": self.pop.traits["digital_affinity"][c], "is_push": is_push,
        }
        tau, decay, tags = bh.true_tau(cfg, ctx)
        p_eng = bh.engagement(cfg, ctx, decay)
        early_p, complaint_p, opt_p = bh.side_effects(cfg, ctx)
        p0 = self._p0(c, j, need, action, lead, need_exp, window)
        rm_act = np.isin(action, list(RM_ACTIONS)) | (mode == "rm")
        q = np.where(p0 < 1, np.maximum(tau, 0) / np.maximum(1 - p0, 1e-9), 0.0)
        q_eff = np.where(rm_act, np.minimum(q, 1.0), np.minimum(q, p_eng))
        s_sup = np.where(tau < 0, np.minimum(1.0, -tau / np.maximum(p0, 1e-9)), 0.0)
        tau_eff = np.where(tau >= 0, q_eff * (1 - p0), -s_sup * p0)
        stage_col = stage if stage is not None else np.array([None] * n, dtype=object)
        self.out.add_frame("truth_effects", pd.DataFrame({
            "rec_id": dec["rec_id"].to_numpy(), "segment": np.array(SEGMENTS)[ctx["seg"]],
            "anxious": ctx["anxious"], "p0": p0, "p1": np.clip(p0 + tau_eff, 0, 1),
            "true_cate": tau_eff, "p_engage": p_eng, "effects": [",".join(t) for t in tags],
            "stage": stage_col,
        }))

        # Ghost pushes: a global-holdout client's would-have push counts towards the weekly push
        # counter, so the fatigue rule thins both arms' decision streams alike and the holdout's
        # would-have decisions stay comparable with the delivered ones. Behaviour (P8) only ever
        # responds to delivered pushes.
        ghost = (dec["holdout_flag"].to_numpy(str) == "global") & np.isin(action, list(PUSH_ACTIONS)) & (mode == "event")
        for i in np.flatnonzero(ghost):
            self.push_days[int(c[i])].append(day)
        u_eng, u_ind, u_int, u_opt, u_cmp = (resp.random(n) for _ in range(5))
        engaged_push: list[int] = []
        held_away = self.pop.total_wealth * self.pop.traits["held_away_share"]
        aum = view.aum
        for i in np.flatnonzero(delivered):
            ci, ji, a = int(c[i]), int(j[i]), action[i]
            rid = dec["rec_id"].iat[i]
            if is_push[i]:
                self.push_days[ci].append(day)
            engaged = u_eng[i] < p_eng[i]
            if is_push[i] and engaged:
                engaged_push.append(i)
            if u_opt[i] < opt_p[i] and not self.opted_out[ci]:
                self.opted_out[ci] = True
                self._client_event(day, ci, "opt_out", None)
            if u_cmp[i] < complaint_p[i]:
                self.queue[day + rnd.randint(1, 20)].append(("event", ci, "complaint"))
            extra = early_p[i] - b.early_redemption_base
            if extra > 0:  # P5: buys into this exposure during the window are often redeemed early
                self.fragile[(ci, ji)] = (day + int(window[i]), float(extra))
            if tau[i] < 0:
                if resp.random() < s_sup[i]:
                    self.suppress[(ci, ji)] = day + int(window[i])
                continue
            induced = (u_ind[i] < q_eff[i]) if rm_act[i] else (engaged and u_ind[i] < q_eff[i] / p_eng[i])
            if not induced:
                continue
            if a == "link_accounts":
                self.queue[day + rnd.randint(1, 10)].append(("link", ci, float(held_away[ci])))
                tag = rid if rnd.random() < b.app_attaches_rec_id else None
                self.queue[day + rnd.randint(5, cfg.world.planted_effects["P6_split_wallet"]["consolidation_window_days"])].append(
                    ("transfer_in", ci, float(held_away[ci] * rnd.uniform(0.2, 0.6)), "consolidation", rid, tag))
                continue
            if rm_act[i]:
                lo, hi = cfg.world.planted_effects["P3_delegators_via_rm"]["rm_booking_lag_days"]
                lag = rnd.randint(int(lo), int(hi)) if a != "hold_for_brief" else rnd.randint(5, 25)
                channel = "rm"
                attach = rnd.random() < b.rm_attaches_rec_id
            else:
                lag = rnd.randint(0, 3)
                channel = "app"
                attach = rnd.random() < b.app_attaches_rec_id
            when = day + max(lag, 1)  # today's queue has already run
            amount = float(aum[ci] * rnd.uniform(0.03, 0.10))
            if need[i] == "maturity" and np.isfinite(lead[i]):
                when = max(when, day + int(lead[i]) + rnd.randint(0, 3))
                if ji == need_exp[i]:
                    amount = max(amount, need_mag[i] * 0.8)
            self.queue[when].append(("buy", ci, ji, amount, channel, rid if attach else None,
                                     "induced", rid, early_p[i]))
        return engaged_push

    # --------------------------------------------------------------- sessions
    def sessions(self, day: int, srnd: random.Random, org: np.random.Generator, engaged_push: list[int],
                 research: list[tuple[int, int]], dec: pd.DataFrame, ev_today: pd.DataFrame,
                 view: ObservableView) -> tuple[pd.DataFrame, list[list[str]]]:
        b = self.cfg.world.behaviour
        seg = self.pop.segment
        rate = np.array([b.session_rate_per_day[s] for s in SEGMENTS])[seg]
        rate = rate * (0.5 + self.pop.traits["digital_affinity"]) * (1 + 1.5 * self.anxious)
        if self.market.stress_days[day]:
            rate = rate * 1.5
        organic = np.flatnonzero(org.random(self.n) < rate)
        items: list[tuple[int, str, str, int, str | None]] = []  # client, kind, trigger, exposure, rec_id
        held_ev = set(ev_today["exposure_idx"].astype(int)) if len(ev_today) else set()
        for c in organic:
            c = int(c)
            w = view.weights[c]
            held = [jj for jj in np.flatnonzero(w > 0.02) if jj in held_ev]
            if held:
                j = int(held[srnd.randrange(len(held))])
            elif srnd.random() < 0.5 and (w > 0.02).any():
                cand = np.flatnonzero(w > 0.02)
                j = int(cand[srnd.randrange(len(cand))])
            else:
                j = int(srnd.choices(range(self.k), weights=self.pop.pi[c])[0])
            items.append((c, "organic", "organic", j, None))
        eidx = {e: i for i, e in enumerate(self.exposure_ids)}
        for i in engaged_push:
            items.append((int(dec["client_id"].iat[i][1:]), "push", "push",
                          eidx[dec["exposure_id"].iat[i]], dec["rec_id"].iat[i]))
        for c, j in research:
            items.append((c, "research", "organic", j, None))
        if not items:
            return pd.DataFrame(), []
        rows, texts_all = [], []
        annotated = b.annotated_share
        for c, kind, trig, j, rid in items:
            sid = self._id("S", 7)
            anx = bool(self.anxious[c])
            stage = sample_stage(srnd, int(seg[c]), kind, anx)
            texts, intents, sents = generate_session(srnd, stage, int(seg[c]), anx, exposure_label(self.exposure_ids[j]))
            hour = 7.5 + 15 * srnd.random()
            cta_p = {"Monitor": (0.02, 0.01), "Learn": (0.05, 0.03), "Explore": (0.2, 0.04),
                     "Consider": (0.5, 0.15), "Act": (0.3, 0.3)}[stage]
            rm_boost = 2.5 if seg[c] == 2 else 1.0
            x = srnd.random()
            cta = "options" if x < cta_p[0] else ("rm_call" if x < cta_p[0] + cta_p[1] * rm_boost else "none")
            channel = "voice" if srnd.random() < 0.25 else "text"
            self.out.add("sessions", (sid, self.client_ids[c], channel, trig, self.ts(day, hour),
                                      len(texts), rid, cta))
            self.out.add("truth_sessions", (sid, stage, anx))
            lab = srnd.random() < annotated
            for t, (txt, it, se) in enumerate(zip(texts, intents, sents, strict=True), start=1):
                self.out.add("utterances", (sid, t, txt))
                self.out.add("truth_utterances", (sid, t, it, se))
                if lab:
                    it_l, se_l = it, se
                    if srnd.random() < b.annotator_noise:
                        it_l = srnd.choice(list(TEMPLATE_INTENTS))
                    self.out.add("utterance_labels", (sid, t, it_l, se_l))
            if lab:
                self.out.add("session_labels", (sid, stage))
            topic = extract_exposure(texts, self.exposure_ids)
            rows.append({"session_id": sid, "client_idx": c, "stage": stage, "hour": hour,
                         "topic_exposure": topic, "triggered_by": trig, "client_id": self.client_ids[c],
                         "channel": channel, "start": self.ts(day, hour), "n_turns": len(texts), "cta": cta})
            texts_all.append(texts)
        return pd.DataFrame(rows), texts_all

    # ------------------------------------------------------------ RM discretion
    def rm_discretion(self, day: int, view: ObservableView, resp: np.random.Generator, rnd: random.Random,
                      avail: dict[int, np.ndarray], builder: RecordBuilder) -> None:
        eff = self.cfg.world.planted_effects["P10_confounded_history"]
        if not eff.get("rm_targets_top_wealth_decile", False):
            return
        top = np.flatnonzero(view.aum >= np.quantile(view.aum, 0.9))
        called = top[resp.random(len(top)) < float(eff["extra_contact_prob"])]
        if len(called) == 0:
            return
        from wow_nba.decision.engine import idea_scores

        s = idea_scores(view)
        j = s[called].argmax(axis=1)
        chosen = pd.DataFrame({
            "client_idx": called, "need": "allocation_drift", "need_exposure": -1, "magnitude": 0.0,
            "lead_days": np.nan, "hv_delta": 0, "lead_prob": 1.0, "action": "rm_handoff",
            "exposure_idx": j, "propensity": np.nan, "explored": False, "holdout_flag": "none",
            "delivered": True, "session_id": None, "scores": "{}", "cand": 0,
        })
        from wow_nba.mapping.products import ProductMapper

        rule_rows = pd.DataFrame({k: [True] for k in
                                  ("suitability", "consent", "opt_out", "concentration", "cooling_off", "fatigue")})
        old_policy = builder.policy
        builder.policy = "rm_discretion"
        dec = builder.build(chosen, view, "rm", ProductMapper(view, builder.wrappers), rule_rows, set(), hour=14.0)
        builder.policy = old_policy
        dec["logging_propensity"] = np.nan
        self.respond(day, dec, view, resp, rnd, avail, stage=None)

    # -------------------------------------------------------------- utilities
    def _client_events_today(self, day: int) -> pd.DataFrame:
        rows = self._ce_today if getattr(self, "_today", -1) == day else []
        return pd.DataFrame(rows, columns=["client_idx", "type", "amount_sgd"])

    def _recent(self, table: str, days: int) -> pd.DataFrame:
        """Observable rows from this run's buffers (policies use it for weekly features)."""
        cols = {"transactions": TXN_COLS, "sessions": SESS_COLS, "client_events": CE_COLS,
                "utterances": ["session_id", "turn", "text"]}
        if table == "decisions":
            return self.out.frame("decisions")
        return self.out.frame(table, cols.get(table))

    def snapshot(self, day: int) -> None:
        idx, c, p, u, _ = self.book.arrays()
        df = pd.DataFrame({"c": c, "p": p, "units": u})
        df = df.groupby(["c", "p"], as_index=False)["units"].sum()
        cash = pd.DataFrame({"c": np.arange(self.n), "p": self.shelf.savings_sgd, "units": self.cash})
        df = pd.concat([df, cash[cash["units"] > 0]], ignore_index=True)
        price = self.prices[day, df["p"].to_numpy()]
        price = np.where(df["p"].to_numpy() == self.shelf.savings_sgd, 1.0, price)
        self.out.add_frame("holdings", pd.DataFrame({
            "client_id": self.client_ids[df["c"].to_numpy()], "product_id": self.product_ids[df["p"].to_numpy()],
            "date": self.start + pd.Timedelta(days=day), "units": df["units"].to_numpy(),
            "value_sgd": df["units"].to_numpy() * price,
        }))

    # ---------------------------------------------------------------- running
    def run(self, policy, days: range, prefix: str, progress=None) -> None:  # noqa: ANN001
        self.prefix = prefix
        builder = RecordBuilder(self.cfg, prefix, policy.name, self.shelf.wrappers)
        for d in days:
            if d % 7 == 0:
                policy.refresh(self.observe(d, self.market.events.iloc[0:0], self._client_events_today(d), self._recent))
            self.step(d, policy, builder)
            if progress and d % 28 == 0:
                progress(d)

    def write(self, run: str, include_static: bool) -> dict[str, int]:
        """Validate every table against its contract and write it (truth to data/truth/)."""
        o = self.out
        tables: dict[str, pd.DataFrame] = {}
        if include_static:
            tables["clients"] = self.pop.clients
            tables["exposures"] = self._exposures_df()
            tables["products"] = self.shelf.products
            tables["product_exposures"] = self.shelf.product_exposures
            mk = self.market
            tables["house_views"] = mk.house_views
            tables["market_events"] = mk.events.drop(columns=["day", "exposure_idx"]) if len(mk.events) else mk.events
            tables["truth_clients"] = self.pop.truth
        tables["transactions"] = o.frame("transactions", TXN_COLS)
        tables["truth_trades"] = o.frame("truth_trades", TT_COLS)
        ce = o.frame("client_events", CE_COLS)
        tables["client_events"] = ce.sort_values(["ts", "event_id"], kind="stable").reset_index(drop=True)
        tables["holdings"] = o.frame("holdings")
        tables["sessions"] = o.frame("sessions", SESS_COLS)
        tables["utterances"] = o.frame("utterances", ["session_id", "turn", "text"])
        tables["utterance_labels"] = o.frame("utterance_labels", ["session_id", "turn", "intent", "sentiment"])
        tables["session_labels"] = o.frame("session_labels", ["session_id", "stage"])
        tables["decisions"] = o.frame("decisions")
        tables["truth_sessions"] = o.frame("truth_sessions", ["session_id", "stage", "anxious"])
        tables["truth_utterances"] = o.frame("truth_utterances", ["session_id", "turn", "intent", "sentiment"])
        tables["truth_effects"] = o.frame("truth_effects")
        counts = {}
        for name, df in tables.items():
            contracts.write(name, df, run=run)
            counts[name] = len(df)
        return counts

    def save_state(self, run: str = "history") -> None:
        out, self.out = self.out, Outputs()
        path = contracts.data_dir() / "truth" / run / "world_state.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as fh:
            pickle.dump(self, fh, protocol=pickle.HIGHEST_PROTOCOL)
        self.out = out

    @staticmethod
    def load_state(run: str = "history") -> World:
        path = contracts.data_dir() / "truth" / run / "world_state.pkl"
        with path.open("rb") as fh:
            return pickle.load(fh)


TEMPLATE_INTENTS = ("check_portfolio", "market_news", "why_move", "house_view", "explore_ideas",
                    "compare_options", "request_rm", "place_trade")


def softmax_rows(x: np.ndarray) -> np.ndarray:
    return softmax(x, axis=1)
