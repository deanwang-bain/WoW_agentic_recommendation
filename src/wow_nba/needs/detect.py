"""Deterministic need detection. Needs are facts computed from holdings, events and the calendar,
not predictions: drift, concentration, idle cash, maturities, event exposure, house-view changes on
holdings, goal milestones and (estimated) held-away wealth.

Output: one row per (client, need, exposure) opportunity, filtered by cooldowns so the same need is
not raised again within `pushes.need_cooldown_days`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wow_nba.config import Config
from wow_nba.features.state import ObservableView

OPP_COLUMNS = ["client_idx", "need", "need_exposure", "magnitude", "lead_days", "key", "hv_delta"]
NEED_PRIORITY = {  # used by P0 to rank opportunities against the push budget
    "maturity": 3.0, "house_view_change_on_holding": 2.5, "event_exposure": 2.0, "idle_cash": 1.5,
    "allocation_drift": 1.2, "concentration": 1.0, "goal_gap": 1.0, "held_away_gap": 0.8,
}


def asset_class_weights(view: ObservableView, classes: list[str]) -> np.ndarray:
    ec = view.exposure_class
    return np.stack([view.weights[:, ec == c].sum(axis=1) for c in classes], axis=1)


def drift(view: ObservableView, cfg: Config) -> np.ndarray:
    """Half the L1 distance between asset-class weights and the model portfolio for the profile."""
    mp = cfg.policies.model_portfolios
    classes = sorted({c for p in mp.values() for c in p} | set(view.exposure_class))
    target = np.array([[mp[int(r)].get(c, 0.0) for c in classes] for r in range(1, 6)])
    w = asset_class_weights(view, classes)
    t = target[view.risk_profile - 1]
    return 0.5 * np.abs(w - t).sum(axis=1)


def underweight_class(view: ObservableView, cfg: Config) -> np.ndarray:
    """Asset class furthest below target, per client (used to pick drift ideas)."""
    mp = cfg.policies.model_portfolios
    classes = sorted({c for p in mp.values() for c in p} | set(view.exposure_class))
    target = np.array([[mp[int(r)].get(c, 0.0) for c in classes] for r in range(1, 6)])
    gap = target[view.risk_profile - 1] - asset_class_weights(view, classes)
    return np.array(classes)[gap.argmax(axis=1)]


def _rows(client_idx: np.ndarray, need: str, exposure: np.ndarray | int, magnitude: np.ndarray,
          lead: np.ndarray | float = np.nan, key: np.ndarray | str = "", hv_delta: np.ndarray | int = 0) -> pd.DataFrame:
    n = len(client_idx)
    return pd.DataFrame({
        "client_idx": client_idx.astype(int),
        "need": need,
        "need_exposure": np.broadcast_to(exposure, n).astype(int),
        "magnitude": np.broadcast_to(magnitude, n).astype(float),
        "lead_days": np.broadcast_to(lead, n).astype(float),
        "key": np.broadcast_to(key, n).astype(str),
        "hv_delta": np.broadcast_to(hv_delta, n).astype(int),
    })


class NeedDetector:
    """Stateful only for cooldowns (what was raised when), which is observable decision history."""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg
        self.last_raised: dict[tuple[int, str, int], int] = {}
        self.last_event: dict[int, int] = {}

    def detect(
        self, view: ObservableView, materiality: np.ndarray, held_away_band: np.ndarray | None = None
    ) -> pd.DataFrame:
        cfg = self.cfg
        r = cfg.policies.rules
        parts: list[pd.DataFrame] = []
        active = ~view.opted_out

        # Event exposure: a market move whose impact on this portfolio is material.
        ev = view.market_events_today
        ev = ev[ev["type"].isin(["price_move", "rate_move"])] if len(ev) else ev
        if len(ev):
            impact = np.zeros(view.n)
            which = np.full(view.n, -1)
            for j, mag in ev[["exposure_idx", "magnitude"]].itertuples(index=False):
                imp = view.weights[:, int(j)] * abs(float(mag))
                better = imp > impact
                impact = np.where(better, imp, impact)
                which = np.where(better, int(j), which)
            hit = np.flatnonzero((impact >= materiality) & active)
            hit = np.array([c for c in hit if view.day - self.last_event.get(int(c), -999)
                            >= cfg.pushes.event_cooldown_days], dtype=int)
            for c in hit:
                self.last_event[int(c)] = view.day
            parts.append(_rows(hit, "event_exposure", which[hit], impact[hit], key="ev"))

        # House-view change on an exposure the client holds.
        for j, delta in view.hv_changes_today[["exposure_idx", "delta"]].itertuples(index=False):
            hold = np.flatnonzero((view.weights[:, int(j)] >= 0.02) & active)
            parts.append(_rows(hold, "house_view_change_on_holding", int(j),
                               view.weights[hold, int(j)], key="hv", hv_delta=int(delta)))

        # Maturities within 45 days (known at booking, so this is not look-ahead).
        um = view.upcoming_maturities
        if len(um):
            lead = (um["mat_day"] - view.day).to_numpy(float)
            ok = (lead >= 0) & (lead <= 45) & active[um["client_idx"].to_numpy(int)]
            u = um[ok]
            parts.append(_rows(u["client_idx"].to_numpy(int), "maturity", u["exposure_idx"].to_numpy(int),
                               u["amount"].to_numpy(float), lead[ok], u["key"].to_numpy(str)))

        # Idle cash: reviewed weekly, and the day after an inflow lands.
        cash_share = np.divide(view.cash_sgd, view.aum, out=np.zeros(view.n), where=view.aum > 0)
        review = np.full(view.n, view.is_week_start)
        ce = view.client_events_today
        if len(ce):
            review[ce.loc[ce["type"] == "inflow", "client_idx"].to_numpy(int)] = True
        idle = np.flatnonzero((cash_share > r.idle_cash_share) & (view.cash_sgd >= 10_000) & active & review)
        parts.append(_rows(idle, "idle_cash", -1, cash_share[idle], key="cash"))

        # Allocation drift, reviewed at quarter start.
        if view.is_quarter_start:
            d = drift(view, cfg)
            dr = np.flatnonzero((d > r.drift_threshold) & active)
            parts.append(_rows(dr, "allocation_drift", -1, d[dr], key="drift"))

        # Concentration, reviewed weekly.
        if view.is_week_start:
            non_cash = view.exposure_class != "cash"
            w = np.where(non_cash[None, :], view.weights, 0.0)
            j = w.argmax(axis=1)
            mx = w.max(axis=1)
            cc = np.flatnonzero((mx > r.concentration_limit) & active)
            parts.append(_rows(cc, "concentration", j[cc], mx[cc], key="conc"))

        # Held-away gap, reviewed monthly, on an estimated band (rule or model supplied).
        if view.is_month_start and held_away_band is not None:
            consent = view.clients["consent_data_sharing"].to_numpy(bool)
            ha = np.flatnonzero((held_away_band >= r.held_away_band_for_link) & ~view.linked
                                & active & (consent | (not r.link_accounts_requires_consent)))
            parts.append(_rows(ha, "held_away_gap", -1, held_away_band[ha].astype(float), key="ha"))

        # Goal milestones.
        ce = view.client_events_today
        if len(ce):
            g = ce[ce["type"] == "goal_milestone"]["client_idx"].to_numpy(int)
            g = g[active[g]]
            parts.append(_rows(g, "goal_gap", -1, np.ones(len(g)), key="goal"))

        parts = [p for p in parts if len(p)]
        if not parts:
            return pd.DataFrame(columns=OPP_COLUMNS)
        opps = pd.concat(parts, ignore_index=True)
        return self._cooldown(opps, view.day)

    def _cooldown(self, opps: pd.DataFrame, day: int) -> pd.DataFrame:
        """Drop needs raised recently for the same client and exposure. Maturities are keyed per
        lot and re-evaluated daily by the policy (timing is a decision), so they are exempt."""
        cd = self.cfg.pushes.need_cooldown_days
        keep = np.ones(len(opps), dtype=bool)
        for i, (c, need, e) in enumerate(opps[["client_idx", "need", "need_exposure"]].itertuples(index=False)):
            if need in ("maturity", "event_exposure"):
                continue
            k = (int(c), need, int(e))
            if day - self.last_raised.get(k, -10_000) < cd:
                keep[i] = False
        return opps[keep].reset_index(drop=True)

    def mark_raised(self, opps: pd.DataFrame, day: int) -> None:
        for c, need, e in opps[["client_idx", "need", "need_exposure"]].itertuples(index=False):
            self.last_raised[(int(c), need, int(e))] = day


def heuristic_held_away_band(view: ObservableView) -> np.ndarray:
    """Rule-based held-away estimate (what WoW could do today): declared wealth vs AUM here.

    Bands 0-4 for held-away share 0-20%, 20-40%, ... Used by P0; P2 replaces it with the
    share-of-wallet model.
    """
    mid = np.array([120_000, 350_000, 750_000, 2_000_000, 5_000_000], dtype=float)
    declared = mid[view.clients["declared_wealth_band"].to_numpy(int)]
    share = np.clip(1 - view.aum / declared, 0, 0.99)
    return np.minimum(4, (share / 0.2).astype(int))
