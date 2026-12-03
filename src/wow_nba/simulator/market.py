"""Market path: daily exposure returns, market events, house views, stress episodes.

The market is exogenous: it is generated once for history plus the forward period, so every
policy in the forward simulation faces exactly the same market.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from wow_nba.config import Config

STANCES = np.array(["UW", "N", "OW"])
DURATION_YEARS = {"short": 2.0, "mid": 5.0, "long": 10.0}


@dataclass
class MarketPath:
    returns: np.ndarray  # n_days x n_exposures
    stance: np.ndarray  # n_days x n_exposures in {-1, 0, 1}
    conviction: np.ndarray  # n_days x n_exposures in {1, 2, 3}
    events: pd.DataFrame  # market_events contract + day, exposure_idx
    house_views: pd.DataFrame  # house_views contract (change log)
    stress_days: np.ndarray  # bool per day


def make_market(cfg: Config, rng: np.random.Generator, n_days: int, history_days: int) -> MarketPath:
    exps = cfg.exposures.exposures
    k = len(exps)
    m = cfg.world.market
    start = pd.Timestamp(cfg.world.calendar.start)
    vol = np.array([m.daily_vol_by_risk[e.risk] for e in exps])

    # Stress episodes: two in history, one in the forward period (drive anxiety, P5).
    stress = np.zeros(n_days, dtype=bool)
    starts = []
    if history_days > 60:
        starts += list(rng.choice(np.arange(30, history_days - 20), size=2, replace=False))
    if n_days - history_days > 30:
        starts.append(int(rng.integers(history_days + 14, n_days - 14)))
    for s in starts:
        stress[s : s + 8] = True

    g = rng.normal(0.0003, 0.008, n_days) - 0.008 * stress  # global equity factor
    dy = rng.normal(0.0, 0.0005, n_days)  # daily yield change
    eps = rng.normal(0.0, 1.0, (n_days, k))
    r = np.zeros((n_days, k))
    for j, e in enumerate(exps):
        if e.asset_class == "cash":
            continue
        if e.asset_class == "fx":
            r[:, j] = 0.004 * eps[:, j]
        elif e.asset_class == "bond":
            d = DURATION_YEARS.get(e.duration or "mid", 5.0)
            credit = {"hy": 0.25, "mixed": 0.15, "ig": 0.05}.get(e.credit or "", 0.0)
            r[:, j] = -d * dy + credit * g + 0.3 * vol[j] * eps[:, j]
        elif e.asset_class == "equity":
            r[:, j] = (vol[j] / 0.008) * 0.75 * g + vol[j] * 0.66 * eps[:, j]
        elif e.asset_class == "commodity":
            beta = 0.3 if e.id == "cmdty_energy" else -0.1
            r[:, j] = beta * g + vol[j] * eps[:, j]
        elif e.asset_class == "multi":
            r[:, j] = 0.5 * 0.75 * g - 2.5 * dy + 0.3 * vol[j] * eps[:, j]
        else:  # alternatives: smooth
            r[:, j] = 0.1 * g + 0.4 * vol[j] * eps[:, j]

    non_cash = [j for j, e in enumerate(exps) if e.asset_class != "cash"]
    bonds = [j for j, e in enumerate(exps) if e.asset_class == "bond"]
    stance = np.zeros((n_days, k), dtype=int)
    conviction = np.zeros((n_days, k), dtype=int)
    p_init = [m.house_view_initial[s] for s in ("UW", "N", "OW")]
    stance[0] = rng.choice([-1, 0, 1], size=k, p=p_init)
    stance[0, [j for j, e in enumerate(exps) if e.asset_class == "cash"]] = 0
    conviction[0] = rng.integers(1, 4, k)
    hv_rows = [
        {"exposure_id": exps[j].id, "date": start, "stance": STANCES[stance[0, j] + 1],
         "conviction": int(conviction[0, j])}
        for j in range(k)
    ]
    ev: list[dict] = []
    epw = m.events_per_week
    n_ev = 0
    for d in range(n_days):
        if d > 0:
            stance[d] = stance[d - 1]
            conviction[d] = conviction[d - 1]
        ts = start + pd.Timedelta(days=d, hours=7)
        for _ in range(rng.poisson(epw.get("price_move", 0) / 7)):
            j = int(rng.choice(non_cash))
            mag = float(rng.normal(0, m.price_move_sd)) * vol[j] / 0.01
            r[d, j] += mag
            n_ev += 1
            ev.append({"event_id": f"E{n_ev:06d}", "type": "price_move", "exposure_id": exps[j].id,
                       "magnitude": mag, "ts": ts, "day": d, "exposure_idx": j})
        for _ in range(rng.poisson(epw.get("rate_move", 0) / 7)):
            shock = float(rng.choice([-1, 1]) * rng.uniform(0.0015, 0.004))
            n_ev += 1
            for j in bonds:
                impact = -DURATION_YEARS.get(exps[j].duration or "mid", 5.0) * shock
                r[d, j] += impact
                ev.append({"event_id": f"E{n_ev:06d}", "type": "rate_move", "exposure_id": exps[j].id,
                           "magnitude": impact, "ts": ts, "day": d, "exposure_idx": j})
        for _ in range(rng.poisson(epw.get("house_view_change", 0) / 7)):
            if d == 0:
                continue
            j = int(rng.choice(non_cash))
            step = int(rng.choice([-1, 1]))
            new = int(np.clip(stance[d, j] + step, -1, 1))
            if new == stance[d, j]:
                new = stance[d, j] - step
            delta = new - stance[d, j]
            stance[d:, j] = new
            conviction[d:, j] = int(rng.integers(1, 4))
            n_ev += 1
            ev.append({"event_id": f"E{n_ev:06d}", "type": "house_view_change",
                       "exposure_id": exps[j].id, "magnitude": float(delta), "ts": ts, "day": d,
                       "exposure_idx": j})
            hv_rows.append({"exposure_id": exps[j].id, "date": start + pd.Timedelta(days=d),
                            "stance": STANCES[new + 1], "conviction": int(conviction[d, j])})
        for _ in range(rng.poisson(epw.get("news", 0) / 7)):
            j = int(rng.choice(non_cash))
            mag = float(rng.normal(0, 0.003))
            r[d, j] += mag
            n_ev += 1
            ev.append({"event_id": f"E{n_ev:06d}", "type": "news", "exposure_id": exps[j].id,
                       "magnitude": mag, "ts": ts, "day": d, "exposure_idx": j})

    events = pd.DataFrame(ev)
    hv = pd.DataFrame(hv_rows).drop_duplicates(["exposure_id", "date"], keep="last")
    return MarketPath(np.clip(r, -0.25, 0.25), stance, conviction, events,
                      hv.reset_index(drop=True), stress)


def product_prices(returns: np.ndarray, lookthrough: np.ndarray, wrappers: np.ndarray,
                   cash_like: np.ndarray, damp: np.ndarray) -> np.ndarray:
    """Daily price per product from look-through exposure returns (n_days x n_products)."""
    pr = returns @ lookthrough.T  # n_days x n_products
    pr = pr * damp[None, :]
    pr[:, cash_like] = 0.0
    return np.cumprod(1.0 + pr, axis=0)
