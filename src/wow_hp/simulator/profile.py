"""profile_features: 90-day behaviour at each month end, as the bank would compute it.

- self_direction_share: share of the customer's own trades and bookings made in the app (smoothed towards
  even when there are few);
- trades_per_month, rm_contacts_month: counts over the last three months, per month;
- app_sessions_week: sessions over the last 90 days, per week;
- family_spend_share: the trait with month-to-month noise;
- held_away_share: visible with data-sharing consent only, with measurement noise (the same values the
  logged policy saw);
- new_dependant, foreign_tuition_payments: the E5 signals over the last 12 months.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wow_hp.config import Config
from wow_hp.simulator.history import History
from wow_hp.simulator.stages import Activity
from wow_hp.simulator.streams import Streams, month_ends

WINDOW_DAYS = 90
WINDOW_MONTHS = 3


def _monthly_counts(cust: np.ndarray, ts: np.ndarray, n: int, ends: pd.DatetimeIndex) -> np.ndarray:
    stops = (ends + pd.Timedelta(days=1)).to_numpy()  # each month runs to the end of its last day
    month = np.searchsorted(stops, np.asarray(ts, dtype="datetime64[ns]"), side="right")
    keep = month < len(ends)
    out = np.zeros((n, len(ends)))
    np.add.at(out, (cust[keep], month[keep]), 1)
    return out


def _trailing(x: np.ndarray, k: int) -> np.ndarray:
    c = np.cumsum(x, axis=1)
    out = c.copy()
    out[:, k:] = c[:, k:] - c[:, :-k]
    return out


def profile_features(cfg: Config, streams: Streams, people: pd.DataFrame, history: History,
                     act: Activity) -> pd.DataFrame:
    n = len(people)
    ends = month_ends(cfg)
    rng = streams("profile")
    t = history.transactions
    own = t["side"].isin(["buy", "sell"]).to_numpy() & (t["channel"] != "auto").to_numpy()
    cust_t, ts_t = t["cust"].to_numpy()[own], t["ts"].to_numpy()[own]
    app_t = (t["channel"] == "app").to_numpy()[own]
    trades = _trailing(_monthly_counts(cust_t, ts_t, n, ends), WINDOW_MONTHS)
    in_app = _trailing(_monthly_counts(cust_t[app_t], ts_t[app_t], n, ends), WINDOW_MONTHS)
    contacts = _trailing(_monthly_counts(act.contacts["cust"].to_numpy(), act.contacts["ts"].to_numpy(), n, ends),
                         WINDOW_MONTHS)

    day_cum = np.cumsum(act.sessions, axis=1, dtype=np.int64)
    end_day = act.day(ends.to_numpy())
    lo = np.maximum(end_day - WINDOW_DAYS, -1)
    sess = day_cum[:, end_day] - np.where(lo >= 0, day_cum[:, np.maximum(lo, 0)], 0)
    covered = np.minimum(end_day + 1, WINDOW_DAYS)

    fam = np.clip(people["family_spend_share"].to_numpy()[:, None]
                  + rng.normal(0, cfg.world.profile_noise.family_spend_sd, (n, len(ends))), 0, 1)
    consent = people["consent_data_sharing"].to_numpy(dtype=bool)
    seen = np.where(consent[:, None], np.clip(history.held_share + history.seen_noise, 0, 1), np.nan)
    nd = people["new_dependant_date"].to_numpy(dtype="datetime64[ns]")
    e = ends.to_numpy()
    new_dep = ~np.isnat(nd)[:, None] & (nd[:, None] <= e[None, :]) & (nd[:, None] > e[None, :] - np.timedelta64(365, "D"))
    months = np.minimum(np.arange(1, len(ends) + 1), WINDOW_MONTHS)

    return pd.DataFrame({
        "customer_id": np.repeat(people["customer_id"].to_numpy(), len(ends)),
        "as_of": np.tile(e, n),
        "self_direction_share": ((in_app + 0.5) / (trades + 1)).ravel(),
        "trades_per_month": (trades / months[None, :]).ravel(),
        "app_sessions_week": (sess / (covered / 7)[None, :]).ravel(),
        "rm_contacts_month": (contacts / months[None, :]).ravel(),
        "family_spend_share": fam.ravel(),
        "held_away_share": seen.ravel(),
        "new_dependant": new_dep.ravel(),
        "foreign_tuition_payments": np.repeat(people["foreign_tuition_payments"].to_numpy(dtype=bool), len(ends)),
    })
