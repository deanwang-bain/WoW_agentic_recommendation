"""Step 6, rule-based: when a push may go out (policies.yaml: pushes).

- at most `max_per_week` pushes a week (weeks run Monday to Sunday), counting what was already delivered;
- never to a customer who opted out of pushes;
- never in quiet hours: a push due then waits until they end.
Cooling-off, opt-outs and consent are in `guardrails.py`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wow_hp.config import Config


def _minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def in_quiet_hours(cfg: Config, ts: pd.Series | np.ndarray) -> np.ndarray:
    start, end = (_minutes(x) for x in cfg.policies.pushes.quiet_hours)
    t = pd.to_datetime(pd.Series(ts))
    m = (t.dt.hour * 60 + t.dt.minute).to_numpy()
    return (m >= start) | (m < end) if start > end else (m >= start) & (m < end)


def after_quiet_hours(cfg: Config, ts: pd.Series | np.ndarray) -> np.ndarray:
    """Each time, moved to the end of quiet hours when it falls inside them."""
    t = pd.to_datetime(pd.Series(ts)).reset_index(drop=True)
    start, end = (_minutes(x) for x in cfg.policies.pushes.quiet_hours)
    quiet = in_quiet_hours(cfg, t)
    m = (t.dt.hour * 60 + t.dt.minute).to_numpy()
    day = t.dt.normalize()
    next_day = (m >= start) & (start > end)  # late evening: the end is tomorrow morning
    end_ts = day + pd.to_timedelta(end, unit="m") + pd.to_timedelta(next_day.astype(int), unit="D")
    return np.where(quiet, end_ts, t).astype("datetime64[ns]")


def under_weekly_limit(cfg: Config, pushes_this_week: np.ndarray) -> np.ndarray:
    return np.asarray(pushes_this_week) < cfg.policies.pushes.max_per_week

