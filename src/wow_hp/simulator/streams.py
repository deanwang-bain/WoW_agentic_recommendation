"""Named random streams and the calendar. All timestamps are nanosecond, whatever pandas defaults to.

Each part of the world draws from its own stream, derived from the one seed in world.yaml and the stream's
name. Adding a stream, or changing how many draws one part makes, never shifts the draws of another part,
so later milestones can extend the world without changing what earlier ones generated.
"""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

from wow_hp.config import Config


class Streams:
    def __init__(self, seed: int) -> None:
        self.seed = seed

    def __call__(self, name: str) -> np.random.Generator:
        return np.random.default_rng(np.random.SeedSequence([self.seed, zlib.crc32(name.encode())]))


def month_ends(cfg: Config) -> pd.DatetimeIndex:
    """Month ends of the history: the dates of every monthly snapshot."""
    cal = cfg.world.calendar
    return pd.date_range(pd.Timestamp(cal.start), periods=12 * cal.history_years, freq="ME").as_unit("ns")


def history_start(cfg: Config) -> pd.Timestamp:
    return pd.Timestamp(cfg.world.calendar.start).as_unit("ns")


def history_end(cfg: Config) -> pd.Timestamp:
    return month_ends(cfg)[-1]


def is_score(means: dict[str, tuple[float, float]]) -> bool:
    """Traits whose segment means are all within [0, 1] are scores or shares; the rest are rates (>= 0)."""
    return all(0 <= m <= 1 for m, _ in means.values())
