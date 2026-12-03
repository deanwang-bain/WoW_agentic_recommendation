"""One seeded market path: a monthly return per L1 asset class, shared by every customer.

The path also sets when equity drawdowns happen, which E8 (anxiety after a drawdown) uses from M2.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from wow_hp.config import Config
from wow_hp.simulator.streams import Streams, month_ends


def market_path(cfg: Config, streams: Streams) -> pd.DataFrame:
    """Monthly returns, months x L1, indexed by month end."""
    rng = streams("market")
    idx = month_ends(cfg)
    out = {}
    for l1, (mean, sd) in cfg.world.market.monthly_return.items():
        out[l1] = rng.normal(mean, sd, len(idx)) if sd > 0 else np.full(len(idx), mean)
    return pd.DataFrame(out, index=idx)


def drawdown(returns: pd.Series) -> pd.Series:
    """Fall from the running peak of the cumulative index, as a positive share (0.12 = 12% below peak)."""
    level = (1 + returns).cumprod()
    return 1 - level / level.cummax().clip(lower=1)
