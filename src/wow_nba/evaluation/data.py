"""Loading observable tables and measuring outcomes for a run (history or a forward policy)."""

from __future__ import annotations

import pandas as pd

from wow_nba import contracts
from wow_nba.config import Config
from wow_nba.evaluation.hit_ladder import compute_outcomes

STATIC = ["clients", "exposures", "products", "product_exposures", "house_views", "market_events"]
DYNAMIC = ["decisions", "transactions", "sessions", "utterances", "client_events", "holdings",
           "utterance_labels", "session_labels"]


def load_static() -> dict[str, pd.DataFrame]:
    return {t: contracts.read(t, "history") for t in STATIC}


def load_run(run: str = "history", tables: list[str] | None = None) -> dict[str, pd.DataFrame]:
    out = {}
    for t in tables or DYNAMIC:
        if contracts.exists(t, run):
            out[t] = contracts.read(t, run)
    return out


def measure(cfg: Config, run: str = "history") -> pd.DataFrame:
    """Compute the hit ladder for every decision in `run` and write the `outcomes` table."""
    st = load_static()
    d = load_run(run, ["decisions", "transactions", "sessions", "client_events"])
    out = compute_outcomes(
        cfg, d["decisions"], d["transactions"], d["sessions"], d["client_events"], st["products"],
        st["product_exposures"], list(st["exposures"]["exposure_id"]),
    )
    contracts.write("outcomes", out, run=run)
    return out


def data_end(run: str = "history") -> pd.Timestamp:
    tx = contracts.read("transactions", run, columns=["ts"])
    return tx["ts"].max()
