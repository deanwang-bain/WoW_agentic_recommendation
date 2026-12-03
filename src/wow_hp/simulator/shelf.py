"""The product shelf: L1 asset classes, L2 products and L3 SKUs, plus weekly structured note launches.

The standing shelf comes straight from products.yaml. Notes launch every week (world.yaml: shelf) as new
L3 SKUs under the structured L2 products, so the L3 table grows over the history the way a real shelf does.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from wow_hp.config import Config
from wow_hp.simulator.streams import Streams, history_end, history_start


@dataclass
class Shelf:
    l1: pd.DataFrame
    l2: pd.DataFrame
    l3: pd.DataFrame

    def l3_attr(self, column: str) -> dict[str, object]:
        return dict(zip(self.l3["l3"], self.l3[column], strict=True))

    def notes(self, l2: str) -> pd.DataFrame:
        """Launched notes of one L2, in launch order."""
        n = self.l3[(self.l3["l2"] == l2) & self.l3["launch_date"].notna()]
        return n.sort_values(["launch_date", "l3"])


def build_shelf(cfg: Config, streams: Streams) -> Shelf:
    pr, shelf = cfg.products, cfg.world.shelf
    rng = streams("shelf")
    l1 = pd.DataFrame({"l1": [x.id for x in pr.l1], "name": [x.name for x in pr.l1]})
    l2 = pd.DataFrame([
        {"l2": x.id, "l1": x.l1, "name": x.name, "risk": x.risk, "complex": x.complex,
         "house_view": x.house_view, "type": x.type, "adds_to": x.adds_to} for x in pr.l2
    ])
    standing = pd.DataFrame([
        {"l3": x.id, "l2": x.l2, "name": x.name, "type": pr.l3_type(x), "house_preferred": x.house_preferred,
         "min_ticket": float(x.min_ticket), "launch_date": pd.NaT, "tenor_months": pd.NA} for x in pr.l3
    ])

    weeks = pd.date_range(history_start(cfg), history_end(cfg), freq="W-MON")
    per_week = shelf.structured_note_launches_per_week
    mix_ids, mix_p = list(shelf.note_l2_mix), list(shelf.note_l2_mix.values())
    n = len(weeks) * per_week
    note_l2 = rng.choice(mix_ids, size=n, p=mix_p)
    lo, hi = shelf.note_tenor_months
    tenor = rng.integers(lo, hi + 1, size=n)
    launch = np.repeat(weeks.values, per_week)
    slot = np.tile(np.arange(1, per_week + 1), len(weeks))
    min_ticket = standing.groupby("l2")["min_ticket"].min()
    l2_name = dict(zip(l2["l2"], l2["name"], strict=True))
    launches = pd.DataFrame({
        "l3": [f"note_{pd.Timestamp(d):%Y%m%d}_{k}" for d, k in zip(launch, slot, strict=True)],
        "l2": note_l2,
        "name": [f"{l2_name[t]}, {m} months (launched {pd.Timestamp(d):%d %b %Y})"
                 for t, m, d in zip(note_l2, tenor, launch, strict=True)],
        "type": "structured",
        "house_preferred": False,
        "min_ticket": min_ticket.reindex(note_l2).to_numpy(),
        "launch_date": pd.to_datetime(launch),
        "tenor_months": tenor,
    })
    l3 = pd.concat([standing, launches], ignore_index=True)
    l3["tenor_months"] = l3["tenor_months"].astype("Int64")
    return Shelf(l1=l1, l2=l2, l3=l3)
