"""`wow make-world`: build the synthetic world from configs/ and write every table through its contract.

Everything comes from one seed, so the same configs always give the same tables. Observable tables go
through `contracts.write`; truth tables go through `contracts.truth.write_truth`, which only this package
may call.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from wow_hp import contracts
from wow_hp.config import Config
from wow_hp.contracts.truth import write_truth
from wow_hp.simulator.customers import build_customers
from wow_hp.simulator.market import market_path
from wow_hp.simulator.portfolio import History, simulate_portfolios
from wow_hp.simulator.shelf import Shelf, build_shelf
from wow_hp.simulator.streams import Streams, history_start

CUSTOMER_COLUMNS = ["customer_id", "tier", "birth_year", "dependants", "risk_profile", "cka_passed",
                    "consent_data_sharing", "rm_id", "customer_since", "fact_find_date"]


@dataclass
class World:
    cfg: Config
    shelf: Shelf
    people: pd.DataFrame  # observable and latent columns; only contract columns are written
    intensity: pd.DataFrame  # customers x concerns, true intensity
    goals: pd.DataFrame  # true goals, long
    history: History


def build_world(cfg: Config) -> World:
    streams = Streams(cfg.world.seed)
    shelf = build_shelf(cfg, streams)
    people, intensity, goals = build_customers(cfg, streams)
    returns = market_path(cfg, streams)
    history = simulate_portfolios(cfg, streams, people, intensity, shelf, returns)
    return World(cfg=cfg, shelf=shelf, people=people, intensity=intensity, goals=goals, history=history)


def write_world(world: World, log: Callable[[str], None] = print) -> dict[str, Path]:
    cfg = world.cfg
    out: dict[str, Path] = {}

    def put(name: str, df: pd.DataFrame) -> None:
        out[name] = contracts.write(name, df, cfg=cfg)
        log(f"  {name}: {len(df):,} rows")

    def put_truth(name: str, df: pd.DataFrame) -> None:
        out[name] = write_truth(name, df, cfg=cfg)
        log(f"  {name}: {len(df):,} rows (truth)")

    p = world.people
    put("products_l1", world.shelf.l1)
    put("products_l2", world.shelf.l2)
    put("products_l3", world.shelf.l3)
    put("customers", p[CUSTOMER_COLUMNS])
    on_file = world.goals.merge(p[["customer_id", "fact_find_date"]], on="customer_id")
    stated = on_file[on_file["has_goal"] & on_file["fact_find_date"].notna()]
    put("stated_goals", stated[["customer_id", "goal", "priority"]].astype({"priority": int}))
    put("concerns_rule", world.history.concerns_rule)
    put("holdings", world.history.holdings)
    put("transactions", world.history.transactions)

    traits = list(cfg.world.segment_traits)
    put_truth("truth_customers", p[["customer_id", "segment", *traits]])
    long = world.intensity.reset_index().melt(id_vars="customer_id", var_name="concern", value_name="intensity")
    long = long[long["intensity"] > 0].assign(as_of=history_start(cfg))
    put_truth("truth_concerns", long[["customer_id", "as_of", "concern", "intensity"]])
    g = world.goals
    put_truth("truth_goals", g[["customer_id", "goal", "has_goal", "priority"]])
    return out


def make_world(cfg: Config, log: Callable[[str], None] = print) -> World:
    log(f"Building the world: {cfg.world.customers.n:,} customers, seed {cfg.world.seed}.")
    world = build_world(cfg)
    write_world(world, log)
    from wow_hp.simulator.report import world_report

    path = world_report(world)
    log(f"  report: {path}")
    return world
