"""`wow make-world`: build the synthetic world from configs/ and write every table through its contract.

Everything comes from one seed, so the same configs always give the same tables. Observable tables go
through `contracts.write`; truth tables go through `contracts.truth.write_truth`, which only this package
may call. Internal columns the simulator keeps alongside a table (row numbers, sources) are dropped on write.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from wow_hp import contracts
from wow_hp.config import Config
from wow_hp.contracts.truth import truth_schemas, write_truth
from wow_hp.simulator.customers import build_customers
from wow_hp.simulator.effects import truth_effects
from wow_hp.simulator.fit import TrueFit, build_fit, held_away, type_preference
from wow_hp.simulator.history import CUSTOMER_COLUMNS, History, _uplift, simulate_history
from wow_hp.simulator.market import market_path
from wow_hp.simulator.outcomes import outcomes
from wow_hp.simulator.profile import profile_features
from wow_hp.simulator.shelf import Shelf, build_shelf
from wow_hp.simulator.stages import Activity, app_events, rm_notes, simulate_activity, truth_stages
from wow_hp.simulator.streams import Streams, history_start

__all__ = ["CUSTOMER_COLUMNS", "World", "build_world", "make_world", "write_world"]


@dataclass
class World:
    cfg: Config
    shelf: Shelf
    people: pd.DataFrame  # observable and latent columns; only contract columns are written
    intensity: pd.DataFrame  # customers x concerns, true intensity
    goals: pd.DataFrame  # true goals, long
    history: History
    fit: TrueFit
    activity: Activity
    events: pd.DataFrame
    notes: pd.DataFrame
    profile: pd.DataFrame
    outcomes: pd.DataFrame
    effects: pd.DataFrame


def build_world(cfg: Config, log: Callable[[str], None] = lambda _m: None) -> World:
    streams = Streams(cfg.world.seed)
    shelf = build_shelf(cfg, streams)
    people, intensity, goals = build_customers(cfg, streams)
    returns = market_path(cfg, streams)
    fit = build_fit(cfg, streams)
    held0 = held_away(cfg, streams, people, intensity)
    log("  stages and app events")
    act = simulate_activity(cfg, streams, people, returns)
    events = app_events(cfg, streams, people, intensity.to_numpy(), act)
    log("  portfolios, sales and logged decisions")
    history = simulate_history(cfg, streams, people, intensity, shelf, returns, act, events, fit, held0)
    notes = rm_notes(cfg, streams, people, intensity.to_numpy(), act)
    profile = profile_features(cfg, streams, people, history, act)
    out = outcomes(history.decisions, history.takeup, history.maturity, people["customer_id"].to_numpy())
    _, _, median = type_preference(cfg, people)
    effects = truth_effects(cfg, fit, median, act, _uplift)
    return World(cfg=cfg, shelf=shelf, people=people, intensity=intensity, goals=goals, history=history, fit=fit,
                 activity=act, events=events, notes=notes, profile=profile, outcomes=out, effects=effects)


def decisions_table(world: World) -> pd.DataFrame:
    d = world.history.decisions
    return d.assign(customer_id=world.people["customer_id"].to_numpy()[d["cust"].to_numpy()])


def write_world(world: World, log: Callable[[str], None] = print) -> dict[str, Path]:
    cfg = world.cfg
    out: dict[str, Path] = {}
    truth_cols = {k: list(v.columns) for k, v in truth_schemas(cfg).items()}

    def put(name: str, df: pd.DataFrame) -> None:
        out[name] = contracts.write(name, df[list(contracts.schema(name, cfg).columns)], cfg=cfg)
        log(f"  {name}: {len(df):,} rows")

    def put_truth(name: str, df: pd.DataFrame) -> None:
        out[name] = write_truth(name, df[truth_cols[name]], cfg=cfg)
        log(f"  {name}: {len(df):,} rows (truth)")

    p, h = world.people, world.history
    put("products_l1", world.shelf.l1)
    put("products_l2", world.shelf.l2)
    put("products_l3", world.shelf.l3)
    put("customers", p[CUSTOMER_COLUMNS])
    on_file = world.goals.merge(p[["customer_id", "fact_find_date"]], on="customer_id")
    stated = on_file[on_file["has_goal"] & on_file["fact_find_date"].notna()]
    put("stated_goals", stated[["customer_id", "goal", "priority"]].astype({"priority": int}))
    put("profile_features", world.profile)
    put("concerns_rule", h.concerns_rule)
    put("holdings", h.holdings)
    put("transactions", h.transactions)
    put("takeup", h.takeup)
    put("app_events", world.events)
    put("rm_notes", world.notes)
    put("decisions", decisions_table(world))
    put("outcomes", world.outcomes)

    traits = list(cfg.world.segment_traits)
    put_truth("truth_customers", p[["customer_id", "segment", *traits]])
    long = world.intensity.reset_index().melt(id_vars="customer_id", var_name="concern", value_name="intensity")
    long = long[long["intensity"] > 0].assign(as_of=history_start(cfg))
    ch = h.concern_changes  # each change a kept, resolving take-up made, dated
    changed = pd.DataFrame({"customer_id": p["customer_id"].to_numpy()[ch["cust"].to_numpy(dtype=int)],
                            "concern": np.array(list(world.intensity.columns), dtype=object)[ch["k"].to_numpy(dtype=int)],
                            "intensity": ch["intensity"].to_numpy(dtype=float), "as_of": ch["ts"].to_numpy()})
    put_truth("truth_concerns", pd.concat([long, changed], ignore_index=True))
    put_truth("truth_goals", world.goals)
    put_truth("truth_stages", truth_stages(cfg, p, world.activity))
    put_truth("truth_effects", world.effects)
    return out


def make_world(cfg: Config, log: Callable[[str], None] = print) -> World:
    log(f"Building the world: {cfg.world.customers.n:,} customers, seed {cfg.world.seed}.")
    world = build_world(cfg, log)
    write_world(world, log)
    from wow_hp.simulator.report import world_report
    from wow_hp.simulator.report_m2 import truth_report

    log(f"  report: {world_report(world)}")
    log(f"  report: {truth_report(world)}")
    return world


