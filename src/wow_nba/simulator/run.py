"""Entry points for the simulator: build history under P0, and forward-simulate any policy."""

from __future__ import annotations

from collections.abc import Callable

from wow_nba.config import Config
from wow_nba.decision.policies import WowTodayPolicy
from wow_nba.simulator.world import World


def make_world(cfg: Config, progress: Callable[[int], None] | None = None) -> tuple[World, dict[str, int]]:
    """Simulate history under the logging policy and write every table (M1-M2)."""
    world = World(cfg)
    policy = WowTodayPolicy(cfg)
    world.run(policy, range(world.history_days), "H", progress)
    counts = world.write("history", include_static=True)
    world.save_state("history")
    return world, counts
