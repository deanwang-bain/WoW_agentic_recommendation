"""Entry points for the simulator: build history under P0, and forward-simulate any policy."""

from __future__ import annotations

from collections.abc import Callable

from wow_nba import contracts
from wow_nba.config import Config
from wow_nba.decision.policies import WowTodayPolicy
from wow_nba.simulator.world import Outputs, World

PREFIX = {"P0_wow_today_proxy": "F0", "P1_propensity": "F1", "P2_uplift_rules": "F2", "P3_bandit": "F3"}


def make_world(cfg: Config, progress: Callable[[int], None] | None = None) -> tuple[World, dict[str, int]]:
    """Simulate history under the logging policy and write every table (M1-M2)."""
    world = World(cfg)
    policy = WowTodayPolicy(cfg)
    world.run(policy, range(world.history_days), "H", progress)
    counts = world.write("history", include_static=True)
    world.save_state("history")
    return world, counts


def forward(cfg: Config, policy: str, weeks: int | None = None, ablate: set[str] | None = None,
            progress: Callable[[int], None] | None = None) -> str:
    """Run `policy` for `weeks` from the saved end-of-history state and write its tables.

    Every policy starts from the same world state, and every day draws from the same seeded random
    streams (common random numbers), so differences between runs come from the policy alone.
    """
    from wow_nba.decision.learned import make_policy

    world = World.load_state("history")
    world.out = Outputs()
    pol = make_policy(policy, cfg, ablate)
    weeks = min(weeks or cfg.world.calendar.forward_weeks, cfg.world.calendar.forward_weeks)  # market path length
    days = range(world.history_days, world.history_days + 7 * weeks)
    world.run(pol, days, PREFIX[policy] + ("a" if ablate else ""), progress)
    run = contracts.forward_run(policy, ablate)
    world.write(run, include_static=False)
    return run
