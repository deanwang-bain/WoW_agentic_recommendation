"""Step 6 delays. Simulated, not measured: this kit has no live system to time.

Each decision gets a trigger-to-message delay (the trigger fires, WoW decides and words the message) and an
avatar reply delay, drawn from log-normal distributions with the median and 95th percentile in
`world.yaml: latency`. The measures in the report are therefore checks of the targets against the assumed
delays; with a live system the same columns are filled from logged timestamps.
"""

from __future__ import annotations

import numpy as np

from wow_hp.config import Config, Spread
from wow_hp.models.common import seed_for

Z95 = 1.6448536269514722  # standard normal 95th percentile


def lognormal(spread: Spread, n: int, rng: np.random.Generator) -> np.ndarray:
    mu = np.log(spread.median)
    sigma = (np.log(spread.p95) - mu) / Z95
    return np.exp(mu + sigma * rng.standard_normal(n))


def simulated_delays(cfg: Config, n: int) -> tuple[np.ndarray, np.ndarray]:
    """(trigger-to-message minutes, reply seconds) per decision, seeded."""
    rng = np.random.default_rng(seed_for(cfg, "action.latency"))
    lat = cfg.world.latency
    return lognormal(lat.trigger_to_message_minutes, n, rng), lognormal(lat.reply_seconds, n, rng)
