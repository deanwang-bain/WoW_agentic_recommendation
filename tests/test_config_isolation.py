"""The truth also sits in world.yaml: segment mix, traits, concern means, planted effects and the M1–M2 mechanics.

`test_truth_isolation.py` guards the truth tables. This test guards the same truth in the config: only
the modules allowed to see truth may read those sections, so no model can learn from what was planted.
"""

from __future__ import annotations

import pathlib
import re

ROOT = pathlib.Path(__file__).parents[1] / "src" / "wow_hp"
# Attribute or key access to a section that reveals how the truth was generated.
TRUTH_SECTIONS = re.compile(
    r"(\.|\[[\"'])(planted_effects|segment_traits|segment_mix|concern_means|concern_noise_sd|concern_floor|"
    r"population|measurement|portfolio|market|true_fit|takeup_process|maturity_contact|held_away_process|"
    r"stage_process|anxiety_state|response_process|profile_noise|text_signals)\b"
)
ALLOWED_PACKAGES = {"simulator"}
ALLOWED_FILES = {
    ROOT / "config.py",  # defines the sections
    ROOT / "contracts" / "truth.py",  # truth table schemas follow the trait list and effect ids
    ROOT / "evaluation" / "truth_check.py",
    ROOT / "export" / "dashboard.py",
    ROOT / "cli.py",  # prints the effect ids in validate-configs
}


def test_truth_sections_of_world_yaml_stay_with_the_simulator() -> None:
    offenders = []
    for py in ROOT.rglob("*.py"):
        rel = py.relative_to(ROOT)
        if rel.parts[0] in ALLOWED_PACKAGES or py in ALLOWED_FILES:
            continue
        for n, line in enumerate(py.read_text(encoding="utf-8").splitlines(), 1):
            if TRUTH_SECTIONS.search(line):
                offenders.append(f"{rel}:{n}: {line.strip()}")
    assert not offenders, "Config truth used outside the allowed modules:\n" + "\n".join(offenders)
