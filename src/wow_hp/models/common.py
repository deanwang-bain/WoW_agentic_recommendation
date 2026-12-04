"""Shared model plumbing: seeds and the LightGBM settings from `models.yaml`."""

from __future__ import annotations

import zlib
from pathlib import Path

from lightgbm import LGBMClassifier

from wow_hp.config import Config
from wow_hp.contracts import data_dir
from wow_hp.contracts.outputs import RUN


def seed_for(cfg: Config, name: str) -> int:
    """One seed per model, derived from the world seed and the model's name: same configs, same models."""
    return (cfg.world.seed * 1_000_003 + zlib.crc32(name.encode())) % (2**31 - 1)


def lgbm(cfg: Config, name: str) -> LGBMClassifier:
    return LGBMClassifier(**cfg.models.matters.lightgbm, random_state=seed_for(cfg, name), verbose=-1,
                          deterministic=True, force_row_wise=True)


def models_dir() -> Path:
    """data/models/: output tables (through the contracts) and fitted models."""
    return data_dir() / RUN
