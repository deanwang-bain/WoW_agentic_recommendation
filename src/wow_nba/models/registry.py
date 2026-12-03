"""Save and load fitted models under data/models/ (pickle; trusted, locally produced files)."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

from wow_nba.contracts import data_dir


def model_dir() -> Path:
    d = data_dir() / "models"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save(name: str, obj: Any) -> Path:
    p = model_dir() / f"{name}.pkl"
    with p.open("wb") as fh:
        pickle.dump(obj, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return p


def load(name: str) -> Any:
    p = model_dir() / f"{name}.pkl"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing; run `wow train` first")
    with p.open("rb") as fh:
        return pickle.load(fh)


def exists(name: str) -> bool:
    return (model_dir() / f"{name}.pkl").exists()


def features_dir() -> Path:
    d = data_dir() / "features"
    d.mkdir(parents=True, exist_ok=True)
    return d


LGB_PARAMS: dict[str, Any] = {
    "n_estimators": 250, "learning_rate": 0.05, "num_leaves": 31, "min_child_samples": 50,
    "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "reg_lambda": 1.0,
    "random_state": 7, "n_jobs": 4, "verbose": -1, "deterministic": True, "force_row_wise": True,
}
