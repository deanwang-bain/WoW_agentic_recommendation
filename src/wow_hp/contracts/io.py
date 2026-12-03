"""Validated read and write for observable tables. Truth tables go through `contracts/truth.py` instead.

Every write is validated against its schema first, so a table on disk always matches the contract.
Names that are not observable tables are refused here, which keeps truth out of this path entirely.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from pandera.pandas import DataFrameSchema

from wow_hp.config import Config, load_config, repo_root
from wow_hp.contracts.schemas import observable_schemas

_SCHEMAS: dict[int, dict[str, DataFrameSchema]] = {}


def data_dir() -> Path:
    return repo_root() / "data"


def schemas(cfg: Config | None = None) -> dict[str, DataFrameSchema]:
    """Observable schemas for this config, built once per config object."""
    cfg = cfg or load_config()
    if id(cfg) not in _SCHEMAS:
        _SCHEMAS[id(cfg)] = observable_schemas(cfg)
    return _SCHEMAS[id(cfg)]


def schema(name: str, cfg: Config | None = None) -> DataFrameSchema:
    found = schemas(cfg)
    if name not in found:
        hint = " (truth tables are written by simulator/ through contracts/truth.py)" if name.startswith(
            "truth_") else ""
        raise KeyError(f"no observable table {name!r}{hint}")
    return found[name]


def table_path(name: str, run: str = "history") -> Path:
    return data_dir() / run / f"{name}.parquet"


def validate(name: str, df: pd.DataFrame, cfg: Config | None = None) -> pd.DataFrame:
    """Validate and coerce. Collects every failure before raising, so one run shows all problems."""
    return schema(name, cfg).validate(df.reset_index(drop=True), lazy=True)


def write(name: str, df: pd.DataFrame, run: str = "history", cfg: Config | None = None) -> Path:
    """Validate against the contract, then write parquet. Returns the path written."""
    out = validate(name, df, cfg)
    path = table_path(name, run)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return path


def read(name: str, run: str = "history", columns: list[str] | None = None,
         cfg: Config | None = None) -> pd.DataFrame:
    schema(name, cfg)  # refuses unknown and truth names
    path = table_path(name, run)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `uv run wow make-world` first")
    return pd.read_parquet(path, columns=columns)


def exists(name: str, run: str = "history") -> bool:
    return table_path(name, run).exists()
