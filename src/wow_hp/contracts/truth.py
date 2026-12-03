"""Truth tables: what the simulator planted. Simulation only; real data has no equivalent.

Truth isolation is enforced twice:
- statically, by `tests/test_truth_isolation.py`, which fails if any module outside the allowed ones
  imports something named "truth" (this module included);
- at runtime, here, by checking which module is asking. Only `simulator/` may write truth. Only
  `simulator/`, `evaluation/truth_check.py` and `export/dashboard.py` (for its simulation-only fields)
  may read it.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import pandas as pd
from pandera.pandas import Check, Column, DataFrameSchema

from wow_hp.config import Config, load_config
from wow_hp.contracts.io import data_dir

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_CONTRACTS = Path(__file__).resolve().parent
READERS = ("evaluation/truth_check.py", "export/dashboard.py")


class TruthAccessError(PermissionError):
    """Raised when code outside the allowed modules touches simulator ground truth."""


def truth_schemas(cfg: Config) -> dict[str, DataFrameSchema]:
    tx = cfg.taxonomy
    strict = {"strict": True, "coerce": True}
    traits = {t: Column(float) for t in cfg.world.segment_traits}
    return {
        "truth_customers": DataFrameSchema({
            "customer_id": Column(str, unique=True),
            "segment": Column(str, Check.isin(tx.segment_ids)),
            **traits,
        }, **strict),
        "truth_concerns": DataFrameSchema({
            "customer_id": Column(str),
            "as_of": Column("datetime64[ns]"),
            "concern": Column(str, Check.isin(tx.concern_ids)),
            "intensity": Column(float, Check.in_range(0, 1)),
        }, unique=["customer_id", "as_of", "concern"], **strict),
        "truth_goals": DataFrameSchema({
            "customer_id": Column(str),
            "goal": Column(str, Check.isin(tx.goal_ids)),
            "has_goal": Column(bool),
            "priority": Column("Int64", Check.ge(1), nullable=True),
        }, unique=["customer_id", "goal"], **strict),
        "truth_stages": DataFrameSchema({
            "customer_id": Column(str),
            "date": Column("datetime64[ns]"),
            "stage": Column(str, Check.isin(tx.stage_ids)),
            "anxious_after_drawdown": Column(bool),  # the E8 state
        }, unique=["customer_id", "date"], **strict),
        # One row per planted parameter or realised quantity, e.g. (E1, concern, l2) -> true fit.
        "truth_effects": DataFrameSchema({
            "effect": Column(str, Check.isin(cfg.world.planted_effects.ids())),
            "key_1": Column(str),
            "key_2": Column(str, nullable=True),
            "key_3": Column(str, nullable=True),
            "value": Column(float),
            "note": Column(str, nullable=True),
        }, **strict),
    }


def truth_path(name: str, run: str = "history") -> Path:
    return data_dir() / "truth" / run / f"{name}.parquet"


def _caller() -> str | None:
    """The module asking, relative to the package (e.g. "simulator/world.py"); None if outside it."""
    frame = inspect.currentframe()
    while frame is not None:
        path = Path(frame.f_code.co_filename).resolve()
        if path.parent != _CONTRACTS:
            try:
                return path.relative_to(PACKAGE_ROOT).as_posix()
            except ValueError:
                return None
        frame = frame.f_back
    return None


def _check(writing: bool) -> None:
    caller = _caller()
    if caller is not None and caller.startswith("simulator/"):
        return
    if not writing and caller in READERS:
        return
    who = caller or "code outside src/wow_hp"
    allowed = "simulator/" if writing else "simulator/, " + ", ".join(READERS)
    raise TruthAccessError(f"{who} may not {'write' if writing else 'read'} truth; allowed: {allowed}")


def write_truth(name: str, df: pd.DataFrame, run: str = "history", cfg: Config | None = None) -> Path:
    _check(writing=True)
    found = truth_schemas(cfg or load_config())
    if name not in found:
        raise KeyError(f"no truth table {name!r}")
    out = found[name].validate(df.reset_index(drop=True), lazy=True)
    path = truth_path(name, run)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return path


def read_truth(name: str, run: str = "history", columns: list[str] | None = None) -> pd.DataFrame:
    _check(writing=False)
    path = truth_path(name, run)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `uv run wow make-world` first")
    return pd.read_parquet(path, columns=columns)
