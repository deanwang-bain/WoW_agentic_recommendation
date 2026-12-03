"""Read/write helpers: validate on write, refuse truth reads outside the allowed modules.

Truth isolation is enforced twice: statically (tests/test_truth_isolation.py scans imports) and
here at runtime, by inspecting the caller. Only `simulator/` may write truth, and only
`simulator/` (to resume the forward simulation) and `evaluation/truth_check.py` may read it.
"""

from __future__ import annotations

import inspect
from pathlib import Path

import pandas as pd

from wow_nba.config import repo_root
from wow_nba.contracts.schemas import is_restricted, schema

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_THIS = Path(__file__).resolve()


class TruthAccessError(PermissionError):
    """Raised when code outside the allowed modules touches simulator ground truth."""


def data_dir() -> Path:
    return repo_root() / "data"


def forward_run(policy: str, ablate: set[str] | None = None) -> str:
    """Run directory for a forward simulation of `policy` (optionally with quality rules off)."""
    return f"forward/{policy}" + (f"__no_{'_'.join(sorted(ablate))}" if ablate else "")


def table_path(name: str, run: str = "history") -> Path:
    """Observable tables live in data/<run>/, truth in data/truth/<run>/."""
    base = data_dir() / "truth" if is_restricted(name) else data_dir()
    return base / run / f"{name}.parquet"


def _caller() -> Path | None:
    """First frame outside this module: the code that asked for the table."""
    for frame in inspect.stack()[1:]:
        p = Path(frame.filename).resolve()
        if p != _THIS and p.parent != _THIS.parent:
            return p
    return None


def _caller_allowed(writing: bool) -> bool:
    caller = _caller()
    if caller is None:
        return False
    try:
        rel = caller.relative_to(PACKAGE_ROOT)
    except ValueError:
        return False  # tests and scripts outside the package get no truth access
    if rel.parts and rel.parts[0] == "simulator":
        return True
    return (not writing) and rel.as_posix() == "evaluation/truth_check.py"


def validate(name: str, df: pd.DataFrame) -> pd.DataFrame:
    return schema(name).validate(df, lazy=True)


def write(name: str, df: pd.DataFrame, run: str = "history") -> Path:
    """Validate against the contract, then write parquet. Returns the path written."""
    if is_restricted(name) and not _caller_allowed(writing=True):
        raise TruthAccessError(f"only simulator/ may write truth table {name!r}")
    out = validate(name, df.reset_index(drop=True))
    path = table_path(name, run)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(path, index=False)
    return path


def read(name: str, run: str = "history", columns: list[str] | None = None,
         filters: list[tuple] | None = None) -> pd.DataFrame:
    if is_restricted(name) and not _caller_allowed(writing=False):
        raise TruthAccessError(
            f"truth table {name!r} may only be read by evaluation/truth_check.py"
        )
    path = table_path(name, run)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `wow make-world` first")
    return pd.read_parquet(path, columns=columns, filters=filters)


def exists(name: str, run: str = "history") -> bool:
    return table_path(name, run).exists()
