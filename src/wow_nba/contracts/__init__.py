"""Data contracts: pandera schemas for every table, plus read/write helpers that validate on write. The seam between synthetic and real data."""

from wow_nba.contracts.io import (
    TruthAccessError,
    data_dir,
    exists,
    forward_run,
    read,
    table_path,
    validate,
    write,
)
from wow_nba.contracts.schemas import ALL, OBSERVABLE, TRUTH, is_restricted, schema

__all__ = [
    "ALL", "OBSERVABLE", "TRUTH", "TruthAccessError", "data_dir", "exists", "forward_run", "is_restricted", "read",
    "schema", "table_path", "validate", "write",
]
