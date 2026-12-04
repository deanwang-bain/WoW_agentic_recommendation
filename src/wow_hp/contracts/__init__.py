"""Pandera schemas for every table and validated read/write. The seam between synthetic and real data.

Truth tables are deliberately not exported here: only `simulator/`, `evaluation/truth_check.py` and
`export/dashboard.py` import `wow_hp.contracts.truth`.
"""

from wow_hp.contracts.io import data_dir, exists, outputs, read, schema, schemas, table_path, validate, write
from wow_hp.contracts.schemas import ACTIONS, DERIVED_FEATURES, DERIVED_SIGNALS, observable_schemas

__all__ = [
    "ACTIONS", "DERIVED_FEATURES", "DERIVED_SIGNALS", "data_dir", "exists", "observable_schemas", "outputs", "read",
    "schema", "schemas", "table_path", "validate", "write",
]
