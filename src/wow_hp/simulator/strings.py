"""Fast string columns for large tables: ids and labels built in Arrow, not as Python objects."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc


def _series(arr: pa.Array) -> pd.Series:
    return pd.Series(arr.to_pandas(types_mapper=pd.ArrowDtype)).astype("str")


def ids(prefix: str, numbers: np.ndarray, width: int) -> pd.Series:
    """prefix + zero-padded number, e.g. ids("S", [1, 2], 8) -> S00000001, S00000002."""
    digits = pc.utf8_lpad(pc.cast(pa.array(np.asarray(numbers, dtype=np.int64)), pa.string()), width, "0")
    return _series(pc.binary_join_element_wise(prefix, digits, ""))


def take(labels: np.ndarray | list[str], codes: np.ndarray) -> pd.Series:
    """labels[codes] as a string column; a negative code gives a missing value."""
    codes = np.asarray(codes)
    mask = codes < 0
    arr = pa.DictionaryArray.from_arrays(pa.array(np.where(mask, 0, codes).astype(np.int32), mask=mask),
                                         pa.array(list(labels), type=pa.string()))
    return _series(arr.cast(pa.string()))
