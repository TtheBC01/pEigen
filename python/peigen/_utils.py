"""Internal input-validation helpers."""

from __future__ import annotations

import numpy as np


def as_real_float64(a, name: str = "input") -> np.ndarray:
    """Convert ``a`` to a float64 ndarray, rejecting complex input.

    ``np.asarray(z, dtype=np.float64)`` on complex data silently drops the imaginary part (with only
    a ``ComplexWarning``), which would make every routine return a wrong answer. pEigen only supports
    real data, so fail loudly instead.

    pandas DataFrames and Series convert through ``np.asarray``. Nullable columns (``Int64``,
    ``Float64``, ...) holding ``pd.NA`` become object arrays that NumPy cannot cast, with an error
    that names neither the argument nor the cause, so that case gets its own message.
    """
    arr = np.asarray(a)
    if np.iscomplexobj(arr):
        raise TypeError(f"{name} is complex; pEigen only supports real (float64) data")
    try:
        return np.asarray(arr, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        if arr.dtype == object and any(type(v).__name__ == "NAType" for v in arr.flat):
            raise TypeError(
                f"{name} contains missing values (pd.NA); fill or drop them first, e.g. "
                "df.fillna(...), df.dropna(), or df.to_numpy(dtype=float, na_value=np.nan)"
            ) from exc
        raise
