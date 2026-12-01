"""Internal input-validation helpers."""

from __future__ import annotations

import numpy as np


def _cast(arr: np.ndarray, dtype, name: str) -> np.ndarray:
    """``np.asarray(arr, dtype=dtype)``, with a clear error for pandas missing values.

    pandas DataFrames and Series convert through ``np.asarray``. Nullable columns (``Int64``,
    ``Float64``, ...) holding ``pd.NA`` become object arrays that NumPy cannot cast, with an error
    that names neither the argument nor the cause, so that case gets its own message.
    """
    try:
        return np.asarray(arr, dtype=dtype)
    except (TypeError, ValueError) as exc:
        if arr.dtype == object and any(type(v).__name__ == "NAType" for v in arr.flat):
            raise TypeError(
                f"{name} contains missing values (pd.NA); fill or drop them first, e.g. "
                "df.fillna(...), df.dropna(), or df.to_numpy(dtype=float, na_value=np.nan)"
            ) from exc
        raise


def _is_complex(arr: np.ndarray) -> bool:
    """Complex dtype, or an object array holding complex values (``np.iscomplexobj`` says False for
    those, and casting them to float64 drops or rejects the imaginary parts)."""
    if np.iscomplexobj(arr):
        return True
    return arr.dtype == object and any(isinstance(v, (complex, np.complexfloating)) for v in arr.flat)


def as_real_float64(a, name: str = "input") -> np.ndarray:
    """Convert ``a`` to a float64 ndarray, rejecting complex input.

    For routines without complex support (the sparse ones). ``np.asarray(z, dtype=np.float64)`` on
    complex data silently drops the imaginary part (with only a ``ComplexWarning``), which would make
    the routine return a wrong answer, so fail loudly instead.
    """
    arr = np.asarray(a)
    if _is_complex(arr):
        raise TypeError(f"{name} is complex; this routine supports only real (float64) data")
    return _cast(arr, np.float64, name)


def as_float64_or_complex128(a, name: str = "input") -> np.ndarray:
    """Convert ``a`` to complex128 if it is complex (complex64 included), else to float64."""
    arr = np.asarray(a)
    if _is_complex(arr):
        return _cast(arr, np.complex128, name)
    return _cast(arr, np.float64, name)


def to_complex(*arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    """The arrays as complex128 if any of them is complex, else unchanged."""
    if any(np.iscomplexobj(a) for a in arrays):
        return tuple(np.asarray(a, dtype=np.complex128) for a in arrays)
    return arrays


def as_real_columns(z: np.ndarray) -> np.ndarray:
    """A complex ``(n, k)`` array as a real ``(n, 2k)`` one, with real and imaginary parts in
    alternating columns: a view when ``z`` is C-contiguous complex128.

    A real routine that treats columns independently (``A @ X``, ``solve(A, X)``) applied to it
    returns the real view of the complex result: take ``.view(np.complex128)`` of its output.
    """
    return np.ascontiguousarray(z, dtype=np.complex128).view(np.float64)


def from_real_columns(x: np.ndarray) -> np.ndarray:
    """Inverse of ``as_real_columns``: a real ``(n, 2k)`` array as complex ``(n, k)``."""
    return np.ascontiguousarray(x).view(np.complex128)


def combine_real_imag(re: np.ndarray, im: np.ndarray) -> np.ndarray:
    """``re + 1j * im`` as a new complex128 array, without the temporaries of that expression."""
    out = np.empty(re.shape, dtype=np.complex128)
    out.real = re
    out.imag = im
    return out
