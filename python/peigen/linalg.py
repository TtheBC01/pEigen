"""Dense linear algebra routines backed by Eigen.

Every routine takes real (float64) or complex (complex128) input; other real dtypes are converted to
float64 and complex64 to complex128.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from . import _core
from ._utils import as_float64_or_complex128, as_real_columns, combine_real_imag, from_real_columns, to_complex


class SlogdetResult(NamedTuple):
    """``(sign, logabsdet)``, as NumPy's ``slogdet`` result."""

    sign: float | complex
    logabsdet: float


class EigResult(NamedTuple):
    """``(eigenvalues, eigenvectors)``, as NumPy's ``eig`` result."""

    eigenvalues: np.ndarray
    eigenvectors: np.ndarray


def _as_2d(a) -> np.ndarray:
    arr = as_float64_or_complex128(a)
    if arr.ndim != 2:
        raise ValueError("input must be a 2D array")
    return arr


def _as_2d_for_factorization(a) -> np.ndarray:
    arr = as_float64_or_complex128(a)
    if arr.ndim != 2:
        raise ValueError("input must be a 2D array")
    # Column-major layout is preferred for LAPACK factorization paths.
    return np.asfortranarray(arr)


def matmul(a, b):
    """Matrix multiplication for 2D dense arrays."""
    arr_a = as_float64_or_complex128(a, "a")
    arr_b = as_float64_or_complex128(b, "b")
    if arr_a.ndim != 2 or arr_b.ndim != 2:
        raise ValueError("inputs must be 2D arrays")
    a_complex, b_complex = np.iscomplexobj(arr_a), np.iscomplexobj(arr_b)
    # Real times complex as one real product (half the flops of promoting to a complex product).
    if b_complex and not a_complex:
        # b's real and imaginary parts as interleaved real columns: a view, no copy.
        return from_real_columns(_core.matmul(np.ascontiguousarray(arr_a), as_real_columns(arr_b)))
    if a_complex and not b_complex:
        m = arr_a.shape[0]
        out = _core.matmul(np.concatenate([arr_a.real, arr_a.imag]), np.ascontiguousarray(arr_b))
        return combine_real_imag(out[:m], out[m:])
    return _core.matmul(np.ascontiguousarray(arr_a), np.ascontiguousarray(arr_b))


def solve(a, b, *, assume_a: str = "gen", method: str = "auto"):
    """Solve a x = b for dense matrices."""
    if assume_a != "gen":
        raise ValueError("assume_a currently only supports 'gen'")
    lhs = _as_2d(a)
    rhs = as_float64_or_complex128(b, "b")
    if rhs.ndim == 1:
        rhs = rhs[:, None]
        squeezed = True
    elif rhs.ndim == 2:
        squeezed = False
    else:
        raise ValueError("b must be 1D or 2D")

    if np.iscomplexobj(rhs) and not np.iscomplexobj(lhs):
        # Real matrix, complex right-hand side: one real solve with the real and imaginary parts as
        # separate (interleaved) columns, instead of factoring the matrix in complex arithmetic.
        x = from_real_columns(_core.solve(lhs, as_real_columns(rhs), method))
    else:
        x = _core.solve(*to_complex(lhs, rhs), method)
    return x[:, 0] if squeezed else x


def qr(a, *, mode: str = "reduced"):
    """Compute QR decomposition of a dense matrix."""
    return _core.qr(_as_2d_for_factorization(a), mode)


def svd(a, *, full_matrices: bool = False, method: str = "auto"):
    """Compute singular value decomposition."""
    return _core.svd(_as_2d_for_factorization(a), full_matrices, method)


def svd_compute(a, *, full_matrices: bool = False, method: str = "auto") -> float:
    """Run SVD and return a scalar summary (for compute-only benchmarking)."""
    return _core.svd_compute(_as_2d_for_factorization(a), full_matrices, method)


def eigh(a, *, lower: bool = True, eigenvectors: bool = True, method: str = "auto"):
    """Eigenvalues (ascending, always real) and eigenvectors of a symmetric or Hermitian matrix.

    Reads the lower triangle (``lower=True``) or the upper one.
    """
    return _core.eigh(_as_2d_for_factorization(a), lower, eigenvectors, method)


def eighvals(a, *, lower: bool = True, method: str = "auto"):
    """Compute eigenvalues of a symmetric/hermitian matrix."""
    # Staging to column-major is handled once in the extension.
    return _core.eigh(_as_2d(a), lower, False, method)


def eigh_compute(a, *, lower: bool = True, method: str = "auto") -> float:
    """Run a symmetric eigenvalue solve and return a scalar summary (for benchmarking)."""
    return _core.eigh_compute(_as_2d(a), lower, method)


def norm(a, ord=None, axis=None, keepdims: bool = False):
    """Norm wrapper with fast path for common Frobenius case."""
    arr = as_float64_or_complex128(a, "a")
    if np.iscomplexobj(arr):
        # Complex norms are well defined; defer to NumPy rather than dropping the imaginary part.
        return np.linalg.norm(arr, ord=ord, axis=axis, keepdims=keepdims)
    arr = as_float64_or_complex128(arr, "a")
    if axis is None and ord is None and arr.ndim == 2:
        if not arr.flags.c_contiguous:
            arr = np.ascontiguousarray(arr)
        out = _core.norm(arr)
        if keepdims:
            return np.asarray([[out]])
        return out
    return np.linalg.norm(arr, ord=ord, axis=axis, keepdims=keepdims)


def eigvalsh(a, *, lower: bool = True, method: str = "auto"):
    """Eigenvalues of a symmetric matrix, ascending (alias of ``eighvals``, named as in NumPy)."""
    return eighvals(a, lower=lower, method=method)


def cholesky(a, *, upper: bool = False, method: str = "auto"):
    """Cholesky factor of a symmetric (Hermitian) positive definite matrix, as ``numpy.linalg.cholesky``.

    Returns lower-triangular ``L`` with ``a = L @ L.conj().T``, reading only the lower triangle of
    ``a``; with ``upper=True``, upper-triangular ``U`` with ``a = U.conj().T @ U``, reading the upper
    triangle. Raises ``numpy.linalg.LinAlgError`` if ``a`` is not positive definite.
    """
    return _core.cholesky(_as_2d(a), upper, method)[0]


def lu(a, *, permute_l: bool = False, p_indices: bool = False, method: str = "auto"):
    """LU factorization with partial pivoting, as ``scipy.linalg.lu``, for any ``(m, n)`` matrix.

    Returns ``(P, L, U)`` with ``a = P @ L @ U``: ``P`` an ``(m, m)`` permutation matrix, ``L``
    ``(m, k)`` unit lower triangular and ``U`` ``(k, n)`` upper triangular, ``k = min(m, n)``.
    ``permute_l=True`` returns ``(P @ L, U)``; ``p_indices=True`` returns ``(p, L, U)`` with an
    index array ``p`` such that ``a = L[p] @ U``. ``P`` is real (float64) for complex ``a`` too, as
    in SciPy.
    """
    return _core.lu(_as_2d(a), permute_l, p_indices, method)


def det(a, *, method: str = "auto") -> float | complex:
    """Determinant of a square matrix, from its LU factorization (as ``numpy.linalg.det``)."""
    return _core.det(_as_2d(a), method)


def slogdet(a, *, method: str = "auto"):
    """``(sign, logabsdet)`` of a square matrix, as ``numpy.linalg.slogdet``.

    ``sign * exp(logabsdet)`` is the determinant, without overflow or underflow. ``sign`` is +-1 for
    a real matrix and a complex number of modulus 1 for a complex one; ``logabsdet`` is real. A
    singular matrix gives ``(0.0, -inf)``. Returns a named tuple with fields ``sign`` and
    ``logabsdet``.
    """
    return SlogdetResult(*_core.slogdet(_as_2d(a), method))


def inv(a, *, method: str = "auto"):
    """Inverse of a square matrix, as ``numpy.linalg.inv``.

    Raises ``numpy.linalg.LinAlgError`` only for an exactly singular matrix (a zero pivot), as
    NumPy does; a nearly singular matrix returns a large, inaccurate inverse. Prefer ``solve``.
    """
    return _core.inv(_as_2d(a), method)


def lstsq(a, b, rcond=None, *, method: str = "auto"):
    """Minimum-norm least-squares solution of ``a x = b``, as ``numpy.linalg.lstsq``.

    Returns ``(x, residuals, rank, s)``. Singular values ``<= rcond * max(s)`` are treated as zero;
    the default ``rcond=None`` is ``eps * max(m, n)`` and a negative ``rcond`` means machine
    precision. ``residuals`` holds the squared residual norm of each column of ``b`` when ``a`` has
    full column rank and ``m > n``, and is empty otherwise; it and ``s`` are real for complex input.
    LAPACK ``dgelsd`` / ``zgelsd`` (or Eigen's BDCSVD).
    """
    lhs = _as_2d(a)
    rhs = as_float64_or_complex128(b, "b")
    if rhs.ndim == 1:
        rhs2, squeezed = rhs[:, None], True
    elif rhs.ndim == 2:
        rhs2, squeezed = rhs, False
    else:
        raise ValueError("b must be 1D or 2D")
    if rhs2.shape[0] != lhs.shape[0]:
        raise ValueError(f"a and b shape mismatch: a has {lhs.shape[0]} rows, b has {rhs2.shape[0]}")
    if rcond is None:
        rcond = np.finfo(np.float64).eps * max(lhs.shape)
    if np.iscomplexobj(rhs2) and not np.iscomplexobj(lhs):
        # Real matrix, complex right-hand side: the minimum-norm solution is linear in b, so solve
        # for the real and imaginary parts together as 2k interleaved real columns.
        x2, res2, rank, s = _core.lstsq(lhs, as_real_columns(rhs2), float(rcond), method)
        x = from_real_columns(x2)
        residuals = res2.reshape(-1, 2).sum(axis=1)  # |r|^2 = |Re r|^2 + |Im r|^2
    else:
        x, residuals, rank, s = _core.lstsq(*to_complex(lhs, rhs2), float(rcond), method)
    if squeezed:
        x = x[:, 0]
    return x, residuals, int(rank), s


def pinv(a, rcond=None, hermitian: bool = False):
    """Moore-Penrose pseudo-inverse, as ``numpy.linalg.pinv``.

    Singular values ``<= rcond * max(s)`` are treated as zero (default ``rcond=1e-15``, NumPy's).
    ``hermitian=True`` uses the symmetric (Hermitian) eigendecomposition of ``a`` (lower triangle)
    instead of the SVD.
    """
    arr = _as_2d(a)
    m, n = arr.shape
    if rcond is None:
        rcond = 1e-15
    if m == 0 or n == 0:
        return np.zeros((n, m), dtype=arr.dtype)
    if hermitian:
        w, v = _core.eigh(arr, True, True, "auto")
        mag = np.abs(w)
        keep = mag > rcond * mag.max()
        vk = v[:, keep]
        return (vk / w[keep]) @ vk.conj().T
    u, s, vt = _core.svd(arr, False, "auto")
    keep = s > rcond * s.max()
    return (vt[keep].conj().T / s[keep]) @ u[:, keep].conj().T


def eig(a, *, method: str = "auto"):
    """Eigenvalues and right eigenvectors of a general square matrix, as ``numpy.linalg.eig``.

    Returns a named tuple ``(eigenvalues, eigenvectors)`` with
    ``a @ v[:, i] == w[i] * v[:, i]``. Both are always complex, as in NumPy 2.5 and later (earlier
    NumPy returned real arrays when every eigenvalue was real; take ``.real`` for that).
    Eigenvectors have unit 2-norm. Eigenvalues are not sorted. LAPACK ``dgeev`` / ``zgeev`` (or
    Eigen's ``EigenSolver`` / ``ComplexEigenSolver``).
    """
    w, v = _core.eig(_as_2d(a), True, method)
    return EigResult(w.astype(np.complex128, copy=False), v.astype(np.complex128, copy=False))


def eigvals(a, *, method: str = "auto"):
    """Eigenvalues of a general square matrix, as ``numpy.linalg.eigvals``: always complex."""
    return _core.eig(_as_2d(a), False, method).astype(np.complex128, copy=False)
