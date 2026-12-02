"""Dense linear algebra routines backed by Eigen.

Every routine takes real (float64) or complex (complex128) input; other real dtypes are converted to
float64 and complex64 to complex128.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Literal, NamedTuple, SupportsFloat, SupportsIndex, overload

import numpy as np

from . import _core
from ._utils import as_float64_or_complex128, as_real_columns, combine_real_imag, from_real_columns, to_complex

from ._typing import (
    Array,
    ArrayLike,
    ComplexArray,
    IndexArray,
    LapackMethod,
    NormOrder,
    RealArray,
    SchurSort,
    SvdMethod,
)


class SlogdetResult(NamedTuple):
    """``(sign, logabsdet)``, as NumPy's ``slogdet`` result."""

    sign: float | complex
    logabsdet: float


class EigResult(NamedTuple):
    """``(eigenvalues, eigenvectors)``, as NumPy's ``eig`` result."""

    eigenvalues: ComplexArray
    eigenvectors: ComplexArray


def _as_2d(a: ArrayLike) -> np.ndarray:
    arr = as_float64_or_complex128(a)
    if arr.ndim != 2:
        raise ValueError("input must be a 2D array")
    return arr


def _as_2d_for_factorization(a: ArrayLike) -> np.ndarray:
    arr = as_float64_or_complex128(a)
    if arr.ndim != 2:
        raise ValueError("input must be a 2D array")
    # Column-major layout is preferred for LAPACK factorization paths.
    return np.asfortranarray(arr)


def matmul(a: ArrayLike, b: ArrayLike) -> Array:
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
        out = _core.matmul(np.concatenate([np.real(arr_a), np.imag(arr_a)]), np.ascontiguousarray(arr_b))
        return combine_real_imag(out[:m], out[m:])
    return _core.matmul(np.ascontiguousarray(arr_a), np.ascontiguousarray(arr_b))


def solve(a: ArrayLike, b: ArrayLike, *, assume_a: Literal["gen"] = "gen", method: LapackMethod = "auto") -> Array:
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


def qr(a: ArrayLike, *, mode: Literal["reduced", "complete"] = "reduced") -> tuple[Array, Array]:
    """Compute QR decomposition of a dense matrix."""
    return _core.qr(_as_2d_for_factorization(a), mode)


def svd(a: ArrayLike, *, full_matrices: bool = False, method: SvdMethod = "auto") -> tuple[Array, RealArray, Array]:
    """Compute singular value decomposition."""
    return _core.svd(_as_2d_for_factorization(a), full_matrices, method)


def svd_compute(a: ArrayLike, *, full_matrices: bool = False, method: SvdMethod = "auto") -> float:
    """Run SVD and return a scalar summary (for compute-only benchmarking)."""
    return _core.svd_compute(_as_2d_for_factorization(a), full_matrices, method)


@overload
def eigh(
    a: ArrayLike,
    b: ArrayLike | None = None,
    *,
    lower: bool = True,
    eigenvectors: Literal[True] = True,
    type: SupportsIndex = 1,
    method: LapackMethod = "auto",
) -> tuple[RealArray, Array]: ...
@overload
def eigh(
    a: ArrayLike,
    b: ArrayLike | None = None,
    *,
    lower: bool = True,
    eigenvectors: Literal[False],
    type: SupportsIndex = 1,
    method: LapackMethod = "auto",
) -> RealArray: ...
@overload
def eigh(
    a: ArrayLike,
    b: ArrayLike | None = None,
    *,
    lower: bool = True,
    eigenvectors: bool,
    type: SupportsIndex = 1,
    method: LapackMethod = "auto",
) -> tuple[RealArray, Array] | RealArray: ...
def eigh(
    a: ArrayLike,
    b: ArrayLike | None = None,
    *,
    lower: bool = True,
    eigenvectors: bool = True,
    type: SupportsIndex = 1,
    method: LapackMethod = "auto",
) -> tuple[RealArray, Array] | RealArray:
    """Eigenvalues (ascending, always real) and eigenvectors of a symmetric or Hermitian matrix.

    Reads the lower triangle (``lower=True``) or the upper one. Returns ``(w, v)``, or ``w`` with
    ``eigenvectors=False``.

    With ``b`` (symmetric or Hermitian positive definite), solves the generalized problem, as
    ``scipy.linalg.eigh(a, b)``: ``type=1`` is ``a @ v = b @ v * w``, ``type=2`` is
    ``a @ b @ v = v * w`` and ``type=3`` is ``b @ a @ v = v * w``. The eigenvectors are normalized so
    that ``v.conj().T @ b @ v`` is the identity (types 1 and 2) or ``v.conj().T @ inv(b) @ v`` is
    (type 3). Raises ``numpy.linalg.LinAlgError`` if ``b`` is not positive definite. LAPACK
    ``dsygvd`` / ``zhegvd`` (or Eigen's ``GeneralizedSelfAdjointEigenSolver``).
    """
    if b is None:
        return _core.eigh(_as_2d_for_factorization(a), lower, eigenvectors, method)
    if isinstance(type, bool) or type not in (1, 2, 3):
        raise ValueError("type must be 1, 2 or 3")
    lhs, rhs = to_complex(_as_2d_for_factorization(a), _as_2d_for_factorization(b))
    return _core.eigh_generalized(lhs, rhs, lower, eigenvectors, int(type), method)


def eighvals(
    a: ArrayLike,
    b: ArrayLike | None = None,
    *,
    lower: bool = True,
    type: SupportsIndex = 1,
    method: LapackMethod = "auto",
) -> RealArray:
    """Eigenvalues of a symmetric/hermitian matrix (or of a generalized problem, see ``eigh``)."""
    if b is not None:
        return eigh(a, b, lower=lower, eigenvectors=False, type=type, method=method)
    # Staging to column-major is handled once in the extension.
    return _core.eigh(_as_2d(a), lower, False, method)


def eigh_compute(a: ArrayLike, *, lower: bool = True, method: LapackMethod = "auto") -> float:
    """Run a symmetric eigenvalue solve and return a scalar summary (for benchmarking)."""
    return _core.eigh_compute(_as_2d(a), lower, method)


@overload
def norm(a: ArrayLike, ord: NormOrder = None, axis: None = None, keepdims: Literal[False] = False) -> float: ...
@overload
def norm(a: ArrayLike, ord: NormOrder = None, axis: int | tuple[int, int] | None = None, keepdims: bool = False) -> Any: ...
def norm(a: ArrayLike, ord: NormOrder = None, axis: int | tuple[int, int] | None = None, keepdims: bool = False) -> Any:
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


def eigvalsh(
    a: ArrayLike,
    b: ArrayLike | None = None,
    *,
    lower: bool = True,
    type: SupportsIndex = 1,
    method: LapackMethod = "auto",
) -> RealArray:
    """Eigenvalues of a symmetric matrix, ascending (alias of ``eighvals``, named as in NumPy)."""
    return eighvals(a, b, lower=lower, type=type, method=method)


def cholesky(a: ArrayLike, *, upper: bool = False, method: LapackMethod = "auto") -> Array:
    """Cholesky factor of a symmetric (Hermitian) positive definite matrix, as ``numpy.linalg.cholesky``.

    Returns lower-triangular ``L`` with ``a = L @ L.conj().T``, reading only the lower triangle of
    ``a``; with ``upper=True``, upper-triangular ``U`` with ``a = U.conj().T @ U``, reading the upper
    triangle. Raises ``numpy.linalg.LinAlgError`` if ``a`` is not positive definite.
    """
    return _core.cholesky(_as_2d(a), upper, method)[0]


@overload
def lu(
    a: ArrayLike, *, permute_l: Literal[False] = False, p_indices: Literal[False] = False, method: LapackMethod = "auto"
) -> tuple[RealArray, Array, Array]: ...
@overload
def lu(
    a: ArrayLike, *, permute_l: Literal[False] = False, p_indices: Literal[True], method: LapackMethod = "auto"
) -> tuple[IndexArray, Array, Array]: ...
@overload
def lu(
    a: ArrayLike, *, permute_l: Literal[True], p_indices: bool = False, method: LapackMethod = "auto"
) -> tuple[Array, Array]: ...
@overload
def lu(
    a: ArrayLike, *, permute_l: bool = False, p_indices: bool = False, method: LapackMethod = "auto"
) -> tuple[RealArray | IndexArray, Array, Array] | tuple[Array, Array]: ...
def lu(
    a: ArrayLike, *, permute_l: bool = False, p_indices: bool = False, method: LapackMethod = "auto"
) -> tuple[RealArray | IndexArray, Array, Array] | tuple[Array, Array]:
    """LU factorization with partial pivoting, as ``scipy.linalg.lu``, for any ``(m, n)`` matrix.

    Returns ``(P, L, U)`` with ``a = P @ L @ U``: ``P`` an ``(m, m)`` permutation matrix, ``L``
    ``(m, k)`` unit lower triangular and ``U`` ``(k, n)`` upper triangular, ``k = min(m, n)``.
    ``permute_l=True`` returns ``(P @ L, U)``; ``p_indices=True`` returns ``(p, L, U)`` with an
    index array ``p`` such that ``a = L[p] @ U``. ``P`` is real (float64) for complex ``a`` too, as
    in SciPy.
    """
    return _core.lu(_as_2d(a), permute_l, p_indices, method)


def det(a: ArrayLike, *, method: LapackMethod = "auto") -> float | complex:
    """Determinant of a square matrix, from its LU factorization (as ``numpy.linalg.det``)."""
    return _core.det(_as_2d(a), method)


def slogdet(a: ArrayLike, *, method: LapackMethod = "auto") -> SlogdetResult:
    """``(sign, logabsdet)`` of a square matrix, as ``numpy.linalg.slogdet``.

    ``sign * exp(logabsdet)`` is the determinant, without overflow or underflow. ``sign`` is +-1 for
    a real matrix and a complex number of modulus 1 for a complex one; ``logabsdet`` is real. A
    singular matrix gives ``(0.0, -inf)``. Returns a named tuple with fields ``sign`` and
    ``logabsdet``.
    """
    return SlogdetResult(*_core.slogdet(_as_2d(a), method))


def inv(a: ArrayLike, *, method: LapackMethod = "auto") -> Array:
    """Inverse of a square matrix, as ``numpy.linalg.inv``.

    Raises ``numpy.linalg.LinAlgError`` only for an exactly singular matrix (a zero pivot), as
    NumPy does; a nearly singular matrix returns a large, inaccurate inverse. Prefer ``solve``.
    """
    return _core.inv(_as_2d(a), method)


def lstsq(
    a: ArrayLike, b: ArrayLike, rcond: float | None = None, *, method: LapackMethod = "auto"
) -> tuple[Array, RealArray, int, RealArray]:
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
    cutoff = float(np.finfo(np.float64).eps * max(lhs.shape)) if rcond is None else float(rcond)
    if np.iscomplexobj(rhs2) and not np.iscomplexobj(lhs):
        # Real matrix, complex right-hand side: the minimum-norm solution is linear in b, so solve
        # for the real and imaginary parts together as 2k interleaved real columns.
        x2, res2, rank, s = _core.lstsq(lhs, as_real_columns(rhs2), cutoff, method)
        x = from_real_columns(x2)
        residuals = res2.reshape(-1, 2).sum(axis=1)  # |r|^2 = |Re r|^2 + |Im r|^2
    else:
        x, residuals, rank, s = _core.lstsq(*to_complex(lhs, rhs2), cutoff, method)
    if squeezed:
        x = x[:, 0]
    return x, residuals, int(rank), s


def pinv(a: ArrayLike, rcond: float | None = None, hermitian: bool = False) -> Array:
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


def eig(a: ArrayLike, *, method: LapackMethod = "auto") -> EigResult:
    """Eigenvalues and right eigenvectors of a general square matrix, as ``numpy.linalg.eig``.

    Returns a named tuple ``(eigenvalues, eigenvectors)`` with
    ``a @ v[:, i] == w[i] * v[:, i]``. Both are always complex, as in NumPy 2.5 and later (earlier
    NumPy returned real arrays when every eigenvalue was real; take ``.real`` for that).
    Eigenvectors have unit 2-norm. Eigenvalues are not sorted. LAPACK ``dgeev`` / ``zgeev`` (or
    Eigen's ``EigenSolver`` / ``ComplexEigenSolver``).
    """
    w, v = _core.eig(_as_2d(a), True, method)
    return EigResult(w.astype(np.complex128, copy=False), v.astype(np.complex128, copy=False))


def eigvals(a: ArrayLike, *, method: LapackMethod = "auto") -> ComplexArray:
    """Eigenvalues of a general square matrix, as ``numpy.linalg.eigvals``: always complex."""
    return _core.eig(_as_2d(a), False, method).astype(np.complex128, copy=False)


# --------------------------------------------------------------------------------------------
# Schur and Hessenberg forms
# --------------------------------------------------------------------------------------------

_SCHUR_SORTS = {
    "lhp": lambda w: w.real < 0.0,
    "rhp": lambda w: w.real >= 0.0,
    "iuc": lambda w: np.abs(w) <= 1.0,
    "ouc": lambda w: np.abs(w) > 1.0,
}


def _required_positional_args(fn: Callable[..., object]) -> int:
    """How many positional arguments ``fn`` needs: a ufunc's ``nin``, else the positional parameters
    without defaults (``lambda w, thr=1.0: ...`` takes one), or 2 for ``*args``."""
    if isinstance(fn, np.ufunc):
        return fn.nin
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return 1
    if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
        return 2
    kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    return sum(1 for p in params if p.kind in kinds and p.default is inspect.Parameter.empty)


@overload
def schur(
    a: ArrayLike, output: Literal["real", "complex", "r", "c"] = "real", *, sort: None = None, method: LapackMethod = "auto"
) -> tuple[Array, Array]: ...
@overload
def schur(
    a: ArrayLike, output: Literal["real", "complex", "r", "c"] = "real", *, sort: SchurSort, method: LapackMethod = "auto"
) -> tuple[Array, Array, int]: ...
def schur(
    a: ArrayLike,
    output: Literal["real", "complex", "r", "c"] = "real",
    *,
    sort: SchurSort | None = None,
    method: LapackMethod = "auto",
) -> tuple[Array, Array] | tuple[Array, Array, int]:
    """Schur decomposition ``a = z @ t @ z.conj().T``, as ``scipy.linalg.schur``.

    ``z`` is unitary. ``t`` is upper triangular (``output='complex'``, or complex ``a``) or, for
    real ``a`` with ``output='real'``, upper quasi-triangular: complex conjugate eigenvalue pairs
    are 2x2 diagonal blocks. Returns ``(t, z)``.

    ``sort`` moves the selected eigenvalues to the top left and then returns ``(t, z, sdim)``, with
    ``sdim`` the number selected: ``'lhp'`` (real part < 0), ``'rhp'`` (real part >= 0), ``'iuc'``
    (``|w| <= 1``), ``'ouc'`` (``|w| > 1``), or a callable returning a bool. For real output the
    callable is called as ``sort(re, im)`` if it needs two arguments, else with the complex
    eigenvalue; a conjugate pair moves together when either is selected. ``output`` may be
    abbreviated ``'r'`` / ``'c'``, as in SciPy. LAPACK ``gees`` (sorting with ``trsen``, which needs
    LAPACK); ``method='eigen'`` uses Eigen's ``RealSchur`` / ``ComplexSchur``.
    """
    kind = {"r": "real", "c": "complex"}.get(output, output)
    if kind not in ("real", "complex"):
        raise ValueError("output must be 'real' or 'complex'")
    if sort is not None:
        if not callable(sort) and not (isinstance(sort, str) and sort in _SCHUR_SORTS):
            raise ValueError("sort must be None, a callable, or one of 'lhp', 'rhp', 'iuc', 'ouc'")
        if method == "eigen":
            raise ValueError("schur sort requires method='lapack' (or 'auto')")
    arr = _as_2d_for_factorization(a)
    if kind == "complex" and not np.iscomplexobj(arr):
        arr = arr.astype(np.complex128, order="F")
    t, z, w = _core.schur(arr, method)
    if sort is None:
        return t, z
    real = not np.iscomplexobj(t)
    if isinstance(sort, str):
        select = _SCHUR_SORTS[sort](w)
    elif real and _required_positional_args(sort) >= 2:
        select = [bool(sort(x.real, x.imag)) for x in w]
    else:
        select = [bool(sort(x)) for x in w]
    select = np.asarray(select, dtype=np.int32).reshape(-1)
    return _core.schur_reorder(t, z, select)


@overload
def hessenberg(a: ArrayLike, calc_q: Literal[False] = False, *, method: LapackMethod = "auto") -> Array: ...
@overload
def hessenberg(a: ArrayLike, calc_q: Literal[True], *, method: LapackMethod = "auto") -> tuple[Array, Array]: ...
@overload
def hessenberg(a: ArrayLike, calc_q: bool = False, *, method: LapackMethod = "auto") -> Array | tuple[Array, Array]: ...
def hessenberg(a: ArrayLike, calc_q: bool = False, *, method: LapackMethod = "auto") -> Array | tuple[Array, Array]:
    """Hessenberg form ``a = q @ h @ q.conj().T``, as ``scipy.linalg.hessenberg``.

    ``h`` is zero below the first subdiagonal and ``q`` is unitary. Returns ``h``, or ``(h, q)`` with
    ``calc_q=True``. LAPACK ``gehrd`` / ``orghr`` (``unghr``), or Eigen's
    ``HessenbergDecomposition``.
    """
    return _core.hessenberg(_as_2d_for_factorization(a), bool(calc_q), method)


# --------------------------------------------------------------------------------------------
# Matrix functions
# --------------------------------------------------------------------------------------------


def expm(a: ArrayLike, *, method: LapackMethod = "auto") -> Array:
    """Matrix exponential, as ``scipy.linalg.expm``.

    Eigen's scaling-and-squaring Pade approximant (Higham 2005), with the solve done by LAPACK; the
    result is real for real ``a``. ``method='eigen'`` runs Eigen's ``MatrixBase::exp()`` throughout.
    """
    return _core.expm(_as_2d_for_factorization(a), method)


def sqrtm(a: ArrayLike, *, method: LapackMethod = "auto") -> Array:
    """Principal matrix square root ``x`` with ``x @ x == a``, as ``scipy.linalg.sqrtm``.

    Real ``a`` gives a real result unless it has a negative real eigenvalue, then a complex one.
    Raises ``numpy.linalg.LinAlgError`` for an exactly singular matrix that has no square root (such
    as ``[[0, 1], [0, 0]]``); a nearly singular one gives a large, inaccurate result. From the Schur
    form, with Eigen's quasi-triangular square root for real ``a``.
    """
    return _core.sqrtm(_as_2d_for_factorization(a), method)


def logm(a: ArrayLike, *, method: LapackMethod = "auto") -> Array:
    """Principal matrix logarithm, the inverse of ``expm``, as ``scipy.linalg.logm``.

    Real ``a`` gives a real result unless it has a negative real eigenvalue, then a complex one.
    Raises ``numpy.linalg.LinAlgError`` for an exactly singular matrix, which has no logarithm (SciPy
    warns and returns an approximation instead); a nearly singular one gives large entries. Eigen's
    inverse scaling and squaring algorithm on the Schur form.
    """
    return _core.logm(_as_2d_for_factorization(a), method)


def fractional_matrix_power(a: ArrayLike, t: SupportsFloat, *, method: LapackMethod = "auto") -> Array:
    """Principal power ``a ** t`` for a real exponent ``t``, as ``scipy.linalg.fractional_matrix_power``.

    An integer ``t`` multiplies powers of ``a`` (of its inverse for ``t < 0``; LinAlgError if ``a``
    is singular). Otherwise Eigen's Schur-Pade algorithm; real ``a`` then gives a real result unless
    it has a negative real eigenvalue.
    """
    if isinstance(t, (str, bytes)) or np.ndim(t) != 0 or np.iscomplexobj(t):
        raise TypeError("the exponent must be a real number")
    return _core.fractional_matrix_power(_as_2d_for_factorization(a), float(t), method)


def _as_square(a: ArrayLike, routine: str) -> np.ndarray:
    arr = _as_2d_for_factorization(a)
    if arr.shape[0] != arr.shape[1]:
        raise ValueError(f"{routine} requires a square matrix")
    return arr


def _expm_pair(a: ArrayLike, method: LapackMethod, routine: str) -> tuple[np.ndarray, np.ndarray]:
    """``(a, expm(1j a))``: all cosm and sinm need for real ``a``; complex ``a`` also needs expm(-1j a)."""
    arr = _as_square(a, routine)
    return arr, _core.expm(np.asfortranarray(1j * arr), method)


def cosm(a: ArrayLike, *, method: LapackMethod = "auto") -> Array:
    """Matrix cosine, as ``scipy.linalg.cosm``: ``Re expm(1j a)`` for real ``a``."""
    arr, e = _expm_pair(a, method, "cosm")
    if not np.iscomplexobj(arr):
        return np.ascontiguousarray(np.real(e))
    return 0.5 * (e + _core.expm(np.asfortranarray(-1j * arr), method))


def sinm(a: ArrayLike, *, method: LapackMethod = "auto") -> Array:
    """Matrix sine, as ``scipy.linalg.sinm``: ``Im expm(1j a)`` for real ``a``."""
    arr, e = _expm_pair(a, method, "sinm")
    if not np.iscomplexobj(arr):
        return np.ascontiguousarray(np.imag(e))
    return -0.5j * (e - _core.expm(np.asfortranarray(-1j * arr), method))


def coshm(a: ArrayLike, *, method: LapackMethod = "auto") -> Array:
    """Matrix hyperbolic cosine ``(expm(a) + expm(-a)) / 2``, as ``scipy.linalg.coshm``."""
    arr = _as_square(a, "coshm")
    return 0.5 * (_core.expm(arr, method) + _core.expm(np.asfortranarray(-arr), method))


def sinhm(a: ArrayLike, *, method: LapackMethod = "auto") -> Array:
    """Matrix hyperbolic sine ``(expm(a) - expm(-a)) / 2``, as ``scipy.linalg.sinhm``."""
    arr = _as_square(a, "sinhm")
    return 0.5 * (_core.expm(arr, method) - _core.expm(np.asfortranarray(-arr), method))
