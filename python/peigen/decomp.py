"""Stateful decomposition helpers.

The dense classes (``SVD``, ``QR``, ``LU``, ``Cholesky``) take real or complex input, as
``peigen.linalg`` does.
"""

from __future__ import annotations

from typing import Callable, Literal

import numpy as np

from . import _core, linalg, sparse
from ._utils import as_float64_or_complex128, as_real_columns, from_real_columns
from .linalg import SlogdetResult

from ._typing import Array, ArrayLike, IndexArray, LapackMethod, RealArray


def _factored_solve(solve: Callable[[np.ndarray], np.ndarray], factor_is_complex: bool, b: ArrayLike) -> Array:
    """``solve`` on a 1D or 2D right-hand side, for factors of either dtype.

    A complex ``b`` with real factors is solved as 2k real columns (real and imaginary parts), so
    the factors need no complex copy; a real ``b`` with complex factors is promoted.
    """
    rhs = as_float64_or_complex128(b, "b")
    if rhs.ndim not in (1, 2):
        raise ValueError("b must be 1D or 2D")
    rhs2 = rhs[:, None] if rhs.ndim == 1 else rhs
    if np.iscomplexobj(rhs2) and not factor_is_complex:
        x = from_real_columns(solve(as_real_columns(rhs2)))
    else:
        x = solve(rhs2.astype(np.complex128, copy=False) if factor_is_complex else rhs2)
    return x[:, 0] if rhs.ndim == 1 else x


class SVD:
    """Reusable container for SVD factors."""

    U: Array
    s: RealArray
    Vt: Array
    shape: tuple[int, int]

    def __init__(self, a: ArrayLike, *, full_matrices: bool = False) -> None:
        self.U, self.s, self.Vt = linalg.svd(a, full_matrices=full_matrices)
        self.shape = (self.U.shape[0], self.Vt.shape[1])

    def solve(self, b: ArrayLike, *, rcond: float | None = None) -> Array:
        """Minimum-norm least-squares solve via the SVD pseudoinverse.

        Singular values ``<= rcond * max(s)`` are treated as zero. ``rcond`` is *relative* to the
        largest singular value, matching ``numpy.linalg.lstsq``; the default ``None`` uses
        ``eps * max(M, N)``.
        """
        b_arr = as_float64_or_complex128(b, "b")
        m, n = self.shape
        if b_arr.ndim not in (1, 2) or b_arr.shape[0] != m:
            raise ValueError(f"b must have shape ({m},) or ({m}, k)")
        cutoff = float(np.finfo(np.float64).eps * max(m, n)) if rcond is None else float(rcond)
        k = self.s.shape[0]
        # Only the leading k singular vectors matter; this also handles full_matrices=True.
        u, vt = self.U[:, :k], self.Vt[:k, :]
        smax = float(np.max(self.s)) if k else 0.0
        inv_s = np.zeros_like(self.s)
        keep = self.s > cutoff * smax
        inv_s[keep] = 1.0 / self.s[keep]
        y = u.conj().T @ b_arr
        y = inv_s[:, None] * y if y.ndim == 2 else inv_s * y
        return vt.conj().T @ y


class QR:
    """Reusable container for QR factors."""

    Q: Array
    R: Array
    shape: tuple[int, int]

    def __init__(self, a: ArrayLike, *, mode: Literal["reduced", "complete"] = "reduced") -> None:
        self.Q, self.R = linalg.qr(a, mode=mode)
        self.shape = (self.Q.shape[0], self.R.shape[1])

    def solve(self, b: ArrayLike) -> Array:
        """Solve ``A x = b`` for square ``A``, or the least-squares problem ``min ||A x - b||`` for
        tall ``A`` (``m > n``), from the QR factors of either ``mode``.

        ``A`` must have full column rank. Wide ``A`` (``m < n``) raises ``ValueError``: QR without
        column pivoting does not give the minimum-norm solution, so use ``SVD.solve`` instead.
        """
        b_arr = as_float64_or_complex128(b, "b")
        m, n = self.shape
        if b_arr.ndim not in (1, 2) or b_arr.shape[0] != m:
            raise ValueError(f"b must have shape ({m},) or ({m}, k)")
        if m < n:
            raise ValueError(
                f"QR.solve needs a square or tall matrix, got shape ({m}, {n}); "
                "use SVD.solve for the minimum-norm solution of an underdetermined system"
            )
        # mode="complete" returns Q (m, m) and R (m, n); only the leading n columns of Q and rows
        # of R take part (the rest of R is zero). R is upper triangular: back substitution.
        r: np.ndarray = np.ascontiguousarray(self.R[:n, :])
        return _factored_solve(
            lambda rhs: _core.solve_upper_triangular(r, rhs),
            np.iscomplexobj(r),
            self.Q[:, :n].conj().T @ b_arr,
        )


class LU:
    """Reusable LU factorization with partial pivoting, ``a[perm] = L @ U`` (see ``linalg.lu``).

    Factor once, then ``solve`` many right-hand sides; ``det`` and ``slogdet`` come for free.
    ``P``, ``L`` and ``U`` are built on access, as in ``linalg.lu`` (``a = P @ L @ U``).
    """

    shape: tuple[int, int]

    def __init__(self, a: ArrayLike, *, method: LapackMethod = "auto") -> None:
        arr = as_float64_or_complex128(a, "a")
        if arr.ndim != 2:
            raise ValueError("input must be a 2D array")
        self._complex = np.iscomplexobj(arr)
        self._impl: _core.DenseLU | _core.DenseLUComplex = (
            _core.DenseLUComplex(arr, method) if self._complex else _core.DenseLU(arr, method)
        )
        self.shape = self._impl.shape

    def solve(self, b: ArrayLike) -> Array:
        """Solve ``a x = b`` for square ``a``; ``b`` is ``(n,)`` or ``(n, k)``, real or complex.

        Raises ``numpy.linalg.LinAlgError`` if ``a`` is exactly singular (a zero pivot).
        """
        return _factored_solve(self._impl.solve, self._complex, b)

    def det(self) -> float | complex:
        return self._impl.det()

    def slogdet(self) -> SlogdetResult:
        """``(sign, logabsdet)`` of ``a``, as ``linalg.slogdet``."""
        return SlogdetResult(*self._impl.slogdet())

    @property
    def P(self) -> RealArray:
        return self._impl.factors(False, False)[0]

    @property
    def p(self) -> IndexArray:
        """Row indices with ``a = L[p] @ U`` (SciPy's ``p_indices`` convention)."""
        return self._impl.p()

    @property
    def L(self) -> Array:
        return self._impl.l()

    @property
    def U(self) -> Array:
        return self._impl.u()


class Cholesky:
    """Reusable Cholesky factorization of a symmetric (Hermitian) positive definite matrix.

    Reads the lower triangle (``upper=False``, factor ``L`` with ``a = L @ L.conj().T``) or the upper
    one (``upper=True``, factor ``U`` with ``a = U.conj().T @ U``); see ``linalg.cholesky``. Raises
    ``numpy.linalg.LinAlgError`` if ``a`` is not positive definite.
    """

    shape: tuple[int, int]
    upper: bool

    def __init__(self, a: ArrayLike, *, upper: bool = False, method: LapackMethod = "auto") -> None:
        arr = as_float64_or_complex128(a, "a")
        if arr.ndim != 2:
            raise ValueError("input must be a 2D array")
        self._complex = np.iscomplexobj(arr)
        self._impl: _core.DenseCholesky | _core.DenseCholeskyComplex = (
            _core.DenseCholeskyComplex(arr, upper, method) if self._complex else _core.DenseCholesky(arr, upper, method)
        )
        self.shape = self._impl.shape
        self.upper = upper

    def solve(self, b: ArrayLike) -> Array:
        """Solve ``a x = b``; ``b`` is ``(n,)`` or ``(n, k)``, real or complex."""
        return _factored_solve(self._impl.solve, self._complex, b)

    def logdet(self) -> float:
        """``log(det(a))``, from the factor's diagonal (``a`` is positive definite, so it is real)."""
        return self._impl.logdet()

    @property
    def L(self) -> Array:
        """The lower factor (``a = L @ L.conj().T``), whichever triangle was factored."""
        f = self._impl.factor()
        return f.conj().T.copy() if self.upper else f

    @property
    def U(self) -> Array:
        """The upper factor (``a = U.conj().T @ U``), whichever triangle was factored."""
        f = self._impl.factor()
        return f if self.upper else f.conj().T.copy()


# Same class as ``peigen.sparse.factorize`` returns; re-exported here for discoverability.
SparseFactorized = sparse.SparseFactorized
SparseCholesky = sparse.SparseCholesky
SparseLeastSquares = sparse.SparseLeastSquares
