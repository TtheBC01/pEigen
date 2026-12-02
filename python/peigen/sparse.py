"""Sparse matrix routines backed by Eigen.

Every routine takes real or complex matrices. Complex matrices (any complex SciPy dtype) are
computed in complex128; the routines that need a symmetric matrix need a Hermitian one instead.
A complex right-hand side with a real matrix is solved with the real factorization, its real and
imaginary parts as separate columns, so it costs about two real solves rather than one complex one.
"""

from __future__ import annotations

import warnings
from types import ModuleType
from typing import Any, Literal, SupportsIndex, TypedDict, cast, overload

import numpy as np

from . import _core
from ._utils import as_float64_or_complex128, as_real_columns, from_real_columns

from ._typing import (
    Array,
    ArrayLike,
    CholeskyMode,
    IndexArray,
    IterativeMethod,
    LeastSquaresMethod,
    Ordering,
    Preconditioner,
    RealArray,
    SolveMethod,
    SparseMatrix,
    Which,
)

class SolveStats(TypedDict):
    """The result of :func:`solve_stats`."""

    iterations: int
    error: float
    residual: float


def _require_scipy() -> ModuleType:
    try:
        import scipy.sparse as sp
    except ImportError as exc:  # pragma: no cover - exercised in tests
        raise ImportError(
            "Sparse routines require SciPy. Install with `pip install peigentux[sparse]`."
        ) from exc
    return sp


def _as_sparse(a: Any, name: str = "a") -> SparseMatrix:
    """``a`` as a SciPy sparse matrix (dense input is converted to CSC)."""
    sp = _require_scipy()
    if sp.issparse(a):
        return a
    return sp.csc_matrix(as_float64_or_complex128(a, name))


def _is_complex(a: SparseMatrix) -> bool:
    return bool(a.dtype.kind == "c")


def _real_scalar(value: Any, name: str) -> float:
    """``float(value)``, refusing a complex value (``float`` would drop a NumPy complex scalar's
    imaginary part with only a warning)."""
    if np.iscomplexobj(value):
        raise TypeError(f"{name} must be real, got {value!r}")
    return float(value)


class _Rhs:
    """A right-hand side ``b`` prepared for a real or complex matrix.

    ``array`` is 2-D: complex128 for a complex matrix (a real ``b`` is promoted), float64 for a
    real matrix and real ``b``, and for a real matrix with complex ``b`` the real and imaginary
    parts as interleaved real columns (``as_real_columns``), which the real solver handles as
    independent right-hand sides. :meth:`result` undoes both the interleaving and a 1-D ``b``.
    """

    def __init__(self, b: ArrayLike, matrix_is_complex: bool, name: str = "b") -> None:
        rhs = as_float64_or_complex128(b, name)
        if rhs.ndim not in (1, 2):
            raise ValueError("rhs must be a 1D or 2D array")
        self.squeezed = rhs.ndim == 1
        if self.squeezed:
            rhs = rhs[:, None]
        self.interleaved = not matrix_is_complex and np.iscomplexobj(rhs)
        if matrix_is_complex:
            self.array = np.ascontiguousarray(rhs, dtype=np.complex128)
        elif self.interleaved:
            self.array = as_real_columns(rhs)
        else:
            self.array = np.ascontiguousarray(rhs)

    def result(self, x: np.ndarray) -> Array:
        if self.interleaved:
            x = from_real_columns(x)
        return x[:, 0] if self.squeezed else x


def _warn_cg_ilu(method: str, preconditioner: str) -> None:
    if method == "cg" and preconditioner == "ilu":
        warnings.warn(
            "preconditioner='ilu' with method='cg' is deprecated and will be removed in pEigen 3.0: "
            "IncompleteLUT is not a symmetric preconditioner, so CG can fail to converge with it "
            "(even on a 2D Laplacian at the default ilu_fill_factor). "
            "Use preconditioner='ichol' (incomplete Cholesky) instead.",
            DeprecationWarning,
            stacklevel=3,
        )


def spmm(a: SparseMatrix, b: ArrayLike) -> Array:
    """Multiply sparse matrix `a` by dense 2-D matrix `b`; complex if either is."""
    a = _as_sparse(a)
    b = as_float64_or_complex128(b, "b")
    if b.ndim != 2:
        raise ValueError("b must be a 2D array")
    rhs = _Rhs(b, _is_complex(a))
    return rhs.result(_core.spmm(a, rhs.array))


def spspmm(a: SparseMatrix, b: SparseMatrix) -> SparseMatrix:
    """Multiply sparse matrix `a` by sparse matrix `b`; complex if either is."""
    return _core.spspmm(_as_sparse(a), _as_sparse(b, "b"))


def solve(
    a: SparseMatrix,
    b: ArrayLike,
    *,
    method: SolveMethod = "auto",
    tol: float = 1e-8,
    maxiter: SupportsIndex | None = None,
    preconditioner: Preconditioner = "none",
    ilu_fill_factor: SupportsIndex = 10,
    ilu_drop_tol: float = 1e-4,
    restart: SupportsIndex = 30,
) -> Array:
    """Solve sparse linear system a x = b.

    ``method`` is a direct solver, ``"auto"``/``"lu"`` (SparseLU) or ``"cholesky"`` (SimplicialLDLT;
    ``a`` must be symmetric, only its lower triangle is read), or an iterative one:

    * ``"cg"``: conjugate gradient, for symmetric positive definite ``a``.
    * ``"minres"``: MINRES, for symmetric ``a`` that may be indefinite (both triangles stored).
      For complex ``a`` it runs on the equivalent real symmetric system of twice the size, which
      takes the same number of iterations.
    * ``"gmres"``: restarted GMRES, for any nonsingular ``a``; ``restart`` sets the Krylov basis
      size between restarts (more converges in fewer iterations but stores more vectors).
    * ``"bicgstab"``: BiCGSTAB, for any nonsingular ``a`` (Eigen's default Jacobi scaling built in).

    For the iterative methods, ``tol`` is the target relative residual ``||b - a x|| / ||b||``.
    After the solver stops, the true residual is recomputed; if it misses ``tol`` (by more than a
    factor of 10) the solver restarts from its current iterate with its own stopping test
    tightened, and ``RuntimeError`` is raised if that doesn't recover. Iterative solves release
    the GIL. ``RuntimeError`` is also raised when ``maxiter`` is reached (default
    ``2 n``; for GMRES it counts inner iterations, not restart cycles).

    ``preconditioner`` is ``"none"`` or, depending on ``method``:

    * cg: ``"jacobi"`` (diagonal) or ``"ichol"`` (incomplete Cholesky). ``"ilu"`` is deprecated
      for CG because IncompleteLUT is not symmetric.
    * minres: ``"jacobi"``, scaled by ``1 / |a_ii|`` so it stays positive definite (MINRES needs
      that) when the diagonal has negative entries.
    * gmres: ``"jacobi"`` or ``"ilu"`` (IncompleteLUT, tuned by ``ilu_fill_factor`` and
      ``ilu_drop_tol``).

    For complex ``a``, "symmetric" means Hermitian throughout. A complex ``b`` with a real ``a`` is
    solved as its real and imaginary parts, so for the iterative methods ``tol`` applies to each
    part relative to its own norm.
    """
    a = _as_sparse(a)
    if method == "cholesky":
        if preconditioner != "none":
            raise ValueError("preconditioner applies only to the iterative methods (cg, minres, gmres)")
        return SparseCholesky(a).solve(b)
    _warn_cg_ilu(method, preconditioner)
    rhs = _Rhs(b, _is_complex(a))
    x = _core.sparse_solve(
        a,
        rhs.array,
        method,
        tol,
        0 if maxiter is None else maxiter,
        preconditioner,
        ilu_fill_factor,
        ilu_drop_tol,
        int(restart),
    )
    return rhs.result(x)


def solve_stats(
    a: SparseMatrix,
    b: ArrayLike,
    *,
    method: IterativeMethod = "cg",
    tol: float = 1e-8,
    maxiter: SupportsIndex | None = None,
    preconditioner: Preconditioner = "none",
    ilu_fill_factor: SupportsIndex = 10,
    ilu_drop_tol: float = 1e-4,
    restart: SupportsIndex = 30,
) -> SolveStats:
    """Run an iterative solve and return ``{"iterations", "error", "residual"}``.

    ``method`` is ``"cg"``, ``"minres"``, ``"gmres"`` or ``"bicgstab"``. ``iterations`` counts all
    iterations (including any restart), ``error`` is the solver's own residual estimate (for GMRES
    with a preconditioner, of the preconditioned residual) and ``residual`` is the true relative
    residual ``||b - a x|| / ||b||``. Takes the same arguments as :func:`solve` and raises
    ``RuntimeError`` in the same cases. A complex ``b`` with a real ``a`` runs one complex solve.
    """
    a = _as_sparse(a)
    _warn_cg_ilu(method, preconditioner)
    b_arr = as_float64_or_complex128(b, "b")
    if np.iscomplexobj(b_arr) and not _is_complex(a):
        a = a.astype(np.complex128)
    rhs = _Rhs(b_arr, _is_complex(a))
    if not rhs.squeezed and rhs.array.shape[1] != 1:
        raise ValueError("solve_stats requires a single RHS column")
    stats = _core.sparse_solve_stats(
        a,
        rhs.array,
        method,
        tol,
        0 if maxiter is None else maxiter,
        preconditioner,
        ilu_fill_factor,
        ilu_drop_tol,
        int(restart),
    )
    return cast("SolveStats", stats)


class SparseFactorized:
    """Reusable sparse LU factorization (Eigen ``SparseLU``).

    Factorizes ``a`` once; :meth:`solve` can then be called many times with different right-hand
    sides. ``b`` may be 1D (returns 1D) or 2D with one system per column (returns 2D).
    """

    def __init__(self, a: SparseMatrix, *, method: Literal["auto"] = "auto") -> None:
        if method != "auto":
            raise ValueError("only method='auto' is currently supported")
        a = _as_sparse(a)
        self._complex = _is_complex(a)
        self._impl = _core.sparse_factorize(a)

    @property
    def shape(self) -> tuple[int, int]:
        return self._impl.shape

    @property
    def dtype(self) -> np.dtype[np.float64 | np.complex128]:
        """``complex128`` if the factored matrix is complex, else ``float64``."""
        return np.dtype(np.complex128 if self._complex else np.float64)

    def solve(self, b: ArrayLike) -> Array:
        """Solve ``a x = b``; ``b`` may be 1D or 2D (one system per column)."""
        rhs = _Rhs(b, self._complex)
        return rhs.result(self._impl.solve(rhs.array))


def factorize(a: SparseMatrix, *, method: Literal["auto"] = "auto") -> SparseFactorized:
    """Factorize sparse matrix and return reusable solver object."""
    return SparseFactorized(a, method=method)


class SparseCholesky:
    """Reusable sparse factorization of a symmetric matrix (Eigen ``SimplicialLDLT/LLT`` or
    ``MultifrontalLDLT``).

    Computes ``P (A + shift*I) P^T = L D L^T`` (``mode="ldlt"``, default) or ``= L L^T``
    (``mode="llt"``) with a fill-reducing permutation ``P`` (``ordering="amd"``, default, or
    ``"natural"``). Only one triangle of ``a`` is read (``lower=True`` reads the lower triangle), so
    passing just that triangle is fine.

    ``mode="multifrontal"`` (experimental) factors the matrix as a tree of dense frontal matrices
    with level-3 updates, which is much faster on high-fill problems such as 3D meshes. ``D`` has
    1x1 and 2x2 blocks chosen by threshold pivoting, so it is also stable on symmetric *indefinite*
    matrices (e.g. KKT / saddle-point systems). Its ``P`` also depends on the values, and
    ``factor_nnz`` includes explicit zeros of merged fronts. The first solve with several
    right-hand sides after each factorization builds a supernodal copy of ``L`` for a blocked
    kernel (a one-time cost of roughly a third to two thirds of the factorization, plus the memory
    of a second ``L``); later many-RHS solves reuse it. Single-RHS solves never build it.

    ``mode="llt"`` requires ``A + shift*I`` to be positive definite. ``mode="ldlt"`` also factorizes
    some indefinite matrices, but it does not pivot for stability, so it is only reliable for
    symmetric positive (or negative) definite matrices; use ``mode="multifrontal"`` for indefinite
    input.

    A complex ``a`` must be Hermitian, and the factorization is ``L D L^H`` (``L L^H``) with ``D``
    real (2x2 blocks ``[[d1, conj(s)], [s, d2]]`` for ``"multifrontal"``); ``shift`` stays real.
    Since one triangle is read, a complex *symmetric* (non-Hermitian) ``a`` would be factored as a
    different matrix: ``ValueError`` is raised when its diagonal is not real, but one with a real
    diagonal is not detected. Use :func:`factorize` (LU) for complex symmetric matrices.
    With ``lower=False`` the upper triangle is read (as the lower triangle of ``a^H``).

    The factors themselves are available as :meth:`L`, :meth:`D` and :meth:`P`.

    Raises ``numpy.linalg.LinAlgError`` if the factorization breaks down (LLT on a matrix that is
    not positive definite, or a zero or non-finite pivot).
    """

    def __init__(
        self,
        a: SparseMatrix,
        *,
        mode: CholeskyMode = "ldlt",
        ordering: Ordering = "amd",
        lower: bool = True,
        shift: float = 0.0,
    ) -> None:
        self._lower = bool(lower)
        a = _as_sparse(a)
        self._complex = _is_complex(a)
        cls = _core.SparseCholeskyComplex if self._complex else _core.SparseCholesky
        self._impl: _core.SparseCholesky | _core.SparseCholeskyComplex = cls(
            self._prepare(a), mode, ordering, _real_scalar(shift, "shift")
        )

    def _prepare(self, a: SparseMatrix) -> SparseMatrix:
        a = _as_sparse(a)
        if _is_complex(a) and not self._complex:
            raise TypeError("a is complex but this factorization is real; create a new one with cholesky()")
        # Eigen reads the lower triangle; the upper triangle of a Hermitian A is the lower triangle
        # of A^H (A^T for real A).
        if self._lower:
            return a
        return a.T.conj() if _is_complex(a) else a.T

    @property
    def dtype(self) -> np.dtype[np.float64 | np.complex128]:
        """``complex128`` if the factored matrix is complex, else ``float64``."""
        return np.dtype(np.complex128 if self._complex else np.float64)

    @property
    def shape(self) -> tuple[int, int]:
        return self._impl.shape

    @property
    def mode(self) -> str:
        return self._impl.mode

    @property
    def ordering(self) -> str:
        return self._impl.ordering

    @property
    def shift(self) -> float:
        return self._impl.shift

    @property
    def factor_nnz(self) -> int:
        """Number of stored nonzeros in the factor ``L`` (a measure of fill-in)."""
        return int(self._impl.factor_nnz)

    @property
    def inertia(self) -> tuple[int, int, int]:
        """``(positive, negative, zero)`` eigenvalue counts of ``A + shift*I``, read off the pivots of
        ``D`` (Sylvester's law of inertia)."""
        positive, negative, zero = (int(v) for v in self._impl.inertia)
        return positive, negative, zero

    def L(self) -> SparseMatrix:
        """The lower-triangular factor ``L`` as a SciPy CSC matrix, in pivot order.

        With ``p = self.P()`` and ``As = A + shift*I``: ``As[p][:, p] == L @ D @ L.T`` (``L.conj().T``
        for complex ``A``). ``L`` has its
        diagonal stored: unit for ``"ldlt"`` and ``"multifrontal"``, positive for ``"llt"``. For
        ``"multifrontal"`` it keeps the explicit zeros of merged fronts. Built on each call (O(nnz)).
        """
        return self._impl.L()

    def D(self) -> SparseMatrix:
        """The middle factor ``D`` as a SciPy CSC matrix (see :meth:`L`).

        Diagonal for ``"ldlt"``; block diagonal with 1x1 and 2x2 blocks for ``"multifrontal"``; the
        identity for ``"llt"`` (where ``As[p][:, p] == L @ L.T``).
        """
        return self._impl.D()

    def P(self) -> IndexArray:
        """The fill-reducing permutation as an index array ``p`` (pivot ``k`` is row ``p[k]``).

        ``As[p][:, p] == L @ D @ L.T`` (``L.conj().T`` for complex ``A``), the convention of
        scikit-sparse's ``Factor.P()``. For
        ``ordering="natural"`` it is ``arange(n)`` unless ``"multifrontal"`` delayed pivots.

        To sample ``x ~ N(0, As^{-1})`` for a real positive definite ``As`` (a GMRF precision
        matrix), solve ``L.T y = D^{-1/2} z`` with ``z ~ N(0, I)`` and scatter: ``x[p] = y``.
        """
        return self._impl.P()

    def solve(self, b: ArrayLike) -> Array:
        """Solve ``(A + shift*I) x = b``; ``b`` may be 1D or 2D (one system per column)."""
        rhs = _Rhs(b, self._complex)
        return rhs.result(self._impl.solve(rhs.array))

    def refactorize(self, a: SparseMatrix, *, shift: float | None = None) -> SparseCholesky:
        """Recompute the numeric factorization for new values with the *same* sparsity pattern.

        Reuses the symbolic analysis (ordering and elimination tree), which is typically much
        cheaper than a fresh :func:`cholesky`. ``shift=None`` keeps the current shift. Raises
        ``ValueError`` if the sparsity pattern differs from the original matrix, and ``TypeError``
        for a complex ``a`` when the original was real.
        """
        self._impl.refactorize(self._prepare(a), None if shift is None else _real_scalar(shift, "shift"))
        return self

    def slogdet(self) -> tuple[float, float]:
        """Return ``(sign, logabsdet)`` of ``A + shift*I``, like :func:`numpy.linalg.slogdet`.

        The determinant of a Hermitian matrix is real, so ``sign`` is ``-1.0``, ``0.0`` or ``1.0``
        for complex ``A`` too."""
        sign, logabsdet = self._impl.slogdet()
        return float(sign), float(logabsdet)

    def logdet(self) -> float:
        """Return ``log(det(A + shift*I))``; raises ``ValueError`` if the determinant is not positive."""
        sign, logabsdet = self.slogdet()
        if sign <= 0:
            raise ValueError("determinant is not positive; use slogdet()")
        return logabsdet


def cholesky(
    a: SparseMatrix,
    *,
    mode: CholeskyMode = "ldlt",
    ordering: Ordering = "amd",
    lower: bool = True,
    shift: float = 0.0,
) -> SparseCholesky:
    """Factorize a sparse symmetric matrix; see :class:`SparseCholesky`."""
    return SparseCholesky(a, mode=mode, ordering=ordering, lower=lower, shift=shift)


class SparseLeastSquares:
    """Reusable sparse least-squares solver: minimizes ``||A x - b||^2 + damp^2 ||x||^2``.

    Factorizes ``a`` (``m x n``, any SciPy sparse format) once; :meth:`solve` then handles any
    number of right-hand sides. ``method`` picks the factorization:

    - ``"augmented"`` (default): multifrontal LDL^T (Eigen ``MultifrontalLDLT``) of the symmetric
      indefinite system ``[[alpha*I, A], [A^T, -(damp^2/alpha)*I]] [r/alpha; x] = [b; 0]`` with
      ``alpha = max|a_ij|``. Never forms ``A^T A``, so a few dense rows (a constraint that touches
      every unknown) stay cheap.
    - ``"normal"``: sparse Cholesky (Eigen ``SimplicialLDLT``) of ``A^T A + damp^2 I``. About as fast
      as ``"augmented"`` on problems whose rows are all short, but one dense row makes ``A^T A``
      dense.
    - ``"qr"``: sparse Householder QR (Eigen ``SparseQR``) of ``A``, or of ``[A; damp*I]``. pEigen
      permutes the rows so that every column is pivoted on a row with an entry in it (Eigen's
      SparseQR fills in almost completely without that). It works on ``A`` directly, so it stays
      accurate beyond the conditioning limit of the other two methods, and it is the only method
      that accepts a rank-deficient ``A`` with ``damp=0``. It is much slower (40-120x in our tests,
      growing with size) and loses accuracy when row scales differ by many orders of magnitude.

    ``"augmented"`` and ``"normal"`` square the condition number in their factorization, so
    :meth:`solve` applies iterative refinement (residuals computed from ``A`` itself), which brings
    them to the accuracy of a dense QR solve while ``cond(A)`` is below roughly ``1e7``. Beyond that
    refinement cannot converge and :meth:`solve` raises ``numpy.linalg.LinAlgError``; use
    ``method="qr"`` or a positive ``damp``. They also raise ``LinAlgError`` at construction if ``A``
    is rank deficient (including wide ``A``, ``m < n``) and ``damp == 0``.

    With ``method="qr"`` and a rank-deficient ``A``, :meth:`solve` returns a basic solution (one
    with ``n - rank`` entries set to zero), not the minimum-norm one; use
    :meth:`peigen.decomp.SVD.solve` or ``damp > 0`` for that.

    A complex ``A`` uses ``A^H`` wherever ``A^T`` appears above; ``damp`` stays real.
    """

    def __init__(self, a: SparseMatrix, *, method: LeastSquaresMethod = "augmented", damp: float = 0.0) -> None:
        a = _as_sparse(a)
        self._complex = _is_complex(a)
        cls = _core.SparseLeastSquaresComplex if self._complex else _core.SparseLeastSquares
        self._impl: _core.SparseLeastSquares | _core.SparseLeastSquaresComplex = cls(
            a, method, _real_scalar(damp, "damp"), 0.0
        )

    @property
    def dtype(self) -> np.dtype[np.float64 | np.complex128]:
        """``complex128`` if ``A`` is complex, else ``float64``."""
        return np.dtype(np.complex128 if self._complex else np.float64)

    @property
    def shape(self) -> tuple[int, int]:
        return self._impl.shape

    @property
    def method(self) -> str:
        return self._impl.method

    @property
    def damp(self) -> float:
        return self._impl.damp

    @property
    def factor_nnz(self) -> int:
        """Stored nonzeros of the factor: ``L`` for ``"augmented"`` and ``"normal"``, ``R`` for ``"qr"``."""
        return int(self._impl.factor_nnz)

    @property
    def rank(self) -> int | None:
        """Numerical rank of ``A`` (or ``[A; damp*I]``) found by ``method="qr"``; ``None`` for the
        other methods, which require full rank (or ``damp > 0``)."""
        rank = self._impl.rank
        return None if rank is None else int(rank)

    def solve(self, b: ArrayLike, *, refine: bool = True) -> Array:
        """Return ``x`` minimizing ``||A x - b||^2 + damp^2 ||x||^2``.

        ``b`` has shape ``(m,)`` (returns ``(n,)``) or ``(m, k)`` (returns ``(n, k)``, one problem
        per column). ``refine=False`` skips iterative refinement for ``"augmented"`` and
        ``"normal"``: fewer solves, but the accuracy of the plain factorization (errors near
        ``cond(A)^2 * eps``) and no ill-conditioning check. ``"qr"`` never refines.
        """
        rhs = _Rhs(b, self._complex)
        return rhs.result(self._impl.solve(rhs.array, bool(refine)))


def lstsq(
    a: SparseMatrix, b: ArrayLike, *, method: LeastSquaresMethod = "augmented", damp: float = 0.0, refine: bool = True
) -> Array:
    """Solve the sparse least-squares problem ``min ||a x - b||^2 + damp^2 ||x||^2``.

    One-shot form of :class:`SparseLeastSquares` (see it for ``method``, ``damp`` and errors).
    """
    return SparseLeastSquares(a, method=method, damp=damp).solve(b, refine=refine)


@overload
def eigsh(
    a: SparseMatrix,
    k: SupportsIndex = 6,
    M: SparseMatrix | None = None,
    sigma: float | None = None,
    which: Which = "LM",
    v0: ArrayLike | None = None,
    ncv: SupportsIndex | None = None,
    maxiter: SupportsIndex | None = None,
    tol: float = 0.0,
    return_eigenvectors: Literal[True] = True,
) -> tuple[RealArray, Array]: ...
@overload
def eigsh(
    a: SparseMatrix,
    k: SupportsIndex = 6,
    M: SparseMatrix | None = None,
    sigma: float | None = None,
    which: Which = "LM",
    v0: ArrayLike | None = None,
    ncv: SupportsIndex | None = None,
    maxiter: SupportsIndex | None = None,
    tol: float = 0.0,
    *,
    return_eigenvectors: Literal[False],
) -> RealArray: ...
@overload
def eigsh(
    a: SparseMatrix,
    k: SupportsIndex = 6,
    M: SparseMatrix | None = None,
    sigma: float | None = None,
    which: Which = "LM",
    v0: ArrayLike | None = None,
    ncv: SupportsIndex | None = None,
    maxiter: SupportsIndex | None = None,
    tol: float = 0.0,
    return_eigenvectors: bool = True,
) -> tuple[RealArray, Array] | RealArray: ...
def eigsh(
    a: SparseMatrix,
    k: SupportsIndex = 6,
    M: SparseMatrix | None = None,
    sigma: float | None = None,
    which: Which = "LM",
    v0: ArrayLike | None = None,
    ncv: SupportsIndex | None = None,
    maxiter: SupportsIndex | None = None,
    tol: float = 0.0,
    return_eigenvectors: bool = True,
) -> tuple[RealArray, Array] | RealArray:
    """``k`` eigenvalues and eigenvectors of a sparse symmetric (or Hermitian) matrix, as
    ``scipy.sparse.linalg.eigsh``.

    Solves ``a x = lambda x``, or the generalized problem ``a x = lambda M x`` for symmetric
    positive definite ``M``, with a thick-restart Lanczos method. ``a`` (and ``M``) must be
    symmetric with both triangles stored; this is checked. If ``a``, ``M`` or ``v0`` is complex the
    problem is solved in complex arithmetic: ``a`` and ``M`` must then be Hermitian, the
    eigenvalues are real and the eigenvectors complex.

    ``which`` picks the eigenvalues: ``"LM"`` (largest magnitude, the default), ``"SM"``
    (smallest magnitude), ``"LA"`` / ``"SA"`` (largest / smallest algebraic) or ``"BE"`` (both
    ends). With ``sigma``, Lanczos runs on the shift-invert operator ``(a - sigma M)^-1`` (``M``
    or the identity), factored once with the multifrontal LDL^T, and ``which`` applies to
    ``1 / (lambda - sigma)``, as in SciPy: the default ``"LM"`` returns the ``k`` eigenvalues
    nearest ``sigma``. Use ``sigma`` for the smallest or interior eigenvalues; ``which="SM"``
    without it converges very slowly. ``a - sigma M`` may be indefinite, but not singular.

    Returns ``(w, v)``: eigenvalues ``w`` in ascending order and eigenvectors as the columns of
    ``v`` (orthonormal, or ``M``-orthonormal), or only ``w`` with ``return_eigenvectors=False``.

    ``ncv`` is the Lanczos basis size (default ``min(n, max(2k + 1, 20))``, ``k < ncv <= n``),
    ``maxiter`` the number of restarts (default ``10 n``), and ``tol`` the relative accuracy of
    each Ritz pair (``0``: machine precision). ``v0`` sets the starting vector; without it a fixed
    seed is used, so results are reproducible. Raises ``numpy.linalg.LinAlgError`` if Lanczos does
    not converge, if ``a - sigma M`` is singular, or if ``M`` is not positive definite. Without
    ``sigma`` that is checked exactly (``M`` is factored); with ``sigma``, ``M`` may be singular
    (semidefinite) and is rejected on a negative diagonal entry or any ``x`` with ``x^T M x < 0``.
    """
    a = _as_sparse(a)
    if M is not None:
        M = _as_sparse(M, "M")
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"a must be a square matrix, got shape {a.shape}")
    n = a.shape[0]
    k = int(k)
    basis = min(n, max(2 * k + 1, 20)) if ncv is None else ncv
    restarts = min(10 * n, 2**31 - 1) if maxiter is None else maxiter
    start = None if v0 is None else np.ascontiguousarray(as_float64_or_complex128(v0, "v0"))
    return _core.eigsh(
        a,
        M,
        None if sigma is None else _real_scalar(sigma, "sigma"),
        k,
        which,
        start,
        int(basis),
        int(restarts),
        _real_scalar(tol, "tol"),
        bool(return_eigenvectors),
    )


def to_dense(a: SparseMatrix) -> Array:
    """Convert sparse matrix to a dense ndarray: complex128 if ``a`` is complex, else float64."""
    return as_float64_or_complex128(a.toarray())


def from_coo(data: ArrayLike, row: ArrayLike, col: ArrayLike, shape: tuple[int, int]) -> SparseMatrix:
    """Build sparse matrix from COO inputs."""
    sp = _require_scipy()
    return sp.coo_matrix((data, (row, col)), shape=shape).tocsc()
