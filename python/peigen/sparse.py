"""Sparse matrix routines backed by Eigen."""

from __future__ import annotations

import warnings

import numpy as np

from . import _core
from ._utils import as_real_float64


def _require_scipy():
    try:
        import scipy.sparse as sp
    except ImportError as exc:  # pragma: no cover - exercised in tests
        raise ImportError(
            "Sparse routines require SciPy. Install with `pip install peigentux[sparse]`."
        ) from exc
    return sp


def _as_2d_rhs(b):
    rhs = np.ascontiguousarray(as_real_float64(b, "b"))
    if rhs.ndim == 1:
        return rhs[:, None], True
    if rhs.ndim == 2:
        return rhs, False
    raise ValueError("rhs must be a 1D or 2D array")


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


def spmm(a, b):
    """Multiply sparse matrix `a` by dense matrix `b`."""
    sp = _require_scipy()
    if not sp.issparse(a):
        a = sp.csc_matrix(a)
    return _core.spmm(a, as_real_float64(b, "b"))


def spspmm(a, b):
    """Multiply sparse matrix `a` by sparse matrix `b`."""
    sp = _require_scipy()
    if not sp.issparse(a):
        a = sp.csc_matrix(a)
    if not sp.issparse(b):
        b = sp.csc_matrix(b)
    return _core.spspmm(a, b)


def solve(
    a,
    b,
    *,
    method: str = "auto",
    tol: float = 1e-8,
    maxiter: int | None = None,
    preconditioner: str = "none",
    ilu_fill_factor: int = 10,
    ilu_drop_tol: float = 1e-4,
    restart: int = 30,
):
    """Solve sparse linear system a x = b.

    ``method`` is a direct solver, ``"auto"``/``"lu"`` (SparseLU) or ``"cholesky"`` (SimplicialLDLT;
    ``a`` must be symmetric, only its lower triangle is read), or an iterative one:

    * ``"cg"``: conjugate gradient, for symmetric positive definite ``a``.
    * ``"minres"``: MINRES, for symmetric ``a`` that may be indefinite (both triangles stored).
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
    """
    sp = _require_scipy()
    if not sp.issparse(a):
        a = sp.csc_matrix(a)
    if method == "cholesky":
        if preconditioner != "none":
            raise ValueError("preconditioner applies only to the iterative methods (cg, minres, gmres)")
        return SparseCholesky(a).solve(b)
    _warn_cg_ilu(method, preconditioner)
    rhs, squeezed = _as_2d_rhs(b)
    x = _core.sparse_solve(
        a,
        rhs,
        method,
        tol,
        0 if maxiter is None else maxiter,
        preconditioner,
        ilu_fill_factor,
        ilu_drop_tol,
        int(restart),
    )
    return x[:, 0] if squeezed else x


def solve_stats(
    a,
    b,
    *,
    method: str = "cg",
    tol: float = 1e-8,
    maxiter: int | None = None,
    preconditioner: str = "none",
    ilu_fill_factor: int = 10,
    ilu_drop_tol: float = 1e-4,
    restart: int = 30,
):
    """Run an iterative solve and return ``{"iterations", "error", "residual"}``.

    ``method`` is ``"cg"``, ``"minres"``, ``"gmres"`` or ``"bicgstab"``. ``iterations`` counts all
    iterations (including any restart), ``error`` is the solver's own residual estimate (for GMRES
    with a preconditioner, of the preconditioned residual) and ``residual`` is the true relative
    residual ``||b - a x|| / ||b||``. Takes the same arguments as :func:`solve` and raises
    ``RuntimeError`` in the same cases.
    """
    sp = _require_scipy()
    if not sp.issparse(a):
        a = sp.csc_matrix(a)
    _warn_cg_ilu(method, preconditioner)
    rhs, squeezed = _as_2d_rhs(b)
    if not squeezed and rhs.shape[1] != 1:
        raise ValueError("solve_stats requires a single RHS column")
    return _core.sparse_solve_stats(
        a,
        rhs,
        method,
        tol,
        0 if maxiter is None else maxiter,
        preconditioner,
        ilu_fill_factor,
        ilu_drop_tol,
        int(restart),
    )


class SparseFactorized:
    """Reusable sparse LU factorization (Eigen ``SparseLU``).

    Factorizes ``a`` once; :meth:`solve` can then be called many times with different right-hand
    sides. ``b`` may be 1D (returns 1D) or 2D with one system per column (returns 2D).
    """

    def __init__(self, a, *, method: str = "auto"):
        if method != "auto":
            raise ValueError("only method='auto' is currently supported")
        sp = _require_scipy()
        if not sp.issparse(a):
            a = sp.csc_matrix(a)
        self._impl = _core.sparse_factorize(a)

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self._impl.shape)

    def solve(self, b):
        rhs, squeezed = _as_2d_rhs(b)
        x = self._impl.solve(rhs)
        return x[:, 0] if squeezed else x


def factorize(a, *, method: str = "auto") -> SparseFactorized:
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

    The factors themselves are available as :meth:`L`, :meth:`D` and :meth:`P`.

    Raises ``numpy.linalg.LinAlgError`` if the factorization breaks down (LLT on a matrix that is
    not positive definite, or a zero or non-finite pivot).
    """

    def __init__(self, a, *, mode: str = "ldlt", ordering: str = "amd", lower: bool = True, shift: float = 0.0):
        self._lower = bool(lower)
        self._impl = _core.SparseCholesky(self._prepare(a), mode, ordering, float(shift))

    def _prepare(self, a):
        sp = _require_scipy()
        if not sp.issparse(a):
            a = sp.csc_matrix(a)
        # Eigen reads the lower triangle; the upper triangle of A is the lower triangle of A.T.
        return a if self._lower else a.T

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self._impl.shape)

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
        return tuple(int(v) for v in self._impl.inertia)

    def L(self):
        """The lower-triangular factor ``L`` as a SciPy CSC matrix, in pivot order.

        With ``p = self.P()`` and ``As = A + shift*I``: ``As[p][:, p] == L @ D @ L.T``. ``L`` has its
        diagonal stored: unit for ``"ldlt"`` and ``"multifrontal"``, positive for ``"llt"``. For
        ``"multifrontal"`` it keeps the explicit zeros of merged fronts. Built on each call (O(nnz)).
        """
        return self._impl.L()

    def D(self):
        """The middle factor ``D`` as a SciPy CSC matrix (see :meth:`L`).

        Diagonal for ``"ldlt"``; block diagonal with 1x1 and 2x2 blocks for ``"multifrontal"``; the
        identity for ``"llt"`` (where ``As[p][:, p] == L @ L.T``).
        """
        return self._impl.D()

    def P(self):
        """The fill-reducing permutation as an index array ``p`` (pivot ``k`` is row ``p[k]``).

        ``As[p][:, p] == L @ D @ L.T``, the convention of scikit-sparse's ``Factor.P()``. For
        ``ordering="natural"`` it is ``arange(n)`` unless ``"multifrontal"`` delayed pivots.

        To sample ``x ~ N(0, As^{-1})`` for a positive definite ``As`` (a GMRF precision matrix),
        solve ``L.T y = D^{-1/2} z`` with ``z ~ N(0, I)`` and scatter: ``x[p] = y``.
        """
        return self._impl.P()

    def solve(self, b):
        """Solve ``(A + shift*I) x = b``; ``b`` may be 1D or 2D (one system per column)."""
        rhs = as_real_float64(b, "b")
        if rhs.ndim == 1:
            return self._impl.solve(rhs[:, None])[:, 0]
        if rhs.ndim == 2:
            return self._impl.solve(rhs)
        raise ValueError("rhs must be a 1D or 2D array")

    def refactorize(self, a, *, shift: float | None = None) -> "SparseCholesky":
        """Recompute the numeric factorization for new values with the *same* sparsity pattern.

        Reuses the symbolic analysis (ordering and elimination tree), which is typically much
        cheaper than a fresh :func:`cholesky`. ``shift=None`` keeps the current shift. Raises
        ``ValueError`` if the sparsity pattern differs from the original matrix.
        """
        self._impl.refactorize(self._prepare(a), None if shift is None else float(shift))
        return self

    def slogdet(self) -> tuple[float, float]:
        """Return ``(sign, logabsdet)`` of ``A + shift*I``, like :func:`numpy.linalg.slogdet`."""
        return tuple(self._impl.slogdet())

    def logdet(self) -> float:
        """Return ``log(det(A + shift*I))``; raises ``ValueError`` if the determinant is not positive."""
        sign, logabsdet = self.slogdet()
        if sign <= 0:
            raise ValueError("determinant is not positive; use slogdet()")
        return logabsdet


def cholesky(a, *, mode: str = "ldlt", ordering: str = "amd", lower: bool = True, shift: float = 0.0) -> SparseCholesky:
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
    """

    def __init__(self, a, *, method: str = "augmented", damp: float = 0.0):
        sp = _require_scipy()
        if not sp.issparse(a):
            a = sp.csc_matrix(a)
        self._impl = _core.SparseLeastSquares(a, method, float(damp), 0.0)

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self._impl.shape)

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
        return self._impl.rank

    def solve(self, b, *, refine: bool = True):
        """Return ``x`` minimizing ``||A x - b||^2 + damp^2 ||x||^2``.

        ``b`` has shape ``(m,)`` (returns ``(n,)``) or ``(m, k)`` (returns ``(n, k)``, one problem
        per column). ``refine=False`` skips iterative refinement for ``"augmented"`` and
        ``"normal"``: fewer solves, but the accuracy of the plain factorization (errors near
        ``cond(A)^2 * eps``) and no ill-conditioning check. ``"qr"`` never refines.
        """
        rhs, squeezed = _as_2d_rhs(b)
        x = self._impl.solve(rhs, bool(refine))
        return x[:, 0] if squeezed else x


def lstsq(a, b, *, method: str = "augmented", damp: float = 0.0, refine: bool = True):
    """Solve the sparse least-squares problem ``min ||a x - b||^2 + damp^2 ||x||^2``.

    One-shot form of :class:`SparseLeastSquares` (see it for ``method``, ``damp`` and errors).
    """
    return SparseLeastSquares(a, method=method, damp=damp).solve(b, refine=refine)


def eigsh(
    a,
    k: int = 6,
    M=None,
    sigma: float | None = None,
    which: str = "LM",
    v0=None,
    ncv: int | None = None,
    maxiter: int | None = None,
    tol: float = 0.0,
    return_eigenvectors: bool = True,
):
    """``k`` eigenvalues and eigenvectors of a sparse symmetric matrix, as ``scipy.sparse.linalg.eigsh``.

    Solves ``a x = lambda x``, or the generalized problem ``a x = lambda M x`` for symmetric
    positive definite ``M``, with a thick-restart Lanczos method. ``a`` (and ``M``) must be
    symmetric with both triangles stored; this is checked.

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
    sp = _require_scipy()
    if not sp.issparse(a):
        a = sp.csc_matrix(as_real_float64(a, "a"))
    if M is not None and not sp.issparse(M):
        M = sp.csc_matrix(as_real_float64(M, "M"))
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"a must be a square matrix, got shape {a.shape}")
    n = a.shape[0]
    k = int(k)
    if ncv is None:
        ncv = min(n, max(2 * k + 1, 20))
    if maxiter is None:
        maxiter = min(10 * n, 2**31 - 1)
    if v0 is not None:
        v0 = np.ascontiguousarray(as_real_float64(v0, "v0"))
    return _core.eigsh(
        a,
        M,
        None if sigma is None else float(sigma),
        k,
        which,
        v0,
        int(ncv),
        int(maxiter),
        float(tol),
        bool(return_eigenvectors),
    )


def to_dense(a):
    """Convert sparse matrix to dense ndarray."""
    return np.asarray(a.toarray(), dtype=np.float64)


def from_coo(data, row, col, shape):
    """Build sparse matrix from COO inputs."""
    sp = _require_scipy()
    return sp.coo_matrix((data, (row, col)), shape=shape).tocsc()
