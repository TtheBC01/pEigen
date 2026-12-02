"""Static checks of pEigen's public annotations, run by mypy and pyright (not by pytest).

Each ``assert_type`` pins the type a checker infers for a call, so a change to an overload or a
return annotation shows up here. The ``# type: ignore`` / ``# pyright: ignore`` lines are calls
that must be rejected: both checkers report an ignore comment that is not needed.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from typing_extensions import assert_type

import peigen
from peigen import decomp, linalg, sparse

Array = NDArray[np.float64 | np.complex128]
RealArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]
IndexArray = NDArray[np.int64]

a = np.eye(3)
b = np.ones(3)
nested = [[2.0, 1.0], [1.0, 2.0]]

# Inputs: anything array-like (arrays, nested lists, objects with __array__).
assert_type(linalg.solve(a, b), Array)
assert_type(linalg.solve(nested, [1.0, 2.0]), Array)
assert_type(linalg.matmul(a, a), Array)
assert_type(linalg.inv(a), Array)
assert_type(linalg.pinv(a, rcond=1e-12), Array)
assert_type(linalg.cholesky(a, upper=True), Array)

# Results whose dtype does not depend on the input.
assert_type(linalg.eigvals(a), ComplexArray)
assert_type(linalg.eig(a), linalg.EigResult)
assert_type(linalg.eig(a).eigenvalues, ComplexArray)
assert_type(linalg.eighvals(a), RealArray)
assert_type(linalg.eigvalsh(a, a, type=2), RealArray)
assert_type(linalg.svd(a), tuple[Array, RealArray, Array])
assert_type(linalg.lstsq(a, b), tuple[Array, RealArray, int, RealArray])
assert_type(linalg.det(a), float | complex)
assert_type(linalg.slogdet(a), linalg.SlogdetResult)
assert_type(linalg.slogdet(a).logabsdet, float)
assert_type(linalg.qr(a, mode="complete"), tuple[Array, Array])

# Overloads on flags.
assert_type(linalg.eigh(a), tuple[RealArray, Array])
assert_type(linalg.eigh(a, a, type=3), tuple[RealArray, Array])
kind: int = 2
assert_type(linalg.eigh(a, a, type=kind), tuple[RealArray, Array])
assert_type(linalg.eigh(a, a, type=np.int64(2)), tuple[RealArray, Array])
assert_type(linalg.eigh(a, eigenvectors=False), RealArray)
flag: bool = bool(b[0])
assert_type(linalg.eigh(a, eigenvectors=flag), tuple[RealArray, Array] | RealArray)

assert_type(linalg.lu(a), tuple[RealArray, Array, Array])
assert_type(linalg.lu(a, p_indices=True), tuple[IndexArray, Array, Array])
assert_type(linalg.lu(a, permute_l=True), tuple[Array, Array])
assert_type(linalg.lu(a, permute_l=True, p_indices=True), tuple[Array, Array])

assert_type(linalg.schur(a), tuple[Array, Array])
assert_type(linalg.schur(a, "c"), tuple[Array, Array])
assert_type(linalg.schur(a, sort="lhp"), tuple[Array, Array, int])
assert_type(linalg.schur(a, sort=lambda w: abs(w) < 1), tuple[Array, Array, int])
assert_type(linalg.schur(a, sort=lambda re, im: im == 0), tuple[Array, Array, int])

assert_type(linalg.hessenberg(a), Array)
assert_type(linalg.hessenberg(a, calc_q=True), tuple[Array, Array])
assert_type(linalg.hessenberg(a, True), tuple[Array, Array])

assert_type(linalg.norm(a), float)
assert_type(linalg.norm(a, "fro"), float)
assert_type(linalg.norm(a, axis=0), Any)

# Matrix functions.
assert_type(linalg.expm(a), Array)
assert_type(linalg.sqrtm(a), Array)
assert_type(linalg.logm(a), Array)
assert_type(linalg.fractional_matrix_power(a, 0.5), Array)
assert_type(linalg.fractional_matrix_power(a, np.int64(2)), Array)
assert_type(linalg.cosm(a), Array)
assert_type(linalg.sinm(a), Array)
assert_type(linalg.coshm(a), Array)
assert_type(linalg.sinhm(a), Array)

# Decomposition objects.
lu = decomp.LU(a)
assert_type(lu.solve(b), Array)
assert_type(lu.det(), float | complex)
assert_type(lu.slogdet(), linalg.SlogdetResult)
assert_type(lu.P, RealArray)
assert_type(lu.p, IndexArray)
assert_type(lu.L, Array)
assert_type(lu.U, Array)
assert_type(lu.shape, tuple[int, int])
chol = decomp.Cholesky(a)
assert_type(chol.logdet(), float)
assert_type(chol.L, Array)
assert_type(chol.U, Array)
assert_type(chol.upper, bool)
svd = decomp.SVD(a)
assert_type(svd.s, RealArray)
assert_type(svd.solve(b, rcond=1e-10), Array)
assert_type(decomp.QR(a).solve(b), Array)

# Sparse: SciPy matrices are untyped, so they are Any.
assert_type(sparse.solve(a, b, method="cg", preconditioner="ichol"), Array)
stats = sparse.solve_stats(a, b, method="minres")
assert_type(stats, sparse.SolveStats)
assert_type(stats["iterations"], int)
fac = sparse.cholesky(a, mode="multifrontal", ordering="natural", shift=0.5)
assert_type(fac, sparse.SparseCholesky)
assert_type(fac.solve(b), Array)
assert_type(fac.P(), IndexArray)
assert_type(fac.inertia, tuple[int, int, int])
assert_type(fac.slogdet(), tuple[float, float])
assert_type(fac.refactorize(a), sparse.SparseCholesky)
assert_type(fac.D(), Any)
assert_type(fac.L(), Any)
assert_type(fac.mode, str)
assert_type(fac.factor_nnz, int)
assert_type(fac.dtype, np.dtype[np.float64 | np.complex128])
lu_sparse = sparse.factorize(a)
assert_type(lu_sparse, sparse.SparseFactorized)
assert_type(lu_sparse.solve(b), Array)
assert_type(lu_sparse.shape, tuple[int, int])
ls = sparse.SparseLeastSquares(a, method="qr", damp=0.1)
assert_type(ls.rank, int | None)
assert_type(ls.damp, float)
assert_type(ls.method, str)
assert_type(ls.solve(b), Array)
assert_type(sparse.lstsq(a, b, refine=False), Array)
assert_type(sparse.eigsh(a, k=1), tuple[RealArray, Array])
assert_type(sparse.eigsh(a, k=1, sigma=0.0, which="LA"), tuple[RealArray, Array])
assert_type(sparse.eigsh(a, k=1, return_eigenvectors=False), RealArray)
assert_type(sparse.eigsh(a, k=np.int64(1), ncv=np.int64(3)), tuple[RealArray, Array])
assert_type(sparse.solve(a, b, method="gmres", restart=np.int64(10), maxiter=np.int64(50)), Array)
assert_type(sparse.spspmm(a, a), Any)
assert_type(sparse.from_coo([1.0], [0], [0], (2, 2)), Any)
assert_type(sparse.spmm(a, a), Array)
assert_type(sparse.to_dense(a), Array)

# Build information.
assert_type(peigen.build_config(), peigen.BuildConfig)
assert_type(peigen.build_config()["lapack_enabled"], bool)
assert_type(peigen.__version__, str)

# Misspelled options are rejected.
linalg.solve(a, b, method="lapak")  # type: ignore[arg-type]  # pyright: ignore
linalg.svd(a, method="eigen")  # type: ignore[arg-type]  # pyright: ignore
linalg.qr(a, mode="economic")  # type: ignore[arg-type]  # pyright: ignore
sparse.solve(a, b, method="cgs")  # type: ignore[arg-type]  # pyright: ignore
sparse.solve(a, b, preconditioner="ilut")  # type: ignore[arg-type]  # pyright: ignore
sparse.cholesky(a, mode="ldl")  # type: ignore[arg-type]  # pyright: ignore
sparse.eigsh(a, which="LR")  # type: ignore[call-overload]  # pyright: ignore
