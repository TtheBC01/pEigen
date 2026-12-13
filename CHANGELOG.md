# Changelog

All notable changes to pEigen are documented here. The project follows
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- Wheels for Alpine and other musl-based Linux distributions (musllinux_1_2, x86_64 and aarch64, CPython 3.10–3.15). pip previously built pEigen from source there. They bundle a single-threaded OpenBLAS 0.3.34 built from source, like the single-threaded OpenBLAS in the glibc Linux wheels: Alpine's own OpenBLAS is multithreaded, and its LU factorization overflows the 128 KiB stack a thread gets on musl, so with it `linalg.inv` and `expm` crashed when called from a Python thread on Python 3.10–3.14 (3.15 gives threads 1 MiB). There are no free-threaded musllinux wheels, as NumPy publishes none.

### Fixed

- `decomp.QR.solve` solves with the triangular `R` by back substitution in the extension, with the GIL released, instead of calling `numpy.linalg.solve`, which factored `R` again with a pivoted LU. On Alpine, NumPy's own OpenBLAS crashed in that LU when `QR.solve` was called from a thread.

## [2.6.0] - 2026-12-07

Wheels for free-threaded Python (3.14t and 3.15t) on every platform, and two thread-safety fixes
that also apply with the GIL: `linalg.eig` on macOS from several threads at once, and
`SparseCholesky.refactorize` while other threads use the factorization. No breaking changes.

### Added

- Wheels for free-threaded Python (3.14t and 3.15t) on every platform. The extension declares that it runs without the GIL, so importing it no longer turns the GIL back on, and calls from different threads run in parallel. CI runs the whole test suite on these builds with every test on several threads at once (pytest-run-parallel).

### Fixed

- `linalg.eig` on macOS returned wrong eigenvectors, without an error, when called from several threads at once on a real matrix with complex eigenvalues (with the default `method="auto"`, or `"lapack"`). Accelerate's classic `dgeev` is not thread safe; pEigen now uses its newer one (macOS 13.3 and later), and on older macOS runs the classic one on one thread at a time.
- `SparseCholesky.refactorize` could run while another thread was solving with, or reading, the same factorization, which could crash or return a mix of the two factorizations. Calls on one `SparseCholesky` that read the factor now wait for a `refactorize` in progress, and `refactorize` waits for them.

## [2.5.0] - 2026-12-04

Windows wheels (x86_64, CPython 3.10–3.15, with OpenBLAS), and type annotations for mypy, pyright
and IDEs. No breaking changes: `decomp.LU.slogdet()` now returns a named tuple, which still unpacks
as `(sign, logabsdet)`.

### Added

- Type annotations, with a `py.typed` marker, so mypy, pyright and IDEs check calls to pEigen. Inputs are `ArrayLike`, and string options are `Literal`s, so a misspelled `method`, `mode`, `preconditioner` or `which` is a type error. A result whose dtype follows the input is `NDArray[np.float64 | np.complex128]`; results of fixed dtype have it (`eigh`'s eigenvalues and singular values `float64`, `eig` and `eigvals` `complex128`, `lu`'s `p` `int64`). Overloads give the right result for `eigh(..., eigenvectors=False)`, `lu(..., permute_l=True / p_indices=True)`, `schur(..., sort=...)`, `hessenberg(..., calc_q=True)`, `norm` and `sparse.eigsh(..., return_eigenvectors=False)`. `sparse.solve_stats` returns a `sparse.SolveStats` and `build_config` a `peigen.BuildConfig` (both `TypedDict`s, so still plain dicts). The compiled extension has stubs (`_core.pyi`). CI runs mypy (strict, except for `warn_return_any`) and pyright on the package and on a file of `assert_type` checks of the public API.
- Windows wheels (x86_64, CPython 3.10–3.15), linked against the OpenBLAS that NumPy and SciPy ship (`scipy-openblas32` 0.3.31) and bundled in the wheel. OpenBLAS 0.3.33 and 0.3.34 are avoided on Windows: their AVX-512 matrix multiply returns wrong results, or crashes, for some sizes ([OpenBLAS#6232](https://github.com/OpenMathLib/OpenBLAS/issues/6232)). A build from source on Windows (what pip does where there is no wheel) links the same library and installs its DLL next to the extension.

### Changed

- `decomp.LU.slogdet()` returns a `linalg.SlogdetResult` named tuple, as `linalg.slogdet` does, instead of a plain tuple. It still unpacks as `(sign, logabsdet)`.

## [2.4.0] - 2026-12-01

Complex input for every dense and sparse routine, SciPy's dense matrix functions (`expm`, `sqrtm`,
`logm`, `fractional_matrix_power` and the trigonometric and hyperbolic functions), `schur` and
`hessenberg`, and the generalized symmetric-definite eigenproblem `eigh(a, b)`. No breaking
changes. pandas inputs are now tested and documented, and `det`, empty matrices with LAPACK, and
the errors `svd` and `eigh` raise are fixed to match NumPy.

### Added

- Complex input for every dense routine: `peigen.linalg` (`matmul`, `solve`, `qr`, `svd`, `eigh`/`eighvals`/`eigvalsh`, `cholesky`, `lu`, `det`, `slogdet`, `inv`, `lstsq`, `pinv`, `eig`/`eigvals`) and the dense `peigen.decomp` classes (`SVD`, `QR`, `LU`, `Cholesky`). Complex input is computed in `complex128` (`complex64` is converted, as `float32` is to `float64`) with the LAPACK `z*` routines or Eigen's complex solvers, and returns what NumPy and SciPy return: `eigh` is Hermitian with real eigenvalues, `cholesky` gives `a = L L^H`, `slogdet`'s sign is complex, `lu`'s `P` stays real. Mixed real/complex operands are promoted; a real matrix with a complex right-hand side is solved as its real and imaginary parts, without a complex copy of the matrix. On macOS the complex routines use Accelerate's newer LAPACK interface where it is faster (all but `zgeev`), which puts them on par with NumPy.
- Complex input for every sparse routine in `peigen.sparse`: `solve` (all methods and preconditioners), `solve_stats`, `factorize`, `cholesky` / `SparseCholesky`, `lstsq` / `SparseLeastSquares`, `eigsh`, `spmm`, `spspmm` and `to_dense`. Complex matrices are computed in `complex128`, and where a routine needs a symmetric matrix it takes a Hermitian one: CG and MINRES, `cholesky` (`L D L^H` with real `D`, 2x2 Hermitian blocks for `"multifrontal"`; `slogdet`'s sign stays real) and `eigsh` (real eigenvalues, complex eigenvectors). Least squares uses `A^H`. A complex right-hand side with a real matrix is solved with the real factorization or solver as its real and imaginary parts (1.9–2.6× faster than SciPy, which converts the matrix to complex); a real one with a complex matrix is promoted. Complex MINRES runs Eigen's MINRES on the real embedding `[[Re A, -Im A], [Im A, Re A]]`, applied matrix-free from the complex matrix, which needs the same number of iterations. `cholesky` rejects a complex matrix whose diagonal is not real (a complex *symmetric* matrix, which it would otherwise factor as a different, Hermitian one). Measured against SciPy 1.18 at 10,000 and 40,000 unknowns: Hermitian `cholesky` solves 3.5× faster than `spsolve`, the multifrontal LDL^H of a Hermitian indefinite matrix 3.8–5.1× faster than `splu`, `eigsh` 1.3–1.5× (2.6–2.8× with `sigma`), CG, MINRES and BiCGSTAB 1.2–1.4×, sparse LU 1.0–1.2× and `spmm` on par; GMRES is 0.66–0.82× (Eigen's Householder GMRES) and `spspmm` 0.53×, as for real input. A new website example counts the Landau levels of a complex sparse Hamiltonian.
- Dense matrix functions in `peigen.linalg`, as in `scipy.linalg`, for real and complex input: `expm`, `sqrtm`, `logm`, `fractional_matrix_power`, and `cosm`, `sinm`, `coshm`, `sinhm` (from `expm`, as SciPy computes them). They run Eigen's `MatrixFunctions` algorithms: the scaling-and-squaring Padé approximant for `expm` (Higham 2005) and, on the Schur form, Eigen's quasi-triangular square root, inverse scaling and squaring logarithm and Schur–Padé power. The Schur form, `expm`'s solve and the products go to LAPACK and BLAS, and Eigen's logarithm and power kernels run on a column-oriented triangular square root 2.3× faster than Eigen's (n = 500). For real input, `sqrtm`, `logm` and fractional powers are real unless the matrix has a negative real eigenvalue, decided exactly from the real Schur form. An exactly singular matrix raises `LinAlgError` where the function does not exist (`logm`; `sqrtm` and fractional powers of a matrix with a nonsemisimple zero eigenvalue, for which SciPy returns `inf` or zeros); fractional powers of singular matrices with semisimple zero eigenvalues work. The Schur form is reordered so that no negative real eigenvalue directly precedes a positive one, which works around a branch-cut bug in Eigen's 2x2 power and logarithm kernels (they returned a wrong `[[-2, 1], [0, 3]] ** 0.5`, and wrong powers for about 1 in 9 random real matrices). Against SciPy 1.18 (n = 50–500, real / complex): `logm` 2.5× / 3.0× at n = 50 to 0.91× / 1.2× at n = 500, `fractional_matrix_power` 2.3× / 2.5× to 0.79× / 1.2×, `sqrtm` 1.0–1.2× / 1.1–2.6×, `expm` and `cosm` 1.0–1.3×.
- `linalg.schur(a, output="real", sort=None)` and `linalg.hessenberg(a, calc_q=False)`, as in `scipy.linalg`, including `schur`'s `sort` (`"lhp"`, `"rhp"`, `"iuc"`, `"ouc"` or a callable, with the `sdim` result) through LAPACK `trsen`. LAPACK `gees` and `gehrd`/`orghr` (`unghr`), or Eigen's `RealSchur`/`ComplexSchur` and `HessenbergDecomposition`. Real input is on par with SciPy; complex `schur` is 1.0–2.9× faster on macOS, which calls Accelerate's classic `zgees` (faster than the newer one, 1.3–2.2×) and its newer `dgees` (20% faster at n ≥ 200).
- The generalized symmetric-definite eigenproblem: `linalg.eigh(a, b, type=1)` and `eigvalsh`/`eighvals(a, b)`, as `scipy.linalg.eigh(a, b)`, for types 1 (`a v = w b v`), 2 (`a b v = w v`) and 3 (`b a v = w v`), with `b`-orthonormal eigenvectors. LAPACK `dsygvd` / `zhegvd` or Eigen's `GeneralizedSelfAdjointEigenSolver`; on par with SciPy. A `b` that is not positive definite raises `LinAlgError`. `b` is a new optional second argument, so existing calls are unchanged.
- `benchmarks/bench_dense.py --matfuncs` times these against SciPy.
- pandas `DataFrame` and `Series` inputs are now tested across every dense and sparse routine (including the read-only arrays pandas 3 copy-on-write returns from `np.asarray`) and documented, with two new website examples. They already worked; results remain NumPy arrays. pandas is a test dependency only.

### Fixed

- `sparse.to_dense` returns `complex128` for a complex matrix; it cast to `float64`, dropping the imaginary part with only a warning.
- `linalg.det` and `decomp.LU.det` returned `inf` (or `nan`) when the running product of the pivots overflowed or underflowed although the determinant does not, e.g. `diag(1e200, 1e200, 1e-200, 1e-200)`; they now fall back to `sign * exp(logabsdet)`, as NumPy computes it.
- `linalg.svd` with NaN or inf input, and `eigh`/`eigvalsh` when LAPACK or Eigen does not converge, raised `RuntimeError`; they now raise `numpy.linalg.LinAlgError`, as NumPy does. Eigenvalue-only `eigh` no longer falls back from `dsyevr` to `dsyev` on the matrix `dsyevr` had already overwritten.
- An object array holding complex values (for example a pandas Series of complex numbers with `dtype=object`) is now treated as complex; it was cast to float64, which dropped the imaginary parts or raised an unhelpful error.
- With the LAPACK backend (the default), `linalg.svd` of an empty matrix (0 rows or 0 columns) and `eigh`, `eighvals`/`eigvalsh` and `solve` of a 0×0 matrix raised (LAPACK rejected a leading dimension of 0) instead of returning empty results as NumPy does.

### Changed

- `linalg.cholesky`, `inv`, `det` and `slogdet` no longer stage the matrix in column-major order and copy the result back: LAPACK works directly on a row-major copy, which holds the transpose (the factor or inverse of the transpose is the transpose of the answer, and the determinant does not change). Real `cholesky` goes from 0.7–0.9× to on par with `scipy.linalg.cholesky` at n = 500–1000, and real `inv` and `det` gain 5–20%. `det` and `slogdet` therefore factor the transpose of the matrix, so their last bits can differ from 2.3.0; they no longer depend on the input's memory layout either.
- `linalg.solve`, `svd` and `eigh` (and the functions built on them) release the GIL while they compute, as `cholesky`, `lu`, `inv` and `lstsq` already did, so they run in parallel from Python threads.
- `sparse.solve` with `method="lu"` (or `"auto"`) and `SparseFactorized.solve` now solve all right-hand sides in one call instead of one column at a time, so SparseLU's supernodal triangular solves work on the whole block: 1.3–1.8× faster with 16 right-hand sides.
- The extension is compiled with `-fcx-fortran-rules` (GCC and Clang): complex multiplication uses the plain formula, as Fortran and LAPACK do, instead of a call to `__muldc3` for C99's inf/NaN recovery in every scalar complex product in Eigen's non-vectorized code. Division keeps its overflow-safe scaling.
- Input containing `pd.NA` (a mixed-dtype DataFrame with a nullable column) now raises `TypeError` naming the argument and how to fix it, instead of NumPy's `float() argument must be ... not 'NAType'`.

## [2.3.0] - 2026-11-30

A sparse symmetric eigensolver, the remaining dense NumPy/SciPy factorizations (Cholesky, LU,
determinants, inverse, least squares, pseudo-inverse, general eigenvalues), MINRES and GMRES for
`sparse.solve`, and `peigen.__version__`. No breaking changes. Iterative solves now release the
GIL, and an iterative solve that cannot reach the requested true residual fails fast instead of
running to `maxiter`.

### Added

- `sparse.eigsh(a, k=6, M=None, sigma=None, which="LM", ...)`: `k` eigenpairs of a sparse
  symmetric matrix, or of `A x = λ M x` with `M` positive definite, with the signature and results
  of `scipy.sparse.linalg.eigsh`. A thick-restart Lanczos method written for pEigen (no ARPACK);
  with `sigma`, it runs on the shift-invert operator, with `A − σM` factored once by the multifrontal
  LDLᵀ (so an interior, indefinite shift works). Faster than SciPy's `eigsh` on every benchmark
  problem: 2.1–2.2× on 2D meshes and 9× on a 3D mesh with shift-invert, 1.1× without. A shift equal
  to an eigenvalue raises `LinAlgError` instead of returning garbage.
- Dense `linalg.cholesky`, `lu`, `det`, `slogdet`, `inv`, `lstsq`, `pinv`, `eig` and `eigvals`, with
  NumPy's (SciPy's, for `lu`) arguments, return values and edge cases, LAPACK-backed with an Eigen
  fallback (`method=`). `cholesky` and `lu` are 1.2–2.1× faster than NumPy and SciPy, `inv` up to
  1.9× and `eig` 1.3–1.4× from n = 512; the others are on par.
- `decomp.LU` and `decomp.Cholesky`: reusable dense factorizations with `solve`, determinants and
  the factors.
- `linalg.eigvalsh`, NumPy's name for `eighvals`.
- `sparse.solve(method="minres")`: MINRES for symmetric indefinite systems, the case between CG
  (positive definite only) and the nonsymmetric solvers. `preconditioner="jacobi"` scales by
  `1 / |diag(A)|`, which stays positive definite as MINRES requires. 1.2–3.6× faster than SciPy's
  `minres` at the same true residual (at the same `rtol`, SciPy's stopping test, relative to
  `‖A‖‖x‖`, left residuals 1e-5 to 1e-3 on the benchmark problems).
- `sparse.solve(method="gmres", restart=30)`: restarted GMRES for nonsymmetric systems, with
  `preconditioner="none"`, `"jacobi"` or `"ilu"` (IncompleteLUT). Up to 5.7× faster than SciPy's
  `gmres` unpreconditioned (on par at n = 16,384) and 1.7–2.2× with ILU.
- `sparse.solve_stats` accepts every iterative method (`"cg"`, `"minres"`, `"gmres"`,
  `"bicgstab"`), not only CG.
- `peigen.__version__`, the installed version as a PEP 440 string. `build_config()["version"]` now
  keeps pre-release and dev suffixes too (it reported `2.3.0rc1` as `2.3.0`).

### Changed

- Iterative solves (`sparse.solve`/`solve_stats` with `cg`, `minres`, `gmres`, `bicgstab`)
  release the GIL.
- The true-residual restart now tightens the solver's own stopping test by the factor the true
  residual missed, and gives up as soon as a restart fails to halve the residual (each restart
  is also capped at 4× the first solve's iterations, at least 100). Left-preconditioned GMRES needs the
  tightening: its own test is on `‖M⁻¹r‖`, already met at the restart. The cap keeps hopeless
  solves (an unstable ILU, say) failing in a fraction of a second instead of running to `maxiter`.
- Asking for a preconditioner a method doesn't support raises `ValueError` naming the methods
  that take one (it used to say only CG did).

## [2.2.0] - 2026-11-29

Sparse least squares, the factors of a sparse Cholesky factorization, an incomplete Cholesky
preconditioner for CG, faster sparse products, and a fix for iterative solves that could report
success with an inaccurate answer. No breaking changes. The default `sparse.lstsq` method runs
on the multifrontal LDLᵀ factorization, which is still marked experimental in
`sparse.cholesky`.

### Added

- `sparse.lstsq(a, b, method=..., damp=0.0)` and the reusable `sparse.SparseLeastSquares`
  (also `decomp.SparseLeastSquares`): sparse least squares, minimizing
  `||A x - b||^2 + damp^2 ||x||^2`. Methods:
  - `"augmented"` (default): multifrontal LDLᵀ of the augmented system. Never forms `AᵀA`, so
    one dense row costs 5 ms instead of 11.6 s with `"normal"` at n = 4,900.
  - `"normal"`: Cholesky of `AᵀA + damp²I`.
  - `"qr"`: Eigen `SparseQR`, with the rows first matched to the COLAMD-ordered columns. Without
    that, Eigen's SparseQR fills R almost completely on matrices whose rows are in arbitrary
    order (500× slower in a measured case).

  `"augmented"` and `"normal"` refine iteratively to dense-QR accuracy while cond(A) is below
  about 1e7, and raise `LinAlgError` beyond that, or on rank deficiency with `damp=0`. `"qr"`
  handles both cases.
- `SparseCholesky.L()`, `D()` and `P()`: the factors as SciPy CSC matrices and the fill-reducing
  permutation as an index array, with `(A + shift*I)[p][:, p] == L @ D @ L.T` (scikit-sparse's
  convention) for every mode. `L` stores its diagonal (unit except for `llt`); `D` is diagonal, has
  2x2 blocks for `multifrontal`, and is the identity for `llt`. This enables sampling from a
  GMRF / Gaussian process given its precision matrix, and triangular solves with `L`.
- `sparse.solve(..., method="cg", preconditioner="ichol")`: zero-fill incomplete Cholesky (Eigen
  `IncompleteCholesky`, in the matrix's own ordering), a symmetric preconditioner suited to CG. On
  2D 5-point Laplacians it roughly halves CG's iteration count (100x100: 186 → 77).
- `sparse.solve_stats` also returns `"residual"`, the true relative residual
  `‖b − Ax‖ / ‖b‖` of the solution (`"error"` remains Eigen's recursive estimate).

### Changed

- `sparse.spmm` is rewritten with row-major kernels (CSR rows gathered, CSC columns scattered) and
  accepts CSR input without converting it to CSC. It was 2.3–32× slower than SciPy's `A @ B`,
  worst for large matrices and many columns, because Eigen's generic product strided through
  row-major data; it now matches SciPy on large matrices (n=1M, 8 columns: 110 ms → 11 ms vs SciPy's 10.6 ms;
  64 columns at n=262k: 539 ms → 17 ms) and is within 7–16% on small ones. It also releases the GIL.
- `sparse.spspmm` uses Eigen's conservative product and drops exact zeros afterwards instead of
  `(A * B).pruned()`, which selects a slower algorithm: `A @ A` on 2D Laplacians is about 25% faster (now 1.2–1.7×
  SciPy's time). Products with a diagonal matrix are unchanged at about 2× SciPy's time.

### Fixed

- BiCGSTAB (and CG) could report success while the true residual was far above `tol`: Eigen
  stops on a recursively updated residual that can drift from `b − Ax`. For example, BiCGSTAB on
  a 1D upwind convection–diffusion problem with `tol=1e-10` returned a solution with
  `‖Ax − b‖ / ‖b‖ ≈ 1.8e-3`. `sparse.solve` and `solve_stats` now recompute the true residual
  after every iterative solve; if it is more than 10x above `tol` the solver restarts from the
  current iterate (at most 5 times, within the same `maxiter` budget), and raises `RuntimeError`
  if the residual still misses. A `tol` that double precision can't reach for the problem now
  raises instead of returning a less accurate answer.

### Deprecated

- `preconditioner="ilu"` with `method="cg"` emits a `DeprecationWarning` and will be removed in
  3.0. `IncompleteLUT` is not symmetric, so CG can fail with it: at the default
  `ilu_fill_factor=10` it did not converge on 2D Laplacians of 30², 60² or 100² unknowns, where
  plain CG takes 54–186 iterations. It still works as before (a large fill factor makes it
  converge); its non-convergence error now points to `"ichol"`.

## [2.1.0] - 2026-11-25

### Added

- `sparse.cholesky(..., mode="multifrontal")` (experimental): Eigen `MultifrontalLDLT`, a pivoted
  `L D L^T` built from dense frontal matrices. Faster on high-fill problems (3D meshes) and stable
  on symmetric indefinite matrices (1x1 / 2x2 pivots). Supports `shift`, `refactorize`, `slogdet`.
  Solves with several right-hand sides use a supernodal blocked kernel (dense TRSM/GEMM on large
  fronts, row-contiguous updates on small ones), built from `L` on the first such solve after each
  factorization: 32-RHS solves are 2-4x faster than Eigen's own multifrontal solve.
- `SparseCholesky.inertia`: `(positive, negative, zero)` eigenvalue counts from the pivots of `D`,
  for every mode.

### Fixed

- `decomp.QR(a, mode="complete").solve(b)` raised `LinAlgError` for tall `a`; it now returns the
  least-squares solution, like `mode="reduced"`. `QR.solve` also checks the shape of `b`, and wide
  `a` raises a `ValueError` that points to `SVD.solve`.

## [2.0.0] - 2026-11-24

A ground-up rewrite. pEigen is now a set of functions that take and return NumPy arrays and SciPy
sparse matrices, built with pybind11 and linked against BLAS/LAPACK, instead of the Boost.Python
matrix classes of 1.0. **No 1.0 code will run unchanged**; see *Migrating from 1.0* below.

This is the first release on PyPI. The distribution is named **`peigentux`** (`pip install peigentux`);
the import name is still `peigen`. The unrelated `peigen` project on PyPI is not this package.

### Added

- **Sparse Cholesky**: `peigen.sparse.cholesky()` / `SparseCholesky` (Eigen `SimplicialLDLT` /
  `SimplicialLLT`, AMD or natural ordering). Supports `solve` with 1D or 2D right-hand sides,
  same-pattern `refactorize`, `slogdet` / `logdet`, a diagonal `shift`, and reading either
  triangle. Many-RHS solves use a blocked kernel. Also available as
  `sparse.solve(..., method="cholesky")` and `peigen.decomp.SparseCholesky`.
- Dense routines in `peigen.linalg`: `matmul`, `solve`, `qr`, `svd`, `eigh`, `eighvals`, `norm`,
  with `method="auto" | "lapack" | "eigen"` backend selection where applicable.
- Sparse routines in `peigen.sparse`: `spmm`, `spspmm`, `solve` (SparseLU, CG with
  none/Jacobi/ILU preconditioning, BiCGSTAB), `solve_stats`, `factorize` (reusable SparseLU),
  `to_dense`, `from_coo`. SciPy is an optional dependency (`pip install "peigentux[sparse]"`).
- Stateful helpers in `peigen.decomp`: `SVD`, `QR`, `SparseFactorized`, `SparseCholesky`.
- `peigen.build_config()` / `show_build_config()` report the compiled-in BLAS/LAPACK backend,
  OpenMP, vectorization and Eigen version.
- Wheels for CPython 3.10-3.15 on Linux (x86_64, aarch64; OpenBLAS) and macOS (arm64, x86_64;
  Accelerate).
- Benchmarks comparing against NumPy, SciPy and (optionally) CHOLMOD in `benchmarks/`.

### Build

- Built against an Eigen master snapshot (`c7b9c4bc8`, 2026-11-22; reports `5.0.1-dev+master`),
  which includes recent SparseCore/SparseLU/SparseCholesky fixes not yet in a tagged release.
- LAPACK routines are declared by pEigen itself (LP64, gfortran hidden string lengths) instead of
  through Eigen's internal `lapack/lapack.h`.
- Package license metadata is `MIT AND MPL-2.0`: pEigen is MIT, and wheels/sdists bundle Eigen
  (MPL-2.0, built with `EIGEN_MPL2_ONLY`). Eigen's license notice ships in the wheel.

### Input handling

- Sparse inputs accept any SciPy sparse format (`*_matrix` or `*_array`), `int32` or `int64`
  indices and any real dtype; non-canonical matrices (unsorted or duplicate entries) are
  canonicalized on a copy, never in place. Matrices beyond the 32-bit index range raise
  `ValueError`.
- Complex input raises `TypeError` instead of silently discarding the imaginary part.
- `decomp.SVD.solve(b, rcond=None)`: `rcond` is relative to the largest singular value, matching
  `numpy.linalg.lstsq`.

### Migrating from 1.0

| 1.0 | 2.0 |
|-------|-----|
| `import libpeigen as peigen` | `import peigen` (and `from peigen import linalg, sparse, decomp`) |
| `peigen.dense_matrix(data, rows, cols)` | a NumPy array, e.g. `np.array(data).reshape(rows, cols)` |
| `peigen.sparse_matrix(...)` | a SciPy sparse matrix, e.g. `scipy.sparse.csc_matrix(...)` |
| matrix methods (`.transpose()`, `.norm()`, element access, operators) | NumPy/SciPy operations, or `peigen.linalg.norm` |
| decomposition methods on matrix objects | `linalg.svd`, `linalg.qr`, `linalg.eigh`, or the `decomp` classes |
| Boost.Python build | pybind11 + scikit-build-core; `pip install peigentux` |

## [1.0.0] and earlier

Boost.Python bindings exposing `dense_matrix` / `sparse_matrix` objects and decomposition methods
(module `libpeigen`), built from source only and never published to PyPI. Not maintained.

[Unreleased]: https://github.com/TtheBC01/pEigen/compare/v2.6.0...HEAD
[2.6.0]: https://github.com/TtheBC01/pEigen/compare/v2.5.0...v2.6.0
[2.5.0]: https://github.com/TtheBC01/pEigen/compare/v2.4.0...v2.5.0
[2.4.0]: https://github.com/TtheBC01/pEigen/compare/v2.3.0...v2.4.0
[2.3.0]: https://github.com/TtheBC01/pEigen/compare/v2.2.0...v2.3.0
[2.2.0]: https://github.com/TtheBC01/pEigen/compare/v2.1.0...v2.2.0
[2.1.0]: https://github.com/TtheBC01/pEigen/compare/v2.0.0...v2.1.0
[2.0.0]: https://github.com/TtheBC01/pEigen/releases/tag/v2.0.0
