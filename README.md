# pEigen

pEigen is a lightweight Python package that exposes Eigen-powered dense and sparse linear algebra routines using a NumPy/SciPy-native API.

## Highlights

- `pybind11` bindings over Eigen kernels
- Dense routines in `peigen.linalg`
- Sparse routines in `peigen.sparse` (optional SciPy dependency)
- Stateful decomposition helpers in `peigen.decomp`
- Sparse Cholesky (`peigen.sparse.cholesky`) with no SuiteSparse/CHOLMOD dependency
- Sparse least squares (`peigen.sparse.lstsq`), with optional ridge damping
- Iterative sparse solvers for every matrix class: CG (SPD), MINRES (symmetric indefinite), GMRES and BiCGSTAB (nonsymmetric), each checked against the true residual
- Sparse symmetric eigensolver (`peigen.sparse.eigsh`): thick-restart Lanczos with shift-invert and generalized (`M`) problems, a drop-in for `scipy.sparse.linalg.eigsh`
- Dense `cholesky`, `lu`, `det`/`slogdet`, `inv`, `lstsq`, `pinv` and `eig` with NumPy/SciPy signatures
- Dense matrix functions (`expm`, `sqrtm`, `logm`, `fractional_matrix_power`, `cosm`/`sinm`/`coshm`/`sinhm`), `schur` and `hessenberg`, and the generalized symmetric eigenproblem `eigh(a, b)`, as in `scipy.linalg`
- Type annotations for mypy, pyright and IDEs (`py.typed`), with overloads where the result depends on a flag
- Prebuilt wheels for CPython 3.10–3.15, and free-threaded 3.14t and 3.15t, on Linux (x86_64, aarch64; OpenBLAS), including Alpine and other musl-based distributions (not free-threaded there), macOS (arm64, x86_64; Accelerate) and Windows (x86_64; OpenBLAS)

## Installation

The package is published on PyPI as `peigentux` and imported as `peigen`.

Dense-only install:

```bash
pip install peigentux
```

Dense + sparse install:

```bash
pip install "peigentux[sparse]"
```

## Quick start

```python
import numpy as np
from peigen import linalg, sparse, decomp

A = np.random.randn(100, 100)
B = np.random.randn(100, 40)

C = linalg.matmul(A, B)
X = linalg.solve(A + 10 * np.eye(100), B)
Q, R = linalg.qr(A)
U, s, Vt = linalg.svd(A)
w, V = linalg.eigh(A + 10 * np.eye(100))

svd = decomp.SVD(A)
x_ls = svd.solve(np.random.randn(100))
```

Sparse example:

```python
import scipy.sparse as sp

K = sp.random(200, 200, density=0.02, format="csc") + 5 * sp.eye(200, format="csc")
M = sp.diags(np.full(200, 0.1), format="csc")
rhs = np.random.randn(200, 8)
b = np.random.randn(200)

Y = sparse.spmm(K, rhs)                              # sparse @ dense
C = sparse.spspmm(K, M)                              # sparse @ sparse
x = sparse.solve(K, b, method="cg", preconditioner="jacobi")
x = sparse.solve(K, rhs, method="lu")                # direct LU
fac = sparse.factorize(K)
x2 = fac.solve(rhs)
```

## API overview

The dense routines (`peigen.linalg` and the dense `peigen.decomp` classes) take real or complex input and compute in `float64` or `complex128`: ints and `float32` are converted to `float64`, `complex64` to `complex128`, and a real operand paired with a complex one is promoted, as in NumPy. A real matrix with a complex right-hand side (`solve`, `lstsq`, `LU.solve`, `Cholesky.solve`) is solved as its real and imaginary parts, so the matrix needs no complex copy. Complex input uses the LAPACK `z*` routines (or Eigen's complex solvers): `eigh` treats it as Hermitian and returns real eigenvalues, `cholesky` gives `a = L @ L.conj().T`, `svd`'s third factor is `V^H`, `slogdet`'s sign is a complex number of modulus 1, and `lu`'s `P` stays real, as in SciPy. The sparse routines take complex input too; see [`peigen.sparse`](#peigensparse).

The package is typed (it ships `py.typed`). Inputs are annotated as NumPy's `ArrayLike` and string options as `Literal`s, so a misspelled `method=` or `mode=` is a type error. A result whose dtype follows the input is `NDArray[np.float64 | np.complex128]`, since a checker cannot tell real from complex input; results of fixed dtype have it (`eigh`'s eigenvalues and `svd`'s singular values are `NDArray[np.float64]`, `eig`'s output `NDArray[np.complex128]`). Overloads give the shape of the result where a flag changes it: `eigh(..., eigenvectors=False)`, `lu(..., permute_l=True)` and `lu(..., p_indices=True)`, `schur(..., sort=...)` (which adds `sdim`), `hessenberg(..., calc_q=True)` and `sparse.eigsh(..., return_eigenvectors=False)`. SciPy ships no type information, so sparse matrices are `Any`.

pandas `DataFrame` and `Series` objects are accepted wherever an array is, and results are NumPy arrays, as with `numpy.linalg` and `scipy.linalg`. Operands are matched by position, not aligned on their index; to keep labels, wrap the result (`pd.Series(linalg.solve(A, b), index=A.columns)`). `NaN` propagates as in NumPy, and a mixed-dtype frame holding `pd.NA` raises `TypeError`, so drop or fill missing values first. pandas is not a dependency.

### `peigen.linalg`

- `matmul(a, b)`
- `solve(a, b, assume_a="gen", method="auto")`
- `qr(a, mode="reduced")`
- `svd(a, full_matrices=False, method="auto")`
- `eigh(a, b=None, lower=True, eigenvectors=True, type=1, method="auto")`
- `eighvals(a, b=None, lower=True, type=1, method="auto")`, also as `eigvalsh`
- `norm(a, ord=None, axis=None, keepdims=False)`
- `cholesky(a, upper=False, method="auto")`
- `lu(a, permute_l=False, p_indices=False, method="auto")`
- `det(a, method="auto")`, `slogdet(a, method="auto")`
- `inv(a, method="auto")`
- `lstsq(a, b, rcond=None, method="auto")`
- `pinv(a, rcond=None, hermitian=False)`
- `eig(a, method="auto")`, `eigvals(a, method="auto")`
- `schur(a, output="real", sort=None, method="auto")`, `hessenberg(a, calc_q=False, method="auto")`
- `expm(a)`, `sqrtm(a)`, `logm(a)`, `fractional_matrix_power(a, t)`, `cosm(a)`, `sinm(a)`, `coshm(a)`, `sinhm(a)` (each with `method="auto"`)

#### Linear solve (`solve`)

Solve `A x = b` for a square matrix `A`. Matches `numpy.linalg.solve` for general dense systems: `b` may be a 1D vector or a 2D array with multiple right-hand sides (columns of `x` correspond to columns of `b`).

```python
# Single right-hand side (1D b returns 1D x)
x = linalg.solve(A, b)

# Multiple right-hand sides (2D b returns 2D x)
X = linalg.solve(A, B)

# Explicit backend selection
x = linalg.solve(A, b, method="lapack")   # LAPACK dgesv
x = linalg.solve(A, b, method="eigen")    # Eigen PartialPivLU
```

| Parameter | Description |
|-----------|-------------|
| `assume_a="gen"` | General square matrix (only option today). Structured solvers (e.g. symmetric positive-definite) may be added later. |
| `method="auto"` | Use LAPACK when compiled in (default on release wheels); otherwise Eigen. |
| `method="lapack"` | Force LAPACK `dgesv` (LU factorization + pivoting, overwrites internal copies of `A` and `b` during the call). |
| `method="eigen"` | Force Eigen `PartialPivLU`. |

**Requirements and behavior:**

- `A` must be square; `b` must be 1D with length `n` or 2D with shape `(n, k)`.
- Raises `ValueError` if dimensions mismatch or if `A` is singular / numerically ill-conditioned (LAPACK `info > 0`, or for `method="eigen"` a smallest LU pivot below `n * eps` times the largest, so the check is independent of the matrix's overall scale).
- Column-major staging for `A` is handled once inside the extension; callers do not need to pass Fortran-ordered arrays.

On macOS and Linux release wheels with LAPACK linked, `method="auto"` typically matches or exceeds NumPy performance for moderate and large systems.

#### QR decomposition

Compute `A = Q @ R` for a dense matrix `A` using Eigen's Householder QR.

```python
Q, R = linalg.qr(A)                    # reduced (economy) decomposition
Q, R = linalg.qr(A, mode="complete")   # full Q
```

| Parameter | Description |
|-----------|-------------|
| `mode="reduced"` | Returns `Q` with shape `(m, min(m, n))` and upper-triangular `R` with shape `(min(m, n), n)`. Default; matches `numpy.linalg.qr(..., mode="reduced")`. |
| `mode="complete"` | Returns full `Q` with shape `(m, m)`. |

For tall-skinny matrices (`m > n`), reduced mode uses Eigen's thin-`Q` path (`householderQ() * I_{m×k}`) rather than forming a full `m×m` factor explicitly.

#### Symmetric eigenproblems (`eigh`)

Compute eigenvalues (always real, ascending) and optionally eigenvectors of a real symmetric or complex Hermitian matrix. These routines mirror `numpy.linalg.eigh` / `numpy.linalg.eigvalsh`.

```python
# Eigenvalues and orthonormal eigenvectors (columns of V)
w, V = linalg.eigh(A)

# Eigenvalues only (faster when vectors are not needed)
w = linalg.eighvals(A)

# Explicit backend selection
w, V = linalg.eigh(A, method="lapack")   # LAPACK dsyevd (zheevr for complex A)
w, V = linalg.eigh(A, method="eigen")    # Eigen SelfAdjointEigenSolver
```

| Parameter | Description |
|-----------|-------------|
| `lower=True` | Use the lower triangle of `A` (LAPACK `uplo='L'`). Set `lower=False` to use the upper triangle instead. |
| `eigenvectors=True` | Return `(w, V)`. Set `eigenvectors=False` to return only `w`. |
| `method="auto"` | Use LAPACK when compiled in (default on release wheels); otherwise fall back to Eigen. |
| `method="lapack"` | Force LAPACK: `dsyevd` (divide and conquer) for real and `zheevr` (MRRR, about 2× faster than `zheevd`) for complex input with eigenvectors; `dsyevr` / `zheevr` for eigenvalues only. |
| `method="eigen"` | Force Eigen's `SelfAdjointEigenSolver`. |

`eighvals(a, ...)` is a convenience wrapper equivalent to `eigh(a, eigenvectors=False, ...)`.

With a second matrix `b` (symmetric or Hermitian positive definite), `eigh(a, b)` solves the generalized problem as `scipy.linalg.eigh(a, b)` does: `type=1` is `a @ v = b @ v * w`, `type=2` is `a @ b @ v = v * w` and `type=3` is `b @ a @ v = v * w`. The eigenvectors are `b`-orthonormal (`v.conj().T @ b @ v` is the identity; `inv(b)` in place of `b` for type 3), and a `b` that is not positive definite raises `LinAlgError`. LAPACK `dsygvd` / `zhegvd`, or Eigen's `GeneralizedSelfAdjointEigenSolver`; on par with SciPy (0.99–1.09× at n = 50–500, real and complex).

```python
w, V = linalg.eigh(K, M)          # stiffness K, mass M: K @ V = M @ V * w
w = linalg.eigvalsh(K, M)
```

**Note:** Input matrices are treated as symmetric; only the selected triangle (`lower` or upper) is referenced, consistent with NumPy and LAPACK.

#### Cholesky, LU, determinants and inverse

These follow NumPy (`cholesky`, `det`, `slogdet`, `inv`) and SciPy (`lu`): same arguments, same return values and the same edge cases (empty matrices, singular input). As with the other routines, `method="auto"` uses LAPACK when it is compiled in (release wheels), `"lapack"` forces it and `"eigen"` forces Eigen's own kernels.

```python
L = linalg.cholesky(S)                # S = L @ L.T, reads the lower triangle (numpy.linalg.cholesky)
U = linalg.cholesky(S, upper=True)    # S = U.T @ U, reads the upper triangle
P, L, U = linalg.lu(A)                # A = P @ L @ U, any shape (scipy.linalg.lu)
p, L, U = linalg.lu(A, p_indices=True)  # A = L[p] @ U
sign, logdet = linalg.slogdet(A)      # det(A) = sign * exp(logdet), no overflow; also .sign, .logabsdet
Ainv = linalg.inv(A)

lu = decomp.LU(A)                     # factor once (LAPACK dgetrf) ...
X = lu.solve(B)                       # ... solve many times; lu.det(), lu.slogdet(), lu.P / .L / .U
ch = decomp.Cholesky(S)               # dpotrf; ch.solve(B), ch.logdet(), ch.L, ch.U
```

| Function | LAPACK | Eigen (`method="eigen"`) | Notes |
|----------|--------|--------------------------|-------|
| `cholesky` | `dpotrf` | `LLT` | `LinAlgError` if not positive definite. |
| `lu` | `dgetrf` | `PartialPivLU` (square), unblocked elimination (rectangular) | Same pivots as SciPy. |
| `det`, `slogdet` | `dgetrf` | `PartialPivLU` | Singular: `0.0` and `(0.0, -inf)`. |
| `inv` | `dgetrf` + `dgetri` | `PartialPivLU` | `LinAlgError` only for an exactly zero pivot, as NumPy. Prefer `solve`. |

#### Least squares and pseudo-inverse (`lstsq`, `pinv`)

`lstsq(a, b, rcond=None)` returns `(x, residuals, rank, s)` exactly as `numpy.linalg.lstsq`: the minimum-norm solution from the SVD (LAPACK `dgelsd`, or Eigen's `BDCSVD`), with singular values `<= rcond * max(s)` treated as zero (default `eps * max(m, n)`). `residuals` holds the squared residual norm of each column of `b` when `a` has full column rank and `m > n`, and is empty otherwise. `pinv(a, rcond=None, hermitian=False)` matches `numpy.linalg.pinv` (default `rcond=1e-15`).

On macOS, `lstsq` calls the `dgelsd` from Accelerate's newer LAPACK interface (macOS 13.3+), which NumPy also uses and which is about 20% faster than the classic one. So is the newer `dgees` (`schur` and the matrix functions), by about 20% at n ≥ 200. For the other real routines the classic interface is as fast or faster, so pEigen keeps it there, except `dgeev`: the newer one is about 35% slower, but the classic one returns wrong eigenvectors when several threads call it at once, so `eig` calls the newer one, as NumPy does. For complex input it is the other way round: the classic `z*` routines are 1.5–3.5× slower, so pEigen calls the newer ones (and the newer `zgemm` for `matmul` and the matrix functions), except `zgeev` and `zgees`, where the classic ones are faster (`zgeev` by about 20%, `zgees` by 1.3–2.2×). On a macOS without the newer interface, pEigen falls back to the classic one.

#### General eigenproblem (`eig`)

`eig(a)` returns the named tuple `(eigenvalues, eigenvectors)` with `a @ v[:, i] == w[i] * v[:, i]`, and `eigvals(a)` only the eigenvalues, as in NumPy: always complex (NumPy 2.5 and later; earlier NumPy returned real arrays when every eigenvalue was real, so take `.real` if you relied on that); eigenvectors have unit 2-norm; eigenvalues are not sorted. LAPACK `dgeev`, or Eigen's `EigenSolver` (about 4× slower than LAPACK at n = 1024). Input with infs or NaNs raises `LinAlgError`. For symmetric matrices use `eigh`.

**Performance** relative to NumPy (SciPy for `lu`), `method="auto"`, Apple M1 Pro, median of 5 runs (`python benchmarks/bench_dense.py --factorizations`):

| Routine | 256 | 512 | 1024 | 2048 |
|---------|-----|-----|------|------|
| `cholesky` | 4.3× | 4.0× | 3.0× | 2.0× |
| `lu` | 1.7× | 1.8× | 1.7× | 1.3× |
| `det` / `slogdet` | 1.2× | 1.5–1.6× | 1.3–1.4× | 1.4–1.5× |
| `inv` | 1.3× | 1.3× | 2.2× | 2.3× |
| `eig` | 1.0× | 1.0× | 1.0× | — |
| `eigvals` | 1.0× | 1.0× | 1.0× | — |

`lstsq` is on par with NumPy (both run the same `dgelsd`), and `pinv` is 0.9–1.1× (it is bounded by `svd`).

#### Schur and Hessenberg forms (`schur`, `hessenberg`)

`schur(a, output="real", sort=None)` returns `(t, z)` with `a = z @ t @ z.conj().T`, as `scipy.linalg.schur`: `t` is upper triangular for complex input or `output="complex"`, and upper quasi-triangular (2x2 diagonal blocks for complex conjugate eigenvalue pairs) for real input. `sort` (`"lhp"`, `"rhp"`, `"iuc"`, `"ouc"` or a callable) moves the selected eigenvalues to the top left and adds `sdim`, their number, to the result; a callable gets `(re, im)` for real output when it takes two arguments, else the complex eigenvalue. Sorting needs LAPACK (`trsen`). `hessenberg(a, calc_q=False)` returns `h`, or `(h, q)`, with `a = q @ h @ q.conj().T` and `h` zero below the subdiagonal. LAPACK `gees` and `gehrd`/`orghr` (`unghr`), or Eigen's `RealSchur`/`ComplexSchur` and `HessenbergDecomposition`; real `schur` and both `hessenberg`s are on par with SciPy, which calls the same LAPACK routines, and complex `schur` is 1.0–2.9× faster (n = 50–500), as pEigen calls Accelerate's classic `zgees` (see below).

```python
T, Z = linalg.schur(A)                       # real Schur form
T, Z, sdim = linalg.schur(A, sort="lhp")     # stable eigenvalues first: Z[:, :sdim] spans their invariant subspace
H, Q = linalg.hessenberg(A, calc_q=True)
```

#### Matrix functions (`expm`, `sqrtm`, `logm`, `fractional_matrix_power`, ...)

These follow `scipy.linalg` and run Eigen's algorithms (its `MatrixFunctions` module), on real or complex input:

| Function | Algorithm | Notes |
|----------|-----------|-------|
| `expm(a)` | Scaling and squaring with a degree 3–13 Padé approximant (Higham 2005, as Eigen's `exp()`); LAPACK solve | Real for real `a`. |
| `sqrtm(a)` | Schur form, then Eigen's (quasi-)triangular square root | `LinAlgError` for an exactly singular matrix without a square root, e.g. `[[0, 1], [0, 0]]` (SciPy returns `inf`). |
| `logm(a)` | Schur form, then Eigen's inverse scaling and squaring | `LinAlgError` for an exactly singular matrix (SciPy warns and returns an approximation). |
| `fractional_matrix_power(a, t)` | Integer `t`: repeated squaring (of `inv(a)` for `t < 0`). Otherwise Schur form and Eigen's Schur–Padé algorithm | A singular `a` works when its zero eigenvalues are semisimple, and raises `LinAlgError` otherwise (SciPy returns zeros for `[[0, 1], [0, 0]] ** 0.5`). |
| `cosm`, `sinm`, `coshm`, `sinhm` | From `expm`, as SciPy: `cosm(a) = Re expm(1j a)` for real `a` | |

For real `a`, `sqrtm`, `logm` and non-integer powers return a real array unless `a` has a negative real eigenvalue, where the principal value is complex; the real Schur form decides this exactly. SciPy's `logm` and `fractional_matrix_power` decide from the size of the result's imaginary part, so they can return a complex array with a small spurious imaginary part where the result is real (with an eigenvalue pair close to the negative real axis, for example). A singular matrix is detected only when its Schur form has an exactly zero eigenvalue; a nearly singular one gives large, inaccurate entries, as in SciPy. The Schur form comes from LAPACK `gees` (2.2–2.8× faster than Eigen's `RealSchur`/`ComplexSchur` at n = 500); `method="eigen"` uses Eigen's, and Eigen's own `exp()`. Inputs with infs or NaNs raise `LinAlgError`. Unlike SciPy, these functions, `schur`, `hessenberg` and `eigh(a, b)` take one 2D matrix (no stacked `(..., n, n)` input) and compute in `float64`/`complex128`; SciPy's LAPACK tuning arguments (`lwork`, `overwrite_a`, `check_finite`) and `eigh`'s `eigvals_only`, `subset_by_index`, `subset_by_value` and `driver` are not supported, and `schur`'s `sort` is keyword-only.

```python
E = linalg.expm(A)
X = linalg.sqrtm(A)                          # X @ X == A
L = linalg.logm(A)                           # expm(L) == A
P = linalg.fractional_matrix_power(A, 0.3)
```

**Performance** relative to SciPy 1.18, `method="auto"`, Apple M1 Pro, median of 5 runs (`python benchmarks/bench_dense.py --matfuncs`); real / complex input:

| Routine | 50 | 200 | 500 |
|---------|----|-----|-----|
| `expm` | 1.2× / 1.2× | 1.2× / 1.2× | 1.4× / 1.4× |
| `sqrtm` | 1.2× / 2.5× | 1.1× / 1.1× | 1.0× / 1.4× |
| `logm` | 2.5× / 3.0× | 1.3× / 1.1× | 0.94× / 1.2× |
| `fractional_matrix_power` | 2.3× / 2.5× | 1.1× / 1.1× | 0.80× / 1.2× |
| `cosm` | 1.2× / 1.2× | 1.2× / 1.2× | 1.4× / 1.4× |
| `schur` | 1.0× / 2.9× | 1.0× / 1.0× | 1.0× / 1.4× |

Above n ≈ 200 most of the time is the Schur form: faster for complex input (Accelerate's classic `zgees`), on par for real input; at n = 500 real `logm` and `fractional_matrix_power` are slower (0.94× and 0.80×), the time going to Eigen's triangular logarithm and power kernels.

#### Matrix norm (`norm`)

The 2D default Frobenius fast path uses a zero-copy reduction over contiguous storage (BLAS-accelerated when BLAS is linked). Non-contiguous inputs are copied once in the extension. Other `ord` / `axis` combinations delegate to `numpy.linalg.norm`.

```python
n = linalg.norm(A)
```

### `peigen.sparse`

Requires SciPy (`pip install "peigentux[sparse]"`). Sparse matrices are accepted in any SciPy format (`*_matrix` or `*_array`); inputs are converted to CSC internally when needed. `int32` or `int64` index arrays and data of any real or complex dtype are accepted (converted to `int32` and `float64` or `complex128` copies when needed). Non-canonical inputs (unsorted or duplicate entries) are canonicalized on a copy; the caller's matrix is never modified. Matrices whose dimensions or nonzero count exceed the 32-bit range raise `ValueError`.

Every sparse routine takes complex matrices and right-hand sides, computed in `complex128`. Where a routine needs a symmetric matrix it needs a Hermitian one instead: CG and MINRES, `cholesky` (`L D L^H`, with real `D`; `slogdet`'s sign stays real, since a Hermitian determinant is real) and `eigsh` (real eigenvalues, complex eigenvectors). Least squares uses `A^H` where it uses `A^T` for real input. `cholesky` reads one triangle, so it cannot tell a Hermitian matrix from a complex *symmetric* one (common in wave problems with absorbing boundaries), which it would factor as a different matrix; it does reject a complex matrix whose diagonal is not real, which catches most of them. Solve complex symmetric matrices with LU. A complex right-hand side with a real matrix runs on the real factorization or solver, with the real and imaginary parts as separate columns, so it costs about two real solves and makes no complex copy of the matrix (`solve_stats` is the exception: it reports one complex solve); a real right-hand side with a complex matrix is promoted. Complex MINRES runs on the equivalent real symmetric system of twice the size (Eigen's MINRES is real only), which takes the same number of iterations.

- `spmm(a, b)`
- `spspmm(a, b)`
- `solve(a, b, method="auto", tol=1e-8, maxiter=None, preconditioner="none", ilu_fill_factor=10, ilu_drop_tol=1e-4, restart=30)`
- `solve_stats(a, b, method="cg", ...)` (any iterative method)
- `factorize(a, method="auto")` → `SparseFactorized`
- `cholesky(a, mode="ldlt", ordering="amd", lower=True, shift=0.0)` → `SparseCholesky`
- `lstsq(a, b, method="augmented", damp=0.0, refine=True)`, `SparseLeastSquares(a, method="augmented", damp=0.0)`
- `eigsh(a, k=6, M=None, sigma=None, which="LM", v0=None, ncv=None, maxiter=None, tol=0, return_eigenvectors=True)`
- `to_dense(a)`
- `from_coo(data, row, col, shape)`

#### Sparse @ dense multiply (`spmm`)

Compute `Y = A @ B` where `A` is sparse and `B` is dense. Equivalent to SciPy/NumPy `A @ B` with a sparse left factor.

```python
Y = sparse.spmm(A, B)   # A: (m, n) sparse, B: (n, k) dense → (m, k) dense
```

**Requirements and behavior:**

- `A` must be 2D sparse. CSR and CSC are used as they are; other formats are converted to CSR.
- `B` must be a 2D array with shape `(n, k)` where `n = A.shape[1]`. Any memory layout works; C-ordered `B` avoids a copy. The result is complex if `A` or `B` is (a complex `B` with a real `A` is multiplied as its real and imaginary parts).
- Releases the GIL while multiplying.
- Raises `ValueError` on dimension mismatch.

#### Sparse @ sparse multiply (`spspmm`)

Compute `C = A @ B` with sparse factors. Returns a new SciPy CSC matrix.

```python
C = sparse.spspmm(A, B)   # A: (m, n), B: (n, k) → CSC (m, k)
```

**Requirements and behavior:**

- Both operands must be 2D sparse (converted to CSC).
- Raises `ValueError` if inner dimensions disagree.
- Exact zeros are dropped from the result, which is returned as `scipy.sparse.csc_matrix`.

#### Sparse linear solve (`solve`)

Solve `A x = b` for a square sparse matrix `A`. Supports direct and iterative backends. `b` may be a 1D vector or a 2D array with multiple right-hand sides; a 1D `b` returns a 1D `x`.

```python
# Direct LU (default for method="auto")
x = sparse.solve(A, b, method="lu")
X = sparse.solve(A, B, method="lu")

# Conjugate gradient on SPD systems
x = sparse.solve(A, b, method="cg")
x = sparse.solve(A, b, method="cg", preconditioner="jacobi")
x = sparse.solve(A, b, method="cg", preconditioner="ichol")

# MINRES on symmetric indefinite systems (shifted operators, saddle points)
x = sparse.solve(A, b, method="minres")
x = sparse.solve(A, b, method="minres", preconditioner="jacobi")

# GMRES or BiCGSTAB for general square systems
x = sparse.solve(A, b, method="gmres", preconditioner="ilu")
x = sparse.solve(A, b, method="gmres", restart=50)
x = sparse.solve(A, b, method="bicgstab", tol=1e-8, maxiter=5000)
```

| Parameter | Description |
|-----------|-------------|
| `method="auto"` | Direct solve via Eigen `SparseLU` (same as `method="lu"`). |
| `method="lu"` | Factorize with `SparseLU` and solve each RHS column. |
| `method="cholesky"` | Symmetric `A` only (lower triangle read): one-shot `SimplicialLDLT`, equivalent to `cholesky(A).solve(b)`. Usually much faster than LU for SPD systems. |
| `method="cg"` | Conjugate gradient for symmetric positive definite `A`. |
| `method="minres"` | MINRES for symmetric `A` that may be indefinite (both triangles stored). |
| `method="gmres"` | Restarted GMRES for general square `A`. |
| `method="bicgstab"` | BiCGSTAB for general square `A`. |
| `tol=1e-8` | Relative residual tolerance for iterative methods (`norm(Ax-b)/norm(b)`). |
| `maxiter=None` | Iteration cap for the iterative methods. Default: `2 * n` where `n = A.shape[0]`. For GMRES it counts inner iterations, not restart cycles. |
| `restart=30` | GMRES only. Krylov basis size between restarts: larger converges in fewer iterations but stores `restart` vectors of length `n`. |
| `preconditioner="none"` | Identity preconditioner (unpreconditioned). BiCGSTAB always applies Eigen's diagonal scaling. |
| `preconditioner="jacobi"` | CG, MINRES, GMRES. Diagonal (Jacobi) preconditioner; for MINRES it is `1 / abs(diag(A))`, which stays positive definite (as MINRES requires) when the diagonal has negative entries. |
| `preconditioner="ichol"` | CG only. Zero-fill incomplete Cholesky via Eigen `IncompleteCholesky`, in the matrix's own ordering (symmetric, so it suits CG). |
| `preconditioner="ilu"` | GMRES: incomplete LU via Eigen `IncompleteLUT`. CG: **deprecated** (`DeprecationWarning`; removal planned for 3.0), because `IncompleteLUT` is not symmetric and CG can fail to converge with it; use `"ichol"`. |
| `ilu_fill_factor=10` | With `preconditioner="ilu"`. Fill-ratio upper bound passed to `IncompleteLUT`. |
| `ilu_drop_tol=1e-4` | With `preconditioner="ilu"`. Drop tolerance for `IncompleteLUT`. |

**Requirements and behavior:**

- `A` must be square sparse; `b` must have length `n` (1D) or shape `(n, k)` (2D).
- A preconditioner a method doesn't support (see the table above; BiCGSTAB and the direct methods take none) raises `ValueError`.
- Iterative solvers raise `RuntimeError` if they do not converge within `maxiter` at the requested tolerance.
- Iterative solves release the GIL, so other Python threads keep running (and several solves can run in parallel threads).
- Convergence is judged by the true residual. Eigen's solvers stop on a recursively updated residual, which can drift from the true `norm(b - Ax)/norm(b)` (badly so for BiCGSTAB on convection-dominated problems). After each solve pEigen recomputes the true residual; if it is more than 10x above `tol`, the solver restarts from its current iterate with its own stopping test tightened by the amount it missed (up to 5 times, within the same `maxiter` budget), and raises `RuntimeError` if the residual still misses or a restart fails to halve it. A `tol` below what double precision can reach for the problem therefore raises instead of returning a less accurate answer.
- LU raises `RuntimeError` if factorization or solve fails.

**When to use which method:**

| Method | Matrix structure | Backend |
|--------|------------------|---------|
| `"lu"` / `"auto"` | General square | Eigen `SparseLU` |
| `"cholesky"` | Symmetric positive definite | Eigen `SimplicialLDLT` |
| `"cg"` | Symmetric positive definite | Eigen `ConjugateGradient` |
| `"minres"` | Symmetric, possibly indefinite | Eigen `MINRES` |
| `"gmres"` | General square, nonsymmetric | Eigen `GMRES` (Householder Arnoldi, restarted) |
| `"bicgstab"` | General square, nonsymmetric | Eigen `BiCGSTAB` |

Pick the Krylov method by the matrix: CG for symmetric positive definite, MINRES for symmetric indefinite (CG has no convergence guarantee there and can break down), GMRES or BiCGSTAB for nonsymmetric. GMRES minimizes the residual at every step, so its convergence is smooth and it is the more robust of the two, at the cost of storing `restart` basis vectors; BiCGSTAB uses constant memory and often fewer matrix products, but its residual can stagnate or jump. GMRES with `preconditioner="ilu"` usually needs a small fraction of the iterations (6 instead of 218 on a 40×40 convection–diffusion grid). `IncompleteLUT` does not pivot, though, and can break down on indefinite or badly scaled matrices; the true-residual check then raises instead of returning a wrong answer.

GMRES is left-preconditioned (it stops on the residual of `M⁻¹Ax = M⁻¹b`), and SciPy's `minres` stops on a residual relative to `‖A‖‖x‖` rather than `‖b‖`: at `rtol=1e-8` it returned true relative residuals of 1e-5 to 1e-3 on a shifted 2D Laplacian. pEigen's `tol` always means the true `norm(b - Ax)/norm(b)`, checked after every solve.

**Performance** (Apple M1 Pro, single right-hand side, n = 1,024–16,384, `python benchmarks/bench_sparse.py`): MINRES is 1.2–3.5× faster than SciPy's `minres` on a shifted 2D Laplacian, with SciPy's `rtol` tightened until it reaches the same true residual. GMRES(30) on advection–diffusion is on par with SciPy's `gmres` (n = 16,384) to 5.5× faster unpreconditioned, and 1.7–2.2× faster with ILU (SciPy using `spilu` with the same fill and drop settings). Unpreconditioned, both libraries take the same number of iterations, so the gain is per-iteration overhead and is largest on small problems.

CG preconditioners: for Poisson-like operators `"ichol"` typically halves the iteration count (on a 100x100 5-point Laplacian: 186 iterations unpreconditioned, 77 with `"ichol"`); `"jacobi"` helps when the diagonal varies a lot. For a repeated or hard SPD solve, a direct `cholesky(A)` is often faster still.

#### Iterative solver diagnostics (`solve_stats`)

Return iteration count and residuals from an iterative solve (`method="cg"`, `"minres"`, `"gmres"` or `"bicgstab"`) without changing the `solve` API. Useful for checking convergence or comparing methods and preconditioners.

```python
stats = sparse.solve_stats(A, b, method="cg", preconditioner="ichol")
print(stats["iterations"], stats["error"], stats["residual"])
```

| Key | Description |
|-----|-------------|
| `"iterations"` | Iterations performed, including any restart (inner iterations for GMRES). |
| `"error"` | Eigen's own relative residual estimate (for preconditioned GMRES, of the preconditioned residual). |
| `"residual"` | True relative residual `norm(b - Ax) / norm(b)` of the returned solution. |

**Requirements and behavior:**

- Only the iterative methods; `"auto"`, `"lu"` and `"cholesky"` raise `ValueError`.
- Requires a single RHS column (1D `b` or `(n, 1)` array).
- Accepts the same `tol`, `maxiter`, `preconditioner`, `ilu_fill_factor`, `ilu_drop_tol` and `restart` arguments as `solve`.
- Raises `RuntimeError` if the solver does not converge (same as `solve`, including the true-residual check).

#### Sparse LU factorization (`factorize`)

Precompute a reusable LU factorization for repeated solves with different right-hand sides. Wraps Eigen `SparseLU` (analyze + factorize once, solve many times).

```python
fac = sparse.factorize(A)
x = fac.solve(b)       # 1D or 2D b; returns ndarray (2D if b is 2D)
X = fac.solve(B)
```

| Parameter | Description |
|-----------|-------------|
| `method="auto"` | Only option today; uses Eigen `SparseLU`. |

**Requirements and behavior:**

- `A` must be square sparse.
- `fac.solve(b)` requires `b` with shape `(n,)` or `(n, k)` matching `A.shape[0]`.
- Raises `RuntimeError` if factorization fails; `ValueError` on shape mismatch at solve time.
- The factorized object holds the pattern and numeric factors; reuse it when solving many systems with the same `A`.

The returned object is a `peigen.sparse.SparseFactorized` (also exported as `peigen.decomp.SparseFactorized`, so `decomp.SparseFactorized(A)` is equivalent) and exposes `.shape`.

#### Sparse Cholesky (`cholesky`)

Factorize a sparse symmetric matrix once and reuse it. Wraps Eigen's `SimplicialLDLT` / `SimplicialLLT` and (experimental) `MultifrontalLDLT` with a fill-reducing ordering, so it needs no extra native dependency (no SuiteSparse/CHOLMOD) and is MPL2-licensed.

```python
fac = sparse.cholesky(K)                 # P K P^T = L D L^T, AMD ordering
x = fac.solve(b)                         # 1D or 2D b; many RHS are solved in one blocked pass
sign, logdet = fac.slogdet()             # like numpy.linalg.slogdet, without overflow

fac.refactorize(K_new)                   # new values, same sparsity pattern: reuses the symbolic analysis
fac.refactorize(K_new, shift=1e-6)       # factorize K_new + 1e-6 * I

reg = sparse.cholesky(K, shift=0.1)      # factorize K + 0.1 * I (regularization / GP jitter)
up = sparse.cholesky(sp.triu(K), lower=False)  # only one triangle is read

kkt = sparse.cholesky(K_indefinite, mode="multifrontal")  # pivoted LDL^T for indefinite matrices
n_pos, n_neg, n_zero = kkt.inertia      # eigenvalue sign counts, from the pivots of D

L, D, p = fac.L(), fac.D(), fac.P()      # the factors: K[p][:, p] == L @ D @ L.T (L.conj().T if complex)
```

| Parameter | Description |
|-----------|-------------|
| `mode="ldlt"` | `L D L^T` (no square roots). Default. Also factorizes some symmetric indefinite matrices, but without stability pivoting, so prefer SPD input. |
| `mode="llt"` | Standard Cholesky `L L^T`; requires positive definiteness. |
| `mode="multifrontal"` | *Experimental.* `L D L^T` computed as a tree of dense frontal matrices with level-3 updates (Eigen `MultifrontalLDLT`). Much faster on high-fill problems such as 3D meshes. `D` has 1x1 and 2x2 blocks chosen by threshold pivoting, so it is stable on symmetric **indefinite** matrices (KKT / saddle-point systems). |
| `ordering="amd"` | Approximate minimum degree fill-reducing ordering. Default. |
| `ordering="natural"` | No reordering (useful only for banded matrices or debugging). |
| `lower=True` | Read the lower triangle of `a`. `lower=False` reads the upper triangle. |
| `shift=0.0` | Factorize `a + shift * I`. |

`SparseCholesky` methods and properties: `solve(b)`, `refactorize(a, *, shift=None)` (`None` keeps the current shift), `slogdet()`, `logdet()`, `inertia` (`(positive, negative, zero)` eigenvalue counts, by Sylvester's law of inertia), `L()`, `D()` and `P()` (the factors as SciPy CSC matrices and the permutation as an index array, with `(A + shift*I)[p][:, p] == L @ D @ L.T` as in scikit-sparse; `L` has its diagonal stored, unit except for `llt`, and `D` is the identity for `llt` and has 2x2 blocks for `multifrontal`), `shape`, `mode`, `ordering`, `shift`, and `factor_nnz` (stored nonzeros in `L`, a measure of fill-in; for `multifrontal` it includes explicit zeros of merged fronts).

**Requirements and behavior:**

- `a` must be square. It is not checked for symmetry: only the selected triangle is referenced, as with `linalg.eigh`.
- Raises `numpy.linalg.LinAlgError` if factorization breaks down: `mode="llt"` on a matrix that is not positive definite, or a zero or non-finite pivot.
- For indefinite matrices use `mode="multifrontal"`; `mode="ldlt"` does not pivot and can be inaccurate or fail on them. `multifrontal`'s permutation also depends on the matrix's values (delayed pivots), and it does not scale the matrix, so badly scaled input should be equilibrated first.
- `refactorize` raises `ValueError` if the sparsity pattern (including explicit zeros) differs from the original matrix; create a new factorization instead.
- `logdet()` raises `ValueError` if the determinant is not positive; use `slogdet()` for indefinite input.
- Also exported as `peigen.decomp.SparseCholesky`.

**Performance.** `benchmarks/bench_cholesky.py` compares against SciPy SuperLU (`splu`) and, if scikit-sparse is installed, CHOLMOD. Eigen's factorization is *simplicial* (no dense supernode kernels), which sets its range. Measured on an Apple M1 Pro with the bundled Eigen (master, 2026-11-22):

- **Low-fill problems (2D meshes, graph Laplacians):** factorization is 1.8–5.6× faster than SciPy's default `splu`, 1.2–2× faster than `splu` configured for symmetric matrices, and 8–32% faster than CHOLMOD's simplicial mode. Solves with many right-hand sides use a blocked kernel and beat every CHOLMOD mode on these problems.
- **High-fill problems (3D meshes, very large 2D grids):** supernodal solvers win. CHOLMOD's default mode was about 4× faster on a 512² grid and 20–45× faster on a 40³ grid (20–30× single-threaded), and symmetric-mode `splu` was up to about 1.7× faster. pEigen is still 1.8–2.4× faster than default `splu` there.
- Single-RHS solves are 1.5–1.7× slower than CHOLMOD's on low-fill problems, and up to 2.8× slower on 3D meshes.
- **`mode="multifrontal"` (experimental)** uses dense fronts, so it changes the high-fill picture: it factors 3D meshes 3–9× faster than `ldlt` (40³ grid: 10.8 s → 1.25 s) and is within about 15% of CHOLMOD's supernodal mode on 2D meshes and graphs. On 3D meshes it is still 1.3–3.6× slower than CHOLMOD with the same AMD ordering. Single-RHS solves are on par with CHOLMOD's. Solves with many right-hand sides use a supernodal blocked kernel and were the fastest of all tested solvers on every problem (32 RHS): 1.06–1.55× faster than `ldlt` on low-fill problems, 3–5.7× faster on 3D meshes, and 1.2–4.2× faster than CHOLMOD's best mode. That kernel's copy of `L` is built on the first many-RHS solve after each factorization, a one-time cost of 0.25–0.65× the factorization (2–9 steady-state solves), and it roughly doubles the factor's memory. `ldlt` stays the default while `multifrontal` is experimental.

#### Sparse least squares (`lstsq`)

Minimize `||A x - b||^2 + damp^2 ||x||^2` for a sparse `A` (`m x n`, any shape). `damp=0` is ordinary least squares; `damp > 0` adds ridge (Tikhonov) regularization, as in SciPy's `lsqr(..., damp=)`.

```python
x = sparse.lstsq(A, b)                          # method="augmented", damp=0
x = sparse.lstsq(A, b, method="normal")
x = sparse.lstsq(A, b, method="qr", damp=1e-3)

ls = sparse.SparseLeastSquares(A)               # factorize once ...
X = ls.solve(B)                                 # ... then solve for many right-hand sides (columns of B)
```

| `method` | Factorization | Use it when |
|----------|---------------|-------------|
| `"augmented"` | Multifrontal LDLᵀ (Eigen `MultifrontalLDLT`) of `[[αI, A], [Aᵀ, −(damp²/α)I]] [r/α; x] = [b; 0]`, with `α = max|aᵢⱼ|`. Default. | General use. It never forms `AᵀA`, so dense rows (a constraint touching every unknown) stay cheap. |
| `"normal"` | Sparse Cholesky (Eigen `SimplicialLDLT`) of `AᵀA + damp²I`. | Every row of `A` is short. About as fast as `"augmented"`, with a smaller factor. |
| `"qr"` | Sparse Householder QR (Eigen `SparseQR`) of `A`, or of `[A; damp·I]`. | `A` is too ill-conditioned for the other two (cond(A) beyond about 1e7) or rank deficient with `damp=0`. Much slower. |

**Accuracy.** `"augmented"` and `"normal"` square the condition number when they factorize, so `solve` applies iterative refinement, with residuals computed from `A` itself. While cond(A) is below roughly 1e7, that makes them as accurate as a dense QR least-squares solve: 1e-16 relative error on a consistent system with cond(A) = 8e6, where the unrefined solve had 3e-5. Beyond that, refinement cannot converge, and `solve` raises `numpy.linalg.LinAlgError` naming `method="qr"` instead of returning an inaccurate answer. `"qr"` works on `A` directly. In our tests it stayed accurate to cond(A) = 3e9, but it loses accuracy when row scales differ by many orders of magnitude (weighted least squares), because Eigen's QR does not pivot rows. `refine=False` skips refinement: fewer solves, but accuracy near cond(A)²·eps and no ill-conditioning check.

**Rank deficiency.** With `damp=0`, `"augmented"` and `"normal"` raise `LinAlgError` at construction when `A` is rank deficient, including any wide `A` (`m < n`). `"qr"` returns a basic solution, with `n − rank` entries set to zero, and reports the numerical rank in `.rank`. That solution is not the minimum-norm one: use `decomp.SVD(A.toarray()).solve(b)` or `damp > 0` for that. With `damp > 0` every method handles any `A`.

**Eigen's SparseQR and row order.** Eigen's `SparseQR` pivots column `k` on row `k` and treats `A[k, k]` as a structural nonzero even when it is zero. On a matrix whose rows are in arbitrary order, R fills in almost completely. For a 9908 × 4900 grid problem it stored 7.9M entries instead of 82k, and the factorization took 41 s instead of 83 ms. `method="qr"` therefore orders the columns with COLAMD and matches every column to a row that has an entry in it, before calling Eigen. R then has the fill of the Cholesky factor of `AᵀA`.

`SparseLeastSquares` properties: `shape`, `method`, `damp`, `factor_nnz` (stored nonzeros of `L`, or of `R` for `"qr"`), `rank` (`"qr"` only, otherwise `None`). `a` must have finite values (`ValueError` otherwise). `solve` releases the GIL. Also exported as `peigen.decomp.SparseLeastSquares`.

**Performance** (Apple M1 Pro, one right-hand side; solve includes refinement):

| Problem | `"augmented"` factor / solve | `"normal"` factor / solve | `"qr"` factor / solve |
|---------|------------------------------|---------------------------|-----------------------|
| 2D grid gradient, 20,305 × 10,000 | 9.6 ms / 1.9 ms | 7.1 ms / 1.8 ms | 424 ms / 4.0 ms |
| 2D grid gradient, 81,627 × 40,000 | 53 ms / 12.5 ms | 54 ms / 10.5 ms | 6.3 s / 34 ms |
| 2D grid gradient, 183,921 × 90,000 | 99 ms / 21 ms | 140 ms / 21 ms | — |
| 2D grid gradient plus one dense row, 9,916 × 4,900 | 5.2 ms / 0.9 ms | 11.6 s / 64 ms | 52 s / 53 ms |

#### Sparse symmetric eigenvalues (`eigsh`)

`k` eigenvalues and eigenvectors of a sparse symmetric `A`, or of the generalized problem `A x = λ M x` with `M` symmetric positive definite (stiffness and mass matrices, for example). The signature and results match `scipy.sparse.linalg.eigsh`, so it is a drop-in replacement.

```python
w, V = sparse.eigsh(A, 10, sigma=0.0)           # the 10 eigenvalues nearest 0 (smallest, for SPD A)
w, V = sparse.eigsh(A, 10, sigma=2.5)           # the 10 nearest 2.5 (interior)
w, V = sparse.eigsh(K, 6, M=Mass, sigma=0.0)    # vibration modes: K x = λ M x
w = sparse.eigsh(A, 5, which="LA", return_eigenvectors=False)  # 5 largest
```

It runs a thick-restart Lanczos method (Wu and Simon) with full reorthogonalization, written for pEigen (no ARPACK). With `sigma`, Lanczos works on the shift-invert operator `(A − σM)⁻¹M`, and `A − σM` is factored once with the multifrontal LDLᵀ, which pivots, so it may be indefinite (an interior `sigma`). Without `sigma` it needs only products with `A` (and a factorization of `M`, if given).

| Parameter | Description |
|-----------|-------------|
| `k` | Number of eigenpairs, `1 <= k < n`. For all of them, use `linalg.eigh` on a dense matrix. |
| `M` | Symmetric positive definite matrix of a generalized problem. Eigenvectors are then `M`-orthonormal. |
| `sigma` | Shift. `which` then applies to `1 / (λ − σ)`, as in SciPy, so the default `"LM"` returns the `k` eigenvalues nearest `sigma`. |
| `which` | `"LM"` / `"SM"` (largest / smallest magnitude), `"LA"` / `"SA"` (largest / smallest algebraic) or `"BE"` (half from each end). Without `sigma`, `"SM"` and `"SA"` usually converge very slowly; use `sigma` instead. |
| `ncv` | Lanczos basis size, `k < ncv <= n`. Default `min(n, max(2k + 1, 20))`. |
| `maxiter` | Restarts allowed. Default `10 n`, as in SciPy. |
| `tol` | Relative accuracy of each Ritz pair; `0` means machine precision. |
| `v0` | Starting vector. Without it, a fixed seed is used, so results are reproducible. |

Eigenvalues come back in ascending order. `A` and `M` must be symmetric with both triangles stored (checked, `ValueError` otherwise) and finite. `LinAlgError` is raised if `A − σM` is singular (`sigma` is an eigenvalue: move it slightly), if `M` is not positive definite, or if Lanczos does not converge within `maxiter` restarts. Without `sigma`, `M` is factored, so its definiteness is checked exactly. With `sigma` only `A − σM` is factored, and `M` may be singular (positive semidefinite, as in ARPACK); a negative diagonal entry, or any vector with `xᵀMx < 0` met during Lanczos, raises instead of returning wrong eigenvalues. The whole computation releases the GIL.

Like ARPACK, it is a single-vector method, so an eigenvalue of high multiplicity is hard for it. A few copies are found (the square-grid Laplacian's double eigenvalues are), but dozens of copies of one eigenvalue next to `sigma`, as at λ = 4 of an `m × m` grid Laplacian, can take thousands of restarts with either code. The same goes for `which="SM"` with `sigma` (the eigenvalues farthest from `sigma`) when `sigma` lies inside the spectrum: those eigenvalues then sit in the interior of the transformed spectrum, where Lanczos converges slowly, and ARPACK often fails there too.

To count the eigenvalues below a value `σ`, without computing them, use the inertia of an LDLᵀ factorization (Sylvester's law): `sparse.cholesky(A - σ*M, mode="multifrontal").inertia[1]`.

**Performance** (Apple M1 Pro, 10 eigenpairs, factorization included, `python benchmarks/bench_eigsh.py`). "ARPACK + CHOLMOD" is SciPy's `eigsh` with a CHOLMOD factorization as `OPinv`, a stronger baseline than SciPy's default SuperLU:

| Problem | SciPy `eigsh` | ARPACK + CHOLMOD | pEigen `eigsh` | vs SciPy |
|---------|---------------|------------------|----------------|----------|
| 2D Laplacian 300 × 313, smallest (`sigma=0`) | 709 ms | 383 ms | 319 ms | 2.2× |
| 3D Laplacian 40³, smallest (`sigma=0`) | 24.4 s | 1.64 s | 2.71 s | 9.0× |
| 2D Laplacian 300 × 313, interior (`sigma=4.001`) | 1.00 s | — | 441 ms | 2.3× |
| 2D Laplacian 300 × 313, largest (`which="LA"`) | 28.6 s | — | 21.0 s | 1.4× |
| 2D Laplacian 300 × 313 with mass matrix, smallest (`sigma=0`) | 734 ms | 410 ms | 343 ms | 2.1× |

Eigenvalues agree with SciPy's to 4e-13 or better. On the 3D mesh, ARPACK + CHOLMOD is faster because CHOLMOD factors `A` faster (0.57 s against 1.48 s, see `cholesky(mode="multifrontal")`); the Lanczos iterations themselves take about as long in both. Without `sigma` the cost is in matrix-vector products and Lanczos iterations, where pEigen was 1.4× faster.

### `peigen.decomp`

- `SVD(a, full_matrices=False)` with `.solve(b, rcond=None)`: minimum-norm least squares via the pseudoinverse. Singular values `<= rcond * max(s)` are treated as zero; `rcond` is relative, as in `numpy.linalg.lstsq`, and defaults to `eps * max(M, N)`.
- `QR(a)`
- `SparseFactorized(a)`
- `SparseCholesky(a, mode="ldlt", ...)`
- `SparseLeastSquares(a, method="augmented", damp=0.0)`
- `LU(a, method="auto")`: `solve(b)`, `det()`, `slogdet()`, and the factors `P`, `p`, `L`, `U` (see `linalg.lu`)
- `Cholesky(a, upper=False, method="auto")`: `solve(b)`, `logdet()`, and the factors `L` and `U` (see `linalg.cholesky`)

## Runtime build report

The installed version is `peigen.__version__` (a PEP 440 string such as `"2.6.0"`, the same as `importlib.metadata.version("peigentux")`).

Check which performance backends were compiled into your installed wheel/extension:

```python
import peigen

print(peigen.__version__)
peigen.show_build_config()
```

Example output:

```text
pEigen build configuration
--------------------------
version:               2.6.0
eigen_version:         5.0.1-dev+master
build_type:            Release
blas_enabled:          True
blas_backend:          accelerate
lapack_enabled:        True
lapack_backend:        accelerate
openmp_enabled:        False
vectorization_enabled: True
eigen_mpl2_only:       True
```

You can also inspect the raw dictionary:

```python
cfg = peigen.build_config()
print(cfg["blas_backend"])
```

From the command line:

```bash
python -c "import peigen; peigen.show_build_config()"
```

## Development

See [DEV.md](DEV.md) for local build, test, benchmark, and release instructions.
