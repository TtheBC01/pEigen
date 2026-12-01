"""Complex input to the sparse routines.

Complex matrices are computed in complex128, with "symmetric" read as Hermitian (CG, MINRES,
Cholesky, eigsh). A complex right-hand side with a real matrix goes through the real factorization
as interleaved real columns; a real one with a complex matrix is promoted.
"""

import numpy as np
import numpy.testing as npt
import pytest

sp = pytest.importorskip("scipy.sparse")
sla = pytest.importorskip("scipy.sparse.linalg")

from peigen import _core, sparse

RNG = np.random.default_rng(20261130)


def crandn(*shape):
    return RNG.standard_normal(shape) + 1j * RNG.standard_normal(shape)


def grid_laplacian(nx, ny=None):
    ny = nx if ny is None else ny
    tx = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(nx, nx))
    ty = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(ny, ny))
    return (sp.kron(sp.eye(ny), tx) + sp.kron(ty, sp.eye(nx))).tocsc()


def magnetic_laplacian(nx, flux=0.3):
    """Hermitian positive definite: a grid Laplacian whose x-links carry a phase (a magnetic field),
    so the off-diagonal entries are genuinely complex."""
    n = nx * nx
    rows, cols, vals = [], [], []
    for y in range(nx):
        for x in range(nx):
            i = y * nx + x
            entries = [(i, i, 4.0 + 0.1)]
            if x + 1 < nx:
                v = -np.exp(1j * flux * y)
                entries += [(i, i + 1, v), (i + 1, i, np.conj(v))]
            if y + 1 < nx:
                entries += [(i, i + nx, -1.0), (i + nx, i, -1.0)]
            for r, c, v in entries:
                rows.append(r)
                cols.append(c)
                vals.append(v)
    return sp.csc_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.complex128)


def general_complex(n, density=0.05, seed=1):
    a = sp.random(n, n, density=density, random_state=seed) + 1j * sp.random(n, n, density=density, random_state=seed + 1)
    return (a + 4 * sp.eye(n)).tocsc()


def hermitian_kkt(nx, m):
    """Hermitian indefinite saddle point [[H, B^H], [B, 0]]: multifrontal needs 2x2 pivots on it."""
    h = magnetic_laplacian(nx)
    n = h.shape[0]
    b = sp.random(m, n, density=0.05, random_state=3) + 1j * sp.random(m, n, density=0.05, random_state=4)
    b = (b + sp.eye(m, n)).tocsc()
    return sp.bmat([[h, b.conj().T], [b, None]], format="csc")


def rel_residual(a, x, b):
    return np.linalg.norm(a @ x - b) / np.linalg.norm(b)


HPD = magnetic_laplacian(12)  # n = 144
GEN = general_complex(150)
KKT = hermitian_kkt(10, 30)  # n = 130, indefinite


# --------------------------------------------------------------------------------- direct solves


@pytest.mark.parametrize("shape", [(), (3,)], ids=["1d", "2d"])
@pytest.mark.parametrize("method", ["auto", "lu"])
def test_lu_solve_matches_scipy(method, shape):
    b = crandn(GEN.shape[0], *shape)
    x = sparse.solve(GEN, b, method=method)
    assert x.dtype == np.complex128 and x.shape == b.shape
    npt.assert_allclose(x, sla.spsolve(GEN, b), rtol=1e-11, atol=1e-13)


def test_cholesky_solve_matches_scipy():
    b = crandn(HPD.shape[0], 2)
    npt.assert_allclose(sparse.solve(HPD, b, method="cholesky"), sla.spsolve(HPD, b), rtol=1e-11, atol=1e-13)


@pytest.mark.parametrize("fmt", ["csc", "csr", "coo"])
def test_formats_and_complex64(fmt):
    a = GEN.asformat(fmt).astype(np.complex64)
    b = crandn(a.shape[0]).astype(np.complex64)
    x = sparse.solve(a, b)
    assert x.dtype == np.complex128
    npt.assert_allclose(x, sla.spsolve(a.astype(np.complex128).tocsc(), b.astype(np.complex128)), rtol=1e-11)


def test_mixed_real_and_complex_operands():
    ar = grid_laplacian(10) + sp.eye(100)
    b = crandn(100, 2)
    # Real matrix, complex b: solved as interleaved real columns.
    for method in ("auto", "cholesky", "cg", "minres", "gmres", "bicgstab"):
        x = sparse.solve(ar, b, method=method, tol=1e-12)
        assert x.dtype == np.complex128
        assert rel_residual(ar, x, b) < 1e-10, method
    x1 = sparse.solve(ar, b[:, 0])
    assert x1.shape == (100,)
    npt.assert_allclose(x1, sla.spsolve(ar, b[:, 0]), rtol=1e-12)
    # Complex matrix, real b: promoted.
    br = RNG.standard_normal(GEN.shape[0])
    npt.assert_allclose(sparse.solve(GEN, br), sla.spsolve(GEN, br.astype(complex)), rtol=1e-11)
    # Object array of complex values (e.g. from a pandas object column).
    npt.assert_allclose(sparse.solve(ar, b[:, 0].astype(object)), x1)


def test_real_matrix_complex_rhs_equals_two_real_solves():
    ar = grid_laplacian(9) + sp.eye(81)
    b = crandn(81)
    x = sparse.solve(ar, b)
    npt.assert_allclose(x.real, sparse.solve(ar, b.real), rtol=1e-13, atol=1e-15)
    npt.assert_allclose(x.imag, sparse.solve(ar, b.imag), rtol=1e-13, atol=1e-15)


def test_factorize_reuses_lu():
    fac = sparse.factorize(GEN)
    assert fac.dtype == np.complex128 and fac.shape == GEN.shape
    b = crandn(GEN.shape[0], 4)
    npt.assert_allclose(fac.solve(b), sla.spsolve(GEN, b), rtol=1e-11, atol=1e-13)
    npt.assert_allclose(fac.solve(b.real), sla.spsolve(GEN, b.real.astype(complex)), rtol=1e-11, atol=1e-13)
    real = sparse.factorize(grid_laplacian(8) + sp.eye(64))
    assert real.dtype == np.float64
    x = real.solve(crandn(64))
    assert x.dtype == np.complex128


def test_singular_complex_lu_raises():
    a = GEN.tolil()
    a[:, 3] = 0
    with pytest.raises(RuntimeError, match="SparseLU"):
        sparse.solve(a.tocsc(), crandn(GEN.shape[0]))


# ----------------------------------------------------------------------------- iterative solves


@pytest.mark.parametrize(
    "method, preconditioner",
    [
        ("cg", "none"),
        ("cg", "jacobi"),
        ("cg", "ichol"),
        ("minres", "none"),
        ("minres", "jacobi"),
        ("gmres", "none"),
        ("gmres", "jacobi"),
        ("gmres", "ilu"),
        ("bicgstab", "none"),
    ],
)
def test_iterative_hermitian(method, preconditioner):
    b = crandn(HPD.shape[0], 2)
    x = sparse.solve(HPD, b, method=method, preconditioner=preconditioner, tol=1e-10)
    assert x.dtype == np.complex128
    assert rel_residual(HPD, x, b) < 1e-9


@pytest.mark.parametrize("method", ["gmres", "bicgstab"])
def test_iterative_general(method):
    b = crandn(GEN.shape[0])
    x = sparse.solve(GEN, b, method=method, tol=1e-10)
    assert rel_residual(GEN, x, b) < 1e-9


def test_minres_on_hermitian_indefinite():
    # MINRES is for symmetric/Hermitian indefinite systems; complex goes through the real embedding.
    b = crandn(KKT.shape[0])
    x = sparse.solve(KKT, b, method="minres", tol=1e-10, maxiter=20000)
    assert rel_residual(KKT, x, b) < 1e-9


def test_minres_embedding_takes_complex_iteration_count():
    # The real embedding of a Hermitian system needs about as many MINRES iterations as CG does on
    # the HPD matrix (not twice as many).
    b = crandn(HPD.shape[0])
    minres = sparse.solve_stats(HPD, b, method="minres", tol=1e-10)
    cg = sparse.solve_stats(HPD, b, method="cg", tol=1e-10)
    assert minres["iterations"] <= 1.5 * cg["iterations"]
    assert minres["residual"] < 1e-9


def test_cg_on_non_hermitian_fails_loudly():
    b = crandn(GEN.shape[0])
    with pytest.raises(RuntimeError, match="ConjugateGradient"):
        sparse.solve(GEN, b, method="cg", maxiter=200)


def test_solve_stats():
    b = crandn(HPD.shape[0])
    st = sparse.solve_stats(HPD, b, method="cg", tol=1e-10)
    assert st["iterations"] > 0 and st["residual"] < 1e-9
    # Real matrix and complex b: one complex solve (not two real ones).
    ar = grid_laplacian(10) + sp.eye(100)
    st = sparse.solve_stats(ar, crandn(100), method="cg", tol=1e-10)
    assert st["residual"] < 1e-9
    with pytest.raises(ValueError, match="single RHS"):
        sparse.solve_stats(HPD, crandn(HPD.shape[0], 2), method="cg")


# ------------------------------------------------------------------------------------- Cholesky


@pytest.mark.parametrize("ordering", ["amd", "natural"])
@pytest.mark.parametrize("mode", ["ldlt", "llt", "multifrontal"])
@pytest.mark.parametrize("lower", [True, False])
def test_cholesky_hermitian(mode, ordering, lower):
    tri = sp.tril(HPD).tocsc() if lower else sp.triu(HPD).tocsc()
    fac = sparse.cholesky(tri, mode=mode, ordering=ordering, lower=lower)
    assert fac.dtype == np.complex128
    for b in (crandn(HPD.shape[0]), crandn(HPD.shape[0], 5)):
        x = fac.solve(b)
        assert x.shape == b.shape
        assert rel_residual(HPD, x, b) < 1e-13
    # Factors: As[p][:, p] = L D L^H.
    p, L, D = fac.P(), fac.L(), fac.D()
    assert L.dtype == D.dtype == np.complex128
    dense = HPD.toarray()
    npt.assert_allclose((L @ D @ L.conj().T).toarray(), dense[p][:, p], atol=1e-12)
    sign, logabs = fac.slogdet()
    want = np.linalg.slogdet(dense)
    assert isinstance(sign, float) and sign == 1.0
    npt.assert_allclose(logabs, want.logabsdet, rtol=1e-12)
    assert fac.logdet() == pytest.approx(want.logabsdet, rel=1e-12)
    assert fac.inertia == (HPD.shape[0], 0, 0)


def test_cholesky_real_rhs_and_shift():
    fac = sparse.cholesky(HPD, shift=2.5)
    b = RNG.standard_normal(HPD.shape[0])
    shifted = HPD + 2.5 * sp.eye(HPD.shape[0])
    x = fac.solve(b)
    assert x.dtype == np.complex128
    assert rel_residual(shifted, x, b) < 1e-13
    assert fac.shift == 2.5


def test_multifrontal_hermitian_indefinite_uses_2x2_pivots():
    fac = sparse.cholesky(KKT, mode="multifrontal")
    n = KKT.shape[0]
    want_neg = 30  # the constraint block
    assert fac.inertia == (n - want_neg, want_neg, 0)
    sign, logabs = fac.slogdet()
    ref = np.linalg.slogdet(KKT.toarray())
    assert sign == (-1.0) ** want_neg
    npt.assert_allclose(logabs, ref.logabsdet, rtol=1e-11)
    D = fac.D()
    offdiag = sp.tril(D, -1)
    assert offdiag.nnz > 0, "expected 2x2 pivot blocks"
    npt.assert_allclose(D.toarray(), D.toarray().conj().T)  # Hermitian blocks
    p, L = fac.P(), fac.L()
    npt.assert_allclose((L @ D @ L.conj().T).toarray(), KKT.toarray()[p][:, p], atol=1e-11)
    for b in (crandn(n), crandn(n, 6)):  # one RHS: Eigen's solve; several: the supernodal kernel
        assert rel_residual(KKT, fac.solve(b), b) < 1e-11


def test_multifrontal_dense_supernode_kernel():
    # Large enough fronts (order * width >= 1024) take the dense TRSM / GEMM path of the blocked
    # many-RHS solve, with conjugated blocks on the way back.
    n = 12
    a = sp.kron(sp.eye(n), magnetic_laplacian(n)) + sp.kron(grid_laplacian(n, 1).tocsc(), sp.eye(n * n))
    a = (a - 3.0 * sp.eye(a.shape[0])).tocsc()  # indefinite
    fac = sparse.cholesky(a, mode="multifrontal")
    b = crandn(a.shape[0], 8)
    assert rel_residual(a, fac.solve(b), b) < 1e-10
    one = fac.solve(b[:, 0])
    npt.assert_allclose(fac.solve(b)[:, 0], one, rtol=1e-9, atol=1e-12)


def test_cholesky_refactorize():
    fac = sparse.cholesky(HPD)
    a2 = HPD.copy()
    a2.data = a2.data * 2.0
    b = crandn(HPD.shape[0])
    npt.assert_allclose(fac.refactorize(a2).solve(b), sparse.cholesky(a2).solve(b), rtol=1e-13)
    real = sparse.cholesky(grid_laplacian(6) + sp.eye(36))
    with pytest.raises(TypeError, match="complex"):
        real.refactorize((grid_laplacian(6) + sp.eye(36)) * (1 + 0j) + 1e-3j * sp.eye(36))


def test_cholesky_rejects_complex_symmetric():
    # Complex symmetric (A == A.T, not Hermitian), as in a damped Helmholtz problem: its diagonal
    # is complex, which cholesky catches rather than factoring a different matrix.
    helmholtz = (grid_laplacian(8) - (1.0 + 0.2j) * sp.eye(64)).tocsc()
    with pytest.raises(ValueError, match="Hermitian"):
        sparse.cholesky(helmholtz)
    with pytest.raises(ValueError, match="Hermitian"):
        sparse.solve(helmholtz, crandn(64), method="cholesky")
    x = sparse.solve(helmholtz, crandn(64), method="lu")  # the suggested route
    assert np.isfinite(x).all()


def test_cholesky_not_positive_definite():
    with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
        sparse.cholesky(KKT, mode="llt")


# -------------------------------------------------------------------------------- least squares


def tall_complex(m=200, n=60, seed=5):
    a = sp.random(m, n, density=0.06, random_state=seed) + 1j * sp.random(m, n, density=0.06, random_state=seed + 1)
    return (a + sp.eye(m, n)).tocsc()


@pytest.mark.parametrize("method", ["augmented", "normal", "qr"])
@pytest.mark.parametrize("damp", [0.0, 0.7])
def test_lstsq_complex(method, damp):
    a = tall_complex()
    b = crandn(a.shape[0], 2)
    stacked = np.vstack([a.toarray(), damp * np.eye(a.shape[1])])
    want = np.linalg.lstsq(stacked, np.vstack([b, np.zeros((a.shape[1], 2))]), rcond=None)[0]
    solver = sparse.SparseLeastSquares(a, method=method, damp=damp)
    assert solver.dtype == np.complex128
    x = solver.solve(b)
    assert x.dtype == np.complex128
    npt.assert_allclose(x, want, rtol=1e-10, atol=1e-12)
    npt.assert_allclose(solver.solve(b[:, 0]), want[:, 0], rtol=1e-10, atol=1e-12)
    npt.assert_allclose(solver.solve(b.real), np.linalg.lstsq(stacked, np.vstack([b.real, np.zeros((a.shape[1], 2))]), rcond=None)[0],
                        rtol=1e-10, atol=1e-12)


def test_lstsq_real_matrix_complex_rhs():
    a = tall_complex().real.tocsc()
    b = crandn(a.shape[0])
    want = np.linalg.lstsq(a.toarray(), b, rcond=None)[0]
    for method in ("augmented", "normal", "qr"):
        npt.assert_allclose(sparse.lstsq(a, b, method=method), want, rtol=1e-9, atol=1e-11)


def test_lstsq_complex_rank_deficient():
    a = tall_complex().tolil()
    a[:, 5] = a[:, 4].toarray() * (2 - 1j)
    a = a.tocsc()
    with pytest.raises(np.linalg.LinAlgError, match="rank deficient"):
        sparse.lstsq(a, crandn(a.shape[0]))
    assert sparse.SparseLeastSquares(a, method="qr").rank == a.shape[1] - 1


# ---------------------------------------------------------------------------------------- eigsh


def test_eigsh_hermitian_matches_dense():
    dense = HPD.toarray()
    ref = np.linalg.eigvalsh(dense)
    for which, want in (("LA", ref[-4:]), ("SA", ref[:4]), ("LM", ref[-4:])):
        w, v = sparse.eigsh(HPD, 4, which=which)
        assert v.dtype == np.complex128 and w.dtype == np.float64
        npt.assert_allclose(w, want, rtol=1e-10)
        npt.assert_allclose(HPD @ v, v * w, atol=1e-9)
        npt.assert_allclose(v.conj().T @ v, np.eye(4), atol=1e-10)


def test_eigsh_shift_invert_and_generalized():
    dense = HPD.toarray()
    ref = np.linalg.eigvalsh(dense)
    sigma = 0.5 * (ref[10] + ref[11])
    w, v = sparse.eigsh(HPD, 3, sigma=sigma)
    want = ref[np.argsort(np.abs(ref - sigma))[:3]]
    npt.assert_allclose(w, np.sort(want), rtol=1e-10)
    m = sp.diags(RNG.uniform(1.0, 2.0, HPD.shape[0])).tocsc()
    w, v = sparse.eigsh(HPD, 3, M=m, which="SA")
    npt.assert_allclose(HPD @ v, m @ v * w, atol=1e-9)
    npt.assert_allclose(v.conj().T @ m @ v, np.eye(3), atol=1e-10)
    w2, _ = sparse.eigsh(HPD, 3, M=m, sigma=0.0)
    npt.assert_allclose(w2, w, rtol=1e-9)


def test_eigsh_matches_scipy_on_indefinite():
    w = sparse.eigsh(KKT, 4, sigma=0.1, return_eigenvectors=False)
    want = sla.eigsh(KKT, 4, sigma=0.1, return_eigenvectors=False)
    npt.assert_allclose(np.sort(w), np.sort(want), rtol=1e-9)


def test_eigsh_complex_start_vector():
    # A real matrix with a complex v0 runs in complex arithmetic.
    a = grid_laplacian(10)
    w, v = sparse.eigsh(a, 3, which="SA", v0=crandn(100))
    assert v.dtype == np.complex128
    npt.assert_allclose(w, np.linalg.eigvalsh(a.toarray())[:3], rtol=1e-9)
    npt.assert_allclose(a @ v, v * w, atol=1e-9)


def test_eigsh_rejects_non_hermitian():
    with pytest.raises(ValueError, match="Hermitian"):
        sparse.eigsh(GEN, 2)
    with pytest.raises(ValueError, match="Hermitian"):
        sparse.eigsh(HPD + 1e-3j * sp.eye(HPD.shape[0]), 2)  # complex diagonal


# ----------------------------------------------------------------------------------- products


@pytest.mark.parametrize("fmt", ["csc", "csr"])
def test_spmm_mixed(fmt):
    ac = GEN.asformat(fmt)
    ar = ac.real.asformat(fmt)
    bc = crandn(GEN.shape[1], 3)
    for a, b in ((ac, bc), (ar, bc), (ac, bc.real), (ar, bc.real)):
        got = sparse.spmm(a, b)
        assert got.dtype == np.result_type(a.dtype, b.dtype)
        npt.assert_allclose(got, a @ b, rtol=1e-13, atol=1e-13)
    with pytest.raises(ValueError, match="2D"):
        sparse.spmm(ar, bc[:, 0])


def test_spspmm_mixed():
    ar = GEN.real.tocsc()
    for a, b in ((GEN, GEN), (GEN, ar), (ar, GEN)):
        got = sparse.spspmm(a, b)
        assert got.dtype == np.complex128
        npt.assert_allclose(got.toarray(), (a @ b).toarray(), rtol=1e-13, atol=1e-13)


def test_to_dense_keeps_complex():
    assert sparse.to_dense(GEN).dtype == np.complex128
    npt.assert_array_equal(sparse.to_dense(GEN), GEN.toarray())
    assert sparse.to_dense(GEN.real).dtype == np.float64


# ---------------------------------------------------------------------------- _core guard rails


def test_core_rejects_complex_rhs_for_real_matrix():
    # The Python layer interleaves; called directly, a complex b with a real matrix must not be
    # silently truncated to its real part.
    a = sp.eye(3, format="csc")
    b = np.ones((3, 1)) * 1j
    with pytest.raises(TypeError, match="complex"):
        _core.sparse_solve(a, b)
    with pytest.raises(TypeError, match="complex"):
        _core.spmm(a, b)
    with pytest.raises(TypeError, match="complex"):
        _core.SparseCholesky(a).solve(b)
    with pytest.raises(TypeError, match="complex"):
        _core.sparse_factorize(a).solve(b)


def test_inputs_not_modified():
    a = GEN.copy()
    b = crandn(GEN.shape[0])
    b0 = b.copy()
    sparse.solve(a, b)
    sparse.solve(a, b, method="gmres")
    sparse.cholesky(HPD).solve(b[: HPD.shape[0]])
    npt.assert_array_equal(a.toarray(), GEN.toarray())
    npt.assert_array_equal(b, b0)


# ------------------------------------------------------------------ review follow-ups: coverage


def test_complex_scalar_parameters_are_refused():
    # float() would keep only the real part of a NumPy complex scalar (with just a warning).
    for value in (np.complex128(1 + 2j), 1 + 2j):
        with pytest.raises(TypeError, match="shift must be real"):
            sparse.cholesky(HPD, shift=value)
        with pytest.raises(TypeError, match="shift must be real"):
            sparse.cholesky(HPD).refactorize(HPD, shift=value)
        with pytest.raises(TypeError, match="damp must be real"):
            sparse.SparseLeastSquares(tall_complex(), damp=value)
        with pytest.raises(TypeError, match="sigma must be real"):
            sparse.eigsh(HPD, 2, sigma=value)


def test_eigsh_complex_mass_matrix_only():
    a = grid_laplacian(10)
    n = a.shape[0]
    off = sp.random(n, n, density=0.02, random_state=7) * 0.05j
    m = (sp.eye(n) * 2 + off + off.conj().T).tocsc()  # Hermitian positive definite
    for sigma in (None, 0.0):
        w, v = sparse.eigsh(a, 3, M=m, sigma=sigma, which="SA" if sigma is None else "LM")
        assert v.dtype == np.complex128
        npt.assert_allclose(a @ v, m @ v * w, atol=1e-9)
        npt.assert_allclose(v.conj().T @ m @ v, np.eye(3), atol=1e-10)


def test_refactorize_upper_triangle_and_real_values():
    upper = sp.triu(HPD).tocsc()
    fac = sparse.cholesky(upper, lower=False)
    scaled = upper.copy()
    scaled.data = scaled.data * 3.0
    b = crandn(HPD.shape[0])
    assert rel_residual(3.0 * HPD, fac.refactorize(scaled).solve(b), b) < 1e-13
    # A complex factorization accepts a real matrix with the same pattern (promoted).
    lap = (grid_laplacian(8) + sp.eye(64)).tocsc()
    cfac = sparse.cholesky(lap.astype(np.complex128))
    assert rel_residual(2.0 * lap, cfac.refactorize(2.0 * lap).solve(b[:64]), b[:64]) < 1e-13


@pytest.mark.parametrize("method", ["auto", "cholesky", "cg", "minres", "gmres", "bicgstab"])
def test_interleaved_view_does_not_modify_b(method):
    # Real matrix, C-contiguous complex128 b: the real solver gets a view of b's own buffer.
    ar = grid_laplacian(9) + sp.eye(81)
    for b in (crandn(81), crandn(81, 3)):
        b0 = b.copy()
        sparse.solve(ar, b, method=method)
        npt.assert_array_equal(b, b0)
    b = crandn(81, 2)
    b0 = b.copy()
    sparse.factorize(ar).solve(b)
    sparse.cholesky(ar).solve(b)
    sparse.lstsq(ar, b)
    sparse.spmm(ar, b)
    npt.assert_array_equal(b, b0)


def test_spmm_real_matrix_complex_layouts():
    ar = GEN.real.tocsr()
    b = crandn(GEN.shape[1], 6)
    for bb in (np.asfortranarray(b), b[:, ::2], b[::-1]):
        npt.assert_allclose(sparse.spmm(ar, bb), ar @ bb, rtol=1e-13, atol=1e-13)
    ro = b.copy()
    ro.flags.writeable = False
    npt.assert_allclose(sparse.spmm(ar, ro), ar @ b, rtol=1e-13, atol=1e-13)
    npt.assert_allclose(sparse.solve(ar.tocsc(), ro), sla.spsolve(ar.tocsc(), b), rtol=1e-11, atol=1e-13)
