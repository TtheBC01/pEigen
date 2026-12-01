"""sparse.eigsh: Lanczos modes, shift-invert, generalized problems, errors."""

import numpy as np
import numpy.testing as npt
import pytest

sp = pytest.importorskip("scipy.sparse")
sla = pytest.importorskip("scipy.linalg")

from peigen import sparse


def laplacian_2d(nx, ny=None):
    ny = nx if ny is None else ny
    tx = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(nx, nx))
    ty = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(ny, ny))
    return (sp.kron(sp.eye(ny), tx) + sp.kron(ty, sp.eye(nx))).tocsc()


def lumped_mass(n, seed=0):
    return sp.diags(1.0 + np.random.default_rng(seed).random(n)).tocsc()


def check_pairs(a, w, v, m=None, atol=1e-10):
    b = sp.eye(a.shape[0]) if m is None else m
    npt.assert_allclose(a @ v, (b @ v) * w, atol=atol)
    npt.assert_allclose(v.T @ (b @ v), np.eye(w.size), atol=1e-10)


# Rectangular grid: simple eigenvalues, so every selection is unambiguous.
A = laplacian_2d(23, 17)
DENSE = np.linalg.eigvalsh(A.toarray())


@pytest.mark.parametrize(
    "which, expected",
    [
        ("LA", DENSE[-6:]),
        ("LM", DENSE[-6:]),  # all positive
        ("SA", DENSE[:6]),
        ("SM", DENSE[:6]),
        ("BE", np.sort(np.concatenate([DENSE[:3], DENSE[-3:]]))),
    ],
)
def test_standard_modes_match_dense(which, expected):
    w, v = sparse.eigsh(A, 6, which=which)
    npt.assert_allclose(w, expected, atol=1e-10)
    assert np.all(np.diff(w) >= 0)  # ascending, as SciPy
    check_pairs(A, w, v)


def test_be_with_odd_k_takes_extra_from_top():
    w = sparse.eigsh(A, 5, which="BE", return_eigenvectors=False)
    npt.assert_allclose(w, np.sort(np.concatenate([DENSE[:2], DENSE[-3:]])), atol=1e-10)


@pytest.mark.parametrize("sigma", [0.0, 3.3, 7.95])
def test_shift_invert_finds_eigenvalues_nearest_sigma(sigma):
    w, v = sparse.eigsh(A, 8, sigma=sigma)
    expected = np.sort(DENSE[np.argsort(np.abs(DENSE - sigma))[:8]])
    npt.assert_allclose(w, expected, atol=1e-11)
    check_pairs(A, w, v)


def test_shift_invert_which_applies_to_transformed_values():
    # As in SciPy: with sigma, which="LA" picks the largest 1 / (lambda - sigma), i.e. the
    # eigenvalues just above sigma.
    sigma = 3.3
    w = sparse.eigsh(A, 4, sigma=sigma, which="LA", return_eigenvectors=False)
    npt.assert_allclose(w, DENSE[DENSE > sigma][:4], atol=1e-11)


def test_repeated_eigenvalues_on_square_grid():
    a = laplacian_2d(20)  # lambda(i, j) == lambda(j, i): many double eigenvalues
    dense = np.linalg.eigvalsh(a.toarray())
    npt.assert_allclose(sparse.eigsh(a, 10, sigma=0.0, return_eigenvectors=False), dense[:10], atol=1e-11)
    w, v = sparse.eigsh(a, 10, which="LA")
    npt.assert_allclose(w, dense[-10:], atol=1e-10)
    check_pairs(a, w, v)


@pytest.mark.parametrize("sigma", [None, 0.0, 2.5])
def test_generalized_problem(sigma):
    m = lumped_mass(A.shape[0], seed=1)
    dense = sla.eigh(A.toarray(), m.toarray(), eigvals_only=True)
    if sigma is None:
        w, v = sparse.eigsh(A, 5, M=m, which="SA")
        expected = dense[:5]
    else:
        w, v = sparse.eigsh(A, 5, M=m, sigma=sigma)
        expected = np.sort(dense[np.argsort(np.abs(dense - sigma))[:5]])
    npt.assert_allclose(w, expected, atol=1e-10)
    check_pairs(A, w, v, m)


def test_generalized_with_consistent_mass_matrix():
    # A non-diagonal SPD M (1D linear finite elements).
    n = 300
    h = 1.0 / (n + 1)
    k = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n)).tocsc() / h
    m = sp.diags([1.0, 4.0, 1.0], [-1, 0, 1], shape=(n, n)).tocsc() * (h / 6)
    # Exact eigenvalues of the discrete problem. (A dense generalized eigh is only good to
    # ~eps * lambda_max here, ~1e-11 relative for the smallest, and varies with BLAS threading.)
    c = np.cos(np.arange(1, 7) * np.pi * h)
    exact = 6 / h**2 * (1 - c) / (2 + c)
    w, v = sparse.eigsh(k, 6, M=m, sigma=0.0)
    npt.assert_allclose(w, exact, rtol=1e-11)
    check_pairs(k, w, v, m, atol=1e-8)
    npt.assert_allclose(np.sqrt(w[:3]) / np.pi, [1, 2, 3], rtol=1e-3)  # u'' = -lambda u on (0, 1)


def test_indefinite_matrix():
    d = np.concatenate([-np.linspace(1, 5, 150), np.linspace(0.5, 4, 150)])
    q = sp.random(300, 300, density=0.02, random_state=3)
    a = (sp.diags(d) + 0.1 * (q + q.T)).tocsc()
    dense = np.linalg.eigvalsh(a.toarray())
    w, v = sparse.eigsh(a, 6, sigma=0.0)  # A - 0*I is indefinite
    npt.assert_allclose(w, np.sort(dense[np.argsort(np.abs(dense))[:6]]), atol=1e-11)
    check_pairs(a, w, v)
    npt.assert_allclose(sparse.eigsh(a, 3, which="LM", return_eigenvectors=False),
                        np.sort(dense[np.argsort(-np.abs(dense))[:3]]), atol=1e-10)


def test_return_eigenvectors_false_and_reproducible():
    w1, v1 = sparse.eigsh(A, 4, sigma=1.0)
    w2 = sparse.eigsh(A, 4, sigma=1.0, return_eigenvectors=False)
    npt.assert_allclose(w1, w2, atol=1e-13)
    w3, v3 = sparse.eigsh(A, 4, sigma=1.0)
    npt.assert_array_equal(w1, w3)
    npt.assert_array_equal(v1, v3)


def test_options_v0_ncv_tol_and_dense_input():
    n = A.shape[0]
    v0 = np.ones(n)
    w, _ = sparse.eigsh(A, 3, which="LA", v0=v0, ncv=12)
    npt.assert_allclose(w, DENSE[-3:], atol=1e-10)
    w = sparse.eigsh(A, 3, which="LA", tol=1e-6, return_eigenvectors=False)
    npt.assert_allclose(w, DENSE[-3:], rtol=1e-6)
    small = laplacian_2d(6)
    w = sparse.eigsh(small.toarray(), 2, which="SA", ncv=small.shape[0], return_eigenvectors=False)
    npt.assert_allclose(w, np.linalg.eigvalsh(small.toarray())[:2], atol=1e-12)
    for fmt in ("csr", "coo"):
        npt.assert_allclose(sparse.eigsh(A.asformat(fmt), 2, sigma=0.0, return_eigenvectors=False), DENSE[:2],
                            atol=1e-12)


def test_diagonal_matrix_invariant_subspaces():
    # Lanczos from e_1 on a diagonal matrix breaks down immediately; eigsh restarts with a fresh
    # direction and still finds the right eigenvalues.
    d = np.arange(1.0, 51.0)
    a = sp.diags(d).tocsc()
    v0 = np.zeros(50)
    v0[0] = 1.0
    w = sparse.eigsh(a, 4, which="LA", v0=v0, return_eigenvectors=False)
    npt.assert_allclose(w, d[-4:], atol=1e-12)


def test_start_vector_in_an_invariant_subspace_of_size_ncv():
    # Lanczos from v0 spans exactly the 20 smallest eigenvectors and breaks down at the last step
    # of the first cycle; that subspace's Ritz pairs are exact but not the wanted ones.
    d = np.arange(1.0, 101.0)
    v0 = np.zeros(100)
    v0[:20] = np.random.default_rng(0).random(20)
    w = sparse.eigsh(sp.diags(d).tocsc(), 3, which="LA", v0=v0, ncv=20, return_eigenvectors=False)
    npt.assert_allclose(w, [98.0, 99.0, 100.0], atol=1e-12)
    # ... while a matrix whose every Lanczos step breaks down still converges.
    npt.assert_allclose(sparse.eigsh(sp.eye(50).tocsc(), 3, return_eigenvectors=False), 1.0)
    npt.assert_allclose(sparse.eigsh(sp.eye(50).tocsc(), 3, sigma=0.5, return_eigenvectors=False), 1.0)


def test_far_from_sigma_converges():
    # which="SM" with a shift asks for the smallest 1 / (lambda - sigma): the eigenvalues farthest
    # from sigma. Here they are ~1e-4 ||OP||, so a purely relative residual test never passed.
    # (lambda - sigma > 0 throughout keeps them at an end of the transformed spectrum; when they
    # sit in its interior, Lanczos converges very slowly, ARPACK included.)
    sigma = 1.3
    rng = np.random.default_rng(3)
    lam = sigma + np.logspace(-2, 2, 60)
    q, _ = np.linalg.qr(rng.standard_normal((60, 60)))
    a = (q * lam) @ q.T
    a = sp.csc_matrix((a + a.T) / 2)
    for k in (5, 6, 8):
        w = sparse.eigsh(a, k, sigma=sigma, which="SM", return_eigenvectors=False)
        npt.assert_allclose(w, lam[-k:], rtol=1e-8)  # OP = (A - sigma I)^-1 has condition ~1e4


def test_indefinite_mass_matrix_raises_with_sigma():
    rng = np.random.default_rng(0)
    a = sp.diags(rng.uniform(1, 5, 40)).tocsc()
    negative_diagonal = sp.diags([1.0] * 39 + [-1.0]).tocsc()
    with pytest.raises(np.linalg.LinAlgError, match="positive"):
        sparse.eigsh(a, 3, M=negative_diagonal, sigma=2.0)
    indefinite = sp.block_diag([sp.csr_matrix([[1.0, 2.0], [2.0, 1.0]])] * 20).tocsc()  # positive diagonal
    with pytest.raises(np.linalg.LinAlgError, match="positive semi-definite"):
        sparse.eigsh(a, 3, M=indefinite, sigma=2.0)


def test_errors():
    n = A.shape[0]
    with pytest.raises(ValueError, match="k must"):
        sparse.eigsh(A, 0)
    with pytest.raises(ValueError, match="k must"):
        sparse.eigsh(A, n)
    with pytest.raises(ValueError, match="ncv"):
        sparse.eigsh(A, 6, ncv=6)
    with pytest.raises(ValueError, match="ncv"):
        sparse.eigsh(A, 6, ncv=n + 1)
    with pytest.raises(ValueError, match="which"):
        sparse.eigsh(A, 6, which="LR")
    with pytest.raises(ValueError, match="symmetric"):
        sparse.eigsh(sp.triu(A).tocsc(), 2)
    with pytest.raises(ValueError, match="square"):
        sparse.eigsh(sp.random(5, 6, density=0.5), 2)
    with pytest.raises(ValueError, match="v0"):
        sparse.eigsh(A, 2, v0=np.ones(n + 1))
    with pytest.raises(ValueError, match="same shape"):
        sparse.eigsh(A, 2, M=sp.eye(n + 1).tocsc())
    bad = A.copy()
    bad.data[0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        sparse.eigsh(bad, 2)
    with pytest.raises(np.linalg.LinAlgError, match="positive"):
        sparse.eigsh(A, 2, M=-sp.eye(n).tocsc())
    indefinite = sp.block_diag([sp.csr_matrix([[1.0, 2.0], [2.0, 1.0]])] * (n // 2) + [sp.eye(n % 2)]).tocsc()
    with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
        sparse.eigsh(A, 2, M=indefinite)  # no sigma: M is factored and its inertia checked
    sq = laplacian_2d(30)  # 4 is an exact eigenvalue of the square-grid Laplacian
    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        sparse.eigsh(sq, 2, sigma=4.0)
    with pytest.raises(np.linalg.LinAlgError, match="did not converge"):
        sparse.eigsh(A, 6, which="SA", maxiter=1)
    with pytest.raises(ValueError, match="Hermitian"):
        sparse.eigsh(A + 1j * sp.triu(A, 1), 2)
