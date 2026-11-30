"""Dense cholesky, lu, det/slogdet, inv, lstsq, pinv, eig/eigvals and the decomp.LU/Cholesky classes."""

import numpy as np
import numpy.testing as npt
import pytest

from peigen import build_config, decomp, linalg

METHODS = ["eigen", "lapack"] if build_config()["lapack_enabled"] else ["eigen"]


def rand(shape, seed=0):
    return np.random.default_rng(seed).standard_normal(shape)


def spd(n, seed=0):
    a = rand((n, n), seed)
    return a @ a.T + n * np.eye(n)


@pytest.mark.parametrize("method", METHODS)
def test_cholesky_matches_numpy_and_reads_one_triangle(method):
    s = spd(40)
    npt.assert_allclose(linalg.cholesky(s, method=method), np.linalg.cholesky(s), atol=1e-12)
    npt.assert_allclose(linalg.cholesky(s, upper=True, method=method), np.linalg.cholesky(s, upper=True), atol=1e-12)
    junk_upper = np.tril(s) + np.triu(np.full_like(s, 7.0), 1)
    npt.assert_allclose(linalg.cholesky(junk_upper, method=method), np.linalg.cholesky(s), atol=1e-12)
    junk_lower = np.triu(s) + np.tril(np.full_like(s, -3.0), -1)
    npt.assert_allclose(linalg.cholesky(junk_lower, upper=True, method=method), np.linalg.cholesky(s, upper=True),
                        atol=1e-12)
    assert linalg.cholesky(np.zeros((0, 0)), method=method).shape == (0, 0)


@pytest.mark.parametrize("method", METHODS)
def test_cholesky_errors(method):
    with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
        linalg.cholesky(np.diag([1.0, -1.0, 2.0]), method=method)
    nan = spd(5)
    nan[2, 2] = np.nan
    with pytest.raises(np.linalg.LinAlgError):
        linalg.cholesky(nan, method=method)
    with pytest.raises(ValueError, match="square"):
        linalg.cholesky(rand((3, 4)), method=method)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("shape", [(30, 30), (45, 20), (20, 45), (1, 5), (5, 1)])
def test_lu_matches_scipy(method, shape):
    sla = pytest.importorskip("scipy.linalg")
    a = rand(shape, 1)
    p, l, u = linalg.lu(a, method=method)
    ps, ls, us = sla.lu(a)
    npt.assert_allclose(p @ l @ u, a, atol=1e-13)
    npt.assert_array_equal(p, ps)  # same partial-pivoting choices
    npt.assert_allclose(l, ls, atol=1e-12)
    npt.assert_allclose(u, us, atol=1e-12)
    k = min(shape)
    assert l.shape == (shape[0], k) and u.shape == (k, shape[1])
    npt.assert_array_equal(np.diag(l), 1.0)
    pl, u2 = linalg.lu(a, permute_l=True, method=method)
    npt.assert_allclose(pl @ u2, a, atol=1e-13)
    idx, l3, u3 = linalg.lu(a, p_indices=True, method=method)
    npt.assert_array_equal(idx, sla.lu(a, p_indices=True)[0])
    npt.assert_allclose(l3[idx] @ u3, a, atol=1e-13)


@pytest.mark.parametrize("method", METHODS)
def test_lu_singular_and_empty(method):
    a = rand((6, 6), 2)
    a[:, 3] = a[:, 1]
    p, l, u = linalg.lu(a, method=method)
    npt.assert_allclose(p @ l @ u, a, atol=1e-13)
    for shape in [(0, 0), (0, 3), (3, 0)]:
        p, l, u = linalg.lu(np.zeros(shape), method=method)
        assert p.shape == (shape[0], shape[0]) and l.shape == (shape[0], 0) and u.shape == (0, shape[1])


@pytest.mark.parametrize("method", METHODS)
def test_det_and_slogdet(method):
    a = rand((25, 25), 3)
    npt.assert_allclose(linalg.det(a, method=method), np.linalg.det(a), rtol=1e-12)
    sign, logdet = linalg.slogdet(a, method=method)
    ref = np.linalg.slogdet(a)
    assert sign == ref.sign
    npt.assert_allclose(logdet, ref.logabsdet, rtol=1e-13)
    flipped = a[[1, 0] + list(range(2, 25))]
    assert linalg.slogdet(flipped, method=method)[0] == -sign
    big = 1e30 * np.eye(20)  # det overflows; slogdet does not
    assert linalg.det(big, method=method) == np.inf
    npt.assert_allclose(linalg.slogdet(big, method=method), (1.0, 20 * np.log(1e30)), rtol=1e-14)
    singular = np.ones((4, 4))
    assert linalg.det(singular, method=method) == 0.0
    assert linalg.slogdet(singular, method=method) == (0.0, -np.inf)
    assert linalg.det(np.zeros((0, 0)), method=method) == 1.0
    assert linalg.slogdet(np.zeros((0, 0)), method=method) == (1.0, 0.0)
    with pytest.raises(ValueError, match="square"):
        linalg.det(rand((2, 3)), method=method)


@pytest.mark.parametrize("method", METHODS)
def test_inv(method):
    a = rand((30, 30), 4)
    npt.assert_allclose(linalg.inv(a, method=method), np.linalg.inv(a), atol=1e-11)
    npt.assert_allclose(linalg.inv(a, method=method) @ a, np.eye(30), atol=1e-11)
    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        linalg.inv(np.zeros((3, 3)), method=method)
    assert linalg.inv(np.zeros((0, 0)), method=method).shape == (0, 0)
    with pytest.raises(ValueError, match="square"):
        linalg.inv(rand((2, 3)), method=method)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("shape", [(60, 25), (25, 60), (30, 30)])
@pytest.mark.parametrize("nrhs", [None, 3])
def test_lstsq_matches_numpy(method, shape, nrhs):
    a = rand(shape, 5)
    b = rand((shape[0],) if nrhs is None else (shape[0], nrhs), 6)
    x, res, rank, s = linalg.lstsq(a, b, method=method)
    xn, resn, rankn, sn = np.linalg.lstsq(a, b)
    npt.assert_allclose(x, xn, atol=1e-11)
    assert res.shape == resn.shape
    npt.assert_allclose(res, resn, rtol=1e-10)
    assert rank == rankn
    npt.assert_allclose(s, sn, rtol=1e-12)


@pytest.mark.parametrize("method", METHODS)
def test_lstsq_rank_deficient_and_rcond(method):
    a = rand((40, 10), 7)
    a[:, 9] = a[:, 0] + a[:, 1]
    b = rand(40, 8)
    x, res, rank, s = linalg.lstsq(a, b, method=method)
    xn, resn, rankn, _ = np.linalg.lstsq(a, b)
    assert rank == rankn == 9 and res.shape == resn.shape == (0,)
    npt.assert_allclose(x, xn, atol=1e-10)  # minimum-norm solution
    # A large rcond drops singular values: same as NumPy with the same cutoff.
    x, _, rank, _ = linalg.lstsq(a, b, 0.5, method=method)
    xn, _, rankn, _ = np.linalg.lstsq(a, b, rcond=0.5)
    assert rank == rankn
    npt.assert_allclose(x, xn, atol=1e-10)
    # rcond < 0 means machine precision. (Not on `a`: its zero singular value is rounding noise
    # right at that cutoff, so the rank there depends on the BLAS.)
    full = rand((40, 10), 8)
    x, _, rank, _ = linalg.lstsq(full, b, -1.0, method=method)
    xn, _, rankn, _ = np.linalg.lstsq(full, b, rcond=-1.0)
    assert rank == rankn == 10
    npt.assert_allclose(x, xn, atol=1e-10)


@pytest.mark.parametrize("method", METHODS)
def test_lstsq_edge_cases(method):
    for shape in [(0, 3), (4, 0), (0, 0)]:
        a, b = np.zeros(shape), np.ones((shape[0], 2))
        x, res, rank, s = linalg.lstsq(a, b, method=method)
        xn, resn, rankn, sn = np.linalg.lstsq(a, b)
        assert x.shape == xn.shape and res.shape == resn.shape and rank == rankn and s.shape == sn.shape
        npt.assert_allclose(res, resn)
    with pytest.raises(ValueError, match="mismatch"):
        linalg.lstsq(rand((5, 3)), np.ones(4), method=method)
    bad = rand((5, 3))
    bad[0, 0] = np.inf
    with pytest.raises(np.linalg.LinAlgError, match="infs or NaNs"):
        linalg.lstsq(bad, np.ones(5), method=method)


def test_pinv():
    a = rand((30, 12), 9)
    npt.assert_allclose(linalg.pinv(a), np.linalg.pinv(a), atol=1e-13)
    npt.assert_allclose(linalg.pinv(a.T), np.linalg.pinv(a.T), atol=1e-13)
    low = rand((20, 3), 10) @ rand((3, 15), 11)  # rank 3
    npt.assert_allclose(linalg.pinv(low), np.linalg.pinv(low), atol=1e-12)
    npt.assert_allclose(linalg.pinv(low, rcond=0.3), np.linalg.pinv(low, rcond=0.3), atol=1e-12)
    sym = low @ low.T
    npt.assert_allclose(linalg.pinv(sym, hermitian=True), np.linalg.pinv(sym, hermitian=True), atol=1e-12)
    assert linalg.pinv(np.zeros((0, 4))).shape == (4, 0)


@pytest.mark.parametrize("method", METHODS)
def test_eig_complex_and_real(method):
    a = rand((40, 40), 12)
    w, v = linalg.eig(a, method=method)
    assert w.dtype == np.complex128 and v.dtype == np.complex128
    npt.assert_allclose(np.sort_complex(w), np.sort_complex(np.linalg.eigvals(a)), atol=1e-11)
    npt.assert_allclose(a @ v, v * w, atol=1e-11)
    npt.assert_allclose(np.linalg.norm(v, axis=0), 1.0, atol=1e-13)
    npt.assert_allclose(np.sort_complex(linalg.eigvals(a, method=method)), np.sort_complex(w), atol=1e-11)
    tri = np.triu(rand((8, 8), 13))  # real eigenvalues: the diagonal
    w, v = linalg.eig(tri, method=method)
    assert w.dtype == v.dtype == np.complex128  # always complex, as NumPy >= 2.5
    npt.assert_array_equal(w.imag, 0.0)
    npt.assert_allclose(np.sort(w), np.sort(np.diag(tri)), atol=1e-13)
    npt.assert_allclose(tri @ v, v * w, atol=1e-12)
    rot = np.array([[0.0, -1.0], [1.0, 0.0]])
    npt.assert_allclose(np.sort_complex(linalg.eigvals(rot, method=method)), [-1j, 1j], atol=1e-15)


@pytest.mark.parametrize("method", METHODS)
def test_eig_errors_and_empty(method):
    with pytest.raises(ValueError, match="square"):
        linalg.eig(rand((3, 4)), method=method)
    bad = rand((4, 4))
    bad[1, 2] = np.nan
    with pytest.raises(np.linalg.LinAlgError, match="infs or NaNs"):
        linalg.eigvals(bad, method=method)
    w, v = linalg.eig(np.zeros((0, 0)), method=method)
    assert w.shape == (0,) and v.shape == (0, 0)


def test_result_types_match_numpy():
    a = rand((5, 5), 30)
    r = linalg.eig(a)
    assert type(r).__name__ == "EigResult" and r.eigenvalues is r[0] and r.eigenvectors is r[1]
    # Always complex, as NumPy >= 2.5 does (older NumPy returns float64 for real spectra).
    assert linalg.eigvals(np.eye(3)).dtype == np.complex128
    sd = linalg.slogdet(a)
    assert type(sd).__name__ == "SlogdetResult" and sd.sign == np.linalg.slogdet(a).sign
    npt.assert_allclose(sd.logabsdet, np.linalg.slogdet(a).logabsdet, rtol=1e-13)


@pytest.mark.parametrize("method", METHODS)
def test_lstsq_without_right_hand_side_still_reports_rank(method):
    a = np.eye(3)[:, :2]
    x, res, rank, s = linalg.lstsq(a, np.zeros((3, 0)), method=method)
    xn, resn, rankn, sn = np.linalg.lstsq(a, np.zeros((3, 0)))
    assert x.shape == xn.shape and res.shape == resn.shape and rank == rankn == 2
    npt.assert_allclose(s, sn)


def test_eigvalsh_alias():
    s = spd(10)
    npt.assert_allclose(linalg.eigvalsh(s), np.linalg.eigvalsh(s), rtol=1e-12)


def test_unknown_method_and_complex_input():
    with pytest.raises(ValueError, match="method"):
        linalg.inv(np.eye(3), method="mkl")
    for fn in (linalg.cholesky, linalg.inv, linalg.det, linalg.eig, linalg.lu):
        with pytest.raises(TypeError, match="complex"):
            fn(np.eye(3) * 1j)


@pytest.mark.parametrize("method", METHODS)
def test_decomp_lu(method):
    a = rand((20, 20), 14)
    lu = decomp.LU(a, method=method)
    b = rand((20, 3), 15)
    npt.assert_allclose(lu.solve(b), np.linalg.solve(a, b), atol=1e-12)
    npt.assert_allclose(lu.solve(b[:, 0]), np.linalg.solve(a, b[:, 0]), atol=1e-12)
    npt.assert_allclose(lu.P @ lu.L @ lu.U, a, atol=1e-13)
    npt.assert_allclose(lu.L[lu.p] @ lu.U, a, atol=1e-13)
    npt.assert_allclose(lu.det(), np.linalg.det(a), rtol=1e-12)
    assert lu.slogdet()[0] == np.linalg.slogdet(a).sign and lu.shape == (20, 20)
    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        decomp.LU(np.ones((3, 3)), method=method).solve(np.ones(3))
    tall = decomp.LU(rand((3000, 4), 18), method=method)  # L, U and p without the 3000 x 3000 P
    npt.assert_allclose(tall.L[tall.p] @ tall.U, rand((3000, 4), 18), atol=1e-13)
    assert tall.U.shape == (4, 4) and tall.L.shape == (3000, 4)
    wide = decomp.LU(rand((3, 5)), method=method)
    npt.assert_allclose(wide.P @ wide.L @ wide.U, rand((3, 5)), atol=1e-13)
    with pytest.raises(ValueError, match="square"):
        wide.solve(np.ones(3))
    with pytest.raises(ValueError, match="mismatch"):
        lu.solve(np.ones(19))


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("upper", [False, True])
def test_decomp_cholesky(method, upper):
    s = spd(25, 16)
    ch = decomp.Cholesky(s, upper=upper, method=method)
    b = rand((25, 4), 17)
    npt.assert_allclose(ch.solve(b), np.linalg.solve(s, b), atol=1e-13)
    npt.assert_allclose(ch.solve(b[:, 1]), np.linalg.solve(s, b[:, 1]), atol=1e-13)
    npt.assert_allclose(ch.logdet(), np.linalg.slogdet(s).logabsdet, rtol=1e-13)
    npt.assert_allclose(ch.L, np.linalg.cholesky(s), atol=1e-12)
    npt.assert_allclose(ch.U, np.linalg.cholesky(s, upper=True), atol=1e-12)
    assert ch.shape == (25, 25) and ch.upper == upper
    with pytest.raises(np.linalg.LinAlgError):
        decomp.Cholesky(-s, method=method)
