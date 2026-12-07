"""Complex (complex128) input to the dense routines, checked against NumPy and SciPy.

Every routine is run with both backends (LAPACK z* routines and Eigen), on square, tall and wide
matrices where the routine allows them. Mixed real/complex operands are promoted (or, for a real
matrix with a complex right-hand side, split into real and imaginary parts), and complex64 input is
computed in complex128, as float32 is in float64.
"""

import numpy as np
import numpy.testing as npt
import pytest

from peigen import build_config, decomp, linalg

METHODS = ["lapack", "eigen"] if build_config()["lapack_enabled"] else ["eigen"]
SVD_METHODS = ["lapack", "bdcsvd"] if build_config()["lapack_enabled"] else ["bdcsvd"]


def crand(shape, seed):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def hpd(n, seed):
    a = crand((n, n), seed)
    return a @ a.conj().T + n * np.eye(n)


def hermitian(n, seed):
    a = crand((n, n), seed)
    return (a + a.conj().T) / 2


def with_garbage(a, keep):
    """``a`` with the triangle a routine must not read overwritten by unrelated values."""
    out = a.copy()
    junk = crand(a.shape, 99)
    junk = junk if np.iscomplexobj(a) else junk.real
    if keep == "lower":
        out[np.triu_indices_from(a, 1)] = junk[np.triu_indices_from(a, 1)]
    else:
        out[np.tril_indices_from(a, -1)] = junk[np.tril_indices_from(a, -1)]
    return out


SHAPES = [(12, 12), (20, 8), (8, 20)]


# ------------------------------------------------------------------------- matmul, solve, qr, svd


@pytest.mark.parametrize("ab", ["cc", "rc", "cr"])
def test_matmul(ab):
    a, b = crand((15, 9), 1), crand((9, 7), 2)
    if ab[0] == "r":
        a = a.real.copy()
    if ab[1] == "r":
        b = b.real.copy()
    out = linalg.matmul(a, b)
    assert out.dtype == np.complex128
    npt.assert_allclose(out, a @ b, rtol=1e-13, atol=1e-13)


def test_matmul_non_contiguous_complex():
    a = crand((20, 20), 3)
    x, y = a[::2, ::2], a[1::2, ::2].T  # strided views, (10, 10) each
    npt.assert_allclose(linalg.matmul(x, y), x @ y, rtol=1e-13)
    npt.assert_allclose(linalg.matmul(np.asfortranarray(a), a), a @ a, rtol=1e-13)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kind", ["complex", "real matrix", "real rhs"])
def test_solve(method, kind):
    a, b = crand((30, 30), 4), crand((30, 3), 5)
    if kind == "real matrix":
        a = a.real.copy()
    elif kind == "real rhs":
        b = b.real.copy()
    x = linalg.solve(a, b, method=method)
    assert x.dtype == np.complex128 and x.shape == (30, 3)
    npt.assert_allclose(x, np.linalg.solve(a, b), rtol=1e-10, atol=1e-12)
    x1 = linalg.solve(a, b[:, 0], method=method)
    assert x1.shape == (30,)
    npt.assert_allclose(x1, x[:, 0], rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("method", METHODS)
def test_solve_singular(method):
    a = np.ones((3, 3)) * (1 + 1j)
    with pytest.raises(ValueError, match="singular"):
        linalg.solve(a, np.ones(3), method=method)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("mode", ["reduced", "complete"])
def test_qr(shape, mode):
    a = crand(shape, 6)
    q, r = linalg.qr(a, mode=mode)
    assert q.dtype == r.dtype == np.complex128
    npt.assert_allclose(q @ r, a, atol=1e-12)
    npt.assert_allclose(q.conj().T @ q, np.eye(q.shape[1]), atol=1e-12)
    npt.assert_allclose(np.tril(r, -1), 0, atol=0)
    qn, rn = np.linalg.qr(a, mode=mode)
    assert q.shape == qn.shape and r.shape == rn.shape


@pytest.mark.parametrize("shape", [(0, 0), (0, 3), (3, 0)])
def test_qr_empty_and_bad_mode(shape):
    a = np.zeros(shape, dtype=complex)
    for mode in ("reduced", "complete"):
        q, r = linalg.qr(a, mode=mode)
        qn, rn = np.linalg.qr(a, mode=mode)
        assert q.shape == qn.shape and r.shape == rn.shape and q.dtype == np.complex128
    with pytest.raises(ValueError, match="mode"):
        linalg.qr(crand((3, 3), 0), mode="r")


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("method", SVD_METHODS)
@pytest.mark.parametrize("full_matrices", [False, True])
def test_svd(shape, method, full_matrices):
    a = crand(shape, 7)
    u, s, vh = linalg.svd(a, full_matrices=full_matrices, method=method)
    un, sn, vhn = np.linalg.svd(a, full_matrices=full_matrices)
    assert u.dtype == vh.dtype == np.complex128 and s.dtype == np.float64
    assert u.shape == un.shape and s.shape == sn.shape and vh.shape == vhn.shape
    npt.assert_allclose(s, sn, rtol=1e-12)
    k = min(shape)
    npt.assert_allclose((u[:, :k] * s) @ vh[:k], a, atol=1e-12)
    npt.assert_allclose(u.conj().T @ u, np.eye(u.shape[1]), atol=1e-12)
    npt.assert_allclose(vh @ vh.conj().T, np.eye(vh.shape[0]), atol=1e-12)
    npt.assert_allclose(linalg.svd_compute(a, method=method), sn.sum(), rtol=1e-12)


# --------------------------------------------------------------------------------------- eigh


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("lower", [True, False])
def test_eigh_reads_one_triangle(method, lower):
    h = hermitian(25, 8)
    a = with_garbage(h, "lower" if lower else "upper")
    w, v = linalg.eigh(a, lower=lower, method=method)
    assert w.dtype == np.float64 and v.dtype == np.complex128
    npt.assert_allclose(w, np.linalg.eigvalsh(h), rtol=1e-11, atol=1e-12)
    npt.assert_allclose(h @ v, v * w, atol=1e-11)
    npt.assert_allclose(v.conj().T @ v, np.eye(25), atol=1e-12)
    for vals in (linalg.eighvals(a, lower=lower, method=method), linalg.eigvalsh(a, lower=lower, method=method),
                 linalg.eigh(a, lower=lower, eigenvectors=False, method=method)):
        assert vals.dtype == np.float64
        npt.assert_allclose(vals, w, rtol=1e-11, atol=1e-12)
    npt.assert_allclose(linalg.eigh_compute(a, lower=lower, method=method), w.sum(), rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("method", METHODS)
def test_eigh_ignores_imaginary_diagonal_like_lapack(method):
    # LAPACK zheev* use only the real part of the diagonal; NumPy does the same, and so does Eigen.
    h = hermitian(6, 9)
    noisy = h + 1j * np.diag(np.arange(1.0, 7.0))
    npt.assert_allclose(linalg.eighvals(noisy, method=method), np.linalg.eigvalsh(noisy), rtol=1e-12, atol=1e-12)


# -------------------------------------------------------------- cholesky, lu, det, slogdet, inv


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("upper", [False, True])
def test_cholesky(method, upper):
    h = hpd(20, 10)
    a = with_garbage(h, "upper" if upper else "lower")
    c = linalg.cholesky(a, upper=upper, method=method)
    assert c.dtype == np.complex128
    npt.assert_allclose(c, np.linalg.cholesky(h, upper=upper), rtol=1e-12, atol=1e-12)
    recon = c.conj().T @ c if upper else c @ c.conj().T
    npt.assert_allclose(recon, h, rtol=1e-12, atol=1e-12)
    npt.assert_array_equal(np.tril(c, -1) if upper else np.triu(c, 1), 0)
    assert np.all(np.diag(c).imag == 0) and np.all(np.diag(c).real > 0)


@pytest.mark.parametrize("method", METHODS)
def test_cholesky_not_positive_definite(method):
    with pytest.raises(np.linalg.LinAlgError):
        linalg.cholesky(hermitian(8, 11), method=method)  # indefinite


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("shape", SHAPES)
def test_lu(method, shape):
    import scipy.linalg as sl

    a = crand(shape, 12)
    p, l, u = linalg.lu(a, method=method)
    assert p.dtype == np.float64 and l.dtype == u.dtype == np.complex128  # P is real, as SciPy
    npt.assert_allclose(p @ l @ u, a, atol=1e-12)
    # Partial pivoting bounds |l_ij|: by 1 for Eigen (largest modulus), by sqrt(2) for LAPACK
    # (largest |Re| + |Im|).
    assert np.abs(l).max() <= (np.sqrt(2) if method == "lapack" else 1) + 1e-15
    if method == "lapack":
        # Same pivots as SciPy (both zgetrf, which picks the largest |Re| + |Im|). Eigen picks the
        # largest modulus, so its row order can differ while still being a valid factorization.
        ps, ls, us = sl.lu(a)
        npt.assert_allclose(l, ls, atol=1e-12)
        npt.assert_allclose(u, us, atol=1e-12)
        npt.assert_array_equal(p, ps)
    pl, u2 = linalg.lu(a, permute_l=True, method=method)
    npt.assert_allclose(pl @ u2, a, atol=1e-12)
    idx, l3, u3 = linalg.lu(a, p_indices=True, method=method)
    npt.assert_allclose(l3[idx] @ u3, a, atol=1e-12)


@pytest.mark.parametrize("method", METHODS)
def test_det_and_slogdet(method):
    a = crand((15, 15), 13)
    d = linalg.det(a, method=method)
    assert isinstance(d, complex)
    npt.assert_allclose(d, np.linalg.det(a), rtol=1e-11)
    sign, logabs = linalg.slogdet(a, method=method)
    sn, ln = np.linalg.slogdet(a)
    assert isinstance(sign, complex) and isinstance(logabs, float)
    assert abs(abs(sign) - 1) < 1e-15
    npt.assert_allclose(sign, sn, rtol=1e-11)
    npt.assert_allclose(logabs, ln, rtol=1e-12)


@pytest.mark.parametrize("method", METHODS)
def test_det_singular_and_huge(method):
    s = np.ones((4, 4)) * (2 - 1j)
    assert linalg.det(s, method=method) == 0
    assert linalg.slogdet(s, method=method) == (0, -np.inf)
    big = 1e200 * np.diag([1j, 1, -1j, 1 + 0j]) @ crand((4, 4), 14)  # det overflows, slogdet doesn't
    sign, logabs = linalg.slogdet(big, method=method)
    sn, ln = np.linalg.slogdet(big)
    npt.assert_allclose(sign, sn, rtol=1e-11)
    npt.assert_allclose(logabs, ln, rtol=1e-12)


@pytest.mark.parametrize("method", METHODS)
def test_inv(method):
    a = crand((25, 25), 15)
    ai = linalg.inv(a, method=method)
    assert ai.dtype == np.complex128
    npt.assert_allclose(ai, np.linalg.inv(a), rtol=1e-10, atol=1e-12)
    npt.assert_allclose(a @ ai, np.eye(25), atol=1e-11)
    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        linalg.inv(np.zeros((3, 3), dtype=complex), method=method)


# ---------------------------------------------------------------------------- lstsq, pinv, eig


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("kind", ["complex", "real matrix", "real rhs"])
def test_lstsq(method, shape, kind):
    a, b = crand(shape, 16), crand((shape[0], 3), 17)
    if kind == "real matrix":
        a = a.real.copy()
    elif kind == "real rhs":
        b = b.real.copy()
    x, res, rank, s = linalg.lstsq(a, b, method=method)
    xn, resn, rankn, sn = np.linalg.lstsq(a, b)
    assert x.dtype == np.complex128 and res.dtype == np.float64 and s.dtype == np.float64
    assert rank == rankn and res.shape == resn.shape
    npt.assert_allclose(x, xn, rtol=1e-10, atol=1e-12)
    npt.assert_allclose(res, resn, rtol=1e-9)
    npt.assert_allclose(s, sn, rtol=1e-12)
    x1, res1, _, _ = linalg.lstsq(a, b[:, 0], method=method)
    npt.assert_allclose(x1, x[:, 0], rtol=1e-12, atol=1e-14)
    assert res1.shape == ((1,) if res.size else (0,))


@pytest.mark.parametrize("method", METHODS)
def test_lstsq_rank_deficient(method):
    a = crand((12, 3), 18) @ crand((3, 7), 19)  # rank 3
    b = crand(12, 20)
    x, res, rank, s = linalg.lstsq(a, b, method=method)
    xn, _, rankn, _ = np.linalg.lstsq(a, b)
    assert rank == rankn == 3 and res.size == 0
    npt.assert_allclose(x, xn, rtol=1e-9, atol=1e-11)  # minimum norm


@pytest.mark.parametrize("method", METHODS)
def test_lstsq_nonfinite(method):
    a = crand((5, 3), 21)
    a[0, 0] = np.nan + 0j
    with pytest.raises(np.linalg.LinAlgError, match="infs or NaNs"):
        linalg.lstsq(a, np.ones(5), method=method)


@pytest.mark.parametrize("shape", SHAPES)
def test_pinv(shape):
    a = crand(shape, 22)
    npt.assert_allclose(linalg.pinv(a), np.linalg.pinv(a), rtol=1e-10, atol=1e-12)


def test_pinv_hermitian_and_empty():
    h = hermitian(10, 23)
    npt.assert_allclose(linalg.pinv(h, hermitian=True), np.linalg.pinv(h, hermitian=True), rtol=1e-10, atol=1e-12)
    e = linalg.pinv(np.zeros((0, 3), dtype=complex))
    assert e.shape == (3, 0) and e.dtype == np.complex128


@pytest.mark.parametrize("method", METHODS)
def test_eig(method):
    a = crand((20, 20), 24)
    w, v = linalg.eig(a, method=method)
    assert w.dtype == v.dtype == np.complex128
    npt.assert_allclose(a @ v, v * w, atol=1e-11)
    npt.assert_allclose(np.linalg.norm(v, axis=0), 1.0, rtol=1e-12)
    npt.assert_allclose(np.sort_complex(w), np.sort_complex(np.linalg.eigvals(a)), rtol=1e-10, atol=1e-12)
    ev = linalg.eigvals(a, method=method)
    assert ev.dtype == np.complex128
    npt.assert_allclose(np.sort_complex(ev), np.sort_complex(w), rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("n", [70, 80, 150])
def test_eig_larger(method, n):
    # Above n = 75 LAPACK's Hessenberg QR switches from zlahqr to the blocked, multishift zlaqr0,
    # which relies on level-3 BLAS.
    a = crand((n, n), n)
    w, v = linalg.eig(a, method=method)
    npt.assert_allclose(a @ v, v * w, atol=1e-10 * n)
    npt.assert_allclose(np.sort_complex(w), np.sort_complex(np.linalg.eigvals(a)), rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("method", METHODS)
def test_eig_nonfinite_and_empty(method):
    with pytest.raises(np.linalg.LinAlgError, match="infs or NaNs"):
        linalg.eig(np.array([[np.inf, 1j], [0, 1]]), method=method)
    w, v = linalg.eig(np.zeros((0, 0), dtype=complex), method=method)
    assert w.shape == (0,) and v.shape == (0, 0) and w.dtype == v.dtype == np.complex128


# ----------------------------------------------------------------------------- decomp classes


@pytest.mark.parametrize("method", METHODS)
def test_decomp_lu(method):
    a = crand((18, 18), 25)
    lu = decomp.LU(a, method=method)
    b = crand((18, 2), 26)
    npt.assert_allclose(lu.solve(b), np.linalg.solve(a, b), rtol=1e-10, atol=1e-12)
    npt.assert_allclose(lu.solve(b.real), np.linalg.solve(a, b.real), rtol=1e-10, atol=1e-12)
    npt.assert_allclose(lu.solve(b[:, 0]), np.linalg.solve(a, b[:, 0]), rtol=1e-10, atol=1e-12)
    npt.assert_allclose(lu.det(), np.linalg.det(a), rtol=1e-11)
    npt.assert_allclose(lu.slogdet()[0], np.linalg.slogdet(a)[0], rtol=1e-11)
    npt.assert_allclose(lu.P @ lu.L @ lu.U, a, atol=1e-12)
    npt.assert_allclose(lu.L[lu.p] @ lu.U, a, atol=1e-12)


def test_decomp_lu_real_factors_complex_rhs():
    a = crand((10, 10), 27).real.copy()
    b = crand((10, 4), 28)
    lu = decomp.LU(a)
    x = lu.solve(b)
    assert x.dtype == np.complex128
    npt.assert_allclose(x, np.linalg.solve(a, b), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("upper", [False, True])
def test_decomp_cholesky(method, upper):
    h = hpd(16, 29)
    ch = decomp.Cholesky(h, upper=upper, method=method)
    b = crand((16, 3), 30)
    npt.assert_allclose(ch.solve(b), np.linalg.solve(h, b), rtol=1e-10, atol=1e-12)
    npt.assert_allclose(ch.solve(b.real), np.linalg.solve(h, b.real), rtol=1e-10, atol=1e-12)
    npt.assert_allclose(ch.L @ ch.L.conj().T, h, rtol=1e-12, atol=1e-12)
    npt.assert_allclose(ch.U.conj().T @ ch.U, h, rtol=1e-12, atol=1e-12)
    npt.assert_allclose(ch.L, np.linalg.cholesky(h), rtol=1e-12, atol=1e-12)
    logdet = ch.logdet()
    assert isinstance(logdet, float)
    npt.assert_allclose(logdet, np.linalg.slogdet(h)[1], rtol=1e-12)


def test_decomp_cholesky_real_factors_complex_rhs():
    h = hpd(12, 31).real.copy()
    h = (h + h.T) / 2
    b = crand(12, 32)
    npt.assert_allclose(decomp.Cholesky(h).solve(b), np.linalg.solve(h, b), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("shape", [(15, 15), (20, 8), (8, 20)])
@pytest.mark.parametrize("kind", ["complex", "real matrix", "real rhs"])
def test_decomp_svd_solve(shape, kind):
    a, b = crand(shape, 33), crand((shape[0], 2), 34)
    if kind == "real matrix":
        a = a.real.copy()
    elif kind == "real rhs":
        b = b.real.copy()
    svd = decomp.SVD(a)
    npt.assert_allclose(svd.solve(b), np.linalg.lstsq(a, b)[0], rtol=1e-10, atol=1e-12)
    npt.assert_allclose(svd.solve(b[:, 0]), np.linalg.lstsq(a, b[:, 0])[0], rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("shape", [(15, 15), (20, 8)])
@pytest.mark.parametrize("mode", ["reduced", "complete"])
@pytest.mark.parametrize("kind", ["complex", "real matrix", "real rhs"])
def test_decomp_qr_solve(shape, mode, kind):
    a, b = crand(shape, 35), crand((shape[0], 2), 36)
    if kind == "real matrix":
        a = a.real.copy()
    elif kind == "real rhs":
        b = b.real.copy()
    npt.assert_allclose(decomp.QR(a, mode=mode).solve(b), np.linalg.lstsq(a, b)[0], rtol=1e-10, atol=1e-12)


# ------------------------------------------------------------------------------- input handling


def test_complex64_is_computed_in_complex128():
    a = crand((10, 10), 37).astype(np.complex64)
    x = linalg.solve(a, np.ones(10, dtype=np.complex64))
    assert x.dtype == np.complex128
    npt.assert_allclose(x, np.linalg.solve(a.astype(np.complex128), np.ones(10)), rtol=1e-12)
    assert linalg.inv(a).dtype == np.complex128
    assert linalg.eigh(hpd(5, 38).astype(np.complex64))[1].dtype == np.complex128


def test_inputs_not_modified():
    a, b = crand((12, 12), 39), crand((12, 2), 40)
    h = hpd(12, 41)
    copies = [x.copy() for x in (a, b, h)]
    for method in METHODS:
        linalg.solve(a, b, method=method)
        linalg.lstsq(a, b, method=method)
        linalg.inv(a, method=method)
        linalg.lu(a, method=method)
        linalg.det(a, method=method)
        linalg.eig(a, method=method)
        linalg.eigh(h, method=method)
        linalg.cholesky(h, method=method)
        decomp.LU(a, method=method).solve(b)
        decomp.Cholesky(h, method=method).solve(b)
    linalg.svd(a)
    linalg.qr(a)
    linalg.matmul(a, b)
    for x, x0 in zip((a, b, h), copies):
        npt.assert_array_equal(x, x0)


def test_python_lists_and_real_valued_complex():
    npt.assert_allclose(linalg.inv([[1j, 0], [0, 2]]), [[-1j, 0], [0, 0.5]])
    # A complex array with zero imaginary part stays complex, as in NumPy.
    assert linalg.inv(np.eye(3, dtype=complex)).dtype == np.complex128


# ------------------------------------------------------------------------- regression: dispatch


def test_int_flags_keep_complex_input_complex():
    # An int where a bool is expected sends pybind11 to its converting pass; the float64 overload must
    # not then accept the complex array and drop its imaginary part.
    z, h = crand((6, 4), 42), hpd(5, 43)
    assert linalg.svd(z, full_matrices=1)[0].dtype == np.complex128
    npt.assert_allclose(linalg.svd(z, full_matrices=0)[1], np.linalg.svd(z, compute_uv=False), rtol=1e-12)
    w, v = linalg.eigh(h, lower=1)
    assert v.dtype == np.complex128
    npt.assert_allclose(w, np.linalg.eigvalsh(h), rtol=1e-12)
    npt.assert_allclose(linalg.eighvals(h, lower=0), np.linalg.eigvalsh(h), rtol=1e-12)
    npt.assert_allclose(linalg.cholesky(h, upper=0), np.linalg.cholesky(h), rtol=1e-12, atol=1e-12)
    pl, u = linalg.lu(z, permute_l=1)
    npt.assert_allclose(pl @ u, z, atol=1e-12)
    assert decomp.SVD(z, full_matrices=1).U.dtype == np.complex128
    assert decomp.Cholesky(h, upper=1).U.dtype == np.complex128


def test_core_never_casts_complex_to_real():
    from peigen import _core

    with pytest.raises(TypeError):
        _core.solve(np.eye(3), np.ones((3, 1), dtype=complex), "auto")
    with pytest.raises(TypeError):
        _core.matmul(np.eye(3), np.eye(3, dtype=complex))
    with pytest.raises(TypeError):
        _core.DenseLU(np.eye(3), "auto").solve(np.ones((3, 1), dtype=complex))


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("shape", [(0, 0), (0, 3), (3, 0)])
@pytest.mark.parametrize("full_matrices", [False, True])
def test_svd_empty(dtype, shape, full_matrices):
    a = np.zeros(shape, dtype=dtype)
    for method in SVD_METHODS:
        got = linalg.svd(a, full_matrices=full_matrices, method=method)
        want = np.linalg.svd(a, full_matrices=full_matrices)
        for g, w in zip(got, want):
            assert g.shape == w.shape
            npt.assert_array_equal(g, w)
        assert linalg.svd_compute(a, method=method) == 0.0


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("method", METHODS)
def test_eigh_and_solve_empty(dtype, method):
    a = np.zeros((0, 0), dtype=dtype)
    w, v = linalg.eigh(a, method=method)
    assert w.shape == (0,) and v.shape == (0, 0) and v.dtype == dtype
    assert linalg.eigvalsh(a, method=method).shape == (0,)
    x = linalg.solve(a, np.zeros((0, 2), dtype=dtype), method=method)
    assert x.shape == (0, 2) and x.dtype == dtype


# ------------------------------------------- regression: mixed real/complex views, odd layouts


def _layouts(z):
    """The same complex values as C-ordered, Fortran-ordered, strided, reversed and read-only arrays."""
    big = np.zeros((z.shape[0], 2 * z.shape[1]), dtype=complex)
    big[:, ::2] = z
    ro = z.copy()
    ro.flags.writeable = False
    return {"C": z.copy(), "F": np.asfortranarray(z), "strided": big[:, ::2], "reversed": z[::-1, ::-1].copy()[::-1, ::-1],
            "read-only": ro}


@pytest.mark.parametrize("layout", ["C", "F", "strided", "reversed", "read-only"])
def test_real_matrix_complex_rhs_layouts(layout):
    a = crand((12, 12), 50).real.copy()
    tall = crand((16, 6), 51).real.copy()
    h = hpd(12, 52).real.copy()
    h = (h + h.T) / 2
    b = _layouts(crand((12, 3), 53))[layout]
    bt = _layouts(crand((16, 3), 54))[layout]
    before, before_t = b.copy(), bt.copy()
    npt.assert_allclose(linalg.solve(a, b), np.linalg.solve(a, b), rtol=1e-10, atol=1e-12)
    npt.assert_allclose(linalg.matmul(a, b), a @ b, rtol=1e-13, atol=1e-13)
    npt.assert_allclose(linalg.matmul(b.T, a), b.T @ a, rtol=1e-13, atol=1e-13)  # complex @ real
    x, res, _, _ = linalg.lstsq(tall, bt)
    xn, resn, _, _ = np.linalg.lstsq(tall, bt)
    npt.assert_allclose(x, xn, rtol=1e-10, atol=1e-12)
    npt.assert_allclose(res, resn, rtol=1e-9)
    npt.assert_allclose(decomp.LU(a).solve(b), np.linalg.solve(a, b), rtol=1e-10, atol=1e-12)
    npt.assert_allclose(decomp.Cholesky(h).solve(b), np.linalg.solve(h, b), rtol=1e-10, atol=1e-12)
    # The complex operand goes to the real routine as a view; it must come back untouched.
    npt.assert_array_equal(b, before)
    npt.assert_array_equal(bt, before_t)


def test_real_matrix_complex_rhs_zero_columns():
    a = crand((5, 5), 55).real.copy()
    b = np.zeros((5, 0), dtype=complex)
    for x in (linalg.solve(a, b), decomp.LU(a).solve(b), linalg.lstsq(a, b)[0], linalg.matmul(a, b)):
        assert x.shape == (5, 0) and x.dtype == np.complex128


# ------------------------------------------------------ regression: object arrays of complex values


def test_object_arrays_of_complex_values_stay_complex():
    pd = pytest.importorskip("pandas")
    want = np.array([1 + 2j, 3 - 1j])
    for b in (np.array([1 + 2j, 3 - 1j], dtype=object),                   # Python complex
              np.array([np.complex128(1 + 2j), np.complex64(3 - 1j)], dtype=object),
              pd.Series([1 + 2j, 3 - 1j], dtype=object)):
        x = linalg.solve(np.eye(2), b)
        assert x.dtype == np.complex128
        npt.assert_array_equal(x, want)
    npt.assert_allclose(linalg.norm(np.array([[3j, 4]], dtype=object)), 5.0)


def test_sparse_keeps_object_arrays_of_complex_values_complex():
    sp = pytest.importorskip("scipy.sparse")
    from peigen import sparse

    x = sparse.solve(sp.eye(2, format="csc"), np.array([1 + 2j, 3], dtype=object))
    npt.assert_array_equal(x, [1 + 2j, 3])


# ---------------------------------------------------- regression: det overflow, NaN input errors


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("method", METHODS)
def test_det_survives_intermediate_overflow(dtype, method):
    # The running product of the pivots overflows (and for complex, inf * z makes NaN) although the
    # determinant is 1.
    a = np.diag([1e200, 1e200, 1e-200, 1e-200]).astype(dtype)
    npt.assert_allclose(linalg.det(a, method=method), np.linalg.det(a), rtol=1e-12)
    npt.assert_allclose(decomp.LU(a, method=method).det(), 1.0, rtol=1e-12)
    # A finite product is kept as is, so integer determinants stay exact.
    assert linalg.det(np.array([[2, 0], [0, 3]], dtype=dtype), method=method) == 6


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_nonfinite_svd_and_eigvalsh_raise_linalgerror(dtype):
    a = np.eye(3, dtype=dtype)
    a[1, 1] = np.nan
    for method in SVD_METHODS:
        with pytest.raises(np.linalg.LinAlgError, match="SVD did not converge"):
            linalg.svd(a, method=method)
    for method in METHODS:
        with pytest.raises(np.linalg.LinAlgError, match="did not converge"):
            linalg.eigvalsh(a, method=method)


# ----------------------------------- layout: cholesky, inv, det, slogdet work on a's transpose


def _square_layouts(a):
    big = np.zeros((a.shape[0], 2 * a.shape[1]), dtype=a.dtype)
    big[:, ::2] = a
    ro = a.copy()
    ro.flags.writeable = False
    return [a.copy(), np.asfortranarray(a), big[:, ::2], a[::-1, ::-1].copy()[::-1, ::-1], ro]


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("upper", [False, True])
def test_cholesky_layouts_and_unread_triangle(dtype, method, upper):
    h = hpd(30, 60) if dtype == np.complex128 else (lambda m: m @ m.T + 30 * np.eye(30))(crand((30, 30), 60).real)
    a = with_garbage(h, "upper" if upper else "lower").astype(dtype)  # junk where it must not read
    want = np.linalg.cholesky(h, upper=upper)
    results = [linalg.cholesky(x, upper=upper, method=method) for x in _square_layouts(a)]
    for c in results:
        assert c.dtype == dtype and c.flags.c_contiguous
        npt.assert_allclose(c, want, rtol=1e-12, atol=1e-12)
        npt.assert_array_equal(c, results[0])  # identical whatever the input layout


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("method", METHODS)
def test_inv_det_slogdet_layouts(dtype, method):
    a = crand((25, 25), 61)
    a = a.astype(dtype) if dtype == np.complex128 else a.real.copy()
    inv0, det0, sl0 = linalg.inv(a, method=method), linalg.det(a, method=method), linalg.slogdet(a, method=method)
    npt.assert_allclose(inv0, np.linalg.inv(a), rtol=1e-10, atol=1e-12)
    npt.assert_allclose(det0, np.linalg.det(a), rtol=1e-10)
    npt.assert_allclose(sl0.logabsdet, np.linalg.slogdet(a).logabsdet, rtol=1e-12)
    for x in _square_layouts(a):
        ix = linalg.inv(x, method=method)
        assert ix.dtype == dtype and ix.flags.c_contiguous
        npt.assert_array_equal(ix, inv0)
        assert linalg.det(x, method=method) == det0
        assert tuple(linalg.slogdet(x, method=method)) == tuple(sl0)


@pytest.mark.parametrize("fn", [linalg.cholesky, linalg.inv, linalg.det, linalg.slogdet])
@pytest.mark.parametrize("method", METHODS)
def test_non_square_rejected(fn, method):
    for dtype in (np.float64, np.complex128):
        with pytest.raises(ValueError, match="square"):
            fn(np.ones((3, 4), dtype=dtype), method=method)


@pytest.mark.parametrize("method", METHODS)
def test_cholesky_inv_inputs_not_modified_and_not_aliased(method):
    for dtype in (np.float64, np.complex128):
        h = hpd(10, 62).astype(dtype) if dtype == np.complex128 else (lambda m: m @ m.T + 10 * np.eye(10))(crand((10, 10), 62).real)
        before = h.copy()
        c, i = linalg.cholesky(h, method=method), linalg.inv(h, method=method)
        linalg.det(h, method=method)
        npt.assert_array_equal(h, before)
        assert not np.shares_memory(c, h) and not np.shares_memory(i, h)
