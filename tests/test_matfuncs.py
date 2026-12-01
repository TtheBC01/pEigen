"""Matrix functions, Schur and Hessenberg forms, and the generalized symmetric eigenproblem, checked
against SciPy and against their defining identities.

Every routine runs with both backends (LAPACK, and Eigen throughout), on real and complex input,
except schur's sort, which needs LAPACK.
"""

import numpy as np
import numpy.testing as npt
import pytest
import scipy.linalg as sl

from peigen import build_config, linalg

LAPACK = build_config()["lapack_enabled"]
METHODS = ["lapack", "eigen"] if LAPACK else ["eigen"]
needs_lapack = pytest.mark.skipif(not LAPACK, reason="needs a build with LAPACK")


def rand(n, seed, kind="real"):
    rng = np.random.default_rng(seed)
    a = rng.standard_normal((n, n))
    if kind == "complex":
        a = a + 1j * rng.standard_normal((n, n))
    return a / np.sqrt(n)


def right_half(n, seed, kind="real"):
    """Nonnormal, eigenvalues in a disc around 3: real principal log, roots and powers."""
    return rand(n, seed, kind) + 3 * np.eye(n)


def negative(n, seed, kind="real"):
    """Eigenvalues in a disc around -3, so a real matrix has negative real eigenvalues."""
    return rand(n, seed, kind) - 3 * np.eye(n)


def spd(n, seed, kind="real"):
    a = rand(n, seed, kind) * np.sqrt(n)
    return a @ a.conj().T / n + np.eye(n)


def rel(x, y):
    return np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-300)


KINDS = ["real", "complex"]


# ----------------------------------------------------------------------------------------- expm


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("norm", [1e-3, 0.1, 0.6, 1.5, 4.0, 40.0, 400.0])
def test_expm_matches_scipy_at_every_pade_degree(method, kind, norm):
    # The 1-norm picks the Pade degree (3, 5, 7, 9, then 13 with squarings).
    a = rand(30, 1, kind)
    a *= norm / np.linalg.norm(a, 1)
    e = linalg.expm(a, method=method)
    assert e.dtype == (np.complex128 if kind == "complex" else np.float64)
    assert rel(e, sl.expm(a)) < 1e-13


@pytest.mark.parametrize("method", METHODS)
def test_expm_identities(method):
    a = rand(20, 2)
    npt.assert_allclose(linalg.expm(a, method=method) @ linalg.expm(-a, method=method), np.eye(20), atol=1e-12)
    d = np.diag([0.5, -1.0, 2.0])
    npt.assert_allclose(linalg.expm(d, method=method), np.diag(np.exp([0.5, -1.0, 2.0])), rtol=1e-14)
    npt.assert_allclose(linalg.expm(np.zeros((4, 4)), method=method), np.eye(4))
    # A nilpotent matrix: exp is a finite sum.
    n = np.array([[0.0, 1.0, 2.0], [0, 0, 3.0], [0, 0, 0]])
    npt.assert_allclose(linalg.expm(n, method=method), np.eye(3) + n + n @ n / 2, rtol=1e-14)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("fn", ["cosm", "sinm", "coshm", "sinhm"])
@pytest.mark.parametrize("kind", KINDS)
def test_trig_and_hyperbolic_match_scipy(method, fn, kind):
    a = rand(25, 3, kind) * 2
    out = getattr(linalg, fn)(a, method=method)
    assert out.dtype == (np.complex128 if kind == "complex" else np.float64)
    assert rel(out, getattr(sl, fn)(a)) < 1e-13


def test_cos_sin_identity():
    a = rand(15, 4, "complex")
    c, s = linalg.cosm(a), linalg.sinm(a)
    npt.assert_allclose(c @ c + s @ s, np.eye(15), atol=1e-12)


# ---------------------------------------------------------------------------------------- sqrtm


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("make", [right_half, negative, rand, spd])
def test_sqrtm(method, kind, make):
    a = make(25, 5, kind)
    x = linalg.sqrtm(a, method=method)
    # Real input stays real unless it has a negative eigenvalue.
    real_result = kind == "real" and np.all(np.linalg.eigvals(a)[np.isreal(np.linalg.eigvals(a))].real > 0)
    assert x.dtype == (np.float64 if real_result else np.complex128)
    assert rel(x @ x, a) < 1e-12
    assert rel(x, sl.sqrtm(a)) < 1e-11
    # Principal root: eigenvalues in the right half plane (on the imaginary axis for negative ones).
    assert np.all(np.linalg.eigvals(x).real >= -1e-10)


@pytest.mark.parametrize("method", METHODS)
def test_sqrtm_special_cases(method):
    npt.assert_array_equal(linalg.sqrtm([[-4.0]], method=method), [[2j]])
    npt.assert_array_equal(linalg.sqrtm(-np.eye(3), method=method), 1j * np.eye(3))
    npt.assert_array_equal(linalg.sqrtm(np.zeros((3, 3)), method=method), np.zeros((3, 3)))
    npt.assert_allclose(linalg.sqrtm(np.diag([0.0, 4.0]), method=method), np.diag([0.0, 2.0]))
    # A singular matrix with a square root: [[4, 1], [0, 0]].
    x = linalg.sqrtm([[4.0, 1.0], [0.0, 0.0]], method=method)
    npt.assert_allclose(x @ x, [[4.0, 1.0], [0.0, 0.0]], atol=1e-14)
    # A matrix with a negative zero imaginary part on the diagonal is still on the principal branch.
    npt.assert_array_equal(linalg.sqrtm(np.diag([complex(-4, -0.0)]), method=method), [[2j]])


@pytest.mark.parametrize("method", METHODS)
def test_sqrtm_no_square_root(method):
    with pytest.raises(np.linalg.LinAlgError, match="no square root"):
        linalg.sqrtm([[0.0, 1.0], [0.0, 0.0]], method=method)


# ----------------------------------------------------------------------------------------- logm


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("make", [right_half, negative, rand, spd])
def test_logm(method, kind, make):
    a = make(25, 6, kind)
    w = np.linalg.eigvals(a)
    real_result = kind == "real" and np.all(w[np.isreal(w)].real > 0)
    l = linalg.logm(a, method=method)
    assert l.dtype == (np.float64 if real_result else np.complex128)
    assert rel(linalg.expm(l), a) < 1e-12
    assert rel(l, sl.logm(a)) < 1e-11
    # Principal logarithm: eigenvalues with imaginary part in (-pi, pi].
    assert np.all(np.abs(np.linalg.eigvals(l).imag) <= np.pi + 1e-10)


@pytest.mark.parametrize("method", METHODS)
def test_logm_negative_identity_is_on_the_principal_branch(method):
    expected = 1j * np.pi * np.eye(2)
    npt.assert_allclose(linalg.logm(-np.eye(2), method=method), expected, atol=1e-14)
    minus = np.diag([complex(-1, -0.0), complex(-1, -0.0)])
    npt.assert_allclose(linalg.logm(minus, method=method), expected, atol=1e-14)


@pytest.mark.parametrize("method", METHODS)
def test_logm_singular(method):
    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        linalg.logm(np.diag([0.0, 4.0]), method=method)
    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        linalg.logm(np.zeros((3, 3), dtype=complex), method=method)


# ------------------------------------------------------------------------ fractional_matrix_power


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("make", [right_half, negative])
@pytest.mark.parametrize("t", [0.3, -0.7, 2.6, -3.4, 0.5])
def test_fractional_matrix_power(method, kind, make, t):
    a = make(20, 7, kind)
    out = linalg.fractional_matrix_power(a, t, method=method)
    real_result = kind == "real" and make is right_half
    assert out.dtype == (np.float64 if real_result else np.complex128)
    assert rel(out, sl.fractional_matrix_power(a, t)) < 1e-11
    if t == 0.5:
        assert rel(out, linalg.sqrtm(a, method=method)) < 1e-11


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("t", [0, 1, 2, 5, -1, -3, 3.0])
def test_fractional_matrix_power_integer_exponents(method, kind, t):
    a = negative(12, 8, kind)  # integer powers stay real even with negative eigenvalues
    out = linalg.fractional_matrix_power(a, t, method=method)
    assert out.dtype == a.dtype
    npt.assert_allclose(out, np.linalg.matrix_power(a, int(t)), rtol=1e-11, atol=1e-13)


@pytest.mark.parametrize("method", METHODS)
def test_fractional_matrix_power_singular(method):
    # Semisimple zero eigenvalues have fractional powers.
    npt.assert_allclose(linalg.fractional_matrix_power(np.diag([0.0, 4.0]), 0.5, method=method), np.diag([0.0, 2.0]))
    x = linalg.fractional_matrix_power([[4.0, 1.0], [0.0, 0.0]], 0.5, method=method)
    npt.assert_allclose(x @ x, [[4.0, 1.0], [0.0, 0.0]], atol=1e-14)
    # A Jordan block for zero has none (SciPy returns zeros here).
    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        linalg.fractional_matrix_power([[0.0, 1.0], [0.0, 0.0]], 0.5, method=method)
    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        linalg.fractional_matrix_power(np.diag([0.0, 4.0]), -1, method=method)


def test_fractional_matrix_power_exponent_checks():
    with pytest.raises(TypeError, match="real"):
        linalg.fractional_matrix_power(np.eye(2), 0.5j)
    with pytest.raises(ValueError, match="finite"):
        linalg.fractional_matrix_power(np.eye(2), np.inf)
    npt.assert_allclose(linalg.fractional_matrix_power(np.eye(2) * 4, np.float32(0.5)), 2 * np.eye(2))


# ---------------------------------------------------------------------------------------- schur


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("output", ["real", "complex"])
def test_schur(method, kind, output):
    a = rand(30, 9, kind)
    t, z = linalg.schur(a, output, method=method)
    complex_out = kind == "complex" or output == "complex"
    assert t.dtype == z.dtype == (np.complex128 if complex_out else np.float64)
    assert rel(z @ t @ z.conj().T, a) < 1e-13
    npt.assert_allclose(z.conj().T @ z, np.eye(30), atol=1e-13)
    assert np.all(np.tril(t, -1 if complex_out else -2) == 0)
    if not complex_out:
        # 2x2 blocks do not overlap.
        sub = np.diag(t, -1) != 0
        assert not np.any(sub[1:] & sub[:-1])
    wt, wa = np.linalg.eigvals(t), np.linalg.eigvals(a)
    assert np.abs(wt[:, None] - wa[None, :]).min(axis=1).max() < 1e-12


@needs_lapack
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("sort", ["lhp", "rhp", "iuc", "ouc"])
def test_schur_sort_strings_match_scipy(kind, sort):
    a = rand(30, 10, kind) * 1.5
    t, z, sdim = linalg.schur(a, sort=sort)
    _, _, sdim_scipy = sl.schur(a, sort=sort)
    assert sdim == sdim_scipy
    assert rel(z @ t @ z.conj().T, a) < 1e-13
    lead = np.linalg.eigvals(t[:sdim, :sdim])
    rest = np.linalg.eigvals(t[sdim:, sdim:])
    test = {"lhp": lambda w: w.real < 0, "rhp": lambda w: w.real >= 0,
            "iuc": lambda w: np.abs(w) <= 1, "ouc": lambda w: np.abs(w) > 1}[sort]
    assert np.all(test(lead)) and not np.any(test(rest))


@needs_lapack
def test_schur_sort_callables():
    a = rand(20, 11) * 2
    # Real output: two-argument callables get (re, im), one-argument ones the complex eigenvalue.
    t2, _, s2 = linalg.schur(a, sort=lambda re, im: re > 0)
    t1, _, s1 = linalg.schur(a, sort=lambda w: w.real > 0)
    assert s1 == s2 == sl.schur(a, sort=lambda re, im: re > 0)[2]
    assert np.all(np.linalg.eigvals(t1[:s1, :s1]).real > 0)
    ac = rand(20, 12, "complex")
    _, _, sc = linalg.schur(ac, sort=lambda w: abs(w) < 0.5)
    assert sc == sl.schur(ac, sort=lambda w: abs(w) < 0.5)[2]
    # A complex conjugate pair moves together when only one of it is selected: start with the pair
    # +-2i last, behind three real eigenvalues.
    q, _ = np.linalg.qr(np.random.default_rng(19).standard_normal((5, 5)))
    d = np.zeros((5, 5))
    d[:3, :3] = np.diag([5.0, 4.0, 3.0])
    d[3:, 3:] = [[0.0, -2.0], [2.0, 0.0]]
    t, z, sp = linalg.schur(q @ d @ q.T, sort=lambda re, im: im > 0)
    assert sp == 2
    npt.assert_allclose(np.sort_complex(np.linalg.eigvals(t[:2, :2])), [-2j, 2j], atol=1e-12)
    # Defaulted parameters do not count: this callable takes the complex eigenvalue. (SciPy calls
    # every real-output callable with (re, im), which would pass the imaginary part as r.)
    _, _, sd = linalg.schur(a, sort=lambda w, r=0.8: abs(w) < r)
    assert sd == np.sum(np.abs(np.linalg.eigvals(a)) < 0.8)
    # A ufunc gets as many arguments as it takes (nin).
    assert linalg.schur(a, sort=np.isfinite)[2] == 20
    # Real input, complex output: the callable gets the complex eigenvalue.
    _, _, so = linalg.schur(a, "complex", sort=lambda w: w.imag > 1e-8)
    assert so == np.sum(np.linalg.eigvals(a).imag > 1e-8)


def test_schur_errors_and_empty():
    a = rand(6, 20)
    npt.assert_array_equal(linalg.schur(a, "r")[0], linalg.schur(a)[0])
    npt.assert_array_equal(linalg.schur(a, "c")[0], linalg.schur(a, "complex")[0])
    with pytest.raises(ValueError, match="output"):
        linalg.schur(np.eye(2), "foo")
    with pytest.raises(ValueError, match="sort"):
        linalg.schur(np.eye(2), sort="xyz")
    with pytest.raises(ValueError, match="method='lapack'"):
        linalg.schur(np.eye(2), sort="lhp", method="eigen")
    with pytest.raises(ValueError, match="square"):
        linalg.schur(np.ones((2, 3)))
    t, z = linalg.schur(np.zeros((0, 0)))
    assert t.shape == z.shape == (0, 0)


# ----------------------------------------------------------------------------------- hessenberg


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("n", [1, 2, 3, 25])
def test_hessenberg(method, kind, n):
    a = rand(n, 13, kind)
    h, q = linalg.hessenberg(a, calc_q=True, method=method)
    assert h.dtype == q.dtype == a.dtype
    assert np.all(np.tril(h, -2) == 0)
    npt.assert_allclose(q.conj().T @ q, np.eye(n), atol=1e-13)
    assert rel(q @ h @ q.conj().T, a) < 1e-13
    h_only = linalg.hessenberg(a, method=method)
    assert isinstance(h_only, np.ndarray)
    npt.assert_allclose(h_only, h)
    if method == "lapack":
        npt.assert_allclose(h, sl.hessenberg(a), atol=1e-13)


# ------------------------------------------------------------------------------ eigh(a, b)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("type_", [1, 2, 3])
@pytest.mark.parametrize("lower", [True, False])
def test_eigh_generalized(method, kind, type_, lower):
    n = 20
    a = spd(n, 14, kind) - 2 * np.eye(n)  # indefinite
    b = spd(n, 15, kind)
    keep = "lower" if lower else "upper"
    junk = np.full((n, n), 99.0)
    ag = np.where(np.tri(n, dtype=bool) if lower else np.tri(n, dtype=bool).T, a, junk)
    bg = np.where(np.tri(n, dtype=bool) if lower else np.tri(n, dtype=bool).T, b, junk)
    w, v = linalg.eigh(ag, bg, lower=lower, type=type_, method=method)
    ws = sl.eigh(a, b, type=type_, eigvals_only=True)
    npt.assert_allclose(w, ws, rtol=1e-12, atol=1e-12)
    assert w.dtype == np.float64 and v.dtype == a.dtype, keep
    lhs = {1: a @ v, 2: a @ b @ v, 3: b @ a @ v}[type_]
    rhs = {1: b @ v * w, 2: v * w, 3: v * w}[type_]
    npt.assert_allclose(lhs, rhs, atol=1e-11)
    gram = v.conj().T @ (np.linalg.inv(b) if type_ == 3 else b) @ v
    npt.assert_allclose(gram, np.eye(n), atol=1e-11)
    npt.assert_allclose(linalg.eigvalsh(ag, bg, lower=lower, type=type_, method=method), w, rtol=1e-12, atol=1e-12)
    npt.assert_allclose(linalg.eighvals(ag, bg, lower=lower, type=type_, method=method), w, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("method", METHODS)
def test_eigh_generalized_mixed_dtypes_and_imaginary_diagonal(method):
    a = spd(8, 16)
    b = spd(8, 17, "complex")
    w = linalg.eigvalsh(a, b, method=method)
    npt.assert_allclose(w, sl.eigvalsh(a.astype(complex), b), rtol=1e-12)
    # Imaginary parts on the diagonals are ignored, as LAPACK does.
    bi = b + 1j * np.diag(np.arange(8.0))
    npt.assert_allclose(linalg.eigvalsh(a, bi, method=method), w, rtol=1e-12)


@pytest.mark.parametrize("method", METHODS)
def test_eigh_generalized_errors(method):
    with pytest.raises(np.linalg.LinAlgError, match="positive definite"):
        linalg.eigh(np.eye(3), -np.eye(3), method=method)
    with pytest.raises(ValueError, match="same shape"):
        linalg.eigh(np.eye(2), np.eye(3), method=method)
    for bad in (4, 0, 1.7, True):
        with pytest.raises(ValueError, match="type"):
            linalg.eigh(np.eye(2), np.eye(2), type=bad, method=method)
    with pytest.raises(np.linalg.LinAlgError, match="infs or NaNs"):
        linalg.eigh(np.eye(2), np.diag([1.0, np.nan]), method=method)
    w, v = linalg.eigh(np.zeros((0, 0)), np.zeros((0, 0)), method=method)
    assert w.shape == (0,) and v.shape == (0, 0)


# --------------------------------------------------------------------------- shared input checks


NONSQUARE_CHECKED = ["expm", "sqrtm", "logm", "hessenberg", "schur", "cosm", "sinm", "coshm", "sinhm",
                     "fractional_matrix_power"]


@pytest.mark.parametrize("fn", NONSQUARE_CHECKED)
def test_rejects_nonsquare_and_nonfinite(fn):
    g = getattr(linalg, fn)
    f = (lambda a: g(a, 0.5)) if fn == "fractional_matrix_power" else g
    with pytest.raises(ValueError, match=f"{fn} requires a square"):
        f(np.ones((2, 3)))
    with pytest.raises(np.linalg.LinAlgError, match="infs or NaNs"):
        f(np.array([[1.0, np.nan], [0.0, 1.0]]))


INPUT_TYPE_CHECKED = {
    "expm": (linalg.expm, sl.expm),
    "sqrtm": (linalg.sqrtm, sl.sqrtm),
    "logm": (linalg.logm, sl.logm),
    "cosm": (linalg.cosm, sl.cosm),
    "sinhm": (linalg.sinhm, sl.sinhm),
    "fractional_matrix_power": (lambda a: linalg.fractional_matrix_power(a, 0.3),
                                lambda a: sl.fractional_matrix_power(a, 0.3)),
    "hessenberg": (lambda a: linalg.hessenberg(a, calc_q=True)[0], lambda a: sl.hessenberg(a)),
    "schur": (lambda a: linalg.schur(a)[0], lambda a: sl.schur(a)[0]),
}


@pytest.mark.parametrize("fn", list(INPUT_TYPE_CHECKED))
def test_empty_and_input_types(fn):
    f, ref = INPUT_TYPE_CHECKED[fn]
    assert f(np.zeros((0, 0))).shape == (0, 0)
    a = right_half(6, 18)
    expected = f(a)
    npt.assert_allclose(f(a.tolist()), expected)
    npt.assert_allclose(f(np.asfortranarray(a)), expected)
    big = np.zeros((12, 12))
    big[::2, ::2] = a
    npt.assert_allclose(f(big[::2, ::2]), expected)  # non-contiguous
    a32 = a.astype(np.float32)
    npt.assert_allclose(f(a32), ref(a32.astype(np.float64)), rtol=1e-10, atol=1e-12)
    assert f(a32).dtype == np.float64
    assert f(a.astype(np.complex64)).dtype == np.complex128
    ints = np.array([[3, 1, 0], [0, 4, 1], [1, 0, 5]])
    npt.assert_allclose(f(ints), f(ints.astype(np.float64)))


def test_eigh_generalized_input_types():
    a, b = spd(5, 21), spd(5, 22)
    w = linalg.eigvalsh(a, b)
    npt.assert_allclose(linalg.eigvalsh(a.tolist(), b.tolist()), w)
    npt.assert_allclose(linalg.eigvalsh(a.astype(np.float32), b.astype(np.float32)),
                        sl.eigvalsh(a.astype(np.float32).astype(float), b.astype(np.float32).astype(float)), rtol=1e-12)
    ints = np.array([[2, 1], [1, 3]])
    npt.assert_allclose(linalg.eigvalsh(ints, np.eye(2, dtype=int)), np.linalg.eigvalsh(ints.astype(float)))


# ------------------------------------------------------- regressions found in review (branch cuts)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_negative_then_positive_real_eigenvalue(method, dtype):
    # Eigen's 2x2 power and logarithm kernels took log1p of a quotient with a negative-zero imaginary
    # part when a negative real eigenvalue preceded a positive one on the Schur diagonal, and were
    # off by a branch; the Schur form is reordered to avoid it.
    a = np.array([[-2.0, 1.0], [0.0, 3.0]], dtype=dtype)
    for t in (0.5, 0.3, -0.7, 2.6):
        assert rel(linalg.fractional_matrix_power(a, t, method=method), sl.fractional_matrix_power(a, t)) < 1e-13
    assert rel(linalg.logm(a, method=method), sl.logm(a)) < 1e-13
    b = np.array([[1.0, 1.0, 0.0], [0.0, -2.0, 1.0], [0.0, 0.0, 3.0]], dtype=dtype)
    for t in (0.5, 0.3, 1.5):
        assert rel(linalg.fractional_matrix_power(b, t, method=method), sl.fractional_matrix_power(b, t)) < 1e-13
    assert rel(linalg.logm(b, method=method), sl.logm(b)) < 1e-13


@pytest.mark.parametrize("method", METHODS)
def test_powers_and_logs_of_random_real_matrices(method):
    # About 1 in 9 of these failed before the reordering.
    rng = np.random.default_rng(23)
    for i in range(60):
        n = (2, 3, 4, 6)[i % 4]
        a = rng.standard_normal((n, n))
        f = linalg.fractional_matrix_power(a, 0.5, method=method)
        assert rel(f @ f, a) < 1e-10
        assert rel(linalg.expm(linalg.logm(a, method=method)), a) < 1e-10
        # Complex input with exactly real eigenvalues of both signs.
        d = np.diag(rng.standard_normal(n)) + np.triu(rng.standard_normal((n, n)), 1) + 0j
        g = linalg.fractional_matrix_power(d, 0.5, method=method)
        assert rel(g @ g, d) < 1e-10


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_fractional_power_of_singular_matrix_with_mixed_signs(method, dtype):
    # An exactly zero, semisimple eigenvalue between a negative and a positive one: the singular path
    # (zeros moved last) and the branch-cut reordering together.
    s = np.array([[-2.0, 1.0, 0.5], [0.0, 0.0, 1.0], [0.0, 0.0, 3.0]], dtype=dtype)
    for t in (0.5, 0.3, 1.7):
        f = linalg.fractional_matrix_power(s, t, method=method)
        assert f.dtype == np.complex128
        assert rel(f, sl.fractional_matrix_power(s, t)) < 1e-12
    f = linalg.fractional_matrix_power(s, 0.5, method=method)
    assert rel(f @ f, s) < 1e-12
    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        linalg.fractional_matrix_power(s, -0.5, method=method)
    # Semisimplicity is judged relative to the matrix: a tiny Jordan block is still a Jordan block.
    with pytest.raises(np.linalg.LinAlgError, match="singular"):
        linalg.fractional_matrix_power([[0.0, 1e-20], [0.0, 0.0]], 0.5, method=method)


def test_sqrtm_near_overflow():
    npt.assert_allclose(linalg.sqrtm([[-1.5e308]]), [[1j * np.sqrt(1.5e308)]])
    npt.assert_allclose(linalg.sqrtm([[1.5e308 + 0j]]), [[np.sqrt(1.5e308)]])
