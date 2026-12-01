"""pandas DataFrame and Series inputs.

pEigen converts every argument with ``np.asarray``, so pandas objects work wherever an array does and
results come back as NumPy arrays, as with ``numpy.linalg`` and ``scipy.linalg``. Labels are ignored:
operands are matched by position, not aligned on their index. Under pandas copy-on-write (the default
from pandas 3) ``np.asarray(df)`` is a read-only view, so these tests also pin that no routine needs
to write into its input.
"""

import numpy as np
import numpy.testing as npt
import pytest

pd = pytest.importorskip("pandas")

from peigen import decomp, linalg

N = 6
_rng = np.random.default_rng(42)
_m = _rng.standard_normal((N, N))
SPD = _m @ _m.T + N * np.eye(N)
GEN = _rng.standard_normal((N, N)) + N * np.eye(N)
TALL = _rng.standard_normal((2 * N, N))
RHS = _rng.standard_normal(N)
RHS2 = _rng.standard_normal((N, 3))

ROWS = [f"r{i}" for i in range(N)]
COLS = [f"c{i}" for i in range(N)]


def frame(a, index=None, columns=None):
    return pd.DataFrame(a.copy(), index=index, columns=columns)


def series(v, index=None):
    return pd.Series(v.copy(), index=index)


def assert_same(got, want):
    """Results from pandas input must equal the ndarray results, and be NumPy, not pandas."""
    if isinstance(want, tuple):
        assert type(got) is type(want) and len(got) == len(want)
        for g, w in zip(got, want):
            assert_same(g, w)
        return
    assert not isinstance(got, (pd.DataFrame, pd.Series))
    if isinstance(want, np.ndarray):
        assert isinstance(got, np.ndarray) and got.shape == want.shape
    npt.assert_array_equal(np.asarray(got), np.asarray(want))


DENSE = [
    ("matmul", lambda a, b, b2: linalg.matmul(a, b2), GEN),
    ("solve", lambda a, b, b2: linalg.solve(a, b), GEN),
    ("solve 2-D rhs", lambda a, b, b2: linalg.solve(a, b2), GEN),
    ("qr", lambda a, b, b2: linalg.qr(a), TALL),
    ("svd", lambda a, b, b2: linalg.svd(a), TALL),
    ("svd_compute", lambda a, b, b2: linalg.svd_compute(a), TALL),
    ("eigh", lambda a, b, b2: linalg.eigh(a), SPD),
    ("eighvals", lambda a, b, b2: linalg.eighvals(a), SPD),
    ("eigvalsh", lambda a, b, b2: linalg.eigvalsh(a), SPD),
    ("eigh_compute", lambda a, b, b2: linalg.eigh_compute(a), SPD),
    ("norm", lambda a, b, b2: linalg.norm(a), GEN),
    ("norm of a Series", lambda a, b, b2: linalg.norm(b), GEN),
    ("cholesky", lambda a, b, b2: linalg.cholesky(a), SPD),
    ("lu", lambda a, b, b2: linalg.lu(a), GEN),
    ("det", lambda a, b, b2: linalg.det(a), GEN),
    ("slogdet", lambda a, b, b2: linalg.slogdet(a), GEN),
    ("inv", lambda a, b, b2: linalg.inv(a), GEN),
    ("lstsq", lambda a, b, b2: linalg.lstsq(a, np.r_[b, b]), TALL),
    ("pinv", lambda a, b, b2: linalg.pinv(a), TALL),
    ("eig", lambda a, b, b2: linalg.eig(a), GEN),
    ("eigvals", lambda a, b, b2: linalg.eigvals(a), GEN),
    ("eigh(a, b)", lambda a, b, b2: linalg.eigh(a, a + np.eye(len(a))), SPD),
    ("schur", lambda a, b, b2: linalg.schur(a), GEN),
    ("schur sorted", lambda a, b, b2: linalg.schur(a, sort="lhp"), GEN),
    ("hessenberg", lambda a, b, b2: linalg.hessenberg(a, calc_q=True), GEN),
    ("expm", lambda a, b, b2: linalg.expm(a), GEN),
    ("sqrtm", lambda a, b, b2: linalg.sqrtm(a), SPD),
    ("logm", lambda a, b, b2: linalg.logm(a), SPD),
    ("fractional_matrix_power", lambda a, b, b2: linalg.fractional_matrix_power(a, 0.3), SPD),
    ("cosm", lambda a, b, b2: linalg.cosm(a), GEN),
    ("decomp.SVD.solve", lambda a, b, b2: decomp.SVD(a).solve(np.r_[b, b]), TALL),
]


@pytest.mark.parametrize("name, call, a", DENSE, ids=[d[0] for d in DENSE])
def test_dense_pandas_input_matches_ndarray(name, call, a):
    want = call(a.copy(), RHS.copy(), RHS2.copy())
    df = frame(a, columns=[f"c{j}" for j in range(a.shape[1])])
    got = call(df, series(RHS, ROWS), frame(RHS2, ROWS))
    assert_same(got, want)


@pytest.mark.parametrize("name, call, a", DENSE, ids=[d[0] for d in DENSE])
def test_read_only_input(name, call, a):
    # What np.asarray(df) returns under copy-on-write; checked directly so it holds on pandas 2 too.
    ro = [x.copy() for x in (a, RHS, RHS2)]
    for x in ro:
        x.flags.writeable = False
    assert_same(call(*ro), call(a.copy(), RHS.copy(), RHS2.copy()))


def test_inputs_are_not_modified():
    df, s = frame(GEN, ROWS, COLS), series(RHS, ROWS)
    df_before, s_before = df.copy(), s.copy()
    for call, _, a in [(c, n, a) for n, c, a in DENSE if a is GEN]:
        call(df, s, frame(RHS2))
    pd.testing.assert_frame_equal(df, df_before)
    pd.testing.assert_series_equal(s, s_before)


def test_labels_are_ignored_not_aligned():
    # Like NumPy and SciPy, operands are matched by position. A right-hand side whose index is in a
    # different order than the matrix rows is *not* realigned; callers reindex first.
    a = frame(GEN, ROWS, COLS)
    b = series(RHS, ROWS)
    shuffled = b.iloc[::-1]
    npt.assert_array_equal(linalg.solve(a, shuffled), linalg.solve(GEN, RHS[::-1]))
    npt.assert_array_equal(linalg.solve(a, shuffled.reindex(a.index)), linalg.solve(GEN, RHS))


def test_solution_labels_round_trip():
    # Wrapping a result back in pandas is one line: x is indexed by the columns of A.
    a = frame(GEN, ROWS, COLS)
    x = pd.Series(linalg.solve(a, series(RHS, ROWS)), index=a.columns)
    npt.assert_allclose(a @ x, RHS, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    "dtype", ["float32", "int64", "Int64", "Float64", "boolean"], ids=lambda d: d
)
def test_numeric_column_dtypes(dtype):
    a = np.array([[2.0, 1.0], [1.0, 3.0]]) if dtype != "boolean" else np.eye(2)
    df = pd.DataFrame(a).astype(dtype)
    npt.assert_allclose(linalg.inv(df), np.linalg.inv(a))


def test_mixed_column_dtypes():
    df = pd.DataFrame({"x": np.array([2, 1], dtype="int32"), "y": np.array([1.0, 3.0], dtype="float32")})
    npt.assert_allclose(linalg.inv(df), np.linalg.inv([[2.0, 1.0], [1.0, 3.0]]))


@pytest.mark.parametrize("dtype", ["Int64", "Float64"])
@pytest.mark.parametrize(
    "call",
    [
        lambda a: linalg.inv(a),
        lambda a: linalg.solve(np.eye(2), a),
        lambda a: linalg.norm(a),
        lambda a: decomp.SVD(a),
    ],
    ids=["inv", "solve rhs", "norm", "SVD"],
)
def test_missing_values_raise_clear_error(dtype, call):
    # A frame mixing a nullable column holding pd.NA with another dtype converts to an object array,
    # which NumPy cannot cast; the error must say what is wrong and how to fix it.
    a = pd.DataFrame({"x": pd.array([1, None], dtype=dtype), "y": [3.0, 5.0]})
    with pytest.raises(TypeError, match=r"missing values \(pd\.NA\)"):
        call(a)


@pytest.mark.parametrize("dtype", ["Int64", "Float64"])
def test_nullable_series_with_na(dtype):
    # pandas 3 converts a single nullable column with pd.NA to float64 with NaN; older pandas gives an
    # object array. Either way the result must not be a silently wrong number.
    b = pd.Series(pd.array([1, None], dtype=dtype))
    try:
        x = linalg.solve(np.eye(2), b)
    except TypeError as exc:
        assert "missing values (pd.NA)" in str(exc)
    else:
        assert np.isnan(x).any()


def test_non_numeric_columns_raise():
    df = pd.DataFrame({"x": [1.0, 2.0], "y": ["a", "b"]})
    with pytest.raises(ValueError, match="could not convert"):
        linalg.inv(df)


def test_nan_propagates_like_numpy():
    # pEigen does not check for NaN (NumPy doesn't either; SciPy's check_finite does), so a frame
    # with missing data stored as NaN gives NaN results rather than an error.
    a = frame(GEN)
    a.iloc[0, 1] = np.nan
    assert np.isnan(linalg.solve(a, RHS)).all()


# ------------------------------------------------------------------------------------- sparse


@pytest.fixture
def sp():
    return pytest.importorskip("scipy.sparse")


def test_sparse_solvers_accept_series_and_frames(sp):
    from peigen import sparse

    a = sp.csc_matrix(SPD)
    s, df = series(RHS, ROWS), frame(RHS2, ROWS)
    for method in ("auto", "cholesky", "lu", "cg", "minres", "gmres", "bicgstab"):
        npt.assert_array_equal(sparse.solve(a, s, method=method), sparse.solve(a, RHS, method=method))
        npt.assert_array_equal(sparse.solve(a, df, method=method), sparse.solve(a, RHS2, method=method))
    npt.assert_array_equal(sparse.factorize(a).solve(s), sparse.factorize(a).solve(RHS))
    npt.assert_array_equal(sparse.cholesky(a).solve(df), sparse.cholesky(a).solve(RHS2))
    npt.assert_array_equal(sparse.lstsq(sp.csc_matrix(TALL), series(np.r_[RHS, RHS])),
                           sparse.lstsq(sp.csc_matrix(TALL), np.r_[RHS, RHS]))
    npt.assert_array_equal(sparse.spmm(a, df), sparse.spmm(a, RHS2))
    assert sparse.solve_stats(a, s, method="cg") == sparse.solve_stats(a, RHS, method="cg")


def test_eigsh_accepts_series_v0(sp):
    from peigen import sparse

    a = sp.csc_matrix(SPD)
    v0 = series(np.ones(N), ROWS)
    w, v = sparse.eigsh(a, k=2, v0=v0)
    w0, v0_ = sparse.eigsh(a, k=2, v0=np.ones(N))
    npt.assert_array_equal(w, w0)
    npt.assert_array_equal(v, v0_)


def test_from_coo_takes_edge_list_columns(sp):
    from peigen import sparse

    edges = pd.DataFrame({"i": [0, 1, 2, 0], "j": [0, 1, 2, 2], "w": [4.0, 5.0, 6.0, 1.0]})
    a = sparse.from_coo(edges["w"], edges["i"], edges["j"], shape=(3, 3))
    npt.assert_array_equal(a.toarray(), [[4.0, 0.0, 1.0], [0.0, 5.0, 0.0], [0.0, 0.0, 6.0]])


def test_pandas_sparse_frame_via_to_coo(sp):
    from peigen import sparse

    dense = SPD * (np.abs(SPD) > 1.0)
    sdf = pd.DataFrame(dense).astype(pd.SparseDtype("float64", 0.0))
    a = sdf.sparse.to_coo().tocsc()
    npt.assert_allclose(sparse.solve(a, RHS), np.linalg.solve(dense, RHS), rtol=1e-10)
