"""sparse.lstsq / SparseLeastSquares: augmented, normal and qr methods, damp, refinement, errors."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import numpy.testing as npt
import pytest

sp = pytest.importorskip("scipy.sparse")

from peigen import decomp, sparse

METHODS = ["augmented", "normal", "qr"]


def tall(m=300, n=80, seed=1):
    return (sp.random(m, n, density=0.05, random_state=seed) + sp.eye(m, n)).tocsc()


def grid_lsq(k, anchor=1.0, dense_row=False):
    """Gradient rows on a k x k grid plus anchor rows (weight `anchor`) on 5% of the nodes.

    cond(A) grows like 1/anchor. `dense_row` adds one row touching every unknown.
    """
    n = k * k
    idx = np.arange(n).reshape(k, k)
    rows, cols, vals, r = [], [], [], 0
    for a, b in [(idx[:-1, :], idx[1:, :]), (idx[:, :-1], idx[:, 1:])]:
        cnt = a.size
        rr = np.arange(r, r + cnt)
        rows += [rr, rr]
        cols += [a.ravel(), b.ravel()]
        vals += [-np.ones(cnt), np.ones(cnt)]
        r += cnt
    sel = np.flatnonzero(np.random.default_rng(1).random(n) < 0.05)
    rows.append(np.arange(r, r + sel.size))
    cols.append(sel)
    vals.append(anchor * (1.0 + np.random.default_rng(2).random(sel.size)))
    r += sel.size
    if dense_row:
        rows.append(np.full(n, r))
        cols.append(np.arange(n))
        vals.append(np.full(n, 1.0 / n))
        r += 1
    return sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(r, n))


def dense_ridge(a, b, damp):
    d = a.toarray()
    n = d.shape[1]
    if damp == 0.0:
        return np.linalg.lstsq(d, b, rcond=None)[0]
    pad = np.zeros((n,) + b.shape[1:])
    return np.linalg.lstsq(np.vstack([d, damp * np.eye(n)]), np.concatenate([b, pad]), rcond=None)[0]


@pytest.mark.parametrize("fmt", ["csc", "csr", "coo"])
@pytest.mark.parametrize("method", METHODS)
def test_matches_dense_lstsq(method, fmt):
    a = tall().asformat(fmt)
    rng = np.random.default_rng(0)
    b1 = rng.standard_normal(a.shape[0])
    b2 = rng.standard_normal((a.shape[0], 4))
    x1 = sparse.lstsq(a, b1, method=method)
    x2 = sparse.lstsq(a, b2, method=method)
    assert x1.shape == (a.shape[1],) and x2.shape == (a.shape[1], 4)
    npt.assert_allclose(x1, dense_ridge(a, b1, 0.0), atol=1e-11)
    npt.assert_allclose(x2, dense_ridge(a, b2, 0.0), atol=1e-11)


@pytest.mark.parametrize("damp", [1e-3, 0.3, 5.0])
@pytest.mark.parametrize("method", METHODS)
def test_damp_matches_dense_ridge(method, damp):
    a = tall()
    b = np.random.default_rng(3).standard_normal((a.shape[0], 2))
    npt.assert_allclose(sparse.lstsq(a, b, method=method, damp=damp), dense_ridge(a, b, damp), atol=1e-11)


@pytest.mark.parametrize("method", METHODS)
def test_object_reuse_and_properties(method):
    a = tall()
    ls = sparse.SparseLeastSquares(a, method=method, damp=0.0)
    assert ls.shape == a.shape and ls.method == method and ls.damp == 0.0
    assert ls.factor_nnz > 0
    assert ls.rank == (a.shape[1] if method == "qr" else None)
    b = np.random.default_rng(4).standard_normal((a.shape[0], 6))
    x = ls.solve(b)
    for j in range(b.shape[1]):
        npt.assert_allclose(ls.solve(b[:, j]), x[:, j], atol=1e-12)
    assert decomp.SparseLeastSquares is sparse.SparseLeastSquares


def test_refinement_recovers_accuracy_on_ill_conditioned_problem():
    # cond(A) ~ 1e7: the plain normal-equations-like factorizations lose ~cond^2 * eps, refinement
    # brings them back to roundoff level on a consistent system.
    a = grid_lsq(20, anchor=1e-6)
    x_true = np.random.default_rng(5).standard_normal(a.shape[1])
    b = a @ x_true

    def err(x):
        return np.linalg.norm(x - x_true) / np.linalg.norm(x_true)

    for method in ("augmented", "normal"):
        ls = sparse.SparseLeastSquares(a, method=method)
        assert err(ls.solve(b, refine=False)) > 1e-9
        assert err(ls.solve(b)) < 1e-12
    assert err(sparse.lstsq(a, b, method="qr")) < 1e-12


def test_too_ill_conditioned_raises_except_qr():
    a = (sp.random(600, 200, density=0.02, random_state=2) + sp.eye(600, 200)).tolil()
    a[:, 1] = a[:, 0] + 1e-9 * sp.random(600, 1, density=0.05, random_state=3)  # cond ~ 1e9
    a = a.tocsc()
    x_true = np.random.default_rng(6).standard_normal(200)
    b = a @ x_true
    for method in ("augmented", "normal"):
        with pytest.raises(np.linalg.LinAlgError, match="qr"):
            sparse.lstsq(a, b, method=method)
    x = sparse.lstsq(a, b, method="qr")
    assert np.linalg.norm(x - x_true) / np.linalg.norm(x_true) < 1e-5


def test_rank_deficient():
    a = tall()
    ad = sp.hstack([a, a[:, :1]]).tocsc()  # duplicate column
    b = np.random.default_rng(7).standard_normal(a.shape[0])
    for method in ("augmented", "normal"):
        with pytest.raises(np.linalg.LinAlgError, match="rank deficient"):
            sparse.SparseLeastSquares(ad, method=method)
    ls = sparse.SparseLeastSquares(ad, method="qr")
    assert ls.rank == a.shape[1]
    x = ls.solve(b)
    # A basic least-squares solution: optimal residual, not the minimum-norm x.
    npt.assert_allclose(ad.T @ (b - ad @ x), 0.0, atol=1e-10)
    npt.assert_allclose(np.linalg.norm(b - ad @ x), np.linalg.norm(b - a @ dense_ridge(a, b, 0.0)), rtol=1e-10)
    for method in METHODS:
        npt.assert_allclose(sparse.lstsq(ad, b, method=method, damp=0.1), dense_ridge(ad, b, 0.1), atol=1e-10)


def test_wide_matrix():
    w = (sp.random(40, 100, density=0.1, random_state=3) + sp.eye(40, 100)).tocsc()
    b = np.random.default_rng(8).standard_normal(40)
    for method in ("augmented", "normal"):
        with pytest.raises(np.linalg.LinAlgError):
            sparse.lstsq(w, b, method=method)
    ls = sparse.SparseLeastSquares(w, method="qr")
    assert ls.rank == 40
    npt.assert_allclose(w @ ls.solve(b), b, atol=1e-11)
    for method in METHODS:
        npt.assert_allclose(sparse.lstsq(w, b, method=method, damp=0.1), dense_ridge(w, b, 0.1), atol=1e-10)


def test_qr_fill_does_not_depend_on_row_order():
    # Eigen's SparseQR pivots column k on row k; without pEigen's row permutation, shuffled rows
    # make R nearly dense. With it, R has about the fill of the Cholesky factor of A^T A.
    a = grid_lsq(40)
    shuffled = a[np.random.default_rng(9).permutation(a.shape[0])].tocsc()
    qr = sparse.SparseLeastSquares(shuffled, method="qr")
    normal = sparse.SparseLeastSquares(shuffled, method="normal")
    assert qr.factor_nnz < 1.5 * normal.factor_nnz
    b = np.random.default_rng(10).standard_normal(a.shape[0])
    npt.assert_allclose(qr.solve(b), normal.solve(b), atol=1e-10)


def test_dense_row_keeps_augmented_sparse():
    a = grid_lsq(30, dense_row=True)
    aug = sparse.SparseLeastSquares(a, method="augmented")
    normal = sparse.SparseLeastSquares(a, method="normal")
    n = a.shape[1]
    assert normal.factor_nnz > 0.4 * n * n  # A^T A is dense
    assert aug.factor_nnz < 0.05 * normal.factor_nnz
    b = np.random.default_rng(11).standard_normal(a.shape[0])
    npt.assert_allclose(aug.solve(b), normal.solve(b), atol=1e-10)


@pytest.mark.parametrize("method", METHODS)
def test_empty_shapes(method):
    for shape in [(0, 5), (7, 0), (0, 0)]:
        a = sp.csc_matrix(shape)
        ls = sparse.SparseLeastSquares(a, method=method)
        x = ls.solve(np.ones((shape[0], 2)))
        assert x.shape == (shape[1], 2)
        npt.assert_array_equal(x, 0.0)


def test_input_validation():
    a = tall()
    b = np.ones(a.shape[0])
    with pytest.raises(ValueError, match="method"):
        sparse.lstsq(a, b, method="svd")
    for bad in (-1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="damp"):
            sparse.lstsq(a, b, damp=bad)
    with pytest.raises(ValueError, match="rows"):
        sparse.lstsq(a, np.ones(a.shape[0] + 1))
    with pytest.raises(ValueError):
        sparse.lstsq(a, np.ones((a.shape[0], 2, 2)))
    bad_a = a.copy()
    bad_a.data[3] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        sparse.lstsq(bad_a, b)
    with pytest.raises(TypeError):
        sparse.lstsq(a.astype(np.complex128), b)


def test_input_not_modified_and_duplicates_summed():
    rows = np.array([0, 0, 1, 2, 3, 3, 4])
    cols = np.array([0, 0, 1, 0, 1, 1, 0])
    vals = np.array([1.0, 2.0, 3.0, 4.0, 5.0, -1.0, 2.0])
    coo = sp.coo_matrix((vals, (rows, cols)), shape=(5, 2))
    csr = sp.csr_matrix((vals, cols, np.array([0, 2, 3, 4, 6, 7])), shape=(5, 2))  # duplicates kept
    snapshot = (csr.data.copy(), csr.indices.copy(), csr.indptr.copy())
    b = np.arange(5.0)
    ref = dense_ridge(coo.tocsc(), b, 0.0)
    for method in METHODS:
        npt.assert_allclose(sparse.lstsq(coo, b, method=method), ref, atol=1e-12)
        npt.assert_allclose(sparse.lstsq(csr, b, method=method), ref, atol=1e-12)
    for before, after in zip(snapshot, (csr.data, csr.indices, csr.indptr)):
        npt.assert_array_equal(before, after)


@pytest.mark.parametrize("method", METHODS)
def test_concurrent_solves(method):
    a = grid_lsq(25)
    ls = sparse.SparseLeastSquares(a, method=method)
    rhs = [np.random.default_rng(s).standard_normal((a.shape[0], 3)) for s in range(8)]
    expected = [ls.solve(b) for b in rhs]
    with ThreadPoolExecutor(max_workers=4) as pool:
        got = list(pool.map(ls.solve, rhs))
    for e, g in zip(expected, got):
        npt.assert_array_equal(e, g)
