"""pEigen from many threads at once.

The extension releases the GIL around its numerical work, and on free-threaded Python (3.14t and
later) it runs without a GIL at all, so calls from different threads overlap. Each test starts its
threads together at a barrier so that they do, and checks every result against one computed on a
single thread.
"""

import os
import subprocess
import sys
import sysconfig
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import numpy.testing as npt
import pytest

from peigen import build_config, decomp, linalg

THREADS = 8
METHODS = ["eigen", "lapack"] if build_config()["lapack_enabled"] else ["eigen"]


def run_in_threads(fn, threads=THREADS):
    """Call fn(i) on `threads` threads, released together; return the results in order of i."""
    barrier = threading.Barrier(threads)

    def task(i):
        barrier.wait()
        return fn(i)

    with ThreadPoolExecutor(max_workers=threads) as pool:
        return list(pool.map(task, range(threads)))


@pytest.mark.skipif(not sysconfig.get_config_var("Py_GIL_DISABLED"), reason="not a free-threaded Python build")
def test_importing_peigen_keeps_the_gil_disabled():
    # On a free-threaded build, importing an extension that does not declare GIL-free support
    # turns the GIL back on for the whole process, with a RuntimeWarning. In a fresh interpreter,
    # so that what the test suite imports does not count.
    env = {k: v for k, v in os.environ.items() if k != "PYTHON_GIL"}
    code = "import sys, peigen, peigen._core, peigen.sparse; print(sys._is_gil_enabled())"
    out = subprocess.run(
        [sys.executable, "-W", "error::RuntimeWarning", "-c", code], env=env, capture_output=True, text=True
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "False"


def _dense_problems(seed):
    rng = np.random.default_rng(seed)
    n = 120
    a = rng.standard_normal((n, n)) + n**0.5 * np.eye(n)
    c = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    spd = a @ a.T + n * np.eye(n)
    herm = c @ c.conj().T + n * np.eye(n)
    b = rng.standard_normal((n, 3))
    tall = rng.standard_normal((2 * n, n))
    return {
        "matmul": lambda: linalg.matmul(a, c),
        "solve": lambda: linalg.solve(a, b),
        "inv": lambda: linalg.inv(c),
        "det": lambda: np.array(linalg.det(a)),
        "eigvalsh": lambda: linalg.eigvalsh(herm),
        "eigvals": lambda: np.sort_complex(linalg.eigvals(a)),
        "svdvals": lambda: linalg.svd(tall)[1],
        "cholesky": lambda: linalg.cholesky(spd),
        "lstsq": lambda: linalg.lstsq(tall, tall[:, :2])[0],
        "expm": lambda: linalg.expm(a / n),
        "sqrtm": lambda: linalg.sqrtm(herm),
    }


def test_dense_routines_from_many_threads():
    # Each thread runs every routine, on the same input as some other threads, so that LAPACK and
    # BLAS calls overlap in all combinations.
    problems = [_dense_problems(seed) for seed in range(2)]
    expected = [{name: f() for name, f in p.items()} for p in problems]

    def work(i):
        p = problems[i % 2]
        return [{name: f() for name, f in p.items()} for _ in range(3)]

    for i, rounds in enumerate(run_in_threads(work)):
        for got in rounds:
            for name, value in got.items():
                # Not bit for bit: a multithreaded BLAS may split the work differently when
                # several calls run at once.
                npt.assert_allclose(value, expected[i % 2][name], rtol=1e-9, atol=1e-11, err_msg=name)


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_eig_eigenvectors_from_many_threads(method, dtype):
    # Accelerate's classic dgeev_ returns wrong eigenvectors for complex conjugate pairs when
    # several threads call it at once, so pEigen uses its newer one. OpenBLAS 0.3.32's zgeev does
    # the same on x86_64, so pEigen runs it on one thread at a time.
    rng = np.random.default_rng(12)
    n = 80
    a = rng.standard_normal((n, n)).astype(dtype)
    if dtype == np.complex128:
        a += 1j * rng.standard_normal((n, n))

    def residuals(i):
        out = []
        for _ in range(6):
            w, v = linalg.eig(a, method=method)
            out.append(np.abs(a @ v - v * w).max())
        return out

    worst = max(max(r) for r in run_in_threads(residuals))
    assert worst < 1e-10


@pytest.mark.parametrize("cls", [decomp.LU, decomp.Cholesky, decomp.QR, decomp.SVD])
def test_shared_dense_factorization(cls):
    rng = np.random.default_rng(1)
    n = 150
    a = rng.standard_normal((n, n))
    a = a @ a.T + n * np.eye(n)
    fac = cls(a)
    rhs = [rng.standard_normal((n, k)) for k in (1, 4, 1, 7, 2, 1, 3, 5)]
    expected = [fac.solve(b) for b in rhs]
    got = run_in_threads(lambda i: [fac.solve(rhs[(i + j) % len(rhs)]) for j in range(len(rhs))])
    for i, xs in enumerate(got):
        for j, x in enumerate(xs):
            npt.assert_allclose(x, expected[(i + j) % len(rhs)], rtol=1e-10, atol=1e-12)


sp = pytest.importorskip("scipy.sparse")

from peigen import sparse  # noqa: E402


def laplacian_2d(nx, shift=0.0):
    t = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(nx, nx))
    return (sp.kron(sp.eye(nx), t) + sp.kron(t, sp.eye(nx)) + shift * sp.eye(nx * nx)).tocsc()


@pytest.mark.parametrize("mode", ["ldlt", "llt", "multifrontal"])
def test_shared_sparse_cholesky(mode):
    a = laplacian_2d(40)
    rng = np.random.default_rng(2)
    # The first many-RHS solve with "multifrontal" builds the blocked solver; let the threads race
    # to build it.
    fac = sparse.cholesky(a, mode=mode)
    rhs = [rng.standard_normal((a.shape[0], k)) for k in (1, 6, 2, 1, 9, 3, 1, 4)]
    expected = [sparse.cholesky(a, mode=mode).solve(b) for b in rhs]
    got = run_in_threads(lambda i: [fac.solve(rhs[(i + j) % len(rhs)]) for j in range(len(rhs))])
    for i, xs in enumerate(got):
        for j, x in enumerate(xs):
            npt.assert_allclose(x, expected[(i + j) % len(rhs)], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("mode", ["ldlt", "llt", "multifrontal"])
def test_refactorize_while_other_threads_solve(mode):
    # Half the threads refactorize one object back and forth between two matrices with the same
    # pattern while the other half solve with it and read its determinant and factors. Every
    # result must belong to one of the two factorizations, never a mix.
    mats = [laplacian_2d(45), laplacian_2d(45, shift=1.0)]
    dense = [m.toarray() for m in mats]
    fac = sparse.cholesky(mats[0], mode=mode)
    logdets = [sparse.cholesky(m, mode=mode).logdet() for m in mats]
    b = np.random.default_rng(3).standard_normal((mats[0].shape[0], 2))
    x_expected = [np.linalg.solve(d, b) for d in dense]

    def work(i):
        out = []
        for j in range(12):
            if i % 2 == 0:
                fac.refactorize(mats[(i // 2 + j) % 2])
            else:
                out.append((fac.solve(b), fac.logdet(), fac.factor_nnz))
        return out

    for results in run_in_threads(work):
        for x, logdet, nnz in results:
            assert nnz > 0
            assert any(np.allclose(x, xe, rtol=1e-10, atol=1e-12) for xe in x_expected)
            assert any(np.isclose(logdet, ld, rtol=1e-12) for ld in logdets)


def test_shared_sparse_lu():
    a = (laplacian_2d(35) + sp.random(35**2, 35**2, density=2e-3, random_state=4)).tocsc()
    fac = sparse.factorize(a)
    rng = np.random.default_rng(5)
    rhs = [rng.standard_normal((a.shape[0], k)) for k in (1, 3, 2, 5)]
    expected = [fac.solve(b) for b in rhs]
    got = run_in_threads(lambda i: [fac.solve(rhs[(i + j) % len(rhs)]) for j in range(len(rhs))])
    for i, xs in enumerate(got):
        for j, x in enumerate(xs):
            npt.assert_array_equal(x, expected[(i + j) % len(rhs)])


@pytest.mark.parametrize("method", ["augmented", "normal", "qr"])
def test_shared_sparse_least_squares(method):
    a = sp.random(400, 120, density=0.05, format="csc", random_state=6) + sp.eye(400, 120)
    ls = sparse.SparseLeastSquares(a, method=method)
    rng = np.random.default_rng(7)
    rhs = [rng.standard_normal((400, k)) for k in (1, 2, 4, 1)]
    expected = [ls.solve(b) for b in rhs]
    got = run_in_threads(lambda i: [ls.solve(rhs[(i + j) % len(rhs)]) for j in range(len(rhs))])
    for i, xs in enumerate(got):
        for j, x in enumerate(xs):
            npt.assert_allclose(x, expected[(i + j) % len(rhs)], rtol=1e-10, atol=1e-12)


def test_sparse_routines_from_many_threads():
    a = laplacian_2d(30)
    complex_a = (a + 1j * sp.diags(np.linspace(-1, 1, a.shape[0]))).tocsc()
    b = np.random.default_rng(8).standard_normal((a.shape[0], 2))
    calls = {
        "spmm": lambda: sparse.spmm(a, b),
        "spspmm": lambda: sparse.spspmm(a, complex_a).toarray(),
        "solve": lambda: sparse.solve(a, b[:, 0]),
        "cg": lambda: sparse.solve(a, b[:, 0], method="cg", tol=1e-12),
        "gmres_complex": lambda: sparse.solve(complex_a, b[:, 0], method="gmres", tol=1e-12, restart=60),
        "eigsh": lambda: np.sort(sparse.eigsh(a, k=4, which="SA", return_eigenvectors=False)),
    }
    expected = {name: f() for name, f in calls.items()}
    for got in run_in_threads(lambda i: {name: f() for name, f in calls.items()}):
        for name, value in got.items():
            npt.assert_allclose(value, expected[name], rtol=1e-9, atol=1e-10, err_msg=name)
