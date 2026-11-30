"""MINRES and GMRES in sparse.solve / sparse.solve_stats."""

import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import numpy.testing as npt
import pytest

sp = pytest.importorskip("scipy.sparse")

from peigen import sparse

pytestmark = pytest.mark.sparse


def laplacian_2d(n):
    t = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n))
    return (sp.kron(sp.eye(n), t) + sp.kron(t, sp.eye(n))).tocsc()


def convection_diffusion(n, peclet):
    """Upwind-free 2D convection-diffusion: nonsymmetric, nonsingular."""
    h = 1.0 / (n + 1)
    d = sp.diags([-1 - peclet * h / 2, 2.0, -1 + peclet * h / 2], [-1, 0, 1], shape=(n, n))
    return (sp.kron(sp.eye(n), d) + sp.kron(d, sp.eye(n))).tocsc()


def mixed_sign_diagonal(n=300, seed=3):
    """Symmetric indefinite with a diagonal of both signs and widely varying size."""
    rng = np.random.default_rng(seed)
    d = rng.choice([-1.0, 1.0], n) * np.logspace(0, 3, n)
    q = sp.random(n, n, density=0.01, random_state=seed)
    return (sp.diags(d) + 0.1 * (q + q.T)).tocsc()


def relative_residual(a, x, b):
    return np.linalg.norm(b - a @ x) / np.linalg.norm(b)


INDEFINITE = (laplacian_2d(30) - 2.5 * sp.eye(900)).tocsc()  # eigenvalues on both sides of 0
NONSYMMETRIC = convection_diffusion(40, 50.0)


@pytest.mark.parametrize("preconditioner", ["none", "jacobi"])
def test_minres_solves_symmetric_indefinite(preconditioner):
    b = np.random.default_rng(0).standard_normal((900, 3))
    x = sparse.solve(INDEFINITE, b, method="minres", preconditioner=preconditioner, tol=1e-10)
    assert x.shape == (900, 3)
    for j in range(3):
        assert relative_residual(INDEFINITE, x[:, j], b[:, j]) <= 1e-9
    x1 = sparse.solve(INDEFINITE, b[:, 0], method="minres", preconditioner=preconditioner, tol=1e-10)
    assert x1.shape == (900,)
    npt.assert_allclose(x1, x[:, 0], rtol=1e-12, atol=1e-12)


def test_minres_jacobi_uses_absolute_diagonal():
    # 1 / a_ii would be an indefinite preconditioner here, which MINRES cannot use; 1 / |a_ii| is
    # positive definite and undoes the 1..1000 diagonal scaling.
    a = mixed_sign_diagonal()
    b = np.random.default_rng(1).standard_normal(a.shape[0])
    plain = sparse.solve_stats(a, b, method="minres", tol=1e-10, maxiter=20000)
    jacobi = sparse.solve_stats(a, b, method="minres", preconditioner="jacobi", tol=1e-10)
    assert plain["residual"] <= 1e-9 and jacobi["residual"] <= 1e-9
    assert jacobi["iterations"] < plain["iterations"] / 3


@pytest.mark.parametrize("preconditioner", ["none", "jacobi", "ilu"])
def test_gmres_solves_nonsymmetric(preconditioner):
    b = np.random.default_rng(2).standard_normal((NONSYMMETRIC.shape[0], 2))
    x = sparse.solve(NONSYMMETRIC, b, method="gmres", preconditioner=preconditioner, tol=1e-10)
    for j in range(2):
        assert relative_residual(NONSYMMETRIC, x[:, j], b[:, j]) <= 1e-9


def test_gmres_ilu_and_restart_reduce_iterations():
    b = np.random.default_rng(3).standard_normal(NONSYMMETRIC.shape[0])
    plain = sparse.solve_stats(NONSYMMETRIC, b, method="gmres")
    ilu = sparse.solve_stats(NONSYMMETRIC, b, method="gmres", preconditioner="ilu")
    long_restart = sparse.solve_stats(NONSYMMETRIC, b, method="gmres", restart=200)
    assert ilu["iterations"] < plain["iterations"] / 10
    assert long_restart["iterations"] < plain["iterations"]
    for stats in (plain, ilu, long_restart):
        assert stats["residual"] <= 1e-7


def test_gmres_ilu_reaches_tight_tol_on_true_residual():
    # Left-preconditioned GMRES stops on ||M^-1 r||; here that met tol=1e-10 while ||r|| / ||b||
    # was 1.2e-9. A plain restart returned at once (the preconditioned test was already met), so
    # the restart must tighten GMRES's own tolerance.
    m = 100
    h = 1.0 / (m + 1)
    c = sp.diags([-1.0 - 25 * h, 2.0, -1.0 + 25 * h], [-1, 0, 1], shape=(m, m))
    a = (sp.kron(sp.eye(m), c) + sp.kron(c, sp.eye(m))).tocsc()
    b = np.ones(m * m)
    stats = sparse.solve_stats(a, b, method="gmres", preconditioner="ilu", tol=1e-10)
    assert stats["residual"] <= 1e-9 and stats["iterations"] < 50


def test_gmres_unstable_ilu_raises_with_hint():
    # IncompleteLUT does not pivot; on this indefinite matrix it breaks down. The true-residual
    # check must catch it rather than return a wrong answer.
    b = np.random.default_rng(0).random(900)
    with pytest.raises(RuntimeError, match="does not pivot"):
        sparse.solve(INDEFINITE, b, method="gmres", preconditioner="ilu")


def test_hopeless_restarts_fail_fast():
    # Restarts with a tightened tolerance must not spend the whole maxiter (2 n = 20000 here) when
    # they make no progress: that turned an instant failure into minutes on large problems.
    a = (laplacian_2d(100) - 2.5 * sp.eye(10000)).tocsc()
    b = np.random.default_rng(0).random(10000)
    with pytest.raises(RuntimeError) as err:
        sparse.solve(a, b, method="gmres", preconditioner="ilu")
    iterations = int(re.search(r"iters=(\d+)", str(err.value)).group(1))
    assert iterations < 2000


def test_minres_nonsymmetric_hint():
    a = sp.diags([-1.5, 2.0, -0.5], [-1, 0, 1], shape=(400, 400)).tocsc()
    with pytest.raises(RuntimeError, match="symmetric"):
        sparse.solve(a, np.ones(400), method="minres")


def test_iterative_solves_from_threads():
    # The iterative solvers release the GIL; concurrent solves must not interfere.
    b = np.random.default_rng(5).standard_normal((NONSYMMETRIC.shape[0], 4))
    expected = [sparse.solve(NONSYMMETRIC, b[:, j], method="gmres", tol=1e-10) for j in range(4)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda j: sparse.solve(NONSYMMETRIC, b[:, j], method="gmres", tol=1e-10),
                                range(4)))
    for x, x0 in zip(results, expected):
        npt.assert_array_equal(x, x0)


@pytest.mark.parametrize("method", ["minres", "gmres"])
def test_maxiter_reached_raises(method):
    b = np.random.default_rng(4).standard_normal(900)
    a = INDEFINITE if method == "minres" else convection_diffusion(30, 50.0)
    with pytest.raises(RuntimeError, match="did not converge"):
        sparse.solve(a, b, method=method, maxiter=5)


@pytest.mark.parametrize("method", ["minres", "gmres"])
def test_zero_rhs(method):
    b = np.zeros(900)
    npt.assert_array_equal(sparse.solve(INDEFINITE, b, method=method), b)
    assert sparse.solve_stats(INDEFINITE, b, method=method)["residual"] == 0.0


def test_solve_stats_covers_every_iterative_method():
    a = laplacian_2d(20)
    b = np.ones(400)
    for method in ("cg", "minres", "gmres", "bicgstab"):
        stats = sparse.solve_stats(a, b, method=method, tol=1e-10)
        assert stats["iterations"] > 0 and stats["residual"] <= 1e-9, method
    with pytest.raises(ValueError, match="iterative methods"):
        sparse.solve_stats(a, b, method="lu")


@pytest.mark.parametrize(
    "method, preconditioner",
    [("minres", "ichol"), ("minres", "ilu"), ("gmres", "ichol"), ("bicgstab", "jacobi"),
     ("lu", "jacobi"), ("auto", "ilu"), ("cholesky", "jacobi"), ("gmres", "bogus")],
)
def test_unsupported_preconditioner_raises(method, preconditioner):
    a = laplacian_2d(10)
    with pytest.raises(ValueError, match="preconditioner"):
        sparse.solve(a, np.ones(100), method=method, preconditioner=preconditioner)


def test_invalid_method_and_restart():
    a = laplacian_2d(10)
    with pytest.raises(ValueError, match="minres, gmres"):
        sparse.solve(a, np.ones(100), method="qmr")
    with pytest.raises(ValueError, match="restart"):
        sparse.solve(a, np.ones(100), method="gmres", restart=0)
    with pytest.raises(ValueError, match="ilu_fill_factor"):
        sparse.solve(a, np.ones(100), method="gmres", preconditioner="ilu", ilu_fill_factor=0)
