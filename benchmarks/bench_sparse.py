"""Optional sparse benchmarks comparing pEigen and SciPy.

Matrices are 2D finite-difference operators on structured grids (Poisson Laplacian,
advection–diffusion, lumped mass) rather than unstructured random sparse patterns.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np

try:
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
except ImportError as exc:  # pragma: no cover
    raise SystemExit("SciPy is required for sparse benchmarks") from exc

from peigen import sparse

from _table import cg_row, compare_row, print_cg_section, print_compare_section


# (nx, ny) structured grids; n = nx * ny is the global matrix dimension.
BENCH_GRIDS = (
    (32, 32),  # n = 1024
    (45, 45),  # n = 2025
    (64, 32),  # n = 2048
    (64, 64),  # n = 4096
    (128, 64),  # n = 8192
    (128, 128),  # n = 16384
)
RHS_COLS = 8
CG_RHS_COLS = 1
CG_PRECONDITIONERS = ("none", "jacobi", "ichol")
SOLVE_RTOL = 1e-8

# pEigen's "ichol" is zero-fill incomplete Cholesky. SciPy has no incomplete Cholesky, so the
# SciPy side of the "ichol" rows uses spilu, its closest built-in incomplete factorization (with
# fill, so it needs fewer iterations per solve but costs more to set up).
SCIPY_SPILU_DROP_TOL = 1e-4
SCIPY_SPILU_FILL_FACTOR = 20

# Advection–diffusion: -epsilon * Laplacian + v · grad (upwind), nonsymmetric.
ADV_DIFF_EPSILON = 1.0
ADV_DIFF_VX = 1.0
ADV_DIFF_VY = 0.5

# MINRES: shifted Laplacian L - shift * I, symmetric indefinite (a few hundred negative
# eigenvalues on the larger grids). GMRES(30) on advection–diffusion, plain and with ILU; the
# SciPy side of the ILU rows uses spilu with the same fill factor and drop tolerance.
MINRES_SHIFT = 0.05
GMRES_RESTART = 30
GMRES_ILU_FILL_FACTOR = 10
GMRES_ILU_DROP_TOL = 1e-4


def _timed(fn, *args, warmup: int = 3, runs: int = 10):
    for _ in range(warmup):
        fn(*args)

    durations = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn(*args)
        durations.append((time.perf_counter() - t0) * 1000.0)

    durations.sort()
    return durations[len(durations) // 2]


def _grid_label(nx: int, ny: int) -> str:
    n = nx * ny
    return f"{nx}x{ny} n={n}"


def _flat_index(i: int, j: int, nx: int) -> int:
    return i * nx + j


def laplacian_2d(nx: int, ny: int) -> sp.csc_matrix:
    """5-point Laplacian (-∇²) with homogeneous Dirichlet boundaries on an nx×ny grid.

    Each node uses a fixed diagonal of 4; missing neighbors at the boundary represent
    Dirichlet zero values (standard finite-difference Poisson benchmark).
    """
    n = nx * ny
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []

    for i in range(ny):
        for j in range(nx):
            k = _flat_index(i, j, nx)
            rows.append(k)
            cols.append(k)
            data.append(4.0)
            if i > 0:
                rows.append(k)
                cols.append(_flat_index(i - 1, j, nx))
                data.append(-1.0)
            if i < ny - 1:
                rows.append(k)
                cols.append(_flat_index(i + 1, j, nx))
                data.append(-1.0)
            if j > 0:
                rows.append(k)
                cols.append(_flat_index(i, j - 1, nx))
                data.append(-1.0)
            if j < nx - 1:
                rows.append(k)
                cols.append(_flat_index(i, j + 1, nx))
                data.append(-1.0)

    return sp.coo_matrix((data, (rows, cols)), shape=(n, n)).tocsc()


def advection_diffusion_2d(
    nx: int,
    ny: int,
    *,
    epsilon: float = ADV_DIFF_EPSILON,
    vx: float = ADV_DIFF_VX,
    vy: float = ADV_DIFF_VY,
) -> sp.csc_matrix:
    """Nonsymmetric advection–diffusion operator: -epsilon * Laplacian + v · ∇ (upwind)."""
    lap = laplacian_2d(nx, ny)
    n = nx * ny
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []

    hx = 1.0 / (nx + 1)
    hy = 1.0 / (ny + 1)

    for i in range(ny):
        for j in range(nx):
            k = _flat_index(i, j, nx)
            diag = 0.0

            if vx > 0.0:
                coeff = vx / hx
                if j > 0:
                    rows.append(k)
                    cols.append(_flat_index(i, j - 1, nx))
                    data.append(-coeff)
                diag += coeff
            elif vx < 0.0:
                coeff = -vx / hx
                if j < nx - 1:
                    rows.append(k)
                    cols.append(_flat_index(i, j + 1, nx))
                    data.append(-coeff)
                diag += coeff

            if vy > 0.0:
                coeff = vy / hy
                if i > 0:
                    rows.append(k)
                    cols.append(_flat_index(i - 1, j, nx))
                    data.append(-coeff)
                diag += coeff
            elif vy < 0.0:
                coeff = -vy / hy
                if i < ny - 1:
                    rows.append(k)
                    cols.append(_flat_index(i + 1, j, nx))
                    data.append(-coeff)
                diag += coeff

            if diag != 0.0:
                rows.append(k)
                cols.append(k)
                data.append(diag)

    adv = sp.coo_matrix((data, (rows, cols)), shape=(n, n)).tocsc()
    return (epsilon * lap + adv).tocsc()


def lumped_mass_2d(nx: int, ny: int) -> sp.csc_matrix:
    """Lumped mass matrix (cell area on the diagonal) for an nx×ny grid."""
    n = nx * ny
    hx = 1.0 / (nx + 1)
    hy = 1.0 / (ny + 1)
    cell_area = hx * hy
    return sp.diags(np.full(n, cell_area), format="csc")


def _maxiter(n: int, *, method: str) -> int:
    """Iteration cap aligned with pEigen defaults; CG on Laplacian needs more steps."""
    if method == "cg":
        return max(10 * n, 5000)
    return 2 * n


def _relative_residual(a, x: np.ndarray, b: np.ndarray) -> float:
    b_vec = np.asarray(b, dtype=np.float64).reshape(-1)
    x_vec = np.asarray(x, dtype=np.float64).reshape(-1)
    denom = np.linalg.norm(b_vec)
    if denom == 0.0:
        return float(np.linalg.norm(a @ x_vec - b_vec))
    return float(np.linalg.norm(a @ x_vec - b_vec) / denom)


def _scipy_cg_preconditioner(a, preconditioner: str):
    if preconditioner == "ichol":
        ilu = spla.spilu(
            a.tocsc(),
            drop_tol=SCIPY_SPILU_DROP_TOL,
            fill_factor=SCIPY_SPILU_FILL_FACTOR,
        )
        return spla.LinearOperator(a.shape, matvec=ilu.solve)
    if preconditioner == "jacobi":
        return sp.diags(1.0 / a.diagonal())
    return None


def _scipy_cg_solve(a, b: np.ndarray, *, rtol: float, maxiter: int, preconditioner: str) -> None:
    """SciPy CG with optional preconditioner (preconditioner setup included in the timing)."""
    b_vec = b if b.ndim == 1 else b[:, 0]
    kwargs: dict = {"rtol": rtol, "maxiter": maxiter}
    precond = _scipy_cg_preconditioner(a, preconditioner)
    if precond is not None:
        kwargs["M"] = precond
    spla.cg(a, b_vec, **kwargs)


def _scipy_cg_profile(
    a,
    b: np.ndarray,
    *,
    rtol: float,
    maxiter: int,
    preconditioner: str,
) -> dict:
    b_vec = b if b.ndim == 1 else b[:, 0]
    iters = [0]

    def _callback(_xk):
        iters[0] += 1

    kwargs: dict = {"rtol": rtol, "maxiter": maxiter, "callback": _callback}
    precond = _scipy_cg_preconditioner(a, preconditioner)
    if precond is not None:
        kwargs["M"] = precond
    x, info = spla.cg(a, b_vec, **kwargs)
    residual = _relative_residual(a, x, b_vec)
    converged = info == 0 and residual <= rtol
    return {
        "iters": iters[0] if info == 0 else maxiter,
        "residual": residual,
        "converged": converged,
    }


def _timed_cg_solve(fn, a, b) -> float:
    try:
        return _timed(fn, a, b)
    except RuntimeError:
        return float("nan")


def _peigen_cg_profile(
    a,
    b: np.ndarray,
    *,
    rtol: float,
    maxiter: int,
    preconditioner: str,
) -> dict:
    solve_kwargs: dict = {
        "method": "cg",
        "tol": rtol,
        "maxiter": maxiter,
        "preconditioner": preconditioner,
    }
    try:
        x = sparse.solve(a, b, **solve_kwargs)
        stats = sparse.solve_stats(a, b, **solve_kwargs)
        residual = _relative_residual(a, x, b)
        converged = residual <= rtol
        return {
            "iters": int(stats["iterations"]),
            "residual": residual,
            "converged": converged,
        }
    except RuntimeError:
        return {"iters": maxiter, "residual": float("nan"), "converged": False}


def _peigen_cg_solve(
    a,
    b: np.ndarray,
    *,
    rtol: float,
    maxiter: int,
    preconditioner: str,
):
    solve_kwargs: dict = {
        "method": "cg",
        "tol": rtol,
        "maxiter": maxiter,
        "preconditioner": preconditioner,
    }
    return sparse.solve(a, b, **solve_kwargs)


def _scipy_iterative_solve(
    solver: Callable,
    a,
    b: np.ndarray,
    *,
    rtol: float,
    maxiter: int,
) -> None:
    """Run SciPy iterative solver on each RHS column (mirrors pEigen column loop)."""
    if b.ndim == 1:
        solver(a, b, rtol=rtol, maxiter=maxiter)
        return
    for col in range(b.shape[1]):
        solver(a, b[:, col], rtol=rtol, maxiter=maxiter)


def _peigen_iterative_solve(method: str, a, b: np.ndarray, *, rtol: float, maxiter: int):
    return sparse.solve(a, b, method=method, tol=rtol, maxiter=maxiter)


def shifted_laplacian_2d(nx: int, ny: int) -> sp.csc_matrix:
    """Laplacian - shift * I (Helmholtz-type): symmetric indefinite, MINRES's use case."""
    return (laplacian_2d(nx, ny) - MINRES_SHIFT * sp.eye(nx * ny)).tocsc()


def _scipy_krylov(method: str, a, b: np.ndarray, *, rtol: float, maxiter: int,
                  preconditioner: str, count: list | None = None):
    """SciPy MINRES or GMRES(restart) with the matching preconditioner (setup included)."""
    kwargs: dict = {"rtol": rtol}
    if preconditioner == "ilu":
        ilu = spla.spilu(a.tocsc(), drop_tol=GMRES_ILU_DROP_TOL, fill_factor=GMRES_ILU_FILL_FACTOR)
        kwargs["M"] = spla.LinearOperator(a.shape, matvec=ilu.solve)

    def _count(_arg):
        count[0] += 1

    if method == "minres":
        if count is not None:
            kwargs["callback"] = _count
        return spla.minres(a, b, maxiter=maxiter, **kwargs)
    if count is not None:
        kwargs.update(callback=_count, callback_type="pr_norm")  # one call per inner iteration
    # SciPy's gmres maxiter counts restart cycles; pEigen's counts inner iterations.
    return spla.gmres(a, b, restart=GMRES_RESTART, maxiter=-(-maxiter // GMRES_RESTART), **kwargs)


def _krylov_row(method: str, preconditioner: str, label: str, a, b: np.ndarray, maxiter: int):
    # SciPy's minres stops on a residual relative to ||A|| ||x||, not ||b||: at rtol=1e-8 its true
    # relative residual here is 1e-5 to 1e-3. Tighten its rtol until it reaches SOLVE_RTOL, so the
    # timings compare equally accurate answers.
    opts = {"rtol": SOLVE_RTOL, "maxiter": maxiter, "preconditioner": preconditioner}
    while True:
        count = [0]
        x, info = _scipy_krylov(method, a, b, count=count, **opts)
        scipy_resid = _relative_residual(a, x, b)
        scipy_ok = info == 0 and scipy_resid <= SOLVE_RTOL
        if scipy_ok or method != "minres" or opts["rtol"] <= 1e-14:
            break
        opts["rtol"] /= 10
    scipy_ms = _timed(lambda x_, y_: _scipy_krylov(method, x_, y_, **opts), a, b)
    if opts["rtol"] != SOLVE_RTOL:
        label = f"{label} (scipy rtol {opts['rtol']:.0e})"

    peigen_kwargs = {"method": method, "tol": SOLVE_RTOL, "maxiter": maxiter,
                     "preconditioner": preconditioner, "restart": GMRES_RESTART}
    try:
        x = sparse.solve(a, b, **peigen_kwargs)
        peigen_resid = _relative_residual(a, x, b)
        peigen_iters = int(sparse.solve_stats(a, b, **peigen_kwargs)["iterations"])
        peigen_ok = peigen_resid <= SOLVE_RTOL
        peigen_ms = _timed(lambda x_, y_: sparse.solve(x_, y_, **peigen_kwargs), a, b)
    except RuntimeError:
        peigen_resid, peigen_iters, peigen_ok, peigen_ms = float("nan"), maxiter, False, float("nan")
    return cg_row(f"sparse_solve[{method},{preconditioner}]", label, scipy_ms, peigen_ms,
                  scipy_iters=count[0], peigen_iters=peigen_iters,
                  scipy_resid=scipy_resid, peigen_resid=peigen_resid,
                  scipy_ok=scipy_ok, peigen_ok=peigen_ok)


def run():
    rng = np.random.default_rng(321)

    print(
        "Grid operators: 5-point Laplacian (SPD/CG), upwind advection–diffusion "
        "(LU/BiCGSTAB), stiffness @ lumped mass (spspmm)"
    )

    spmm_rows: list[list[str]] = []
    for nx, ny in BENCH_GRIDS:
        a = laplacian_2d(nx, ny)
        n = nx * ny
        b = rng.standard_normal((n, RHS_COLS))
        label = _grid_label(nx, ny)

        scipy_ms = _timed(lambda x, y: x @ y, a, b)
        peigen_ms = _timed(sparse.spmm, a, b)
        spmm_rows.append(compare_row("spmm", label, scipy_ms, peigen_ms))
    print_compare_section(
        "Spmm (sparse @ dense; Laplacian operator)",
        spmm_rows,
        ref_label="scipy",
    )

    spspmm_rows: list[list[str]] = []
    for nx, ny in BENCH_GRIDS:
        stiffness = laplacian_2d(nx, ny)
        mass = lumped_mass_2d(nx, ny)
        label = _grid_label(nx, ny)

        scipy_ms = _timed(lambda k, m: k @ m, stiffness, mass)
        peigen_ms = _timed(sparse.spspmm, stiffness, mass)
        spspmm_rows.append(compare_row("spspmm", label, scipy_ms, peigen_ms))
    print_compare_section(
        "Spspmm (stiffness @ lumped mass, copy-out)",
        spspmm_rows,
        ref_label="scipy",
    )

    cg_rows: list[list[str]] = []
    cg_notes = (
        "Speedup only when both sides converge; same (A, b) per grid across preconditioners. "
        "ichol: pEigen zero-fill IncompleteCholesky; SciPy has no incomplete Cholesky, so its side "
        f"uses spilu(fill={SCIPY_SPILU_FILL_FACTOR}, drop_tol={SCIPY_SPILU_DROP_TOL})."
    )
    for nx, ny in BENCH_GRIDS:
        a = laplacian_2d(nx, ny)
        n = nx * ny
        b = rng.standard_normal(n)
        label = _grid_label(nx, ny)
        maxiter = _maxiter(n, method="cg")

        for preconditioner in CG_PRECONDITIONERS:
            op = f"sparse_solve[cg,{preconditioner}]"

            scipy_ms = _timed(
                lambda x, y, pre=preconditioner: _scipy_cg_solve(
                    x, y, rtol=SOLVE_RTOL, maxiter=maxiter, preconditioner=pre
                ),
                a,
                b,
            )
            peigen_ms = _timed_cg_solve(
                lambda x, y, pre=preconditioner: _peigen_cg_solve(
                    x, y, rtol=SOLVE_RTOL, maxiter=maxiter, preconditioner=pre
                ),
                a,
                b,
            )
            scipy_prof = _scipy_cg_profile(
                a, b, rtol=SOLVE_RTOL, maxiter=maxiter, preconditioner=preconditioner
            )
            peigen_prof = _peigen_cg_profile(
                a, b, rtol=SOLVE_RTOL, maxiter=maxiter, preconditioner=preconditioner
            )
            cg_rows.append(
                cg_row(
                    op,
                    label,
                    scipy_ms,
                    peigen_ms,
                    scipy_iters=scipy_prof["iters"],
                    peigen_iters=peigen_prof["iters"],
                    scipy_resid=scipy_prof["residual"],
                    peigen_resid=peigen_prof["residual"],
                    scipy_ok=scipy_prof["converged"],
                    peigen_ok=peigen_prof["converged"],
                )
            )
    print_cg_section(
        "Sparse solve [CG] (setup + solve; 2D Laplacian, SPD; single RHS)",
        cg_rows,
        notes=cg_notes,
    )

    bicgstab_rows: list[list[str]] = []
    for nx, ny in BENCH_GRIDS:
        a = advection_diffusion_2d(nx, ny)
        n = nx * ny
        b = rng.standard_normal((n, RHS_COLS))
        label = _grid_label(nx, ny)
        maxiter = _maxiter(n, method="bicgstab")

        scipy_ms = _timed(
            lambda x, y: _scipy_iterative_solve(
                spla.bicgstab, x, y, rtol=SOLVE_RTOL, maxiter=maxiter
            ),
            a,
            b,
        )
        peigen_ms = _timed(
            lambda x, y: _peigen_iterative_solve(
                "bicgstab", x, y, rtol=SOLVE_RTOL, maxiter=maxiter
            ),
            a,
            b,
        )
        bicgstab_rows.append(compare_row("sparse_solve[bicgstab]", label, scipy_ms, peigen_ms))
    print_compare_section(
        "Sparse solve [BiCGSTAB] (setup + solve; advection–diffusion)",
        bicgstab_rows,
        ref_label="scipy",
    )

    krylov_notes = (
        "Speedup only when both sides reach the true relative residual rtol "
        f"({SOLVE_RTOL:g}); iterations are inner iterations for GMRES."
    )
    minres_rows = []
    for nx, ny in BENCH_GRIDS:
        a = shifted_laplacian_2d(nx, ny)
        b = rng.standard_normal(nx * ny)
        minres_rows.append(_krylov_row("minres", "none", _grid_label(nx, ny), a, b,
                                       _maxiter(nx * ny, method="cg")))
    print_cg_section(
        f"Sparse solve [MINRES] (2D Laplacian - {MINRES_SHIFT:g} I, symmetric indefinite; single RHS)",
        minres_rows,
        notes=krylov_notes,
    )

    gmres_rows = []
    for nx, ny in BENCH_GRIDS:
        a = advection_diffusion_2d(nx, ny)
        b = rng.standard_normal(nx * ny)
        for preconditioner in ("none", "ilu"):
            gmres_rows.append(_krylov_row("gmres", preconditioner, _grid_label(nx, ny), a, b,
                                          _maxiter(nx * ny, method="gmres")))
    print_cg_section(
        f"Sparse solve [GMRES({GMRES_RESTART})] (setup + solve; advection–diffusion; single RHS)",
        gmres_rows,
        notes=krylov_notes + f" ilu: pEigen IncompleteLUT / SciPy spilu, fill {GMRES_ILU_FILL_FACTOR}, "
        f"drop_tol {GMRES_ILU_DROP_TOL:g}.",
    )

    factorize_rows: list[list[str]] = []
    for nx, ny in BENCH_GRIDS:
        a = advection_diffusion_2d(nx, ny)
        label = _grid_label(nx, ny)

        scipy_ms = _timed(lambda x: spla.splu(x.tocsc()), a)
        peigen_ms = _timed(sparse.factorize, a)
        factorize_rows.append(compare_row("sparse_factorize[lu]", label, scipy_ms, peigen_ms))
    print_compare_section(
        "Sparse factorize [LU] (pattern + numeric factorization; advection–diffusion)",
        factorize_rows,
        ref_label="scipy",
    )

    lu_rows: list[list[str]] = []
    for nx, ny in BENCH_GRIDS:
        a = advection_diffusion_2d(nx, ny)
        n = nx * ny
        b = rng.standard_normal((n, RHS_COLS))
        label = _grid_label(nx, ny)

        scipy_ms = _timed(spla.spsolve, a, b)
        peigen_ms = _timed(lambda x, y: sparse.solve(x, y, method="lu"), a, b)
        lu_rows.append(compare_row("sparse_solve[lu]", label, scipy_ms, peigen_ms))
    print_compare_section(
        "Sparse solve [LU] (factorize + solve; advection–diffusion)",
        lu_rows,
        ref_label="scipy",
    )


if __name__ == "__main__":
    run()
