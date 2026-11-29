"""Sparse symmetric eigensolver benchmark: pEigen eigsh vs SciPy eigsh (ARPACK).

For each problem, times computing k eigenpairs (factorization included) with

* scipy          - scipy.sparse.linalg.eigsh as is; with sigma it factors A - sigma M with
                   SuperLU (splu)
* scipy+cholmod  - ARPACK with a CHOLMOD factorization of A - sigma M as OPinv (scikit-sparse,
                   optional; only for shifts below the spectrum, where A - sigma M is positive
                   definite)
* peigen         - peigen.sparse.eigsh (thick-restart Lanczos; with sigma, multifrontal LDL^T)

and reports the largest relative eigenvalue difference from SciPy and pEigen's largest relative
residual ||A v - lambda M v|| / (|lambda| ||M v||).

Usage: python benchmarks/bench_eigsh.py [--quick]
"""

from __future__ import annotations

import argparse
import platform
import time

import numpy as np

try:
    import scipy
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
except ImportError as exc:  # pragma: no cover
    raise SystemExit("SciPy is required for this benchmark") from exc

try:
    from sksparse import cholmod
except ImportError:  # pragma: no cover - optional
    cholmod = None

from tabulate import tabulate

import peigen
from peigen import sparse

from _table import TABLEFMT


def laplacian_2d(nx: int, ny: int) -> sp.csc_matrix:
    """5-point Laplacian on an nx x ny grid. A non-square grid avoids the square grid's massively
    repeated eigenvalues (lambda = 4 has multiplicity ~nx), which no single-vector Lanczos code
    (ARPACK included) resolves in reasonable time."""
    tx = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(nx, nx))
    ty = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(ny, ny))
    return (sp.kron(sp.eye(ny), tx) + sp.kron(ty, sp.eye(nx))).tocsc()


def laplacian_3d(m: int) -> sp.csc_matrix:
    t = sp.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(m, m))
    i = sp.eye(m)
    return (sp.kron(sp.kron(t, i), i) + sp.kron(sp.kron(i, t), i) + sp.kron(sp.kron(i, i), t)).tocsc()


def lumped_mass(n: int) -> sp.csc_matrix:
    return sp.diags(1.0 + np.random.default_rng(0).random(n)).tocsc()


def problems(quick: bool):
    m2, m3 = (150, 25) if quick else (300, 40)
    a2 = laplacian_2d(m2, m2 + 13)
    a3 = laplacian_3d(m3)
    mass = lumped_mass(a2.shape[0])
    # (label, A, M, kwargs, cholmod-compatible shift)
    return [
        (f"2D Laplacian {m2}x{m2 + 13}, 10 smallest (sigma=0)", a2, None, dict(k=10, sigma=0.0), True),
        (f"3D Laplacian {m3}^3, 10 smallest (sigma=0)", a3, None, dict(k=10, sigma=0.0), True),
        (f"2D Laplacian {m2}x{m2 + 13}, 10 interior (sigma=4.001)", a2, None, dict(k=10, sigma=4.001), False),
        (f"2D Laplacian {m2}x{m2 + 13}, 10 largest (which=LA)", a2, None, dict(k=10, which="LA"), False),
        (f"2D Laplacian {m2}x{m2 + 13}, M lumped, 10 smallest (sigma=0)", a2, mass, dict(k=10, sigma=0.0), True),
    ]


def _cholmod_eigsh(a, m, k, sigma, **kw):
    shifted = a - sigma * (sp.eye(a.shape[0], format="csc") if m is None else m)
    factor = cholmod.cho_factor(shifted.tocsc(), lower=True)
    op = spla.LinearOperator(a.shape, matvec=factor.solve, dtype=np.float64)
    return spla.eigsh(a, k=k, M=m, sigma=sigma, OPinv=op, **kw)


def _timed(fn, budget_s: float = 6.0, max_runs: int = 5):
    out = fn()  # warm-up (and the result)
    times = []
    t_end = time.perf_counter() + budget_s
    while len(times) < max_runs and (not times or time.perf_counter() < t_end):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return out, float(np.median(times)) * 1e3


def _rel_residual(a, m, w, v) -> float:
    mv = v if m is None else m @ v
    return float((np.linalg.norm(a @ v - mv * w, axis=0) / (np.abs(w) * np.linalg.norm(mv, axis=0))).max())


def _fmt(ms: float | None) -> str:
    if ms is None:
        return "-"
    return f"{ms / 1e3:.2f} s" if ms >= 1000 else f"{ms:.1f} ms"


def run(quick: bool = False):
    print(f"pEigen {peigen.build_config()['version']}, SciPy {scipy.__version__}, "
          f"{platform.machine()} {platform.system()}; CHOLMOD {'yes' if cholmod else 'not installed'}")
    rows = []
    for label, a, m, kw, cholmod_ok in problems(quick):
        (ws, _), t_scipy = _timed(lambda: spla.eigsh(a, M=m, **kw))
        t_chol = None
        if cholmod is not None and cholmod_ok:
            k = kw["k"]
            rest = {key: val for key, val in kw.items() if key not in ("k", "sigma")}
            _, t_chol = _timed(lambda: _cholmod_eigsh(a, m, k, kw["sigma"], **rest))
        (wp, vp), t_peigen = _timed(lambda: sparse.eigsh(a, M=m, **kw))
        diff = float(np.max(np.abs(np.sort(ws) - wp) / np.abs(wp)))
        best_ref = min(t for t in (t_scipy, t_chol) if t is not None)
        rows.append([label, f"n={a.shape[0]:,}", _fmt(t_scipy), _fmt(t_chol), _fmt(t_peigen),
                     f"{t_scipy / t_peigen:.1f}x", f"{best_ref / t_peigen:.1f}x", f"{diff:.0e}",
                     f"{_rel_residual(a, m, wp, vp):.0e}"])
    print(tabulate(rows, headers=["problem", "size", "scipy", "scipy+cholmod", "peigen", "vs scipy",
                                  "vs best", "max |dw|/|w|", "peigen resid"], tablefmt=TABLEFMT))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="smaller problems")
    run(parser.parse_args().quick)
