"""Optional dense benchmarks comparing pEigen and NumPy."""

from __future__ import annotations

import sys
import time

import numpy as np

from peigen import build_config, linalg

from _table import compare_row, print_compare_section


def _timed(fn, *args, warmup: int = 3, runs: int = 10):
    for _ in range(warmup):
        fn(*args)

    durations = []
    for _ in range(runs):
        t0 = time.perf_counter()
        fn(*args)
        durations.append((time.perf_counter() - t0) * 1000.0)

    durations.sort()
    p50 = durations[len(durations) // 2]
    p90 = durations[int(len(durations) * 0.9) - 1]
    return p50, p90


def _svd_methods():
    cfg = build_config()
    methods = ["bdcsvd"]
    if cfg.get("lapack_enabled"):
        methods.extend(["lapack", "auto"])
    return methods


def _eigh_methods():
    cfg = build_config()
    methods = ["eigen"]
    if cfg.get("lapack_enabled"):
        methods.extend(["lapack", "auto"])
    return methods


def _lapack_eigen_methods():
    cfg = build_config()
    methods = ["eigen"]
    if cfg.get("lapack_enabled"):
        methods.extend(["lapack", "auto"])
    return methods


# (label, a_shape, b_shape) for matmul; b_shape omitted for SVD entries
MATMUL_CASES = [
    ("256x256", (256, 256), (256, 256)),
    ("512x512", (512, 512), (512, 512)),
    ("1024x1024", (1024, 1024), (1024, 1024)),
    ("1024x256@256x128", (1024, 256), (256, 128)),
    ("512x128@128x64", (512, 128), (128, 64)),
    ("256x1024@1024x512", (256, 1024), (1024, 512)),
]

SVD_CASES = [
    ("256x256", (256, 256)),
    ("512x512", (512, 512)),
    ("1024x1024", (1024, 1024)),
    ("1024x256", (1024, 256)),
    ("512x128", (512, 128)),
    ("256x1024", (256, 1024)),
]

QR_CASES = [
    ("256x256", (256, 256)),
    ("512x512", (512, 512)),
    ("1024x1024", (1024, 1024)),
    ("2048x2048", (2048, 2048)),
    ("2048x1024", (2048, 1024)),
    ("1024x256", (1024, 256)),
    ("512x128", (512, 128)),
]

EIGH_CASES = [
    ("256x256", (256, 256)),
    ("512x512", (512, 512)),
    ("1024x1024", (1024, 1024)),
]

SOLVE_CASES = [
    ("256x256", (256, 256), (256, 1)),
    ("512x512", (512, 512), (512, 1)),
    ("1024x1024", (1024, 1024), (1024, 1)),
    ("2048x2048", (2048, 2048), (2048, 1)),
    ("256x256@4rhs", (256, 256), (256, 4)),
    ("512x512@4rhs", (512, 512), (512, 4)),
    ("1024x1024@4rhs", (1024, 1024), (1024, 4)),
    ("2048x2048@4rhs", (2048, 2048), (2048, 4)),
]

NORM_CASES = [
    ("256x256", (256, 256)),
    ("512x512", (512, 512)),
    ("1024x1024", (1024, 1024)),
    ("1024x256", (1024, 256)),
    ("512x128", (512, 128)),
    ("256x1024", (256, 1024)),
]


def _symmetric(rng: np.random.Generator, shape: tuple[int, int]) -> np.ndarray:
    a = rng.standard_normal(shape)
    return (a + a.T) / 2.0


def _solvable(rng: np.random.Generator, n: int) -> np.ndarray:
    a = rng.standard_normal((n, n))
    return a + 5.0 * np.eye(n)


def run():
    rng = np.random.default_rng(123)

    matmul_rows: list[list[str]] = []
    for label, a_shape, b_shape in MATMUL_CASES:
        a = rng.standard_normal(a_shape)
        b = rng.standard_normal(b_shape)

        np_p50, _ = _timed(lambda x, y: x @ y, a, b)
        pg_p50, _ = _timed(linalg.matmul, a, b)
        matmul_rows.append(compare_row("matmul", label, np_p50, pg_p50))
    print_compare_section("Matmul (with copy-out)", matmul_rows, ref_label="numpy")

    solve_rows: list[list[str]] = []
    for label, a_shape, b_shape in SOLVE_CASES:
        n = a_shape[0]
        a = _solvable(rng, n)
        b = rng.standard_normal(b_shape)

        np_p50, _ = _timed(lambda x, y: np.linalg.solve(x, y), a, b)
        for method in _lapack_eigen_methods():
            pg_p50, _ = _timed(lambda x, y, m=method: linalg.solve(x, y, method=m), a, b)
            solve_rows.append(compare_row(f"solve[{method}]", label, np_p50, pg_p50))
    print_compare_section("Solve (with copy-out)", solve_rows, ref_label="numpy")

    norm_rows: list[list[str]] = []
    for label, shape in NORM_CASES:
        a = rng.standard_normal(shape)

        np_p50, _ = _timed(lambda x: np.linalg.norm(x), a)
        pg_p50, _ = _timed(linalg.norm, a)
        norm_rows.append(compare_row("norm", label, np_p50, pg_p50))
    print_compare_section("Norm Frobenius (2D default)", norm_rows, ref_label="numpy")

    svd_rows: list[list[str]] = []
    for label, shape in SVD_CASES:
        a = rng.standard_normal(shape)
        np_p50, _ = _timed(lambda x: np.linalg.svd(x, full_matrices=False), a)

        for method in _svd_methods():
            pg_p50, _ = _timed(
                lambda x, m=method: linalg.svd(x, full_matrices=False, method=m),
                a,
            )
            svd_rows.append(compare_row(f"svd[{method}]", label, np_p50, pg_p50))
    print_compare_section("SVD with copy-out (U, s, Vt returned)", svd_rows, ref_label="numpy")

    svd_compute_rows: list[list[str]] = []
    for label, shape in SVD_CASES:
        a = rng.standard_normal(shape)
        np_p50, _ = _timed(lambda x: np.linalg.svd(x, full_matrices=False), a)

        for method in _svd_methods():
            pg_p50, _ = _timed(
                lambda x, m=method: linalg.svd_compute(x, full_matrices=False, method=m),
                a,
            )
            svd_compute_rows.append(compare_row(f"svd_compute[{method}]", label, np_p50, pg_p50))
    print_compare_section(
        "SVD compute-only (minimal return; excludes U/V copy-out)",
        svd_compute_rows,
        ref_label="numpy",
    )

    qr_rows: list[list[str]] = []
    for label, shape in QR_CASES:
        a = rng.standard_normal(shape)
        np_p50, _ = _timed(lambda x: np.linalg.qr(x, mode="reduced"), a)
        pg_p50, _ = _timed(lambda x: linalg.qr(x, mode="reduced"), a)
        qr_rows.append(compare_row("qr", label, np_p50, pg_p50))
    print_compare_section("QR with copy-out (Q, R returned, mode='reduced')", qr_rows, ref_label="numpy")

    eigh_rows: list[list[str]] = []
    for label, shape in EIGH_CASES:
        a = _symmetric(rng, shape)
        np_p50, _ = _timed(lambda x: np.linalg.eigh(x), a)

        for method in _eigh_methods():
            pg_p50, _ = _timed(
                lambda x, m=method: linalg.eigh(x, method=m),
                a,
            )
            eigh_rows.append(compare_row(f"eigh[{method}]", label, np_p50, pg_p50))
    print_compare_section(
        "Eigh with copy-out (eigenvalues and eigenvectors returned)",
        eigh_rows,
        ref_label="numpy",
    )

    eighvals_rows: list[list[str]] = []
    for label, shape in EIGH_CASES:
        a = _symmetric(rng, shape)
        np_p50, _ = _timed(lambda x: np.linalg.eigvalsh(x), a)

        for method in _eigh_methods():
            pg_p50, _ = _timed(
                lambda x, m=method: linalg.eighvals(x, method=m),
                a,
            )
            eighvals_rows.append(compare_row(f"eighvals[{method}]", label, np_p50, pg_p50))
    print_compare_section("Eigh eigenvalues only (no eigenvector copy-out)", eighvals_rows, ref_label="numpy")

    eigh_compute_rows: list[list[str]] = []
    for label, shape in EIGH_CASES:
        a = _symmetric(rng, shape)
        np_p50, _ = _timed(lambda x: np.linalg.eigvalsh(x), a)

        for method in _eigh_methods():
            pg_p50, _ = _timed(
                lambda x, m=method: linalg.eigh_compute(x, method=m),
                a,
            )
            eigh_compute_rows.append(compare_row(f"eigh_compute[{method}]", label, np_p50, pg_p50))
    print_compare_section(
        "Eigh eigenvalues compute-only (minimal return; excludes eigenvector copy-out)",
        eigh_compute_rows,
        ref_label="numpy",
    )


FACTOR_SIZES = (256, 512, 1024, 2048)
EIG_SIZES = (256, 512, 1024)
LSTSQ_CASES = [
    ("1024x256", (1024, 256)),
    ("2048x512", (2048, 512)),
    ("4096x1024", (4096, 1024)),
    ("512x2048", (512, 2048)),
]


def _spd(rng: np.random.Generator, n: int) -> np.ndarray:
    a = rng.standard_normal((n, n))
    return a @ a.T + n * np.eye(n)


def run_factorizations(rng: np.random.Generator | None = None):
    """cholesky, lu, det, slogdet, inv, lstsq, pinv and eig against NumPy (lu: SciPy)."""
    rng = np.random.default_rng(321) if rng is None else rng
    try:
        import scipy.linalg as sla
    except ImportError:  # pragma: no cover
        sla = None

    sections = [
        ("cholesky", "Cholesky factor (numpy.linalg.cholesky)", FACTOR_SIZES, _spd, np.linalg.cholesky,
         lambda x, m: linalg.cholesky(x, method=m)),
        ("det", "Determinant (numpy.linalg.det)", FACTOR_SIZES, _solvable, np.linalg.det,
         lambda x, m: linalg.det(x, method=m)),
        ("slogdet", "Sign and log-determinant (numpy.linalg.slogdet)", FACTOR_SIZES, _solvable, np.linalg.slogdet,
         lambda x, m: linalg.slogdet(x, method=m)),
        ("inv", "Inverse (numpy.linalg.inv)", FACTOR_SIZES, _solvable, np.linalg.inv,
         lambda x, m: linalg.inv(x, method=m)),
        ("eig", "General eigenproblem, values and vectors (numpy.linalg.eig)", EIG_SIZES,
         lambda r, n: r.standard_normal((n, n)), np.linalg.eig, lambda x, m: linalg.eig(x, method=m)),
        ("eigvals", "General eigenproblem, values only (numpy.linalg.eigvals)", EIG_SIZES,
         lambda r, n: r.standard_normal((n, n)), np.linalg.eigvals, lambda x, m: linalg.eigvals(x, method=m)),
    ]
    if sla is not None:
        sections.insert(1, ("lu", "LU with partial pivoting (scipy.linalg.lu)", FACTOR_SIZES, _solvable, sla.lu,
                            lambda x, m: linalg.lu(x, method=m)))
    for op, title, sizes, make, ref, ours in sections:
        rows: list[list[str]] = []
        for n in sizes:
            a = make(rng, n)
            ref_p50, _ = _timed(ref, a, warmup=1, runs=5)
            for method in _lapack_eigen_methods():
                pg_p50, _ = _timed(lambda x, m=method: ours(x, m), a, warmup=1, runs=5)
                rows.append(compare_row(f"{op}[{method}]", f"{n}x{n}", ref_p50, pg_p50))
        print_compare_section(title, rows, ref_label="scipy" if op == "lu" else "numpy")

    rows = []
    for label, shape in LSTSQ_CASES:
        a = rng.standard_normal(shape)
        b = rng.standard_normal(shape[0])
        ref_p50, _ = _timed(lambda x, y: np.linalg.lstsq(x, y), a, b, warmup=1, runs=5)
        for method in _lapack_eigen_methods():
            pg_p50, _ = _timed(lambda x, y, m=method: linalg.lstsq(x, y, method=m), a, b, warmup=1, runs=5)
            rows.append(compare_row(f"lstsq[{method}]", label, ref_p50, pg_p50))
    print_compare_section("Least squares, one right-hand side (numpy.linalg.lstsq)", rows, ref_label="numpy")

    rows = []
    for label, shape in LSTSQ_CASES:
        a = rng.standard_normal(shape)
        ref_p50, _ = _timed(np.linalg.pinv, a, warmup=1, runs=5)
        pg_p50, _ = _timed(linalg.pinv, a, warmup=1, runs=5)
        rows.append(compare_row("pinv", label, ref_p50, pg_p50))
    print_compare_section("Pseudo-inverse (numpy.linalg.pinv)", rows, ref_label="numpy")


MATFUNC_SIZES = [50, 200, 500]


def _nonnormal(rng: np.random.Generator, n: int, kind: str, shift: float = 0.0) -> np.ndarray:
    a = rng.standard_normal((n, n))
    if kind == "complex":
        a = (a + 1j * rng.standard_normal((n, n))) / np.sqrt(2)
    return a / np.sqrt(n) + shift * np.eye(n)


def _definite_pair(rng: np.random.Generator, n: int, kind: str):
    def hpd():
        a = rng.standard_normal((n, n))
        if kind == "complex":
            a = a + 1j * rng.standard_normal((n, n))
        return a @ a.conj().T / n + np.eye(n)

    return hpd(), hpd()


def run_matfuncs(rng: np.random.Generator | None = None):
    """Matrix functions, Schur and Hessenberg forms and eigh(a, b) against SciPy (method="auto").

    sqrtm, logm and fractional_matrix_power get a nonnormal matrix with eigenvalues around 3, so their
    results are real for real input; the others a random one.
    """
    rng = np.random.default_rng(654) if rng is None else rng
    try:
        import scipy.linalg as sla
    except ImportError:  # pragma: no cover
        print("scipy not installed; skipping the matrix function benchmarks")
        return

    sections = [
        ("expm", "Matrix exponential (scipy.linalg.expm)", 0.0, sla.expm, linalg.expm),
        ("sqrtm", "Matrix square root (scipy.linalg.sqrtm)", 3.0, sla.sqrtm, linalg.sqrtm),
        ("logm", "Matrix logarithm (scipy.linalg.logm)", 3.0, sla.logm, linalg.logm),
        ("fmp", "Fractional power, t = 0.3 (scipy.linalg.fractional_matrix_power)", 3.0,
         lambda x: sla.fractional_matrix_power(x, 0.3), lambda x: linalg.fractional_matrix_power(x, 0.3)),
        ("cosm", "Matrix cosine (scipy.linalg.cosm)", 0.0, sla.cosm, linalg.cosm),
        ("schur", "Schur form (scipy.linalg.schur)", 0.0, sla.schur, linalg.schur),
        ("hessenberg", "Hessenberg form with q (scipy.linalg.hessenberg)", 0.0,
         lambda x: sla.hessenberg(x, calc_q=True), lambda x: linalg.hessenberg(x, calc_q=True)),
    ]
    for op, title, shift, ref, ours in sections:
        rows: list[list[str]] = []
        for kind in ("real", "complex"):
            for n in MATFUNC_SIZES:
                a = _nonnormal(rng, n, kind, shift)
                ref_p50, _ = _timed(ref, a, warmup=1, runs=5)
                pg_p50, _ = _timed(ours, a, warmup=1, runs=5)
                rows.append(compare_row(f"{op}[{kind}]", f"{n}x{n}", ref_p50, pg_p50))
        print_compare_section(title, rows, ref_label="scipy")

    rows = []
    for kind in ("real", "complex"):
        for n in MATFUNC_SIZES:
            a, b = _definite_pair(rng, n, kind)
            ref_p50, _ = _timed(sla.eigh, a, b, warmup=1, runs=5)
            pg_p50, _ = _timed(linalg.eigh, a, b, warmup=1, runs=5)
            rows.append(compare_row(f"eigh(a, b)[{kind}]", f"{n}x{n}", ref_p50, pg_p50))
    print_compare_section("Generalized symmetric eigenproblem (scipy.linalg.eigh(a, b))", rows, ref_label="scipy")


if __name__ == "__main__":
    # `python bench_dense.py --factorizations` runs only the cholesky/lu/det/inv/lstsq/pinv/eig sections,
    # `--matfuncs` only the matrix function, Schur, Hessenberg and eigh(a, b) ones.
    if "--factorizations" in sys.argv[1:]:
        run_factorizations()
    elif "--matfuncs" in sys.argv[1:]:
        run_matfuncs()
    else:
        run()
        run_factorizations()
        run_matfuncs()
