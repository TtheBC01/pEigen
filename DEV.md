# Developing pEigen

## Prerequisites

- Python 3.10+
- CMake 3.18+
- A C++17 compiler
- BLAS/LAPACK (optional but recommended): Accelerate is used automatically on macOS. On Linux,
  install OpenBLAS (e.g. `sudo apt-get install libopenblas-dev`) and build with
  `CMAKE_ARGS="-DBLA_VENDOR=OpenBLAS"`; without it the build falls back to Eigen-only kernels.
  On Arm, Ubuntu 24.04's OpenBLAS 0.3.26 uses its generic SVE kernels on CPUs it does not
  recognize (Neoverse V2: AWS Graviton4, NVIDIA Grace, Google Axion), and their complex dot
  products are wrong, which makes complex Hermitian eigenvalues (and possibly other complex LAPACK
  results) wrong. Check with
  `python -c "import ctypes; l = ctypes.CDLL('libopenblas.so.0'); l.openblas_get_corename.restype = ctypes.c_char_p; print(l.openblas_get_corename())"`;
  if it prints `armv8sve`, set `OPENBLAS_CORETYPE=NEOVERSEN1` or use a newer OpenBLAS. CI does this.
  Ubuntu 26.04's OpenBLAS 0.3.32 returns a wrong eigenvector (the last one) from complex `eig`
  (`zgeev`) for matrices of size 76 to at least 100, whichever kernels it uses; 70 and 150 are
  right. The fault is in its LAPACK: reference LAPACK 3.12.1 on the same OpenBLAS BLAS is right,
  as are OpenBLAS 0.3.15 (bundled in the Linux wheels), 0.3.26 (Ubuntu 24.04) and 0.3.31
  (`scipy-openblas32` on Windows). CI's Ubuntu jobs run on 24.04 for this reason.
  On Windows (MSVC), the build links the `scipy-openblas32` package, a
  Windows-only build requirement that pip installs, and installs its DLL next to the extension.
  Its symbols carry a `scipy_` prefix, so CMake generates a header that maps each BLAS/LAPACK
  name to the prefixed one. To test that mapping on Linux or macOS, `pip install scipy-openblas32`
  and build with `--no-build-isolation` and `-DPEIGEN_USE_SCIPY_OPENBLAS=ON`; to run that build,
  set `LD_LIBRARY_PATH` (Linux) or `DYLD_LIBRARY_PATH` (macOS) to `scipy_openblas32.get_lib_dir()`.
  Set `PEIGEN_REQUIRE_LAPACK=1` when running tests to fail if LAPACK was not linked.
- Git submodules initialized (Eigen headers)

## Setup

```bash
git clone https://github.com/<you>/pEigen.git
cd pEigen
git submodule update --init --recursive
python -m pip install --upgrade pip
python -m pip install -e .[test]
```

## Running tests

```bash
pytest --cov=peigen --cov-report=term-missing -m "not benchmark"
```

Run full suite including slow tests:

```bash
pytest
```

Run every test on several threads at once, as CI does on free-threaded Python (3.14t, 3.15t). It
also works on a regular build, since the extension releases the GIL while it computes:

```bash
python -m pip install pytest-run-parallel
pytest -m "not benchmark" --parallel-threads=4
```

`tests/test_threading.py` covers the routines and the shared factorization objects (one
`SparseCholesky` solved from several threads while another refactorizes it, for example).
Anything a call keeps between calls must be immutable after construction or behind a lock.

## Type checking

The package ships type annotations (`py.typed`); `python/peigen/_core.pyi` describes the compiled
extension. mypy (strict, except `warn_return_any`, since many of the extension's results are `Any`)
and pyright check the package from source, with no build needed, along with
`tests/typing/check_api.py`, which pins the inferred types of the public API with `assert_type`.
Their settings are in `pyproject.toml`:

```bash
python -m pip install numpy==2.5.0 scipy==1.18.0 mypy==2.4.1 pyright==1.1.414  # as in CI
mypy
pyright
```

After changing the bindings, regenerate `_core.pyi` as its docstring describes;
`tests/test_typing.py` fails when its names no longer match the extension's, or when a `Literal`
option list no longer matches the values the extension accepts.

## Benchmarks (optional)

Install optional dependencies:

```bash
python -m pip install -e .[benchmark,sparse]
```

Run benchmark scripts:

```bash
python benchmarks/bench_dense.py             # --factorizations: only cholesky/lu/det/inv/lstsq/pinv/eig
python benchmarks/bench_sparse.py
python benchmarks/bench_cholesky.py          # add --quick for a short run
python benchmarks/bench_eigsh.py             # add --quick for a short run
# or
scripts/bench_report.sh
```

`bench_cholesky.py` also compares against CHOLMOD when scikit-sparse is installed. It needs SuiteSparse and builds from source on most platforms:

```bash
brew install suite-sparse          # or your platform's SuiteSparse package
SUITESPARSE_INCLUDE_DIR=/opt/homebrew/include/suitesparse \
SUITESPARSE_LIBRARY_DIR=/opt/homebrew/lib \
python -m pip install scikit-sparse
```

CHOLMOD uses OpenMP and a multithreaded BLAS; for a single-core comparison, run with `OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1`.

## Build wheel locally

```bash
python -m pip install build
python -m build
```

## CI/CD

- PR and `main` branch testing is in `.github/workflows/ci.yml`, with a type-check job (mypy, pyright).
- Tagged releases (`v*`) trigger `.github/workflows/release.yml`:
  - builds wheels (CPython 3.10-3.15 and free-threaded 3.14t, 3.15t; Linux x86_64/aarch64 for glibc
    and, except free-threaded, musl; macOS arm64/x86_64; Windows x86_64)
  - builds sdist
  - publishes to PyPI as `peigentux` (Trusted Publishing; see `RELEASING.md`)
  - creates GitHub release

## OpenMP

OpenMP is best-effort and optional. Release wheels default to `PEIGEN_USE_OPENMP=OFF` for portability.

For local experiments:

```bash
CMAKE_ARGS="-DPEIGEN_USE_OPENMP=ON" python -m pip install -e .
```

## Website

`website/` is the static site for [peigentux.com](https://peigentux.com): plain HTML, CSS and
JavaScript with no build step. Edit the files directly and preview them with any static server:

```bash
python -m http.server 8765 --directory website
```

- Each page repeats the shared header and footer, so a nav change touches every `*.html` file.
- Python code blocks marked `data-example` are executed by `tests/test_website_examples.py`, so
  keep them self-contained and runnable. The "Output" shown under each example is static text.
- Benchmark figures come from the scripts in `benchmarks/`. The sparse Cholesky chart reads
  `website/assets/bench-cholesky-data.js`; the dense and sparse tables are static HTML. Refresh
  them (and `lastmod` in `sitemap.xml`) after re-running the benchmarks.
- `.github/workflows/pages.yml` deploys `website/` to GitHub Pages on every push to `main` that
  touches it. One-time setup: Settings → Pages → Source "GitHub Actions", custom domain
  `peigentux.com`, plus DNS records at the domain registrar.
