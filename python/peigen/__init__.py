"""pEigen: Eigen-backed routines for NumPy and SciPy."""

from __future__ import annotations

from typing import TypedDict, cast

from . import _core, decomp, linalg, sparse


class BuildConfig(TypedDict):
    """The result of :func:`build_config`."""

    version: str
    eigen_version: str
    build_type: str
    blas_enabled: bool
    blas_backend: str
    lapack_enabled: bool
    lapack_backend: str
    openmp_enabled: bool
    vectorization_enabled: bool
    eigen_mpl2_only: bool


#: The installed pEigen version (PEP 440), compiled into the extension at build time.
__version__: str = _core.build_config()["version"]

def build_config() -> BuildConfig:
    """Return compile-time build configuration for this extension."""
    return cast(BuildConfig, dict(_core.build_config()))


def show_build_config() -> None:
    """Print a human-readable runtime build configuration report."""
    cfg = build_config()
    print("pEigen build configuration")
    print("--------------------------")
    print(f"version:               {cfg['version']}")
    print(f"eigen_version:         {cfg['eigen_version']}")
    print(f"build_type:            {cfg['build_type']}")
    print(f"blas_enabled:          {cfg['blas_enabled']}")
    print(f"blas_backend:          {cfg['blas_backend']}")
    print(f"lapack_enabled:        {cfg['lapack_enabled']}")
    print(f"lapack_backend:        {cfg['lapack_backend']}")
    print(f"openmp_enabled:        {cfg['openmp_enabled']}")
    print(f"vectorization_enabled: {cfg['vectorization_enabled']}")
    print(f"eigen_mpl2_only:       {cfg['eigen_mpl2_only']}")


__all__ = ["linalg", "sparse", "decomp", "build_config", "show_build_config"]
