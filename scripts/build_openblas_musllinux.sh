#!/bin/sh
# Builds a single-threaded OpenBLAS (BLAS + LAPACK) for the musllinux wheels; cibuildwheel runs it
# as before-all in the Alpine container, and auditwheel bundles the library into each wheel.
#
# Alpine packages only a multithreaded OpenBLAS, whose LU factorization (getrf_parallel) needs more
# than the 128 KiB of stack a thread gets on musl (Python before 3.15 keeps that size for its
# threads), so linalg.inv and expm crashed when called from a Python thread. The manylinux wheels
# bundle AlmaLinux's single-threaded OpenBLAS; this builds the same kind. USE_LOCKING makes it safe
# to call from several threads at once. 0.3.31, as on Windows.
set -eu

VERSION=0.3.31
SHA256=6dd2a63ac9d32643b7cc636eab57bf4e57d0ed1fff926dfbc5d3d97f2d2be3a6

apk add --no-cache curl gfortran make perl

cd /tmp
curl -fsSL -o OpenBLAS.tar.gz \
  "https://github.com/OpenMathLib/OpenBLAS/releases/download/v$VERSION/OpenBLAS-$VERSION.tar.gz"
echo "$SHA256  OpenBLAS.tar.gz" | sha256sum -c -
tar xzf OpenBLAS.tar.gz
cd "OpenBLAS-$VERSION"

# DYNAMIC_ARCH picks kernels for the CPU at run time; TARGET is the oldest CPU it supports.
case "$(uname -m)" in
  x86_64) target=PRESCOTT ;;
  aarch64) target=ARMV8 ;;
  *) echo "unsupported architecture $(uname -m)" >&2; exit 1 ;;
esac
set -- USE_THREAD=0 USE_LOCKING=1 DYNAMIC_ARCH=1 TARGET="$target" NO_STATIC=1 NO_LAPACKE=1

make -j"$(nproc)" "$@" libs netlib shared
make "$@" PREFIX=/usr/local install
