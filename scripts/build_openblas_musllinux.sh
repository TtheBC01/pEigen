#!/bin/sh
# Builds a single-threaded OpenBLAS (BLAS + LAPACK) for the musllinux wheels; cibuildwheel runs it
# as before-all in the Alpine container, and auditwheel bundles the library into each wheel.
#
# Alpine packages only a multithreaded OpenBLAS, whose LU factorization (getrf_parallel) needs more
# than the 128 KiB of stack a thread gets on musl (Python before 3.15 keeps that size for its
# threads), so linalg.inv and expm crashed when called from a Python thread. The manylinux wheels
# bundle AlmaLinux's single-threaded OpenBLAS; this builds the same kind. USE_LOCKING makes it safe
# to call from several threads at once. 0.3.32 or later: 0.3.31's single-threaded build fails
# (an undefined threading symbol on x86_64, an undeclared gotoblas_corename on aarch64).
set -eu

VERSION=0.3.34
SHA256=cd7e129868320cc2d033afa920e31202dfe0b8066a5b66661900ccc0f197dfed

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

# One goal at a time: given together, make -j may link the shared library before netlib is built.
for goal in libs netlib shared; do
  make -j"$(nproc)" "$@" "$goal"
done
make "$@" PREFIX=/usr/local install
