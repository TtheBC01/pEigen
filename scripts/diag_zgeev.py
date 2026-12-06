"""Temporary CI diagnostic: zgeev_ residuals straight from a LAPACK library, without pEigen.

usage: diag_zgeev.py LAPACK_LIB [BLAS_LIB_TO_PRELOAD]
"""

import ctypes
import sys

import numpy as np

if len(sys.argv) > 2:
    ctypes.CDLL(sys.argv[2], mode=ctypes.RTLD_GLOBAL)
lib = ctypes.CDLL(sys.argv[1])
P = lambda x: x.ctypes.data_as(ctypes.c_void_p)  # noqa: E731
ref = ctypes.byref


def zgeev(a):
    n_ = a.shape[0]
    n = ctypes.c_int(n_)
    one = ctypes.c_int(1)
    info = ctypes.c_int(0)
    m = np.asfortranarray(a.copy())
    w = np.zeros(n_, complex)
    vr = np.zeros((n_, n_), complex, order="F")
    vl = np.zeros(1, complex)
    rwork = np.zeros(2 * n_)

    def call(work, lw):
        lib.zgeev_(b"N", b"V", ref(n), P(m), ref(n), P(w), P(vl), ref(one), P(vr), ref(n), P(work), ref(lw),
                   P(rwork), ref(info), ctypes.c_size_t(1), ctypes.c_size_t(1))

    q = np.zeros(1, complex)
    lw = ctypes.c_int(-1)
    call(q, lw)
    lw = ctypes.c_int(int(q[0].real))
    call(np.zeros(lw.value, complex), lw)
    bad_cols = np.flatnonzero(np.abs(a @ vr - vr * w).max(axis=0) > 1e-8)
    return info.value, lw.value, bad_cols


out = []
for n in [70, 76, 79, 80, 81, 90, 100, 150]:
    rng = np.random.default_rng(n)
    a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    info, lwork, bad = zgeev(a)
    out.append(f"n={n}: info={info} lwork={lwork} wrong columns={bad.tolist()}")
print(sys.argv[1:], *out, sep="\n  ")
