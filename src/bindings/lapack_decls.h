// Fortran LAPACK prototypes for the routines pEigen calls directly.
//
// Declared here instead of using Eigen's bundled lapack/lapack.h, which is an Eigen-internal
// header: it changes between Eigen versions (master dropped dgesv and added an ILP64 mode whose
// 64-bit integers would silently mismatch the LP64 Accelerate/OpenBLAS libraries we link).
//
// Conventions: LP64 (32-bit int), trailing-underscore symbol names, and the hidden
// character-length arguments that gfortran-compiled LAPACK (e.g. OpenBLAS's reference LAPACK)
// expects after the explicit arguments. Libraries that do not use them (Accelerate) ignore the
// extra trailing arguments, which is ABI-safe on all supported platforms.
#pragma once

#include <complex>
#include <cstddef>

using lapack_int = int;
using fortran_strlen = std::size_t;
// Fortran COMPLEX*16 has the same layout as std::complex<double> (two doubles, real first), and these
// routines take it only by pointer, so the z* prototypes use it directly.
using lapack_complex = std::complex<double>;

extern "C" {

void dgesv_(const lapack_int *n, const lapack_int *nrhs, double *a, const lapack_int *lda, lapack_int *ipiv,
            double *b, const lapack_int *ldb, lapack_int *info);

void dgesdd_(const char *jobz, const lapack_int *m, const lapack_int *n, double *a, const lapack_int *lda,
             double *s, double *u, const lapack_int *ldu, double *vt, const lapack_int *ldvt, double *work,
             const lapack_int *lwork, lapack_int *iwork, lapack_int *info, fortran_strlen jobz_len);

void dsyev_(const char *jobz, const char *uplo, const lapack_int *n, double *a, const lapack_int *lda, double *w,
            double *work, const lapack_int *lwork, lapack_int *info, fortran_strlen jobz_len,
            fortran_strlen uplo_len);

void dsyevd_(const char *jobz, const char *uplo, const lapack_int *n, double *a, const lapack_int *lda, double *w,
             double *work, const lapack_int *lwork, lapack_int *iwork, const lapack_int *liwork, lapack_int *info,
             fortran_strlen jobz_len, fortran_strlen uplo_len);

void dsyevr_(const char *jobz, const char *range, const char *uplo, const lapack_int *n, double *a,
             const lapack_int *lda, const double *vl, const double *vu, const lapack_int *il, const lapack_int *iu,
             const double *abstol, lapack_int *m, double *w, double *z, const lapack_int *ldz, lapack_int *isuppz,
             double *work, const lapack_int *lwork, lapack_int *iwork, const lapack_int *liwork, lapack_int *info,
             fortran_strlen jobz_len, fortran_strlen range_len, fortran_strlen uplo_len);

void dpotrf_(const char *uplo, const lapack_int *n, double *a, const lapack_int *lda, lapack_int *info,
             fortran_strlen uplo_len);

void dgetrf_(const lapack_int *m, const lapack_int *n, double *a, const lapack_int *lda, lapack_int *ipiv,
             lapack_int *info);

void dgetri_(const lapack_int *n, double *a, const lapack_int *lda, const lapack_int *ipiv, double *work,
             const lapack_int *lwork, lapack_int *info);

void dgelsd_(const lapack_int *m, const lapack_int *n, const lapack_int *nrhs, double *a, const lapack_int *lda,
             double *b, const lapack_int *ldb, double *s, const double *rcond, lapack_int *rank, double *work,
             const lapack_int *lwork, lapack_int *iwork, lapack_int *info);

void dgeev_(const char *jobvl, const char *jobvr, const lapack_int *n, double *a, const lapack_int *lda, double *wr,
            double *wi, double *vl, const lapack_int *ldvl, double *vr, const lapack_int *ldvr, double *work,
            const lapack_int *lwork, lapack_int *info, fortran_strlen jobvl_len, fortran_strlen jobvr_len);

// LOGICAL arguments (gees's bwork, trsen's select) are Fortran default integers, the same size as
// lapack_int. gees is always called with sort = 'N' (pEigen reorders with trsen), so its select
// callback and bwork are never referenced and are passed as null.
void dgees_(const char *jobvs, const char *sort, void *select, const lapack_int *n, double *a, const lapack_int *lda,
            lapack_int *sdim, double *wr, double *wi, double *vs, const lapack_int *ldvs, double *work,
            const lapack_int *lwork, lapack_int *bwork, lapack_int *info, fortran_strlen jobvs_len,
            fortran_strlen sort_len);

void dtrsen_(const char *job, const char *compq, const lapack_int *select, const lapack_int *n, double *t,
             const lapack_int *ldt, double *q, const lapack_int *ldq, double *wr, double *wi, lapack_int *m, double *s,
             double *sep, double *work, const lapack_int *lwork, lapack_int *iwork, const lapack_int *liwork,
             lapack_int *info, fortran_strlen job_len, fortran_strlen compq_len);

void dgehrd_(const lapack_int *n, const lapack_int *ilo, const lapack_int *ihi, double *a, const lapack_int *lda,
             double *tau, double *work, const lapack_int *lwork, lapack_int *info);

void dorghr_(const lapack_int *n, const lapack_int *ilo, const lapack_int *ihi, double *a, const lapack_int *lda,
             const double *tau, double *work, const lapack_int *lwork, lapack_int *info);

void dsygvd_(const lapack_int *itype, const char *jobz, const char *uplo, const lapack_int *n, double *a,
             const lapack_int *lda, double *b, const lapack_int *ldb, double *w, double *work, const lapack_int *lwork,
             lapack_int *iwork, const lapack_int *liwork, lapack_int *info, fortran_strlen jobz_len,
             fortran_strlen uplo_len);

// Complex (z*) counterparts. Complex routines take an extra real workspace (rwork); the Hermitian
// eigensolvers are named he* where the real ones are sy*.
//
// On macOS, Accelerate's classic complex LAPACK and BLAS are 1.5-4x slower than its newer LAPACK
// ($NEWLAPACK symbols, macOS 13.3+, which NumPy uses), unlike the real routines (see below). So each
// z* routine is also declared as <name>_newlapack, weakly linked so the wheel still loads on older
// macOS, and PEIGEN_ZLAPACK(name) calls the new symbol when the running system has it.
#if defined(__APPLE__) && defined(PEIGEN_ACCELERATE_LAPACK)
#define PEIGEN_DECLARE_ZLAPACK(name, params) \
  void name##_ params;                       \
  void name##_newlapack params __asm("_" #name "$NEWLAPACK") __attribute__((weak_import));
#define PEIGEN_ZLAPACK(name) (&name##_newlapack != nullptr ? &name##_newlapack : &name##_)
#else
#define PEIGEN_DECLARE_ZLAPACK(name, params) void name##_ params;
#define PEIGEN_ZLAPACK(name) (&name##_)
#endif

PEIGEN_DECLARE_ZLAPACK(zgesv, (const lapack_int *n, const lapack_int *nrhs, lapack_complex *a, const lapack_int *lda,
                               lapack_int *ipiv, lapack_complex *b, const lapack_int *ldb, lapack_int *info))

PEIGEN_DECLARE_ZLAPACK(zgesdd, (const char *jobz, const lapack_int *m, const lapack_int *n, lapack_complex *a,
                                const lapack_int *lda, double *s, lapack_complex *u, const lapack_int *ldu,
                                lapack_complex *vt, const lapack_int *ldvt, lapack_complex *work,
                                const lapack_int *lwork, double *rwork, lapack_int *iwork, lapack_int *info,
                                fortran_strlen jobz_len))

PEIGEN_DECLARE_ZLAPACK(zheev, (const char *jobz, const char *uplo, const lapack_int *n, lapack_complex *a,
                               const lapack_int *lda, double *w, lapack_complex *work, const lapack_int *lwork,
                               double *rwork, lapack_int *info, fortran_strlen jobz_len, fortran_strlen uplo_len))

PEIGEN_DECLARE_ZLAPACK(zheevd, (const char *jobz, const char *uplo, const lapack_int *n, lapack_complex *a,
                                const lapack_int *lda, double *w, lapack_complex *work, const lapack_int *lwork,
                                double *rwork, const lapack_int *lrwork, lapack_int *iwork, const lapack_int *liwork,
                                lapack_int *info, fortran_strlen jobz_len, fortran_strlen uplo_len))

PEIGEN_DECLARE_ZLAPACK(zheevr, (const char *jobz, const char *range, const char *uplo, const lapack_int *n,
                                lapack_complex *a, const lapack_int *lda, const double *vl, const double *vu,
                                const lapack_int *il, const lapack_int *iu, const double *abstol, lapack_int *m,
                                double *w, lapack_complex *z, const lapack_int *ldz, lapack_int *isuppz,
                                lapack_complex *work, const lapack_int *lwork, double *rwork,
                                const lapack_int *lrwork, lapack_int *iwork, const lapack_int *liwork,
                                lapack_int *info, fortran_strlen jobz_len, fortran_strlen range_len,
                                fortran_strlen uplo_len))

PEIGEN_DECLARE_ZLAPACK(zpotrf, (const char *uplo, const lapack_int *n, lapack_complex *a, const lapack_int *lda,
                                lapack_int *info, fortran_strlen uplo_len))

PEIGEN_DECLARE_ZLAPACK(zgetrf, (const lapack_int *m, const lapack_int *n, lapack_complex *a, const lapack_int *lda,
                                lapack_int *ipiv, lapack_int *info))

PEIGEN_DECLARE_ZLAPACK(zgetri, (const lapack_int *n, lapack_complex *a, const lapack_int *lda,
                                const lapack_int *ipiv, lapack_complex *work, const lapack_int *lwork,
                                lapack_int *info))

PEIGEN_DECLARE_ZLAPACK(zgelsd, (const lapack_int *m, const lapack_int *n, const lapack_int *nrhs, lapack_complex *a,
                                const lapack_int *lda, lapack_complex *b, const lapack_int *ldb, double *s,
                                const double *rcond, lapack_int *rank, lapack_complex *work, const lapack_int *lwork,
                                double *rwork, lapack_int *iwork, lapack_int *info))

PEIGEN_DECLARE_ZLAPACK(zgeev, (const char *jobvl, const char *jobvr, const lapack_int *n, lapack_complex *a,
                               const lapack_int *lda, lapack_complex *w, lapack_complex *vl, const lapack_int *ldvl,
                               lapack_complex *vr, const lapack_int *ldvr, lapack_complex *work,
                               const lapack_int *lwork, double *rwork, lapack_int *info, fortran_strlen jobvl_len,
                               fortran_strlen jobvr_len))

PEIGEN_DECLARE_ZLAPACK(zgeqrf, (const lapack_int *m, const lapack_int *n, lapack_complex *a, const lapack_int *lda,
                                lapack_complex *tau, lapack_complex *work, const lapack_int *lwork, lapack_int *info))

PEIGEN_DECLARE_ZLAPACK(zungqr, (const lapack_int *m, const lapack_int *n, const lapack_int *k, lapack_complex *a,
                                const lapack_int *lda, const lapack_complex *tau, lapack_complex *work,
                                const lapack_int *lwork, lapack_int *info))

PEIGEN_DECLARE_ZLAPACK(zgees, (const char *jobvs, const char *sort, void *select, const lapack_int *n,
                               lapack_complex *a, const lapack_int *lda, lapack_int *sdim, lapack_complex *w,
                               lapack_complex *vs, const lapack_int *ldvs, lapack_complex *work,
                               const lapack_int *lwork, double *rwork, lapack_int *bwork, lapack_int *info,
                               fortran_strlen jobvs_len, fortran_strlen sort_len))

PEIGEN_DECLARE_ZLAPACK(ztrsen, (const char *job, const char *compq, const lapack_int *select, const lapack_int *n,
                                lapack_complex *t, const lapack_int *ldt, lapack_complex *q, const lapack_int *ldq,
                                lapack_complex *w, lapack_int *m, double *s, double *sep, lapack_complex *work,
                                const lapack_int *lwork, lapack_int *info, fortran_strlen job_len,
                                fortran_strlen compq_len))

PEIGEN_DECLARE_ZLAPACK(zgehrd, (const lapack_int *n, const lapack_int *ilo, const lapack_int *ihi, lapack_complex *a,
                                const lapack_int *lda, lapack_complex *tau, lapack_complex *work,
                                const lapack_int *lwork, lapack_int *info))

PEIGEN_DECLARE_ZLAPACK(zunghr, (const lapack_int *n, const lapack_int *ilo, const lapack_int *ihi, lapack_complex *a,
                                const lapack_int *lda, const lapack_complex *tau, lapack_complex *work,
                                const lapack_int *lwork, lapack_int *info))

PEIGEN_DECLARE_ZLAPACK(zhegvd, (const lapack_int *itype, const char *jobz, const char *uplo, const lapack_int *n,
                                lapack_complex *a, const lapack_int *lda, lapack_complex *b, const lapack_int *ldb,
                                double *w, lapack_complex *work, const lapack_int *lwork, double *rwork,
                                const lapack_int *lrwork, lapack_int *iwork, const lapack_int *liwork,
                                lapack_int *info, fortran_strlen jobz_len, fortran_strlen uplo_len))

#if defined(__APPLE__) && defined(PEIGEN_ACCELERATE_LAPACK)
// Only the new symbol: Eigen's BLAS bindings (EIGEN_USE_BLAS) already declare the classic zgemm_
// with their own prototype. Used for complex matmul when present.
void zgemm_newlapack(const char *transa, const char *transb, const lapack_int *m, const lapack_int *n,
                     const lapack_int *k, const lapack_complex *alpha, const lapack_complex *a, const lapack_int *lda,
                     const lapack_complex *b, const lapack_int *ldb, const lapack_complex *beta, lapack_complex *c,
                     const lapack_int *ldc, fortran_strlen transa_len, fortran_strlen transb_len)
    __asm("_zgemm$NEWLAPACK") __attribute__((weak_import));
#endif

}  // extern "C"

#if defined(__APPLE__) && defined(PEIGEN_ACCELERATE_LAPACK)
// Accelerate also ships a newer LAPACK (3.9+, macOS 13.3+) under $NEWLAPACK symbol names; NumPy
// uses it. For the routines pEigen calls it is no faster, or slower (dgetri, dgesv), except dgelsd,
// which is about 20% faster. Weakly linked, so the wheel still loads on older macOS, where the
// address is null and pEigen falls back to the classic routine.
extern "C" void dgelsd_newlapack(const lapack_int *m, const lapack_int *n, const lapack_int *nrhs, double *a,
                                 const lapack_int *lda, double *b, const lapack_int *ldb, double *s,
                                 const double *rcond, lapack_int *rank, double *work, const lapack_int *lwork,
                                 lapack_int *iwork, lapack_int *info) __asm("_dgelsd$NEWLAPACK")
    __attribute__((weak_import));
// dgees is about 20% faster in the new LAPACK at n >= 200 (and the same at n = 50).
extern "C" void dgees_newlapack(const char *jobvs, const char *sort, void *select, const lapack_int *n, double *a,
                                const lapack_int *lda, lapack_int *sdim, double *wr, double *wi, double *vs,
                                const lapack_int *ldvs, double *work, const lapack_int *lwork, lapack_int *bwork,
                                lapack_int *info, fortran_strlen jobvs_len, fortran_strlen sort_len)
    __asm("_dgees$NEWLAPACK") __attribute__((weak_import));
// The classic dgeev_ is not thread safe: run from several threads at once, it returns wrong
// eigenvectors (for complex conjugate pairs) without reporting an error. The new one is, and is
// within about 30% of its speed (slower at n = 100, faster at n = 800).
extern "C" void dgeev_newlapack(const char *jobvl, const char *jobvr, const lapack_int *n, double *a,
                                const lapack_int *lda, double *wr, double *wi, double *vl, const lapack_int *ldvl,
                                double *vr, const lapack_int *ldvr, double *work, const lapack_int *lwork,
                                lapack_int *info, fortran_strlen jobvl_len, fortran_strlen jobvr_len)
    __asm("_dgeev$NEWLAPACK") __attribute__((weak_import));
#endif
