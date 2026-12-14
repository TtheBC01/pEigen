// Dense linear algebra: peigen.linalg and the dense decomp classes.
//
// Every routine is a template on the scalar type T, instantiated for double and
// std::complex<double>, and both are registered under the same name: pybind11 picks the one whose
// dtype matches the array (the Python layer passes float64 or complex128). LAPACK calls go through
// the lapack_* overloads below, which map to the d* or z* routine.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/complex.h>

#include <Eigen/Dense>

#include "common.h"
#include "dense_common.h"

namespace {

// ---------------------------------------------------------------------------------------------
// Method resolution
// ---------------------------------------------------------------------------------------------

std::string resolve_svd_method(const std::string &method) {
  if (method == "auto") {
#if defined(PEIGEN_LAPACK_ENABLED)
    return "lapack";
#else
    return "bdcsvd";
#endif
  }
  if (method == "bdcsvd" || method == "lapack") {
#if !defined(PEIGEN_LAPACK_ENABLED)
    if (method == "lapack") {
      throw py::value_error("LAPACK SVD requested but this build was compiled without LAPACK support");
    }
#endif
    return method;
  }
  throw py::value_error("method must be one of: auto, bdcsvd, lapack");
}

std::string resolve_eigh_method(const std::string &method) {
  if (method == "auto") {
#if defined(PEIGEN_LAPACK_ENABLED)
    return "lapack";
#else
    return "eigen";
#endif
  }
  if (method == "eigen" || method == "lapack") {
#if !defined(PEIGEN_LAPACK_ENABLED)
    if (method == "lapack") {
      throw py::value_error("LAPACK eigh requested but this build was compiled without LAPACK support");
    }
#endif
    return method;
  }
  throw py::value_error("method must be one of: auto, eigen, lapack");
}

// ---------------------------------------------------------------------------------------------
// LAPACK wrappers: one overload per scalar type, same arguments, workspace queries handled here.
// ---------------------------------------------------------------------------------------------

#if defined(PEIGEN_LAPACK_ENABLED)

// gesv: solve A X = B in place (B becomes X). Returns info.
lapack_int lapack_gesv(ColMat<double> &a, ColMat<double> &b) {
  const lapack_int n = static_cast<lapack_int>(a.rows());
  const lapack_int nrhs = static_cast<lapack_int>(b.cols());
  const lapack_int lda = static_cast<lapack_int>(a.outerStride());
  const lapack_int ldb = static_cast<lapack_int>(b.outerStride());
  lapack_int info = 0;
  std::vector<lapack_int> ipiv(static_cast<std::size_t>(n));
  dgesv_(&n, &nrhs, a.data(), &lda, ipiv.data(), b.data(), &ldb, &info);
  return info;
}

lapack_int lapack_gesv(ColMat<cdouble> &a, ColMat<cdouble> &b) {
  const lapack_int n = static_cast<lapack_int>(a.rows());
  const lapack_int nrhs = static_cast<lapack_int>(b.cols());
  const lapack_int lda = static_cast<lapack_int>(a.outerStride());
  const lapack_int ldb = static_cast<lapack_int>(b.outerStride());
  lapack_int info = 0;
  std::vector<lapack_int> ipiv(static_cast<std::size_t>(n));
  PEIGEN_ZLAPACK(zgesv)(&n, &nrhs, a.data(), &lda, ipiv.data(), b.data(), &ldb, &info);
  return info;
}

// gesdd: SVD by divide and conquer; a is destroyed. Throws on failure.
void lapack_gesdd(char jobz, ColMat<double> &a, Eigen::VectorXd &s, ColMat<double> &u, ColMat<double> &vt) {
  const lapack_int m = static_cast<lapack_int>(a.rows());
  const lapack_int n = static_cast<lapack_int>(a.cols());
  const lapack_int k = std::min(m, n);
  const lapack_int lda = static_cast<lapack_int>(a.outerStride());
  const lapack_int ldu = static_cast<lapack_int>(u.outerStride());
  const lapack_int ldvt = static_cast<lapack_int>(vt.outerStride());
  lapack_int lwork = -1;
  double work_query = 0.0;
  lapack_int info = 0;
  std::vector<lapack_int> iwork(static_cast<std::size_t>(8) * static_cast<std::size_t>(k));

  dgesdd_(&jobz, &m, &n, a.data(), &lda, s.data(), u.data(), &ldu, vt.data(), &ldvt, &work_query, &lwork,
          iwork.data(), &info, 1);
  if (info != 0) {
    throw std::runtime_error("LAPACK dgesdd workspace query failed with info=" + std::to_string(info));
  }

  lwork = static_cast<lapack_int>(work_query);
  std::vector<double> work(static_cast<std::size_t>(lwork));

  dgesdd_(&jobz, &m, &n, a.data(), &lda, s.data(), u.data(), &ldu, vt.data(), &ldvt, work.data(), &lwork,
          iwork.data(), &info, 1);
  if (info > 0) throw LinAlgFailure("SVD did not converge");
  if (info < 0) {
    throw std::runtime_error("LAPACK dgesdd failed with info=" + std::to_string(info));
  }
}

void lapack_gesdd(char jobz, ColMat<cdouble> &a, Eigen::VectorXd &s, ColMat<cdouble> &u, ColMat<cdouble> &vt) {
  const lapack_int m = static_cast<lapack_int>(a.rows());
  const lapack_int n = static_cast<lapack_int>(a.cols());
  const lapack_int k = std::min(m, n);
  const lapack_int lda = static_cast<lapack_int>(a.outerStride());
  const lapack_int ldu = static_cast<lapack_int>(u.outerStride());
  const lapack_int ldvt = static_cast<lapack_int>(vt.outerStride());
  lapack_int lwork = -1;
  cdouble work_query = 0.0;
  lapack_int info = 0;
  std::vector<lapack_int> iwork(static_cast<std::size_t>(8) * static_cast<std::size_t>(k));
  // zgesdd documents LRWORK but has no query for it (LAPACK >= 3.7 sizes).
  const std::size_t mn = static_cast<std::size_t>(k);
  const std::size_t mx = static_cast<std::size_t>(std::max(m, n));
  const std::size_t lrwork =
      jobz == 'N' ? 7 * mn : mn * std::max<std::size_t>(5 * mn + 7, 2 * mx + 2 * mn + 1);
  std::vector<double> rwork(std::max<std::size_t>(1, lrwork));

  PEIGEN_ZLAPACK(zgesdd)(&jobz, &m, &n, a.data(), &lda, s.data(), u.data(), &ldu, vt.data(), &ldvt, &work_query, &lwork,
          rwork.data(), iwork.data(), &info, 1);
  if (info != 0) {
    throw std::runtime_error("LAPACK zgesdd workspace query failed with info=" + std::to_string(info));
  }

  lwork = lwork_from(work_query);
  std::vector<cdouble> work(static_cast<std::size_t>(lwork));

  PEIGEN_ZLAPACK(zgesdd)(&jobz, &m, &n, a.data(), &lda, s.data(), u.data(), &ldu, vt.data(), &ldvt, work.data(), &lwork,
          rwork.data(), iwork.data(), &info, 1);
  if (info > 0) throw LinAlgFailure("SVD did not converge");
  if (info < 0) {
    throw std::runtime_error("LAPACK zgesdd failed with info=" + std::to_string(info));
  }
}

// syev / heev, eigenvalues only (the fallback when syevr / heevr fails). Throws on failure.
void lapack_heev_values(ColMat<double> &a, bool lower, Eigen::VectorXd &w) {
  const lapack_int n = static_cast<lapack_int>(a.rows());
  const char jobz = 'N';
  const char uplo = lower ? 'L' : 'U';
  const lapack_int lda = static_cast<lapack_int>(a.outerStride());
  lapack_int lwork = -1;
  lapack_int info = 0;
  double work_query = 0.0;

  dsyev_(&jobz, &uplo, &n, a.data(), &lda, w.data(), &work_query, &lwork, &info, 1, 1);
  if (info != 0) {
    throw std::runtime_error("LAPACK dsyev workspace query failed with info=" + std::to_string(info));
  }

  lwork = static_cast<lapack_int>(work_query);
  std::vector<double> work(static_cast<std::size_t>(lwork));

  dsyev_(&jobz, &uplo, &n, a.data(), &lda, w.data(), work.data(), &lwork, &info, 1, 1);
  if (info > 0) throw LinAlgFailure("Eigenvalues did not converge");
  if (info < 0) {
    throw std::runtime_error("LAPACK dsyev failed with info=" + std::to_string(info));
  }
}

void lapack_heev_values(ColMat<cdouble> &a, bool lower, Eigen::VectorXd &w) {
  const lapack_int n = static_cast<lapack_int>(a.rows());
  const char jobz = 'N';
  const char uplo = lower ? 'L' : 'U';
  const lapack_int lda = static_cast<lapack_int>(a.outerStride());
  lapack_int lwork = -1;
  lapack_int info = 0;
  cdouble work_query = 0.0;
  std::vector<double> rwork(static_cast<std::size_t>(std::max<lapack_int>(1, 3 * n - 2)));

  PEIGEN_ZLAPACK(zheev)(&jobz, &uplo, &n, a.data(), &lda, w.data(), &work_query, &lwork, rwork.data(), &info, 1, 1);
  if (info != 0) {
    throw std::runtime_error("LAPACK zheev workspace query failed with info=" + std::to_string(info));
  }

  lwork = lwork_from(work_query);
  std::vector<cdouble> work(static_cast<std::size_t>(lwork));

  PEIGEN_ZLAPACK(zheev)(&jobz, &uplo, &n, a.data(), &lda, w.data(), work.data(), &lwork, rwork.data(), &info, 1, 1);
  if (info > 0) throw LinAlgFailure("Eigenvalues did not converge");
  if (info < 0) {
    throw std::runtime_error("LAPACK zheev failed with info=" + std::to_string(info));
  }
}

// syevr / heevr, eigenvalues only. Returns false on any failure (the caller falls back to *ev).
bool lapack_heevr_values(ColMat<double> &a, bool lower, Eigen::VectorXd &w) {
  const lapack_int n = static_cast<lapack_int>(a.rows());
  const char jobz = 'N';
  const char range = 'A';
  const char uplo = lower ? 'L' : 'U';
  const lapack_int lda = static_cast<lapack_int>(a.outerStride());
  const double vl = 0.0;
  const double vu = 0.0;
  const lapack_int il = 1;
  const lapack_int iu = n;
  const double abstol = 0.0;
  lapack_int m = 0;
  const lapack_int ldz = 1;
  lapack_int lwork = -1;
  lapack_int liwork = -1;
  lapack_int info = 0;
  double work_query = 0.0;
  lapack_int iwork_query = 0;

  dsyevr_(&jobz, &range, &uplo, &n, a.data(), &lda, &vl, &vu, &il, &iu, &abstol, &m, w.data(), nullptr, &ldz,
          nullptr, &work_query, &lwork, &iwork_query, &liwork, &info, 1, 1, 1);
  if (info != 0) {
    return false;
  }

  lwork = static_cast<lapack_int>(work_query);
  liwork = iwork_query;
  std::vector<double> work(static_cast<std::size_t>(lwork));
  std::vector<lapack_int> iwork(static_cast<std::size_t>(liwork));

  dsyevr_(&jobz, &range, &uplo, &n, a.data(), &lda, &vl, &vu, &il, &iu, &abstol, &m, w.data(), nullptr, &ldz,
          nullptr, work.data(), &lwork, iwork.data(), &liwork, &info, 1, 1, 1);
  return info == 0 && m == n;
}

bool lapack_heevr_values(ColMat<cdouble> &a, bool lower, Eigen::VectorXd &w) {
  const lapack_int n = static_cast<lapack_int>(a.rows());
  const char jobz = 'N';
  const char range = 'A';
  const char uplo = lower ? 'L' : 'U';
  const lapack_int lda = static_cast<lapack_int>(a.outerStride());
  const double vl = 0.0;
  const double vu = 0.0;
  const lapack_int il = 1;
  const lapack_int iu = n;
  const double abstol = 0.0;
  lapack_int m = 0;
  const lapack_int ldz = 1;
  lapack_int lwork = -1;
  lapack_int lrwork = -1;
  lapack_int liwork = -1;
  lapack_int info = 0;
  cdouble work_query = 0.0;
  double rwork_query = 0.0;
  lapack_int iwork_query = 0;

  PEIGEN_ZLAPACK(zheevr)(&jobz, &range, &uplo, &n, a.data(), &lda, &vl, &vu, &il, &iu, &abstol, &m, w.data(), nullptr, &ldz,
          nullptr, &work_query, &lwork, &rwork_query, &lrwork, &iwork_query, &liwork, &info, 1, 1, 1);
  if (info != 0) {
    return false;
  }

  lwork = lwork_from(work_query);
  lrwork = lwork_from(rwork_query);
  liwork = std::max<lapack_int>(1, iwork_query);
  std::vector<cdouble> work(static_cast<std::size_t>(lwork));
  std::vector<double> rwork(static_cast<std::size_t>(lrwork));
  std::vector<lapack_int> iwork(static_cast<std::size_t>(liwork));

  PEIGEN_ZLAPACK(zheevr)(&jobz, &range, &uplo, &n, a.data(), &lda, &vl, &vu, &il, &iu, &abstol, &m, w.data(), nullptr, &ldz,
          nullptr, work.data(), &lwork, rwork.data(), &lrwork, iwork.data(), &liwork, &info, 1, 1, 1);
  return info == 0 && m == n;
}

// heevr with eigenvectors (complex only): about 2x faster than zheevd on Accelerate (for real
// matrices dsyevd is the faster one). Destroys a; returns false on any failure (the caller falls
// back to heevd on a copy).
bool lapack_heevr_vectors(ColMat<cdouble> &a, bool lower, Eigen::VectorXd &w, ColMat<cdouble> &z) {
  const lapack_int n = static_cast<lapack_int>(a.rows());
  const char jobz = 'V';
  const char range = 'A';
  const char uplo = lower ? 'L' : 'U';
  const lapack_int lda = static_cast<lapack_int>(a.outerStride());
  const double vl = 0.0;
  const double vu = 0.0;
  const lapack_int il = 1;
  const lapack_int iu = n;
  const double abstol = 0.0;
  lapack_int m = 0;
  z.resize(n, n);
  const lapack_int ldz = static_cast<lapack_int>(z.outerStride());
  std::vector<lapack_int> isuppz(static_cast<std::size_t>(2 * n));
  lapack_int lwork = -1;
  lapack_int lrwork = -1;
  lapack_int liwork = -1;
  lapack_int info = 0;
  cdouble work_query = 0.0;
  double rwork_query = 0.0;
  lapack_int iwork_query = 0;

  PEIGEN_ZLAPACK(zheevr)(&jobz, &range, &uplo, &n, a.data(), &lda, &vl, &vu, &il, &iu, &abstol, &m, w.data(),
                         z.data(), &ldz, isuppz.data(), &work_query, &lwork, &rwork_query, &lrwork, &iwork_query,
                         &liwork, &info, 1, 1, 1);
  if (info != 0) {
    return false;
  }

  lwork = lwork_from(work_query);
  lrwork = lwork_from(rwork_query);
  liwork = std::max<lapack_int>(1, iwork_query);
  std::vector<cdouble> work(static_cast<std::size_t>(lwork));
  std::vector<double> rwork(static_cast<std::size_t>(lrwork));
  std::vector<lapack_int> iwork(static_cast<std::size_t>(liwork));

  PEIGEN_ZLAPACK(zheevr)(&jobz, &range, &uplo, &n, a.data(), &lda, &vl, &vu, &il, &iu, &abstol, &m, w.data(),
                         z.data(), &ldz, isuppz.data(), work.data(), &lwork, rwork.data(), &lrwork, iwork.data(),
                         &liwork, &info, 1, 1, 1);
  return info == 0 && m == n;
}

// syevd / heevd with eigenvectors, which overwrite a. Throws on failure.
void lapack_heevd(ColMat<double> &a, bool lower, Eigen::VectorXd &w) {
  const lapack_int n = static_cast<lapack_int>(a.rows());
  const char jobz = 'V';
  const char uplo = lower ? 'L' : 'U';
  const lapack_int lda = static_cast<lapack_int>(a.outerStride());
  lapack_int lwork = -1;
  lapack_int liwork = -1;
  double work_query = 0.0;
  lapack_int iwork_query = 0;
  lapack_int info = 0;

  dsyevd_(&jobz, &uplo, &n, a.data(), &lda, w.data(), &work_query, &lwork, &iwork_query, &liwork, &info, 1, 1);
  if (info != 0) {
    throw std::runtime_error("LAPACK dsyevd workspace query failed with info=" + std::to_string(info));
  }

  lwork = static_cast<lapack_int>(work_query);
  liwork = iwork_query;
  std::vector<double> work(static_cast<std::size_t>(lwork));
  std::vector<lapack_int> iwork(static_cast<std::size_t>(liwork));

  dsyevd_(&jobz, &uplo, &n, a.data(), &lda, w.data(), work.data(), &lwork, iwork.data(), &liwork, &info, 1, 1);
  if (info > 0) throw LinAlgFailure("Eigenvalues did not converge");
  if (info < 0) {
    throw std::runtime_error("LAPACK dsyevd failed with info=" + std::to_string(info));
  }
}

void lapack_heevd(ColMat<cdouble> &a, bool lower, Eigen::VectorXd &w) {
  const lapack_int n = static_cast<lapack_int>(a.rows());
  const char jobz = 'V';
  const char uplo = lower ? 'L' : 'U';
  const lapack_int lda = static_cast<lapack_int>(a.outerStride());
  lapack_int lwork = -1;
  lapack_int lrwork = -1;
  lapack_int liwork = -1;
  cdouble work_query = 0.0;
  double rwork_query = 0.0;
  lapack_int iwork_query = 0;
  lapack_int info = 0;

  PEIGEN_ZLAPACK(zheevd)(&jobz, &uplo, &n, a.data(), &lda, w.data(), &work_query, &lwork, &rwork_query, &lrwork, &iwork_query,
          &liwork, &info, 1, 1);
  if (info != 0) {
    throw std::runtime_error("LAPACK zheevd workspace query failed with info=" + std::to_string(info));
  }

  lwork = lwork_from(work_query);
  lrwork = lwork_from(rwork_query);
  liwork = std::max<lapack_int>(1, iwork_query);
  std::vector<cdouble> work(static_cast<std::size_t>(lwork));
  std::vector<double> rwork(static_cast<std::size_t>(lrwork));
  std::vector<lapack_int> iwork(static_cast<std::size_t>(liwork));

  PEIGEN_ZLAPACK(zheevd)(&jobz, &uplo, &n, a.data(), &lda, w.data(), work.data(), &lwork, rwork.data(), &lrwork, iwork.data(),
          &liwork, &info, 1, 1);
  if (info > 0) throw LinAlgFailure("Eigenvalues did not converge");
  if (info < 0) {
    throw std::runtime_error("LAPACK zheevd failed with info=" + std::to_string(info));
  }
}

// potrf: Cholesky in place. Returns info.
lapack_int lapack_potrf(char uplo, Eigen::Ref<ColMat<double>> a) {
  const lapack_int n = static_cast<lapack_int>(a.rows());
  const lapack_int lda = static_cast<lapack_int>(a.outerStride());
  lapack_int info = 0;
  dpotrf_(&uplo, &n, a.data(), &lda, &info, 1);
  return info;
}

lapack_int lapack_potrf(char uplo, Eigen::Ref<ColMat<cdouble>> a) {
  const lapack_int n = static_cast<lapack_int>(a.rows());
  const lapack_int lda = static_cast<lapack_int>(a.outerStride());
  lapack_int info = 0;
  PEIGEN_ZLAPACK(zpotrf)(&uplo, &n, a.data(), &lda, &info, 1);
  return info;
}

// getrf: LU with partial pivoting in place; ipiv must hold min(m, n) entries. Returns info.
lapack_int lapack_getrf(Eigen::Ref<ColMat<double>> a, std::vector<lapack_int> &ipiv) {
  const lapack_int m = static_cast<lapack_int>(a.rows());
  const lapack_int n = static_cast<lapack_int>(a.cols());
  const lapack_int lda = static_cast<lapack_int>(a.outerStride());
  lapack_int info = 0;
  dgetrf_(&m, &n, a.data(), &lda, ipiv.data(), &info);
  return info;
}

lapack_int lapack_getrf(Eigen::Ref<ColMat<cdouble>> a, std::vector<lapack_int> &ipiv) {
  const lapack_int m = static_cast<lapack_int>(a.rows());
  const lapack_int n = static_cast<lapack_int>(a.cols());
  const lapack_int lda = static_cast<lapack_int>(a.outerStride());
  lapack_int info = 0;
  PEIGEN_ZLAPACK(zgetrf)(&m, &n, a.data(), &lda, ipiv.data(), &info);
  return info;
}

// getri: inverse from the getrf factors, in place. Returns info.
lapack_int lapack_getri(Eigen::Ref<ColMat<double>> a, const std::vector<lapack_int> &ipiv) {
  const lapack_int n = static_cast<lapack_int>(a.rows());
  const lapack_int lda = static_cast<lapack_int>(a.outerStride());
  lapack_int info = 0;
  lapack_int lwork = -1;
  double query = 0.0;
  dgetri_(&n, a.data(), &lda, ipiv.data(), &query, &lwork, &info);
  lwork = lwork_from(query);
  std::vector<double> work(static_cast<std::size_t>(lwork));
  dgetri_(&n, a.data(), &lda, ipiv.data(), work.data(), &lwork, &info);
  return info;
}

lapack_int lapack_getri(Eigen::Ref<ColMat<cdouble>> a, const std::vector<lapack_int> &ipiv) {
  const lapack_int n = static_cast<lapack_int>(a.rows());
  const lapack_int lda = static_cast<lapack_int>(a.outerStride());
  lapack_int info = 0;
  lapack_int lwork = -1;
  cdouble query = 0.0;
  PEIGEN_ZLAPACK(zgetri)(&n, a.data(), &lda, ipiv.data(), &query, &lwork, &info);
  lwork = lwork_from(query);
  std::vector<cdouble> work(static_cast<std::size_t>(lwork));
  PEIGEN_ZLAPACK(zgetri)(&n, a.data(), &lda, ipiv.data(), work.data(), &lwork, &info);
  return info;
}

// gelsd: minimum-norm least squares by SVD; b is max(m, n) x nrhs and returns x in its top n rows.
// Returns info.
lapack_int lapack_gelsd(ColMat<double> &a, ColMat<double> &b, Eigen::VectorXd &s, double rcond, lapack_int &rank) {
  const lapack_int m = static_cast<lapack_int>(a.rows());
  const lapack_int n = static_cast<lapack_int>(a.cols());
  const lapack_int nrhs = static_cast<lapack_int>(b.cols());
  const lapack_int lda = static_cast<lapack_int>(a.outerStride());
  const lapack_int ldb = static_cast<lapack_int>(b.outerStride());
  lapack_int info = 0;
  auto *gelsd = &dgelsd_;
#if defined(__APPLE__) && defined(PEIGEN_ACCELERATE_LAPACK)
  if (&dgelsd_newlapack != nullptr) gelsd = &dgelsd_newlapack;
#endif
  lapack_int lwork = -1;
  double query = 0.0;
  lapack_int iquery = 0;
  gelsd(&m, &n, &nrhs, a.data(), &lda, b.data(), &ldb, s.data(), &rcond, &rank, &query, &lwork, &iquery, &info);
  if (info == 0) {
    lwork = lwork_from(query);
    std::vector<double> work(static_cast<std::size_t>(lwork));
    std::vector<lapack_int> iwork(static_cast<std::size_t>(std::max<lapack_int>(1, iquery)));
    gelsd(&m, &n, &nrhs, a.data(), &lda, b.data(), &ldb, s.data(), &rcond, &rank, work.data(), &lwork,
          iwork.data(), &info);
  }
  return info;
}

lapack_int lapack_gelsd(ColMat<cdouble> &a, ColMat<cdouble> &b, Eigen::VectorXd &s, double rcond,
                        lapack_int &rank) {
  const lapack_int m = static_cast<lapack_int>(a.rows());
  const lapack_int n = static_cast<lapack_int>(a.cols());
  const lapack_int nrhs = static_cast<lapack_int>(b.cols());
  const lapack_int lda = static_cast<lapack_int>(a.outerStride());
  const lapack_int ldb = static_cast<lapack_int>(b.outerStride());
  lapack_int info = 0;
  lapack_int lwork = -1;
  cdouble query = 0.0;
  double rquery = 0.0;
  lapack_int iquery = 0;
  // The query returns the optimal LWORK and the minimum LRWORK and LIWORK.
  PEIGEN_ZLAPACK(zgelsd)(&m, &n, &nrhs, a.data(), &lda, b.data(), &ldb, s.data(), &rcond, &rank, &query, &lwork, &rquery, &iquery,
          &info);
  if (info == 0) {
    lwork = lwork_from(query);
    std::vector<cdouble> work(static_cast<std::size_t>(lwork));
    std::vector<double> rwork(static_cast<std::size_t>(lwork_from(rquery)));
    std::vector<lapack_int> iwork(static_cast<std::size_t>(std::max<lapack_int>(1, iquery)));
    PEIGEN_ZLAPACK(zgelsd)(&m, &n, &nrhs, a.data(), &lda, b.data(), &ldb, s.data(), &rcond, &rank, work.data(), &lwork,
            rwork.data(), iwork.data(), &info);
  }
  return info;
}

#endif  // PEIGEN_LAPACK_ENABLED

// ---------------------------------------------------------------------------------------------
// matmul, solve, qr, svd, eigh
// ---------------------------------------------------------------------------------------------

template <typename T>
py::array_t<T> core_matmul(const ArrayIn<T> &a, const ArrayIn<T> &b) {
  std::unique_ptr<RowMat<T>> owned_a;
  std::unique_ptr<RowMat<T>> owned_b;
  const Eigen::Ref<const RowMat<T>> lhs = dense_row_ref(a, "a", owned_a);
  const Eigen::Ref<const RowMat<T>> rhs = dense_row_ref(b, "b", owned_b);

  if (lhs.cols() != rhs.rows()) {
    throw py::value_error("matmul dimension mismatch");
  }

  py::array_t<T> out_arr = make_output_array<T>(lhs.rows(), rhs.cols());
  Eigen::Map<RowMat<T>> out(out_arr.mutable_data(), lhs.rows(), rhs.cols());
#if defined(PEIGEN_LAPACK_ENABLED) && defined(__APPLE__) && defined(PEIGEN_ACCELERATE_LAPACK)
  // Eigen's BLAS path calls Accelerate's classic zgemm_, about 1.6x slower than the newer one.
  if constexpr (is_complex_v<T>) {
    if (&zgemm_newlapack != nullptr && lhs.rows() > 0 && rhs.cols() > 0 && lhs.cols() > 0) {
      // Row-major C = A B is column-major C^T = B^T A^T: pass B, A as column-major operands.
      const lapack_int m = static_cast<lapack_int>(rhs.cols());
      const lapack_int n = static_cast<lapack_int>(lhs.rows());
      const lapack_int k = static_cast<lapack_int>(lhs.cols());
      const lapack_int ldb = static_cast<lapack_int>(rhs.outerStride());
      const lapack_int lda = static_cast<lapack_int>(lhs.outerStride());
      const lapack_int ldc = m;
      const cdouble one = 1.0;
      const cdouble zero = 0.0;
      const char no = 'N';
      zgemm_newlapack(&no, &no, &m, &n, &k, &one, rhs.data(), &ldb, lhs.data(), &lda, &zero, out.data(), &ldc, 1, 1);
      return out_arr;
    }
  }
#endif
  out.noalias() = lhs * rhs;
  return out_arr;
}

double core_norm(const ArrayIn<double> &a) {
  validate_2d(a, "a");
  const Eigen::Index rows = a.shape(0);
  const Eigen::Index cols = a.shape(1);
  const Eigen::Index size = rows * cols;

  if (is_c_contiguous(a) || is_f_contiguous(a)) {
    const auto *data = static_cast<const double *>(a.data());
    return Eigen::Map<const Vector>(data, size).norm();
  }

  std::unique_ptr<RowMatrix> owned_a;
  const Eigen::Ref<const RowMatrix> m = dense_row_ref(a, "a", owned_a);
  return m.norm();
}

template <typename T>
py::array_t<T> core_solve(const ArrayIn<T> &a, const ArrayIn<T> &b, const std::string &method) {
  ColMat<T> lhs = dense_col_for_factorization(a, "a");
  std::unique_ptr<RowMat<T>> owned_b;
  const Eigen::Ref<const RowMat<T>> rhs = dense_row_ref(b, "b", owned_b);

  if (lhs.rows() != lhs.cols()) {
    throw py::value_error("a must be square");
  }
  if (lhs.rows() != rhs.rows()) {
    throw py::value_error("a and b shape mismatch");
  }

  const std::string resolved = resolve_lapack_eigen_method(method, "solve");
  if (lhs.rows() == 0) return make_output_array<T>(0, rhs.cols());
  if (resolved == "lapack") {
#if defined(PEIGEN_LAPACK_ENABLED)
    ColMat<T> x = rhs;
    lapack_int info = 0;
    {
      py::gil_scoped_release release;
      info = lapack_gesv(lhs, x);
    }
    if (info != 0) {
      throw py::value_error("matrix is singular or ill-conditioned");
    }
    return assign_to_output(x);
#else
    throw py::value_error("LAPACK solve requested but LAPACK is unavailable in this build");
#endif
  }

  Eigen::PartialPivLU<ColMat<T>> lu;
  {
    py::gil_scoped_release release;
    lu.compute(lhs);
  }
  if (lhs.rows() > 0) {
    // Scale-aware singularity test: compare the smallest pivot to the largest rather than to a
    // fixed constant, so well-conditioned matrices with tiny entries (e.g. 1e-16 * I) are accepted.
    // The negated comparison also rejects NaN pivots.
    const Vector pivots = lu.matrixLU().diagonal().cwiseAbs();
    const double max_pivot = pivots.maxCoeff();
    const double tol = static_cast<double>(lhs.rows()) * std::numeric_limits<double>::epsilon() * max_pivot;
    if (!(max_pivot > 0.0) || !(pivots.minCoeff() > tol) || !std::isfinite(max_pivot)) {
      throw py::value_error("matrix is singular or ill-conditioned");
    }
  }

  const ColMat<T> rhs_col = rhs;
  ColMat<T> x;
  {
    py::gil_scoped_release release;
    x = lu.solve(rhs_col);
  }
  return assign_to_output(x);
}

// Solves r x = b by back substitution for square upper-triangular r (only its upper triangle is
// read), as decomp.QR.solve needs. An exactly zero diagonal entry raises LinAlgError, as
// numpy.linalg.solve does for an exactly singular matrix.
template <typename T>
py::array_t<T> core_solve_upper_triangular(const ArrayIn<T> &r, const ArrayIn<T> &b) {
  std::unique_ptr<RowMat<T>> owned_r, owned_b;
  const Eigen::Ref<const RowMat<T>> lhs = dense_row_ref(r, "r", owned_r);
  const Eigen::Ref<const RowMat<T>> rhs = dense_row_ref(b, "b", owned_b);
  if (lhs.rows() != lhs.cols()) {
    throw py::value_error("r must be square");
  }
  if (lhs.rows() != rhs.rows()) {
    throw py::value_error("r and b shape mismatch");
  }
  if ((lhs.diagonal().array() == T(0)).any()) {
    throw LinAlgFailure("Singular matrix");
  }
  ColMat<T> x = rhs;
  {
    py::gil_scoped_release release;
    lhs.template triangularView<Eigen::Upper>().solveInPlace(x);
  }
  return assign_to_output(x);
}

#if defined(PEIGEN_LAPACK_ENABLED)
// Complex QR by LAPACK zgeqrf + zungqr, about 20% faster than Eigen's complex HouseholderQR (for
// real matrices Eigen's is the faster one). m, n > 0; mode is already validated.
py::tuple qr_lapack(ColMat<cdouble> a, bool complete) {
  const lapack_int m = static_cast<lapack_int>(a.rows());
  const lapack_int n = static_cast<lapack_int>(a.cols());
  const lapack_int k = std::min(m, n);
  const lapack_int q_cols = complete ? m : k;
  std::vector<cdouble> tau(static_cast<std::size_t>(k));
  ColMat<cdouble> r;
  ColMat<cdouble> q(m, q_cols);
  lapack_int info = 0;
  {
    py::gil_scoped_release release;
    const lapack_int lda = static_cast<lapack_int>(a.outerStride());
    lapack_int lwork = -1;
    cdouble query = 0.0;
    PEIGEN_ZLAPACK(zgeqrf)(&m, &n, a.data(), &lda, tau.data(), &query, &lwork, &info);
    if (info == 0) {
      lwork = lwork_from(query);
      std::vector<cdouble> work(static_cast<std::size_t>(lwork));
      PEIGEN_ZLAPACK(zgeqrf)(&m, &n, a.data(), &lda, tau.data(), work.data(), &lwork, &info);
    }
    if (info == 0) {
      r = a.topRows(complete ? m : k).template triangularView<Eigen::Upper>();
      // The reflectors are below the diagonal of the first k columns of a.
      const lapack_int copy_cols = std::min(q_cols, n);
      q.leftCols(copy_cols) = a.leftCols(copy_cols);
      q.rightCols(q_cols - copy_cols).setZero();
      const lapack_int ldq = static_cast<lapack_int>(q.outerStride());
      lwork = -1;
      PEIGEN_ZLAPACK(zungqr)(&m, &q_cols, &k, q.data(), &ldq, tau.data(), &query, &lwork, &info);
      if (info == 0) {
        lwork = lwork_from(query);
        std::vector<cdouble> work(static_cast<std::size_t>(lwork));
        PEIGEN_ZLAPACK(zungqr)(&m, &q_cols, &k, q.data(), &ldq, tau.data(), work.data(), &lwork, &info);
      }
    }
  }
  if (info != 0) throw std::runtime_error("LAPACK zgeqrf/zungqr failed with info=" + std::to_string(info));
  return py::make_tuple(assign_to_output(q), assign_to_output(r));
}
#endif

template <typename T>
py::tuple core_qr(const ArrayIn<T> &a, const std::string &mode) {
  ColMat<T> m = dense_col_for_factorization(a, "a");
  if (mode != "reduced" && mode != "complete") {
    throw py::value_error("mode must be 'reduced' or 'complete'");
  }
#if defined(PEIGEN_LAPACK_ENABLED)
  if constexpr (is_complex_v<T>) {
    if (m.rows() > 0 && m.cols() > 0) return qr_lapack(std::move(m), mode == "complete");
  }
#endif
  Eigen::HouseholderQR<ColMat<T>> qr(m);

  const Eigen::Index rows = m.rows();
  const Eigen::Index k = std::min(rows, m.cols());
  const ColMat<T> r_full = qr.matrixQR().template triangularView<Eigen::Upper>();

  if (mode == "reduced") {
    const ColMat<T> q_thin = qr.householderQ() * ColMat<T>::Identity(rows, k);
    return py::make_tuple(assign_to_output(q_thin), assign_to_output(r_full.topRows(k)));
  }
  if (mode == "complete") {
    const ColMat<T> q_full = qr.householderQ() * ColMat<T>::Identity(rows, rows);
    return py::make_tuple(assign_to_output(q_full), assign_to_output(r_full));
  }

  throw py::value_error("mode must be 'reduced' or 'complete'");
}

// a = u diag(s) vt, with vt the conjugate transpose of V (NumPy's vh).
template <typename T>
struct SvdFactors {
  ColMat<T> u;
  Eigen::VectorXd s;
  ColMat<T> vt;
};

template <typename T>
SvdFactors<T> compute_svd_bdcsvd(const ColMat<T> &matrix, bool full_matrices) {
  SvdFactors<T> out;
  if (full_matrices) {
    Eigen::BDCSVD<ColMat<T>, Eigen::ComputeFullU | Eigen::ComputeFullV> svd(matrix);
    if (svd.info() != Eigen::Success) {
      throw LinAlgFailure("SVD did not converge");
    }
    out.u = svd.matrixU();
    out.s = svd.singularValues();
    out.vt = svd.matrixV().adjoint();
    return out;
  }

  Eigen::BDCSVD<ColMat<T>, Eigen::ComputeThinU | Eigen::ComputeThinV> svd(matrix);
  if (svd.info() != Eigen::Success) {
    throw LinAlgFailure("SVD did not converge");
  }
  out.u = svd.matrixU();
  out.s = svd.singularValues();
  out.vt = svd.matrixV().adjoint();
  return out;
}

#if defined(PEIGEN_LAPACK_ENABLED)
template <typename T>
SvdFactors<T> compute_svd_lapack(ColMat<T> matrix, bool full_matrices) {
  const Eigen::Index m = matrix.rows();
  const Eigen::Index n = matrix.cols();
  const Eigen::Index k = std::min(m, n);
  const char jobz = full_matrices ? 'A' : 'S';

  SvdFactors<T> out;
  out.s = Eigen::VectorXd::Zero(k);
  out.u = ColMat<T>::Zero(m, full_matrices ? m : k);
  out.vt = ColMat<T>::Zero(full_matrices ? n : k, n);
  lapack_gesdd(jobz, matrix, out.s, out.u, out.vt);
  return out;
}
#endif

template <typename T>
SvdFactors<T> compute_svd(ColMat<T> matrix, bool full_matrices, const std::string &method) {
  const std::string resolved = resolve_svd_method(method);
  const Eigen::Index m = matrix.rows();
  const Eigen::Index n = matrix.cols();
  if (m == 0 || n == 0) {
    // As NumPy: no singular values, and identity (or empty) singular vectors.
    SvdFactors<T> out;
    out.s.resize(0);
    out.u = ColMat<T>::Identity(m, full_matrices ? m : 0);
    out.vt = ColMat<T>::Identity(full_matrices ? n : 0, n);
    return out;
  }
  // NaN or inf input: NumPy reports "SVD did not converge"; Accelerate's newer zgesdd rejects it
  // as a bad argument instead, so check up front.
  if (!matrix.allFinite()) throw LinAlgFailure("SVD did not converge");
  py::gil_scoped_release release;
  if (resolved == "lapack") {
#if defined(PEIGEN_LAPACK_ENABLED)
    return compute_svd_lapack(std::move(matrix), full_matrices);
#else
    throw py::value_error("LAPACK SVD requested but LAPACK is unavailable in this build");
#endif
  }
  return compute_svd_bdcsvd(matrix, full_matrices);
}

template <typename T>
py::tuple core_svd(const ArrayIn<T> &a, bool full_matrices, const std::string &method) {
  const SvdFactors<T> f = compute_svd(dense_col_for_factorization(a, "a"), full_matrices, method);
  return py::make_tuple(assign_to_output(f.u), vector_to_numpy(f.s), assign_to_output(f.vt));
}

template <typename T>
double core_svd_compute(const ArrayIn<T> &a, bool full_matrices, const std::string &method) {
  return compute_svd(dense_col_for_factorization(a, "a"), full_matrices, method).s.sum();
}

// Eigenvalues (always real) and eigenvectors of a symmetric / Hermitian matrix.
template <typename T>
struct EighFactors {
  Eigen::VectorXd w;
  ColMat<T> v;
};

template <typename T>
EighFactors<T> compute_eigh_eigen(const ColMat<T> &matrix, bool lower, bool eigenvectors) {
  const int options = eigenvectors ? Eigen::ComputeEigenvectors : Eigen::EigenvaluesOnly;
  Eigen::SelfAdjointEigenSolver<ColMat<T>> solver;
  if (lower) {
    solver.compute(matrix, options);
  } else {
    solver.compute(matrix.template selfadjointView<Eigen::Upper>(), options);
  }

  if (solver.info() != Eigen::Success) {
    throw LinAlgFailure("Eigenvalues did not converge");
  }

  EighFactors<T> out;
  out.w = solver.eigenvalues();
  if (eigenvectors) {
    out.v = solver.eigenvectors();
  }
  return out;
}

#if defined(PEIGEN_LAPACK_ENABLED)
template <typename T>
EighFactors<T> compute_eigh_lapack(ColMat<T> matrix, bool lower, bool eigenvectors) {
  if (matrix.rows() != matrix.cols()) {
    throw py::value_error("eigh requires square matrix");
  }
  EighFactors<T> out;
  out.w = Eigen::VectorXd::Zero(matrix.rows());
  if (!eigenvectors) {
    // heevr overwrites its input, so a fallback to heev needs the original.
    ColMat<T> work = matrix;
    if (!lapack_heevr_values(work, lower, out.w)) {
      lapack_heev_values(matrix, lower, out.w);
    }
    return out;
  }
  if constexpr (is_complex_v<T>) {
    ColMat<T> work = matrix;  // heevr destroys its input; the fallback needs the original
    if (lapack_heevr_vectors(work, lower, out.w, out.v)) return out;
  }
  lapack_heevd(matrix, lower, out.w);
  out.v = std::move(matrix);
  return out;
}
#endif

template <typename T>
EighFactors<T> compute_eigh(ColMat<T> matrix, bool lower, bool eigenvectors, const std::string &method) {
  const std::string resolved = resolve_eigh_method(method);
  if (matrix.rows() == 0) {
    EighFactors<T> out;
    out.w.resize(0);
    if (eigenvectors) out.v.resize(0, 0);
    return out;
  }
  py::gil_scoped_release release;
  if (resolved == "lapack") {
#if defined(PEIGEN_LAPACK_ENABLED)
    return compute_eigh_lapack(std::move(matrix), lower, eigenvectors);
#else
    throw py::value_error("LAPACK eigh requested but LAPACK is unavailable in this build");
#endif
  }
  return compute_eigh_eigen(matrix, lower, eigenvectors);
}

template <typename T>
py::object core_eigh(const ArrayIn<T> &a, bool lower, bool eigenvectors, const std::string &method) {
  ColMat<T> m = dense_col_for_factorization(a, "a");
  if (m.rows() != m.cols()) {
    throw py::value_error("eigh requires square matrix");
  }

  const EighFactors<T> factors = compute_eigh(std::move(m), lower, eigenvectors, method);
  if (eigenvectors) {
    return py::make_tuple(vector_to_numpy(factors.w), assign_to_output(factors.v));
  }
  return vector_to_numpy(factors.w);
}

// Generalized symmetric-definite eigenproblem, as scipy.linalg.eigh(a, b, type=...): type 1 is
// a x = w b x, type 2 a b x = w x, type 3 b a x = w x, with b positive definite. Eigenvectors are
// b-orthonormal (z^H b z = I) for types 1 and 2, and z^H b^-1 z = I for type 3, as LAPACK sygvd.
#if defined(PEIGEN_LAPACK_ENABLED)
// sygvd / hegvd: a becomes the eigenvectors (when wanted), b its Cholesky factor. Returns info.
lapack_int lapack_hegvd(int itype, bool eigenvectors, bool lower, ColMat<double> &a, ColMat<double> &b,
                        Eigen::VectorXd &w) {
  const lapack_int it = itype;
  const char jobz = eigenvectors ? 'V' : 'N';
  const char uplo = lower ? 'L' : 'U';
  const lapack_int n = static_cast<lapack_int>(a.rows());
  const lapack_int lda = static_cast<lapack_int>(a.outerStride());
  const lapack_int ldb = static_cast<lapack_int>(b.outerStride());
  lapack_int info = 0;
  lapack_int lwork = -1;
  lapack_int liwork = -1;
  double work_query = 0.0;
  lapack_int iwork_query = 0;
  dsygvd_(&it, &jobz, &uplo, &n, a.data(), &lda, b.data(), &ldb, w.data(), &work_query, &lwork, &iwork_query,
          &liwork, &info, 1, 1);
  if (info != 0) return info;
  lwork = lwork_from(work_query);
  liwork = std::max<lapack_int>(1, iwork_query);
  std::vector<double> work(static_cast<std::size_t>(lwork));
  std::vector<lapack_int> iwork(static_cast<std::size_t>(liwork));
  dsygvd_(&it, &jobz, &uplo, &n, a.data(), &lda, b.data(), &ldb, w.data(), work.data(), &lwork, iwork.data(),
          &liwork, &info, 1, 1);
  return info;
}

lapack_int lapack_hegvd(int itype, bool eigenvectors, bool lower, ColMat<cdouble> &a, ColMat<cdouble> &b,
                        Eigen::VectorXd &w) {
  const lapack_int it = itype;
  const char jobz = eigenvectors ? 'V' : 'N';
  const char uplo = lower ? 'L' : 'U';
  const lapack_int n = static_cast<lapack_int>(a.rows());
  const lapack_int lda = static_cast<lapack_int>(a.outerStride());
  const lapack_int ldb = static_cast<lapack_int>(b.outerStride());
  lapack_int info = 0;
  lapack_int lwork = -1;
  lapack_int lrwork = -1;
  lapack_int liwork = -1;
  cdouble work_query = 0.0;
  double rwork_query = 0.0;
  lapack_int iwork_query = 0;
  PEIGEN_ZLAPACK(zhegvd)(&it, &jobz, &uplo, &n, a.data(), &lda, b.data(), &ldb, w.data(), &work_query, &lwork,
                         &rwork_query, &lrwork, &iwork_query, &liwork, &info, 1, 1);
  if (info != 0) return info;
  lwork = lwork_from(work_query);
  lrwork = lwork_from(rwork_query);
  liwork = std::max<lapack_int>(1, iwork_query);
  std::vector<cdouble> work(static_cast<std::size_t>(lwork));
  std::vector<double> rwork(static_cast<std::size_t>(lrwork));
  std::vector<lapack_int> iwork(static_cast<std::size_t>(liwork));
  PEIGEN_ZLAPACK(zhegvd)(&it, &jobz, &uplo, &n, a.data(), &lda, b.data(), &ldb, w.data(), work.data(), &lwork,
                         rwork.data(), &lrwork, iwork.data(), &liwork, &info, 1, 1);
  return info;
}
#endif

template <typename T>
py::object core_eigh_generalized(const ArrayIn<T> &a, const ArrayIn<T> &b, bool lower, bool eigenvectors, int type,
                                 const std::string &method) {
  ColMat<T> ma = dense_col_for_factorization(a, "a");
  ColMat<T> mb = dense_col_for_factorization(b, "b");
  if (ma.rows() != ma.cols() || mb.rows() != mb.cols()) throw py::value_error("eigh requires square matrices");
  if (ma.rows() != mb.rows()) throw py::value_error("a and b must have the same shape");
  if (type < 1 || type > 3) throw py::value_error("type must be 1, 2 or 3");
  const std::string resolved = resolve_eigh_method(method);
  if (!ma.allFinite() || !mb.allFinite()) raise_linalg_error("a and b must not contain infs or NaNs");
  const Eigen::Index n = ma.rows();
  EighFactors<T> out;
  out.w = Eigen::VectorXd::Zero(n);
  if (n > 0) {
    py::gil_scoped_release release;
    if (resolved == "lapack") {
#if defined(PEIGEN_LAPACK_ENABLED)
      const lapack_int info = lapack_hegvd(type, eigenvectors, lower, ma, mb, out.w);
      if (info > n) {
        throw LinAlgFailure("the leading minor of order " + std::to_string(info - n) +
                            " of b is not positive definite");
      }
      if (info > 0) throw LinAlgFailure("eigenvalues did not converge");
      if (info < 0) {
        throw std::runtime_error("LAPACK " + lname<T>("dsygvd", "zhegvd") + " failed with info=" + std::to_string(info));
      }
      if (eigenvectors) out.v = std::move(ma);
#endif
    } else {
      // Eigen reads the lower triangles; mirror the upper ones down for lower = false. Imaginary
      // parts on the diagonals are ignored, as LAPACK does.
      if (!lower) {
        ma = ColMat<T>(ma.template selfadjointView<Eigen::Upper>());
        mb = ColMat<T>(mb.template selfadjointView<Eigen::Upper>());
      }
      if constexpr (is_complex_v<T>) mb.diagonal() = mb.diagonal().real().template cast<T>();
      const int kind = type == 1 ? Eigen::Ax_lBx : type == 2 ? Eigen::ABx_lx : Eigen::BAx_lx;
      const int options = (eigenvectors ? Eigen::ComputeEigenvectors : Eigen::EigenvaluesOnly) | kind;
      Eigen::GeneralizedSelfAdjointEigenSolver<ColMat<T>> solver(ma, mb, options);
      if (solver.info() != Eigen::Success) {
        if (Eigen::LLT<ColMat<T>>(mb).info() != Eigen::Success) throw LinAlgFailure("b is not positive definite");
        throw LinAlgFailure("eigenvalues did not converge");
      }
      out.w = solver.eigenvalues();
      if (eigenvectors) out.v = solver.eigenvectors();
    }
  } else if (eigenvectors) {
    out.v.resize(0, 0);
  }
  if (eigenvectors) return py::make_tuple(vector_to_numpy(out.w), assign_to_output(out.v));
  return vector_to_numpy(out.w);
}

template <typename T>
double core_eigh_compute(const ArrayIn<T> &a, bool lower, const std::string &method) {
  ColMat<T> m = dense_col_for_factorization(a, "a");
  if (m.rows() != m.cols()) {
    throw py::value_error("eigh requires square matrix");
  }
  return compute_eigh(std::move(m), lower, false, method).w.sum();
}

// ---------------------------------------------------------------------------------------------
// Dense factorizations: Cholesky, LU, determinants, inverse, least squares, general eigenproblem
// ---------------------------------------------------------------------------------------------

// Cholesky factor of a symmetric (Hermitian) positive definite matrix: lower L with A = L L^H, read
// from the lower triangle (upper = false), or upper U with A = U^H U, read from the upper triangle.
template <typename T>
ColMat<T> cholesky_factor(ColMat<T> m, bool upper, const std::string &method) {
  require_square(m, "cholesky");
  const std::string resolved = resolve_lapack_eigen_method(method, "cholesky");
  if (m.rows() == 0) return m;
  if (resolved == "lapack") {
#if defined(PEIGEN_LAPACK_ENABLED)
    lapack_int info = 0;
    {
      py::gil_scoped_release release;
      info = lapack_potrf(upper ? 'U' : 'L', m);
    }
    if (info > 0) {
      raise_linalg_error("matrix is not positive definite (leading minor " + std::to_string(info) +
                         " is not positive)");
    }
    if (info < 0) {
      throw std::runtime_error("LAPACK " + lname<T>("dpotrf", "zpotrf") + " failed with info=" + std::to_string(info));
    }
    if (upper) {
      m.template triangularView<Eigen::StrictlyLower>().setZero();
    } else {
      m.template triangularView<Eigen::StrictlyUpper>().setZero();
    }
    // Reference LAPACK rejects a NaN pivot, but OpenBLAS's dpotrf lets it through.
    if (!m.allFinite()) raise_linalg_error("matrix is not positive definite");
    return m;
#endif
  }
  ColMat<T> out;
  bool ok = false;
  {
    py::gil_scoped_release release;
    if (upper) {
      Eigen::LLT<ColMat<T>, Eigen::Upper> llt(m);
      ok = llt.info() == Eigen::Success;
      if (ok) out = llt.matrixU();
    } else {
      Eigen::LLT<ColMat<T>, Eigen::Lower> llt(m);
      ok = llt.info() == Eigen::Success;
      if (ok) out = llt.matrixL();
    }
  }
  // Eigen's LLT stops on a non-positive pivot but lets a NaN pivot through.
  if (!ok || !out.allFinite()) raise_linalg_error("matrix is not positive definite");
  return out;
}

// LU factorization with partial pivoting of an m x n matrix: A[perm] = L U, with L (m x k, unit
// lower triangular) stored below the diagonal of `lu` and U (k x n) on and above it, k = min(m, n).
template <typename T>
struct LuFactors {
  ColMat<T> lu;
  std::vector<int> perm;
  int parity = 1;  // sign of the row permutation
};

template <typename T>
LuFactors<T> lu_factor(ColMat<T> m, const std::string &method) {
  const std::string resolved = resolve_lapack_eigen_method(method, "lu");
  const Eigen::Index rows = m.rows();
  const Eigen::Index cols = m.cols();
  const Eigen::Index k = std::min(rows, cols);
  LuFactors<T> out;
  out.perm.resize(static_cast<std::size_t>(rows));
  std::iota(out.perm.begin(), out.perm.end(), 0);
  if (k == 0) {
    out.lu = std::move(m);
    return out;
  }
  py::gil_scoped_release release;
  if (resolved == "lapack") {
#if defined(PEIGEN_LAPACK_ENABLED)
    std::vector<lapack_int> ipiv(static_cast<std::size_t>(k));
    // info > 0 flags an exactly zero pivot; the factorization is still complete.
    const lapack_int info = lapack_getrf(m, ipiv);
    if (info < 0) {
      throw std::runtime_error("LAPACK " + lname<T>("dgetrf", "zgetrf") + " failed with info=" + std::to_string(info));
    }
    for (Eigen::Index i = 0; i < k; ++i) {
      const int p = ipiv[static_cast<std::size_t>(i)] - 1;
      if (p != i) {
        std::swap(out.perm[static_cast<std::size_t>(i)], out.perm[static_cast<std::size_t>(p)]);
        out.parity = -out.parity;
      }
    }
    out.lu = std::move(m);
    return out;
#endif
  }
  if (rows == cols) {
    Eigen::PartialPivLU<ColMat<T>> lu(m);
    out.lu = lu.matrixLU();
    // P A = L U with (P A).row(p[i]) = A.row(i), so A[perm] = L U for perm = p^-1.
    const auto &p = lu.permutationP().indices();
    for (Eigen::Index i = 0; i < rows; ++i) out.perm[static_cast<std::size_t>(p[i])] = static_cast<int>(i);
    out.parity = static_cast<int>(lu.permutationP().determinant());
    return out;
  }
  // Rectangular: unblocked right-looking elimination (Eigen's PartialPivLU is square only).
  for (Eigen::Index j = 0; j < k; ++j) {
    Eigen::Index p = 0;
    m.col(j).tail(rows - j).cwiseAbs().maxCoeff(&p);
    p += j;
    if (p != j) {
      m.row(j).swap(m.row(p));
      std::swap(out.perm[static_cast<std::size_t>(j)], out.perm[static_cast<std::size_t>(p)]);
      out.parity = -out.parity;
    }
    const T pivot = m(j, j);
    if (pivot != T(0)) m.col(j).tail(rows - j - 1) /= pivot;
    m.bottomRightCorner(rows - j - 1, cols - j - 1).noalias() -=
        m.col(j).tail(rows - j - 1) * m.row(j).tail(cols - j - 1);
  }
  out.lu = std::move(m);
  return out;
}

// (sign, log|det|): sign is +-1 for real matrices and a complex number of unit modulus for complex
// ones (0 for a singular matrix), as numpy.linalg.slogdet.
template <typename T>
std::pair<T, double> lu_slogdet(const LuFactors<T> &f) {
  T sign = static_cast<double>(f.parity);
  double logabs = 0.0;
  for (Eigen::Index i = 0; i < f.lu.rows(); ++i) {
    const T d = f.lu(i, i);
    if (d == T(0)) return {T(0), -std::numeric_limits<double>::infinity()};
    const double ad = std::abs(d);
    if constexpr (is_complex_v<T>) {
      sign *= d / ad;
    } else {
      if (d < 0.0) sign = -sign;
    }
    logabs += std::log(ad);
  }
  if constexpr (is_complex_v<T>) {
    sign /= std::abs(sign);  // keep |sign| = 1 against rounding drift over n factors
  }
  return {sign, logabs};
}

template <typename T>
T lu_det(const LuFactors<T> &f) {
  T det = static_cast<double>(f.parity);
  for (Eigen::Index i = 0; i < f.lu.rows(); ++i) det *= f.lu(i, i);
  // The running product of the pivots can overflow or underflow when the determinant does not
  // (diag(1e200, 1e200, 1e-200, 1e-200) has det 1), and for complex input inf * z also makes the
  // imaginary part NaN. Then use sign * exp(log|det|), as NumPy always does. A finite, nonzero
  // product is kept as is: it is exact more often (det of an integer matrix).
  if (std::isfinite(std::abs(det)) && det != T(0)) return det;
  const auto [sign, logabs] = lu_slogdet(f);
  return sign * std::exp(logabs);
}

// L (rows x k, unit lower) and U (k x cols, upper) written straight into row-major NumPy arrays,
// one pass over the packed factor each.
template <typename T>
py::array_t<T> lu_l_to_numpy(const LuFactors<T> &f) {
  const Eigen::Index rows = f.lu.rows();
  const Eigen::Index k = std::min(rows, f.lu.cols());
  py::array_t<T> arr = make_output_array<T>(rows, k);
  Eigen::Map<RowMat<T>> l(arr.mutable_data(), rows, k);
  l = f.lu.leftCols(k).template triangularView<Eigen::StrictlyLower>();
  l.diagonal().setOnes();
  return arr;
}

template <typename T>
py::array_t<T> lu_u_to_numpy(const LuFactors<T> &f) {
  const Eigen::Index cols = f.lu.cols();
  const Eigen::Index k = std::min(f.lu.rows(), cols);
  py::array_t<T> arr = make_output_array<T>(k, cols);
  Eigen::Map<RowMat<T>>(arr.mutable_data(), k, cols) = f.lu.topRows(k).template triangularView<Eigen::Upper>();
  return arr;
}

template <typename T>
py::array_t<std::int64_t> lu_p_indices(const LuFactors<T> &f) {
  // SciPy's convention: A = L[p] @ U, so p is the inverse of perm.
  const Eigen::Index rows = f.lu.rows();
  py::array_t<std::int64_t> p(static_cast<py::ssize_t>(rows));
  auto *pd = p.mutable_data();
  for (Eigen::Index i = 0; i < rows; ++i) pd[f.perm[static_cast<std::size_t>(i)]] = i;
  return p;
}

// (P, L, U), (P L, U) or (p, L, U), as scipy.linalg.lu. P is real even for complex input, as SciPy.
template <typename T>
py::tuple lu_to_python(const LuFactors<T> &f, bool permute_l, bool p_indices) {
  const Eigen::Index rows = f.lu.rows();
  if (permute_l) {
    // P L, with P[perm[i], i] = 1: row perm[i] of P L is row i of L.
    const Eigen::Index k = std::min(rows, f.lu.cols());
    py::array_t<T> arr = make_output_array<T>(rows, k);
    Eigen::Map<RowMat<T>> pl(arr.mutable_data(), rows, k);
    for (Eigen::Index i = 0; i < rows; ++i) {
      auto row = pl.row(f.perm[static_cast<std::size_t>(i)]);
      const Eigen::Index d = std::min(i, k);
      row.head(d) = f.lu.row(i).head(d);
      if (i < k) {
        row[i] = T(1);
        row.tail(k - i - 1).setZero();
      }
    }
    return py::make_tuple(arr, lu_u_to_numpy(f));
  }
  if (p_indices) {
    return py::make_tuple(lu_p_indices(f), lu_l_to_numpy(f), lu_u_to_numpy(f));
  }
  py::array_t<double> pm = make_output_array<double>(rows, rows);
  double *pd = pm.mutable_data();
  std::fill_n(pd, rows * rows, 0.0);
  for (Eigen::Index i = 0; i < rows; ++i) pd[f.perm[static_cast<std::size_t>(i)] * rows + i] = 1.0;
  return py::make_tuple(pm, lu_l_to_numpy(f), lu_u_to_numpy(f));
}

// A 2D array copied into a row-major buffer, whatever the array's layout: one straight copy for C- and
// F-ordered input.
template <typename T>
void copy_to_row_major(const ArrayIn<T> &arr, T *dst) {
  const Eigen::Index rows = arr.shape(0);
  const Eigen::Index cols = arr.shape(1);
  Eigen::Map<RowMat<T>> out(dst, rows, cols);
  if (is_c_contiguous(arr)) {
    out = Eigen::Map<const RowMat<T>>(static_cast<const T *>(arr.data()), rows, cols);
  } else if (is_f_contiguous(arr)) {
    out = Eigen::Map<const ColMat<T>>(static_cast<const T *>(arr.data()), rows, cols);
  } else {
    const auto buf = arr.template unchecked<2>();
    for (Eigen::Index i = 0; i < rows; ++i) {
      for (Eigen::Index j = 0; j < cols; ++j) out(i, j) = buf(i, j);
    }
  }
}

// Square n x n input for a routine that works in place: validated, then copied (row-major) into a
// new NumPy array. Read column-major, that buffer holds the transpose of a, which LAPACK can work on
// directly; this avoids the two transposing copies of a column-major staging matrix.
template <typename T>
py::array_t<T> square_row_major_copy(const ArrayIn<T> &a, const char *routine) {
  validate_2d(a, "a");
  if (a.shape(0) != a.shape(1)) throw py::value_error(std::string(routine) + " requires a square matrix");
  py::array_t<T> out = make_output_array<T>(a.shape(0), a.shape(1));
  copy_to_row_major(a, out.mutable_data());
  return out;
}

template <typename T>
py::tuple core_cholesky(const ArrayIn<T> &a, bool upper, const std::string &method) {
#if defined(PEIGEN_LAPACK_ENABLED)
  // The in-place path below factors with the opposite triangle flag. For complex input Accelerate's
  // zpotrf is about 1.7x slower with 'U' than with 'L' (for real input 'U' is the faster one), so
  // complex lower = true keeps the transposing staging copy and 'L'.
  const bool in_place = !is_complex_v<T> || upper;
  if (in_place && resolve_lapack_eigen_method(method, "cholesky") == "lapack") {
    py::array_t<T> out = square_row_major_copy(a, "cholesky");
    const Eigen::Index n = out.shape(0);
    if (n == 0) return py::make_tuple(out);
    // Read column-major, the buffer is t = a^T, so a's lower triangle is t's upper one. a is
    // Hermitian (symmetric if real), so t = conj(a). Factoring t's upper triangle gives t = U^H U,
    // hence a = conj(t) = U^T conj(U) = L L^H with L = U^T: the same buffer, read row-major.
    // Likewise upper: t = M M^H from t's lower triangle gives a = U^H U with U = M^T.
    Eigen::Map<ColMat<T>> t(out.mutable_data(), n, n);
    lapack_int info = 0;
    {
      py::gil_scoped_release release;
      info = lapack_potrf(upper ? 'L' : 'U', t);
    }
    if (info > 0) {
      raise_linalg_error("matrix is not positive definite (leading minor " + std::to_string(info) +
                         " is not positive)");
    }
    if (info < 0) {
      throw std::runtime_error("LAPACK " + lname<T>("dpotrf", "zpotrf") + " failed with info=" + std::to_string(info));
    }
    if (upper) {
      t.template triangularView<Eigen::StrictlyUpper>().setZero();
    } else {
      t.template triangularView<Eigen::StrictlyLower>().setZero();
    }
    // Reference LAPACK rejects a NaN pivot, but OpenBLAS's potrf lets it through.
    if (!t.allFinite()) raise_linalg_error("matrix is not positive definite");
    return py::make_tuple(out);
  }
#endif
  return py::make_tuple(assign_to_output(cholesky_factor(dense_col_for_factorization(a, "a"), upper, method)));
}

template <typename T>
py::tuple core_lu(const ArrayIn<T> &a, bool permute_l, bool p_indices, const std::string &method) {
  return lu_to_python(lu_factor(dense_col_for_factorization(a, "a"), method), permute_l, p_indices);
}

// a^T as a column-major matrix, for routines invariant under transposition (det, slogdet): a's
// row-major copy read column-major, a straight copy for C-ordered input instead of a transposing one.
// Always a^T, whatever a's layout, so the rounding does not depend on it.
template <typename T>
ColMat<T> square_transposed(const ArrayIn<T> &a, const char *routine) {
  validate_2d(a, "a");
  if (a.shape(0) != a.shape(1)) throw py::value_error(std::string(routine) + " requires a square matrix");
  ColMat<T> t(a.shape(1), a.shape(0));
  copy_to_row_major(a, t.data());
  return t;
}

template <typename T>
py::tuple core_slogdet(const ArrayIn<T> &a, const std::string &method) {
  const auto res = lu_slogdet(lu_factor(square_transposed(a, "slogdet"), method));
  return py::make_tuple(res.first, res.second);
}

template <typename T>
T core_det(const ArrayIn<T> &a, const std::string &method) {
  return lu_det(lu_factor(square_transposed(a, "det"), method));
}

template <typename T>
py::array_t<T> core_inv(const ArrayIn<T> &a, const std::string &method) {
  const std::string resolved = resolve_lapack_eigen_method(method, "inv");
#if defined(PEIGEN_LAPACK_ENABLED)
  if (resolved == "lapack") {
    // In place on a row-major copy: read column-major it is t = a^T, and inv(t) = inv(a)^T, which
    // is inv(a) read row-major.
    py::array_t<T> out = square_row_major_copy(a, "inv");
    const Eigen::Index n = out.shape(0);
    if (n == 0) return out;
    Eigen::Map<ColMat<T>> t(out.mutable_data(), n, n);
    std::vector<lapack_int> ipiv(static_cast<std::size_t>(n));
    lapack_int info = 0;
    {
      py::gil_scoped_release release;
      info = lapack_getrf(t, ipiv);
      if (info == 0) info = lapack_getri(t, ipiv);
    }
    if (info > 0) raise_linalg_error("singular matrix");
    if (info < 0) {
      throw std::runtime_error("LAPACK " + lname<T>("dgetrf/dgetri", "zgetrf/zgetri") +
                               " failed with info=" + std::to_string(info));
    }
    return out;
  }
#endif
  ColMat<T> m = dense_col_for_factorization(a, "a");
  require_square(m, "inv");
  const Eigen::Index n = m.rows();
  if (n == 0) return assign_to_output(m);
  ColMat<T> out;
  bool singular = false;
  {
    py::gil_scoped_release release;
    Eigen::PartialPivLU<ColMat<T>> lu(m);
    // As numpy.linalg.inv (and LAPACK getri): only an exactly zero pivot counts as singular.
    singular = (lu.matrixLU().diagonal().array() == T(0)).any();
    if (!singular) out = lu.inverse();
  }
  if (singular) raise_linalg_error("singular matrix");
  return assign_to_output(out);
}

// Minimum-norm least squares via the SVD, as numpy.linalg.lstsq: returns (x, residuals, rank, s).
// Singular values <= rcond * max(s) are treated as zero; rcond < 0 means machine precision.
// residuals and s are real for complex input too.
template <typename T>
py::tuple core_lstsq(const ArrayIn<T> &a, const ArrayIn<T> &b, double rcond, const std::string &method) {
  ColMat<T> m = dense_col_for_factorization(a, "a");
  ColMat<T> rhs = dense_col_for_factorization(b, "b");
  if (rhs.rows() != m.rows()) throw py::value_error("a and b shape mismatch");
  const std::string resolved = resolve_lapack_eigen_method(method, "lstsq");
  require_finite(m, "a");
  require_finite(rhs, "b");
  const Eigen::Index rows = m.rows();
  const Eigen::Index cols = m.cols();
  const Eigen::Index nrhs = rhs.cols();
  const Eigen::Index k = std::min(rows, cols);
  if (rcond < 0.0) rcond = std::numeric_limits<double>::epsilon();

  // With no right-hand side, still compute the SVD (rank and s), on a dummy zero column.
  const bool no_rhs = nrhs == 0;
  if (no_rhs) rhs = ColMat<T>::Zero(rows, 1);
  const Eigen::Index nrhs_solve = no_rhs ? 1 : nrhs;
  ColMat<T> x = ColMat<T>::Zero(cols, nrhs_solve);
  Vector s = Vector::Zero(k);
  Eigen::Index rank = 0;
  // Residual sums of squares, only for a full-rank overdetermined problem (as NumPy).
  Vector residuals(0);
  if (k > 0) {
    if (resolved == "lapack") {
#if defined(PEIGEN_LAPACK_ENABLED)
      ColMat<T> work_b = ColMat<T>::Zero(std::max(rows, cols), nrhs_solve);
      work_b.topRows(rows) = rhs;
      lapack_int lrank = 0;
      lapack_int info = 0;
      {
        py::gil_scoped_release release;
        info = lapack_gelsd(m, work_b, s, rcond, lrank);
      }
      if (info > 0) raise_linalg_error("SVD did not converge in linear least squares");
      if (info < 0) {
        throw std::runtime_error("LAPACK " + lname<T>("dgelsd", "zgelsd") + " failed with info=" +
                                 std::to_string(info));
      }
      x = work_b.topRows(cols);
      rank = lrank;
      // With full column rank and m > n, rows n..m-1 of B hold the residual components.
      if (rank == cols && rows > cols) residuals = work_b.bottomRows(rows - cols).colwise().squaredNorm().transpose();
#endif
    } else {
      py::gil_scoped_release release;
      Eigen::BDCSVD<ColMat<T>, Eigen::ComputeThinU | Eigen::ComputeThinV> svd(m);
      s = svd.singularValues();
      const double cutoff = rcond * s[0];
      while (rank < k && s[rank] > cutoff) ++rank;
      const ColMat<T> y = (svd.matrixU().leftCols(rank).adjoint() * rhs).array().colwise() /
                          s.head(rank).array().template cast<T>();
      x.noalias() = svd.matrixV().leftCols(rank) * y;
      if (rank == cols && rows > cols) residuals = (rhs - m * x).colwise().squaredNorm().transpose();
    }
  } else if (rank == cols && rows > cols) {
    residuals = rhs.colwise().squaredNorm().transpose();  // n == 0: x is empty, the residual is b
  }
  if (no_rhs) {
    x.resize(cols, 0);
    residuals.resize(0);
  }
  return py::make_tuple(assign_to_output(x), vector_to_numpy(residuals), static_cast<std::int64_t>(rank),
                        vector_to_numpy(s));
}

// Eigenvalues (and right eigenvectors) of a general square matrix, as numpy.linalg.eig: complex
// arrays (the Python layer converts the real-input case, which returns real arrays when every
// eigenvalue is real). Eigenvectors have unit 2-norm.
py::object core_eig_real(const ArrayIn<double> &a, bool eigenvectors, const std::string &method) {
  ColMatrix m = dense_col_for_factorization(a, "a");
  require_square(m, "eig");
  const std::string resolved = resolve_lapack_eigen_method(method, "eig");
  require_finite(m, "a");
  const Eigen::Index n = m.rows();
  Eigen::VectorXcd w(n);
  Eigen::MatrixXcd v;
  if (n > 0) {
    if (resolved == "lapack") {
#if defined(PEIGEN_LAPACK_ENABLED)
      const char jobvl = 'N';
      const char jobvr = eigenvectors ? 'V' : 'N';
      const lapack_int ln = static_cast<lapack_int>(n);
      const lapack_int lda = static_cast<lapack_int>(m.outerStride());
      Vector wr(n), wi(n);
      ColMatrix vr(eigenvectors ? n : 1, eigenvectors ? n : 1);
      const lapack_int ldvr = static_cast<lapack_int>(vr.rows());
      const lapack_int ldvl = 1;
      double vl_dummy = 0.0;
      lapack_int info = 0;
      {
        py::gil_scoped_release release;
        auto *geev = &dgeev_;
        std::unique_lock<std::mutex> classic_lock;
#if defined(__APPLE__) && defined(PEIGEN_ACCELERATE_LAPACK)
        // Accelerate's classic dgeev_ is not thread safe (see lapack_decls.h). Before macOS 13.3,
        // which has only that one, run it on one thread at a time.
        if (&dgeev_newlapack != nullptr) {
          geev = &dgeev_newlapack;
        } else {
          static std::mutex classic_dgeev_mutex;
          classic_lock = std::unique_lock<std::mutex>(classic_dgeev_mutex);
        }
#endif
        lapack_int lwork = -1;
        double query = 0.0;
        geev(&jobvl, &jobvr, &ln, m.data(), &lda, wr.data(), wi.data(), &vl_dummy, &ldvl, vr.data(), &ldvr, &query,
             &lwork, &info, 1, 1);
        if (info == 0) {
          lwork = lwork_from(query);
          std::vector<double> work(static_cast<std::size_t>(lwork));
          geev(&jobvl, &jobvr, &ln, m.data(), &lda, wr.data(), wi.data(), &vl_dummy, &ldvl, vr.data(), &ldvr,
               work.data(), &lwork, &info, 1, 1);
        }
      }
      if (info > 0) raise_linalg_error("eigenvalues did not converge");
      if (info < 0) throw std::runtime_error("LAPACK dgeev failed with info=" + std::to_string(info));
      for (Eigen::Index j = 0; j < n; ++j) w[j] = {wr[j], wi[j]};
      if (eigenvectors) {
        // A complex conjugate pair (j, j+1) is stored as vr[:, j] +/- i vr[:, j+1].
        v.resize(n, n);
        for (Eigen::Index j = 0; j < n; ++j) {
          if (wi[j] != 0.0 && j + 1 < n) {
            v.col(j).real() = vr.col(j);
            v.col(j).imag() = vr.col(j + 1);
            v.col(j + 1) = v.col(j).conjugate();
            ++j;
          } else {
            v.col(j).real() = vr.col(j);
            v.col(j).imag().setZero();
          }
        }
      }
#endif
    } else {
      bool ok = false;
      {
        py::gil_scoped_release release;
        Eigen::EigenSolver<ColMatrix> es(m, eigenvectors);
        ok = es.info() == Eigen::Success;
        if (ok) {
          w = es.eigenvalues();
          if (eigenvectors) v = es.eigenvectors();
        }
      }
      if (!ok) raise_linalg_error("eigenvalues did not converge");
    }
  }
  const bool real = (w.imag().array() == 0.0).all();
  py::object values = real ? py::object(vector_to_numpy(w.real())) : py::object(vector_to_numpy(w));
  if (!eigenvectors) return values;
  if (n == 0) v.resize(0, 0);
  py::object vectors = real ? py::object(assign_to_output(v.real())) : py::object(assign_to_output(v));
  return py::make_tuple(values, vectors);
}

py::object core_eig_complex(const ArrayIn<cdouble> &a, bool eigenvectors, const std::string &method) {
  ColMat<cdouble> m = dense_col_for_factorization(a, "a");
  require_square(m, "eig");
  const std::string resolved = resolve_lapack_eigen_method(method, "eig");
  require_finite(m, "a");
  const Eigen::Index n = m.rows();
  Eigen::VectorXcd w(n);
  ColMat<cdouble> v;
  if (n > 0) {
    if (resolved == "lapack") {
#if defined(PEIGEN_LAPACK_ENABLED)
      const char jobvl = 'N';
      const char jobvr = eigenvectors ? 'V' : 'N';
      const lapack_int ln = static_cast<lapack_int>(n);
      const lapack_int lda = static_cast<lapack_int>(m.outerStride());
      v.resize(eigenvectors ? n : 1, eigenvectors ? n : 1);
      const lapack_int ldvr = static_cast<lapack_int>(v.rows());
      const lapack_int ldvl = 1;
      cdouble vl_dummy = 0.0;
      std::vector<double> rwork(static_cast<std::size_t>(2 * n));
      lapack_int info = 0;
      // Accelerate's classic zgeev_, not PEIGEN_ZLAPACK: it is faster than the newer one (about 20%
      // at n = 500) and, unlike the classic dgeev_, safe to call from several threads at once.
      {
        py::gil_scoped_release release;
        lapack_int lwork = -1;
        cdouble query = 0.0;
        zgeev_(&jobvl, &jobvr, &ln, m.data(), &lda, w.data(), &vl_dummy, &ldvl, v.data(), &ldvr, &query, &lwork,
               rwork.data(), &info, 1, 1);
        if (info == 0) {
          lwork = lwork_from(query);
          std::vector<cdouble> work(static_cast<std::size_t>(lwork));
          zgeev_(&jobvl, &jobvr, &ln, m.data(), &lda, w.data(), &vl_dummy, &ldvl, v.data(), &ldvr, work.data(),
                 &lwork, rwork.data(), &info, 1, 1);
        }
      }
      if (info > 0) raise_linalg_error("eigenvalues did not converge");
      if (info < 0) throw std::runtime_error("LAPACK zgeev failed with info=" + std::to_string(info));
#endif
    } else {
      bool ok = false;
      {
        py::gil_scoped_release release;
        Eigen::ComplexEigenSolver<ColMat<cdouble>> es(m, eigenvectors);
        ok = es.info() == Eigen::Success;
        if (ok) {
          w = es.eigenvalues();
          if (eigenvectors) v = es.eigenvectors();
        }
      }
      if (!ok) raise_linalg_error("eigenvalues did not converge");
    }
  }
  if (!eigenvectors) return vector_to_numpy(w);
  if (n == 0) v.resize(0, 0);
  return py::make_tuple(vector_to_numpy(w), assign_to_output(v));
}

// ---------------------------------------------------------------------------------------------
// Reusable factorizations (decomp.LU, decomp.Cholesky)
// ---------------------------------------------------------------------------------------------

template <typename T>
class DenseLU {
 public:
  DenseLU(const ArrayIn<T> &a, const std::string &method) : f_(lu_factor(dense_col_for_factorization(a, "a"), method)) {}

  py::array_t<T> solve(const ArrayIn<T> &b) const {
    const Eigen::Index n = f_.lu.rows();
    if (n != f_.lu.cols()) throw py::value_error("solve requires the LU factors of a square matrix");
    std::unique_ptr<RowMat<T>> owned_b;
    const Eigen::Ref<const RowMat<T>> rhs = dense_row_ref(b, "b", owned_b);
    if (rhs.rows() != n) throw py::value_error("factorized matrix and rhs shape mismatch");
    if ((f_.lu.diagonal().array() == T(0)).any()) raise_linalg_error("singular matrix");
    ColMat<T> x(n, rhs.cols());
    {
      py::gil_scoped_release release;
      for (Eigen::Index i = 0; i < n; ++i) x.row(i) = rhs.row(f_.perm[static_cast<std::size_t>(i)]);
      f_.lu.template triangularView<Eigen::UnitLower>().solveInPlace(x);
      f_.lu.template triangularView<Eigen::Upper>().solveInPlace(x);
    }
    return assign_to_output(x);
  }

  py::tuple slogdet() const {
    require_square(f_.lu, "slogdet");
    const auto res = lu_slogdet(f_);
    return py::make_tuple(res.first, res.second);
  }

  T det() const {
    require_square(f_.lu, "det");
    return lu_det(f_);
  }

  py::tuple factors(bool permute_l, bool p_indices) const { return lu_to_python(f_, permute_l, p_indices); }
  py::array_t<T> l() const { return lu_l_to_numpy(f_); }
  py::array_t<T> u() const { return lu_u_to_numpy(f_); }
  py::array_t<std::int64_t> p() const { return lu_p_indices(f_); }
  Eigen::Index rows() const { return f_.lu.rows(); }
  Eigen::Index cols() const { return f_.lu.cols(); }

 private:
  LuFactors<T> f_;
};

template <typename T>
class DenseCholesky {
 public:
  DenseCholesky(const ArrayIn<T> &a, bool upper, const std::string &method)
      : factor_(cholesky_factor(dense_col_for_factorization(a, "a"), upper, method)), upper_(upper) {}

  py::array_t<T> solve(const ArrayIn<T> &b) const {
    std::unique_ptr<RowMat<T>> owned_b;
    const Eigen::Ref<const RowMat<T>> rhs = dense_row_ref(b, "b", owned_b);
    if (rhs.rows() != factor_.rows()) throw py::value_error("factorized matrix and rhs shape mismatch");
    ColMat<T> x = rhs;
    {
      py::gil_scoped_release release;
      if (upper_) {
        factor_.template triangularView<Eigen::Upper>().adjoint().solveInPlace(x);
        factor_.template triangularView<Eigen::Upper>().solveInPlace(x);
      } else {
        factor_.template triangularView<Eigen::Lower>().solveInPlace(x);
        factor_.template triangularView<Eigen::Lower>().adjoint().solveInPlace(x);
      }
    }
    return assign_to_output(x);
  }

  // The factor's diagonal is real and positive, so log(det(a)) is real.
  double logdet() const { return 2.0 * factor_.diagonal().real().array().log().sum(); }
  py::array_t<T> factor() const { return assign_to_output(factor_); }
  bool upper() const { return upper_; }
  Eigen::Index n() const { return factor_.rows(); }

 private:
  ColMat<T> factor_;
  bool upper_;
};

template <typename T>
void register_dense_lu(py::module_ &m, const char *name) {
  py::class_<DenseLU<T>>(m, name)
      .def(py::init<const ArrayIn<T> &, const std::string &>(), py::arg("a").noconvert(), py::arg("method") = "auto")
      .def("solve", &DenseLU<T>::solve, py::arg("b").noconvert())
      .def("slogdet", &DenseLU<T>::slogdet)
      .def("det", &DenseLU<T>::det)
      .def("factors", &DenseLU<T>::factors, py::arg("permute_l") = false, py::arg("p_indices") = false)
      .def("l", &DenseLU<T>::l)
      .def("u", &DenseLU<T>::u)
      .def("p", &DenseLU<T>::p)
      .def_property_readonly("shape", [](const DenseLU<T> &self) { return py::make_tuple(self.rows(), self.cols()); });
}

template <typename T>
void register_dense_cholesky(py::module_ &m, const char *name) {
  py::class_<DenseCholesky<T>>(m, name)
      .def(py::init<const ArrayIn<T> &, bool, const std::string &>(), py::arg("a").noconvert(), py::arg("upper") = false,
           py::arg("method") = "auto")
      .def("solve", &DenseCholesky<T>::solve, py::arg("b").noconvert())
      .def("logdet", &DenseCholesky<T>::logdet)
      .def("factor", &DenseCholesky<T>::factor)
      .def_property_readonly("upper", &DenseCholesky<T>::upper)
      .def_property_readonly("shape", [](const DenseCholesky<T> &self) { return py::make_tuple(self.n(), self.n()); });
}

}  // namespace

// Registers each routine twice, for float64 and complex128 arrays. The array arguments are
// noconvert: pybind11's second, converting pass over the overloads (taken when another argument,
// such as an int for a bool flag, needs a conversion) would otherwise let the float64 overload
// cast a complex array to real. The Python layer passes exactly float64 or complex128.
#define PEIGEN_DEF_REAL_AND_COMPLEX(name, fn, ...)  \
  m.def(name, &fn<double>, __VA_ARGS__);            \
  m.def(name, &fn<cdouble>, __VA_ARGS__)

void register_dense(py::module_ &m) {
  py::register_local_exception_translator([](std::exception_ptr p) {
    try {
      if (p) std::rethrow_exception(p);
    } catch (const LinAlgFailure &e) {
      const py::object exc = py::module_::import("numpy.linalg").attr("LinAlgError");
      PyErr_SetString(exc.ptr(), e.what());
    }
  });

  PEIGEN_DEF_REAL_AND_COMPLEX("matmul", core_matmul, py::arg("a").noconvert(), py::arg("b").noconvert());
  PEIGEN_DEF_REAL_AND_COMPLEX("solve", core_solve, py::arg("a").noconvert(), py::arg("b").noconvert(), py::arg("method") = "auto");
  PEIGEN_DEF_REAL_AND_COMPLEX("solve_upper_triangular", core_solve_upper_triangular, py::arg("r").noconvert(),
                              py::arg("b").noconvert());
  PEIGEN_DEF_REAL_AND_COMPLEX("qr", core_qr, py::arg("a").noconvert(), py::arg("mode") = "reduced");
  PEIGEN_DEF_REAL_AND_COMPLEX("svd", core_svd, py::arg("a").noconvert(), py::arg("full_matrices") = false,
                              py::arg("method") = "auto");
  PEIGEN_DEF_REAL_AND_COMPLEX("svd_compute", core_svd_compute, py::arg("a").noconvert(), py::arg("full_matrices") = false,
                              py::arg("method") = "auto");
  PEIGEN_DEF_REAL_AND_COMPLEX("eigh", core_eigh, py::arg("a").noconvert(), py::arg("lower") = true,
                              py::arg("eigenvectors") = true, py::arg("method") = "auto");
  PEIGEN_DEF_REAL_AND_COMPLEX("eigh_generalized", core_eigh_generalized, py::arg("a").noconvert(),
                              py::arg("b").noconvert(), py::arg("lower") = true, py::arg("eigenvectors") = true,
                              py::arg("type") = 1, py::arg("method") = "auto");
  PEIGEN_DEF_REAL_AND_COMPLEX("eigh_compute", core_eigh_compute, py::arg("a").noconvert(), py::arg("lower") = true,
                              py::arg("method") = "auto");
  m.def("norm", &core_norm, py::arg("a").noconvert());
  PEIGEN_DEF_REAL_AND_COMPLEX("cholesky", core_cholesky, py::arg("a").noconvert(), py::arg("upper") = false,
                              py::arg("method") = "auto");
  PEIGEN_DEF_REAL_AND_COMPLEX("lu", core_lu, py::arg("a").noconvert(), py::arg("permute_l") = false,
                              py::arg("p_indices") = false, py::arg("method") = "auto");
  PEIGEN_DEF_REAL_AND_COMPLEX("det", core_det, py::arg("a").noconvert(), py::arg("method") = "auto");
  PEIGEN_DEF_REAL_AND_COMPLEX("slogdet", core_slogdet, py::arg("a").noconvert(), py::arg("method") = "auto");
  PEIGEN_DEF_REAL_AND_COMPLEX("inv", core_inv, py::arg("a").noconvert(), py::arg("method") = "auto");
  PEIGEN_DEF_REAL_AND_COMPLEX("lstsq", core_lstsq, py::arg("a").noconvert(), py::arg("b").noconvert(), py::arg("rcond"),
                              py::arg("method") = "auto");
  m.def("eig", &core_eig_real, py::arg("a").noconvert(), py::arg("eigenvectors") = true, py::arg("method") = "auto");
  m.def("eig", &core_eig_complex, py::arg("a").noconvert(), py::arg("eigenvectors") = true, py::arg("method") = "auto");

  register_dense_lu<double>(m, "DenseLU");
  register_dense_lu<cdouble>(m, "DenseLUComplex");
  register_dense_cholesky<double>(m, "DenseCholesky");
  register_dense_cholesky<cdouble>(m, "DenseCholeskyComplex");
}
