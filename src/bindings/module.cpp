#include <cmath>
#include <complex>
#include <numeric>
#include <random>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <limits>
#include <algorithm>
#include <array>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/IterativeLinearSolvers>
#include <Eigen/Sparse>
#include <Eigen/SparseLU>

#if defined(PEIGEN_LAPACK_ENABLED)
#include "lapack_decls.h"
#endif

namespace py = pybind11;

#ifndef PEIGEN_PROJECT_VERSION
#define PEIGEN_PROJECT_VERSION "unknown"
#endif
#ifndef PEIGEN_BUILD_TYPE
#define PEIGEN_BUILD_TYPE "unknown"
#endif
#ifndef PEIGEN_BLAS_BACKEND
#define PEIGEN_BLAS_BACKEND "unknown"
#endif
#ifndef PEIGEN_LAPACK_BACKEND
#define PEIGEN_LAPACK_BACKEND "none"
#endif
#ifndef PEIGEN_OPENMP_ENABLED
#define PEIGEN_OPENMP_ENABLED 0
#endif

using RowMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using ColMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;
using Vector = Eigen::Matrix<double, Eigen::Dynamic, 1>;
using Sparse = Eigen::SparseMatrix<double, Eigen::ColMajor, int>;

struct SvdFactors {
  ColMatrix u;
  Eigen::VectorXd s;
  ColMatrix vt;
};

static void validate_2d(const py::array &arr, const std::string &name) {
  if (arr.ndim() != 2) {
    throw py::value_error(name + " must be a 2D array");
  }
}

[[noreturn]] static void raise_linalg_error(const std::string &msg) {
  const py::object exc = py::module_::import("numpy.linalg").attr("LinAlgError");
  PyErr_SetString(exc.ptr(), msg.c_str());
  throw py::error_already_set();
}

static bool is_c_contiguous(const py::array &arr) {
  return arr.strides(0) == static_cast<ssize_t>(arr.itemsize() * arr.shape(1)) &&
         arr.strides(1) == static_cast<ssize_t>(arr.itemsize());
}

static bool is_f_contiguous(const py::array &arr) {
  return arr.strides(0) == static_cast<ssize_t>(arr.itemsize()) &&
         arr.strides(1) == static_cast<ssize_t>(arr.itemsize() * arr.shape(0));
}

static Eigen::Ref<const RowMatrix> dense_row_ref(const py::array_t<double, py::array::forcecast> &arr,
                                                 const std::string &name,
                                                 std::unique_ptr<RowMatrix> &storage) {
  validate_2d(arr, name);
  const Eigen::Index rows = arr.shape(0);
  const Eigen::Index cols = arr.shape(1);

  if (is_c_contiguous(arr)) {
    const auto *data = static_cast<const double *>(arr.data());
    return Eigen::Map<const RowMatrix>(data, rows, cols);
  }

  storage = std::make_unique<RowMatrix>(rows, cols);
  Eigen::Map<RowMatrix> dst(storage->data(), rows, cols);

  if (is_f_contiguous(arr)) {
    const auto *data = static_cast<const double *>(arr.data());
    const Eigen::Map<const ColMatrix> src(data, rows, cols);
    dst = src;
  } else {
    const auto buf = arr.unchecked<2>();
    for (Eigen::Index i = 0; i < rows; ++i) {
      for (Eigen::Index j = 0; j < cols; ++j) {
        dst(i, j) = buf(i, j);
      }
    }
  }

  return *storage;
}

static ColMatrix dense_col_for_factorization(const py::array_t<double, py::array::forcecast> &arr,
                                             const std::string &name) {
  validate_2d(arr, name);
  const Eigen::Index rows = arr.shape(0);
  const Eigen::Index cols = arr.shape(1);

  if (is_f_contiguous(arr)) {
    const auto *data = static_cast<const double *>(arr.data());
    const Eigen::Map<const ColMatrix> mapped(data, rows, cols);
    return ColMatrix(mapped);
  }

  if (is_c_contiguous(arr)) {
    const auto *data = static_cast<const double *>(arr.data());
    const Eigen::Map<const RowMatrix> mapped(data, rows, cols);
    ColMatrix out(rows, cols);
    out = mapped;
    return out;
  }

  ColMatrix out(rows, cols);
  const auto buf = arr.unchecked<2>();
  for (Eigen::Index i = 0; i < rows; ++i) {
    for (Eigen::Index j = 0; j < cols; ++j) {
      out(i, j) = buf(i, j);
    }
  }
  return out;
}

static py::array_t<double> make_output_array(Eigen::Index rows, Eigen::Index cols) {
  return py::array_t<double>({rows, cols});
}

template <typename Derived>
static py::array_t<double> assign_to_output(const Eigen::DenseBase<Derived> &expr) {
  py::array_t<double> arr = make_output_array(expr.rows(), expr.cols());
  Eigen::Map<RowMatrix> out(arr.mutable_data(), expr.rows(), expr.cols());
  out = expr;
  return arr;
}

static py::array_t<double> vector_to_numpy(const Eigen::VectorXd &v) {
  py::array_t<double> arr(static_cast<py::ssize_t>(v.size()));
  std::memcpy(arr.mutable_data(), v.data(), sizeof(double) * static_cast<size_t>(v.size()));
  return arr;
}

static std::string resolve_svd_method(const std::string &method) {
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

static SvdFactors compute_svd_bdcsvd(const ColMatrix &matrix, bool full_matrices) {
  if (full_matrices) {
    Eigen::BDCSVD<ColMatrix, Eigen::ComputeFullU | Eigen::ComputeFullV> svd(matrix);
    if (svd.info() != Eigen::Success) {
      throw std::runtime_error("BDCSVD failed");
    }
    SvdFactors out;
    out.u = svd.matrixU();
    out.s = svd.singularValues();
    out.vt = svd.matrixV().adjoint();
    return out;
  }

  Eigen::BDCSVD<ColMatrix, Eigen::ComputeThinU | Eigen::ComputeThinV> svd(matrix);
  if (svd.info() != Eigen::Success) {
    throw std::runtime_error("BDCSVD failed");
  }

  SvdFactors out;
  out.u = svd.matrixU();
  out.s = svd.singularValues();
  out.vt = svd.matrixV().adjoint();
  return out;
}

#if defined(PEIGEN_LAPACK_ENABLED)
static SvdFactors compute_svd_lapack(ColMatrix matrix, bool full_matrices) {
  lapack_int m = static_cast<lapack_int>(matrix.rows());
  lapack_int n = static_cast<lapack_int>(matrix.cols());
  const lapack_int k = std::min(m, n);
  char jobz = full_matrices ? 'A' : 'S';

  SvdFactors out;
  out.s = Eigen::VectorXd::Zero(k);

  const lapack_int u_cols = (jobz == 'A') ? m : k;
  const lapack_int vt_rows = (jobz == 'A') ? n : k;
  out.u = ColMatrix::Zero(m, u_cols);
  ColMatrix vt = ColMatrix::Zero(vt_rows, n);

  lapack_int lda = static_cast<lapack_int>(matrix.outerStride());
  lapack_int ldu = static_cast<lapack_int>(out.u.outerStride());
  lapack_int ldvt = static_cast<lapack_int>(vt.outerStride());
  lapack_int lwork = -1;
  double work_query = 0.0;
  lapack_int info = 0;
  std::vector<lapack_int> iwork(static_cast<std::size_t>(8) * static_cast<std::size_t>(k));

  dgesdd_(&jobz, &m, &n, matrix.data(), &lda, out.s.data(), out.u.data(), &ldu, vt.data(), &ldvt,
                   &work_query, &lwork, iwork.data(), &info, 1);
  if (info != 0) {
    throw std::runtime_error("LAPACK dgesdd workspace query failed with info=" + std::to_string(info));
  }

  lwork = static_cast<lapack_int>(work_query);
  std::vector<double> work(static_cast<std::size_t>(lwork));

  dgesdd_(&jobz, &m, &n, matrix.data(), &lda, out.s.data(), out.u.data(), &ldu, vt.data(), &ldvt,
                   work.data(), &lwork, iwork.data(), &info, 1);
  if (info != 0) {
    throw std::runtime_error("LAPACK dgesdd failed with info=" + std::to_string(info));
  }

  out.vt = vt;
  return out;
}
#endif

static SvdFactors compute_svd(const ColMatrix &matrix, bool full_matrices, const std::string &method) {
  const std::string resolved = resolve_svd_method(method);
  if (resolved == "lapack") {
#if defined(PEIGEN_LAPACK_ENABLED)
    return compute_svd_lapack(matrix, full_matrices);
#else
    throw py::value_error("LAPACK SVD requested but LAPACK is unavailable in this build");
#endif
  }
  return compute_svd_bdcsvd(matrix, full_matrices);
}

struct EighFactors {
  Eigen::VectorXd w;
  ColMatrix v;
};

static std::string resolve_eigh_method(const std::string &method) {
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

static std::string resolve_lapack_eigen_method(const std::string &method, const char *routine) {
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
      throw py::value_error(std::string("LAPACK ") + routine +
                            " requested but this build was compiled without LAPACK support");
    }
#endif
    return method;
  }
  throw py::value_error("method must be one of: auto, eigen, lapack");
}

static ColMatrix dense_col_from_row_ref(const Eigen::Ref<const RowMatrix> &rhs) {
  ColMatrix out(rhs.rows(), rhs.cols());
  out = rhs;
  return out;
}

static EighFactors compute_eigh_eigen(const ColMatrix &matrix, bool lower, bool eigenvectors) {
  const unsigned options = eigenvectors ? Eigen::ComputeEigenvectors : Eigen::EigenvaluesOnly;
  Eigen::SelfAdjointEigenSolver<ColMatrix> solver;
  if (lower) {
    solver.compute(matrix, options);
  } else {
    solver.compute(matrix.selfadjointView<Eigen::Upper>(), options);
  }

  if (solver.info() != Eigen::Success) {
    throw std::runtime_error("SelfAdjointEigenSolver failed");
  }

  EighFactors out;
  out.w = solver.eigenvalues();
  if (eigenvectors) {
    out.v = solver.eigenvectors();
  }
  return out;
}

#if defined(PEIGEN_LAPACK_ENABLED)
static void lapack_dsyev_values(ColMatrix &matrix, bool lower, Eigen::VectorXd &w) {
  lapack_int n = static_cast<lapack_int>(matrix.rows());
  char jobz = 'N';
  char uplo = lower ? 'L' : 'U';
  lapack_int lda = static_cast<lapack_int>(matrix.outerStride());
  lapack_int lwork = -1;
  lapack_int info = 0;
  double work_query = 0.0;

  dsyev_(&jobz, &uplo, &n, matrix.data(), &lda, w.data(), &work_query, &lwork, &info, 1, 1);
  if (info != 0) {
    throw std::runtime_error("LAPACK dsyev workspace query failed with info=" + std::to_string(info));
  }

  lwork = static_cast<lapack_int>(work_query);
  std::vector<double> work(static_cast<std::size_t>(lwork));

  dsyev_(&jobz, &uplo, &n, matrix.data(), &lda, w.data(), work.data(), &lwork, &info, 1, 1);
  if (info != 0) {
    throw std::runtime_error("LAPACK dsyev failed with info=" + std::to_string(info));
  }
}

static bool lapack_dsyevr_values(ColMatrix &matrix, bool lower, Eigen::VectorXd &w) {
  lapack_int n = static_cast<lapack_int>(matrix.rows());
  char jobz = 'N';
  char range = 'A';
  char uplo = lower ? 'L' : 'U';
  lapack_int lda = static_cast<lapack_int>(matrix.outerStride());
  double vl = 0.0;
  double vu = 0.0;
  lapack_int il = 1;
  lapack_int iu = n;
  double abstol = 0.0;
  lapack_int m = 0;
  lapack_int ldz = 1;
  lapack_int lwork = -1;
  lapack_int liwork = -1;
  lapack_int info = 0;
  double work_query = 0.0;
  lapack_int iwork_query = 0;

  dsyevr_(&jobz, &range, &uplo, &n, matrix.data(), &lda, &vl, &vu, &il, &iu, &abstol, &m, w.data(),
                   nullptr, &ldz, nullptr, &work_query, &lwork, &iwork_query, &liwork, &info, 1, 1, 1);
  if (info != 0) {
    return false;
  }

  lwork = static_cast<lapack_int>(work_query);
  liwork = iwork_query;
  std::vector<double> work(static_cast<std::size_t>(lwork));
  std::vector<lapack_int> iwork(static_cast<std::size_t>(liwork));

  dsyevr_(&jobz, &range, &uplo, &n, matrix.data(), &lda, &vl, &vu, &il, &iu, &abstol, &m, w.data(),
                   nullptr, &ldz, nullptr, work.data(), &lwork, iwork.data(), &liwork, &info, 1, 1, 1);
  if (info != 0 || m != n) {
    return false;
  }
  return true;
}

static EighFactors compute_eigh_lapack_vals(ColMatrix matrix, bool lower) {
  if (matrix.rows() != matrix.cols()) {
    throw py::value_error("eigh requires square matrix");
  }

  const lapack_int n = static_cast<lapack_int>(matrix.rows());
  EighFactors out;
  out.w = Eigen::VectorXd::Zero(n);

  if (!lapack_dsyevr_values(matrix, lower, out.w)) {
    lapack_dsyev_values(matrix, lower, out.w);
  }
  return out;
}

static EighFactors compute_eigh_lapack(ColMatrix matrix, bool lower, bool eigenvectors) {
  if (matrix.rows() != matrix.cols()) {
    throw py::value_error("eigh requires square matrix");
  }

  if (!eigenvectors) {
    return compute_eigh_lapack_vals(matrix, lower);
  }

  lapack_int n = static_cast<lapack_int>(matrix.rows());
  char jobz = 'V';
  char uplo = lower ? 'L' : 'U';
  lapack_int lda = static_cast<lapack_int>(matrix.outerStride());
  lapack_int lwork = -1;
  lapack_int liwork = -1;
  double work_query = 0.0;
  lapack_int iwork_query = 0;
  lapack_int info = 0;

  EighFactors out;
  out.w = Eigen::VectorXd::Zero(n);

  dsyevd_(&jobz, &uplo, &n, matrix.data(), &lda, out.w.data(), &work_query, &lwork, &iwork_query,
                   &liwork, &info, 1, 1);
  if (info != 0) {
    throw std::runtime_error("LAPACK dsyevd workspace query failed with info=" + std::to_string(info));
  }

  lwork = static_cast<lapack_int>(work_query);
  liwork = iwork_query;
  std::vector<double> work(static_cast<std::size_t>(lwork));
  std::vector<lapack_int> iwork(static_cast<std::size_t>(liwork));

  dsyevd_(&jobz, &uplo, &n, matrix.data(), &lda, out.w.data(), work.data(), &lwork, iwork.data(), &liwork,
                   &info, 1, 1);
  if (info != 0) {
    throw std::runtime_error("LAPACK dsyevd failed with info=" + std::to_string(info));
  }

  out.v = std::move(matrix);
  return out;
}
#endif

static EighFactors compute_eigh(const ColMatrix &matrix, bool lower, bool eigenvectors,
                                const std::string &method) {
  const std::string resolved = resolve_eigh_method(method);
  if (resolved == "lapack") {
#if defined(PEIGEN_LAPACK_ENABLED)
    return compute_eigh_lapack(matrix, lower, eigenvectors);
#else
    throw py::value_error("LAPACK eigh requested but LAPACK is unavailable in this build");
#endif
  }
  return compute_eigh_eigen(matrix, lower, eigenvectors);
}

static py::tuple svd_to_python(const SvdFactors &factors) {
  return py::make_tuple(assign_to_output(factors.u), vector_to_numpy(factors.s), assign_to_output(factors.vt));
}

// Zero-copy (when possible) view of a SciPy sparse matrix as an Eigen CSC map.
//
// The Eigen::Map points into the three arrays below, so the view must own them: when SciPy stores
// indices as int64 or data as anything other than float64, the forcecast produces fresh
// converted arrays whose only reference is held here.
struct SparseCscView {
  py::object owner;
  py::array_t<int, py::array::c_style | py::array::forcecast> indptr;
  py::array_t<int, py::array::c_style | py::array::forcecast> indices;
  py::array_t<double, py::array::c_style | py::array::forcecast> data;
  Eigen::Map<const Sparse> mat;

  SparseCscView(py::object owner_, py::array_t<int, py::array::c_style | py::array::forcecast> indptr_,
                py::array_t<int, py::array::c_style | py::array::forcecast> indices_,
                py::array_t<double, py::array::c_style | py::array::forcecast> data_, int rows, int cols,
                int nnz)
      : owner(std::move(owner_)),
        indptr(std::move(indptr_)),
        indices(std::move(indices_)),
        data(std::move(data_)),
        mat(rows, cols, nnz, indptr.data(), indices.data(), data.data()) {}

  SparseCscView(const SparseCscView &) = delete;
  SparseCscView &operator=(const SparseCscView &) = delete;
};

static int checked_int32(py::handle value, const char *what) {
  const long long v = value.cast<long long>();
  if (v < 0 || v > static_cast<long long>(std::numeric_limits<int>::max())) {
    throw py::value_error(std::string("sparse matrix ") + what +
                          " exceeds the 32-bit index range supported by pEigen");
  }
  return static_cast<int>(v);
}

using IndexArray = py::array_t<int, py::array::c_style | py::array::forcecast>;
using DataArray = py::array_t<double, py::array::c_style | py::array::forcecast>;

// A SciPy sparse matrix in compressed form (CSC, or CSR when allowed), canonical (sorted,
// duplicate-free), with int32 indices and float64 values. The arrays alias the SciPy matrix when
// no conversion was needed.
struct CompressedView {
  py::object owner;
  IndexArray indptr;
  IndexArray indices;
  DataArray data;
  int rows = 0;
  int cols = 0;
  int nnz = 0;
  bool csr = false;
};

static CompressedView map_sparse_compressed(py::object matrix_obj, bool allow_csr) {
  py::module_ scipy_sparse = py::module_::import("scipy.sparse");

  py::object obj;
  if (!scipy_sparse.attr("issparse")(matrix_obj).cast<bool>()) {
    obj = scipy_sparse.attr("csc_matrix")(matrix_obj);
  } else {
    const auto format = matrix_obj.attr("format").cast<std::string>();
    if (format == "csc" || (allow_csr && format == "csr")) {
      obj = matrix_obj;
    } else {
      obj = matrix_obj.attr(allow_csr ? "tocsr" : "tocsc")();
    }
  }
  const bool csr = obj.attr("format").cast<std::string>() == "csr";

  const py::object dtype = obj.attr("dtype");
  if (dtype.attr("kind").cast<std::string>() == "c") {
    throw py::type_error("complex sparse matrices are not supported; pEigen operates on real float64 data");
  }

  // Eigen requires sorted, duplicate-free inner indices. Canonicalize a copy so the caller's
  // matrix is never mutated.
  if (!obj.attr("has_canonical_format").cast<bool>()) {
    obj = obj.attr("copy")();
    obj.attr("sum_duplicates")();
  }

  const auto shape = obj.attr("shape").cast<py::tuple>();
  CompressedView v;
  v.rows = checked_int32(shape[0], "row count");
  v.cols = checked_int32(shape[1], "column count");
  v.nnz = checked_int32(obj.attr("nnz"), "nonzero count");
  v.csr = csr;

  // Index values are bounded by the shape and nnz checked above, so narrowing to int32 is lossless.
  v.indptr = IndexArray::ensure(obj.attr("indptr"));
  v.indices = IndexArray::ensure(obj.attr("indices"));
  v.data = DataArray::ensure(obj.attr("data"));
  if (!v.indptr || !v.indices || !v.data) {
    throw py::type_error("sparse matrix index/data arrays could not be converted to int32/float64");
  }
  v.owner = std::move(obj);
  return v;
}

static std::unique_ptr<SparseCscView> map_sparse_csc(py::object matrix_obj) {
  CompressedView v = map_sparse_compressed(std::move(matrix_obj), /*allow_csr=*/false);
  return std::make_unique<SparseCscView>(std::move(v.owner), std::move(v.indptr), std::move(v.indices),
                                         std::move(v.data), v.rows, v.cols, v.nnz);
}

static py::object to_scipy_csc(const Sparse &mat) {
  py::module_ sparse_mod = py::module_::import("scipy.sparse");

  Sparse cpy = mat;
  cpy.makeCompressed();

  py::array_t<double> data(cpy.nonZeros());
  py::array_t<int> indices(cpy.nonZeros());
  py::array_t<int> indptr(cpy.outerSize() + 1);

  std::memcpy(data.mutable_data(), cpy.valuePtr(), sizeof(double) * cpy.nonZeros());
  std::memcpy(indices.mutable_data(), cpy.innerIndexPtr(), sizeof(int) * cpy.nonZeros());
  std::memcpy(indptr.mutable_data(), cpy.outerIndexPtr(), sizeof(int) * (cpy.outerSize() + 1));

  py::tuple shape = py::make_tuple(cpy.rows(), cpy.cols());
  py::tuple args = py::make_tuple(py::make_tuple(data, indices, indptr), shape);
  return sparse_mod.attr("csc_matrix")(*args);
}

static py::array_t<double> core_matmul(const py::array_t<double, py::array::forcecast> &a,
                                       const py::array_t<double, py::array::forcecast> &b) {
  std::unique_ptr<RowMatrix> owned_a;
  std::unique_ptr<RowMatrix> owned_b;
  const Eigen::Ref<const RowMatrix> lhs = dense_row_ref(a, "a", owned_a);
  const Eigen::Ref<const RowMatrix> rhs = dense_row_ref(b, "b", owned_b);

  if (lhs.cols() != rhs.rows()) {
    throw py::value_error("matmul dimension mismatch");
  }

  py::array_t<double> out_arr = make_output_array(lhs.rows(), rhs.cols());
  Eigen::Map<RowMatrix> out(out_arr.mutable_data(), lhs.rows(), rhs.cols());
  out.noalias() = lhs * rhs;
  return out_arr;
}

#if defined(PEIGEN_LAPACK_ENABLED)
static py::array_t<double> solve_lapack(ColMatrix lhs, ColMatrix rhs) {
  lapack_int n = static_cast<lapack_int>(lhs.rows());
  lapack_int nrhs = static_cast<lapack_int>(rhs.cols());
  lapack_int lda = static_cast<lapack_int>(lhs.outerStride());
  lapack_int ldb = static_cast<lapack_int>(rhs.outerStride());
  lapack_int info = 0;
  std::vector<lapack_int> ipiv(static_cast<std::size_t>(n));

  dgesv_(&n, &nrhs, lhs.data(), &lda, ipiv.data(), rhs.data(), &ldb, &info);
  if (info != 0) {
    throw py::value_error("matrix is singular or ill-conditioned");
  }
  return assign_to_output(rhs);
}
#endif

static double core_norm(const py::array_t<double, py::array::forcecast> &a) {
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

static py::array_t<double> core_solve(const py::array_t<double, py::array::forcecast> &a,
                                      const py::array_t<double, py::array::forcecast> &b,
                                      const std::string &method) {
  const ColMatrix lhs = dense_col_for_factorization(a, "a");
  std::unique_ptr<RowMatrix> owned_b;
  const Eigen::Ref<const RowMatrix> rhs = dense_row_ref(b, "b", owned_b);

  if (lhs.rows() != lhs.cols()) {
    throw py::value_error("a must be square");
  }
  if (lhs.rows() != rhs.rows()) {
    throw py::value_error("a and b shape mismatch");
  }

  const std::string resolved = resolve_lapack_eigen_method(method, "solve");
  if (resolved == "lapack") {
#if defined(PEIGEN_LAPACK_ENABLED)
    return solve_lapack(lhs, dense_col_from_row_ref(rhs));
#else
    throw py::value_error("LAPACK solve requested but LAPACK is unavailable in this build");
#endif
  }

  Eigen::PartialPivLU<ColMatrix> lu(lhs);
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

  ColMatrix rhs_col = dense_col_from_row_ref(rhs);
  return assign_to_output(lu.solve(rhs_col));
}

static py::tuple core_qr(const py::array_t<double, py::array::forcecast> &a,
                         const std::string &mode) {
  const ColMatrix m = dense_col_for_factorization(a, "a");
  Eigen::HouseholderQR<ColMatrix> qr(m);

  const int rows = static_cast<int>(m.rows());
  const int cols = static_cast<int>(m.cols());
  const int k = std::min(rows, cols);
  const ColMatrix r_full = qr.matrixQR().template triangularView<Eigen::Upper>();

  if (mode == "reduced") {
    const ColMatrix q_thin = qr.householderQ() * ColMatrix::Identity(rows, k);
    return py::make_tuple(assign_to_output(q_thin), assign_to_output(r_full.topRows(k)));
  }
  if (mode == "complete") {
    const ColMatrix q_full = qr.householderQ() * ColMatrix::Identity(rows, rows);
    return py::make_tuple(assign_to_output(q_full), assign_to_output(r_full));
  }

  throw py::value_error("mode must be 'reduced' or 'complete'");
}

static py::tuple core_svd(const py::array_t<double, py::array::forcecast> &a,
                          bool full_matrices,
                          const std::string &method) {
  const ColMatrix matrix = dense_col_for_factorization(a, "a");
  return svd_to_python(compute_svd(matrix, full_matrices, method));
}

static double core_svd_compute(const py::array_t<double, py::array::forcecast> &a,
                               bool full_matrices,
                               const std::string &method) {
  const ColMatrix matrix = dense_col_for_factorization(a, "a");
  const SvdFactors factors = compute_svd(matrix, full_matrices, method);
  return factors.s.sum();
}

static py::object core_eigh(const py::array_t<double, py::array::forcecast> &a, bool lower, bool eigenvectors,
                            const std::string &method) {
  const ColMatrix m = dense_col_for_factorization(a, "a");
  if (m.rows() != m.cols()) {
    throw py::value_error("eigh requires square matrix");
  }

  const EighFactors factors = compute_eigh(m, lower, eigenvectors, method);
  if (eigenvectors) {
    return py::make_tuple(vector_to_numpy(factors.w), assign_to_output(factors.v));
  }
  return vector_to_numpy(factors.w);
}

static double core_eigh_compute(const py::array_t<double, py::array::forcecast> &a, bool lower,
                                const std::string &method) {
  const ColMatrix m = dense_col_for_factorization(a, "a");
  if (m.rows() != m.cols()) {
    throw py::value_error("eigh requires square matrix");
  }

  const EighFactors factors = compute_eigh(m, lower, false, method);
  return factors.w.sum();
}

// ---------------------------------------------------------------------------------------------
// Dense factorizations: Cholesky, LU, determinants, inverse, least squares, general eigenproblem
// ---------------------------------------------------------------------------------------------

static void require_square(const ColMatrix &m, const char *routine) {
  if (m.rows() != m.cols()) {
    throw py::value_error(std::string(routine) + " requires a square matrix");
  }
}

static void require_finite(const ColMatrix &m, const char *what) {
  if (!m.allFinite()) {
    raise_linalg_error(std::string(what) + " must not contain infs or NaNs");
  }
}

// Cholesky factor of a symmetric positive definite matrix: lower L with A = L L^T, read from the
// lower triangle (upper = false), or upper U with A = U^T U, read from the upper triangle.
static ColMatrix cholesky_factor(ColMatrix m, bool upper, const std::string &method) {
  require_square(m, "cholesky");
  const std::string resolved = resolve_lapack_eigen_method(method, "cholesky");
  if (m.rows() == 0) return m;
  if (resolved == "lapack") {
#if defined(PEIGEN_LAPACK_ENABLED)
    const char uplo = upper ? 'U' : 'L';
    const lapack_int n = static_cast<lapack_int>(m.rows());
    const lapack_int lda = static_cast<lapack_int>(m.outerStride());
    lapack_int info = 0;
    {
      py::gil_scoped_release release;
      dpotrf_(&uplo, &n, m.data(), &lda, &info, 1);
    }
    if (info > 0) {
      raise_linalg_error("matrix is not positive definite (leading minor " + std::to_string(info) +
                         " is not positive)");
    }
    if (info < 0) throw std::runtime_error("LAPACK dpotrf failed with info=" + std::to_string(info));
    if (upper) {
      m.triangularView<Eigen::StrictlyLower>().setZero();
    } else {
      m.triangularView<Eigen::StrictlyUpper>().setZero();
    }
    // Reference LAPACK rejects a NaN pivot, but OpenBLAS's dpotrf lets it through.
    if (!m.allFinite()) raise_linalg_error("matrix is not positive definite");
    return m;
#endif
  }
  ColMatrix out;
  bool ok = false;
  {
    py::gil_scoped_release release;
    if (upper) {
      Eigen::LLT<ColMatrix, Eigen::Upper> llt(m);
      ok = llt.info() == Eigen::Success;
      if (ok) out = llt.matrixU();
    } else {
      Eigen::LLT<ColMatrix, Eigen::Lower> llt(m);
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
struct LuFactors {
  ColMatrix lu;
  std::vector<int> perm;
  int parity = 1;  // sign of the row permutation
};

static LuFactors lu_factor(ColMatrix m, const std::string &method) {
  const std::string resolved = resolve_lapack_eigen_method(method, "lu");
  const Eigen::Index rows = m.rows();
  const Eigen::Index cols = m.cols();
  const Eigen::Index k = std::min(rows, cols);
  LuFactors out;
  out.perm.resize(static_cast<std::size_t>(rows));
  std::iota(out.perm.begin(), out.perm.end(), 0);
  if (k == 0) {
    out.lu = std::move(m);
    return out;
  }
  py::gil_scoped_release release;
  if (resolved == "lapack") {
#if defined(PEIGEN_LAPACK_ENABLED)
    const lapack_int lm = static_cast<lapack_int>(rows);
    const lapack_int ln = static_cast<lapack_int>(cols);
    const lapack_int lda = static_cast<lapack_int>(m.outerStride());
    std::vector<lapack_int> ipiv(static_cast<std::size_t>(k));
    lapack_int info = 0;
    // info > 0 flags an exactly zero pivot; the factorization is still complete.
    dgetrf_(&lm, &ln, m.data(), &lda, ipiv.data(), &info);
    if (info < 0) throw std::runtime_error("LAPACK dgetrf failed with info=" + std::to_string(info));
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
    Eigen::PartialPivLU<ColMatrix> lu(m);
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
    const double pivot = m(j, j);
    if (pivot != 0.0) m.col(j).tail(rows - j - 1) /= pivot;
    m.bottomRightCorner(rows - j - 1, cols - j - 1).noalias() -=
        m.col(j).tail(rows - j - 1) * m.row(j).tail(cols - j - 1);
  }
  out.lu = std::move(m);
  return out;
}

static std::pair<double, double> lu_slogdet(const LuFactors &f) {
  double sign = f.parity;
  double logabs = 0.0;
  for (Eigen::Index i = 0; i < f.lu.rows(); ++i) {
    const double d = f.lu(i, i);
    if (d == 0.0) return {0.0, -std::numeric_limits<double>::infinity()};
    if (d < 0.0) sign = -sign;
    logabs += std::log(std::abs(d));
  }
  return {sign, logabs};
}

static double lu_det(const LuFactors &f) {
  double det = f.parity;
  for (Eigen::Index i = 0; i < f.lu.rows(); ++i) det *= f.lu(i, i);
  return det;
}

// L (rows x k, unit lower) and U (k x cols, upper) written straight into row-major NumPy arrays,
// one pass over the packed factor each.
static py::array_t<double> lu_l_to_numpy(const LuFactors &f) {
  const Eigen::Index rows = f.lu.rows();
  const Eigen::Index k = std::min(rows, f.lu.cols());
  py::array_t<double> arr = make_output_array(rows, k);
  Eigen::Map<RowMatrix> l(arr.mutable_data(), rows, k);
  l = f.lu.leftCols(k).triangularView<Eigen::StrictlyLower>();
  l.diagonal().setOnes();
  return arr;
}

static py::array_t<double> lu_u_to_numpy(const LuFactors &f) {
  const Eigen::Index cols = f.lu.cols();
  const Eigen::Index k = std::min(f.lu.rows(), cols);
  py::array_t<double> arr = make_output_array(k, cols);
  Eigen::Map<RowMatrix>(arr.mutable_data(), k, cols) = f.lu.topRows(k).triangularView<Eigen::Upper>();
  return arr;
}

static py::tuple lu_to_python(const LuFactors &f, bool permute_l, bool p_indices) {
  const Eigen::Index rows = f.lu.rows();
  if (permute_l) {
    // P L, with P[perm[i], i] = 1: row perm[i] of P L is row i of L.
    const Eigen::Index k = std::min(rows, f.lu.cols());
    py::array_t<double> arr = make_output_array(rows, k);
    Eigen::Map<RowMatrix> pl(arr.mutable_data(), rows, k);
    for (Eigen::Index i = 0; i < rows; ++i) {
      auto row = pl.row(f.perm[static_cast<std::size_t>(i)]);
      const Eigen::Index d = std::min(i, k);
      row.head(d) = f.lu.row(i).head(d);
      if (i < k) {
        row[i] = 1.0;
        row.tail(k - i - 1).setZero();
      }
    }
    return py::make_tuple(arr, lu_u_to_numpy(f));
  }
  if (p_indices) {
    // SciPy's convention: A = L[p] @ U, so p is the inverse of perm.
    py::array_t<std::int64_t> p(static_cast<py::ssize_t>(rows));
    auto *pd = p.mutable_data();
    for (Eigen::Index i = 0; i < rows; ++i) pd[f.perm[static_cast<std::size_t>(i)]] = i;
    return py::make_tuple(p, lu_l_to_numpy(f), lu_u_to_numpy(f));
  }
  py::array_t<double> pm = make_output_array(rows, rows);
  double *pd = pm.mutable_data();
  std::fill_n(pd, rows * rows, 0.0);
  for (Eigen::Index i = 0; i < rows; ++i) pd[f.perm[static_cast<std::size_t>(i)] * rows + i] = 1.0;
  return py::make_tuple(pm, lu_l_to_numpy(f), lu_u_to_numpy(f));
}

static py::tuple core_cholesky(const py::array_t<double, py::array::forcecast> &a, bool upper,
                               const std::string &method) {
  return py::make_tuple(assign_to_output(cholesky_factor(dense_col_for_factorization(a, "a"), upper, method)));
}

static py::tuple core_lu(const py::array_t<double, py::array::forcecast> &a, bool permute_l, bool p_indices,
                         const std::string &method) {
  return lu_to_python(lu_factor(dense_col_for_factorization(a, "a"), method), permute_l, p_indices);
}

static py::tuple core_slogdet(const py::array_t<double, py::array::forcecast> &a, const std::string &method) {
  ColMatrix m = dense_col_for_factorization(a, "a");
  require_square(m, "slogdet");
  const auto res = lu_slogdet(lu_factor(std::move(m), method));
  return py::make_tuple(res.first, res.second);
}

static double core_det(const py::array_t<double, py::array::forcecast> &a, const std::string &method) {
  ColMatrix m = dense_col_for_factorization(a, "a");
  require_square(m, "det");
  return lu_det(lu_factor(std::move(m), method));
}

static py::array_t<double> core_inv(const py::array_t<double, py::array::forcecast> &a, const std::string &method) {
  ColMatrix m = dense_col_for_factorization(a, "a");
  require_square(m, "inv");
  const std::string resolved = resolve_lapack_eigen_method(method, "inv");
  const Eigen::Index n = m.rows();
  if (n == 0) return assign_to_output(m);
  if (resolved == "lapack") {
#if defined(PEIGEN_LAPACK_ENABLED)
    const lapack_int ln = static_cast<lapack_int>(n);
    const lapack_int lda = static_cast<lapack_int>(m.outerStride());
    std::vector<lapack_int> ipiv(static_cast<std::size_t>(n));
    lapack_int info = 0;
    {
      py::gil_scoped_release release;
      dgetrf_(&ln, &ln, m.data(), &lda, ipiv.data(), &info);
      if (info == 0) {
        lapack_int lwork = -1;
        double query = 0.0;
        dgetri_(&ln, m.data(), &lda, ipiv.data(), &query, &lwork, &info);
        lwork = std::max<lapack_int>(1, static_cast<lapack_int>(query));
        std::vector<double> work(static_cast<std::size_t>(lwork));
        dgetri_(&ln, m.data(), &lda, ipiv.data(), work.data(), &lwork, &info);
      }
    }
    if (info > 0) raise_linalg_error("singular matrix");
    if (info < 0) throw std::runtime_error("LAPACK dgetrf/dgetri failed with info=" + std::to_string(info));
    return assign_to_output(m);
#endif
  }
  ColMatrix out;
  bool singular = false;
  {
    py::gil_scoped_release release;
    Eigen::PartialPivLU<ColMatrix> lu(m);
    // As numpy.linalg.inv (and LAPACK dgetri): only an exactly zero pivot counts as singular.
    singular = (lu.matrixLU().diagonal().array() == 0.0).any();
    if (!singular) out = lu.inverse();
  }
  if (singular) raise_linalg_error("singular matrix");
  return assign_to_output(out);
}

// Minimum-norm least squares via the SVD, as numpy.linalg.lstsq: returns (x, residuals, rank, s).
// Singular values <= rcond * max(s) are treated as zero; rcond < 0 means machine precision.
static py::tuple core_lstsq(const py::array_t<double, py::array::forcecast> &a,
                            const py::array_t<double, py::array::forcecast> &b, double rcond,
                            const std::string &method) {
  ColMatrix m = dense_col_for_factorization(a, "a");
  ColMatrix rhs = dense_col_for_factorization(b, "b");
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
  if (no_rhs) rhs = ColMatrix::Zero(rows, 1);
  const Eigen::Index nrhs_solve = no_rhs ? 1 : nrhs;
  ColMatrix x = ColMatrix::Zero(cols, nrhs_solve);
  Vector s = Vector::Zero(k);
  Eigen::Index rank = 0;
  // Residual sums of squares, only for a full-rank overdetermined problem (as NumPy).
  Vector residuals(0);
  if (k > 0) {
    if (resolved == "lapack") {
#if defined(PEIGEN_LAPACK_ENABLED)
      const lapack_int lm = static_cast<lapack_int>(rows);
      const lapack_int ln = static_cast<lapack_int>(cols);
      const lapack_int lk = static_cast<lapack_int>(nrhs_solve);
      const lapack_int lda = static_cast<lapack_int>(m.outerStride());
      ColMatrix work_b = ColMatrix::Zero(std::max(rows, cols), nrhs_solve);
      work_b.topRows(rows) = rhs;
      const lapack_int ldb = static_cast<lapack_int>(work_b.outerStride());
      lapack_int lrank = 0;
      lapack_int info = 0;
      auto *gelsd = &dgelsd_;
#if defined(__APPLE__) && defined(PEIGEN_ACCELERATE_LAPACK)
      if (&dgelsd_newlapack != nullptr) gelsd = &dgelsd_newlapack;
#endif
      {
        py::gil_scoped_release release;
        lapack_int lwork = -1;
        double query = 0.0;
        lapack_int iquery = 0;
        gelsd(&lm, &ln, &lk, m.data(), &lda, work_b.data(), &ldb, s.data(), &rcond, &lrank, &query, &lwork,
                &iquery, &info);
        if (info == 0) {
          lwork = std::max<lapack_int>(1, static_cast<lapack_int>(query));
          std::vector<double> work(static_cast<std::size_t>(lwork));
          std::vector<lapack_int> iwork(static_cast<std::size_t>(std::max<lapack_int>(1, iquery)));
          gelsd(&lm, &ln, &lk, m.data(), &lda, work_b.data(), &ldb, s.data(), &rcond, &lrank, work.data(),
                  &lwork, iwork.data(), &info);
        }
      }
      if (info > 0) raise_linalg_error("SVD did not converge in linear least squares");
      if (info < 0) throw std::runtime_error("LAPACK dgelsd failed with info=" + std::to_string(info));
      x = work_b.topRows(cols);
      rank = lrank;
      // With full column rank and m > n, rows n..m-1 of B hold the residual components.
      if (rank == cols && rows > cols) residuals = work_b.bottomRows(rows - cols).colwise().squaredNorm().transpose();
#endif
    } else {
      py::gil_scoped_release release;
      Eigen::BDCSVD<ColMatrix, Eigen::ComputeThinU | Eigen::ComputeThinV> svd(m);
      s = svd.singularValues();
      const double cutoff = rcond * s[0];
      while (rank < k && s[rank] > cutoff) ++rank;
      const ColMatrix y = (svd.matrixU().leftCols(rank).transpose() * rhs).array().colwise() /
                          s.head(rank).array();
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

using ComplexRowMatrix = Eigen::Matrix<std::complex<double>, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

static py::array_t<std::complex<double>> complex_matrix_to_numpy(const Eigen::MatrixXcd &m) {
  py::array_t<std::complex<double>> arr({m.rows(), m.cols()});
  Eigen::Map<ComplexRowMatrix>(arr.mutable_data(), m.rows(), m.cols()) = m;
  return arr;
}

static py::array_t<std::complex<double>> complex_vector_to_numpy(const Eigen::VectorXcd &v) {
  py::array_t<std::complex<double>> arr(static_cast<py::ssize_t>(v.size()));
  std::copy(v.data(), v.data() + v.size(), arr.mutable_data());
  return arr;
}

// Eigenvalues (and right eigenvectors) of a general square matrix, as numpy.linalg.eig: real
// arrays when every eigenvalue is real, complex otherwise. Eigenvectors have unit 2-norm.
static py::object core_eig(const py::array_t<double, py::array::forcecast> &a, bool eigenvectors,
                           const std::string &method) {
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
        lapack_int lwork = -1;
        double query = 0.0;
        dgeev_(&jobvl, &jobvr, &ln, m.data(), &lda, wr.data(), wi.data(), &vl_dummy, &ldvl, vr.data(), &ldvr,
               &query, &lwork, &info, 1, 1);
        if (info == 0) {
          lwork = std::max<lapack_int>(1, static_cast<lapack_int>(query));
          std::vector<double> work(static_cast<std::size_t>(lwork));
          dgeev_(&jobvl, &jobvr, &ln, m.data(), &lda, wr.data(), wi.data(), &vl_dummy, &ldvl, vr.data(), &ldvr,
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
  py::object values = real ? py::object(vector_to_numpy(w.real())) : py::object(complex_vector_to_numpy(w));
  if (!eigenvectors) return values;
  if (n == 0) v.resize(0, 0);
  py::object vectors =
      real ? py::object(assign_to_output(ColMatrix(v.real()))) : py::object(complex_matrix_to_numpy(v));
  return py::make_tuple(values, vectors);
}

// Reusable dense LU factorization (decomp.LU).
class DenseLU {
 public:
  DenseLU(const py::array_t<double, py::array::forcecast> &a, const std::string &method)
      : f_(lu_factor(dense_col_for_factorization(a, "a"), method)) {}

  py::array_t<double> solve(const py::array_t<double, py::array::forcecast> &b) const {
    const Eigen::Index n = f_.lu.rows();
    if (n != f_.lu.cols()) throw py::value_error("solve requires the LU factors of a square matrix");
    std::unique_ptr<RowMatrix> owned_b;
    const Eigen::Ref<const RowMatrix> rhs = dense_row_ref(b, "b", owned_b);
    if (rhs.rows() != n) throw py::value_error("factorized matrix and rhs shape mismatch");
    if ((f_.lu.diagonal().array() == 0.0).any()) raise_linalg_error("singular matrix");
    ColMatrix x(n, rhs.cols());
    {
      py::gil_scoped_release release;
      for (Eigen::Index i = 0; i < n; ++i) x.row(i) = rhs.row(f_.perm[static_cast<std::size_t>(i)]);
      f_.lu.triangularView<Eigen::UnitLower>().solveInPlace(x);
      f_.lu.triangularView<Eigen::Upper>().solveInPlace(x);
    }
    return assign_to_output(x);
  }

  py::tuple slogdet() const {
    require_square(f_.lu, "slogdet");
    const auto res = lu_slogdet(f_);
    return py::make_tuple(res.first, res.second);
  }

  double det() const {
    require_square(f_.lu, "det");
    return lu_det(f_);
  }

  py::tuple factors(bool permute_l, bool p_indices) const { return lu_to_python(f_, permute_l, p_indices); }
  py::array_t<double> l() const { return lu_l_to_numpy(f_); }
  py::array_t<double> u() const { return lu_u_to_numpy(f_); }
  py::array_t<std::int64_t> p() const {
    const Eigen::Index rows = f_.lu.rows();
    py::array_t<std::int64_t> out(static_cast<py::ssize_t>(rows));
    auto *pd = out.mutable_data();
    for (Eigen::Index i = 0; i < rows; ++i) pd[f_.perm[static_cast<std::size_t>(i)]] = i;
    return out;
  }
  Eigen::Index rows() const { return f_.lu.rows(); }
  Eigen::Index cols() const { return f_.lu.cols(); }

 private:
  LuFactors f_;
};

// Reusable dense Cholesky factorization (decomp.Cholesky).
class DenseCholesky {
 public:
  DenseCholesky(const py::array_t<double, py::array::forcecast> &a, bool upper, const std::string &method)
      : factor_(cholesky_factor(dense_col_for_factorization(a, "a"), upper, method)), upper_(upper) {}

  py::array_t<double> solve(const py::array_t<double, py::array::forcecast> &b) const {
    std::unique_ptr<RowMatrix> owned_b;
    const Eigen::Ref<const RowMatrix> rhs = dense_row_ref(b, "b", owned_b);
    if (rhs.rows() != factor_.rows()) throw py::value_error("factorized matrix and rhs shape mismatch");
    ColMatrix x = rhs;
    {
      py::gil_scoped_release release;
      if (upper_) {
        factor_.triangularView<Eigen::Upper>().transpose().solveInPlace(x);
        factor_.triangularView<Eigen::Upper>().solveInPlace(x);
      } else {
        factor_.triangularView<Eigen::Lower>().solveInPlace(x);
        factor_.triangularView<Eigen::Lower>().transpose().solveInPlace(x);
      }
    }
    return assign_to_output(x);
  }

  double logdet() const { return 2.0 * factor_.diagonal().array().log().sum(); }
  py::array_t<double> factor() const { return assign_to_output(factor_); }
  bool upper() const { return upper_; }
  Eigen::Index n() const { return factor_.rows(); }

 private:
  ColMatrix factor_;
  bool upper_;
};

class SparseFactorized {
 public:
  explicit SparseFactorized(const Sparse &a) : lu_(std::make_unique<Eigen::SparseLU<Sparse>>()) {
    lu_->analyzePattern(a);
    lu_->factorize(a);
    if (lu_->info() != Eigen::Success) {
      throw std::runtime_error("sparse factorization failed");
    }
  }

  py::array_t<double> solve(const py::array_t<double, py::array::forcecast> &b) const {
    std::unique_ptr<RowMatrix> owned_b;
    const Eigen::Ref<const RowMatrix> rhs = dense_row_ref(b, "b", owned_b);
    if (rhs.rows() != lu_->rows()) {
      throw py::value_error("factorized matrix and rhs shape mismatch");
    }

    py::array_t<double> out_arr = make_output_array(rhs.rows(), rhs.cols());
    Eigen::Map<RowMatrix> out(out_arr.mutable_data(), rhs.rows(), rhs.cols());
    for (int col = 0; col < rhs.cols(); ++col) {
      out.col(col) = lu_->solve(rhs.col(col));
      if (lu_->info() != Eigen::Success) {
        throw std::runtime_error("SparseLU solve failed");
      }
    }
    return out_arr;
  }

  Eigen::Index rows() const { return lu_->rows(); }
  Eigen::Index cols() const { return lu_->cols(); }

 private:
  std::unique_ptr<Eigen::SparseLU<Sparse>> lu_;
};

// ---------------------------------------------------------------------------------------------
// Sparse Cholesky (SimplicialLDLT / SimplicialLLT)
// ---------------------------------------------------------------------------------------------

// Type-erased interface over the (simplicial LDLT | simplicial LLT | multifrontal LDLT) x
// (AMD | natural) Eigen solver instantiations.
class CholeskyBackend {
 public:
  virtual ~CholeskyBackend() = default;
  virtual void analyze(const Sparse &a) = 0;
  virtual void factorize(const Sparse &a, double shift) = 0;
  virtual Eigen::ComputationInfo info() const = 0;
  // Solve A x = b for all columns of b at once; writes x (row-major, same shape as b) into out.
  virtual void solve_into(const Eigen::Ref<const RowMatrix> &b, double *out) const = 0;
  virtual std::pair<double, double> slogdet() const = 0;
  virtual Eigen::Index factor_nnz() const = 0;
  // (positive, negative, zero) pivot counts: the inertia of the factorized matrix by Sylvester's law.
  virtual std::array<Eigen::Index, 3> inertia() const = 0;
  // The factors, in pivot order: A[p][:, p] = L D L^T for the shifted matrix, with p = pivot_order().
  // L is lower triangular with its diagonal stored (unit for LDLT); D is diagonal, or block diagonal
  // with 2x2 blocks for multifrontal LDLT, and the identity for LLT.
  virtual Sparse factor_L() const = 0;
  virtual Sparse factor_D() const = 0;
  // p[k] is the row of the (shifted) input matrix that became pivot k.
  virtual Eigen::VectorXi pivot_order() const = 0;
};

static Eigen::VectorXi pivot_order_from(const Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int> &pinv,
                                        Eigen::Index n) {
  // Eigen stores an empty permutation for the identity (natural ordering).
  if (pinv.size() == 0) return Eigen::VectorXi::LinSpaced(n, 0, static_cast<int>(n - 1));
  return pinv.indices();
}

static Sparse diagonal_sparse(const Vector &d) {
  Sparse out(d.size(), d.size());
  out.reserve(Eigen::VectorXi::Constant(d.size(), 1));
  for (Eigen::Index i = 0; i < d.size(); ++i) out.insert(i, i) = d[i];
  out.makeCompressed();
  return out;
}

template <typename Solver, bool IsLDLT>
class CholeskyBackendImpl final : public CholeskyBackend {
 public:
  void analyze(const Sparse &a) override { solver_.analyzePattern(a); }

  void factorize(const Sparse &a, double shift) override {
    solver_.setShift(shift);
    solver_.factorize(a);
  }

  Eigen::ComputationInfo info() const override { return solver_.info(); }

  // Blocked multi-RHS solve. Eigen's built-in solve handles one column at a time, re-reading the
  // whole factor per RHS. Keeping the RHS block row-major lets each nonzero L(i, j) update a
  // contiguous row of k values, so L is streamed once regardless of k.
  //
  // Factor layout (Eigen SimplicialCholesky): L is column-major; for LLT the diagonal is the first
  // entry of each column, for LDLT L is unit-lower (diagonal not stored) and D is kept separately.
  void solve_into(const Eigen::Ref<const RowMatrix> &b, double *out) const override {
    const auto &L = solver_.matrixL().nestedExpression();
    const Eigen::Index n = L.rows();
    const Eigen::Index k = b.cols();
    const auto &perm = solver_.permutationP();
    const bool permuted = perm.size() > 0;

    // x = P b   (Eigen convention: (P b)[perm[i]] = b[i])
    std::vector<double> x(static_cast<std::size_t>(n * k));
    for (Eigen::Index i = 0; i < n; ++i) {
      const Eigen::Index dst = permuted ? perm.indices()[i] : i;
      std::copy_n(&b(i, 0), k, &x[static_cast<std::size_t>(dst * k)]);
    }

    // Raw CSC access (columns may be uncompressed: use innerNonZeroPtr when present).
    const int *Lp = L.outerIndexPtr();
    const int *Lnz = L.innerNonZeroPtr();
    const int *Li = L.innerIndexPtr();
    const double *Lx = L.valuePtr();
    auto col_end = [&](Eigen::Index j) -> int { return Lnz ? Lp[j] + Lnz[j] : Lp[j + 1]; };

    // Reciprocal diagonal: D^{-1} for LDLT, diag(L)^{-1} for LLT (computed off the critical path).
    Vector inv_diag(n);
    if constexpr (IsLDLT) {
      inv_diag = solver_.vectorD().cwiseInverse();
    } else {
      for (Eigen::Index j = 0; j < n; ++j) inv_diag[j] = 1.0 / Lx[Lp[j]];
    }
    constexpr int skip_diag = IsLDLT ? 0 : 1;  // LLT stores the diagonal first in each column
    double *X = x.data();

    if (k == 1) {
      // Forward: L y = x
      for (Eigen::Index j = 0; j < n; ++j) {
        if constexpr (!IsLDLT) X[j] *= inv_diag[j];
        const double xj = X[j];
        if (xj != 0.0) {
          for (int p = Lp[j] + skip_diag, e = col_end(j); p < e; ++p) X[Li[p]] -= Lx[p] * xj;
        }
      }
      if constexpr (IsLDLT) {
        for (Eigen::Index j = 0; j < n; ++j) X[j] *= inv_diag[j];
      }
      // Backward: L^T z = y
      for (Eigen::Index j = n - 1; j >= 0; --j) {
        double acc = X[j];
        for (int p = Lp[j] + skip_diag, e = col_end(j); p < e; ++p) acc -= Lx[p] * X[Li[p]];
        if constexpr (!IsLDLT) acc *= inv_diag[j];
        X[j] = acc;
      }
    } else {
      // Forward: L y = x (column-oriented: scatter column j into later rows).
      for (Eigen::Index j = 0; j < n; ++j) {
        double *xj = X + j * k;
        if constexpr (!IsLDLT) {
          const double inv = inv_diag[j];
          for (Eigen::Index c = 0; c < k; ++c) xj[c] *= inv;
        }
        for (int p = Lp[j] + skip_diag, e = col_end(j); p < e; ++p) {
          const double v = Lx[p];
          double *xi = X + static_cast<Eigen::Index>(Li[p]) * k;
          for (Eigen::Index c = 0; c < k; ++c) xi[c] -= v * xj[c];
        }
      }
      if constexpr (IsLDLT) {
        for (Eigen::Index j = 0; j < n; ++j) {
          const double inv = inv_diag[j];
          double *xj = X + j * k;
          for (Eigen::Index c = 0; c < k; ++c) xj[c] *= inv;
        }
      }
      // Backward: L^T z = y (row j of L^T is column j of L: gather from later rows).
      for (Eigen::Index j = n - 1; j >= 0; --j) {
        double *xj = X + j * k;
        for (int p = Lp[j] + skip_diag, e = col_end(j); p < e; ++p) {
          const double v = Lx[p];
          const double *xi = X + static_cast<Eigen::Index>(Li[p]) * k;
          for (Eigen::Index c = 0; c < k; ++c) xj[c] -= v * xi[c];
        }
        if constexpr (!IsLDLT) {
          const double inv = inv_diag[j];
          for (Eigen::Index c = 0; c < k; ++c) xj[c] *= inv;
        }
      }
    }

    // out = P^{-1} z   (out[i] = z[perm[i]])
    for (Eigen::Index i = 0; i < n; ++i) {
      const Eigen::Index src = permuted ? perm.indices()[i] : i;
      std::copy_n(X + src * k, k, out + i * k);
    }
  }

  // (sign, log|det|) of the factorized matrix, as numpy.linalg.slogdet. The fill-reducing
  // permutation is symmetric (P A P^T), so it does not change the determinant.
  std::pair<double, double> slogdet() const override {
    if constexpr (IsLDLT) {
      const Vector d = solver_.vectorD();
      double sign = 1.0;
      double logabs = 0.0;
      for (Eigen::Index i = 0; i < d.size(); ++i) {
        if (d[i] == 0.0) {
          return {0.0, -std::numeric_limits<double>::infinity()};
        }
        if (d[i] < 0.0) {
          sign = -sign;
        }
        logabs += std::log(std::abs(d[i]));
      }
      return {sign, logabs};
    } else {
      const Vector diag = solver_.matrixL().nestedExpression().diagonal();
      return {1.0, 2.0 * diag.array().log().sum()};
    }
  }

  Eigen::Index factor_nnz() const override { return solver_.matrixL().nestedExpression().nonZeros(); }

  Sparse factor_L() const override {
    Sparse L = solver_.matrixL().nestedExpression();
    if constexpr (IsLDLT) {
      // SimplicialLDLT stores L strictly lower; its unit diagonal is implicit.
      Sparse identity(L.rows(), L.cols());
      identity.setIdentity();
      L = L + identity;
    }
    L.makeCompressed();
    return L;
  }

  Sparse factor_D() const override {
    if constexpr (IsLDLT) {
      return diagonal_sparse(solver_.vectorD());
    } else {
      return diagonal_sparse(Vector::Ones(solver_.rows()));
    }
  }

  Eigen::VectorXi pivot_order() const override {
    return pivot_order_from(solver_.permutationPinv(), solver_.rows());
  }

  std::array<Eigen::Index, 3> inertia() const override {
    const Eigen::Index n = solver_.rows();
    if constexpr (IsLDLT) {
      const Vector d = solver_.vectorD();
      const Eigen::Index pos = (d.array() > 0.0).count();
      const Eigen::Index neg = (d.array() < 0.0).count();
      return {pos, neg, n - pos - neg};
    } else {
      return {n, 0, 0};  // LLT only succeeds on positive definite input
    }
  }

 private:
  Solver solver_;
};

// The factor of a multifrontal LDLT in supernodal form, for blocked many-RHS solves.
//
// Eigen's MultifrontalLDLT::solve applies large fronts as dense products but solves small fronts
// (most of them, on 2D meshes and graphs) one right-hand side at a time over a column-major X, so
// it re-reads L once per column. Here X is row-major, so every entry L(i, j) updates a contiguous
// row of k values, and large supernodes still go through dense TRSM / GEMM.
//
// The fronts themselves are private to Eigen, so the supernodes are recovered from matrixL(): it
// keeps each front's explicit zeros, so a front's pivot columns form a dense trapezoid, and
// consecutive columns whose row patterns nest (column j+1 = column j without row j) are merged.
// Each supernode is packed as a dense column-major (order x width) block whose first `width` rows
// are its own pivots, which are consecutive in pivot order.
class SupernodalLDLT {
 public:
  template <typename Solver>
  explicit SupernodalLDLT(const Solver &solver) : n_(solver.rows()) {
    const auto &perm = solver.permutationP().indices();
    perm_.assign(perm.data(), perm.data() + n_);
    build_blocks(solver.matrixL());
    build_dinv(solver.vectorD(), solver.subDiagonal());
  }

  // b, out: row-major n x k.
  void solve_into(const Eigen::Ref<const RowMatrix> &b, double *out) const {
    const Eigen::Index k = b.cols();
    // X = P b: (P b)[perm[i]] = b[i]
    RowMatrix X(n_, k);
    for (Eigen::Index i = 0; i < n_; ++i) X.row(perm_[i]) = b.row(i);
    RowMatrix scratch(max_below_, k);
    double *x = X.data();

    // L Y = X
    for (const Super &s : supers_) {
      const double *lv = values_.data() + s.values;
      const int *rows = rows_.data() + s.rows;
      const Eigen::Index m = s.order, c = s.width, below = m - c;
      if (dense(s)) {
        Eigen::Map<const ColMatrix> blk(lv, m, c);
        Eigen::Map<RowMatrix> top(x + s.first * k, c, k);
        blk.topRows(c).triangularView<Eigen::UnitLower>().solveInPlace(top);
        auto t = scratch.topRows(below);
        t.noalias() = blk.bottomRows(below) * top;
        for (Eigen::Index i = 0; i < below; ++i) X.row(rows[c + i]) -= t.row(i);
      } else {
        for (Eigen::Index j = 0; j < c; ++j) {
          const double *xj = x + (s.first + j) * k;
          const double *col = lv + j * m;
          for (Eigen::Index i = j + 1; i < m; ++i) {
            const double v = col[i];
            double *xi = x + static_cast<Eigen::Index>(rows[i]) * k;
            for (Eigen::Index q = 0; q < k; ++q) xi[q] -= v * xj[q];
          }
        }
      }
    }

    // D Z = Y, with 1x1 and 2x2 blocks.
    for (Eigen::Index p = 0; p < n_; ++p) {
      double *xp = x + p * k;
      if (two_by_two_[p]) {
        double *xq = xp + k;
        const double a = dinv_[p], off = dinv_off_[p], d = dinv_[p + 1];
        for (Eigen::Index q = 0; q < k; ++q) {
          const double y1 = xp[q], y2 = xq[q];
          xp[q] = a * y1 + off * y2;
          xq[q] = off * y1 + d * y2;
        }
        ++p;
      } else {
        const double a = dinv_[p];
        for (Eigen::Index q = 0; q < k; ++q) xp[q] *= a;
      }
    }

    // L^T W = Z
    for (auto it = supers_.rbegin(); it != supers_.rend(); ++it) {
      const Super &s = *it;
      const double *lv = values_.data() + s.values;
      const int *rows = rows_.data() + s.rows;
      const Eigen::Index m = s.order, c = s.width, below = m - c;
      if (dense(s)) {
        Eigen::Map<const ColMatrix> blk(lv, m, c);
        Eigen::Map<RowMatrix> top(x + s.first * k, c, k);
        auto g = scratch.topRows(below);
        for (Eigen::Index i = 0; i < below; ++i) g.row(i) = X.row(rows[c + i]);
        top.noalias() -= blk.bottomRows(below).transpose() * g;
        blk.topRows(c).transpose().triangularView<Eigen::UnitUpper>().solveInPlace(top);
      } else {
        for (Eigen::Index j = c - 1; j >= 0; --j) {
          double *xj = x + (s.first + j) * k;
          const double *col = lv + j * m;
          for (Eigen::Index i = j + 1; i < m; ++i) {
            const double v = col[i];
            const double *xi = x + static_cast<Eigen::Index>(rows[i]) * k;
            for (Eigen::Index q = 0; q < k; ++q) xj[q] -= v * xi[q];
          }
        }
      }
    }

    // out = P^{-1} W: out[i] = W[perm[i]]
    for (Eigen::Index i = 0; i < n_; ++i) {
      std::copy_n(x + static_cast<Eigen::Index>(perm_[i]) * k, k, out + i * k);
    }
  }

 private:
  struct Super {
    Eigen::Index first, width, order;
    std::size_t rows, values;
  };

  // Below this block size the dense kernels' call overhead outweighs their speed.
  static constexpr Eigen::Index kDenseMinSize = 1024;
  static bool dense(const Super &s) { return s.width > 1 && s.order * s.width >= kDenseMinSize; }

  void build_blocks(const Sparse &L) {
    const int *lp = L.outerIndexPtr();
    const int *li = L.innerIndexPtr();
    const double *lx = L.valuePtr();
    // L comes from setFromTriplets: compressed, sorted rows, unit diagonal first in each column.
    Eigen::Index j = 0;
    while (j < n_) {
      Eigen::Index width = 1;
      while (j + width < n_) {
        const Eigen::Index prev = j + width - 1, next = j + width;
        const int prev_len = lp[prev + 1] - lp[prev];
        const int next_len = lp[next + 1] - lp[next];
        if (next_len != prev_len - 1 || prev_len < 2 || li[lp[prev] + 1] != next ||
            !std::equal(li + lp[prev] + 1, li + lp[prev + 1], li + lp[next])) {
          break;
        }
        ++width;
      }
      const Eigen::Index order = lp[j + 1] - lp[j];
      Super s{j, width, order, rows_.size(), values_.size()};
      rows_.insert(rows_.end(), li + lp[j], li + lp[j + 1]);
      values_.resize(values_.size() + static_cast<std::size_t>(order * width), 0.0);
      double *blk = values_.data() + s.values;
      for (Eigen::Index c = 0; c < width; ++c) {
        // Column j + c holds rows (j + c, ...) = the supernode's rows from index c on.
        std::copy(lx + lp[j + c], lx + lp[j + c + 1], blk + c * order + c);
      }
      max_below_ = std::max(max_below_, order - width);
      supers_.push_back(s);
      j += width;
    }
  }

  void build_dinv(const Vector &d, const Vector &sub) {
    dinv_.assign(static_cast<std::size_t>(n_), 0.0);
    dinv_off_.assign(static_cast<std::size_t>(n_), 0.0);
    two_by_two_.assign(static_cast<std::size_t>(n_), 0);
    for (Eigen::Index p = 0; p < n_; ++p) {
      if (p + 1 < n_ && sub[p] != 0.0) {
        // Inverse of [[d1, b], [b, d2]], scaled so that the determinant doesn't overflow.
        const double d1 = d[p], d2 = d[p + 1], b = sub[p];
        const double scale = std::max({std::abs(d1), std::abs(d2), std::abs(b)});
        const double a = d1 / scale, c = d2 / scale, bs = b / scale;
        const double det = a * c - bs * bs;
        dinv_[p] = (c / det) / scale;
        dinv_[p + 1] = (a / det) / scale;
        dinv_off_[p] = (-bs / det) / scale;
        two_by_two_[p] = 1;
        ++p;
      } else {
        dinv_[p] = d[p] != 0.0 ? 1.0 / d[p] : 0.0;  // zero pivot: minimum-norm solution, as Eigen
      }
    }
  }

  Eigen::Index n_;
  Eigen::Index max_below_ = 0;
  std::vector<int> perm_;
  std::vector<Super> supers_;
  std::vector<int> rows_;
  std::vector<double> values_;
  std::vector<double> dinv_, dinv_off_;
  std::vector<char> two_by_two_;
};

// Eigen MultifrontalLDLT: dense frontal matrices with level-3 updates and Bunch-Kaufman-style
// 1x1 / 2x2 pivoting, so it also handles symmetric indefinite matrices stably.
//
// It has no setShift(), so the shift is applied to a copy: A + shift * I with an explicit
// diagonal. The identity contributes structural diagonal entries even when shift == 0, so the
// analyzed pattern is the same for every shift and refactorize() can change it freely.
template <typename Ordering>
class MultifrontalBackend final : public CholeskyBackend {
 public:
  using Solver = Eigen::MultifrontalLDLT<Sparse, Eigen::Lower, Ordering>;

  void analyze(const Sparse &a) override {
    identity_.resize(a.rows(), a.cols());
    identity_.setIdentity();
    solver_.analyzePattern(shifted(a, 0.0));
  }

  void factorize(const Sparse &a, double shift) override {
    std::lock_guard<std::mutex> lock(blocked_mutex_);
    blocked_.reset();
    solver_.factorize(shifted(a, shift));
  }

  Eigen::ComputationInfo info() const override { return solver_.info(); }

  // One right-hand side: Eigen's solve (vector kernels on large fronts, no extra memory).
  // Several: the supernodal blocked solve, built from the factor on first use and then kept
  // until the next factorize(). Building it costs about as much as one many-RHS solve and holds
  // a second copy of L.
  void solve_into(const Eigen::Ref<const RowMatrix> &b, double *out) const override {
    if (b.cols() == 1) {
      const Vector x = solver_.solve(Vector(b.col(0)));
      std::copy_n(x.data(), x.size(), out);
      return;
    }
    std::shared_ptr<const SupernodalLDLT> blocked;
    {
      std::lock_guard<std::mutex> lock(blocked_mutex_);
      if (!blocked_) blocked_ = std::make_shared<const SupernodalLDLT>(solver_);
      blocked = blocked_;
    }
    blocked->solve_into(b, out);
  }

  std::pair<double, double> slogdet() const override {
    const double sign = solver_.signDeterminant();
    if (sign == 0.0) return {0.0, -std::numeric_limits<double>::infinity()};
    return {sign, solver_.logAbsDeterminant()};
  }

  Eigen::Index factor_nnz() const override { return solver_.nonZeros(); }

  std::array<Eigen::Index, 3> inertia() const override {
    return {solver_.numPositive(), solver_.numNegative(), solver_.numZero()};
  }

  Sparse factor_L() const override {
    Sparse L = solver_.matrixL();  // unit diagonal stored; keeps the explicit zeros of merged fronts
    L.makeCompressed();
    return L;
  }

  Sparse factor_D() const override {
    const Vector &d = solver_.vectorD();
    const Vector &sub = solver_.subDiagonal();
    const Eigen::Index n = d.size();
    std::vector<Eigen::Triplet<double, int>> entries;
    entries.reserve(static_cast<std::size_t>(n) + 2 * static_cast<std::size_t>((sub.array() != 0.0).count()));
    for (Eigen::Index k = 0; k < n; ++k) {
      entries.emplace_back(static_cast<int>(k), static_cast<int>(k), d[k]);
      if (k + 1 < n && sub[k] != 0.0) {  // pivots k and k+1 form a 2x2 block
        entries.emplace_back(static_cast<int>(k + 1), static_cast<int>(k), sub[k]);
        entries.emplace_back(static_cast<int>(k), static_cast<int>(k + 1), sub[k]);
      }
    }
    Sparse out(n, n);
    out.setFromTriplets(entries.begin(), entries.end());
    return out;
  }

  Eigen::VectorXi pivot_order() const override {
    return pivot_order_from(solver_.permutationPinv(), solver_.rows());
  }

 private:
  Sparse shifted(const Sparse &a, double shift) const {
    Sparse out = a + shift * identity_;
    out.makeCompressed();
    return out;
  }

  Solver solver_;
  Sparse identity_;
  mutable std::mutex blocked_mutex_;
  mutable std::shared_ptr<const SupernodalLDLT> blocked_;
};

static std::unique_ptr<CholeskyBackend> make_cholesky_backend(const std::string &mode, const std::string &ordering) {
  using Amd = Eigen::AMDOrdering<int>;
  using Natural = Eigen::NaturalOrdering<int>;
  if (ordering != "amd" && ordering != "natural") {
    throw py::value_error("ordering must be one of: amd, natural");
  }
  const bool amd = ordering == "amd";
  if (mode == "ldlt") {
    if (amd) return std::make_unique<CholeskyBackendImpl<Eigen::SimplicialLDLT<Sparse, Eigen::Lower, Amd>, true>>();
    return std::make_unique<CholeskyBackendImpl<Eigen::SimplicialLDLT<Sparse, Eigen::Lower, Natural>, true>>();
  }
  if (mode == "llt") {
    if (amd) return std::make_unique<CholeskyBackendImpl<Eigen::SimplicialLLT<Sparse, Eigen::Lower, Amd>, false>>();
    return std::make_unique<CholeskyBackendImpl<Eigen::SimplicialLLT<Sparse, Eigen::Lower, Natural>, false>>();
  }
  if (mode == "multifrontal") {
    if (amd) return std::make_unique<MultifrontalBackend<Amd>>();
    return std::make_unique<MultifrontalBackend<Natural>>();
  }
  throw py::value_error("mode must be one of: ldlt, llt, multifrontal");
}

// Reusable sparse Cholesky factorization of a symmetric matrix (lower triangle referenced).
//
// The symbolic analysis (ordering + elimination tree) is computed once; refactorize() reruns only
// the numeric phase for a matrix with an identical sparsity pattern. Eigen does not verify the
// pattern itself and a mismatch would write past the analyzed storage, so the pattern is stored
// and checked here.
class SparseCholesky {
 public:
  SparseCholesky(py::object a, const std::string &mode, const std::string &ordering, double shift)
      : backend_(make_cholesky_backend(mode, ordering)), mode_(mode), ordering_(ordering) {
    const auto view = map_sparse_csc(std::move(a));
    if (view->mat.rows() != view->mat.cols()) {
      throw py::value_error("cholesky requires a square sparse matrix");
    }
    n_ = view->mat.rows();
    outer_.assign(view->indptr.data(), view->indptr.data() + view->indptr.size());
    inner_.assign(view->indices.data(), view->indices.data() + view->mat.nonZeros());

    const Sparse mat = view->mat;
    backend_->analyze(mat);
    factorize_checked(mat, shift);
  }

  void refactorize(py::object a, std::optional<double> shift) {
    const auto view = map_sparse_csc(std::move(a));
    const auto &m = view->mat;
    const bool same_pattern =
        m.rows() == n_ && m.cols() == n_ && static_cast<std::size_t>(m.nonZeros()) == inner_.size() &&
        std::equal(outer_.begin(), outer_.end(), view->indptr.data()) &&
        std::equal(inner_.begin(), inner_.end(), view->indices.data());
    if (!same_pattern) {
      throw py::value_error(
          "refactorize requires the same sparsity pattern as the original matrix; "
          "create a new factorization with cholesky() instead");
    }
    const Sparse mat = m;
    factorize_checked(mat, shift.value_or(shift_));
  }

  py::array_t<double> solve(const py::array_t<double, py::array::forcecast> &b) const {
    std::unique_ptr<RowMatrix> owned_b;
    const Eigen::Ref<const RowMatrix> rhs = dense_row_ref(b, "b", owned_b);
    if (rhs.rows() != n_) {
      throw py::value_error("factorized matrix and rhs shape mismatch");
    }
    py::array_t<double> out = make_output_array(rhs.rows(), rhs.cols());
    double *out_ptr = out.mutable_data();
    {
      py::gil_scoped_release release;
      backend_->solve_into(rhs, out_ptr);
    }
    return out;
  }

  py::tuple slogdet() const {
    const auto res = backend_->slogdet();
    return py::make_tuple(res.first, res.second);
  }

  Eigen::Index n() const { return n_; }
  Eigen::Index factor_nnz() const { return backend_->factor_nnz(); }
  py::tuple inertia() const {
    const auto in = backend_->inertia();
    return py::make_tuple(in[0], in[1], in[2]);
  }
  py::object factor_L() const { return to_scipy_csc(backend_->factor_L()); }
  py::object factor_D() const { return to_scipy_csc(backend_->factor_D()); }
  py::array_t<std::int64_t> pivot_order() const {
    const Eigen::VectorXi p = backend_->pivot_order();
    py::array_t<std::int64_t> out(p.size());
    std::copy(p.data(), p.data() + p.size(), out.mutable_data());
    return out;
  }
  const std::string &mode() const { return mode_; }
  const std::string &ordering() const { return ordering_; }
  double shift() const { return shift_; }

 private:
  void factorize_checked(const Sparse &mat, double shift) {
    {
      py::gil_scoped_release release;
      backend_->factorize(mat, shift);
    }
    shift_ = shift;
    if (backend_->info() != Eigen::Success) {
      raise_linalg_error(mode_ == "llt"            ? "matrix is not positive definite (Cholesky LLT failed)"
                         : mode_ == "multifrontal" ? "matrix is singular or not finite (multifrontal LDLT failed)"
                                                   : "matrix is singular (Cholesky LDLT hit a zero pivot)");
    }
  }

  std::unique_ptr<CholeskyBackend> backend_;
  std::vector<int> outer_;
  std::vector<int> inner_;
  Eigen::Index n_ = 0;
  std::string mode_;
  std::string ordering_;
  double shift_ = 0.0;
};

// ---------------------------------------------------------------------------------------------
// Sparse least squares: minimize ||A x - b||^2 + damp^2 ||x||^2
// ---------------------------------------------------------------------------------------------

// Maximum matching of columns to rows: MC21-style depth-first search with lookahead, written
// iteratively so long augmenting paths cannot overflow the stack. Column positions k are visited
// in order; column order[k] of `a` is matched to row result[k], or -1 if the matrix is
// structurally rank deficient there.
static std::vector<int> match_columns_to_rows(const Sparse &a, const std::vector<int> &order) {
  const int n = static_cast<int>(a.cols());
  const int m = static_cast<int>(a.rows());
  const int *outer = a.outerIndexPtr();
  const int *inner = a.innerIndexPtr();
  std::vector<int> col_row(n, -1), row_col(m, -1), visited(m, -1), next(n), lookahead(n);
  for (int k = 0; k < n; ++k) lookahead[k] = outer[order[k]];
  std::vector<int> stack, via;  // via[level]: the row that led from stack[level - 1] to stack[level]
  stack.reserve(n);
  via.reserve(n);
  for (int root = 0; root < n; ++root) {
    if (col_row[root] >= 0) continue;
    stack.assign(1, root);
    via.assign(1, -1);
    next[root] = outer[order[root]];
    int free_row = -1;
    while (!stack.empty()) {
      const int k = stack.back();
      const int end = outer[order[k] + 1];
      // Lookahead: an unmatched row ends the search. Matched rows stay matched, so this pointer
      // never has to move back.
      for (int &p = lookahead[k]; p < end; ++p) {
        if (row_col[inner[p]] < 0) {
          free_row = inner[p++];
          break;
        }
      }
      if (free_row >= 0) break;
      // Every row of this column is matched: descend into the column holding one not yet seen.
      int child = -1;
      int row = -1;
      for (int &p = next[k]; p < end; ++p) {
        const int r = inner[p];
        if (visited[r] != root) {
          visited[r] = root;
          row = r;
          child = row_col[r];
          ++p;
          break;
        }
      }
      if (child < 0) {
        stack.pop_back();
        via.pop_back();
        continue;
      }
      next[child] = outer[order[child]];
      stack.push_back(child);
      via.push_back(row);
    }
    if (free_row < 0) continue;
    // Augment: the top column takes the free row and each column below takes the row that led up.
    int r = free_row;
    for (int level = static_cast<int>(stack.size()) - 1; level >= 0; --level) {
      col_row[stack[level]] = r;
      row_col[r] = stack[level];
      r = via[level];
    }
  }
  return col_row;
}

// Eigen's SparseQR pivots column k on row k and treats A(k, k) as a structural nonzero (in its
// column order) whether or not it is one. On a matrix whose rows are in arbitrary order those
// phantom entries couple unrelated columns and R fills in almost completely (measured: 7.9M stored
// entries instead of 82k for a 9908 x 4900 grid problem, 500x slower). So the columns are put in
// COLAMD order here and the rows permuted so that each column k sits on a row that really has an
// entry in it, then SparseQR runs with natural ordering on the permuted copy. R then has exactly
// the structure of the Cholesky factor of P^T A^T A P.
class LeastSquaresQR {
 public:
  explicit LeastSquaresQR(const Sparse &s) : rows_(static_cast<int>(s.rows())), cols_(static_cast<int>(s.cols())) {
    const int m = rows_;
    const int n = cols_;
    Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int> perm;
    Eigen::COLAMDOrdering<int>()(s, perm);
    col_order_.resize(n);
    if (perm.size() == n) {
      for (int i = 0; i < n; ++i) col_order_[perm.indices()(i)] = i;  // perm maps old -> new
    } else {
      for (int i = 0; i < n; ++i) col_order_[i] = i;
    }

    const std::vector<int> match = match_columns_to_rows(s, col_order_);
    std::vector<char> used(m, 0);
    for (int k = 0; k < n; ++k) {
      if (match[k] >= 0) used[match[k]] = 1;
    }
    // Rows not used by the matching go after the matched ones, by their leftmost column.
    std::vector<int> leftmost(m, n);
    for (int k = 0; k < n; ++k) {
      for (Sparse::InnerIterator it(s, col_order_[k]); it; ++it) {
        leftmost[it.row()] = std::min(leftmost[it.row()], k);
      }
    }
    std::vector<int> rest;
    for (int r = 0; r < m; ++r) {
      if (!used[r]) rest.push_back(r);
    }
    std::stable_sort(rest.begin(), rest.end(), [&](int a, int b) { return leftmost[a] < leftmost[b]; });
    row_order_.reserve(m);
    std::size_t next_rest = 0;
    for (int k = 0; k < n; ++k) {
      if (match[k] >= 0) {
        row_order_.push_back(match[k]);
      } else if (next_rest < rest.size()) {
        row_order_.push_back(rest[next_rest++]);  // keep later columns aligned with their rows
      }
    }
    row_order_.insert(row_order_.end(), rest.begin() + static_cast<std::ptrdiff_t>(next_rest), rest.end());

    std::vector<int> new_row(m);
    for (int i = 0; i < m; ++i) new_row[row_order_[i]] = i;
    std::vector<Eigen::Triplet<double, int>> entries;
    entries.reserve(static_cast<std::size_t>(s.nonZeros()));
    for (int k = 0; k < n; ++k) {
      for (Sparse::InnerIterator it(s, col_order_[k]); it; ++it) {
        entries.emplace_back(new_row[it.row()], k, it.value());
      }
    }
    Sparse permuted(m, n);
    permuted.setFromTriplets(entries.begin(), entries.end());
    permuted.makeCompressed();
    qr_.compute(permuted);
  }

  bool ok() const { return qr_.info() == Eigen::Success; }
  Eigen::Index rank() const { return qr_.rank(); }
  Eigen::Index factor_nnz() const { return qr_.matrixR().nonZeros(); }

  // b has rows_ rows (row-major); writes the cols_ x k solution, row-major, into out.
  void solve_into(const Eigen::Ref<const RowMatrix> &b, double *out) const {
    ColMatrix permuted(rows_, b.cols());
    for (int i = 0; i < rows_; ++i) permuted.row(i) = b.row(row_order_[i]);
    const ColMatrix y = qr_.solve(permuted);
    Eigen::Map<RowMatrix> x(out, cols_, b.cols());
    for (int k = 0; k < cols_; ++k) x.row(col_order_[k]) = y.row(k);
  }

 private:
  int rows_;
  int cols_;
  std::vector<int> col_order_;  // column k of the factored matrix is column col_order_[k] of s
  std::vector<int> row_order_;  // row i of the factored matrix is row row_order_[i] of s
  Eigen::SparseQR<Sparse, Eigen::NaturalOrdering<int>> qr_;
};

// Reusable solver for min ||A x - b||^2 + damp^2 ||x||^2 with a sparse A (m x n).
//
//   augmented: multifrontal LDL^T (threshold pivoting) of the symmetric indefinite system
//              [[alpha I, A], [A^T, -(damp^2 / alpha) I]] [r / alpha; x] = [b; 0]
//   normal:    simplicial LDL^T of A^T A + damp^2 I, solved against A^T b
//   qr:        sparse Householder QR of A (with damp I stacked below it when damp > 0)
class SparseLeastSquares {
 public:
  SparseLeastSquares(py::object a, const std::string &method, double damp, double alpha)
      : method_(method), damp_(damp) {
    if (method != "augmented" && method != "normal" && method != "qr") {
      throw py::value_error("method must be one of: augmented, normal, qr");
    }
    if (!std::isfinite(damp) || damp < 0.0) {
      throw py::value_error("damp must be a finite, non-negative number");
    }
    if (!(alpha >= 0.0) || !std::isfinite(alpha)) {
      throw py::value_error("alpha must be a finite, non-negative number (0 picks it automatically)");
    }
    const auto view = map_sparse_csc(std::move(a));
    m_ = view->mat.rows();
    n_ = view->mat.cols();
    const double *values = view->data.data();
    for (Eigen::Index i = 0; i < view->mat.nonZeros(); ++i) {
      if (!std::isfinite(values[i])) throw py::value_error("a contains non-finite values");
    }
    if (m_ == 0 || n_ == 0) return;  // the solution is x = 0

    if (method_ == "augmented") backend_ = make_cholesky_backend("multifrontal", "amd");
    if (method_ == "normal") backend_ = make_cholesky_backend("ldlt", "amd");
    const Sparse mat = view->mat;
    std::string failure;
    {
      py::gil_scoped_release release;
      if (method_ == "augmented") failure = factor_augmented(mat, alpha);
      else if (method_ == "normal") failure = factor_normal(mat);
      else failure = factor_qr(mat);
    }
    if (!failure.empty()) raise_linalg_error(failure);
  }

  py::array_t<double> solve(const py::array_t<double, py::array::forcecast> &b, bool refine) const {
    std::unique_ptr<RowMatrix> owned_b;
    const Eigen::Ref<const RowMatrix> rhs = dense_row_ref(b, "b", owned_b);
    if (rhs.rows() != m_) {
      throw py::value_error("b must have " + std::to_string(m_) + " rows to match a");
    }
    const Eigen::Index k = rhs.cols();
    py::array_t<double> out = make_output_array(n_, k);
    double *out_ptr = out.mutable_data();
    if (m_ == 0 || n_ == 0) {
      std::fill_n(out_ptr, n_ * k, 0.0);
      return out;
    }
    bool diverged = false;
    {
      py::gil_scoped_release release;
      Eigen::Map<RowMatrix> x(out_ptr, n_, k);
      if (method_ == "augmented") {
        diverged = solve_augmented(rhs, x, refine);
      } else if (method_ == "normal") {
        diverged = solve_normal(rhs, x, refine);
      } else if (damp_ > 0.0) {
        RowMatrix stacked = RowMatrix::Zero(m_ + n_, k);
        stacked.topRows(m_) = rhs;
        qr_->solve_into(stacked, out_ptr);
      } else {
        qr_->solve_into(rhs, out_ptr);
      }
    }
    if (diverged) {
      raise_linalg_error("a is too ill-conditioned for method='" + method_ +
                         "' (iterative refinement does not converge once cond(a)**2 * eps approaches 1); "
                         "use method='qr', or damp > 0");
    }
    return out;
  }

  Eigen::Index rows() const { return m_; }
  Eigen::Index cols() const { return n_; }
  const std::string &method() const { return method_; }
  double damp() const { return damp_; }
  double alpha() const { return alpha_; }
  Eigen::Index factor_nnz() const {
    if (m_ == 0 || n_ == 0) return 0;
    return qr_ ? qr_->factor_nnz() : backend_->factor_nnz();
  }
  // Numerical rank from QR's pivot threshold; None for the methods that require full rank.
  py::object rank() const {
    if (method_ != "qr") return py::none();
    return py::int_(m_ == 0 || n_ == 0 ? 0 : qr_->rank());
  }

 private:
  // Fixed-precision iterative refinement. The correction size relative to the solution, c, is
  // about cond(a)^2 * eps for both methods (their factorizations square the conditioning), and
  // each step multiplies the error by about the same factor. So: a first correction above 10% means
  // the factorization cannot resolve the problem at all (report it); otherwise keep refining while
  // the corrections shrink, and stop at roundoff level or when they stagnate (the remaining error
  // is then the problem's own sensitivity, which no method removes).
  static constexpr int kMaxRefineSteps = 10;
  static constexpr double kDivergedCorrection = 0.1;

  static double relative_correction(const RowMatrix &d, const Eigen::Ref<const RowMatrix> &x) {
    double c = 0.0;
    for (Eigen::Index j = 0; j < x.cols(); ++j) {
      const double dn = d.col(j).norm();
      if (dn == 0.0) continue;
      const double xn = x.col(j).norm();
      c = std::max(c, xn > 0.0 ? dn / xn : std::numeric_limits<double>::infinity());
    }
    return c;
  }

  // Runs the refinement loop on z (the full unknown); `residual` fills r = rhs - M z and `xpart`
  // selects the x block of a vector. Returns true if the first correction shows divergence.
  template <typename Residual, typename XPart>
  bool refine_loop(RowMatrix &z, const Residual &residual, const XPart &xpart) const {
    RowMatrix r(z.rows(), z.cols());
    RowMatrix d(z.rows(), z.cols());
    double previous = std::numeric_limits<double>::infinity();
    for (int step = 0; step < kMaxRefineSteps; ++step) {
      residual(z, r);
      backend_->solve_into(r, d.data());
      const double c = relative_correction(xpart(d), xpart(z));
      if (step == 0 && c > kDivergedCorrection) return true;
      if (c > previous) break;  // growing: keep the better iterate
      z += d;
      if (c <= std::numeric_limits<double>::epsilon() || c > 0.5 * previous) break;
      previous = c;
    }
    return false;
  }

  bool solve_augmented(const Eigen::Ref<const RowMatrix> &b, Eigen::Map<RowMatrix> &x, bool refine) const {
    const Eigen::Index m = m_;
    const Eigen::Index n = n_;
    const Eigen::Index k = b.cols();
    RowMatrix rhs = RowMatrix::Zero(m + n, k);
    rhs.topRows(m) = b;
    RowMatrix z(m + n, k);
    backend_->solve_into(rhs, z.data());
    bool diverged = false;
    if (refine) {
      const double lower_right = (damp_ * damp_) / alpha_;
      // r = [b; 0] - [[alpha I, A], [A^T, -(damp^2/alpha) I]] [s; x]
      const auto residual = [&](const RowMatrix &zz, RowMatrix &r) {
        r.topRows(m) = b - alpha_ * zz.topRows(m) - mat_ * zz.bottomRows(n);
        r.bottomRows(n) = lower_right * zz.bottomRows(n) - at_ * zz.topRows(m);
      };
      const auto xpart = [&](const RowMatrix &v) { return v.bottomRows(n); };
      diverged = refine_loop(z, residual, xpart);
    }
    x = z.bottomRows(n);
    return diverged;
  }

  bool solve_normal(const Eigen::Ref<const RowMatrix> &b, Eigen::Map<RowMatrix> &x, bool refine) const {
    const RowMatrix atb = at_ * b;
    RowMatrix z(n_, b.cols());
    backend_->solve_into(atb, z.data());
    bool diverged = false;
    if (refine) {
      // r = A^T (b - A x) - damp^2 x: the residual of the normal equations computed from A itself,
      // never from the rounded A^T A.
      const double d2 = damp_ * damp_;
      const auto residual = [&](const RowMatrix &zz, RowMatrix &r) {
        const RowMatrix res = b - mat_ * zz;
        r = at_ * res - d2 * zz;
      };
      const auto xpart = [](const RowMatrix &v) -> const RowMatrix & { return v; };
      diverged = refine_loop(z, residual, xpart);
    }
    x = z;
    return diverged;
  }

  static double max_abs(const Sparse &a) {
    double v = 0.0;
    for (Eigen::Index i = 0; i < a.nonZeros(); ++i) v = std::max(v, std::abs(a.valuePtr()[i]));
    return v;
  }

  std::string factor_augmented(const Sparse &a, double alpha) {
    alpha_ = alpha > 0.0 ? alpha : default_alpha(a);
    const int m = static_cast<int>(m_);
    const int n = static_cast<int>(n_);
    mat_ = a;
    at_ = a.transpose();  // column i is row i of A, row indices sorted
    const Sparse &at = at_;
    // Lower triangle of the augmented matrix, built column by column.
    const Eigen::Index nnz = m_ + at.nonZeros() + n_;
    if (nnz > std::numeric_limits<int>::max()) return "augmented system exceeds the 32-bit index range";
    Sparse k(m + n, m + n);
    k.resizeNonZeros(nnz);
    int *outer = k.outerIndexPtr();
    int *inner = k.innerIndexPtr();
    double *val = k.valuePtr();
    int pos = 0;
    for (int i = 0; i < m; ++i) {
      outer[i] = pos;
      inner[pos] = i;
      val[pos++] = alpha_;
      for (Sparse::InnerIterator it(at, i); it; ++it) {
        inner[pos] = m + static_cast<int>(it.row());
        val[pos++] = it.value();
      }
    }
    const double lower_right = -(damp_ * damp_) / alpha_;
    for (int j = 0; j < n; ++j) {
      outer[m + j] = pos;
      inner[pos] = m + j;
      val[pos++] = lower_right;
    }
    outer[m + n] = pos;

    backend_->analyze(k);
    backend_->factorize(k, 0.0);
    if (backend_->info() != Eigen::Success) {
      return "augmented system is singular: a is rank deficient; use damp > 0 or method='qr'";
    }
    // With full column rank (or damp > 0) the augmented matrix has m positive and n negative
    // eigenvalues; anything else means A^T A + damp^2 I is singular to working precision.
    const auto in = backend_->inertia();
    if (in[0] != m_ || in[1] != n_ || in[2] != 0) {
      return "a is rank deficient (augmented system inertia is (" + std::to_string(in[0]) + ", " +
             std::to_string(in[1]) + ", " + std::to_string(in[2]) + "), expected (" + std::to_string(m_) + ", " +
             std::to_string(n_) + ", 0)); use damp > 0 or method='qr'";
    }
    return {};
  }

  // alpha = max |a_ij|: every 1x1 pivot on the residual block then passes the threshold test, so
  // the multifrontal factorization keeps its fill-reducing order (a small alpha near sigma_min
  // conditions the system better but forces 2x2 and delayed pivots: 10-13x more fill measured).
  // The accuracy a small alpha would give is recovered by iterative refinement instead.
  static double default_alpha(const Sparse &a) {
    const double v = max_abs(a);
    return v > 0.0 ? v : 1.0;
  }

  std::string factor_normal(const Sparse &a) {
    mat_ = a;
    at_ = a.transpose();
    Sparse ata = at_ * a;
    ata.makeCompressed();
    backend_->analyze(ata);
    backend_->factorize(ata, damp_ * damp_);
    const char *msg =
        "a is rank deficient or too ill-conditioned for the normal equations; "
        "use method='augmented' or 'qr', or damp > 0";
    if (backend_->info() != Eigen::Success) return msg;
    // For a positive definite matrix every LDL^T pivot lies between its extreme eigenvalues, so
    // a pivot ratio below eps proves cond(A^T A + damp^2 I) > 1/eps: the normal equations cannot
    // give a single correct digit, so refuse rather than return noise.
    const Sparse d = backend_->factor_D();
    const Vector diag = d.diagonal();
    const double dmax = diag.maxCoeff();
    const double dmin = diag.minCoeff();
    if (!(dmin > std::numeric_limits<double>::epsilon() * dmax)) return msg;
    return {};
  }

  std::string factor_qr(const Sparse &a) {
    if (damp_ > 0.0) {
      // [A; damp I]: each column gets one extra entry in row m + j.
      Sparse stacked(m_ + n_, n_);
      stacked.reserve(column_counts(a, 1));
      for (Eigen::Index j = 0; j < n_; ++j) {
        for (Sparse::InnerIterator it(a, j); it; ++it) stacked.insert(it.row(), j) = it.value();
        stacked.insert(m_ + j, j) = damp_;
      }
      stacked.makeCompressed();
      qr_ = std::make_unique<LeastSquaresQR>(stacked);
    } else {
      qr_ = std::make_unique<LeastSquaresQR>(a);
    }
    if (!qr_->ok()) return "sparse QR factorization failed";
    return {};
  }

  static Eigen::VectorXi column_counts(const Sparse &a, int extra) {
    Eigen::VectorXi c(a.cols());
    for (Eigen::Index j = 0; j < a.cols(); ++j) {
      c[j] = a.outerIndexPtr()[j + 1] - a.outerIndexPtr()[j] + extra;
    }
    return c;
  }

  std::string method_;
  double damp_ = 0.0;
  double alpha_ = 0.0;
  Eigen::Index m_ = 0;
  Eigen::Index n_ = 0;
  std::unique_ptr<CholeskyBackend> backend_;  // augmented, normal
  Sparse mat_;                                // augmented, normal: A, for refinement residuals
  Sparse at_;                                 // augmented, normal: A^T
  std::unique_ptr<LeastSquaresQR> qr_;        // qr
};

// ---------------------------------------------------------------------------------------------
// Sparse symmetric eigenproblems (eigsh): thick-restart Lanczos with a spectral transformation
// ---------------------------------------------------------------------------------------------

// y = A x for a symmetric CSC matrix, gathered row by row (column j of A is row j).
static void symmetric_matvec(const Sparse &a, const double *x, double *y) {
  const int *ptr = a.outerIndexPtr();
  const int *idx = a.innerIndexPtr();
  const double *val = a.valuePtr();
  const Eigen::Index n = a.cols();
  for (Eigen::Index j = 0; j < n; ++j) {
    double acc = 0.0;
    for (int q = ptr[j]; q < ptr[j + 1]; ++q) acc += val[q] * x[idx[q]];
    y[j] = acc;
  }
}

static Sparse symmetric_sparse_input(py::object obj, const char *name) {
  const auto view = map_sparse_csc(std::move(obj));
  if (view->mat.rows() != view->mat.cols()) {
    throw py::value_error(std::string(name) + " must be a square sparse matrix");
  }
  Sparse mat = view->mat;
  mat.makeCompressed();
  const Eigen::Index nnz = mat.nonZeros();
  if (nnz == 0) return mat;
  const Eigen::Map<const Vector> values(mat.valuePtr(), nnz);
  if (!values.allFinite()) throw py::value_error(std::string(name) + " contains non-finite values");
  // Lanczos multiplies by the whole matrix while the LDL^T factorization reads only its lower
  // triangle, so a nonsymmetric input would give silently inconsistent results.
  const Sparse diff = mat - Sparse(mat.transpose());
  const double asym = diff.nonZeros() ? Eigen::Map<const Vector>(diff.valuePtr(), diff.nonZeros()).cwiseAbs().maxCoeff()
                                      : 0.0;
  if (asym > 1e-10 * values.cwiseAbs().maxCoeff()) {
    throw py::value_error(std::string(name) +
                          " must be symmetric (eigsh multiplies by the full matrix; pass both triangles)");
  }
  return mat;
}

// Positions of the Ritz values `theta` (ascending) in order of preference for `which`.
static std::vector<Eigen::Index> ritz_preference(const Vector &theta, const std::string &which) {
  const Eigen::Index m = theta.size();
  std::vector<Eigen::Index> order(static_cast<std::size_t>(m));
  std::iota(order.begin(), order.end(), 0);
  if (which == "LA") {
    std::reverse(order.begin(), order.end());
  } else if (which == "LM") {
    std::stable_sort(order.begin(), order.end(),
                     [&](Eigen::Index a, Eigen::Index b) { return std::abs(theta[a]) > std::abs(theta[b]); });
  } else if (which == "SM") {
    std::stable_sort(order.begin(), order.end(),
                     [&](Eigen::Index a, Eigen::Index b) { return std::abs(theta[a]) < std::abs(theta[b]); });
  } else if (which == "BE") {
    // Alternate from the high and low ends, starting high (an odd k takes one more from the top).
    std::vector<Eigen::Index> be;
    be.reserve(order.size());
    Eigen::Index lo = 0, hi = m - 1;
    bool take_high = true;
    while (lo <= hi) {
      be.push_back(take_high ? hi-- : lo++);
      take_high = !take_high;
    }
    order = std::move(be);
  }  // "SA": ascending as is
  return order;
}

struct LanczosOutput {
  Vector theta;       // the k wanted Ritz values, in preference order
  ColMatrix vectors;  // their Ritz vectors (n x k), B-orthonormal; empty unless requested
  Eigen::Index nconv = 0;
  Eigen::Index restarts = 0;
  Eigen::Index op_applications = 0;
  bool converged = false;
  bool b_indefinite = false;  // met x with x^T B x < 0: B (M) is not positive semi-definite
};

// Thick-restart Lanczos (Wu & Simon) with full B-orthogonalization, for an operator OP that is
// self-adjoint in the inner product <x, y> = x^T B y (B = I unless `generalized`).
//
//   op(v, bv, out):  out = OP v, given v and B v
//   bop(x, out):     out = B x (only called when `generalized`)
//
// The basis V (n x m) stays B-orthonormal, H (tridiagonal, or arrowhead plus tridiagonal after a
// restart) is the projected matrix V^T B OP V, and OP V = V H + beta v_m e_m^T up to rounding. After each cycle the `keep` most wanted Ritz vectors
// and the residual direction v_m become the new basis, which turns H into an arrowhead matrix;
// Lanczos then continues from there. A Ritz pair (theta, V y) has residual norm |beta y_m|.
template <typename Op, typename BOp>
static LanczosOutput thick_restart_lanczos(Eigen::Index n, Eigen::Index k, Eigen::Index m, const std::string &which,
                                           double tol, Eigen::Index maxiter, Vector start, bool transformed,
                                           bool generalized, bool want_vectors, Op &&op, BOp &&bop) {
  using Index = Eigen::Index;
  const double eps = std::numeric_limits<double>::epsilon();
  const double eps23 = std::pow(eps, 2.0 / 3.0);
  if (!(tol > 0.0)) tol = eps;

  LanczosOutput out;
  ColMatrix V(n, m + 1);
  ColMatrix BV(generalized ? n : 0, generalized ? m + 1 : 0);
  Vector w(n), bw(generalized ? n : 0), coef(m + 1), pass(m + 1);
  ColMatrix H = ColMatrix::Zero(m, m);
  std::mt19937_64 rng(0x5eed1234abcdULL);
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  auto randomize = [&](Vector &x) {
    for (Index i = 0; i < n; ++i) x[i] = uniform(rng);
  };

  // Iterated classical Gram-Schmidt (DGKS) of x against the first `cols` basis vectors in the B
  // inner product (coefficients B V^T x need no product with B). Adds the coefficients to `acc`
  // if given. Returns false when x is numerically in their span.
  auto orthogonalize = [&](Index cols, Vector &x, Vector *acc) -> bool {
    double before = x.norm();
    if (!(before > 0.0)) return false;
    if (cols == 0) return true;
    for (int it = 0; it < 4; ++it) {
      if (generalized) {
        pass.head(cols).noalias() = BV.leftCols(cols).transpose() * x;
      } else {
        pass.head(cols).noalias() = V.leftCols(cols).transpose() * x;
      }
      x.noalias() -= V.leftCols(cols) * pass.head(cols);
      if (acc) acc->head(cols) += pass.head(cols);
      const double after = x.norm();
      if (after > 0.7071067811865476 * before) return true;
      if (!(after > 0.0)) return false;
      before = after;
    }
    return false;
  };

  // Store x / ||x||_B as basis vector j; returns ||x||_B (0 if x has no B-norm).
  auto store = [&](Index j, Vector &x) -> double {
    double norm = 0.0;
    if (generalized) {
      bop(x.data(), bw.data());
      const double sq = x.dot(bw);
      // Rounding can make x^T M x slightly negative for x in the null space of a semidefinite M;
      // clearly negative means M is indefinite, which would silently give wrong eigenvalues.
      if (sq < -std::sqrt(eps) * x.norm() * bw.norm()) out.b_indefinite = true;
      if (!(sq > 0.0)) return 0.0;
      norm = std::sqrt(sq);
      BV.col(j) = bw / norm;
    } else {
      norm = x.norm();
      if (!(norm > 0.0)) return 0.0;
    }
    V.col(j) = x / norm;
    return norm;
  };

  // A fresh direction B-orthogonal to the first j basis vectors, stored as vector j.
  auto fresh_direction = [&](Index j) {
    for (int attempt = 0; attempt < 5; ++attempt) {
      randomize(w);
      if (orthogonalize(j, w, nullptr) && store(j, w) > 0.0) return;
    }
    V.col(j).setZero();
    if (generalized) BV.col(j).setZero();
  };

  // Starting vector: the given one (or random), mapped into the range of OP when OP is a
  // transformation (as ARPACK does), which keeps the basis free of the null space of B.
  {
    w = start;
    if (transformed && w.norm() > 0.0) {
      Vector bs(generalized ? n : 0);
      if (generalized) bop(w.data(), bs.data());
      Vector y(n);
      op(w.data(), generalized ? bs.data() : w.data(), y.data());
      ++out.op_applications;
      w = y;
    }
    if (!(store(0, w) > 0.0)) fresh_direction(0);
  }

  Index l = 0;
  double beta = 0.0;
  Vector theta;
  ColMatrix Y;
  std::vector<Index> pref;
  Vector previous_wanted;
  bool previous_breakdown = false;
  for (Index iter = 0; iter < maxiter; ++iter) {
    out.restarts = iter;
    bool last_step_breakdown = false;
    for (Index j = l; j < m; ++j) {
      op(V.col(j).data(), generalized ? BV.col(j).data() : V.col(j).data(), w.data());
      ++out.op_applications;
      coef.head(j + 1).setZero();
      const bool independent = orthogonalize(j + 1, w, &coef);
      // Only alpha_j enters H. The other coefficients equal the arrowhead (j == l) or tridiagonal
      // entries already in H, or are rounding noise; putting them back would re-couple converged
      // Ritz vectors at the eps * ||OP|| level every cycle and stall the residual estimates there.
      H(j, j) = coef[j];
      beta = independent ? store(j + 1, w) : 0.0;
      if (!(beta > 0.0)) {
        // Invariant subspace: continue with a new direction, decoupled from the basis (beta = 0).
        beta = 0.0;
        if (j + 1 < n) {
          fresh_direction(j + 1);
          if (j + 1 == m) last_step_breakdown = true;
        } else {
          V.col(j + 1).setZero();
          if (generalized) BV.col(j + 1).setZero();
        }
      }
      if (j + 1 < m) H(j + 1, j) = H(j, j + 1) = beta;
      if (out.b_indefinite) return out;
    }

    Eigen::SelfAdjointEigenSolver<ColMatrix> es(H);
    theta = es.eigenvalues();
    Y = es.eigenvectors();
    pref = ritz_preference(theta, which);
    const double scale = theta.cwiseAbs().maxCoeff();
    Index nconv = 0;
    Vector wanted(k);
    for (Index c = 0; c < k; ++c) {
      const Index i = pref[static_cast<std::size_t>(c)];
      wanted[c] = theta[i];
      const double residual = std::abs(beta * Y(m - 1, i));
      // Relative accuracy tol, but never below the rounding level of the basis (~eps * ||OP||),
      // which no residual estimate can get under reliably: for |theta| << ||OP|| (which="SM" with
      // a shift, for example) a purely relative test would never pass.
      if (residual <= std::max(tol * std::max(std::abs(theta[i]), eps23 * scale), 16.0 * eps * scale)) ++nconv;
    }
    out.nconv = nconv;
    if (nconv == k) {
      // A breakdown at the last step means the basis spans an invariant subspace: its Ritz pairs
      // are exact but need not be the wanted ones (a start vector without components along them).
      // Accept only once a cycle continued from a fresh random direction reproduces them.
      const bool confirmed = !last_step_breakdown ||
                             (previous_breakdown && (wanted - previous_wanted).cwiseAbs().maxCoeff() <=
                                                        64.0 * eps * scale);
      if (confirmed) {
        out.converged = true;
        break;
      }
    }
    previous_wanted = wanted;
    previous_breakdown = last_step_breakdown;
    if (iter + 1 == maxiter) break;

    // Thick restart, keeping as many Ritz vectors as ARPACK's dsaup2 heuristic would.
    Index keep = k + std::min(nconv, (m - k) / 2);
    if (k == 1) keep = std::max(keep, m >= 6 ? m / 2 : (m > 3 ? Index(2) : Index(1)));
    keep = std::min(keep, m - 1);
    ColMatrix ysel(m, keep);
    for (Index c = 0; c < keep; ++c) ysel.col(c) = Y.col(pref[static_cast<std::size_t>(c)]);
    {
      const ColMatrix vk = V.leftCols(m) * ysel;
      V.leftCols(keep) = vk;
      V.col(keep) = V.col(m);
      if (generalized) {
        const ColMatrix bvk = BV.leftCols(m) * ysel;
        BV.leftCols(keep) = bvk;
        BV.col(keep) = BV.col(m);
      }
    }
    H.setZero();
    for (Index c = 0; c < keep; ++c) {
      H(c, c) = theta[pref[static_cast<std::size_t>(c)]];
      H(c, keep) = H(keep, c) = beta * ysel(m - 1, c);
    }
    l = keep;
  }

  out.theta.resize(k);
  ColMatrix ywant(m, k);
  for (Index c = 0; c < k; ++c) {
    const Index i = pref[static_cast<std::size_t>(c)];
    out.theta[c] = theta[i];
    ywant.col(c) = Y.col(i);
  }
  if (want_vectors) out.vectors = V.leftCols(m) * ywant;
  return out;
}

// eigsh(A, k, M, sigma, which, ...): k eigenpairs of A x = lambda M x (M = I if None), A and M
// symmetric, M positive definite. Lanczos runs on
//   M None, sigma None:  OP = A                        (theta = lambda)
//   M None, sigma:       OP = (A - sigma I)^-1         (theta = 1 / (lambda - sigma))
//   M,      sigma None:  OP = M^-1 A,       B = M      (theta = lambda)
//   M,      sigma:       OP = (A - sigma M)^-1 M, B = M (theta = 1 / (lambda - sigma))
// with `which` applied to theta, as in SciPy/ARPACK.
static py::object core_eigsh(py::object a, py::object m_obj, std::optional<double> sigma, Eigen::Index k,
                             const std::string &which, std::optional<py::array_t<double, py::array::forcecast>> v0,
                             Eigen::Index ncv, Eigen::Index maxiter, double tol, bool return_eigenvectors) {
  if (which != "LM" && which != "SM" && which != "LA" && which != "SA" && which != "BE") {
    throw py::value_error("which must be one of: LM, SM, LA, SA, BE");
  }
  const Sparse A = symmetric_sparse_input(std::move(a), "a");
  const Eigen::Index n = A.rows();
  const bool generalized = !m_obj.is_none();
  Sparse M;
  if (generalized) {
    M = symmetric_sparse_input(std::move(m_obj), "M");
    if (M.rows() != n) throw py::value_error("M must have the same shape as a");
    if (n > 0 && M.diagonal().minCoeff() < 0.0) {
      raise_linalg_error("M must be positive (semi)definite, but it has a negative diagonal entry");
    }
  }
  if (k < 1 || k >= n) {
    throw py::value_error("k must satisfy 1 <= k < n (got k=" + std::to_string(k) + ", n=" + std::to_string(n) +
                          "); for all eigenvalues use linalg.eigh on a dense matrix");
  }
  if (ncv <= k || ncv > n) {
    throw py::value_error("ncv must satisfy k < ncv <= n (got ncv=" + std::to_string(ncv) + ")");
  }
  if (maxiter < 1) throw py::value_error("maxiter must be positive");
  if (!std::isfinite(tol) || tol < 0.0) throw py::value_error("tol must be finite and non-negative");
  if (sigma && !std::isfinite(*sigma)) throw py::value_error("sigma must be finite");

  Vector start(n);
  if (v0) {
    const auto &arr = *v0;
    if (arr.ndim() != 1 || arr.shape(0) != n) throw py::value_error("v0 must have shape (n,)");
    std::copy(arr.data(), arr.data() + n, start.data());
    if (!start.allFinite()) throw py::value_error("v0 contains non-finite values");
  } else {
    std::mt19937_64 rng(0x9e3779b97f4a7c15ULL);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    for (Eigen::Index i = 0; i < n; ++i) start[i] = uniform(rng);
  }

  // Factorization for the transformation: A - sigma M (or A - sigma I), or M itself.
  std::unique_ptr<CholeskyBackend> solver;
  const bool transformed = sigma.has_value() || generalized;
  if (sigma || generalized) {
    Sparse target;
    if (sigma) {
      Sparse shift = generalized ? M : Sparse(n, n);
      if (!generalized) shift.setIdentity();
      target = A - *sigma * shift;
    } else {
      target = M;
    }
    target.makeCompressed();
    solver = std::make_unique<MultifrontalBackend<Eigen::AMDOrdering<int>>>();
    {
      py::gil_scoped_release release;
      solver->analyze(target);
      solver->factorize(target, 0.0);
    }
    const auto inertia = solver->inertia();
    if (sigma) {
      if (solver->info() != Eigen::Success || inertia[2] > 0) {
        raise_linalg_error(
            "A - sigma*M is singular (sigma is an eigenvalue, or M is singular); move sigma slightly");
      }
    } else if (solver->info() != Eigen::Success || inertia[0] != n) {
      raise_linalg_error("M must be positive definite (its LDL^T factorization has non-positive pivots)");
    }
  }

  auto solve = [&](const double *rhs, double *x) {
    solver->solve_into(Eigen::Map<const RowMatrix>(rhs, n, 1), x);
  };
  Vector scratch(n);
  auto op = [&](const double *v, const double *bv, double *y) {
    if (sigma) {
      solve(generalized ? bv : v, y);  // (A - sigma M)^-1 M v, with M v given
    } else if (generalized) {
      symmetric_matvec(A, v, scratch.data());
      solve(scratch.data(), y);  // M^-1 A v
    } else {
      symmetric_matvec(A, v, y);
    }
  };
  auto bop = [&](const double *x, double *y) { symmetric_matvec(M, x, y); };

  LanczosOutput res;
  {
    py::gil_scoped_release release;
    res = thick_restart_lanczos(n, k, ncv, which, tol, maxiter, std::move(start), transformed, generalized,
                                return_eigenvectors, op, bop);
  }
  if (res.b_indefinite) {
    raise_linalg_error("M is not positive semi-definite (eigsh met a vector x with x^T M x < 0)");
  }
  if (!res.converged) {
    raise_linalg_error("eigsh did not converge: " + std::to_string(res.nconv) + " of " + std::to_string(k) +
                       " eigenvalues converged after " + std::to_string(maxiter) +
                       " restarts; increase maxiter or ncv, or use sigma (shift-invert) for interior or "
                       "smallest eigenvalues");
  }

  // Back to eigenvalues of the original problem, in ascending order (as SciPy).
  Vector lambda(k);
  for (Eigen::Index c = 0; c < k; ++c) lambda[c] = sigma ? *sigma + 1.0 / res.theta[c] : res.theta[c];
  std::vector<Eigen::Index> order(static_cast<std::size_t>(k));
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](Eigen::Index x, Eigen::Index y) { return lambda[x] < lambda[y]; });
  Vector w(k);
  for (Eigen::Index c = 0; c < k; ++c) w[c] = lambda[order[static_cast<std::size_t>(c)]];
  if (!return_eigenvectors) return vector_to_numpy(w);
  ColMatrix vecs(n, k);
  for (Eigen::Index c = 0; c < k; ++c) vecs.col(c) = res.vectors.col(order[static_cast<std::size_t>(c)]);
  return py::make_tuple(vector_to_numpy(w), assign_to_output(vecs));
}

// Sparse @ dense with a row-major right-hand side and result, so every nonzero A(i, j) touches a
// contiguous row of k values: CSR gathers into output row i, CSC scatters from B row j. (Eigen's
// generic sparse * dense kernel walks one column of B at a time, which strides through row-major
// data; on large inputs that was up to ~30x slower than SciPy.)
static void spmm_kernel(const CompressedView &a, const Eigen::Ref<const RowMatrix> &b, double *out) {
  const Eigen::Index k = b.cols();
  const Eigen::Index ldb = b.outerStride();
  const int *ptr = a.indptr.data();
  const int *idx = a.indices.data();
  const double *val = a.data.data();
  const double *B = b.data();

  if (a.csr) {
    for (Eigen::Index i = 0; i < a.rows; ++i) {
      double *o = out + i * k;
      if (k == 1) {
        double acc = 0.0;
        for (int q = ptr[i]; q < ptr[i + 1]; ++q) acc += val[q] * B[static_cast<Eigen::Index>(idx[q]) * ldb];
        o[0] = acc;
        continue;
      }
      std::fill_n(o, k, 0.0);
      for (int q = ptr[i]; q < ptr[i + 1]; ++q) {
        const double v = val[q];
        const double *bj = B + static_cast<Eigen::Index>(idx[q]) * ldb;
        for (Eigen::Index c = 0; c < k; ++c) o[c] += v * bj[c];
      }
    }
    return;
  }

  std::fill_n(out, static_cast<Eigen::Index>(a.rows) * k, 0.0);
  for (Eigen::Index j = 0; j < a.cols; ++j) {
    const double *bj = B + j * ldb;
    if (k == 1) {
      const double bv = bj[0];
      for (int q = ptr[j]; q < ptr[j + 1]; ++q) out[idx[q]] += val[q] * bv;
      continue;
    }
    for (int q = ptr[j]; q < ptr[j + 1]; ++q) {
      const double v = val[q];
      double *o = out + static_cast<Eigen::Index>(idx[q]) * k;
      for (Eigen::Index c = 0; c < k; ++c) o[c] += v * bj[c];
    }
  }
}

static py::array_t<double> core_spmm(py::object a, const py::array_t<double, py::array::forcecast> &b) {
  const CompressedView sparse = map_sparse_compressed(std::move(a), /*allow_csr=*/true);
  std::unique_ptr<RowMatrix> owned_b;
  const Eigen::Ref<const RowMatrix> rhs = dense_row_ref(b, "b", owned_b);

  if (sparse.cols != rhs.rows()) {
    throw py::value_error("spmm dimension mismatch");
  }

  py::array_t<double> out = make_output_array(sparse.rows, rhs.cols());
  double *out_ptr = out.mutable_data();
  {
    py::gil_scoped_release release;
    spmm_kernel(sparse, rhs, out_ptr);
  }
  return out;
}

static py::object core_spspmm(py::object a, py::object b) {
  const auto sparse_a = map_sparse_csc(a);
  const auto sparse_b = map_sparse_csc(b);

  if (sparse_a->mat.cols() != sparse_b->mat.rows()) {
    throw py::value_error("spspmm dimension mismatch");
  }

  // Plain A * B uses Eigen's conservative product; (A * B).pruned() selects a separate, slower
  // product algorithm. Dropping exact zeros afterwards gives the same result.
  Sparse out;
  {
    py::gil_scoped_release release;
    out = sparse_a->mat * sparse_b->mat;
    out.prune(0.0);
    out.makeCompressed();
  }
  return to_scipy_csc(out);
}

// ---------------------------------------------------------------------------------------------
// Iterative solvers (CG, MINRES, GMRES, BiCGSTAB)
//
// Eigen's iterative solvers stop when a recursively updated residual drops below the tolerance.
// That recursion can drift away from the true residual b - A x, badly so for BiCGSTAB on
// nonnormal (e.g. convection-dominated) problems, so "converged" can mean an answer that misses
// `tol` by orders of magnitude. After every solve we therefore recompute the true relative
// residual. If it misses the tolerance by more than a small margin, we restart from the current
// iterate (which resets the recursion) while iteration budget remains, and raise if it still
// misses.

struct IterativeStats {
  int iterations = 0;     // total over the initial solve and any restarts
  double error = 0.0;     // the solver's own (recursive) relative residual estimate
  double residual = 0.0;  // true relative residual ||b - A x|| / ||b||
};

static std::string format_sci(double value) {
  std::ostringstream os;
  os << std::scientific << std::setprecision(2) << value;
  return os.str();
}

static double true_relative_residual(const Sparse &mat, const Eigen::VectorXd &b,
                                     const Eigen::VectorXd &x) {
  const double bnorm = b.norm();
  const double rnorm = (b - mat * x).norm();
  return bnorm > 0.0 ? rnorm / bnorm : rnorm;
}

// The true residual may exceed `tol` by this factor before we treat it as a failure; the floor
// keeps rounding error from tripping the check when `tol` is near machine precision.
static double residual_limit(double tol) {
  return std::max(10.0 * tol, 100.0 * std::numeric_limits<double>::epsilon());
}

constexpr int kMaxResidualRestarts = 5;

template <typename Solver>
static IterativeStats iterative_solve_checked(Solver &solver,
                                              const Sparse &mat,
                                              const Eigen::VectorXd &b,
                                              Eigen::VectorXd &x,
                                              double tol,
                                              int maxiter,
                                              const std::string &name,
                                              const std::string &hint) {
  IterativeStats st;
  solver.setTolerance(tol);
  solver.setMaxIterations(maxiter);
  x = solver.solve(b);
  st.iterations = static_cast<int>(solver.iterations());
  st.error = solver.error();

  const auto throw_not_converged = [&]() {
    throw std::runtime_error(name + " did not converge (iters=" + std::to_string(st.iterations) +
                             ", error=" + format_sci(st.error) + ")" + hint);
  };
  if (solver.info() != Eigen::Success) {
    throw_not_converged();
  }

  st.residual = true_relative_residual(mat, b, x);
  const double limit = residual_limit(tol);
  // A restart that recovers needs a fraction of the first solve's work. One that cannot (an
  // unstable preconditioner, a tol below rounding) would otherwise run to maxiter, which on a
  // large problem turns a failure that should be instant into minutes.
  const int restart_budget = std::max(4 * st.iterations, 100);
  int restarts = 0;
  double inner_tol = tol;
  while (st.residual > limit && restarts < kMaxResidualRestarts && st.iterations < maxiter) {
    ++restarts;
    const double before = st.residual;
    // Tighten the solver's own stopping test by the factor the true residual missed by. A
    // restart alone resets a drifted recursion (CG, BiCGSTAB), but a solver that stops on a
    // different residual, such as left-preconditioned GMRES (||M^-1 r||), would find its test
    // already met and return at once. The tightened tolerance is ours, so the solver's own
    // verdict on it does not matter: only the true residual decides.
    inner_tol = std::max(inner_tol * 0.5 * tol / st.residual, std::numeric_limits<double>::epsilon());
    solver.setTolerance(inner_tol);
    solver.setMaxIterations(std::min(maxiter - st.iterations, restart_budget));
    const Eigen::VectorXd guess = x;
    x = solver.solveWithGuess(b, guess);
    st.iterations += static_cast<int>(solver.iterations());
    st.error = solver.error();
    st.residual = true_relative_residual(mat, b, x);
    if (st.residual > 0.5 * before) break;  // no real progress: further restarts won't help
  }

  if (st.residual > limit) {
    throw std::runtime_error(
        name + " did not converge: the solver's own residual estimate reached tol, but the true "
               "relative residual ||b - Ax||/||b|| = " +
        format_sci(st.residual) + " exceeds tol=" + format_sci(tol) + " (iters=" +
        std::to_string(st.iterations) + ", restarts from the current iterate=" +
        std::to_string(restarts) + ")" + hint);
  }
  return st;
}

// Solves every column of `rhs` (writing into `out` when given) and returns the last column's stats.
template <typename Solver>
static IterativeStats run_iterative(Solver &solver,
                                    const Sparse &mat,
                                    const Eigen::Ref<const RowMatrix> &rhs,
                                    Eigen::Map<RowMatrix> *out,
                                    double tol,
                                    int maxiter,
                                    const std::string &name,
                                    const std::string &hint = "") {
  // Nothing below touches Python objects (mat, rhs and out view buffers the caller keeps alive),
  // so other Python threads can run during the solve.
  py::gil_scoped_release release;
  solver.setTolerance(tol);
  solver.setMaxIterations(maxiter);
  solver.compute(mat);
  if (solver.info() != Eigen::Success) {
    throw std::runtime_error(name + " setup failed" + hint);
  }
  IterativeStats st;
  Eigen::VectorXd b(mat.rows());
  Eigen::VectorXd x(mat.rows());
  for (Eigen::Index col = 0; col < rhs.cols(); ++col) {
    b = rhs.col(col);
    st = iterative_solve_checked(solver, mat, b, x, tol, maxiter, name, hint);
    if (out != nullptr) {
      out->col(col) = x;
    }
  }
  return st;
}

static void check_ilu_parameters(int ilu_fill_factor, double ilu_drop_tol) {
  if (ilu_fill_factor <= 0) {
    throw py::value_error("ilu_fill_factor must be positive when preconditioner='ilu'");
  }
  if (ilu_drop_tol < 0.0) {
    throw py::value_error("ilu_drop_tol must be non-negative when preconditioner='ilu'");
  }
}

static IterativeStats run_conjugate_gradient(const Sparse &mat,
                                             const Eigen::Ref<const RowMatrix> &rhs,
                                             Eigen::Map<RowMatrix> *out,
                                             const std::string &preconditioner,
                                             double tol,
                                             int maxiter,
                                             int ilu_fill_factor,
                                             double ilu_drop_tol) {
  constexpr int UpLo = Eigen::Lower | Eigen::Upper;
  const std::string name = "ConjugateGradient";
  if (preconditioner == "none") {
    Eigen::ConjugateGradient<Sparse, UpLo, Eigen::IdentityPreconditioner> cg;
    return run_iterative(cg, mat, rhs, out, tol, maxiter, name);
  }
  if (preconditioner == "jacobi") {
    Eigen::ConjugateGradient<Sparse, UpLo, Eigen::DiagonalPreconditioner<double> > cg;
    return run_iterative(cg, mat, rhs, out, tol, maxiter, name);
  }
  if (preconditioner == "ichol") {
    // Symmetric preconditioner, as CG requires. Eigen's IncompleteCholesky (zero fill beyond the
    // pattern of A) reads the lower triangle, applies diagonal scaling, and retries with a growing
    // diagonal shift if the factorization breaks down. We keep the matrix's own ordering: a
    // fill-reducing ordering such as AMD weakens zero-fill IC badly (on a 100x100 5-point
    // Laplacian, 154 CG iterations with AMD vs 77 in natural order, against 186 unpreconditioned).
    Eigen::ConjugateGradient<
        Sparse, UpLo, Eigen::IncompleteCholesky<double, Eigen::Lower, Eigen::NaturalOrdering<int> > >
        cg;
    return run_iterative(cg, mat, rhs, out, tol, maxiter, name);
  }
  if (preconditioner == "ilu") {
    check_ilu_parameters(ilu_fill_factor, ilu_drop_tol);
    // Deprecated for CG: IncompleteLUT is not symmetric, which breaks CG's assumptions.
    Eigen::ConjugateGradient<Sparse, UpLo, Eigen::IncompleteLUT<double> > cg;
    cg.preconditioner().setFillfactor(ilu_fill_factor);
    cg.preconditioner().setDroptol(ilu_drop_tol);
    return run_iterative(cg, mat, rhs, out, tol, maxiter, name,
                         "; preconditioner='ilu' (IncompleteLUT) is not symmetric, use "
                         "preconditioner='ichol' with method='cg'");
  }
  throw py::value_error("preconditioner must be one of: none, jacobi, ichol, ilu");
}

// Jacobi preconditioner with 1 / |a_jj|. MINRES needs a symmetric positive definite
// preconditioner, which plain Jacobi (1 / a_jj) is not when the diagonal has negative entries:
// exactly the symmetric indefinite matrices MINRES is for.
class AbsDiagonalPreconditioner : public Eigen::DiagonalPreconditioner<double> {
 public:
  template <typename MatType>
  AbsDiagonalPreconditioner &analyzePattern(const MatType &) {
    return *this;
  }
  template <typename MatType>
  AbsDiagonalPreconditioner &factorize(const MatType &mat) {
    Eigen::DiagonalPreconditioner<double>::factorize(mat);
    m_invdiag = m_invdiag.cwiseAbs();
    return *this;
  }
  template <typename MatType>
  AbsDiagonalPreconditioner &compute(const MatType &mat) {
    return factorize(mat);
  }
};

static IterativeStats run_minres(const Sparse &mat,
                                 const Eigen::Ref<const RowMatrix> &rhs,
                                 Eigen::Map<RowMatrix> *out,
                                 const std::string &preconditioner,
                                 double tol,
                                 int maxiter) {
  constexpr int UpLo = Eigen::Lower | Eigen::Upper;
  const std::string name = "MINRES";
  // Not checked up front (as for CG): a nonsymmetric matrix just fails the true-residual check.
  const std::string hint = "; MINRES requires a symmetric matrix with both triangles stored "
                           "(use method='gmres' or 'bicgstab' otherwise)";
  if (preconditioner == "none") {
    Eigen::MINRES<Sparse, UpLo, Eigen::IdentityPreconditioner> solver;
    return run_iterative(solver, mat, rhs, out, tol, maxiter, name, hint);
  }
  if (preconditioner == "jacobi") {
    Eigen::MINRES<Sparse, UpLo, AbsDiagonalPreconditioner> solver;
    return run_iterative(solver, mat, rhs, out, tol, maxiter, name, hint);
  }
  throw py::value_error("preconditioner for method='minres' must be one of: none, jacobi "
                        "(MINRES needs a symmetric positive definite preconditioner)");
}

static IterativeStats run_gmres(const Sparse &mat,
                                const Eigen::Ref<const RowMatrix> &rhs,
                                Eigen::Map<RowMatrix> *out,
                                const std::string &preconditioner,
                                double tol,
                                int maxiter,
                                int restart,
                                int ilu_fill_factor,
                                double ilu_drop_tol) {
  if (restart <= 0) {
    throw py::value_error("restart must be positive");
  }
  const std::string name = "GMRES";
  if (preconditioner == "none") {
    Eigen::GMRES<Sparse, Eigen::IdentityPreconditioner> solver;
    solver.set_restart(restart);
    return run_iterative(solver, mat, rhs, out, tol, maxiter, name);
  }
  if (preconditioner == "jacobi") {
    Eigen::GMRES<Sparse, Eigen::DiagonalPreconditioner<double> > solver;
    solver.set_restart(restart);
    return run_iterative(solver, mat, rhs, out, tol, maxiter, name);
  }
  if (preconditioner == "ilu") {
    check_ilu_parameters(ilu_fill_factor, ilu_drop_tol);
    Eigen::GMRES<Sparse, Eigen::IncompleteLUT<double> > solver;
    solver.set_restart(restart);
    solver.preconditioner().setFillfactor(ilu_fill_factor);
    solver.preconditioner().setDroptol(ilu_drop_tol);
    // GMRES is left-preconditioned: it stops on the residual of M^-1 A x = M^-1 b, which a poor
    // M lets drift far from ||b - A x|| (the true-residual check catches that).
    return run_iterative(solver, mat, rhs, out, tol, maxiter, name,
                         "; IncompleteLUT does not pivot and can be unstable on indefinite or "
                         "badly scaled matrices: try preconditioner='jacobi' or 'none' (or "
                         "method='minres' for a symmetric matrix)");
  }
  throw py::value_error("preconditioner for method='gmres' must be one of: none, jacobi, ilu");
}

// Runs the iterative `method` on every column of `rhs`; returns the last column's stats.
static IterativeStats run_named_iterative(const std::string &method,
                                          const Sparse &mat,
                                          const Eigen::Ref<const RowMatrix> &rhs,
                                          Eigen::Map<RowMatrix> *out,
                                          const std::string &preconditioner,
                                          double tol,
                                          int maxiter,
                                          int restart,
                                          int ilu_fill_factor,
                                          double ilu_drop_tol) {
  if (method == "cg") {
    return run_conjugate_gradient(mat, rhs, out, preconditioner, tol, maxiter, ilu_fill_factor,
                                  ilu_drop_tol);
  }
  if (method == "minres") {
    return run_minres(mat, rhs, out, preconditioner, tol, maxiter);
  }
  if (method == "gmres") {
    return run_gmres(mat, rhs, out, preconditioner, tol, maxiter, restart, ilu_fill_factor,
                     ilu_drop_tol);
  }
  if (method == "bicgstab") {
    if (preconditioner != "none") {
      throw py::value_error("method='bicgstab' does not take a preconditioner");
    }
    Eigen::BiCGSTAB<Sparse> solver;
    return run_iterative(solver, mat, rhs, out, tol, maxiter, "BiCGSTAB");
  }
  throw py::value_error("method must be one of: auto, lu, cholesky, cg, minres, gmres, bicgstab");
}

static py::array_t<double> core_sparse_solve(py::object a,
                                              const py::array_t<double, py::array::forcecast> &b,
                                              const std::string &method,
                                              double tol,
                                              int maxiter,
                                              const std::string &preconditioner,
                                              int ilu_fill_factor,
                                              double ilu_drop_tol,
                                              int restart) {
  const auto sparse = map_sparse_csc(a);
  std::unique_ptr<RowMatrix> owned_b;
  const Eigen::Ref<const RowMatrix> rhs = dense_row_ref(b, "b", owned_b);

  if (sparse->mat.rows() != sparse->mat.cols()) {
    throw py::value_error("sparse solve requires square matrix");
  }
  if (sparse->mat.rows() != rhs.rows()) {
    throw py::value_error("sparse solve shape mismatch");
  }

  py::array_t<double> out_arr = make_output_array(rhs.rows(), rhs.cols());
  Eigen::Map<RowMatrix> out(out_arr.mutable_data(), rhs.rows(), rhs.cols());

  const int effective_maxiter = maxiter > 0 ? maxiter : static_cast<int>(sparse->mat.rows() * 2);
  const double effective_tol = tol > 0.0 ? tol : 1e-8;

  if (method == "auto" || method == "lu") {
    if (preconditioner != "none") {
      throw py::value_error("preconditioner applies only to the iterative methods (cg, minres, gmres)");
    }
    Eigen::SparseLU<Sparse> lu;
    lu.analyzePattern(sparse->mat);
    lu.factorize(sparse->mat);
    if (lu.info() != Eigen::Success) {
      throw std::runtime_error("SparseLU factorization failed");
    }
    for (int col = 0; col < rhs.cols(); ++col) {
      out.col(col) = lu.solve(rhs.col(col));
      if (lu.info() != Eigen::Success) {
        throw std::runtime_error("SparseLU solve failed");
      }
    }
    return out_arr;
  }

  run_named_iterative(method, sparse->mat, rhs, &out, preconditioner, effective_tol, effective_maxiter,
                      restart, ilu_fill_factor, ilu_drop_tol);
  return out_arr;
}

static py::dict core_sparse_solve_stats(py::object a,
                                        const py::array_t<double, py::array::forcecast> &b,
                                        const std::string &method,
                                        double tol,
                                        int maxiter,
                                        const std::string &preconditioner,
                                        int ilu_fill_factor,
                                        double ilu_drop_tol,
                                        int restart) {
  if (method == "auto" || method == "lu" || method == "cholesky") {
    throw py::value_error("solve_stats is only supported for the iterative methods: cg, minres, gmres, bicgstab");
  }

  const auto sparse = map_sparse_csc(a);
  std::unique_ptr<RowMatrix> owned_b;
  const Eigen::Ref<const RowMatrix> rhs = dense_row_ref(b, "b", owned_b);

  if (sparse->mat.rows() != sparse->mat.cols()) {
    throw py::value_error("sparse solve requires square matrix");
  }
  if (rhs.rows() != sparse->mat.rows()) {
    throw py::value_error("sparse solve shape mismatch");
  }
  if (rhs.cols() != 1) {
    throw py::value_error("solve_stats requires a single RHS column");
  }

  const int effective_maxiter = maxiter > 0 ? maxiter : static_cast<int>(sparse->mat.rows() * 2);
  const double effective_tol = tol > 0.0 ? tol : 1e-8;

  const IterativeStats stats = run_named_iterative(method, sparse->mat, rhs, nullptr, preconditioner,
                                                   effective_tol, effective_maxiter, restart,
                                                   ilu_fill_factor, ilu_drop_tol);

  py::dict out;
  out["iterations"] = stats.iterations;
  out["error"] = stats.error;
  out["residual"] = stats.residual;
  return out;
}

static std::shared_ptr<SparseFactorized> core_sparse_factorize(py::object a) {
  const auto sparse = map_sparse_csc(a);
  if (sparse->mat.rows() != sparse->mat.cols()) {
    throw py::value_error("factorize requires square sparse matrix");
  }
  return std::make_shared<SparseFactorized>(sparse->mat);
}

static py::dict core_build_config() {
  py::dict cfg;
  cfg["version"] = PEIGEN_PROJECT_VERSION;
  cfg["build_type"] = PEIGEN_BUILD_TYPE;
#ifdef EIGEN_USE_BLAS
  cfg["blas_enabled"] = true;
#else
  cfg["blas_enabled"] = false;
#endif
  cfg["blas_backend"] = PEIGEN_BLAS_BACKEND;
#if defined(PEIGEN_LAPACK_ENABLED)
  cfg["lapack_enabled"] = true;
#else
  cfg["lapack_enabled"] = false;
#endif
  cfg["lapack_backend"] = PEIGEN_LAPACK_BACKEND;
#if PEIGEN_OPENMP_ENABLED
  cfg["openmp_enabled"] = true;
#else
  cfg["openmp_enabled"] = false;
#endif
#ifdef EIGEN_VECTORIZE
  cfg["vectorization_enabled"] = true;
#else
  cfg["vectorization_enabled"] = false;
#endif
  cfg["eigen_mpl2_only"] = true;
#ifdef EIGEN_VERSION_STRING
  cfg["eigen_version"] = EIGEN_VERSION_STRING;
#else
  cfg["eigen_version"] = std::to_string(EIGEN_WORLD_VERSION) + "." + std::to_string(EIGEN_MAJOR_VERSION) + "." +
                         std::to_string(EIGEN_MINOR_VERSION);
#endif
  return cfg;
}

PYBIND11_MODULE(_core, m) {
  m.doc() = "pEigen core extension";

  py::class_<SparseFactorized, std::shared_ptr<SparseFactorized>>(m, "SparseFactorized")
      .def("solve", &SparseFactorized::solve, py::arg("b"))
      .def_property_readonly("shape", [](const SparseFactorized &self) {
        return py::make_tuple(self.rows(), self.cols());
      });

  m.def("matmul", &core_matmul, py::arg("a"), py::arg("b"));
  m.def("solve", &core_solve, py::arg("a"), py::arg("b"), py::arg("method") = "auto");
  m.def("qr", &core_qr, py::arg("a"), py::arg("mode") = "reduced");
  m.def("svd", &core_svd, py::arg("a"), py::arg("full_matrices") = false, py::arg("method") = "auto");
  m.def("svd_compute", &core_svd_compute, py::arg("a"), py::arg("full_matrices") = false,
        py::arg("method") = "auto");
  m.def("eigh", &core_eigh, py::arg("a"), py::arg("lower") = true, py::arg("eigenvectors") = true,
        py::arg("method") = "auto");
  m.def("eigh_compute", &core_eigh_compute, py::arg("a"), py::arg("lower") = true, py::arg("method") = "auto");
  m.def("norm", &core_norm, py::arg("a"));
  m.def("cholesky", &core_cholesky, py::arg("a"), py::arg("upper") = false, py::arg("method") = "auto");
  m.def("lu", &core_lu, py::arg("a"), py::arg("permute_l") = false, py::arg("p_indices") = false,
        py::arg("method") = "auto");
  m.def("det", &core_det, py::arg("a"), py::arg("method") = "auto");
  m.def("slogdet", &core_slogdet, py::arg("a"), py::arg("method") = "auto");
  m.def("inv", &core_inv, py::arg("a"), py::arg("method") = "auto");
  m.def("lstsq", &core_lstsq, py::arg("a"), py::arg("b"), py::arg("rcond"), py::arg("method") = "auto");
  m.def("eig", &core_eig, py::arg("a"), py::arg("eigenvectors") = true, py::arg("method") = "auto");

  py::class_<DenseLU>(m, "DenseLU")
      .def(py::init<const py::array_t<double, py::array::forcecast> &, const std::string &>(), py::arg("a"),
           py::arg("method") = "auto")
      .def("solve", &DenseLU::solve, py::arg("b"))
      .def("slogdet", &DenseLU::slogdet)
      .def("det", &DenseLU::det)
      .def("factors", &DenseLU::factors, py::arg("permute_l") = false, py::arg("p_indices") = false)
      .def("l", &DenseLU::l)
      .def("u", &DenseLU::u)
      .def("p", &DenseLU::p)
      .def_property_readonly("shape", [](const DenseLU &self) { return py::make_tuple(self.rows(), self.cols()); });

  py::class_<DenseCholesky>(m, "DenseCholesky")
      .def(py::init<const py::array_t<double, py::array::forcecast> &, bool, const std::string &>(), py::arg("a"),
           py::arg("upper") = false, py::arg("method") = "auto")
      .def("solve", &DenseCholesky::solve, py::arg("b"))
      .def("logdet", &DenseCholesky::logdet)
      .def("factor", &DenseCholesky::factor)
      .def_property_readonly("upper", &DenseCholesky::upper)
      .def_property_readonly("shape", [](const DenseCholesky &self) { return py::make_tuple(self.n(), self.n()); });


  m.def("spmm", &core_spmm, py::arg("a"), py::arg("b"));
  m.def("spspmm", &core_spspmm, py::arg("a"), py::arg("b"));
  m.def("sparse_solve", &core_sparse_solve,
        py::arg("a"),
        py::arg("b"),
        py::arg("method") = "auto",
        py::arg("tol") = 1e-8,
        py::arg("maxiter") = 0,
        py::arg("preconditioner") = "none",
        py::arg("ilu_fill_factor") = 10,
        py::arg("ilu_drop_tol") = 1e-4,
        py::arg("restart") = 30);
  m.def("sparse_solve_stats", &core_sparse_solve_stats,
        py::arg("a"),
        py::arg("b"),
        py::arg("method") = "cg",
        py::arg("tol") = 1e-8,
        py::arg("maxiter") = 0,
        py::arg("preconditioner") = "none",
        py::arg("ilu_fill_factor") = 10,
        py::arg("ilu_drop_tol") = 1e-4,
        py::arg("restart") = 30);
  m.def("sparse_factorize", &core_sparse_factorize, py::arg("a"));

  py::class_<SparseCholesky>(m, "SparseCholesky")
      .def(py::init<py::object, const std::string &, const std::string &, double>(), py::arg("a"),
           py::arg("mode") = "ldlt", py::arg("ordering") = "amd", py::arg("shift") = 0.0)
      .def("refactorize", &SparseCholesky::refactorize, py::arg("a"), py::arg("shift") = py::none())
      .def("solve", &SparseCholesky::solve, py::arg("b"))
      .def("slogdet", &SparseCholesky::slogdet)
      .def_property_readonly("shape", [](const SparseCholesky &self) { return py::make_tuple(self.n(), self.n()); })
      .def_property_readonly("factor_nnz", &SparseCholesky::factor_nnz)
      .def_property_readonly("inertia", &SparseCholesky::inertia)
      .def("L", &SparseCholesky::factor_L)
      .def("D", &SparseCholesky::factor_D)
      .def("P", &SparseCholesky::pivot_order)
      .def_property_readonly("mode", &SparseCholesky::mode)
      .def_property_readonly("ordering", &SparseCholesky::ordering)
      .def_property_readonly("shift", &SparseCholesky::shift);
  py::class_<SparseLeastSquares>(m, "SparseLeastSquares")
      .def(py::init<py::object, const std::string &, double, double>(), py::arg("a"),
           py::arg("method") = "augmented", py::arg("damp") = 0.0, py::arg("alpha") = 0.0)
      .def("solve", &SparseLeastSquares::solve, py::arg("b"), py::arg("refine") = true)
      .def_property_readonly("shape",
                             [](const SparseLeastSquares &self) { return py::make_tuple(self.rows(), self.cols()); })
      .def_property_readonly("method", &SparseLeastSquares::method)
      .def_property_readonly("damp", &SparseLeastSquares::damp)
      .def_property_readonly("alpha", &SparseLeastSquares::alpha)
      .def_property_readonly("factor_nnz", &SparseLeastSquares::factor_nnz)
      .def_property_readonly("rank", &SparseLeastSquares::rank);
  m.def("eigsh", &core_eigsh, py::arg("a"), py::arg("M"), py::arg("sigma"), py::arg("k"), py::arg("which"),
        py::arg("v0"), py::arg("ncv"), py::arg("maxiter"), py::arg("tol"), py::arg("return_eigenvectors"));

  m.def("build_config", &core_build_config);
}
