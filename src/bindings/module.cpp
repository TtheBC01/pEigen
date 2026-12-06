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
#include <shared_mutex>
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

#include "common.h"

// Dense routines (dense.cpp).
void register_dense(py::module_ &m);
void register_matfuncs(py::module_ &m);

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

// Every sparse routine below is generic over the scalar type T: double, or std::complex<double>
// for complex input (Hermitian where the real routine needs symmetric). The Python layer picks T
// from the matrix and hands real right-hand sides to complex matrices as complex, and complex
// right-hand sides to real matrices as interleaved real columns (see _utils.as_real_columns).
template <typename T>
using SpMat = Eigen::SparseMatrix<T, Eigen::ColMajor, int>;
using Sparse = SpMat<double>;

using IndexArray = py::array_t<int, py::array::c_style | py::array::forcecast>;
template <typename T>
using DataArray = py::array_t<T, py::array::c_style | py::array::forcecast>;

// conj(x) that stays real for real x (Eigen's numext::conj).
template <typename T>
inline T conj_of(const T &x) {
  return Eigen::numext::conj(x);
}

// a * b without the C99 Annex G inf/NaN recovery that std::complex's operator* calls (__muldc3,
// a library call several times slower than the four multiplies). Used in the hand-written
// kernels; Eigen's own vectorized kernels compute the same thing. With non-finite input the
// result is NaN rather than a recovered infinity, which none of these routines would use.
template <typename T>
inline T mul(const T &a, const T &b) {
  if constexpr (is_complex_v<T>) {
    return T(a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real());
  } else {
    return a * b;
  }
}

template <typename T>
inline bool all_finite(const T *values, Eigen::Index n) {
  return Eigen::Map<const Vec<T>>(values, n).allFinite();
}

// Zero-copy (when possible) view of a SciPy sparse matrix as an Eigen CSC map.
//
// The Eigen::Map points into the three arrays below, so the view must own them: when SciPy stores
// indices as int64 or data in another dtype than T, the forcecast produces fresh converted arrays
// whose only reference is held here.
template <typename T>
struct SparseCscView {
  py::object owner;
  IndexArray indptr;
  IndexArray indices;
  DataArray<T> data;
  Eigen::Map<const SpMat<T>> mat;

  SparseCscView(py::object owner_, IndexArray indptr_, IndexArray indices_, DataArray<T> data_, int rows, int cols,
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

// A SciPy sparse matrix in compressed form (CSC, or CSR when allowed), canonical (sorted,
// duplicate-free), with int32 indices and values of type T. The arrays alias the SciPy matrix when
// no conversion was needed.
template <typename T>
struct CompressedView {
  py::object owner;
  IndexArray indptr;
  IndexArray indices;
  DataArray<T> data;
  int rows = 0;
  int cols = 0;
  int nnz = 0;
  bool csr = false;
};

// `matrix_obj` as a canonical SciPy CSC matrix (or CSR when allowed and it already is one). Never
// mutates the caller's matrix.
static py::object scipy_compressed(py::object matrix_obj, bool allow_csr) {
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
  // Eigen requires sorted, duplicate-free inner indices. Canonicalize a copy.
  if (!obj.attr("has_canonical_format").cast<bool>()) {
    obj = obj.attr("copy")();
    obj.attr("sum_duplicates")();
  }
  return obj;
}

static bool dtype_is_complex(const py::handle &obj) {
  return obj.attr("dtype").attr("kind").cast<std::string>() == "c";
}

// The arrays of a matrix returned by scipy_compressed, converted to int32 / T.
template <typename T>
static CompressedView<T> compressed_view(py::object obj) {
  if constexpr (!is_complex_v<T>) {
    if (dtype_is_complex(obj)) {
      throw py::type_error("internal error: complex sparse matrix passed to a real routine");
    }
  }
  const auto shape = obj.attr("shape").cast<py::tuple>();
  CompressedView<T> v;
  v.rows = checked_int32(shape[0], "row count");
  v.cols = checked_int32(shape[1], "column count");
  v.nnz = checked_int32(obj.attr("nnz"), "nonzero count");
  v.csr = obj.attr("format").cast<std::string>() == "csr";

  // Index values are bounded by the shape and nnz checked above, so narrowing to int32 is lossless.
  v.indptr = IndexArray::ensure(obj.attr("indptr"));
  v.indices = IndexArray::ensure(obj.attr("indices"));
  v.data = DataArray<T>::ensure(obj.attr("data"));
  if (!v.indptr || !v.indices || !v.data) {
    throw py::type_error(std::string("sparse matrix index/data arrays could not be converted to int32/") +
                         (is_complex_v<T> ? "complex128" : "float64"));
  }
  v.owner = std::move(obj);
  return v;
}

template <typename T>
static std::unique_ptr<SparseCscView<T>> csc_view(py::object obj) {
  CompressedView<T> v = compressed_view<T>(std::move(obj));
  return std::make_unique<SparseCscView<T>>(std::move(v.owner), std::move(v.indptr), std::move(v.indices),
                                            std::move(v.data), v.rows, v.cols, v.nnz);
}

template <typename T>
static std::unique_ptr<SparseCscView<T>> map_sparse_csc(py::object matrix_obj) {
  return csc_view<T>(scipy_compressed(std::move(matrix_obj), /*allow_csr=*/false));
}

// A right-hand side as an array of T. A complex one for a real matrix would lose its imaginary
// part in the cast; the Python layer passes those as interleaved real columns instead.
template <typename T>
static ArrayIn<T> rhs_array(const py::array &b, const char *name = "b") {
  if constexpr (!is_complex_v<T>) {
    if (b.dtype().kind() == 'c') {
      throw py::type_error(std::string(name) + " is complex but the matrix is real; pass both as complex");
    }
  }
  ArrayIn<T> out = ArrayIn<T>::ensure(b);
  if (!out) throw py::error_already_set();
  return out;
}

template <typename T>
static py::object to_scipy_csc(const SpMat<T> &mat) {
  py::module_ sparse_mod = py::module_::import("scipy.sparse");

  SpMat<T> cpy = mat;
  cpy.makeCompressed();

  py::array_t<T> data(cpy.nonZeros());
  py::array_t<int> indices(cpy.nonZeros());
  py::array_t<int> indptr(cpy.outerSize() + 1);

  std::memcpy(data.mutable_data(), cpy.valuePtr(), sizeof(T) * cpy.nonZeros());
  std::memcpy(indices.mutable_data(), cpy.innerIndexPtr(), sizeof(int) * cpy.nonZeros());
  std::memcpy(indptr.mutable_data(), cpy.outerIndexPtr(), sizeof(int) * (cpy.outerSize() + 1));

  py::tuple shape = py::make_tuple(cpy.rows(), cpy.cols());
  py::tuple args = py::make_tuple(py::make_tuple(data, indices, indptr), shape);
  return sparse_mod.attr("csc_matrix")(*args);
}

// Solves for every column of rhs in one call: SparseLU's supernodal triangular solves then work
// on the block of right-hand sides with dense kernels instead of streaming L and U once per column.
template <typename T>
static void sparse_lu_solve_into(const Eigen::SparseLU<SpMat<T>> &lu, const Eigen::Ref<const RowMat<T>> &rhs,
                                 Eigen::Map<RowMat<T>> &out) {
  if (rhs.cols() == 1) {
    out.col(0) = lu.solve(rhs.col(0));
  } else {
    const ColMat<T> b = rhs;
    const ColMat<T> x = lu.solve(b);
    out = x;
  }
  if (lu.info() != Eigen::Success) {
    throw std::runtime_error("SparseLU solve failed");
  }
}

template <typename T>
class SparseFactorized {
 public:
  explicit SparseFactorized(const SpMat<T> &a) : lu_(std::make_unique<Eigen::SparseLU<SpMat<T>>>()) {
    lu_->analyzePattern(a);
    lu_->factorize(a);
    if (lu_->info() != Eigen::Success) {
      throw std::runtime_error("sparse factorization failed");
    }
  }

  py::array_t<T> solve(const py::array &b_in) const {
    const ArrayIn<T> b = rhs_array<T>(b_in);
    std::unique_ptr<RowMat<T>> owned_b;
    const Eigen::Ref<const RowMat<T>> rhs = dense_row_ref(b, "b", owned_b);
    if (rhs.rows() != lu_->rows()) {
      throw py::value_error("factorized matrix and rhs shape mismatch");
    }

    py::array_t<T> out_arr = make_output_array<T>(rhs.rows(), rhs.cols());
    Eigen::Map<RowMat<T>> out(out_arr.mutable_data(), rhs.rows(), rhs.cols());
    sparse_lu_solve_into(*lu_, rhs, out);
    return out_arr;
  }

  Eigen::Index rows() const { return lu_->rows(); }
  Eigen::Index cols() const { return lu_->cols(); }

 private:
  std::unique_ptr<Eigen::SparseLU<SpMat<T>>> lu_;
};

// ---------------------------------------------------------------------------------------------
// Sparse Cholesky (SimplicialLDLT / SimplicialLLT)
// ---------------------------------------------------------------------------------------------

// Type-erased interface over the (simplicial LDLT | simplicial LLT | multifrontal LDLT) x
// (AMD | natural) Eigen solver instantiations. For complex T the matrix is Hermitian and the
// factorization is L D L^H (D real, or with 2x2 Hermitian blocks), or L L^H.
template <typename T>
class CholeskyBackend {
 public:
  virtual ~CholeskyBackend() = default;
  virtual void analyze(const SpMat<T> &a) = 0;
  virtual void factorize(const SpMat<T> &a, double shift) = 0;
  virtual Eigen::ComputationInfo info() const = 0;
  // Solve A x = b for all columns of b at once; writes x (row-major, same shape as b) into out.
  virtual void solve_into(const Eigen::Ref<const RowMat<T>> &b, T *out) const = 0;
  // A Hermitian determinant is real, so sign is -1, 0 or 1 for either T.
  virtual std::pair<double, double> slogdet() const = 0;
  virtual Eigen::Index factor_nnz() const = 0;
  // (positive, negative, zero) pivot counts: the inertia of the factorized matrix by Sylvester's law.
  virtual std::array<Eigen::Index, 3> inertia() const = 0;
  // The factors, in pivot order: A[p][:, p] = L D L^H for the shifted matrix, with p = pivot_order().
  // L is lower triangular with its diagonal stored (unit for LDLT); D is diagonal, or block diagonal
  // with 2x2 blocks for multifrontal LDLT, and the identity for LLT.
  virtual SpMat<T> factor_L() const = 0;
  virtual SpMat<T> factor_D() const = 0;
  // p[k] is the row of the (shifted) input matrix that became pivot k.
  virtual Eigen::VectorXi pivot_order() const = 0;
};

static Eigen::VectorXi pivot_order_from(const Eigen::PermutationMatrix<Eigen::Dynamic, Eigen::Dynamic, int> &pinv,
                                        Eigen::Index n) {
  // Eigen stores an empty permutation for the identity (natural ordering).
  if (pinv.size() == 0) return Eigen::VectorXi::LinSpaced(n, 0, static_cast<int>(n - 1));
  return pinv.indices();
}

template <typename T, typename Derived>
static SpMat<T> diagonal_sparse(const Eigen::MatrixBase<Derived> &d) {
  SpMat<T> out(d.size(), d.size());
  out.reserve(Eigen::VectorXi::Constant(d.size(), 1));
  for (Eigen::Index i = 0; i < d.size(); ++i) out.insert(i, i) = T(d[i]);
  out.makeCompressed();
  return out;
}

template <typename Solver, bool IsLDLT>
class CholeskyBackendImpl final : public CholeskyBackend<typename Solver::Scalar> {
 public:
  using T = typename Solver::Scalar;

  void analyze(const SpMat<T> &a) override { solver_.analyzePattern(a); }

  void factorize(const SpMat<T> &a, double shift) override {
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
  // The diagonal of D (or L) is real for a Hermitian matrix.
  void solve_into(const Eigen::Ref<const RowMat<T>> &b, T *out) const override {
    const auto &L = solver_.matrixL().nestedExpression();
    const Eigen::Index n = L.rows();
    const Eigen::Index k = b.cols();
    const auto &perm = solver_.permutationP();
    const bool permuted = perm.size() > 0;

    // x = P b   (Eigen convention: (P b)[perm[i]] = b[i])
    std::vector<T> x(static_cast<std::size_t>(n * k));
    for (Eigen::Index i = 0; i < n; ++i) {
      const Eigen::Index dst = permuted ? perm.indices()[i] : i;
      std::copy_n(&b(i, 0), k, &x[static_cast<std::size_t>(dst * k)]);
    }

    // Raw CSC access (columns may be uncompressed: use innerNonZeroPtr when present).
    const int *Lp = L.outerIndexPtr();
    const int *Lnz = L.innerNonZeroPtr();
    const int *Li = L.innerIndexPtr();
    const T *Lx = L.valuePtr();
    auto col_end = [&](Eigen::Index j) -> int { return Lnz ? Lp[j] + Lnz[j] : Lp[j + 1]; };

    // Reciprocal diagonal: D^{-1} for LDLT, diag(L)^{-1} for LLT (computed off the critical path).
    Vector inv_diag(n);
    if constexpr (IsLDLT) {
      inv_diag = solver_.vectorD().real().cwiseInverse();
    } else {
      for (Eigen::Index j = 0; j < n; ++j) inv_diag[j] = 1.0 / Eigen::numext::real(Lx[Lp[j]]);
    }
    constexpr int skip_diag = IsLDLT ? 0 : 1;  // LLT stores the diagonal first in each column
    T *X = x.data();

    if (k == 1) {
      // Forward: L y = x
      for (Eigen::Index j = 0; j < n; ++j) {
        if constexpr (!IsLDLT) X[j] *= inv_diag[j];
        const T xj = X[j];
        if (xj != T(0)) {
          for (int p = Lp[j] + skip_diag, e = col_end(j); p < e; ++p) X[Li[p]] -= mul(Lx[p], xj);
        }
      }
      if constexpr (IsLDLT) {
        for (Eigen::Index j = 0; j < n; ++j) X[j] *= inv_diag[j];
      }
      // Backward: L^H z = y
      for (Eigen::Index j = n - 1; j >= 0; --j) {
        T acc = X[j];
        for (int p = Lp[j] + skip_diag, e = col_end(j); p < e; ++p) acc -= mul(conj_of(Lx[p]), X[Li[p]]);
        if constexpr (!IsLDLT) acc *= inv_diag[j];
        X[j] = acc;
      }
    } else {
      // Forward: L y = x (column-oriented: scatter column j into later rows).
      for (Eigen::Index j = 0; j < n; ++j) {
        T *xj = X + j * k;
        if constexpr (!IsLDLT) {
          const double inv = inv_diag[j];
          for (Eigen::Index c = 0; c < k; ++c) xj[c] *= inv;
        }
        for (int p = Lp[j] + skip_diag, e = col_end(j); p < e; ++p) {
          const T v = Lx[p];
          T *xi = X + static_cast<Eigen::Index>(Li[p]) * k;
          for (Eigen::Index c = 0; c < k; ++c) xi[c] -= mul(v, xj[c]);
        }
      }
      if constexpr (IsLDLT) {
        for (Eigen::Index j = 0; j < n; ++j) {
          const double inv = inv_diag[j];
          T *xj = X + j * k;
          for (Eigen::Index c = 0; c < k; ++c) xj[c] *= inv;
        }
      }
      // Backward: L^H z = y (row j of L^H is column j of L, conjugated: gather from later rows).
      for (Eigen::Index j = n - 1; j >= 0; --j) {
        T *xj = X + j * k;
        for (int p = Lp[j] + skip_diag, e = col_end(j); p < e; ++p) {
          const T v = conj_of(Lx[p]);
          const T *xi = X + static_cast<Eigen::Index>(Li[p]) * k;
          for (Eigen::Index c = 0; c < k; ++c) xj[c] -= mul(v, xi[c]);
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
      const Vector d = solver_.vectorD().real();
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
      const Vector diag = solver_.matrixL().nestedExpression().diagonal().real();
      return {1.0, 2.0 * diag.array().log().sum()};
    }
  }

  Eigen::Index factor_nnz() const override { return solver_.matrixL().nestedExpression().nonZeros(); }

  SpMat<T> factor_L() const override {
    SpMat<T> L = solver_.matrixL().nestedExpression();
    if constexpr (IsLDLT) {
      // SimplicialLDLT stores L strictly lower; its unit diagonal is implicit.
      SpMat<T> identity(L.rows(), L.cols());
      identity.setIdentity();
      L = L + identity;
    }
    L.makeCompressed();
    return L;
  }

  SpMat<T> factor_D() const override {
    if constexpr (IsLDLT) {
      return diagonal_sparse<T>(solver_.vectorD().real());
    } else {
      return diagonal_sparse<T>(Vector::Ones(solver_.rows()));
    }
  }

  Eigen::VectorXi pivot_order() const override {
    return pivot_order_from(solver_.permutationPinv(), solver_.rows());
  }

  std::array<Eigen::Index, 3> inertia() const override {
    const Eigen::Index n = solver_.rows();
    if constexpr (IsLDLT) {
      const Vector d = solver_.vectorD().real();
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
template <typename T>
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
  void solve_into(const Eigen::Ref<const RowMat<T>> &b, T *out) const {
    const Eigen::Index k = b.cols();
    // X = P b: (P b)[perm[i]] = b[i]
    RowMat<T> X(n_, k);
    for (Eigen::Index i = 0; i < n_; ++i) X.row(perm_[i]) = b.row(i);
    RowMat<T> scratch(max_below_, k);
    T *x = X.data();

    // L Y = X
    for (const Super &s : supers_) {
      const T *lv = values_.data() + s.values;
      const int *rows = rows_.data() + s.rows;
      const Eigen::Index m = s.order, c = s.width, below = m - c;
      if (dense(s)) {
        Eigen::Map<const ColMat<T>> blk(lv, m, c);
        Eigen::Map<RowMat<T>> top(x + s.first * k, c, k);
        blk.topRows(c).template triangularView<Eigen::UnitLower>().solveInPlace(top);
        auto t = scratch.topRows(below);
        t.noalias() = blk.bottomRows(below) * top;
        for (Eigen::Index i = 0; i < below; ++i) X.row(rows[c + i]) -= t.row(i);
      } else {
        for (Eigen::Index j = 0; j < c; ++j) {
          const T *xj = x + (s.first + j) * k;
          const T *col = lv + j * m;
          for (Eigen::Index i = j + 1; i < m; ++i) {
            const T v = col[i];
            T *xi = x + static_cast<Eigen::Index>(rows[i]) * k;
            for (Eigen::Index q = 0; q < k; ++q) xi[q] -= mul(v, xj[q]);
          }
        }
      }
    }

    // D Z = Y, with 1x1 and 2x2 (Hermitian) blocks.
    for (Eigen::Index p = 0; p < n_; ++p) {
      T *xp = x + p * k;
      if (two_by_two_[p]) {
        T *xq = xp + k;
        const double a = dinv_[p], d = dinv_[p + 1];
        const T lo = dinv_off_[p], up = conj_of(lo);
        for (Eigen::Index q = 0; q < k; ++q) {
          const T y1 = xp[q], y2 = xq[q];
          xp[q] = a * y1 + mul(up, y2);
          xq[q] = mul(lo, y1) + d * y2;
        }
        ++p;
      } else {
        const double a = dinv_[p];
        for (Eigen::Index q = 0; q < k; ++q) xp[q] *= a;
      }
    }

    // L^H W = Z
    for (auto it = supers_.rbegin(); it != supers_.rend(); ++it) {
      const Super &s = *it;
      const T *lv = values_.data() + s.values;
      const int *rows = rows_.data() + s.rows;
      const Eigen::Index m = s.order, c = s.width, below = m - c;
      if (dense(s)) {
        Eigen::Map<const ColMat<T>> blk(lv, m, c);
        Eigen::Map<RowMat<T>> top(x + s.first * k, c, k);
        auto g = scratch.topRows(below);
        for (Eigen::Index i = 0; i < below; ++i) g.row(i) = X.row(rows[c + i]);
        top.noalias() -= blk.bottomRows(below).adjoint() * g;
        blk.topRows(c).adjoint().template triangularView<Eigen::UnitUpper>().solveInPlace(top);
      } else {
        for (Eigen::Index j = c - 1; j >= 0; --j) {
          T *xj = x + (s.first + j) * k;
          const T *col = lv + j * m;
          for (Eigen::Index i = j + 1; i < m; ++i) {
            const T v = conj_of(col[i]);
            const T *xi = x + static_cast<Eigen::Index>(rows[i]) * k;
            for (Eigen::Index q = 0; q < k; ++q) xj[q] -= mul(v, xi[q]);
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

  void build_blocks(const SpMat<T> &L) {
    const int *lp = L.outerIndexPtr();
    const int *li = L.innerIndexPtr();
    const T *lx = L.valuePtr();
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
      values_.resize(values_.size() + static_cast<std::size_t>(order * width), T(0));
      T *blk = values_.data() + s.values;
      for (Eigen::Index c = 0; c < width; ++c) {
        // Column j + c holds rows (j + c, ...) = the supernode's rows from index c on.
        std::copy(lx + lp[j + c], lx + lp[j + c + 1], blk + c * order + c);
      }
      max_below_ = std::max(max_below_, order - width);
      supers_.push_back(s);
      j += width;
    }
  }

  void build_dinv(const Vector &d, const Vec<T> &sub) {
    dinv_.assign(static_cast<std::size_t>(n_), 0.0);
    dinv_off_.assign(static_cast<std::size_t>(n_), T(0));
    two_by_two_.assign(static_cast<std::size_t>(n_), 0);
    for (Eigen::Index p = 0; p < n_; ++p) {
      if (p + 1 < n_ && sub[p] != T(0)) {
        // Inverse of the Hermitian block [[d1, conj(b)], [b, d2]] (d1, d2 real):
        // [[d2, -conj(b)], [-b, d1]] / (d1 d2 - |b|^2), scaled so that the determinant doesn't
        // overflow. dinv_off_ keeps the lower entry; the upper one is its conjugate.
        const double d1 = d[p], d2 = d[p + 1];
        const T b = sub[p];
        const double scale = std::max({std::abs(d1), std::abs(d2), static_cast<double>(std::abs(b))});
        const double a = d1 / scale, c = d2 / scale;
        const T bs = b / scale;
        const double det = a * c - Eigen::numext::abs2(bs);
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
  std::vector<T> values_;
  std::vector<double> dinv_;
  std::vector<T> dinv_off_;
  std::vector<char> two_by_two_;
};

// Eigen MultifrontalLDLT: dense frontal matrices with level-3 updates and Bunch-Kaufman-style
// 1x1 / 2x2 pivoting, so it also handles symmetric indefinite matrices stably.
//
// It has no setShift(), so the shift is applied to a copy: A + shift * I with an explicit
// diagonal. The identity contributes structural diagonal entries even when shift == 0, so the
// analyzed pattern is the same for every shift and refactorize() can change it freely.
template <typename T, typename Ordering>
class MultifrontalBackend final : public CholeskyBackend<T> {
 public:
  using Solver = Eigen::MultifrontalLDLT<SpMat<T>, Eigen::Lower, Ordering>;

  void analyze(const SpMat<T> &a) override {
    identity_.resize(a.rows(), a.cols());
    identity_.setIdentity();
    solver_.analyzePattern(shifted(a, 0.0));
  }

  void factorize(const SpMat<T> &a, double shift) override {
    std::lock_guard<std::mutex> lock(blocked_mutex_);
    blocked_.reset();
    solver_.factorize(shifted(a, shift));
  }

  Eigen::ComputationInfo info() const override { return solver_.info(); }

  // One right-hand side: Eigen's solve (vector kernels on large fronts, no extra memory).
  // Several: the supernodal blocked solve, built from the factor on first use and then kept
  // until the next factorize(). Building it costs about as much as one many-RHS solve and holds
  // a second copy of L.
  void solve_into(const Eigen::Ref<const RowMat<T>> &b, T *out) const override {
    if (b.cols() == 1) {
      const Vec<T> x = solver_.solve(Vec<T>(b.col(0)));
      std::copy_n(x.data(), x.size(), out);
      return;
    }
    std::shared_ptr<const SupernodalLDLT<T>> blocked;
    {
      std::lock_guard<std::mutex> lock(blocked_mutex_);
      if (!blocked_) blocked_ = std::make_shared<const SupernodalLDLT<T>>(solver_);
      blocked = blocked_;
    }
    blocked->solve_into(b, out);
  }

  std::pair<double, double> slogdet() const override {
    const double sign = Eigen::numext::real(solver_.signDeterminant());
    if (sign == 0.0) return {0.0, -std::numeric_limits<double>::infinity()};
    return {sign, solver_.logAbsDeterminant()};
  }

  Eigen::Index factor_nnz() const override { return solver_.nonZeros(); }

  std::array<Eigen::Index, 3> inertia() const override {
    return {solver_.numPositive(), solver_.numNegative(), solver_.numZero()};
  }

  SpMat<T> factor_L() const override {
    SpMat<T> L = solver_.matrixL();  // unit diagonal stored; keeps the explicit zeros of merged fronts
    L.makeCompressed();
    return L;
  }

  // Block diagonal D: a 2x2 block is [[d_k, conj(s_k)], [s_k, d_k+1]] with s = subDiagonal().
  SpMat<T> factor_D() const override {
    const Vector &d = solver_.vectorD();
    const Vec<T> &sub = solver_.subDiagonal();
    const Eigen::Index n = d.size();
    std::vector<Eigen::Triplet<T, int>> entries;
    entries.reserve(static_cast<std::size_t>(n) + 2 * static_cast<std::size_t>((sub.array() != T(0)).count()));
    for (Eigen::Index k = 0; k < n; ++k) {
      entries.emplace_back(static_cast<int>(k), static_cast<int>(k), T(d[k]));
      if (k + 1 < n && sub[k] != T(0)) {  // pivots k and k+1 form a 2x2 block
        entries.emplace_back(static_cast<int>(k + 1), static_cast<int>(k), sub[k]);
        entries.emplace_back(static_cast<int>(k), static_cast<int>(k + 1), conj_of(sub[k]));
      }
    }
    SpMat<T> out(n, n);
    out.setFromTriplets(entries.begin(), entries.end());
    return out;
  }

  Eigen::VectorXi pivot_order() const override {
    return pivot_order_from(solver_.permutationPinv(), solver_.rows());
  }

 private:
  SpMat<T> shifted(const SpMat<T> &a, double shift) const {
    SpMat<T> out = a + T(shift) * identity_;
    out.makeCompressed();
    return out;
  }

  Solver solver_;
  SpMat<T> identity_;
  mutable std::mutex blocked_mutex_;
  mutable std::shared_ptr<const SupernodalLDLT<T>> blocked_;
};

template <typename T>
static std::unique_ptr<CholeskyBackend<T>> make_cholesky_backend(const std::string &mode,
                                                                 const std::string &ordering) {
  using Amd = Eigen::AMDOrdering<int>;
  using Natural = Eigen::NaturalOrdering<int>;
  using S = SpMat<T>;
  if (ordering != "amd" && ordering != "natural") {
    throw py::value_error("ordering must be one of: amd, natural");
  }
  const bool amd = ordering == "amd";
  if (mode == "ldlt") {
    if (amd) return std::make_unique<CholeskyBackendImpl<Eigen::SimplicialLDLT<S, Eigen::Lower, Amd>, true>>();
    return std::make_unique<CholeskyBackendImpl<Eigen::SimplicialLDLT<S, Eigen::Lower, Natural>, true>>();
  }
  if (mode == "llt") {
    if (amd) return std::make_unique<CholeskyBackendImpl<Eigen::SimplicialLLT<S, Eigen::Lower, Amd>, false>>();
    return std::make_unique<CholeskyBackendImpl<Eigen::SimplicialLLT<S, Eigen::Lower, Natural>, false>>();
  }
  if (mode == "multifrontal") {
    if (amd) return std::make_unique<MultifrontalBackend<T, Amd>>();
    return std::make_unique<MultifrontalBackend<T, Natural>>();
  }
  throw py::value_error("mode must be one of: ldlt, llt, multifrontal");
}

// Reusable sparse Cholesky factorization of a symmetric matrix (lower triangle referenced).
//
// The symbolic analysis (ordering + elimination tree) is computed once; refactorize() reruns only
// the numeric phase for a matrix with an identical sparsity pattern. Eigen does not verify the
// pattern itself and a mismatch would write past the analyzed storage, so the pattern is stored
// and checked here.
//
// refactorize() overwrites the factor in place while other threads may be solving with it (the
// GIL is released for both, and free-threaded Python has none), so it holds mutex_ exclusively
// and everything that reads the factor holds it shared. The lock is only taken with the GIL
// released, so a thread waiting for it never blocks threads waiting for the GIL.
template <typename T>
class SparseCholesky {
 public:
  SparseCholesky(py::object a, const std::string &mode, const std::string &ordering, double shift)
      : backend_(make_cholesky_backend<T>(mode, ordering)), mode_(mode), ordering_(ordering) {
    const auto view = map_sparse_csc<T>(std::move(a));
    if (view->mat.rows() != view->mat.cols()) {
      throw py::value_error("cholesky requires a square sparse matrix");
    }
    n_ = view->mat.rows();
    outer_.assign(view->indptr.data(), view->indptr.data() + view->indptr.size());
    inner_.assign(view->indices.data(), view->indices.data() + view->mat.nonZeros());

    const SpMat<T> mat = view->mat;
    backend_->analyze(mat);
    factorize_checked(mat, shift);
  }

  void refactorize(py::object a, std::optional<double> shift) {
    const auto view = map_sparse_csc<T>(std::move(a));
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
    const SpMat<T> mat = m;
    factorize_checked(mat, shift);  // no shift: keep the current one
  }

  py::array_t<T> solve(const py::array &b_in) const {
    const ArrayIn<T> b = rhs_array<T>(b_in);
    std::unique_ptr<RowMat<T>> owned_b;
    const Eigen::Ref<const RowMat<T>> rhs = dense_row_ref(b, "b", owned_b);
    if (rhs.rows() != n_) {
      throw py::value_error("factorized matrix and rhs shape mismatch");
    }
    py::array_t<T> out = make_output_array<T>(rhs.rows(), rhs.cols());
    T *out_ptr = out.mutable_data();
    reading([&] { backend_->solve_into(rhs, out_ptr); });
    return out;
  }

  py::tuple slogdet() const {
    const auto res = reading([&] { return backend_->slogdet(); });
    return py::make_tuple(res.first, res.second);
  }

  Eigen::Index n() const { return n_; }
  Eigen::Index factor_nnz() const {
    return reading([&] { return backend_->factor_nnz(); });
  }
  py::tuple inertia() const {
    const auto in = reading([&] { return backend_->inertia(); });
    return py::make_tuple(in[0], in[1], in[2]);
  }
  py::object factor_L() const { return to_scipy_csc(reading([&] { return backend_->factor_L(); })); }
  py::object factor_D() const { return to_scipy_csc(reading([&] { return backend_->factor_D(); })); }
  py::array_t<std::int64_t> pivot_order() const {
    const Eigen::VectorXi p = reading([&] { return backend_->pivot_order(); });
    py::array_t<std::int64_t> out(p.size());
    std::copy(p.data(), p.data() + p.size(), out.mutable_data());
    return out;
  }
  const std::string &mode() const { return mode_; }
  const std::string &ordering() const { return ordering_; }
  double shift() const {
    return reading([&] { return shift_; });
  }

 private:
  // Runs f, which must not touch Python objects, with the GIL released and mutex_ held shared.
  template <typename F>
  auto reading(F &&f) const {
    py::gil_scoped_release release;
    std::shared_lock<std::shared_mutex> lock(mutex_);
    return f();
  }

  // Only one triangle is read, so a complex matrix that is symmetric rather than Hermitian (common
  // in wave problems with absorbing boundaries) would be factored as some other matrix. Its
  // diagonal gives it away: a Hermitian diagonal is real.
  static void check_hermitian_diagonal(const SpMat<T> &mat) {
    if constexpr (is_complex_v<T>) {
      double re = 0.0, im = 0.0;
      for (Eigen::Index j = 0; j < mat.outerSize(); ++j) {
        for (typename SpMat<T>::InnerIterator it(mat, j); it; ++it) {
          if (it.row() != j) continue;
          re = std::max(re, std::abs(it.value().real()));
          im = std::max(im, std::abs(it.value().imag()));
        }
      }
      if (im > 1e-12 * re) {
        throw py::value_error(
            "a complex matrix must be Hermitian for cholesky, but its diagonal has imaginary parts; "
            "for a complex symmetric (non-Hermitian) matrix use solve(method='lu') or factorize()");
      }
    }
  }

  void factorize_checked(const SpMat<T> &mat, std::optional<double> shift) {
    check_hermitian_diagonal(mat);
    Eigen::ComputationInfo info;
    {
      py::gil_scoped_release release;
      std::unique_lock<std::shared_mutex> lock(mutex_);
      shift_ = shift.value_or(shift_);
      backend_->factorize(mat, shift_);
      info = backend_->info();
    }
    if (info != Eigen::Success) {
      raise_linalg_error(mode_ == "llt"            ? "matrix is not positive definite (Cholesky LLT failed)"
                         : mode_ == "multifrontal" ? "matrix is singular or not finite (multifrontal LDLT failed)"
                                                   : "matrix is singular (Cholesky LDLT hit a zero pivot)");
    }
  }

  std::unique_ptr<CholeskyBackend<T>> backend_;
  std::vector<int> outer_;
  std::vector<int> inner_;
  Eigen::Index n_ = 0;
  std::string mode_;
  std::string ordering_;
  double shift_ = 0.0;
  mutable std::shared_mutex mutex_;  // guards the factor in backend_, and shift_
};

// ---------------------------------------------------------------------------------------------
// Sparse least squares: minimize ||A x - b||^2 + damp^2 ||x||^2
// ---------------------------------------------------------------------------------------------

// Maximum matching of columns to rows: MC21-style depth-first search with lookahead, written
// iteratively so long augmenting paths cannot overflow the stack. Column positions k are visited
// in order; column order[k] of `a` is matched to row result[k], or -1 if the matrix is
// structurally rank deficient there.
template <typename T>
static std::vector<int> match_columns_to_rows(const SpMat<T> &a, const std::vector<int> &order) {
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
template <typename T>
class LeastSquaresQR {
 public:
  explicit LeastSquaresQR(const SpMat<T> &s) : rows_(static_cast<int>(s.rows())), cols_(static_cast<int>(s.cols())) {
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
      for (typename SpMat<T>::InnerIterator it(s, col_order_[k]); it; ++it) {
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
    std::vector<Eigen::Triplet<T, int>> entries;
    entries.reserve(static_cast<std::size_t>(s.nonZeros()));
    for (int k = 0; k < n; ++k) {
      for (typename SpMat<T>::InnerIterator it(s, col_order_[k]); it; ++it) {
        entries.emplace_back(new_row[it.row()], k, it.value());
      }
    }
    SpMat<T> permuted(m, n);
    permuted.setFromTriplets(entries.begin(), entries.end());
    permuted.makeCompressed();
    qr_.compute(permuted);
  }

  bool ok() const { return qr_.info() == Eigen::Success; }
  Eigen::Index rank() const { return qr_.rank(); }
  Eigen::Index factor_nnz() const { return qr_.matrixR().nonZeros(); }

  // b has rows_ rows (row-major); writes the cols_ x k solution, row-major, into out.
  //
  // This is SparseQR::solve() spelled out: that also stores its status in a member, so two
  // threads solving with one factorization would race on it.
  void solve_into(const Eigen::Ref<const RowMat<T>> &b, T *out) const {
    ColMat<T> permuted(rows_, b.cols());
    for (int i = 0; i < rows_; ++i) permuted.row(i) = b.row(row_order_[i]);
    const ColMat<T> qtb = qr_.matrixQ().adjoint() * permuted;
    const Eigen::Index rank = qr_.rank();
    ColMat<T> r_solved = ColMat<T>::Zero(cols_, b.cols());
    r_solved.topRows(rank) =
        qr_.matrixR().topLeftCorner(rank, rank).template triangularView<Eigen::Upper>().solve(qtb.topRows(rank));
    const ColMat<T> y = qr_.colsPermutation() * r_solved;
    Eigen::Map<RowMat<T>> x(out, cols_, b.cols());
    for (int k = 0; k < cols_; ++k) x.row(col_order_[k]) = y.row(k);
  }

 private:
  int rows_;
  int cols_;
  std::vector<int> col_order_;  // column k of the factored matrix is column col_order_[k] of s
  std::vector<int> row_order_;  // row i of the factored matrix is row row_order_[i] of s
  Eigen::SparseQR<SpMat<T>, Eigen::NaturalOrdering<int>> qr_;
};

// Reusable solver for min ||A x - b||^2 + damp^2 ||x||^2 with a sparse A (m x n).
//
//   augmented: multifrontal LDL^H (threshold pivoting) of the Hermitian indefinite system
//              [[alpha I, A], [A^H, -(damp^2 / alpha) I]] [r / alpha; x] = [b; 0]
//   normal:    simplicial LDL^H of A^H A + damp^2 I, solved against A^H b
//   qr:        sparse Householder QR of A (with damp I stacked below it when damp > 0)
// (A^H = A^T for real A.)
template <typename T>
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
    const auto view = map_sparse_csc<T>(std::move(a));
    m_ = view->mat.rows();
    n_ = view->mat.cols();
    if (!all_finite(view->data.data(), view->mat.nonZeros())) throw py::value_error("a contains non-finite values");
    if (m_ == 0 || n_ == 0) return;  // the solution is x = 0

    if (method_ == "augmented") backend_ = make_cholesky_backend<T>("multifrontal", "amd");
    if (method_ == "normal") backend_ = make_cholesky_backend<T>("ldlt", "amd");
    const SpMat<T> mat = view->mat;
    std::string failure;
    {
      py::gil_scoped_release release;
      if (method_ == "augmented") failure = factor_augmented(mat, alpha);
      else if (method_ == "normal") failure = factor_normal(mat);
      else failure = factor_qr(mat);
    }
    if (!failure.empty()) raise_linalg_error(failure);
  }

  py::array_t<T> solve(const py::array &b_in, bool refine) const {
    const ArrayIn<T> b = rhs_array<T>(b_in);
    std::unique_ptr<RowMat<T>> owned_b;
    const Eigen::Ref<const RowMat<T>> rhs = dense_row_ref(b, "b", owned_b);
    if (rhs.rows() != m_) {
      throw py::value_error("b must have " + std::to_string(m_) + " rows to match a");
    }
    const Eigen::Index k = rhs.cols();
    py::array_t<T> out = make_output_array<T>(n_, k);
    T *out_ptr = out.mutable_data();
    if (m_ == 0 || n_ == 0) {
      std::fill_n(out_ptr, n_ * k, T(0));
      return out;
    }
    bool diverged = false;
    {
      py::gil_scoped_release release;
      Eigen::Map<RowMat<T>> x(out_ptr, n_, k);
      if (method_ == "augmented") {
        diverged = solve_augmented(rhs, x, refine);
      } else if (method_ == "normal") {
        diverged = solve_normal(rhs, x, refine);
      } else if (damp_ > 0.0) {
        RowMat<T> stacked = RowMat<T>::Zero(m_ + n_, k);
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

  static double relative_correction(const RowMat<T> &d, const Eigen::Ref<const RowMat<T>> &x) {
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
  bool refine_loop(RowMat<T> &z, const Residual &residual, const XPart &xpart) const {
    RowMat<T> r(z.rows(), z.cols());
    RowMat<T> d(z.rows(), z.cols());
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

  bool solve_augmented(const Eigen::Ref<const RowMat<T>> &b, Eigen::Map<RowMat<T>> &x, bool refine) const {
    const Eigen::Index m = m_;
    const Eigen::Index n = n_;
    const Eigen::Index k = b.cols();
    RowMat<T> rhs = RowMat<T>::Zero(m + n, k);
    rhs.topRows(m) = b;
    RowMat<T> z(m + n, k);
    backend_->solve_into(rhs, z.data());
    bool diverged = false;
    if (refine) {
      const double lower_right = (damp_ * damp_) / alpha_;
      // r = [b; 0] - [[alpha I, A], [A^H, -(damp^2/alpha) I]] [s; x]
      const auto residual = [&](const RowMat<T> &zz, RowMat<T> &r) {
        r.topRows(m) = b - alpha_ * zz.topRows(m) - mat_ * zz.bottomRows(n);
        r.bottomRows(n) = lower_right * zz.bottomRows(n) - at_ * zz.topRows(m);
      };
      const auto xpart = [&](const RowMat<T> &v) { return v.bottomRows(n); };
      diverged = refine_loop(z, residual, xpart);
    }
    x = z.bottomRows(n);
    return diverged;
  }

  bool solve_normal(const Eigen::Ref<const RowMat<T>> &b, Eigen::Map<RowMat<T>> &x, bool refine) const {
    const RowMat<T> atb = at_ * b;
    RowMat<T> z(n_, b.cols());
    backend_->solve_into(atb, z.data());
    bool diverged = false;
    if (refine) {
      // r = A^H (b - A x) - damp^2 x: the residual of the normal equations computed from A itself,
      // never from the rounded A^H A.
      const double d2 = damp_ * damp_;
      const auto residual = [&](const RowMat<T> &zz, RowMat<T> &r) {
        const RowMat<T> res = b - mat_ * zz;
        r = at_ * res - d2 * zz;
      };
      const auto xpart = [](const RowMat<T> &v) -> const RowMat<T> & { return v; };
      diverged = refine_loop(z, residual, xpart);
    }
    x = z;
    return diverged;
  }

  static double max_abs(const SpMat<T> &a) {
    double v = 0.0;
    for (Eigen::Index i = 0; i < a.nonZeros(); ++i) v = std::max(v, static_cast<double>(std::abs(a.valuePtr()[i])));
    return v;
  }

  std::string factor_augmented(const SpMat<T> &a, double alpha) {
    alpha_ = alpha > 0.0 ? alpha : default_alpha(a);
    const int m = static_cast<int>(m_);
    const int n = static_cast<int>(n_);
    mat_ = a;
    at_ = a.adjoint();  // column i is row i of A, conjugated, row indices sorted
    const SpMat<T> &at = at_;
    // Lower triangle of the augmented matrix, built column by column.
    const Eigen::Index nnz = m_ + at.nonZeros() + n_;
    if (nnz > std::numeric_limits<int>::max()) return "augmented system exceeds the 32-bit index range";
    SpMat<T> k(m + n, m + n);
    k.resizeNonZeros(nnz);
    int *outer = k.outerIndexPtr();
    int *inner = k.innerIndexPtr();
    T *val = k.valuePtr();
    int pos = 0;
    for (int i = 0; i < m; ++i) {
      outer[i] = pos;
      inner[pos] = i;
      val[pos++] = alpha_;
      for (typename SpMat<T>::InnerIterator it(at, i); it; ++it) {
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
  static double default_alpha(const SpMat<T> &a) {
    const double v = max_abs(a);
    return v > 0.0 ? v : 1.0;
  }

  std::string factor_normal(const SpMat<T> &a) {
    mat_ = a;
    at_ = a.adjoint();
    SpMat<T> ata = at_ * a;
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
    const SpMat<T> d = backend_->factor_D();
    const Vector diag = d.diagonal().real();
    const double dmax = diag.maxCoeff();
    const double dmin = diag.minCoeff();
    if (!(dmin > std::numeric_limits<double>::epsilon() * dmax)) return msg;
    return {};
  }

  std::string factor_qr(const SpMat<T> &a) {
    if (damp_ > 0.0) {
      // [A; damp I]: each column gets one extra entry in row m + j.
      SpMat<T> stacked(m_ + n_, n_);
      stacked.reserve(column_counts(a, 1));
      for (Eigen::Index j = 0; j < n_; ++j) {
        for (typename SpMat<T>::InnerIterator it(a, j); it; ++it) stacked.insert(it.row(), j) = it.value();
        stacked.insert(m_ + j, j) = T(damp_);
      }
      stacked.makeCompressed();
      qr_ = std::make_unique<LeastSquaresQR<T>>(stacked);
    } else {
      qr_ = std::make_unique<LeastSquaresQR<T>>(a);
    }
    if (!qr_->ok()) return "sparse QR factorization failed";
    return {};
  }

  static Eigen::VectorXi column_counts(const SpMat<T> &a, int extra) {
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
  std::unique_ptr<CholeskyBackend<T>> backend_;  // augmented, normal
  SpMat<T> mat_;                                 // augmented, normal: A, for refinement residuals
  SpMat<T> at_;                                  // augmented, normal: A^H
  std::unique_ptr<LeastSquaresQR<T>> qr_;        // qr
};

// ---------------------------------------------------------------------------------------------
// Sparse symmetric eigenproblems (eigsh): thick-restart Lanczos with a spectral transformation
// ---------------------------------------------------------------------------------------------

// y = A x for a symmetric (Hermitian) CSC matrix, gathered row by row: row j of A is column j,
// conjugated.
template <typename T>
static void symmetric_matvec(const SpMat<T> &a, const T *x, T *y) {
  const int *ptr = a.outerIndexPtr();
  const int *idx = a.innerIndexPtr();
  const T *val = a.valuePtr();
  const Eigen::Index n = a.cols();
  for (Eigen::Index j = 0; j < n; ++j) {
    T acc(0);
    for (int q = ptr[j]; q < ptr[j + 1]; ++q) acc += mul(conj_of(val[q]), x[idx[q]]);
    y[j] = acc;
  }
}

// `obj` is a canonical SciPy CSC matrix (scipy_compressed).
template <typename T>
static SpMat<T> symmetric_sparse_input(py::object obj, const char *name) {
  const auto view = csc_view<T>(std::move(obj));
  if (view->mat.rows() != view->mat.cols()) {
    throw py::value_error(std::string(name) + " must be a square sparse matrix");
  }
  SpMat<T> mat = view->mat;
  mat.makeCompressed();
  const Eigen::Index nnz = mat.nonZeros();
  if (nnz == 0) return mat;
  const Eigen::Map<const Vec<T>> values(mat.valuePtr(), nnz);
  if (!values.allFinite()) throw py::value_error(std::string(name) + " contains non-finite values");
  // Lanczos multiplies by the whole matrix while the LDL^T factorization reads only its lower
  // triangle, so a nonsymmetric input would give silently inconsistent results.
  const SpMat<T> diff = mat - SpMat<T>(mat.adjoint());
  const double asym = diff.nonZeros() ? Eigen::Map<const Vec<T>>(diff.valuePtr(), diff.nonZeros()).cwiseAbs().maxCoeff()
                                      : 0.0;
  if (asym > 1e-10 * values.cwiseAbs().maxCoeff()) {
    throw py::value_error(std::string(name) + (is_complex_v<T> ? " must be Hermitian" : " must be symmetric") +
                          " (eigsh multiplies by the full matrix; pass both triangles)");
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

template <typename T>
struct LanczosOutput {
  Vector theta;      // the k wanted Ritz values, in preference order
  ColMat<T> vectors;  // their Ritz vectors (n x k), B-orthonormal; empty unless requested
  Eigen::Index nconv = 0;
  Eigen::Index restarts = 0;
  Eigen::Index op_applications = 0;
  bool converged = false;
  bool b_indefinite = false;  // met x with x^T B x < 0: B (M) is not positive semi-definite
};

// Thick-restart Lanczos (Wu & Simon) with full B-orthogonalization, for an operator OP that is
// self-adjoint in the inner product <x, y> = x^H B y (B = I unless `generalized`). The basis is
// complex for complex T, but the projected matrix H stays real: its diagonal x^H OP x is real for
// a self-adjoint OP, and the off-diagonal entries are norms.
//
//   op(v, bv, out):  out = OP v, given v and B v
//   bop(x, out):     out = B x (only called when `generalized`)
//
// The basis V (n x m) stays B-orthonormal, H (tridiagonal, or arrowhead plus tridiagonal after a
// restart) is the projected matrix V^T B OP V, and OP V = V H + beta v_m e_m^T up to rounding. After each cycle the `keep` most wanted Ritz vectors
// and the residual direction v_m become the new basis, which turns H into an arrowhead matrix;
// Lanczos then continues from there. A Ritz pair (theta, V y) has residual norm |beta y_m|.
template <typename T, typename Op, typename BOp>
static LanczosOutput<T> thick_restart_lanczos(Eigen::Index n, Eigen::Index k, Eigen::Index m, const std::string &which,
                                              double tol, Eigen::Index maxiter, Vec<T> start, bool transformed,
                                              bool generalized, bool want_vectors, Op &&op, BOp &&bop) {
  using Index = Eigen::Index;
  const double eps = std::numeric_limits<double>::epsilon();
  const double eps23 = std::pow(eps, 2.0 / 3.0);
  if (!(tol > 0.0)) tol = eps;

  LanczosOutput<T> out;
  ColMat<T> V(n, m + 1);
  ColMat<T> BV(generalized ? n : 0, generalized ? m + 1 : 0);
  Vec<T> w(n), bw(generalized ? n : 0), coef(m + 1), pass(m + 1);
  ColMatrix H = ColMatrix::Zero(m, m);
  std::mt19937_64 rng(0x5eed1234abcdULL);
  std::uniform_real_distribution<double> uniform(-1.0, 1.0);
  auto randomize = [&](Vec<T> &x) {
    for (Index i = 0; i < n; ++i) {
      if constexpr (is_complex_v<T>) {
        const double re = uniform(rng);
        x[i] = T(re, uniform(rng));
      } else {
        x[i] = uniform(rng);
      }
    }
  };

  // Iterated classical Gram-Schmidt (DGKS) of x against the first `cols` basis vectors in the B
  // inner product (coefficients (B V)^H x need no product with B). Adds the coefficients to `acc`
  // if given. Returns false when x is numerically in their span.
  auto orthogonalize = [&](Index cols, Vec<T> &x, Vec<T> *acc) -> bool {
    double before = x.norm();
    if (!(before > 0.0)) return false;
    if (cols == 0) return true;
    for (int it = 0; it < 4; ++it) {
      if (generalized) {
        pass.head(cols).noalias() = BV.leftCols(cols).adjoint() * x;
      } else {
        pass.head(cols).noalias() = V.leftCols(cols).adjoint() * x;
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
  auto store = [&](Index j, Vec<T> &x) -> double {
    double norm = 0.0;
    if (generalized) {
      bop(x.data(), bw.data());
      const double sq = Eigen::numext::real(x.dot(bw));  // x^H M x
      // Rounding can make x^H M x slightly negative for x in the null space of a semidefinite M;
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
      Vec<T> bs(generalized ? n : 0);
      if (generalized) bop(w.data(), bs.data());
      Vec<T> y(n);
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
      H(j, j) = Eigen::numext::real(coef[j]);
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
    ColMat<T> ysel(m, keep);  // real Ritz coefficients, in the basis's scalar type for the products
    for (Index c = 0; c < keep; ++c) ysel.col(c) = Y.col(pref[static_cast<std::size_t>(c)]).template cast<T>();
    {
      const ColMat<T> vk = V.leftCols(m) * ysel;
      V.leftCols(keep) = vk;
      V.col(keep) = V.col(m);
      if (generalized) {
        const ColMat<T> bvk = BV.leftCols(m) * ysel;
        BV.leftCols(keep) = bvk;
        BV.col(keep) = BV.col(m);
      }
    }
    H.setZero();
    for (Index c = 0; c < keep; ++c) {
      H(c, c) = theta[pref[static_cast<std::size_t>(c)]];
      H(c, keep) = H(keep, c) = beta * Eigen::numext::real(ysel(m - 1, c));
    }
    l = keep;
  }

  out.theta.resize(k);
  ColMat<T> ywant(m, k);
  for (Index c = 0; c < k; ++c) {
    const Index i = pref[static_cast<std::size_t>(c)];
    out.theta[c] = theta[i];
    ywant.col(c) = Y.col(i).template cast<T>();
  }
  if (want_vectors) out.vectors = V.leftCols(m) * ywant;
  return out;
}

// eigsh(A, k, M, sigma, which, ...): k eigenpairs of A x = lambda M x (M = I if None), A and M
// symmetric (Hermitian for complex T), M positive definite. Lanczos runs on
//   M None, sigma None:  OP = A                        (theta = lambda)
//   M None, sigma:       OP = (A - sigma I)^-1         (theta = 1 / (lambda - sigma))
//   M,      sigma None:  OP = M^-1 A,       B = M      (theta = lambda)
//   M,      sigma:       OP = (A - sigma M)^-1 M, B = M (theta = 1 / (lambda - sigma))
// with `which` applied to theta, as in SciPy/ARPACK.
template <typename T>
static py::object eigsh_impl(py::object a, py::object m_obj, std::optional<double> sigma, Eigen::Index k,
                             const std::string &which, std::optional<py::array> v0, Eigen::Index ncv,
                             Eigen::Index maxiter, double tol, bool return_eigenvectors) {
  const SpMat<T> A = symmetric_sparse_input<T>(std::move(a), "a");
  const Eigen::Index n = A.rows();
  const bool generalized = !m_obj.is_none();
  SpMat<T> M;
  if (generalized) {
    M = symmetric_sparse_input<T>(std::move(m_obj), "M");
    if (M.rows() != n) throw py::value_error("M must have the same shape as a");
    if (n > 0 && M.diagonal().real().minCoeff() < 0.0) {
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

  Vec<T> start(n);
  if (v0) {
    const ArrayIn<T> arr = rhs_array<T>(*v0, "v0");
    if (arr.ndim() != 1 || arr.shape(0) != n) throw py::value_error("v0 must have shape (n,)");
    for (Eigen::Index i = 0; i < n; ++i) start[i] = arr.at(i);
    if (!start.allFinite()) throw py::value_error("v0 contains non-finite values");
  } else {
    std::mt19937_64 rng(0x9e3779b97f4a7c15ULL);
    std::uniform_real_distribution<double> uniform(-1.0, 1.0);
    for (Eigen::Index i = 0; i < n; ++i) {
      if constexpr (is_complex_v<T>) {
        const double re = uniform(rng);
        start[i] = T(re, uniform(rng));
      } else {
        start[i] = uniform(rng);
      }
    }
  }

  // Factorization for the transformation: A - sigma M (or A - sigma I), or M itself.
  std::unique_ptr<CholeskyBackend<T>> solver;
  const bool transformed = sigma.has_value() || generalized;
  if (sigma || generalized) {
    SpMat<T> target;
    if (sigma) {
      SpMat<T> shift = generalized ? M : SpMat<T>(n, n);
      if (!generalized) shift.setIdentity();
      target = A - T(*sigma) * shift;
    } else {
      target = M;
    }
    target.makeCompressed();
    solver = std::make_unique<MultifrontalBackend<T, Eigen::AMDOrdering<int>>>();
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

  auto solve = [&](const T *rhs, T *x) { solver->solve_into(Eigen::Map<const RowMat<T>>(rhs, n, 1), x); };
  Vec<T> scratch(n);
  auto op = [&](const T *v, const T *bv, T *y) {
    if (sigma) {
      solve(generalized ? bv : v, y);  // (A - sigma M)^-1 M v, with M v given
    } else if (generalized) {
      symmetric_matvec(A, v, scratch.data());
      solve(scratch.data(), y);  // M^-1 A v
    } else {
      symmetric_matvec(A, v, y);
    }
  };
  auto bop = [&](const T *x, T *y) { symmetric_matvec(M, x, y); };

  LanczosOutput<T> res;
  {
    py::gil_scoped_release release;
    res = thick_restart_lanczos<T>(n, k, ncv, which, tol, maxiter, std::move(start), transformed, generalized,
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
  ColMat<T> vecs(n, k);
  for (Eigen::Index c = 0; c < k; ++c) vecs.col(c) = res.vectors.col(order[static_cast<std::size_t>(c)]);
  return py::make_tuple(vector_to_numpy(w), assign_to_output(vecs));
}

static py::object core_eigsh(py::object a, py::object m_obj, std::optional<double> sigma, Eigen::Index k,
                             const std::string &which, std::optional<py::array> v0, Eigen::Index ncv,
                             Eigen::Index maxiter, double tol, bool return_eigenvectors) {
  if (which != "LM" && which != "SM" && which != "LA" && which != "SA" && which != "BE") {
    throw py::value_error("which must be one of: LM, SM, LA, SA, BE");
  }
  a = scipy_compressed(std::move(a), /*allow_csr=*/false);
  if (!m_obj.is_none()) m_obj = scipy_compressed(std::move(m_obj), /*allow_csr=*/false);
  // Complex if any input is: a real matrix pair with a complex start vector still has complex
  // eigenvectors (a phase times the real ones).
  const bool complex = dtype_is_complex(a) || (!m_obj.is_none() && dtype_is_complex(m_obj)) ||
                       (v0 && v0->dtype().kind() == 'c');
  if (complex) {
    return eigsh_impl<cdouble>(std::move(a), std::move(m_obj), sigma, k, which, std::move(v0), ncv, maxiter, tol,
                               return_eigenvectors);
  }
  return eigsh_impl<double>(std::move(a), std::move(m_obj), sigma, k, which, std::move(v0), ncv, maxiter, tol,
                            return_eigenvectors);
}

// Sparse @ dense with a row-major right-hand side and result, so every nonzero A(i, j) touches a
// contiguous row of k values: CSR gathers into output row i, CSC scatters from B row j. (Eigen's
// generic sparse * dense kernel walks one column of B at a time, which strides through row-major
// data; on large inputs that was up to ~30x slower than SciPy.)
template <typename T>
static void spmm_kernel(const CompressedView<T> &a, const Eigen::Ref<const RowMat<T>> &b, T *out) {
  const Eigen::Index k = b.cols();
  const Eigen::Index ldb = b.outerStride();
  const int *ptr = a.indptr.data();
  const int *idx = a.indices.data();
  const T *val = a.data.data();
  const T *B = b.data();

  if (a.csr) {
    for (Eigen::Index i = 0; i < a.rows; ++i) {
      T *o = out + i * k;
      if (k == 1) {
        T acc(0);
        for (int q = ptr[i]; q < ptr[i + 1]; ++q) acc += mul(val[q], B[static_cast<Eigen::Index>(idx[q]) * ldb]);
        o[0] = acc;
        continue;
      }
      std::fill_n(o, k, T(0));
      for (int q = ptr[i]; q < ptr[i + 1]; ++q) {
        const T v = val[q];
        const T *bj = B + static_cast<Eigen::Index>(idx[q]) * ldb;
        for (Eigen::Index c = 0; c < k; ++c) o[c] += mul(v, bj[c]);
      }
    }
    return;
  }

  std::fill_n(out, static_cast<Eigen::Index>(a.rows) * k, T(0));
  for (Eigen::Index j = 0; j < a.cols; ++j) {
    const T *bj = B + j * ldb;
    if (k == 1) {
      const T bv = bj[0];
      for (int q = ptr[j]; q < ptr[j + 1]; ++q) out[idx[q]] += mul(val[q], bv);
      continue;
    }
    for (int q = ptr[j]; q < ptr[j + 1]; ++q) {
      const T v = val[q];
      T *o = out + static_cast<Eigen::Index>(idx[q]) * k;
      for (Eigen::Index c = 0; c < k; ++c) o[c] += mul(v, bj[c]);
    }
  }
}

template <typename T>
static py::array_t<T> spmm_impl(py::object a, const py::array &b_in) {
  const CompressedView<T> sparse = compressed_view<T>(std::move(a));
  const ArrayIn<T> b = rhs_array<T>(b_in);
  std::unique_ptr<RowMat<T>> owned_b;
  const Eigen::Ref<const RowMat<T>> rhs = dense_row_ref(b, "b", owned_b);

  if (sparse.cols != rhs.rows()) {
    throw py::value_error("spmm dimension mismatch");
  }

  py::array_t<T> out = make_output_array<T>(sparse.rows, rhs.cols());
  T *out_ptr = out.mutable_data();
  {
    py::gil_scoped_release release;
    spmm_kernel(sparse, rhs, out_ptr);
  }
  return out;
}

// A complex b with a real sparse a is passed by the Python layer as interleaved real columns.
static py::object core_spmm(py::object a, const py::array &b) {
  a = scipy_compressed(std::move(a), /*allow_csr=*/true);
  if (dtype_is_complex(a)) return spmm_impl<cdouble>(std::move(a), b);
  return spmm_impl<double>(std::move(a), b);
}

template <typename T>
static py::object spspmm_impl(py::object a, py::object b) {
  const auto sparse_a = csc_view<T>(std::move(a));
  const auto sparse_b = csc_view<T>(std::move(b));

  if (sparse_a->mat.cols() != sparse_b->mat.rows()) {
    throw py::value_error("spspmm dimension mismatch");
  }

  // Plain A * B uses Eigen's conservative product; (A * B).pruned() selects a separate, slower
  // product algorithm. Dropping exact zeros afterwards gives the same result.
  SpMat<T> out;
  {
    py::gil_scoped_release release;
    out = sparse_a->mat * sparse_b->mat;
    out.prune(T(0));
    out.makeCompressed();
  }
  return to_scipy_csc<T>(out);
}

// The product is complex if either factor is (the real one is promoted, as in SciPy).
static py::object core_spspmm(py::object a, py::object b) {
  a = scipy_compressed(std::move(a), /*allow_csr=*/false);
  b = scipy_compressed(std::move(b), /*allow_csr=*/false);
  if (dtype_is_complex(a) || dtype_is_complex(b)) return spspmm_impl<cdouble>(std::move(a), std::move(b));
  return spspmm_impl<double>(std::move(a), std::move(b));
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

// `mat` is a sparse matrix, or any operator with `mat * x` (the matrix-free complex MINRES).
template <typename T, typename Mat>
static double true_relative_residual(const Mat &mat, const Vec<T> &b, const Vec<T> &x) {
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

template <typename T, typename Solver, typename Mat>
static IterativeStats iterative_solve_checked(Solver &solver,
                                              const Mat &mat,
                                              const Vec<T> &b,
                                              Vec<T> &x,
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
    const Vec<T> guess = x;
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
template <typename T, typename Solver, typename Mat>
static IterativeStats run_iterative(Solver &solver,
                                    const Mat &mat,
                                    const Eigen::Ref<const RowMat<T>> &rhs,
                                    Eigen::Map<RowMat<T>> *out,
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
  Vec<T> b(mat.rows());
  Vec<T> x(mat.rows());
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

// For complex T, CG and MINRES need a Hermitian matrix and GMRES / BiCGSTAB any nonsingular one.
template <typename T>
static IterativeStats run_conjugate_gradient(const SpMat<T> &mat,
                                             const Eigen::Ref<const RowMat<T>> &rhs,
                                             Eigen::Map<RowMat<T>> *out,
                                             const std::string &preconditioner,
                                             double tol,
                                             int maxiter,
                                             int ilu_fill_factor,
                                             double ilu_drop_tol) {
  constexpr int UpLo = Eigen::Lower | Eigen::Upper;
  const std::string name = "ConjugateGradient";
  if (preconditioner == "none") {
    Eigen::ConjugateGradient<SpMat<T>, UpLo, Eigen::IdentityPreconditioner> cg;
    return run_iterative(cg, mat, rhs, out, tol, maxiter, name);
  }
  if (preconditioner == "jacobi") {
    Eigen::ConjugateGradient<SpMat<T>, UpLo, Eigen::DiagonalPreconditioner<T> > cg;
    return run_iterative(cg, mat, rhs, out, tol, maxiter, name);
  }
  if (preconditioner == "ichol") {
    // Symmetric preconditioner, as CG requires. Eigen's IncompleteCholesky (zero fill beyond the
    // pattern of A) reads the lower triangle, applies diagonal scaling, and retries with a growing
    // diagonal shift if the factorization breaks down. We keep the matrix's own ordering: a
    // fill-reducing ordering such as AMD weakens zero-fill IC badly (on a 100x100 5-point
    // Laplacian, 154 CG iterations with AMD vs 77 in natural order, against 186 unpreconditioned).
    Eigen::ConjugateGradient<SpMat<T>, UpLo,
                             Eigen::IncompleteCholesky<T, Eigen::Lower, Eigen::NaturalOrdering<int> > >
        cg;
    return run_iterative(cg, mat, rhs, out, tol, maxiter, name);
  }
  if (preconditioner == "ilu") {
    check_ilu_parameters(ilu_fill_factor, ilu_drop_tol);
    // Deprecated for CG: IncompleteLUT is not symmetric, which breaks CG's assumptions.
    Eigen::ConjugateGradient<SpMat<T>, UpLo, Eigen::IncompleteLUT<T> > cg;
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

// The real embedding E = [[Re A, -Im A], [Im A, Re A]] of a complex matrix A, applied without
// forming it: E [xr; xi] = [Re z; Im z] with z = A (xr + i xi), read straight from A's complex CSC
// arrays. A product with E then costs one complex product; storing E would read four real
// entries (and four indices) per complex one. It plugs into Eigen's iterative solvers as a
// matrix-free operator (Eigen's "matrix-free solvers" pattern).
class RealEmbedding;
namespace Eigen {
namespace internal {
template <>
struct traits<RealEmbedding> : public traits<Eigen::SparseMatrix<double>> {};
}  // namespace internal
}  // namespace Eigen

class RealEmbedding : public Eigen::EigenBase<RealEmbedding> {
 public:
  using Scalar = double;
  using RealScalar = double;
  using StorageIndex = int;
  enum { ColsAtCompileTime = Eigen::Dynamic, MaxColsAtCompileTime = Eigen::Dynamic, IsRowMajor = false };

  explicit RealEmbedding(const SpMat<cdouble> &a) : a_(&a) {}
  Eigen::Index rows() const { return 2 * a_->rows(); }
  Eigen::Index cols() const { return 2 * a_->cols(); }
  const SpMat<cdouble> &complex_matrix() const { return *a_; }

  template <typename Rhs>
  Eigen::Product<RealEmbedding, Rhs, Eigen::AliasFreeProduct> operator*(const Eigen::MatrixBase<Rhs> &x) const {
    return Eigen::Product<RealEmbedding, Rhs, Eigen::AliasFreeProduct>(*this, x.derived());
  }

  // y += alpha E x, scattering column j of A times z_j = x[j] + i x[n + j].
  void apply_add(const double *x, double *y, double alpha) const {
    const SpMat<cdouble> &a = *a_;
    const Eigen::Index m = a.rows();
    const Eigen::Index n = a.cols();
    const int *ap = a.outerIndexPtr();
    const int *nz = a.innerNonZeroPtr();
    const int *ai = a.innerIndexPtr();
    const cdouble *ax = a.valuePtr();
    double *yr = y;
    double *yi = y + m;
    for (Eigen::Index j = 0; j < n; ++j) {
      const double zr = alpha * x[j], zi = alpha * x[n + j];
      if (zr == 0.0 && zi == 0.0) continue;
      const int end = nz ? ap[j] + nz[j] : ap[j + 1];
      for (int q = ap[j]; q < end; ++q) {
        const double vr = ax[q].real(), vi = ax[q].imag();
        yr[ai[q]] += vr * zr - vi * zi;
        yi[ai[q]] += vr * zi + vi * zr;
      }
    }
  }

 private:
  const SpMat<cdouble> *a_;
};

namespace Eigen {
namespace internal {
template <typename Rhs>
struct generic_product_impl<RealEmbedding, Rhs, SparseShape, DenseShape, GemvProduct>
    : generic_product_impl_base<RealEmbedding, Rhs, generic_product_impl<RealEmbedding, Rhs>> {
  template <typename Dest>
  static void evalTo(Dest &dst, const RealEmbedding &lhs, const Rhs &rhs) {
    dst.setZero();
    scaleAndAddTo(dst, lhs, rhs, 1.0);
  }
  template <typename Dest>
  static void scaleAndAddTo(Dest &dst, const RealEmbedding &lhs, const Rhs &rhs, const double &alpha) {
    const Eigen::Ref<const Eigen::VectorXd> x(rhs);
    Eigen::Ref<Eigen::VectorXd> y(dst);
    lhs.apply_add(x.data(), y.data(), alpha);
  }
};
}  // namespace internal
}  // namespace Eigen

// Jacobi for the embedding: 1 / |Re a_jj| on both halves (a Hermitian diagonal is real), the
// positive definite scaling MINRES needs, as AbsDiagonalPreconditioner does for real matrices.
class EmbeddedAbsJacobi {
 public:
  EmbeddedAbsJacobi() = default;
  EmbeddedAbsJacobi &analyzePattern(const RealEmbedding &) { return *this; }
  EmbeddedAbsJacobi &factorize(const RealEmbedding &op) {
    const SpMat<cdouble> &a = op.complex_matrix();
    const Eigen::Index n = a.cols();
    inv_.setOnes(2 * n);
    for (Eigen::Index j = 0; j < n; ++j) {
      for (SpMat<cdouble>::InnerIterator it(a, j); it; ++it) {
        if (it.row() == j && it.value().real() != 0.0) {
          inv_[j] = inv_[n + j] = 1.0 / std::abs(it.value().real());
        }
      }
    }
    return *this;
  }
  EmbeddedAbsJacobi &compute(const RealEmbedding &op) { return factorize(op); }
  template <typename Rhs>
  Eigen::VectorXd solve(const Eigen::MatrixBase<Rhs> &b) const {
    return inv_.cwiseProduct(b);
  }
  Eigen::ComputationInfo info() const { return Eigen::Success; }

 private:
  Eigen::VectorXd inv_;
};

// Complex Hermitian MINRES. Eigen's MINRES is real-only, so it runs on the equivalent real
// symmetric system E [Re x; Im x] = [Re b; Im b] with the matrix-free embedding E above. That
// takes the same number of iterations: for a Hermitian A the optimal residual polynomial has real
// coefficients, so allowing complex ones (which the embedding does not) gains nothing. Its
// residual norms equal the complex ones, so tol keeps its meaning.
static IterativeStats run_minres(const SpMat<cdouble> &mat,
                                 const Eigen::Ref<const RowMat<cdouble>> &rhs,
                                 Eigen::Map<RowMat<cdouble>> *out,
                                 const std::string &preconditioner,
                                 double tol,
                                 int maxiter) {
  constexpr int UpLo = Eigen::Lower | Eigen::Upper;
  const Eigen::Index n = mat.rows();
  const Eigen::Index k = rhs.cols();
  const RealEmbedding op(mat);
  RowMatrix b(2 * n, k);
  b.topRows(n) = rhs.real();
  b.bottomRows(n) = rhs.imag();
  RowMatrix x(out != nullptr ? 2 * n : 0, k);
  Eigen::Map<RowMatrix> x_map(x.data(), x.rows(), k);
  Eigen::Map<RowMatrix> *x_out = out != nullptr ? &x_map : nullptr;
  const std::string name = "MINRES";
  const std::string hint = "; MINRES requires a Hermitian matrix with both triangles stored "
                           "(use method='gmres' or 'bicgstab' otherwise)";
  IterativeStats st;
  if (preconditioner == "none") {
    Eigen::MINRES<RealEmbedding, UpLo, Eigen::IdentityPreconditioner> solver;
    st = run_iterative<double>(solver, op, b, x_out, tol, maxiter, name, hint);
  } else if (preconditioner == "jacobi") {
    Eigen::MINRES<RealEmbedding, UpLo, EmbeddedAbsJacobi> solver;
    st = run_iterative<double>(solver, op, b, x_out, tol, maxiter, name, hint);
  } else {
    throw py::value_error("preconditioner for method='minres' must be one of: none, jacobi "
                          "(MINRES needs a symmetric positive definite preconditioner)");
  }
  if (out != nullptr) {
    out->real() = x.topRows(n);
    out->imag() = x.bottomRows(n);
  }
  return st;
}

template <typename T>
static IterativeStats run_gmres(const SpMat<T> &mat,
                                const Eigen::Ref<const RowMat<T>> &rhs,
                                Eigen::Map<RowMat<T>> *out,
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
    Eigen::GMRES<SpMat<T>, Eigen::IdentityPreconditioner> solver;
    solver.set_restart(restart);
    return run_iterative(solver, mat, rhs, out, tol, maxiter, name);
  }
  if (preconditioner == "jacobi") {
    Eigen::GMRES<SpMat<T>, Eigen::DiagonalPreconditioner<T> > solver;
    solver.set_restart(restart);
    return run_iterative(solver, mat, rhs, out, tol, maxiter, name);
  }
  if (preconditioner == "ilu") {
    check_ilu_parameters(ilu_fill_factor, ilu_drop_tol);
    Eigen::GMRES<SpMat<T>, Eigen::IncompleteLUT<T> > solver;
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
template <typename T>
static IterativeStats run_named_iterative(const std::string &method,
                                          const SpMat<T> &mat,
                                          const Eigen::Ref<const RowMat<T>> &rhs,
                                          Eigen::Map<RowMat<T>> *out,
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
    Eigen::BiCGSTAB<SpMat<T>> solver;
    return run_iterative(solver, mat, rhs, out, tol, maxiter, "BiCGSTAB");
  }
  throw py::value_error("method must be one of: auto, lu, cholesky, cg, minres, gmres, bicgstab");
}

template <typename T>
static py::array_t<T> sparse_solve_impl(py::object a,
                                              const py::array &b_in,
                                              const std::string &method,
                                              double tol,
                                              int maxiter,
                                              const std::string &preconditioner,
                                              int ilu_fill_factor,
                                              double ilu_drop_tol,
                                              int restart) {
  const auto sparse = csc_view<T>(std::move(a));
  const ArrayIn<T> b = rhs_array<T>(b_in);
  std::unique_ptr<RowMat<T>> owned_b;
  const Eigen::Ref<const RowMat<T>> rhs = dense_row_ref(b, "b", owned_b);

  if (sparse->mat.rows() != sparse->mat.cols()) {
    throw py::value_error("sparse solve requires square matrix");
  }
  if (sparse->mat.rows() != rhs.rows()) {
    throw py::value_error("sparse solve shape mismatch");
  }

  py::array_t<T> out_arr = make_output_array<T>(rhs.rows(), rhs.cols());
  Eigen::Map<RowMat<T>> out(out_arr.mutable_data(), rhs.rows(), rhs.cols());

  const int effective_maxiter = maxiter > 0 ? maxiter : static_cast<int>(sparse->mat.rows() * 2);
  const double effective_tol = tol > 0.0 ? tol : 1e-8;

  if (method == "auto" || method == "lu") {
    if (preconditioner != "none") {
      throw py::value_error("preconditioner applies only to the iterative methods (cg, minres, gmres)");
    }
    Eigen::SparseLU<SpMat<T>> lu;
    lu.analyzePattern(sparse->mat);
    lu.factorize(sparse->mat);
    if (lu.info() != Eigen::Success) {
      throw std::runtime_error("SparseLU factorization failed");
    }
    sparse_lu_solve_into(lu, rhs, out);
    return out_arr;
  }

  run_named_iterative<T>(method, sparse->mat, rhs, &out, preconditioner, effective_tol, effective_maxiter,
                      restart, ilu_fill_factor, ilu_drop_tol);
  return out_arr;
}

template <typename T>
static py::dict sparse_solve_stats_impl(py::object a,
                                        const py::array &b_in,
                                        const std::string &method,
                                        double tol,
                                        int maxiter,
                                        const std::string &preconditioner,
                                        int ilu_fill_factor,
                                        double ilu_drop_tol,
                                        int restart) {
  const auto sparse = csc_view<T>(std::move(a));
  const ArrayIn<T> b = rhs_array<T>(b_in);
  std::unique_ptr<RowMat<T>> owned_b;
  const Eigen::Ref<const RowMat<T>> rhs = dense_row_ref(b, "b", owned_b);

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

  const IterativeStats stats = run_named_iterative<T>(method, sparse->mat, rhs, nullptr, preconditioner,
                                                   effective_tol, effective_maxiter, restart,
                                                   ilu_fill_factor, ilu_drop_tol);

  py::dict out;
  out["iterations"] = stats.iterations;
  out["error"] = stats.error;
  out["residual"] = stats.residual;
  return out;
}

template <typename T>
static py::object sparse_factorize_impl(py::object a) {
  const auto sparse = csc_view<T>(std::move(a));
  if (sparse->mat.rows() != sparse->mat.cols()) {
    throw py::value_error("factorize requires square sparse matrix");
  }
  return py::cast(std::make_shared<SparseFactorized<T>>(sparse->mat));
}

// The entry points take the matrix's dtype from SciPy; b must be complex for a complex matrix
// (a real b is promoted) and real for a real one (rhs_array rejects a complex b).
static py::object core_sparse_solve(py::object a, const py::array &b, const std::string &method, double tol,
                                    int maxiter, const std::string &preconditioner, int ilu_fill_factor,
                                    double ilu_drop_tol, int restart) {
  a = scipy_compressed(std::move(a), /*allow_csr=*/false);
  if (dtype_is_complex(a)) {
    return sparse_solve_impl<cdouble>(std::move(a), b, method, tol, maxiter, preconditioner, ilu_fill_factor,
                                      ilu_drop_tol, restart);
  }
  return sparse_solve_impl<double>(std::move(a), b, method, tol, maxiter, preconditioner, ilu_fill_factor,
                                   ilu_drop_tol, restart);
}

static py::dict core_sparse_solve_stats(py::object a, const py::array &b, const std::string &method, double tol,
                                        int maxiter, const std::string &preconditioner, int ilu_fill_factor,
                                        double ilu_drop_tol, int restart) {
  if (method == "auto" || method == "lu" || method == "cholesky") {
    throw py::value_error("solve_stats is only supported for the iterative methods: cg, minres, gmres, bicgstab");
  }
  a = scipy_compressed(std::move(a), /*allow_csr=*/false);
  if (dtype_is_complex(a)) {
    return sparse_solve_stats_impl<cdouble>(std::move(a), b, method, tol, maxiter, preconditioner, ilu_fill_factor,
                                            ilu_drop_tol, restart);
  }
  return sparse_solve_stats_impl<double>(std::move(a), b, method, tol, maxiter, preconditioner, ilu_fill_factor,
                                         ilu_drop_tol, restart);
}

static py::object core_sparse_factorize(py::object a) {
  a = scipy_compressed(std::move(a), /*allow_csr=*/false);
  if (dtype_is_complex(a)) return sparse_factorize_impl<cdouble>(std::move(a));
  return sparse_factorize_impl<double>(std::move(a));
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

template <typename T>
static void register_sparse_classes(py::module_ &m, const std::string &suffix) {
  py::class_<SparseFactorized<T>, std::shared_ptr<SparseFactorized<T>>>(m, ("SparseFactorized" + suffix).c_str())
      .def("solve", &SparseFactorized<T>::solve, py::arg("b"))
      .def_property_readonly("shape", [](const SparseFactorized<T> &self) {
        return py::make_tuple(self.rows(), self.cols());
      });

  py::class_<SparseCholesky<T>>(m, ("SparseCholesky" + suffix).c_str())
      .def(py::init<py::object, const std::string &, const std::string &, double>(), py::arg("a"),
           py::arg("mode") = "ldlt", py::arg("ordering") = "amd", py::arg("shift") = 0.0)
      .def("refactorize", &SparseCholesky<T>::refactorize, py::arg("a"), py::arg("shift") = py::none())
      .def("solve", &SparseCholesky<T>::solve, py::arg("b"))
      .def("slogdet", &SparseCholesky<T>::slogdet)
      .def_property_readonly("shape",
                             [](const SparseCholesky<T> &self) { return py::make_tuple(self.n(), self.n()); })
      .def_property_readonly("factor_nnz", &SparseCholesky<T>::factor_nnz)
      .def_property_readonly("inertia", &SparseCholesky<T>::inertia)
      .def("L", &SparseCholesky<T>::factor_L)
      .def("D", &SparseCholesky<T>::factor_D)
      .def("P", &SparseCholesky<T>::pivot_order)
      .def_property_readonly("mode", &SparseCholesky<T>::mode)
      .def_property_readonly("ordering", &SparseCholesky<T>::ordering)
      .def_property_readonly("shift", &SparseCholesky<T>::shift);

  py::class_<SparseLeastSquares<T>>(m, ("SparseLeastSquares" + suffix).c_str())
      .def(py::init<py::object, const std::string &, double, double>(), py::arg("a"),
           py::arg("method") = "augmented", py::arg("damp") = 0.0, py::arg("alpha") = 0.0)
      .def("solve", &SparseLeastSquares<T>::solve, py::arg("b"), py::arg("refine") = true)
      .def_property_readonly(
          "shape", [](const SparseLeastSquares<T> &self) { return py::make_tuple(self.rows(), self.cols()); })
      .def_property_readonly("method", &SparseLeastSquares<T>::method)
      .def_property_readonly("damp", &SparseLeastSquares<T>::damp)
      .def_property_readonly("alpha", &SparseLeastSquares<T>::alpha)
      .def_property_readonly("factor_nnz", &SparseLeastSquares<T>::factor_nnz)
      .def_property_readonly("rank", &SparseLeastSquares<T>::rank);
}

// The module declares that it runs without the GIL on free-threaded Python (3.14t and later):
// everything it shares between calls is immutable after construction or behind a lock.
PYBIND11_MODULE(_core, m, py::mod_gil_not_used()) {
  m.doc() = "pEigen core extension";

  // SparseCholesky and SparseLeastSquares take the matrix as is: the Python layer picks the class
  // by dtype (the *Complex classes for complex matrices).
  register_sparse_classes<double>(m, "");
  register_sparse_classes<cdouble>(m, "Complex");

  register_dense(m);
  register_matfuncs(m);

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
  m.def("eigsh", &core_eigsh, py::arg("a"), py::arg("M"), py::arg("sigma"), py::arg("k"), py::arg("which"),
        py::arg("v0"), py::arg("ncv"), py::arg("maxiter"), py::arg("tol"), py::arg("return_eigenvectors"));

  m.def("build_config", &core_build_config);
}
