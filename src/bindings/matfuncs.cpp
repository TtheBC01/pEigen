// Schur and Hessenberg decompositions and matrix functions: peigen.linalg.schur, hessenberg, expm,
// sqrtm, logm, fractional_matrix_power.
//
// The matrix functions are Eigen's algorithms (contrib/Eigen/MatrixFunctions): expm's scaling and
// squaring Pade approximant, Eigen's real quasi-triangular square root, and its triangular kernels
// for logm and the fractional power, applied to the whole Schur form, as Eigen itself does for the
// power. The surrounding steps go to LAPACK and BLAS when the build has them: the Schur form (gees,
// 2.2-2.8x faster than Eigen's unblocked RealSchur and ComplexSchur at n = 500), expm's linear solve
// (Eigen's complex PartialPivLU solve was half of a complex expm's time) and its products. With
// method="eigen", Eigen does the Schur form and the whole expm.
//
// For real input, sqrtm, logm and the fractional power are real when no eigenvalue lies on the
// closed negative real axis (their principal values are then real) and complex otherwise, as in
// SciPy; the real Schur form says which, exactly, instead of a tolerance on the result's imaginary
// part.

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/complex.h>

#include <Eigen/Dense>
#include <contrib/Eigen/MatrixFunctions>

#include "common.h"
#include "dense_common.h"

namespace peigen_matfuncs {

// Principal square root of a complex number, exact for negative reals (libc++'s std::sqrt goes
// through polar form: sqrt(-4) = 1.2e-16 + 2i).
cdouble principal_sqrt(cdouble z) {
  const double x = z.real();
  const double y = z.imag();
  if (x == 0.0 && y == 0.0) return {0.0, y};
  const double t = std::sqrt(0.5 * std::abs(x) + 0.5 * std::hypot(x, y));  // halves first: no overflow near DBL_MAX
  if (x >= 0.0) return {t, y / (2.0 * t)};
  return {std::abs(y) / (2.0 * t), std::copysign(t, y)};
}

// Principal square root of an upper triangular matrix (Bjorck-Hammarling), column by column: column
// j of R solves (R[:j, :j] + R[j, j] I) x = t[:j, j], by back substitution with column updates. A 0/0
// entry (two zero eigenvalues, as in the zero matrix) is taken as 0; a nonzero over zero gives inf,
// a matrix with no square root.
ColMat<cdouble> sqrt_triangular(const ColMat<cdouble> &t) {
  const Eigen::Index n = t.rows();
  ColMat<cdouble> r = ColMat<cdouble>::Zero(n, n);
  Eigen::VectorXcd x;
  for (Eigen::Index j = 0; j < n; ++j) {
    r(j, j) = principal_sqrt(t(j, j));
    x = t.col(j).head(j);
    for (Eigen::Index i = j - 1; i >= 0; --i) {
      const cdouble denom = r(i, i) + r(j, j);
      x[i] = (x[i] == 0.0 && denom == 0.0) ? cdouble(0.0) : x[i] / denom;
      x.head(i).noalias() -= r.col(i).head(i) * x[i];
    }
    r.col(j).head(j) = x;
  }
  return r;
}

}  // namespace peigen_matfuncs

namespace Eigen {
// Eigen's matrix logarithm and fractional power kernels take repeated triangular square roots with
// an unqualified call, matrix_sqrt_triangular(T, sqrtT), so argument-dependent lookup also finds this
// non-template overload, which beats Eigen's template as an exact match. It is the column-oriented
// kernel above, 2.3x faster than Eigen's row-by-column one at n = 500 (10 ms against 23), where
// Eigen's made a real logm 1.5x slower than SciPy's. (Were the call ever qualified, Eigen's own
// kernel would run: slower, not wrong.)
inline void matrix_sqrt_triangular(const ColMat<cdouble> &arg, ColMat<cdouble> &result) {
  result = peigen_matfuncs::sqrt_triangular(arg);
}
}  // namespace Eigen

namespace {

using peigen_matfuncs::sqrt_triangular;

using CMat = ColMat<cdouble>;
using RMat = ColMat<double>;

// ---------------------------------------------------------------------------------------------
// Products and solves
// ---------------------------------------------------------------------------------------------

enum class Op { None, Adjoint };

// a * op(b). Complex products go through Accelerate's newer zgemm when present (Eigen's BLAS path
// calls the classic one, about 1.6x slower).
template <typename T>
ColMat<T> gemm(const ColMat<T> &a, const ColMat<T> &b, Op opb = Op::None) {
  const Eigen::Index m = a.rows();
  const Eigen::Index n = opb == Op::None ? b.cols() : b.rows();
  ColMat<T> c(m, n);
#if defined(PEIGEN_LAPACK_ENABLED) && defined(__APPLE__) && defined(PEIGEN_ACCELERATE_LAPACK)
  if constexpr (is_complex_v<T>) {
    const Eigen::Index k = a.cols();
    if (&zgemm_newlapack != nullptr && m > 0 && n > 0 && k > 0) {
      const lapack_int lm = static_cast<lapack_int>(m);
      const lapack_int ln = static_cast<lapack_int>(n);
      const lapack_int lk = static_cast<lapack_int>(k);
      const lapack_int lda = static_cast<lapack_int>(a.outerStride());
      const lapack_int ldb = static_cast<lapack_int>(b.outerStride());
      const lapack_int ldc = static_cast<lapack_int>(c.outerStride());
      const cdouble one = 1.0;
      const cdouble zero = 0.0;
      const char ta = 'N';
      const char tb = opb == Op::None ? 'N' : 'C';
      zgemm_newlapack(&ta, &tb, &lm, &ln, &lk, &one, a.data(), &lda, b.data(), &ldb, &zero, c.data(), &ldc, 1, 1);
      return c;
    }
  }
#endif
  if (opb == Op::None) {
    c.noalias() = a * b;
  } else {
    c.noalias() = a * b.adjoint();
  }
  return c;
}

// a^-1 b, by LU with partial pivoting (LAPACK gesv when use_lapack). Throws on an exactly singular a.
template <typename T>
ColMat<T> solve_square(ColMat<T> a, ColMat<T> b, bool use_lapack) {
#if defined(PEIGEN_LAPACK_ENABLED)
  if (use_lapack) {
    const lapack_int n = static_cast<lapack_int>(a.rows());
    const lapack_int nrhs = static_cast<lapack_int>(b.cols());
    const lapack_int lda = static_cast<lapack_int>(a.outerStride());
    const lapack_int ldb = static_cast<lapack_int>(b.outerStride());
    std::vector<lapack_int> ipiv(static_cast<std::size_t>(std::max<lapack_int>(1, n)));
    lapack_int info = 0;
    if constexpr (is_complex_v<T>) {
      PEIGEN_ZLAPACK(zgesv)(&n, &nrhs, a.data(), &lda, ipiv.data(), b.data(), &ldb, &info);
    } else {
      dgesv_(&n, &nrhs, a.data(), &lda, ipiv.data(), b.data(), &ldb, &info);
    }
    if (info > 0) throw LinAlgFailure("singular matrix");
    if (info < 0) throw std::runtime_error("LAPACK " + lname<T>("dgesv", "zgesv") + " failed with info=" + std::to_string(info));
    return b;
  }
#else
  (void)use_lapack;
#endif
  const Eigen::PartialPivLU<ColMat<T>> lu(a);
  if ((lu.matrixLU().diagonal().array() == T(0)).any()) throw LinAlgFailure("singular matrix");
  return lu.solve(b);
}

// a^k for an integer k by binary powering (k < 0 inverts a first).
template <typename T>
ColMat<T> integer_power(const ColMat<T> &a, std::int64_t k, bool use_lapack) {
  const Eigen::Index n = a.rows();
  ColMat<T> base = k < 0 ? solve_square<T>(a, ColMat<T>::Identity(n, n), use_lapack) : a;
  std::uint64_t e = k < 0 ? static_cast<std::uint64_t>(-(k + 1)) + 1 : static_cast<std::uint64_t>(k);
  ColMat<T> result = ColMat<T>::Identity(n, n);
  bool first = true;
  while (e != 0) {
    if (e & 1U) {
      result = first ? base : gemm<T>(result, base);
      first = false;
    }
    e >>= 1U;
    if (e != 0) base = gemm<T>(base, base);
  }
  return result;
}

// ---------------------------------------------------------------------------------------------
// Schur form
// ---------------------------------------------------------------------------------------------

// a = z t z^H: t upper triangular (complex) or quasi-triangular with 1x1 and 2x2 diagonal blocks
// (real); z unitary.
template <typename T>
struct SchurForm {
  ColMat<T> t;
  ColMat<T> z;
};

#if defined(PEIGEN_LAPACK_ENABLED)
// gees: a becomes t (2x2 blocks in standard form for real a), z the Schur vectors.
void lapack_gees(RMat &a, RMat &z) {
  const lapack_int n = static_cast<lapack_int>(a.rows());
  const lapack_int lda = static_cast<lapack_int>(a.outerStride());
  z.resize(n, n);
  const lapack_int ldz = static_cast<lapack_int>(z.outerStride());
  std::vector<double> wr(static_cast<std::size_t>(n)), wi(static_cast<std::size_t>(n));
  const char jobvs = 'V';
  const char sort = 'N';
  lapack_int sdim = 0;
  lapack_int info = 0;
  lapack_int lwork = -1;
  double query = 0.0;
  auto *gees = &dgees_;
#if defined(__APPLE__) && defined(PEIGEN_ACCELERATE_LAPACK)
  if (&dgees_newlapack != nullptr) gees = &dgees_newlapack;
#endif
  gees(&jobvs, &sort, nullptr, &n, a.data(), &lda, &sdim, wr.data(), wi.data(), z.data(), &ldz, &query, &lwork,
       nullptr, &info, 1, 1);
  if (info == 0) {
    lwork = lwork_from(query);
    std::vector<double> work(static_cast<std::size_t>(lwork));
    gees(&jobvs, &sort, nullptr, &n, a.data(), &lda, &sdim, wr.data(), wi.data(), z.data(), &ldz, work.data(),
         &lwork, nullptr, &info, 1, 1);
  }
  if (info > 0) throw LinAlgFailure("Schur decomposition did not converge");
  if (info < 0) throw std::runtime_error("LAPACK dgees failed with info=" + std::to_string(info));
}

void lapack_gees(CMat &a, CMat &z) {
  const lapack_int n = static_cast<lapack_int>(a.rows());
  const lapack_int lda = static_cast<lapack_int>(a.outerStride());
  z.resize(n, n);
  const lapack_int ldz = static_cast<lapack_int>(z.outerStride());
  std::vector<cdouble> w(static_cast<std::size_t>(n));
  std::vector<double> rwork(static_cast<std::size_t>(n));
  const char jobvs = 'V';
  const char sort = 'N';
  lapack_int sdim = 0;
  lapack_int info = 0;
  lapack_int lwork = -1;
  cdouble query = 0.0;
  // Accelerate's classic zgees_, not PEIGEN_ZLAPACK: like zgeev, it is faster than the newer one
  // (2.2x at n = 50, 1.3x at n = 500, the same at n = 200).
  zgees_(&jobvs, &sort, nullptr, &n, a.data(), &lda, &sdim, w.data(), z.data(), &ldz, &query, &lwork, rwork.data(),
         nullptr, &info, 1, 1);
  if (info == 0) {
    lwork = lwork_from(query);
    std::vector<cdouble> work(static_cast<std::size_t>(lwork));
    zgees_(&jobvs, &sort, nullptr, &n, a.data(), &lda, &sdim, w.data(), z.data(), &ldz, work.data(), &lwork,
           rwork.data(), nullptr, &info, 1, 1);
  }
  if (info > 0) throw LinAlgFailure("Schur decomposition did not converge");
  if (info < 0) throw std::runtime_error("LAPACK zgees failed with info=" + std::to_string(info));
}

// trsen: reorder the Schur form so the selected eigenvalues lead; returns the number selected (a
// complex conjugate pair of a real matrix counts twice, and is moved when either one is selected).
lapack_int lapack_trsen(RMat &t, RMat &z, std::vector<lapack_int> &select) {
  const lapack_int n = static_cast<lapack_int>(t.rows());
  const lapack_int ldt = static_cast<lapack_int>(t.outerStride());
  const lapack_int ldz = static_cast<lapack_int>(z.outerStride());
  std::vector<double> wr(static_cast<std::size_t>(n)), wi(static_cast<std::size_t>(n));
  std::vector<double> work(static_cast<std::size_t>(std::max<lapack_int>(1, n)));
  const lapack_int lwork = std::max<lapack_int>(1, n);
  lapack_int iwork = 0;
  const lapack_int liwork = 1;
  const char job = 'N';
  const char compq = 'V';
  lapack_int m = 0;
  lapack_int info = 0;
  double s = 0.0;
  double sep = 0.0;
  dtrsen_(&job, &compq, select.data(), &n, t.data(), &ldt, z.data(), &ldz, wr.data(), wi.data(), &m, &s, &sep,
          work.data(), &lwork, &iwork, &liwork, &info, 1, 1);
  if (info == 1) throw LinAlgFailure("Schur reordering failed: eigenvalues too close to separate");
  if (info != 0) throw std::runtime_error("LAPACK dtrsen failed with info=" + std::to_string(info));
  return m;
}

lapack_int lapack_trsen(CMat &t, CMat &z, std::vector<lapack_int> &select) {
  const lapack_int n = static_cast<lapack_int>(t.rows());
  const lapack_int ldt = static_cast<lapack_int>(t.outerStride());
  const lapack_int ldz = static_cast<lapack_int>(z.outerStride());
  std::vector<cdouble> w(static_cast<std::size_t>(n));
  cdouble work = 0.0;
  const lapack_int lwork = 1;
  const char job = 'N';
  const char compq = 'V';
  lapack_int m = 0;
  lapack_int info = 0;
  double s = 0.0;
  double sep = 0.0;
  PEIGEN_ZLAPACK(ztrsen)(&job, &compq, select.data(), &n, t.data(), &ldt, z.data(), &ldz, w.data(), &m, &s, &sep,
                         &work, &lwork, &info, 1, 1);
  if (info != 0) throw std::runtime_error("LAPACK ztrsen failed with info=" + std::to_string(info));
  return m;
}
#endif

// Schur form of a square, finite, nonempty matrix (call with the GIL released).
template <typename T>
SchurForm<T> schur_form(ColMat<T> a, const std::string &resolved) {
  SchurForm<T> out;
  const Eigen::Index n = a.rows();
  if (resolved == "lapack") {
#if defined(PEIGEN_LAPACK_ENABLED)
    lapack_gees(a, out.z);
    out.t = std::move(a);
#endif
  } else if constexpr (is_complex_v<T>) {
    const Eigen::ComplexSchur<ColMat<T>> schur(a);
    if (schur.info() != Eigen::Success) throw LinAlgFailure("Schur decomposition did not converge");
    out.t = schur.matrixT();
    out.z = schur.matrixU();
  } else {
    const Eigen::RealSchur<ColMat<T>> schur(a);
    if (schur.info() != Eigen::Success) throw LinAlgFailure("Schur decomposition did not converge");
    out.t = schur.matrixT();
    out.z = schur.matrixU();
  }
  // Exact zeros below the (sub)diagonal, whatever the backend left there.
  const Eigen::Index below = is_complex_v<T> ? 1 : 2;
  for (Eigen::Index j = 0; j < n; ++j) {
    for (Eigen::Index i = j + below; i < n; ++i) out.t(i, j) = T(0);
  }
  return out;
}

// True where t has a 2x2 block starting at row i.
inline bool block_starts(const RMat &t, Eigen::Index i) { return i + 1 < t.rows() && t(i + 1, i) != 0.0; }

// Eigenvalues on the diagonal of a Schur form (a conjugate pair per 2x2 block of a real one,
// positive imaginary part first, as LAPACK orders them).
Eigen::VectorXcd schur_eigenvalues(const CMat &t) { return t.diagonal(); }

Eigen::VectorXcd schur_eigenvalues(const RMat &t) {
  const Eigen::Index n = t.rows();
  Eigen::VectorXcd w(n);
  for (Eigen::Index i = 0; i < n; ++i) {
    if (block_starts(t, i)) {
      const double a = t(i, i), b = t(i, i + 1), c = t(i + 1, i), d = t(i + 1, i + 1);
      const double half = 0.5 * (a - d);
      const cdouble root = std::sqrt(cdouble(half * half + b * c));
      const cdouble lambda = 0.5 * (a + d) + root;
      w[i] = cdouble(lambda.real(), std::abs(lambda.imag()));
      w[i + 1] = std::conj(w[i]);
      ++i;
    } else {
      w[i] = t(i, i);
    }
  }
  return w;
}

// Converts a real Schur form to the complex one, rotating each 2x2 block to triangular form with
// one Givens rotation (as scipy.linalg.rsf2csf).
SchurForm<cdouble> real_to_complex_schur(const SchurForm<double> &rs) {
  SchurForm<cdouble> cs{rs.t.cast<cdouble>(), rs.z.cast<cdouble>()};
  CMat &t = cs.t;
  CMat &z = cs.z;
  const Eigen::Index n = t.rows();
  for (Eigen::Index m = n - 1; m > 0; --m) {
    if (rs.t(m, m - 1) == 0.0) continue;
    // Block [a b; c d] in rows and columns m-1, m. (mu, c) with mu = lambda - d is an eigenvector of
    // the block for its eigenvalue lambda; the rotation G takes it to (r, 0).
    const double a = rs.t(m - 1, m - 1), b = rs.t(m - 1, m), c = rs.t(m, m - 1), d = rs.t(m, m);
    const double half = 0.5 * (a - d);
    const cdouble mu = half + std::sqrt(cdouble(half * half + b * c));
    const double r = std::hypot(std::abs(mu), c);
    const cdouble cs_ = mu / r;
    const double sn = c / r;
    // t <- G t on rows m-1, m, with G = [conj(cs) sn; -sn cs].
    for (Eigen::Index j = m - 1; j < n; ++j) {
      const cdouble x = t(m - 1, j), y = t(m, j);
      t(m - 1, j) = std::conj(cs_) * x + sn * y;
      t(m, j) = -sn * x + cs_ * y;
    }
    // t <- t G^H and z <- z G^H on columns m-1, m, with G^H = [cs -sn; sn conj(cs)].
    for (Eigen::Index i = 0; i <= m; ++i) {
      const cdouble x = t(i, m - 1), y = t(i, m);
      t(i, m - 1) = x * cs_ + y * sn;
      t(i, m) = -x * sn + y * std::conj(cs_);
    }
    for (Eigen::Index i = 0; i < n; ++i) {
      const cdouble x = z(i, m - 1), y = z(i, m);
      z(i, m - 1) = x * cs_ + y * sn;
      z(i, m) = -x * sn + y * std::conj(cs_);
    }
    t(m, m - 1) = 0.0;
  }
  return cs;
}

// Where a real matrix's eigenvalues lie, read off its real Schur form (real eigenvalues are its
// 1x1 blocks).
struct RealSpectrum {
  bool negative = false;  // some eigenvalue < 0: the principal sqrt, log and powers are complex
  bool zero = false;      // some eigenvalue == 0: singular
};

RealSpectrum real_spectrum(const RMat &t) {
  RealSpectrum s;
  for (Eigen::Index i = 0; i < t.rows(); ++i) {
    if (block_starts(t, i)) {
      ++i;
      continue;
    }
    if (t(i, i) < 0.0) s.negative = true;
    if (t(i, i) == 0.0) s.zero = true;
  }
  return s;
}

// A real eigenvalue may carry a negative zero imaginary part, which puts it on the wrong side of
// the branch cut of sqrt and log (sqrt(-4 - 0i) = -2i); principal values want +0.
void clear_negative_zero_imag(CMat &t) {
  for (Eigen::Index i = 0; i < t.rows(); ++i) {
    if (t(i, i).imag() == 0.0) t(i, i) = cdouble(t(i, i).real(), 0.0);
  }
}

// Swaps the adjacent diagonal entries k and k + 1 of the upper triangular Schur form t, updating z
// so that z t z^H is unchanged (a Givens rotation, as LAPACK ztrexc and Eigen's MatrixPower do).
void swap_adjacent(CMat &t, CMat &z, Eigen::Index k) {
  const cdouble t11 = t(k, k);
  const cdouble t22 = t(k + 1, k + 1);
  Eigen::JacobiRotation<cdouble> rot;
  rot.makeGivens(t(k, k + 1), t22 - t11);  // first column of G: an eigenvector for t22
  t.applyOnTheLeft(k, k + 1, rot.adjoint());
  t.applyOnTheRight(k, k + 1, rot);
  z.applyOnTheRight(k, k + 1, rot);
  t(k, k) = t22;
  t(k + 1, k + 1) = t11;
  t(k + 1, k) = 0.0;
}

// Works around a branch-cut bug in Eigen's 2x2 kernels for the fractional power (MatrixPowerAtomic::
// compute2x2 / computeSuperDiag, which also finish every larger power) and the logarithm
// (matrix_log_compute_2x2). For adjacent diagonal entries a, b, they take log1p((b - a) / a); when a
// is a negative real and b a positive real, that quotient has a negative-zero imaginary part, so
// log1p returns -i pi, and the superdiagonal entry is off by a branch: [[-2, 1], [0, 3]] ** 0.5 and
// logm([[-2, 1], [0, 3]]) came out wrong, as did about 1 in 9 random real matrices' powers. The
// other order is computed correctly, so such pairs are swapped, within the leading n_active entries.
void order_for_branch_cuts(CMat &t, CMat &z, Eigen::Index n_active) {
  auto negative_real = [](cdouble v) { return v.imag() == 0.0 && v.real() < 0.0; };
  auto positive_real = [](cdouble v) { return v.imag() == 0.0 && v.real() > 0.0; };
  for (bool swapped = true; swapped;) {
    swapped = false;
    for (Eigen::Index k = 0; k + 1 < n_active; ++k) {
      if (negative_real(t(k, k)) && positive_real(t(k + 1, k + 1))) {
        swap_adjacent(t, z, k);
        swapped = true;
      }
    }
  }
}

// z f z^H for an upper triangular f.
CMat back_transform(const CMat &z, const CMat &f) { return gemm<cdouble>(gemm<cdouble>(z, f), z, Op::Adjoint); }

// ---------------------------------------------------------------------------------------------
// Matrix functions
// ---------------------------------------------------------------------------------------------

// A real or a complex result, for routines whose real input can give either.
struct FunResult {
  RMat real;
  CMat complex;
  bool is_real = false;
};

py::object to_python(const FunResult &r) {
  return r.is_real ? py::object(assign_to_output(r.real)) : py::object(assign_to_output(r.complex));
}

template <typename T>
void require_all_finite_result(const ColMat<T> &r, const char *message) {
  if (!r.allFinite()) throw LinAlgFailure(message);
}

// sum_k c[k] p[k] for matrices p[k] (nullptr for the identity).
template <typename T>
ColMat<T> combination(Eigen::Index n, std::initializer_list<std::pair<double, const ColMat<T> *>> terms) {
  ColMat<T> out = ColMat<T>::Zero(n, n);
  for (const auto &term : terms) {
    if (term.second == nullptr) {
      out.diagonal().array() += T(term.first);
    } else {
      out += term.first * *term.second;
    }
  }
  return out;
}

// Eigen's expm algorithm for double (MatrixExponential.h, from Higham 2005, "The scaling and
// squaring method for the matrix exponential revisited"): the Pade degree m in {3, 5, 7, 9, 13} and
// the number of squarings from the 1-norm of a, with the same thresholds and coefficients. Written
// out here only so its products go through gemm() (Accelerate's newer zgemm: Eigen's own call made
// the complex product phase 1.6x slower). Sets u and v with exp(2^-s a) ~ (v - u)^-1 (v + u).
template <typename T>
void pade_uv(const ColMat<T> &a_in, ColMat<T> &u, ColMat<T> &v, int &squarings) {
  static const double theta[] = {1.495585217958292e-2, 2.539398330063230e-1, 9.504178996162932e-1,
                                 2.097847961257068e0, 5.371920351148152e0};
  const Eigen::Index n = a_in.rows();
  const double norm = a_in.cwiseAbs().colwise().sum().maxCoeff();
  squarings = 0;
  ColMat<T> a = a_in;
  if (norm >= theta[3]) {
    std::frexp(norm / theta[4], &squarings);
    squarings = std::max(squarings, 0);
    if (squarings > 0) a = a_in * T(std::ldexp(1.0, -squarings));
  }
  const ColMat<T> a2 = gemm<T>(a, a);
  if (norm < theta[0]) {
    u = gemm<T>(a, combination<T>(n, {{1.0, &a2}, {60.0, nullptr}}));
    v = combination<T>(n, {{12.0, &a2}, {120.0, nullptr}});
    return;
  }
  const ColMat<T> a4 = gemm<T>(a2, a2);
  if (norm < theta[1]) {
    u = gemm<T>(a, combination<T>(n, {{1.0, &a4}, {420.0, &a2}, {15120.0, nullptr}}));
    v = combination<T>(n, {{30.0, &a4}, {3360.0, &a2}, {30240.0, nullptr}});
    return;
  }
  const ColMat<T> a6 = gemm<T>(a4, a2);
  if (norm < theta[2]) {
    u = gemm<T>(a, combination<T>(n, {{1.0, &a6}, {1512.0, &a4}, {277200.0, &a2}, {8648640.0, nullptr}}));
    v = combination<T>(n, {{56.0, &a6}, {25200.0, &a4}, {1995840.0, &a2}, {17297280.0, nullptr}});
    return;
  }
  if (norm < theta[3]) {
    const ColMat<T> a8 = gemm<T>(a6, a2);
    u = gemm<T>(a, combination<T>(n, {{1.0, &a8}, {3960.0, &a6}, {2162160.0, &a4}, {302702400.0, &a2},
                                      {8821612800.0, nullptr}}));
    v = combination<T>(n, {{90.0, &a8}, {110880.0, &a6}, {30270240.0, &a4}, {2075673600.0, &a2},
                           {17643225600.0, nullptr}});
    return;
  }
  const double b[] = {64764752532480000.0, 32382376266240000.0, 7771770303897600.0, 1187353796428800.0,
                      129060195264000.0,   10559470521600.0,    670442572800.0,     33522128640.0,
                      1323241920.0,        40840800.0,          960960.0,           16380.0,
                      182.0,               1.0};
  const ColMat<T> u_high = combination<T>(n, {{b[13], &a6}, {b[11], &a4}, {b[9], &a2}});
  u = gemm<T>(a, gemm<T>(a6, u_high) + combination<T>(n, {{b[7], &a6}, {b[5], &a4}, {b[3], &a2}, {b[1], nullptr}}));
  const ColMat<T> v_high = combination<T>(n, {{b[12], &a6}, {b[10], &a4}, {b[8], &a2}});
  v = gemm<T>(a6, v_high) + combination<T>(n, {{b[6], &a6}, {b[4], &a4}, {b[2], &a2}, {b[0], nullptr}});
}

// expm by scaling and squaring a Pade approximant (Eigen's algorithm, above), with the solve done by
// LAPACK and the squarings by GEMM. method "eigen" is Eigen's own MatrixBase::exp() throughout.
template <typename T>
ColMat<T> expm_impl(const ColMat<T> &a, const std::string &resolved) {
  if (resolved == "eigen") return a.exp();
  ColMat<T> u, v;
  int squarings = 0;
  pade_uv<T>(a, u, v, squarings);
  ColMat<T> x = solve_square<T>(v - u, u + v, true);
  for (int i = 0; i < squarings; ++i) x = gemm<T>(x, x);
  return x;
}

template <typename T>
ColMat<T> checked_square_input(const ArrayIn<T> &a, const char *routine) {
  ColMat<T> m = dense_col_for_factorization(a, "a");
  require_square(m, routine);
  return m;
}

template <typename T>
py::array_t<T> core_expm(const ArrayIn<T> &a, const std::string &method) {
  ColMat<T> m = checked_square_input(a, "expm");
  const std::string resolved = resolve_lapack_eigen_method(method, "expm");
  require_finite(m, "a");
  if (m.rows() == 0) return assign_to_output(m);
  ColMat<T> r;
  {
    py::gil_scoped_release release;
    r = expm_impl(m, resolved);
  }
  return assign_to_output(r);
}

// Complex Schur form for a principal matrix function, with what the real Schur form said about a
// real input's spectrum.
struct PrincipalSchur {
  SchurForm<cdouble> cs;
  RealSpectrum spectrum;  // real input only
};

template <typename T>
PrincipalSchur principal_schur(const ColMat<T> &m, const std::string &resolved) {
  PrincipalSchur p;
  if constexpr (is_complex_v<T>) {
    p.cs = schur_form<cdouble>(m, resolved);
  } else {
    const SchurForm<double> rs = schur_form<double>(m, resolved);
    p.spectrum = real_spectrum(rs.t);
    p.cs = real_to_complex_schur(rs);
  }
  clear_negative_zero_imag(p.cs.t);
  return p;
}

// The result of a principal function of a real input computed in complex arithmetic: real when no
// eigenvalue is negative.
template <typename T>
FunResult principal_result(CMat f, const RealSpectrum &spectrum) {
  FunResult out;
  if (!is_complex_v<T> && !spectrum.negative) {
    out.real = f.real();
    out.is_real = true;
  } else {
    out.complex = std::move(f);
  }
  return out;
}

template <typename T>
py::object core_sqrtm(const ArrayIn<T> &a, const std::string &method) {
  ColMat<T> m = checked_square_input(a, "sqrtm");
  const std::string resolved = resolve_lapack_eigen_method(method, "sqrtm");
  require_finite(m, "a");
  if (m.rows() == 0) return assign_to_output(m);
  FunResult out;
  {
    py::gil_scoped_release release;
    if constexpr (!is_complex_v<T>) {
      // Real Schur form; with no negative or zero eigenvalue, Eigen's real quasi-triangular square
      // root keeps the whole computation real.
      SchurForm<double> rs = schur_form<double>(m, resolved);
      const RealSpectrum spectrum = real_spectrum(rs.t);
      if (!spectrum.negative && !spectrum.zero) {
        RMat s = RMat::Zero(m.rows(), m.cols());
        Eigen::matrix_sqrt_quasi_triangular(rs.t, s);
        out.real = gemm<double>(gemm<double>(rs.z, s), rs.z, Op::Adjoint);
        out.is_real = true;
      } else {
        SchurForm<cdouble> cs = real_to_complex_schur(rs);
        clear_negative_zero_imag(cs.t);
        out = principal_result<T>(back_transform(cs.z, sqrt_triangular(cs.t)), spectrum);
      }
    } else {
      PrincipalSchur p = principal_schur<T>(m, resolved);
      out = principal_result<T>(back_transform(p.cs.z, sqrt_triangular(p.cs.t)), p.spectrum);
    }
    if (!(out.is_real ? out.real.allFinite() : out.complex.allFinite())) {
      throw LinAlgFailure("sqrtm: the matrix is singular and has no square root");
    }
  }
  return to_python(out);
}

template <typename T>
py::object core_logm(const ArrayIn<T> &a, const std::string &method) {
  ColMat<T> m = checked_square_input(a, "logm");
  const std::string resolved = resolve_lapack_eigen_method(method, "logm");
  require_finite(m, "a");
  if (m.rows() == 0) return assign_to_output(m);
  FunResult out;
  {
    py::gil_scoped_release release;
    PrincipalSchur p = principal_schur<T>(m, resolved);
    if ((p.cs.t.diagonal().array() == cdouble(0.0)).any()) {
      throw LinAlgFailure("logm: the matrix is singular and has no logarithm");
    }
    order_for_branch_cuts(p.cs.t, p.cs.z, p.cs.t.rows());
    CMat log_t = Eigen::internal::MatrixLogarithmAtomic<CMat>().compute(p.cs.t);
    log_t = log_t.triangularView<Eigen::Upper>();
    require_all_finite_result(log_t, "logm did not converge");
    out = principal_result<T>(back_transform(p.cs.z, log_t), p.spectrum);
  }
  return to_python(out);
}

// Moves the exactly zero diagonal entries of the Schur form to the bottom right, as Eigen's
// MatrixPower does, and returns how many are nonzero (r). The zero eigenvalues are semisimple (their
// Jordan blocks are 1x1, which a non-integer power of a singular matrix needs) when the trailing
// (n - r) x (n - r) block then vanishes, to rounding relative to t. Eigen only asserts that (in debug
// builds); without the check, [[0, 1], [0, 0]] ** 0.5 comes out as zero.
Eigen::Index move_zero_eigenvalues_last(CMat &t, CMat &z, bool &semisimple) {
  const Eigen::Index n = t.rows();
  const double scale = t.cwiseAbs().maxCoeff();
  Eigen::Index rank = n;
  for (Eigen::Index i = n - 1; i >= 0; --i) {
    if (t(i, i) != 0.0) continue;
    for (Eigen::Index j = i + 1; j < rank; ++j) swap_adjacent(t, z, j - 1);
    --rank;
  }
  const Eigen::Index nulls = n - rank;
  semisimple = nulls == 0 || t.bottomRightCorner(nulls, nulls).cwiseAbs().maxCoeff() <=
                                 64 * std::numeric_limits<double>::epsilon() * scale;
  return rank;
}

// t^f for a nonsingular upper triangular t and |f| < 1, by Eigen's Schur-Pade kernel (Higham and Lin).
CMat triangular_power(const CMat &t, double f) {
  CMat tf = CMat::Zero(t.rows(), t.cols());
  Eigen::Block<CMat, Eigen::Dynamic, Eigen::Dynamic> block(tf, 0, 0, t.rows(), t.cols());
  Eigen::MatrixPowerAtomic<CMat>(t, f).compute(block);  // holds a reference to t
  tf = tf.triangularView<Eigen::Upper>();
  require_all_finite_result(tf, "fractional_matrix_power did not converge");
  return tf;
}

// a^p for real p. An integer p is a product of powers of a (or of its inverse), real for real a.
// Otherwise p = q + f with integer q and |f| < 1 chosen as Eigen's MatrixPower does: a^q times
// z t^f z^H. A singular a needs semisimple zero eigenvalues and q >= 0; with the zeros moved last,
// t = [t11 t12; 0 0] and t^f = [t11^f, t11^(f - 1) t12; 0 0], as in Eigen's MatrixPower, which is not
// called directly so that its Schur form can be reordered (order_for_branch_cuts).
template <typename T>
py::object core_fractional_matrix_power(const ArrayIn<T> &a, double p, const std::string &method) {
  ColMat<T> m = checked_square_input(a, "fractional_matrix_power");
  const std::string resolved = resolve_lapack_eigen_method(method, "fractional_matrix_power");
  require_finite(m, "a");
  if (!std::isfinite(p)) throw py::value_error("the exponent must be finite");
  if (m.rows() == 0) return assign_to_output(m);
  const bool use_lapack = resolved == "lapack";
  if (p == std::floor(p)) {
    if (std::abs(p) >= 9.2e18) throw py::value_error("the exponent is too large");
    ColMat<T> r;
    {
      py::gil_scoped_release release;
      r = integer_power<T>(m, static_cast<std::int64_t>(p), use_lapack);
    }
    return assign_to_output(r);
  }
  FunResult out;
  {
    py::gil_scoped_release release;
    PrincipalSchur ps = principal_schur<T>(m, resolved);
    CMat &t = ps.cs.t;
    CMat &z = ps.cs.z;
    const Eigen::Index n = t.rows();
    double q = std::floor(p);
    double frac = p - q;
    CMat tf = CMat::Zero(n, n);
    if ((t.diagonal().array() == cdouble(0.0)).any()) {
      bool semisimple = false;
      const Eigen::Index r = move_zero_eigenvalues_last(t, z, semisimple);
      if (!semisimple || q < 0) {
        throw LinAlgFailure("fractional_matrix_power: the matrix is singular and has no such power");
      }
      if (r > 0) {
        order_for_branch_cuts(t, z, r);
        const CMat t11 = t.topLeftCorner(r, r);
        const CMat f11 = triangular_power(t11, frac);
        tf.topLeftCorner(r, r) = f11;
        if (r < n) {
          // t11^(f - 1) t12 as ((s^(1 - f) t11^f) t11^-1) t12 / s^(1 - f), s = min |diag(t11)|, as Eigen:
          // t11^(f - 1) itself can overflow when the result does not.
          const double s = std::pow(t11.diagonal().cwiseAbs().minCoeff(), 1.0 - frac);
          const CMat scaled = t11.triangularView<Eigen::Upper>().solve<Eigen::OnTheRight>(s * f11);
          tf.topRightCorner(r, n - r) = scaled * t.topRightCorner(r, n - r) / s;
        }
      }
    } else {
      const Eigen::ArrayXd mags = t.diagonal().cwiseAbs().array();
      const double cond = mags.maxCoeff() / mags.minCoeff();
      if (frac > 0.5 && frac > (1.0 - frac) * std::pow(cond, frac)) {
        frac -= 1.0;
        q += 1.0;
      }
      order_for_branch_cuts(t, z, n);
      tf = triangular_power(t, frac);
    }
    out = principal_result<T>(back_transform(z, tf), ps.spectrum);
    if (q != 0.0) {
      const auto k = static_cast<std::int64_t>(q);  // |q| < 2^53: p is not an integer
      if (out.is_real) {
        if constexpr (!is_complex_v<T>) out.real = gemm<double>(integer_power<double>(m, k, use_lapack), out.real);
      } else {
        out.complex = gemm<cdouble>(integer_power<cdouble>(m.template cast<cdouble>(), k, use_lapack), out.complex);
      }
    }
  }
  return to_python(out);
}

// ---------------------------------------------------------------------------------------------
// schur, hessenberg
// ---------------------------------------------------------------------------------------------

// (t, z, w): the Schur form a = z t z^H and its eigenvalues w (complex), in diagonal order.
template <typename T>
py::tuple core_schur(const ArrayIn<T> &a, const std::string &method) {
  ColMat<T> m = checked_square_input(a, "schur");
  const std::string resolved = resolve_lapack_eigen_method(method, "schur");
  require_finite(m, "a");
  if (m.rows() == 0) {
    return py::make_tuple(assign_to_output(m), assign_to_output(m), vector_to_numpy(Eigen::VectorXcd(0)));
  }
  SchurForm<T> s;
  Eigen::VectorXcd w;
  {
    py::gil_scoped_release release;
    s = schur_form<T>(std::move(m), resolved);
    w = schur_eigenvalues(s.t);
  }
  return py::make_tuple(assign_to_output(s.t), assign_to_output(s.z), vector_to_numpy(w));
}

// Reorders a LAPACK Schur form (t, z) so that the eigenvalues flagged in select (one flag per
// diagonal entry) lead: (t, z, sdim). trsen needs LAPACK's standardized 2x2 blocks, which Eigen's
// RealSchur does not produce, so sorting is LAPACK only.
template <typename T>
py::tuple core_schur_reorder(const ArrayIn<T> &t_in, const ArrayIn<T> &z_in,
                             const py::array_t<int, py::array::forcecast> &select_in) {
#if defined(PEIGEN_LAPACK_ENABLED)
  ColMat<T> t = dense_col_for_factorization(t_in, "t");
  ColMat<T> z = dense_col_for_factorization(z_in, "z");
  const Eigen::Index n = t.rows();
  if (t.cols() != n || z.rows() != n || z.cols() != n || select_in.ndim() != 1 || select_in.shape(0) != n) {
    throw py::value_error("schur_reorder: shape mismatch");
  }
  std::vector<lapack_int> select(static_cast<std::size_t>(n));
  const auto sel = select_in.template unchecked<1>();
  for (Eigen::Index i = 0; i < n; ++i) select[static_cast<std::size_t>(i)] = sel(i) != 0 ? 1 : 0;
  lapack_int sdim = 0;
  if (n > 0) {
    py::gil_scoped_release release;
    sdim = lapack_trsen(t, z, select);
  }
  return py::make_tuple(assign_to_output(t), assign_to_output(z), static_cast<int>(sdim));
#else
  (void)t_in;
  (void)z_in;
  (void)select_in;
  throw py::value_error("schur sort requires a build with LAPACK");
#endif
}

// Hessenberg form a = q h q^H: h (zero below the subdiagonal), or (h, q) when calc_q.
template <typename T>
py::object core_hessenberg(const ArrayIn<T> &a, bool calc_q, const std::string &method) {
  ColMat<T> m = checked_square_input(a, "hessenberg");
  const std::string resolved = resolve_lapack_eigen_method(method, "hessenberg");
  require_finite(m, "a");
  const Eigen::Index n = m.rows();
  ColMat<T> h, q;
  if (n <= 2) {
    // Already Hessenberg: returned as is with q = I, as SciPy does (gehrd would still apply a
    // reflector to a complex 2x2, making its subdiagonal real).
    h = m;
    q = ColMat<T>::Identity(n, n);
  } else {
    py::gil_scoped_release release;
    if (resolved == "lapack") {
#if defined(PEIGEN_LAPACK_ENABLED)
      const lapack_int ln = static_cast<lapack_int>(n);
      const lapack_int lda = static_cast<lapack_int>(m.outerStride());
      const lapack_int ilo = 1;
      const lapack_int ihi = ln;
      std::vector<T> tau(static_cast<std::size_t>(std::max<lapack_int>(1, ln - 1)));
      lapack_int info = 0;
      lapack_int lwork = -1;
      T query = 0.0;
      if constexpr (is_complex_v<T>) {
        PEIGEN_ZLAPACK(zgehrd)(&ln, &ilo, &ihi, m.data(), &lda, tau.data(), &query, &lwork, &info);
      } else {
        dgehrd_(&ln, &ilo, &ihi, m.data(), &lda, tau.data(), &query, &lwork, &info);
      }
      if (info == 0) {
        lwork = lwork_from(query);
        std::vector<T> work(static_cast<std::size_t>(lwork));
        if constexpr (is_complex_v<T>) {
          PEIGEN_ZLAPACK(zgehrd)(&ln, &ilo, &ihi, m.data(), &lda, tau.data(), work.data(), &lwork, &info);
        } else {
          dgehrd_(&ln, &ilo, &ihi, m.data(), &lda, tau.data(), work.data(), &lwork, &info);
        }
      }
      if (info != 0) throw std::runtime_error("LAPACK " + lname<T>("dgehrd", "zgehrd") + " failed with info=" + std::to_string(info));
      if (calc_q) {
        q = m;
        const lapack_int ldq = static_cast<lapack_int>(q.outerStride());
        lwork = -1;
        if constexpr (is_complex_v<T>) {
          PEIGEN_ZLAPACK(zunghr)(&ln, &ilo, &ihi, q.data(), &ldq, tau.data(), &query, &lwork, &info);
        } else {
          dorghr_(&ln, &ilo, &ihi, q.data(), &ldq, tau.data(), &query, &lwork, &info);
        }
        if (info == 0) {
          lwork = lwork_from(query);
          std::vector<T> work(static_cast<std::size_t>(lwork));
          if constexpr (is_complex_v<T>) {
            PEIGEN_ZLAPACK(zunghr)(&ln, &ilo, &ihi, q.data(), &ldq, tau.data(), work.data(), &lwork, &info);
          } else {
            dorghr_(&ln, &ilo, &ihi, q.data(), &ldq, tau.data(), work.data(), &lwork, &info);
          }
        }
        if (info != 0) throw std::runtime_error("LAPACK " + lname<T>("dorghr", "zunghr") + " failed with info=" + std::to_string(info));
      }
      h = std::move(m);
#endif
    } else {
      const Eigen::HessenbergDecomposition<ColMat<T>> hd(m);
      h = hd.matrixH();
      if (calc_q) q = hd.matrixQ();
    }
    // gehrd leaves its reflectors below the subdiagonal.
    for (Eigen::Index j = 0; j < n; ++j) {
      for (Eigen::Index i = j + 2; i < n; ++i) h(i, j) = T(0);
    }
  }
  if (calc_q) return py::make_tuple(assign_to_output(h), assign_to_output(q));
  return assign_to_output(h);
}

}  // namespace

// float64 and complex128 overloads under one name; array arguments are noconvert (see dense.cpp).
#define PEIGEN_DEF_REAL_AND_COMPLEX(name, fn, ...) \
  m.def(name, &fn<double>, __VA_ARGS__);           \
  m.def(name, &fn<cdouble>, __VA_ARGS__)

void register_matfuncs(py::module_ &m) {
  PEIGEN_DEF_REAL_AND_COMPLEX("expm", core_expm, py::arg("a").noconvert(), py::arg("method") = "auto");
  PEIGEN_DEF_REAL_AND_COMPLEX("sqrtm", core_sqrtm, py::arg("a").noconvert(), py::arg("method") = "auto");
  PEIGEN_DEF_REAL_AND_COMPLEX("logm", core_logm, py::arg("a").noconvert(), py::arg("method") = "auto");
  PEIGEN_DEF_REAL_AND_COMPLEX("fractional_matrix_power", core_fractional_matrix_power, py::arg("a").noconvert(),
                              py::arg("p"), py::arg("method") = "auto");
  PEIGEN_DEF_REAL_AND_COMPLEX("schur", core_schur, py::arg("a").noconvert(), py::arg("method") = "auto");
  PEIGEN_DEF_REAL_AND_COMPLEX("schur_reorder", core_schur_reorder, py::arg("t").noconvert(), py::arg("z").noconvert(),
                              py::arg("select"));
  PEIGEN_DEF_REAL_AND_COMPLEX("hessenberg", core_hessenberg, py::arg("a").noconvert(), py::arg("calc_q") = false,
                              py::arg("method") = "auto");
}
