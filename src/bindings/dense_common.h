// Helpers shared by the dense translation units (dense.cpp, matfuncs.cpp): the LinAlgError
// exception, method resolution, and input checks.
#pragma once

#include <algorithm>
#include <stdexcept>
#include <string>

#include "common.h"

#if defined(PEIGEN_LAPACK_ENABLED)
#include "lapack_decls.h"
#endif

// A numerical failure reported as numpy.linalg.LinAlgError. A C++ exception (translated in
// register_dense), so it can be thrown while the GIL is released, where Python errors cannot be set.
// Defined outside an anonymous namespace so every translation unit throws the same type.
struct LinAlgFailure : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// The real or the complex LAPACK routine name, for error messages.
template <typename T>
std::string lname(const char *real_name, const char *complex_name) {
  return is_complex_v<T> ? complex_name : real_name;
}

// "auto" is LAPACK when this build has it, else Eigen; "lapack" is an error without it.
inline std::string resolve_lapack_eigen_method(const std::string &method, const char *routine) {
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

template <typename T>
void require_square(const ColMat<T> &m, const char *routine) {
  if (m.rows() != m.cols()) {
    throw py::value_error(std::string(routine) + " requires a square matrix");
  }
}

template <typename T>
void require_finite(const ColMat<T> &m, const char *what) {
  if (!m.allFinite()) {
    raise_linalg_error(std::string(what) + " must not contain infs or NaNs");
  }
}

#if defined(PEIGEN_LAPACK_ENABLED)
inline lapack_int lwork_from(double query) { return std::max<lapack_int>(1, static_cast<lapack_int>(query)); }
inline lapack_int lwork_from(cdouble query) {
  return std::max<lapack_int>(1, static_cast<lapack_int>(query.real()));
}
#endif
