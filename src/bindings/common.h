// Helpers shared by the dense (dense.cpp) and sparse (module.cpp) bindings: NumPy <-> Eigen
// conversion and error reporting. Templated on the scalar type (double or std::complex<double>).
#pragma once

#include <complex>
#include <cstring>
#include <memory>
#include <string>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <Eigen/Core>

namespace py = pybind11;

using cdouble = std::complex<double>;

template <typename T>
using RowMat = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
template <typename T>
using ColMat = Eigen::Matrix<T, Eigen::Dynamic, Eigen::Dynamic, Eigen::ColMajor>;
template <typename T>
using Vec = Eigen::Matrix<T, Eigen::Dynamic, 1>;
// A NumPy argument converted (if needed) to T; contiguity is handled by the readers below.
template <typename T>
using ArrayIn = py::array_t<T, py::array::forcecast>;

using RowMatrix = RowMat<double>;
using ColMatrix = ColMat<double>;
using Vector = Vec<double>;

template <typename T>
inline constexpr bool is_complex_v = Eigen::NumTraits<T>::IsComplex;

inline void validate_2d(const py::array &arr, const std::string &name) {
  if (arr.ndim() != 2) {
    throw py::value_error(name + " must be a 2D array");
  }
}

[[noreturn]] inline void raise_linalg_error(const std::string &msg) {
  const py::object exc = py::module_::import("numpy.linalg").attr("LinAlgError");
  PyErr_SetString(exc.ptr(), msg.c_str());
  throw py::error_already_set();
}

inline bool is_c_contiguous(const py::array &arr) {
  return arr.strides(0) == static_cast<py::ssize_t>(arr.itemsize() * arr.shape(1)) &&
         arr.strides(1) == static_cast<py::ssize_t>(arr.itemsize());
}

inline bool is_f_contiguous(const py::array &arr) {
  return arr.strides(0) == static_cast<py::ssize_t>(arr.itemsize()) &&
         arr.strides(1) == static_cast<py::ssize_t>(arr.itemsize() * arr.shape(0));
}

// Row-major view of a 2D array: zero-copy when C-contiguous, else a copy held in `storage`.
template <typename T>
Eigen::Ref<const RowMat<T>> dense_row_ref(const ArrayIn<T> &arr, const std::string &name,
                                          std::unique_ptr<RowMat<T>> &storage) {
  validate_2d(arr, name);
  const Eigen::Index rows = arr.shape(0);
  const Eigen::Index cols = arr.shape(1);

  if (is_c_contiguous(arr)) {
    const auto *data = static_cast<const T *>(arr.data());
    return Eigen::Map<const RowMat<T>>(data, rows, cols);
  }

  storage = std::make_unique<RowMat<T>>(rows, cols);
  Eigen::Map<RowMat<T>> dst(storage->data(), rows, cols);

  if (is_f_contiguous(arr)) {
    const auto *data = static_cast<const T *>(arr.data());
    const Eigen::Map<const ColMat<T>> src(data, rows, cols);
    dst = src;
  } else {
    const auto buf = arr.template unchecked<2>();
    for (Eigen::Index i = 0; i < rows; ++i) {
      for (Eigen::Index j = 0; j < cols; ++j) {
        dst(i, j) = buf(i, j);
      }
    }
  }

  return *storage;
}

// Column-major copy of a 2D array, the layout LAPACK factorizations work in.
template <typename T>
ColMat<T> dense_col_for_factorization(const ArrayIn<T> &arr, const std::string &name) {
  validate_2d(arr, name);
  const Eigen::Index rows = arr.shape(0);
  const Eigen::Index cols = arr.shape(1);

  if (is_f_contiguous(arr)) {
    const auto *data = static_cast<const T *>(arr.data());
    const Eigen::Map<const ColMat<T>> mapped(data, rows, cols);
    return ColMat<T>(mapped);
  }

  if (is_c_contiguous(arr)) {
    const auto *data = static_cast<const T *>(arr.data());
    const Eigen::Map<const RowMat<T>> mapped(data, rows, cols);
    ColMat<T> out(rows, cols);
    out = mapped;
    return out;
  }

  ColMat<T> out(rows, cols);
  const auto buf = arr.template unchecked<2>();
  for (Eigen::Index i = 0; i < rows; ++i) {
    for (Eigen::Index j = 0; j < cols; ++j) {
      out(i, j) = buf(i, j);
    }
  }
  return out;
}

template <typename T = double>
py::array_t<T> make_output_array(Eigen::Index rows, Eigen::Index cols) {
  return py::array_t<T>({rows, cols});
}

// A new C-ordered NumPy array holding `expr`.
template <typename Derived>
py::array_t<typename Derived::Scalar> assign_to_output(const Eigen::DenseBase<Derived> &expr) {
  using T = typename Derived::Scalar;
  py::array_t<T> arr = make_output_array<T>(expr.rows(), expr.cols());
  Eigen::Map<RowMat<T>> out(arr.mutable_data(), expr.rows(), expr.cols());
  out = expr;
  return arr;
}

template <typename Derived>
py::array_t<typename Derived::Scalar> vector_to_numpy(const Eigen::DenseBase<Derived> &v) {
  using T = typename Derived::Scalar;
  py::array_t<T> arr(static_cast<py::ssize_t>(v.size()));
  Eigen::Map<Vec<T>>(arr.mutable_data(), v.size()) = v;
  return arr;
}
