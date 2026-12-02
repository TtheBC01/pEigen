"""Type aliases for pEigen's annotations (static typing only; nothing here is public API).

A dense result's dtype follows its input: float64 for real input, complex128 for complex input.
Type checkers cannot tell which from an ``ArrayLike`` argument, so such results are typed as
``Array``, an array whose dtype is either. Results whose dtype does not depend on the input
(eigenvalues of ``eigh``, singular values, ``eig``'s output) have the exact type.
"""

from __future__ import annotations

from typing import Any, Callable, Literal, TypeAlias, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "Array",
    "ArrayLike",
    "CholeskyMode",
    "ComplexArray",
    "IndexArray",
    "IterativeMethod",
    "LapackMethod",
    "LeastSquaresMethod",
    "NormOrder",
    "Ordering",
    "Preconditioner",
    "RealArray",
    "SchurSort",
    "SolveMethod",
    "SparseMatrix",
    "SvdMethod",
    "Which",
]

#: float64 for real input, complex128 for complex input.
Array: TypeAlias = NDArray[Union[np.float64, np.complex128]]
RealArray: TypeAlias = NDArray[np.float64]
ComplexArray: TypeAlias = NDArray[np.complex128]
IndexArray: TypeAlias = NDArray[np.int64]

#: A SciPy sparse matrix or array. SciPy ships no type information, so this is ``Any``.
SparseMatrix: TypeAlias = Any

#: The ``method`` of the dense routines: LAPACK when the build has it (``"auto"``), or Eigen.
LapackMethod: TypeAlias = Literal["auto", "eigen", "lapack"]
#: The ``method`` of ``linalg.svd``: LAPACK when the build has it (``"auto"``), or Eigen's BDCSVD.
SvdMethod: TypeAlias = Literal["auto", "bdcsvd", "lapack"]

# The string options of ``peigen.sparse``.
SolveMethod: TypeAlias = Literal["auto", "lu", "cholesky", "cg", "minres", "gmres", "bicgstab"]
IterativeMethod: TypeAlias = Literal["cg", "minres", "gmres", "bicgstab"]
Preconditioner: TypeAlias = Literal["none", "jacobi", "ichol", "ilu"]
CholeskyMode: TypeAlias = Literal["ldlt", "llt", "multifrontal"]
Ordering: TypeAlias = Literal["amd", "natural"]
LeastSquaresMethod: TypeAlias = Literal["augmented", "normal", "qr"]
Which: TypeAlias = Literal["LM", "SM", "LA", "SA", "BE"]

#: ``ord`` of ``linalg.norm``, as in ``numpy.linalg.norm``.
NormOrder: TypeAlias = Union[float, Literal["fro", "nuc"], None]

#: ``sort`` of ``linalg.schur``: a named region, or a callable of the eigenvalue (or of its real
#: and imaginary parts) whose result is used as a bool.
SchurSort: TypeAlias = Union[Literal["lhp", "rhp", "iuc", "ouc"], Callable[..., object]]
