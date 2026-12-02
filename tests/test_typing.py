"""Runtime checks that the type information shipped with pEigen matches the code.

The static checks of the annotations themselves are in tests/typing/check_api.py (mypy, pyright).
"""

from __future__ import annotations

import ast
import re
import typing
from pathlib import Path

import numpy as np
import pytest

import peigen
from peigen import _core, _typing, decomp, linalg, sparse

PACKAGE = Path(peigen.__file__).parent


def test_package_is_marked_typed():
    assert (PACKAGE / "py.typed").is_file()


def _stub_names() -> dict[str, set[str]]:
    """Top-level names of _core.pyi, each mapped to its members (empty for functions)."""
    tree = ast.parse((PACKAGE / "_core.pyi").read_text(encoding="utf-8"))
    names: dict[str, set[str]] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            names[node.name] = set()
        elif isinstance(node, ast.ClassDef):
            names[node.name] = {n.name for n in node.body if isinstance(n, ast.FunctionDef)}
    return names


def _public(names) -> set[str]:
    # pybind11 gives every class an __init__ (one that raises without a constructor), so it is
    # not compared.
    return {n for n in names if not n.startswith("_")}


def test_core_stub_matches_extension():
    stub = _stub_names()
    runtime = {n for n in dir(_core) if not n.startswith("_")}
    assert set(stub) == runtime, "regenerate python/peigen/_core.pyi (see its docstring)"
    for name, members in stub.items():
        obj = getattr(_core, name)
        if isinstance(obj, type):
            assert _public(members) == _public(vars(obj)), f"_core.pyi is out of date for {name}"


# Each Literal alias, and a call that rejects an unknown value with "must be one of: ...".
_DENSE_OPTIONS = {"LapackMethod", "SvdMethod"}
_OPTION_CHECKS = {
    "LapackMethod": lambda v: linalg.solve(np.eye(2), np.ones(2), method=v),
    "SvdMethod": lambda v: linalg.svd(np.eye(2), method=v),
    "SolveMethod": lambda v: sparse.solve(np.eye(2), np.ones(2), method=v),
    "Preconditioner": lambda v: sparse.solve(np.eye(2), np.ones(2), method="cg", preconditioner=v),
    "CholeskyMode": lambda v: sparse.cholesky(np.eye(2), mode=v),
    "Ordering": lambda v: sparse.cholesky(np.eye(2), ordering=v),
    "LeastSquaresMethod": lambda v: sparse.lstsq(np.eye(2), np.ones(2), method=v),
    "Which": lambda v: sparse.eigsh(np.eye(3), k=1, which=v),
}


@pytest.mark.parametrize("alias", sorted(_OPTION_CHECKS))
def test_literal_options_match_the_extension(alias):
    if alias not in _DENSE_OPTIONS:
        pytest.importorskip("scipy")
    with pytest.raises(ValueError, match="must be one of") as info:
        _OPTION_CHECKS[alias]("not-an-option")
    accepted = set(re.search(r"must be one of: ([\w, ]+)", str(info.value)).group(1).split(", "))
    assert set(typing.get_args(getattr(_typing, alias))) == accepted


def test_iterative_methods_are_the_iterative_solve_methods():
    iterative = set(typing.get_args(_typing.IterativeMethod))
    assert iterative == set(typing.get_args(_typing.SolveMethod)) - {"auto", "lu", "cholesky"}


def _public_api():
    """Every public function, class and method of pEigen, with its qualified name."""
    for module in (peigen, linalg, sparse, decomp):
        for name, obj in vars(module).items():
            if name.startswith("_") or getattr(obj, "__module__", "").split(".")[0] != "peigen":
                continue
            yield f"{module.__name__}.{name}", obj
            if isinstance(obj, type):
                for attr, member in vars(obj).items():
                    if attr.startswith("_") and attr != "__init__":
                        continue
                    target = member.fget if isinstance(member, property) else member
                    if callable(target):
                        yield f"{module.__name__}.{name}.{attr}", target


@pytest.mark.parametrize(("name", "obj"), list(_public_api()), ids=lambda v: v if isinstance(v, str) else "")
def test_annotations_resolve_at_runtime(name, obj):
    # Tools such as sphinx-autodoc-typehints, typeguard and pydantic evaluate the annotations,
    # so every name used in them must exist at runtime, not only for type checkers.
    typing.get_type_hints(obj)


def test_build_config_keys_match_its_typed_dict():
    assert set(peigen.build_config()) == set(typing.get_type_hints(peigen.BuildConfig))


def test_solve_stats_keys_match_its_typed_dict():
    pytest.importorskip("scipy")
    stats = sparse.solve_stats(np.eye(2) * 2, np.ones(2))
    assert set(stats) == set(typing.get_type_hints(sparse.SolveStats))
