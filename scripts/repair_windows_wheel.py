"""cibuildwheel's repair step on Windows: vendor scipy-openblas32's DLL into the wheel.

Usage: python scripts/repair_windows_wheel.py <wheel> <dest_dir>

The wheel links the scipy-openblas32 version pinned in pyproject.toml's build requirements; the
same version is installed here and its DLL (with the MSVC C++ runtime) is copied into the wheel by
delvewheel, which renames it so it cannot clash with NumPy's or SciPy's copy.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path


def main() -> None:
    wheel, dest_dir = sys.argv[1:3]
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    pin = re.search(r'"(scipy-openblas32==[^";\s]+)', pyproject)
    if pin is None:
        sys.exit("pyproject.toml does not pin scipy-openblas32 in [build-system] requires")
    subprocess.run([sys.executable, "-m", "pip", "install", pin.group(1), "delvewheel"], check=True)
    lib_dir = subprocess.run(
        [sys.executable, "-c", "import scipy_openblas32 as s; print(s.get_lib_dir())"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    subprocess.run(
        [sys.executable, "-m", "delvewheel", "repair", "--add-path", lib_dir, "-w", dest_dir, wheel],
        check=True,
    )


if __name__ == "__main__":
    main()
