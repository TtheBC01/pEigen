"""cibuildwheel's repair step on Windows: vendor scipy-openblas32's DLL into the wheel.

Usage: python scripts/repair_windows_wheel.py <wheel> <dest_dir>

The wheel links the scipy-openblas32 version pinned in pyproject.toml's build requirements; the
same version is installed here and its DLL (with the MSVC C++ runtime) is copied into the wheel by
delvewheel, which renames it so it cannot clash with NumPy's or SciPy's copy.

The C++ runtime (msvcp140.dll) must be at least as new as the compiler that built the extension.
The copy in System32 can be older than the newest Visual Studio on the machine, so the runtime that
ships with that Visual Studio is searched first, and the repair fails if delvewheel still reports
an older one.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path


def _version(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", text))


def msvc_runtime_dir() -> str:
    """The x64 C++ runtime directory of the newest Visual Studio installation."""
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
    vswhere = vswhere / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    install = subprocess.run(
        [str(vswhere), "-latest", "-products", "*", "-property", "installationPath"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    runtimes = [
        dll.parent
        for dll in Path(install, "VC", "Redist", "MSVC").glob("*/x64/Microsoft.VC*.CRT/msvcp140.dll")
        if re.fullmatch(r"[\d.]+", dll.parents[2].name)
    ]
    if not runtimes:
        sys.exit(f"no x64 MSVC C++ runtime found under {install}")
    return str(max(runtimes, key=lambda d: _version(d.parents[1].name)))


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
    runtime_dir = msvc_runtime_dir()
    print(f"C++ runtime: {runtime_dir}", flush=True)
    add_path = os.pathsep.join([runtime_dir, lib_dir])
    repair = subprocess.run(
        [sys.executable, "-m", "delvewheel", "repair", "--add-path", add_path, "-w", dest_dir, wheel],
        capture_output=True,
        text=True,
    )
    sys.stdout.write(repair.stdout)
    sys.stderr.write(repair.stderr)
    if repair.returncode != 0:
        sys.exit(repair.returncode)
    if "newer platform toolset" in repair.stderr:
        sys.exit("delvewheel vendored a C++ runtime older than the compiler; see the warning above")


if __name__ == "__main__":
    main()
