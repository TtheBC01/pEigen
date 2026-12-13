"""Temporary CI diagnostic: which dense routines crash when called from a new thread on musl?

Runs each routine of tests/test_threading.py's _dense_problems once, from one new thread, in its own
process, so a crash in one does not hide the others; then reruns those that crashed with a 1 MiB
thread stack. Also prints the default stack size of a new thread.
"""

import ctypes
import subprocess
import sys
import threading

sys.stdout.reconfigure(line_buffering=True)

CHILD = """
import sys, threading
sys.path.insert(0, "tests")
from test_threading import _dense_problems
stack = int(sys.argv[2])
if stack:
    threading.stack_size(stack)
f = _dense_problems(0)[sys.argv[1]]
t = threading.Thread(target=f)
t.start()
t.join()
"""


def thread_stack_size():
    libc = ctypes.CDLL(None)
    out = []

    def probe():
        attr = ctypes.create_string_buffer(128)
        size = ctypes.c_size_t()
        libc.pthread_self.restype = ctypes.c_void_p
        libc.pthread_getattr_np.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        libc.pthread_getattr_np(libc.pthread_self(), attr)
        libc.pthread_attr_getstacksize(attr, ctypes.byref(size))
        out.append(size.value)

    t = threading.Thread(target=probe)
    t.start()
    t.join()
    return out[0]


sys.path.insert(0, "tests")
from test_threading import _dense_problems  # noqa: E402

print(sys.version)
try:
    print(f"new thread's stack: {thread_stack_size() // 1024} KiB")
except IndexError:  # the probe thread failed: no pthread_getattr_np (macOS)
    pass
crashed = []
for name in _dense_problems(0):
    rc = subprocess.run([sys.executable, "-c", CHILD, name, "0"]).returncode
    print(f"{name:10s} default stack: rc={rc}")
    if rc:
        crashed.append(name)
for name in crashed:
    rc = subprocess.run([sys.executable, "-c", CHILD, name, str(1 << 20)]).returncode
    print(f"{name:10s} 1 MiB stack:   rc={rc}")
# Where does each crash happen? The backtrace of the crashing thread, from gdb if it is installed.
import shutil  # noqa: E402

if crashed and shutil.which("gdb"):
    for name in crashed:
        print(f"===== gdb backtrace: {name}")
        subprocess.run(["gdb", "-batch", "-ex", "run", "-ex", "bt 40", "-ex", "info frame",
                        "--args", sys.executable, "-c", CHILD, name, "0"])
