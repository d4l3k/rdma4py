"""Build the ucx Cython extension.

The extension is compiled against the ``UCX`` headers (for struct layouts)
but is **not** linked against ``libucp`` or ``libucs``: the exported symbols
are resolved at import time with ``dlopen``/``dlsym`` (see ``_ucx.pyx``). The
header include path is discovered with ``pkg-config`` when available and falls
back to the default system include path (``/usr/include``) otherwise.

It is built against the CPython **Limited API** (abi3), so a single wheel works
across CPython 3.9+.
"""

from __future__ import annotations

import os
import shlex
import subprocess

from setuptools import Extension, setup

try:
    from Cython.Build import cythonize
except ImportError as exc:  # pragma: no cover - build-time only
    raise SystemExit(
        "Cython is required to build ucx. Install it with `pip install Cython`."
    ) from exc

# CPython Limited API floor == requires-python floor (3.9).
LIMITED_API_VERSION = "0x03090000"


def _pkg_config(*args: str) -> list[str]:
    try:
        out = subprocess.check_output(["pkg-config", *args], text=True)
    except (OSError, subprocess.CalledProcessError):
        return []
    return shlex.split(out)


def _include_dirs() -> list[str]:
    dirs = []
    for pkg in ("ucx-ucp", "ucx-ucs", "ucx-uct", "ucx"):
        for flag in _pkg_config("--cflags-only-I", pkg):
            if flag.startswith("-I") and flag[2:] not in dirs:
                dirs.append(flag[2:])
    if env := os.environ.get("UCX_INCLUDEDIR"):
        if env not in dirs:
            dirs.append(env)
    return dirs


extensions = [
    Extension(
        "ucx._ucx",
        ["src/ucx/_ucx.pyx"],
        include_dirs=_include_dirs(),
        # No libucp/libucs link: they are dlopen'd at runtime. libdl provides
        # dlopen/dlsym (a no-op stub on glibc >= 2.34, required on older).
        libraries=["dl"],
        define_macros=[("Py_LIMITED_API", LIMITED_API_VERSION)],
        py_limited_api=True,
    ),
]

setup(
    ext_modules=cythonize(
        extensions,
        language_level="3",
        compiler_directives={
            "annotation_typing": False,
            "embedsignature": True,
            "binding": True,
        },
    ),
    options={"bdist_wheel": {"py_limited_api": "cp39"}},
)
