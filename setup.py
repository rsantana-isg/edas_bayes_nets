"""Build configuration for bayes_nets C/Cython extensions."""

import os
import sys
import warnings
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class OptionalBuildExt(build_ext):
    """build_ext that warns and continues if C extension compilation fails."""

    def run(self):
        try:
            super().run()
        except Exception as err:
            warnings.warn(
                f"Failed to build C extension, falling back to pure Python: {err}"
            )

    def build_extension(self, ext):
        try:
            super().build_extension(ext)
        except Exception as err:
            warnings.warn(
                f"Failed to build C extension {ext.name}, falling back to pure Python: {err}"
            )


ext_modules = []

# BAYES_NETS_NO_BUILD_EXT=1 builds the pure-Python wheel (no compiled kernels).
# The release workflow uses it for the platform-independent fallback wheel.
_NO_BUILD_EXT = os.environ.get("BAYES_NETS_NO_BUILD_EXT", "0") == "1"

try:
    if _NO_BUILD_EXT:
        raise RuntimeError("BAYES_NETS_NO_BUILD_EXT=1: building the pure-Python wheel")
    import numpy as np
    from Cython.Build import cythonize

    pyx_path = os.path.join("bayes_nets", "_native", "_kernels.pyx")
    if os.path.exists(pyx_path):
        extensions = [
            Extension(
                "bayes_nets._native._kernels",
                sources=[pyx_path],
                include_dirs=[np.get_include()],
                define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")],
                # portable code generation: wheels must run on any CPU of the target
                # architecture (never -march=native)
                extra_compile_args=["-O3"] if not sys.platform.startswith("win") else ["/O2"],
            )
        ]
        ext_modules = cythonize(
            extensions,
            compiler_directives={
                "language_level": "3",
                "boundscheck": False,
                "wraparound": False,
                "cdivision": True,
                "nonecheck": False,
            },
        )
except Exception as err:
    if not _NO_BUILD_EXT:
        warnings.warn(f"Cython or NumPy not available at setup time: {err}")
    ext_modules = []

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": OptionalBuildExt} if ext_modules else {},
)
