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

try:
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
                extra_compile_args=["-O3"],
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
    warnings.warn(f"Cython or NumPy not available at setup time: {err}")
    ext_modules = []

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": OptionalBuildExt} if ext_modules else {},
)
