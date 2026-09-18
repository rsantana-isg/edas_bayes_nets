"""Native C/Cython acceleration for bayes_nets with pure-Python fallback.

Dispatches to compiled Cython kernels if available and not explicitly disabled
by the ``BAYES_NETS_DISABLE_NATIVE=1`` environment variable.
"""

import os
from typing import Callable

DISABLE_NATIVE = os.environ.get("BAYES_NETS_DISABLE_NATIVE", "0").lower() in ("1", "true", "yes")

HAVE_NATIVE: bool = False
config_index: Callable
count_configs: Callable
joint_hist: Callable
dt_ll_rows: Callable
k2_ll_rows: Callable
ancestral_sample: Callable
pairwise_mi: Callable


def set_native_enabled(enabled: bool) -> bool:
    """Dynamically toggle native C/Cython kernels or pure-Python fallback."""
    global HAVE_NATIVE, config_index, count_configs, joint_hist
    global dt_ll_rows, k2_ll_rows, ancestral_sample, pairwise_mi

    if enabled:
        try:
            from . import _kernels as src
            HAVE_NATIVE = True
        except (ImportError, ModuleNotFoundError):
            from . import _fallback as src
            HAVE_NATIVE = False
    else:
        from . import _fallback as src
        HAVE_NATIVE = False

    config_index = src.config_index
    count_configs = src.count_configs
    joint_hist = src.joint_hist
    dt_ll_rows = src.dt_ll_rows
    k2_ll_rows = src.k2_ll_rows
    ancestral_sample = src.ancestral_sample
    pairwise_mi = src.pairwise_mi

    return HAVE_NATIVE


# Initial dispatch
set_native_enabled(not DISABLE_NATIVE)

__all__ = [
    "HAVE_NATIVE",
    "set_native_enabled",
    "config_index",
    "count_configs",
    "joint_hist",
    "dt_ll_rows",
    "k2_ll_rows",
    "ancestral_sample",
    "pairwise_mi",
]
