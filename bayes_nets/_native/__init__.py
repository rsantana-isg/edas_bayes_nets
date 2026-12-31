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
dt_local_score: Callable
dg_local_score: Callable
dt_best_split: Callable
merge_leaves_best_k2: Callable
tabular_ll_score: Callable
tabular_k2_score: Callable
chi2_ci_stat: Callable
group_lasso_bcd: Callable


def set_native_enabled(enabled: bool) -> bool:
    """Dynamically toggle native C/Cython kernels or pure-Python fallback."""
    global HAVE_NATIVE, config_index, count_configs, joint_hist
    global dt_ll_rows, k2_ll_rows, ancestral_sample, pairwise_mi
    global dt_local_score, dg_local_score, dt_best_split, merge_leaves_best_k2
    global tabular_ll_score, tabular_k2_score, chi2_ci_stat, group_lasso_bcd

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
    dt_local_score = src.dt_local_score
    dg_local_score = src.dg_local_score
    dt_best_split = src.dt_best_split
    merge_leaves_best_k2 = src.merge_leaves_best_k2
    tabular_ll_score = src.tabular_ll_score
    tabular_k2_score = src.tabular_k2_score
    chi2_ci_stat = src.chi2_ci_stat
    group_lasso_bcd = src.group_lasso_bcd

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
    "dt_local_score",
    "dg_local_score",
    "dt_best_split",
    "merge_leaves_best_k2",
    "tabular_ll_score",
    "tabular_k2_score",
    "chi2_ci_stat",
    "group_lasso_bcd",
]
