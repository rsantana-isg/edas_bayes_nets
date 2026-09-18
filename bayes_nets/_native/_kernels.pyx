# cython: language_level=3
# cython: boundscheck=False
# cython: wraparound=False
# cython: cdivision=True
# cython: nonecheck=False
"""High-performance C/Cython acceleration kernels for bayes_nets.

Accelerates:
1. config_index: mixed-radix parent configuration indexing
2. count_configs: weighted (n_parent_configs, k) histogram
3. joint_hist: weighted (cp, k) 2D histogram
4. dt_ll_rows: vectorized MDL/BIC leaf log-likelihood
5. k2_ll_rows: vectorized K2 leaf log-marginal
6. ancestral_sample: fast ancestral logic sampling
7. pairwise_mi: pairwise mutual information matrix
"""

from libc.math cimport log, lgamma
from libc.stdlib cimport malloc, free
import numpy as np
cimport numpy as cnp
from typing import List, Optional, Sequence, Union

cnp.import_array()


def config_index(object values, object parent_card) -> np.ndarray:
    """Encode parent configurations as integer indices.

    Convention: first parent varies fastest (least-significant digit):
    ``sum_j values[:, j] * prod(card[0]..card[j-1])``.

    Parameters
    ----------
    values : np.ndarray
        Parent values, shape ``(n_samples, n_parents)`` or ``(n_samples,)``.
    parent_card : sequence of int
        Cardinalities of each parent, length ``n_parents``.

    Returns
    -------
    np.ndarray, shape ``(n_samples,)``, dtype int64
    """
    cdef cnp.ndarray[cnp.int64_t, ndim=2] v_arr
    cdef cnp.ndarray[cnp.int64_t, ndim=1] out
    cdef Py_ssize_t n_samples, n_parents, i, j
    cdef cnp.int64_t mult, cfg
    cdef cnp.int64_t* mult_buf

    v_arr = np.ascontiguousarray(values, dtype=np.int64)
    if v_arr.ndim == 1:
        v_arr = v_arr.reshape(-1, 1)

    n_samples = v_arr.shape[0]
    n_parents = v_arr.shape[1]
    out = np.zeros(n_samples, dtype=np.int64)

    if n_parents == 0 or n_samples == 0:
        return out

    cdef const cnp.int64_t[:, :] v_view = v_arr
    cdef cnp.int64_t[:] out_view = out

    mult_buf = <cnp.int64_t*>malloc(n_parents * sizeof(cnp.int64_t))
    if mult_buf == NULL:
        raise MemoryError()

    try:
        mult = 1
        for j in range(n_parents):
            mult_buf[j] = mult
            mult *= int(parent_card[j])

        for i in range(n_samples):
            cfg = 0
            for j in range(n_parents):
                cfg += v_view[i, j] * mult_buf[j]
            out_view[i] = cfg
    finally:
        free(mult_buf)

    return out


def count_configs(
    object data_col,
    object parent_cols,
    object parent_card,
    int k,
    object weights = None,
) -> np.ndarray:
    """Compute weighted ``(n_parent_configs, k)`` histogram of parent configurations and node values.

    Parameters
    ----------
    data_col : np.ndarray, shape ``(n_samples,)``
        Values of the target variable in ``{0, ..., k-1}``.
    parent_cols : np.ndarray or None
        Either a 2D array of parent values ``(n_samples, n_parents)``,
        or a 1D array of precomputed configuration indices ``(n_samples,)``,
        or None / empty for no parents.
    parent_card : sequence of int, int, or None
        If ``parent_cols`` is 2D: sequence of parent cardinalities.
        If ``parent_cols`` is 1D: either the number of parent configs (int),
        or a sequence of parent cardinalities whose product is ``n_parent_configs``.
        If None or empty: 1 parent config.
    k : int
        Cardinality of the target variable.
    weights : np.ndarray, optional
        Sample weights of shape ``(n_samples,)``.

    Returns
    -------
    np.ndarray, shape ``(n_parent_configs, k)``, dtype float64
    """
    cdef cnp.ndarray[cnp.int64_t, ndim=1] y_arr = np.ascontiguousarray(data_col, dtype=np.int64)
    cdef Py_ssize_t n_samples = y_arr.shape[0]
    cdef Py_ssize_t n_configs = 1
    cdef Py_ssize_t i, j, n_parents
    cdef cnp.int64_t cfg, val
    cdef cnp.int64_t mult
    cdef cnp.int64_t* mult_buf = NULL
    cdef cnp.ndarray[cnp.float64_t, ndim=2] hist
    cdef double[:, :] hist_view
    cdef const cnp.int64_t[:] y_view = y_arr
    cdef const double[:] w_view
    cdef bint has_weights = weights is not None

    if has_weights:
        w_view = np.ascontiguousarray(weights, dtype=np.float64)

    # Determine parent configuration mode
    cdef bint is_none = parent_cols is None
    cdef cnp.ndarray p_arr
    cdef const cnp.int64_t[:, :] p2_view
    cdef const cnp.int64_t[:] p1_view

    if is_none:
        n_configs = 1
    else:
        p_arr = np.asarray(parent_cols)
        if p_arr.size == 0:
            is_none = True
            n_configs = 1
        elif p_arr.ndim == 2:
            if p_arr.shape[1] == 0:
                is_none = True
                n_configs = 1
            else:
                p_arr = np.ascontiguousarray(p_arr, dtype=np.int64)
                p2_view = p_arr
                n_parents = p_arr.shape[1]
                mult = 1
                mult_buf = <cnp.int64_t*>malloc(n_parents * sizeof(cnp.int64_t))
                if mult_buf == NULL:
                    raise MemoryError()
                for j in range(n_parents):
                    mult_buf[j] = mult
                    mult *= int(parent_card[j])
                n_configs = mult
        elif p_arr.ndim == 1:
            p_arr = np.ascontiguousarray(p_arr, dtype=np.int64)
            p1_view = p_arr
            if isinstance(parent_card, (int, np.integer)):
                n_configs = int(parent_card)
            elif parent_card is not None and len(parent_card) > 0:
                mult = 1
                for c in parent_card:
                    mult *= int(c)
                n_configs = mult
            else:
                n_configs = int(p_arr.max()) + 1 if p_arr.size > 0 else 1
        else:
            raise ValueError(f"parent_cols must be 1D or 2D, got ndim={p_arr.ndim}")

    hist = np.zeros((n_configs, k), dtype=np.float64)
    hist_view = hist

    try:
        if is_none:
            if has_weights:
                for i in range(n_samples):
                    val = y_view[i]
                    if 0 <= val < k:
                        hist_view[0, val] += w_view[i]
            else:
                for i in range(n_samples):
                    val = y_view[i]
                    if 0 <= val < k:
                        hist_view[0, val] += 1.0
        elif p_arr.ndim == 2:
            # 2D parent columns: compute cfg inline per row, avoiding intermediate array allocation
            if has_weights:
                for i in range(n_samples):
                    cfg = 0
                    for j in range(n_parents):
                        cfg += p2_view[i, j] * mult_buf[j]
                    val = y_view[i]
                    if 0 <= cfg < n_configs and 0 <= val < k:
                        hist_view[cfg, val] += w_view[i]
            else:
                for i in range(n_samples):
                    cfg = 0
                    for j in range(n_parents):
                        cfg += p2_view[i, j] * mult_buf[j]
                    val = y_view[i]
                    if 0 <= cfg < n_configs and 0 <= val < k:
                        hist_view[cfg, val] += 1.0
        else:
            # 1D precomputed parent configs
            if has_weights:
                for i in range(n_samples):
                    cfg = p1_view[i]
                    val = y_view[i]
                    if 0 <= cfg < n_configs and 0 <= val < k:
                        hist_view[cfg, val] += w_view[i]
            else:
                for i in range(n_samples):
                    cfg = p1_view[i]
                    val = y_view[i]
                    if 0 <= cfg < n_configs and 0 <= val < k:
                        hist_view[cfg, val] += 1.0
    finally:
        if mult_buf != NULL:
            free(mult_buf)

    return hist


def joint_hist(
    object parent_col,
    object var_col,
    int cp,
    int k,
    object weights = None,
) -> np.ndarray:
    """Weighted ``(cp, k)`` histogram of ``(parent_value, var_value)`` in one pass.

    Parameters
    ----------
    parent_col : np.ndarray, shape ``(n_samples,)``
    var_col : np.ndarray, shape ``(n_samples,)``
    cp : int
        Cardinality of parent.
    k : int
        Cardinality of target variable.
    weights : np.ndarray, optional, shape ``(n_samples,)``

    Returns
    -------
    np.ndarray, shape ``(cp, k)``, dtype float64
    """
    cdef cnp.ndarray[cnp.int64_t, ndim=1] p_arr = np.ascontiguousarray(parent_col, dtype=np.int64)
    cdef cnp.ndarray[cnp.int64_t, ndim=1] v_arr = np.ascontiguousarray(var_col, dtype=np.int64)
    cdef Py_ssize_t n_samples = p_arr.shape[0]
    cdef cnp.ndarray[cnp.float64_t, ndim=2] hist = np.zeros((cp, k), dtype=np.float64)
    cdef double[:, :] h_view = hist
    cdef const cnp.int64_t[:] p_view = p_arr
    cdef const cnp.int64_t[:] v_view = v_arr
    cdef Py_ssize_t i
    cdef cnp.int64_t p, v
    cdef const double[:] w_view

    if weights is not None:
        w_view = np.ascontiguousarray(weights, dtype=np.float64)
        for i in range(n_samples):
            p = p_view[i]
            v = v_view[i]
            if 0 <= p < cp and 0 <= v < k:
                h_view[p, v] += w_view[i]
    else:
        for i in range(n_samples):
            p = p_view[i]
            v = v_view[i]
            if 0 <= p < cp and 0 <= v < k:
                h_view[p, v] += 1.0

    return hist


def dt_ll_rows(object hist, double alpha_k) -> np.ndarray:
    """MDL/BIC leaf log-likelihood for every row of a ``(cp, k)`` count histogram.

    Rows whose count sum is zero (absent parent value) return 0, matching the
    exact scorer which skips empty children.
    """
    cdef cnp.ndarray[cnp.float64_t, ndim=2] h_arr = np.ascontiguousarray(hist, dtype=np.float64)
    cdef Py_ssize_t cp = h_arr.shape[0]
    cdef Py_ssize_t k = h_arr.shape[1]
    cdef cnp.ndarray[cnp.float64_t, ndim=1] out = np.zeros(cp, dtype=np.float64)
    cdef const double[:, :] h_view = h_arr
    cdef double[:] out_view = out
    cdef Py_ssize_t r, j
    cdef double row_hist_sum, total, c, row_ll

    for r in range(cp):
        row_hist_sum = 0.0
        for j in range(k):
            row_hist_sum += h_view[r, j]

        if row_hist_sum <= 0.0:
            out_view[r] = 0.0
            continue

        total = row_hist_sum + k * alpha_k
        if total <= 0.0:
            out_view[r] = 0.0
            continue

        row_ll = 0.0
        for j in range(k):
            c = h_view[r, j] + alpha_k
            if c > 0.0:
                row_ll += c * log(c / total)

        out_view[r] = row_ll

    return out


def k2_ll_rows(object hist, double alpha, double alpha_k) -> np.ndarray:
    """K2 (Dirichlet-multinomial) leaf log-marginal for every histogram row.

    Rows whose count sum is zero return 0 (exact scorer skips empty children).
    """
    cdef cnp.ndarray[cnp.float64_t, ndim=2] h_arr = np.ascontiguousarray(hist, dtype=np.float64)
    cdef Py_ssize_t cp = h_arr.shape[0]
    cdef Py_ssize_t k = h_arr.shape[1]
    cdef cnp.ndarray[cnp.float64_t, ndim=1] out = np.zeros(cp, dtype=np.float64)
    cdef const double[:, :] h_view = h_arr
    cdef double[:] out_view = out
    cdef Py_ssize_t r, j
    cdef double n_eff, row_ll
    cdef double lg_alpha = lgamma(alpha)
    cdef double lg_alpha_k = lgamma(alpha_k)

    for r in range(cp):
        n_eff = 0.0
        for j in range(k):
            n_eff += h_view[r, j]

        if n_eff <= 0.0:
            out_view[r] = 0.0
            continue

        row_ll = lg_alpha - lgamma(n_eff + alpha)
        for j in range(k):
            row_ll += lgamma(h_view[r, j] + alpha_k) - lg_alpha_k

        out_view[r] = row_ll

    return out


def ancestral_sample(
    object topo_order,
    object parents_list,
    object cpd_tables,
    object cardinality,
    int n_samples,
    object rng = None,
) -> np.ndarray:
    """Ancestral logic sampling for discrete Bayesian networks.

    Parameters
    ----------
    topo_order : sequence of int
    parents_list : sequence of sequences of int
    cpd_tables : sequence of 2D np.ndarray
    cardinality : sequence of int
    n_samples : int
    rng : np.random.Generator, optional

    Returns
    -------
    np.ndarray, shape ``(n_samples, n_vars)``, dtype int64
    """
    if rng is None:
        rng = np.random.default_rng()

    cdef Py_ssize_t n_vars = len(topo_order)
    cdef cnp.ndarray[cnp.int64_t, ndim=2] pop = np.zeros((n_samples, n_vars), dtype=np.int64)
    cdef cnp.int64_t[:, :] pop_view = pop

    cdef Py_ssize_t var_idx, var, k, i, j, n_parents, val
    cdef cnp.int64_t mult, cfg
    cdef cnp.int64_t* mult_buf = NULL
    cdef cnp.ndarray[cnp.float64_t, ndim=1] u_arr
    cdef const double[:] u_view
    cdef cnp.ndarray[cnp.float64_t, ndim=2] cdf_arr
    cdef const double[:, :] cdf_view
    cdef cnp.ndarray[cnp.int64_t, ndim=1] pars_arr
    cdef const cnp.int64_t[:] pars_view

    for var_idx in range(n_vars):
        var = int(topo_order[var_idx])
        parents = parents_list[var]
        cpd_raw = np.asarray(cpd_tables[var], dtype=np.float64)
        k = int(cardinality[var])

        if not parents:
            # Root variable: sample from marginal distribution
            p = np.clip(cpd_raw.ravel(), 0.0, None)
            tot = p.sum()
            p = p / tot if tot > 0 else np.full(k, 1.0 / k)
            pop[:, var] = rng.choice(k, size=n_samples, p=p)
        else:
            n_parents = len(parents)
            pars_arr = np.asarray(parents, dtype=np.int64)
            pars_view = pars_arr

            # Build parent multiplier buffer
            mult_buf = <cnp.int64_t*>malloc(n_parents * sizeof(cnp.int64_t))
            if mult_buf == NULL:
                raise MemoryError()
            try:
                mult = 1
                for j in range(n_parents):
                    mult_buf[j] = mult
                    mult *= int(cardinality[pars_view[j]])

                # Build row-normalized cumulative distribution
                cpd_norm = np.clip(cpd_raw, 0.0, None)
                row_sums = cpd_norm.sum(axis=1, keepdims=True)
                row_sums[row_sums == 0.0] = 1.0
                cpd_norm = cpd_norm / row_sums
                cdf_arr = np.ascontiguousarray(np.cumsum(cpd_norm, axis=1), dtype=np.float64)
                cdf_arr[:, -1] = 1.0
                cdf_view = cdf_arr

                u_arr = np.ascontiguousarray(rng.random(size=n_samples), dtype=np.float64)
                u_view = u_arr

                # Fast inverse-CDF sampling loop in C
                for i in range(n_samples):
                    cfg = 0
                    for j in range(n_parents):
                        cfg += pop_view[i, pars_view[j]] * mult_buf[j]
                    val = 0
                    while val < k - 1 and u_view[i] >= cdf_view[cfg, val]:
                        val += 1
                    pop_view[i, var] = val
            finally:
                free(mult_buf)

    return pop


def pairwise_mi(
    object data,
    object cardinality,
    object weights = None,
) -> np.ndarray:
    """Pairwise mutual information matrix for candidate pruning.

    Parameters
    ----------
    data : np.ndarray, shape ``(n_samples, n_vars)``
    cardinality : sequence of int
    weights : np.ndarray, optional, shape ``(n_samples,)``

    Returns
    -------
    np.ndarray, shape ``(n_vars, n_vars)``, dtype float64
    """
    cdef cnp.ndarray[cnp.int64_t, ndim=2] d_arr = np.ascontiguousarray(data, dtype=np.int64)
    cdef Py_ssize_t n_samples = d_arr.shape[0]
    cdef Py_ssize_t n_vars = d_arr.shape[1]
    cdef const cnp.int64_t[:, :] d_view = d_arr

    cdef double* w_buf = NULL
    cdef double wsum = 0.0
    cdef Py_ssize_t s, i, j, ai, aj, ci, cj, joint_size
    cdef cnp.int64_t val_i, val_j
    cdef double p_ij, p_i, p_j, mi_val
    cdef double* joint_buf = NULL
    cdef cnp.ndarray[cnp.float64_t, ndim=1] w_arr
    cdef const double[:] w_in_view
    cdef list marg = []
    cdef cnp.ndarray[cnp.float64_t, ndim=1] m_arr

    cdef cnp.ndarray[cnp.float64_t, ndim=2] mi = np.zeros((n_vars, n_vars), dtype=np.float64)
    cdef double[:, :] mi_view = mi

    # Compute weights
    w_buf = <double*>malloc(n_samples * sizeof(double))
    if w_buf == NULL:
        raise MemoryError()

    try:
        if weights is None:
            for s in range(n_samples):
                w_buf[s] = 1.0
            wsum = <double>n_samples
        else:
            w_arr = np.ascontiguousarray(weights, dtype=np.float64)
            w_in_view = w_arr
            for s in range(n_samples):
                w_buf[s] = w_in_view[s] * <double>n_samples
                wsum += w_buf[s]

        if wsum <= 0.0:
            return mi

        # Compute marginals
        for i in range(n_vars):
            ci = int(cardinality[i])
            m_arr = np.zeros(ci, dtype=np.float64)
            for s in range(n_samples):
                val_i = d_view[s, i]
                if 0 <= val_i < ci:
                    m_arr[val_i] += w_buf[s]
            m_arr /= wsum
            marg.append(m_arr)

        # Pairwise mutual information
        for i in range(n_vars):
            ci = int(cardinality[i])
            m_i = marg[i]
            for j in range(i + 1, n_vars):
                cj = int(cardinality[j])
                m_j = marg[j]
                joint_size = ci * cj
                joint_buf = <double*>malloc(joint_size * sizeof(double))
                if joint_buf == NULL:
                    raise MemoryError()
                for ai in range(joint_size):
                    joint_buf[ai] = 0.0

                for s in range(n_samples):
                    val_i = d_view[s, i]
                    val_j = d_view[s, j]
                    if 0 <= val_i < ci and 0 <= val_j < cj:
                        joint_buf[val_i * cj + val_j] += w_buf[s]

                mi_val = 0.0
                for ai in range(ci):
                    p_i = m_i[ai]
                    if p_i <= 0.0:
                        continue
                    for aj in range(cj):
                        p_j = m_j[aj]
                        if p_j <= 0.0:
                            continue
                        p_ij = joint_buf[ai * cj + aj] / wsum
                        if p_ij > 0.0:
                            mi_val += p_ij * log(p_ij / (p_i * p_j))

                free(joint_buf)
                joint_buf = NULL

                if mi_val < 0.0:
                    mi_val = 0.0
                mi_view[i, j] = mi_val
                mi_view[j, i] = mi_val
    finally:
        if w_buf != NULL:
            free(w_buf)
        if joint_buf != NULL:
            free(joint_buf)

    return mi
