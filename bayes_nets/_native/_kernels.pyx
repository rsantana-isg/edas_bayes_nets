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

from libc.math cimport log, lgamma, sqrt, fabs
from libc.stdlib cimport malloc, calloc, realloc, free
from libc.string cimport memset, memcpy
from libc.stdint cimport int32_t, int64_t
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


# ===========================================================================
# Decision-tree and decision-graph scoring kernels (R1)
# ===========================================================================

cdef inline double _c_dt_ll_from_counts(const double* counts, Py_ssize_t k, double alpha_k) noexcept nogil:
    cdef Py_ssize_t j
    cdef double row_sum = 0.0, total, c, ll = 0.0
    for j in range(k):
        row_sum += counts[j]
    if row_sum <= 0.0:
        return 0.0
    total = row_sum + k * alpha_k
    if total <= 0.0:
        return 0.0
    for j in range(k):
        c = counts[j] + alpha_k
        if c > 0.0:
            ll += c * log(c / total)
    return ll


cdef inline double _c_k2_ll_from_counts(
    const double* counts,
    Py_ssize_t k,
    double alpha,
    double alpha_k,
    double lg_alpha,
    double lg_alpha_k,
) noexcept nogil:
    cdef Py_ssize_t j
    cdef double n_eff = 0.0, score
    for j in range(k):
        n_eff += counts[j]
    if n_eff <= 0.0:
        return 0.0
    score = lg_alpha - lgamma(n_eff + alpha)
    for j in range(k):
        score += lgamma(counts[j] + alpha_k) - lg_alpha_k
    return score


cdef double _c_dt_recurse(
    const int64_t* data_T,
    Py_ssize_t n_samples,
    const int64_t* card,
    Py_ssize_t var,
    Py_ssize_t k,
    const double* weights,
    bint has_weights,
    int32_t* idx,
    int32_t* tmp_idx,
    Py_ssize_t start,
    Py_ssize_t end,
    const int64_t* avail,
    Py_ssize_t n_avail,
    double alpha_k,
    double half_log_n,
    double leaf_penalty,
    int depth,
    int max_depth,
    int max_leaves,
    int* leaf_count,
    double* hist_buf,
    Py_ssize_t hist_cap,
) noexcept nogil:
    cdef Py_ssize_t n_sub = end - start
    if n_sub <= 0:
        return -leaf_penalty

    cdef const int64_t* var_col = data_T + var * n_samples
    cdef const int64_t* p_col
    cdef Py_ssize_t i, a, v, j, p, cp, best_a = -1, best_p = -1, best_cp = 0
    cdef int64_t r, pv, xv
    cdef double w_r, leaf_ll, leaf_score, children_ll, gain, best_gain = 1e-12
    cdef double* node_counts = hist_buf  # first k doubles for node counts
    cdef double* work_hist = hist_buf + k

    for j in range(k):
        node_counts[j] = 0.0
    if has_weights:
        for i in range(start, end):
            r = idx[i]
            xv = var_col[r]
            if 0 <= xv < k:
                node_counts[xv] += weights[r]
    else:
        for i in range(start, end):
            r = idx[i]
            xv = var_col[r]
            if 0 <= xv < k:
                node_counts[xv] += 1.0

    leaf_ll = _c_dt_ll_from_counts(node_counts, k, alpha_k)
    leaf_score = leaf_ll - leaf_penalty

    if n_avail == 0 or (max_depth >= 0 and depth >= max_depth):
        return leaf_score

    for a in range(n_avail):
        p = avail[a]
        cp = card[p]
        if max_leaves >= 0 and leaf_count[0] + <int>(cp - 1) > max_leaves:
            continue
        if cp * k > hist_cap - k:
            continue
        memset(work_hist, 0, cp * k * sizeof(double))
        p_col = data_T + p * n_samples
        if has_weights:
            for i in range(start, end):
                r = idx[i]
                pv = p_col[r]
                xv = var_col[r]
                if 0 <= pv < cp and 0 <= xv < k:
                    work_hist[pv * k + xv] += weights[r]
        else:
            for i in range(start, end):
                r = idx[i]
                pv = p_col[r]
                xv = var_col[r]
                if 0 <= pv < cp and 0 <= xv < k:
                    work_hist[pv * k + xv] += 1.0

        children_ll = 0.0
        for v in range(cp):
            children_ll += _c_dt_ll_from_counts(work_hist + v * k, k, alpha_k)

        gain = children_ll - leaf_ll - <double>((cp - 1) * (k - 1)) * half_log_n
        if gain > best_gain:
            best_gain = gain
            best_a = a
            best_p = p
            best_cp = cp

    if best_a < 0:
        return leaf_score

    leaf_count[0] += <int>(best_cp - 1)

    # Counting-sort partition idx[start:end] by data_T[best_p, r]
    cdef Py_ssize_t* counts_v = <Py_ssize_t*>malloc((best_cp + 1) * sizeof(Py_ssize_t))
    cdef Py_ssize_t* offsets_v = <Py_ssize_t*>malloc((best_cp + 1) * sizeof(Py_ssize_t))
    cdef int64_t* next_avail = <int64_t*>malloc((n_avail - 1 if n_avail > 1 else 1) * sizeof(int64_t))
    if counts_v == NULL or offsets_v == NULL or next_avail == NULL:
        if counts_v != NULL: free(counts_v)
        if offsets_v != NULL: free(offsets_v)
        if next_avail != NULL: free(next_avail)
        return leaf_score

    for v in range(best_cp + 1):
        counts_v[v] = 0
    p_col = data_T + best_p * n_samples
    for i in range(start, end):
        pv = p_col[idx[i]]
        if 0 <= pv < best_cp:
            counts_v[pv] += 1

    offsets_v[0] = start
    for v in range(best_cp):
        offsets_v[v + 1] = offsets_v[v] + counts_v[v]
        counts_v[v] = offsets_v[v]

    for i in range(start, end):
        r = idx[i]
        pv = p_col[r]
        if 0 <= pv < best_cp:
            tmp_idx[counts_v[pv]] = r
            counts_v[pv] += 1
    memcpy(idx + start, tmp_idx + start, n_sub * sizeof(int32_t))

    j = 0
    for a in range(n_avail):
        if a != best_a:
            next_avail[j] = avail[a]
            j += 1

    cdef double total = 0.0
    for v in range(best_cp):
        total += _c_dt_recurse(
            data_T, n_samples, card, var, k, weights, has_weights,
            idx, tmp_idx, offsets_v[v], offsets_v[v + 1],
            next_avail, n_avail - 1,
            alpha_k, half_log_n, leaf_penalty,
            depth + 1, max_depth, max_leaves, leaf_count,
            hist_buf, hist_cap,
        )

    free(counts_v)
    free(offsets_v)
    free(next_avail)
    return total


def dt_local_score(
    object data_T,
    object cardinality,
    int var,
    object parents,
    object weights,
    double alpha,
    int max_depth = -1,
    int max_leaves = -1,
):
    """Exact DecisionTreeMDLScorer local score in compiled C."""
    cdef cnp.ndarray[int64_t, ndim=2] dt_arr = np.ascontiguousarray(data_T, dtype=np.int64)
    cdef cnp.ndarray[int64_t, ndim=1] card_arr = np.ascontiguousarray(cardinality, dtype=np.int64)
    cdef cnp.ndarray[int64_t, ndim=1] pa_arr = np.ascontiguousarray(parents, dtype=np.int64)
    cdef Py_ssize_t n_samples = dt_arr.shape[1]
    cdef Py_ssize_t n_parents = pa_arr.shape[0]
    cdef Py_ssize_t k = card_arr[var]
    cdef double alpha_k = alpha / <double>k
    cdef double half_log_n = 0.5 * log(<double>n_samples) if n_samples > 0 else 0.0
    cdef double leaf_penalty = <double>(k - 1) * half_log_n

    cdef bint has_weights = weights is not None
    cdef cnp.ndarray[cnp.float64_t, ndim=1] w_arr
    cdef const double* w_ptr = NULL
    if has_weights:
        w_arr = np.ascontiguousarray(weights, dtype=np.float64)
        w_ptr = <const double*>cnp.PyArray_DATA(w_arr)

    cdef Py_ssize_t max_cp = 1, i
    for i in range(n_parents):
        if card_arr[pa_arr[i]] > max_cp:
            max_cp = card_arr[pa_arr[i]]
    cdef Py_ssize_t hist_cap = (max_cp + 1) * k

    cdef int32_t* idx = <int32_t*>malloc((n_samples if n_samples > 0 else 1) * sizeof(int32_t))
    cdef int32_t* tmp_idx = <int32_t*>malloc((n_samples if n_samples > 0 else 1) * sizeof(int32_t))
    cdef double* hist_buf = <double*>malloc(hist_cap * sizeof(double))
    if idx == NULL or tmp_idx == NULL or hist_buf == NULL:
        if idx != NULL: free(idx)
        if tmp_idx != NULL: free(tmp_idx)
        if hist_buf != NULL: free(hist_buf)
        raise MemoryError()

    cdef const int64_t* dt_ptr = <const int64_t*>cnp.PyArray_DATA(dt_arr)
    cdef const int64_t* card_ptr = <const int64_t*>cnp.PyArray_DATA(card_arr)
    cdef const int64_t* pa_ptr = <const int64_t*>cnp.PyArray_DATA(pa_arr)
    cdef int leaf_count = 1
    cdef double result = 0.0

    try:
        with nogil:
            for i in range(n_samples):
                idx[i] = <int32_t>i
            result = _c_dt_recurse(
                dt_ptr, n_samples, card_ptr, var, k, w_ptr, has_weights,
                idx, tmp_idx, 0, n_samples,
                pa_ptr, n_parents,
                alpha_k, half_log_n, leaf_penalty,
                0, max_depth, max_leaves, &leaf_count,
                hist_buf, hist_cap,
            )
    finally:
        free(idx)
        free(tmp_idx)
        free(hist_buf)

    return result


cdef struct _LeafPool:
    double* counts
    double* scores
    unsigned char* nonempty
    Py_ssize_t size
    Py_ssize_t cap
    Py_ssize_t k


cdef inline int _leaf_pool_push(
    _LeafPool* pool,
    const double* cnt,
    double score,
    unsigned char nonempty,
) noexcept nogil:
    cdef Py_ssize_t new_cap
    cdef double* new_counts
    cdef double* new_scores
    cdef unsigned char* new_ne
    if pool.size >= pool.cap:
        new_cap = pool.cap * 2 if pool.cap > 0 else 64
        new_counts = <double*>realloc(pool.counts, new_cap * pool.k * sizeof(double))
        new_scores = <double*>realloc(pool.scores, new_cap * sizeof(double))
        new_ne = <unsigned char*>realloc(pool.nonempty, new_cap * sizeof(unsigned char))
        if new_counts == NULL or new_scores == NULL or new_ne == NULL:
            if new_counts != NULL: pool.counts = new_counts
            if new_scores != NULL: pool.scores = new_scores
            if new_ne != NULL: pool.nonempty = new_ne
            return -1
        pool.counts = new_counts
        pool.scores = new_scores
        pool.nonempty = new_ne
        pool.cap = new_cap
    if cnt != NULL:
        memcpy(pool.counts + pool.size * pool.k, cnt, pool.k * sizeof(double))
    else:
        memset(pool.counts + pool.size * pool.k, 0, pool.k * sizeof(double))
    pool.scores[pool.size] = score
    pool.nonempty[pool.size] = nonempty
    pool.size += 1
    return 0


cdef void _c_merge_leaves_first_pair(
    _LeafPool* pool,
    Py_ssize_t leaf_start,
    double alpha,
    double alpha_k,
    double lg_alpha,
    double lg_alpha_k,
    double* merged_buf,
) noexcept nogil:
    """Exact match to DecisionGraphBayesianScorer._merge_leaves (first-pair lexicographical merge)."""
    cdef Py_ssize_t k = pool.k
    cdef Py_ssize_t n_sub, i, j, d, dst, src
    cdef double si, sj, sm, gain
    cdef bint changed = True

    while changed and (pool.size - leaf_start) > 1:
        changed = False
        n_sub = pool.size - leaf_start
        for i in range(n_sub):
            if not pool.nonempty[leaf_start + i]:
                continue
            si = pool.scores[leaf_start + i]
            for j in range(i + 1, n_sub):
                if not pool.nonempty[leaf_start + j]:
                    continue
                sj = pool.scores[leaf_start + j]
                for d in range(k):
                    merged_buf[d] = (
                        pool.counts[(leaf_start + i) * k + d]
                        + pool.counts[(leaf_start + j) * k + d]
                    )
                sm = _c_k2_ll_from_counts(merged_buf, k, alpha, alpha_k, lg_alpha, lg_alpha_k)
                gain = sm - si - sj
                if gain > 1e-12:
                    # Reorder [leaf_start..pool.size): remove i and j, append merged at end
                    dst = leaf_start + i
                    for src in range(leaf_start + i + 1, leaf_start + j):
                        memcpy(pool.counts + dst * k, pool.counts + src * k, k * sizeof(double))
                        pool.scores[dst] = pool.scores[src]
                        pool.nonempty[dst] = pool.nonempty[src]
                        dst += 1
                    for src in range(leaf_start + j + 1, pool.size):
                        memcpy(pool.counts + dst * k, pool.counts + src * k, k * sizeof(double))
                        pool.scores[dst] = pool.scores[src]
                        pool.nonempty[dst] = pool.nonempty[src]
                        dst += 1
                    memcpy(pool.counts + dst * k, merged_buf, k * sizeof(double))
                    pool.scores[dst] = sm
                    pool.nonempty[dst] = 1
                    pool.size = dst + 1
                    changed = True
                    break
            if changed:
                break


cdef void _c_dg_recurse(
    const int64_t* data_T,
    Py_ssize_t n_samples,
    const int64_t* card,
    Py_ssize_t var,
    Py_ssize_t k,
    const double* weights,
    bint has_weights,
    int32_t* idx,
    int32_t* tmp_idx,
    Py_ssize_t start,
    Py_ssize_t end,
    const int64_t* avail,
    Py_ssize_t n_avail,
    double alpha,
    double alpha_k,
    double lg_alpha,
    double lg_alpha_k,
    double half_log_n,
    bint use_k2_split,
    int depth,
    int max_depth,
    int max_leaves,
    int* leaf_count,
    double* hist_buf,
    Py_ssize_t hist_cap,
    _LeafPool* pool,
) noexcept nogil:
    cdef Py_ssize_t n_sub = end - start
    if n_sub <= 0:
        _leaf_pool_push(pool, NULL, 0.0, 0)
        return

    cdef const int64_t* var_col = data_T + var * n_samples
    cdef const int64_t* p_col
    cdef Py_ssize_t i, a, v, j, p, cp, best_a = -1, best_p = -1, best_cp = 0
    cdef int64_t r, pv, xv
    cdef double* node_counts = hist_buf
    cdef double* work_hist = hist_buf + k
    cdef double base_sc, children_sc, gain, best_gain = 1e-12, leaf_k2

    for j in range(k):
        node_counts[j] = 0.0
    if has_weights:
        for i in range(start, end):
            r = idx[i]
            xv = var_col[r]
            if 0 <= xv < k:
                node_counts[xv] += weights[r]
    else:
        for i in range(start, end):
            r = idx[i]
            xv = var_col[r]
            if 0 <= xv < k:
                node_counts[xv] += 1.0

    if n_avail == 0 or (max_depth >= 0 and depth >= max_depth):
        leaf_k2 = _c_k2_ll_from_counts(node_counts, k, alpha, alpha_k, lg_alpha, lg_alpha_k)
        _leaf_pool_push(pool, node_counts, leaf_k2, 1)
        return

    if use_k2_split:
        base_sc = _c_k2_ll_from_counts(node_counts, k, alpha, alpha_k, lg_alpha, lg_alpha_k)
    else:
        base_sc = _c_dt_ll_from_counts(node_counts, k, alpha_k)

    for a in range(n_avail):
        p = avail[a]
        cp = card[p]
        if max_leaves >= 0 and leaf_count[0] + <int>(cp - 1) > max_leaves:
            continue
        if cp * k > hist_cap - k:
            continue
        memset(work_hist, 0, cp * k * sizeof(double))
        p_col = data_T + p * n_samples
        if has_weights:
            for i in range(start, end):
                r = idx[i]
                pv = p_col[r]
                xv = var_col[r]
                if 0 <= pv < cp and 0 <= xv < k:
                    work_hist[pv * k + xv] += weights[r]
        else:
            for i in range(start, end):
                r = idx[i]
                pv = p_col[r]
                xv = var_col[r]
                if 0 <= pv < cp and 0 <= xv < k:
                    work_hist[pv * k + xv] += 1.0

        children_sc = 0.0
        if use_k2_split:
            for v in range(cp):
                children_sc += _c_k2_ll_from_counts(
                    work_hist + v * k, k, alpha, alpha_k, lg_alpha, lg_alpha_k
                )
            gain = children_sc - base_sc
        else:
            for v in range(cp):
                children_sc += _c_dt_ll_from_counts(work_hist + v * k, k, alpha_k)
            gain = children_sc - base_sc - <double>((cp - 1) * (k - 1)) * half_log_n

        if gain > best_gain:
            best_gain = gain
            best_a = a
            best_p = p
            best_cp = cp

    if best_a < 0:
        leaf_k2 = base_sc if use_k2_split else _c_k2_ll_from_counts(
            node_counts, k, alpha, alpha_k, lg_alpha, lg_alpha_k
        )
        _leaf_pool_push(pool, node_counts, leaf_k2, 1)
        return

    leaf_count[0] += <int>(best_cp - 1)
    cdef Py_ssize_t my_leaf_start = pool.size

    cdef Py_ssize_t* counts_v = <Py_ssize_t*>malloc((best_cp + 1) * sizeof(Py_ssize_t))
    cdef Py_ssize_t* offsets_v = <Py_ssize_t*>malloc((best_cp + 1) * sizeof(Py_ssize_t))
    cdef int64_t* next_avail = <int64_t*>malloc((n_avail - 1 if n_avail > 1 else 1) * sizeof(int64_t))
    if counts_v == NULL or offsets_v == NULL or next_avail == NULL:
        if counts_v != NULL: free(counts_v)
        if offsets_v != NULL: free(offsets_v)
        if next_avail != NULL: free(next_avail)
        return

    for v in range(best_cp + 1):
        counts_v[v] = 0
    p_col = data_T + best_p * n_samples
    for i in range(start, end):
        pv = p_col[idx[i]]
        if 0 <= pv < best_cp:
            counts_v[pv] += 1

    offsets_v[0] = start
    for v in range(best_cp):
        offsets_v[v + 1] = offsets_v[v] + counts_v[v]
        counts_v[v] = offsets_v[v]

    for i in range(start, end):
        r = idx[i]
        pv = p_col[r]
        if 0 <= pv < best_cp:
            tmp_idx[counts_v[pv]] = r
            counts_v[pv] += 1
    memcpy(idx + start, tmp_idx + start, n_sub * sizeof(int32_t))

    j = 0
    for a in range(n_avail):
        if a != best_a:
            next_avail[j] = avail[a]
            j += 1

    for v in range(best_cp):
        _c_dg_recurse(
            data_T, n_samples, card, var, k, weights, has_weights,
            idx, tmp_idx, offsets_v[v], offsets_v[v + 1],
            next_avail, n_avail - 1,
            alpha, alpha_k, lg_alpha, lg_alpha_k, half_log_n, use_k2_split,
            depth + 1, max_depth, max_leaves, leaf_count,
            hist_buf, hist_cap, pool,
        )

    free(counts_v)
    free(offsets_v)
    free(next_avail)

    # Bottom-up K2 leaf merge (matches DecisionGraphBayesianScorer._build_leaves)
    _c_merge_leaves_first_pair(pool, my_leaf_start, alpha, alpha_k, lg_alpha, lg_alpha_k, hist_buf)


def dg_local_score(
    object data_T,
    object cardinality,
    int var,
    object parents,
    object weights,
    double alpha,
    int max_depth = -1,
    int max_leaves = -1,
    bint use_k2_split = True,
):
    """Exact DecisionGraphBayesianScorer local score in compiled C."""
    cdef cnp.ndarray[int64_t, ndim=2] dt_arr = np.ascontiguousarray(data_T, dtype=np.int64)
    cdef cnp.ndarray[int64_t, ndim=1] card_arr = np.ascontiguousarray(cardinality, dtype=np.int64)
    cdef cnp.ndarray[int64_t, ndim=1] pa_arr = np.ascontiguousarray(parents, dtype=np.int64)
    cdef Py_ssize_t n_samples = dt_arr.shape[1]
    cdef Py_ssize_t n_parents = pa_arr.shape[0]
    cdef Py_ssize_t k = card_arr[var]
    cdef double alpha_k = alpha / <double>k
    cdef double lg_alpha = lgamma(alpha)
    cdef double lg_alpha_k = lgamma(alpha_k)
    cdef double half_log_n = 0.5 * log(<double>(n_samples if n_samples > 1 else 1))

    cdef bint has_weights = weights is not None
    cdef cnp.ndarray[cnp.float64_t, ndim=1] w_arr
    cdef const double* w_ptr = NULL
    if has_weights:
        w_arr = np.ascontiguousarray(weights, dtype=np.float64)
        w_ptr = <const double*>cnp.PyArray_DATA(w_arr)

    cdef Py_ssize_t max_cp = 1, i
    for i in range(n_parents):
        if card_arr[pa_arr[i]] > max_cp:
            max_cp = card_arr[pa_arr[i]]
    cdef Py_ssize_t hist_cap = (max_cp + 1) * k

    cdef int32_t* idx = <int32_t*>malloc((n_samples if n_samples > 0 else 1) * sizeof(int32_t))
    cdef int32_t* tmp_idx = <int32_t*>malloc((n_samples if n_samples > 0 else 1) * sizeof(int32_t))
    cdef double* hist_buf = <double*>malloc(hist_cap * sizeof(double))
    cdef _LeafPool pool
    pool.counts = <double*>malloc(64 * k * sizeof(double))
    pool.scores = <double*>malloc(64 * sizeof(double))
    pool.nonempty = <unsigned char*>malloc(64 * sizeof(unsigned char))
    pool.size = 0
    pool.cap = 64
    pool.k = k

    if (idx == NULL or tmp_idx == NULL or hist_buf == NULL
            or pool.counts == NULL or pool.scores == NULL or pool.nonempty == NULL):
        if idx != NULL: free(idx)
        if tmp_idx != NULL: free(tmp_idx)
        if hist_buf != NULL: free(hist_buf)
        if pool.counts != NULL: free(pool.counts)
        if pool.scores != NULL: free(pool.scores)
        if pool.nonempty != NULL: free(pool.nonempty)
        raise MemoryError()

    cdef const int64_t* dt_ptr = <const int64_t*>cnp.PyArray_DATA(dt_arr)
    cdef const int64_t* card_ptr = <const int64_t*>cnp.PyArray_DATA(card_arr)
    cdef const int64_t* pa_ptr = <const int64_t*>cnp.PyArray_DATA(pa_arr)
    cdef int leaf_count = 1
    cdef double total_score = 0.0

    try:
        with nogil:
            for i in range(n_samples):
                idx[i] = <int32_t>i
            _c_dg_recurse(
                dt_ptr, n_samples, card_ptr, var, k, w_ptr, has_weights,
                idx, tmp_idx, 0, n_samples,
                pa_ptr, n_parents,
                alpha, alpha_k, lg_alpha, lg_alpha_k, half_log_n, use_k2_split,
                0, max_depth, max_leaves, &leaf_count,
                hist_buf, hist_cap, &pool,
            )
            for i in range(pool.size):
                total_score += pool.scores[i]
    finally:
        free(idx)
        free(tmp_idx)
        free(hist_buf)
        free(pool.counts)
        free(pool.scores)
        free(pool.nonempty)

    return total_score


def dt_best_split(
    object data_T,
    object cardinality,
    int var,
    object idx,
    object candidates,
    object weights,
    double alpha,
    double n_eff_total,
    bint use_k2 = False,
    int max_extra_leaves = -1,
):
    """Evaluate all candidate split parents in one C pass; return ``(best_pos, best_gain)``.

    Used by ``learn_local_cpd`` (DT/DG CPD fitting, DTSL) and ``_ndg_grow_tree`` (HBOA A5).
    """
    cdef cnp.ndarray[int64_t, ndim=2] dt_arr = np.ascontiguousarray(data_T, dtype=np.int64)
    cdef cnp.ndarray[int64_t, ndim=1] card_arr = np.ascontiguousarray(cardinality, dtype=np.int64)
    cdef cnp.ndarray[int64_t, ndim=1] idx_arr = np.ascontiguousarray(idx, dtype=np.int64)
    cdef cnp.ndarray[int64_t, ndim=1] cand_arr = np.ascontiguousarray(candidates, dtype=np.int64)
    cdef Py_ssize_t n_samples = dt_arr.shape[1]
    cdef Py_ssize_t n_sub = idx_arr.shape[0]
    cdef Py_ssize_t n_cand = cand_arr.shape[0]
    if n_sub == 0 or n_cand == 0:
        return (-1, 0.0)

    cdef Py_ssize_t k = card_arr[var]
    cdef double alpha_k = alpha / <double>k
    cdef double lg_alpha = lgamma(alpha) if use_k2 else 0.0
    cdef double lg_alpha_k = lgamma(alpha_k) if use_k2 else 0.0
    cdef double half_log_n = 0.5 * log(n_eff_total if n_eff_total > 1.0 else 1.0)

    cdef bint has_weights = weights is not None
    cdef cnp.ndarray[cnp.float64_t, ndim=1] w_arr
    cdef const double* w_ptr = NULL
    if has_weights:
        w_arr = np.ascontiguousarray(weights, dtype=np.float64)
        w_ptr = <const double*>cnp.PyArray_DATA(w_arr)

    cdef Py_ssize_t max_cp = 1, a, i, v, p, cp
    for a in range(n_cand):
        if card_arr[cand_arr[a]] > max_cp:
            max_cp = card_arr[cand_arr[a]]

    cdef double* buf = <double*>malloc((max_cp + 1) * k * sizeof(double))
    if buf == NULL:
        raise MemoryError()

    cdef const int64_t* dt_ptr = <const int64_t*>cnp.PyArray_DATA(dt_arr)
    cdef const int64_t* card_ptr = <const int64_t*>cnp.PyArray_DATA(card_arr)
    cdef const int64_t* idx_ptr = <const int64_t*>cnp.PyArray_DATA(idx_arr)
    cdef const int64_t* cand_ptr = <const int64_t*>cnp.PyArray_DATA(cand_arr)
    cdef const int64_t* var_col = dt_ptr + var * n_samples
    cdef const int64_t* p_col
    cdef double* node_counts = buf
    cdef double* hist = buf + k
    cdef int64_t r, pv, xv
    cdef double base_sc, ch_sc, gain, best_gain = 1e-12
    cdef Py_ssize_t best_pos = -1

    try:
        with nogil:
            memset(node_counts, 0, k * sizeof(double))
            if has_weights:
                for i in range(n_sub):
                    r = idx_ptr[i]
                    xv = var_col[r]
                    if 0 <= xv < k:
                        node_counts[xv] += w_ptr[r]
            else:
                for i in range(n_sub):
                    r = idx_ptr[i]
                    xv = var_col[r]
                    if 0 <= xv < k:
                        node_counts[xv] += 1.0

            if use_k2:
                base_sc = _c_k2_ll_from_counts(node_counts, k, alpha, alpha_k, lg_alpha, lg_alpha_k)
            else:
                base_sc = _c_dt_ll_from_counts(node_counts, k, alpha_k)

            for a in range(n_cand):
                p = cand_ptr[a]
                cp = card_ptr[p]
                if max_extra_leaves >= 0 and <int>(cp - 1) > max_extra_leaves:
                    continue
                memset(hist, 0, cp * k * sizeof(double))
                p_col = dt_ptr + p * n_samples
                if has_weights:
                    for i in range(n_sub):
                        r = idx_ptr[i]
                        pv = p_col[r]
                        xv = var_col[r]
                        if 0 <= pv < cp and 0 <= xv < k:
                            hist[pv * k + xv] += w_ptr[r]
                else:
                    for i in range(n_sub):
                        r = idx_ptr[i]
                        pv = p_col[r]
                        xv = var_col[r]
                        if 0 <= pv < cp and 0 <= xv < k:
                            hist[pv * k + xv] += 1.0

                ch_sc = 0.0
                if use_k2:
                    for v in range(cp):
                        ch_sc += _c_k2_ll_from_counts(
                            hist + v * k, k, alpha, alpha_k, lg_alpha, lg_alpha_k
                        )
                    gain = ch_sc - base_sc
                else:
                    for v in range(cp):
                        ch_sc += _c_dt_ll_from_counts(hist + v * k, k, alpha_k)
                    gain = ch_sc - base_sc - <double>((cp - 1) * (k - 1)) * half_log_n

                if gain > best_gain:
                    best_gain = gain
                    best_pos = a
    finally:
        free(buf)

    return (int(best_pos), float(best_gain))


def merge_leaves_best_k2(object leaf_counts, double alpha):
    """Exact greedy best-pair K2 leaf merging for ``local_structure._merge_leaves``."""
    cdef cnp.ndarray[cnp.float64_t, ndim=2] lc_arr = np.ascontiguousarray(leaf_counts, dtype=np.float64)
    cdef Py_ssize_t n_leaves = lc_arr.shape[0]
    cdef Py_ssize_t k = lc_arr.shape[1]
    cdef list groups = [[int(i)] for i in range(n_leaves)]
    if n_leaves <= 1:
        return groups

    cdef double alpha_k = alpha / <double>k
    cdef double lg_alpha = lgamma(alpha)
    cdef double lg_alpha_k = lgamma(alpha_k)
    cdef double* counts = <double*>malloc(n_leaves * k * sizeof(double))
    cdef double* scores = <double*>malloc(n_leaves * sizeof(double))
    cdef double* merged = <double*>malloc(k * sizeof(double))
    cdef double* best_merged = <double*>malloc(k * sizeof(double))
    if counts == NULL or scores == NULL or merged == NULL or best_merged == NULL:
        if counts != NULL: free(counts)
        if scores != NULL: free(scores)
        if merged != NULL: free(merged)
        if best_merged != NULL: free(best_merged)
        raise MemoryError()

    cdef Py_ssize_t m = n_leaves, i, j, d, bi, bj
    cdef double si, sj, sm, gain, best_gain, best_sm
    memcpy(counts, cnp.PyArray_DATA(lc_arr), n_leaves * k * sizeof(double))

    try:
        for i in range(m):
            scores[i] = _c_k2_ll_from_counts(counts + i * k, k, alpha, alpha_k, lg_alpha, lg_alpha_k)

        while m > 1:
            best_gain = 1e-12
            bi = -1
            bj = -1
            best_sm = 0.0
            with nogil:
                for i in range(m):
                    si = scores[i]
                    for j in range(i + 1, m):
                        sj = scores[j]
                        for d in range(k):
                            merged[d] = counts[i * k + d] + counts[j * k + d]
                        sm = _c_k2_ll_from_counts(merged, k, alpha, alpha_k, lg_alpha, lg_alpha_k)
                        gain = sm - si - sj
                        if gain > best_gain:
                            best_gain = gain
                            bi = i
                            bj = j
                            best_sm = sm
                            memcpy(best_merged, merged, k * sizeof(double))
            if bi < 0:
                break
            groups[bi] = groups[bi] + groups[bj]
            del groups[bj]
            memcpy(counts + bi * k, best_merged, k * sizeof(double))
            scores[bi] = best_sm
            # Shift entries > bj left by 1
            for i in range(bj, m - 1):
                memcpy(counts + i * k, counts + (i + 1) * k, k * sizeof(double))
                scores[i] = scores[i + 1]
            m -= 1
    finally:
        free(counts)
        free(scores)
        free(merged)
        free(best_merged)

    return groups


# ===========================================================================
# Tabular BN scoring kernels (R3: EBNA, BOA, LFDA)
# ===========================================================================

cdef inline double _c_tabular_ll_from_hist(
    const double* hist, Py_ssize_t n_cfg, Py_ssize_t k, double alpha
) noexcept nogil:
    cdef Py_ssize_t r, j
    cdef double row_sum, total, c, ll = 0.0
    for r in range(n_cfg):
        row_sum = 0.0
        for j in range(k):
            row_sum += hist[r * k + j]
        if row_sum <= 0.0 and alpha <= 0.0:
            continue
        total = row_sum + k * alpha
        if total <= 0.0:
            continue
        for j in range(k):
            c = hist[r * k + j] + alpha
            if c > 0.0:
                ll += c * log(c / total)
    return ll


def tabular_ll_score(
    object data_T,
    object cardinality,
    int var,
    object parents,
    object weights,
    double alpha = 0.0,
):
    """Exact ``scoring._log_likelihood`` in one C pass over ``data_T``."""
    cdef cnp.ndarray[int64_t, ndim=2] dt_arr = np.ascontiguousarray(data_T, dtype=np.int64)
    cdef cnp.ndarray[int64_t, ndim=1] card_arr = np.ascontiguousarray(cardinality, dtype=np.int64)
    cdef cnp.ndarray[int64_t, ndim=1] pa_arr = np.ascontiguousarray(parents, dtype=np.int64)
    cdef Py_ssize_t n_samples = dt_arr.shape[1]
    cdef Py_ssize_t n_pa = pa_arr.shape[0]
    cdef Py_ssize_t k = card_arr[var]
    cdef Py_ssize_t n_cfg = 1, j, s, cfg
    cdef int64_t xv

    cdef bint has_weights = weights is not None
    cdef cnp.ndarray[cnp.float64_t, ndim=1] w_arr
    cdef const double* w_ptr = NULL
    if has_weights:
        w_arr = np.ascontiguousarray(weights, dtype=np.float64)
        w_ptr = <const double*>cnp.PyArray_DATA(w_arr)

    for j in range(n_pa):
        n_cfg *= card_arr[pa_arr[j]]

    cdef double* hist = <double*>calloc(n_cfg * k, sizeof(double))
    cdef int64_t* mult = <int64_t*>malloc((n_pa if n_pa > 0 else 1) * sizeof(int64_t))
    if hist == NULL or mult == NULL:
        if hist != NULL: free(hist)
        if mult != NULL: free(mult)
        raise MemoryError()

    cdef const int64_t* dt_ptr = <const int64_t*>cnp.PyArray_DATA(dt_arr)
    cdef const int64_t* card_ptr = <const int64_t*>cnp.PyArray_DATA(card_arr)
    cdef const int64_t* pa_ptr = <const int64_t*>cnp.PyArray_DATA(pa_arr)
    cdef const int64_t* var_col = dt_ptr + var * n_samples
    cdef double res = 0.0

    try:
        with nogil:
            if n_pa == 0:
                if has_weights:
                    for s in range(n_samples):
                        xv = var_col[s]
                        if 0 <= xv < k:
                            hist[xv] += w_ptr[s]
                else:
                    for s in range(n_samples):
                        xv = var_col[s]
                        if 0 <= xv < k:
                            hist[xv] += 1.0
            else:
                cfg = 1
                for j in range(n_pa):
                    mult[j] = cfg
                    cfg *= card_ptr[pa_ptr[j]]
                if has_weights:
                    for s in range(n_samples):
                        cfg = 0
                        for j in range(n_pa):
                            cfg += dt_ptr[pa_ptr[j] * n_samples + s] * mult[j]
                        xv = var_col[s]
                        if 0 <= cfg < n_cfg and 0 <= xv < k:
                            hist[cfg * k + xv] += w_ptr[s]
                else:
                    for s in range(n_samples):
                        cfg = 0
                        for j in range(n_pa):
                            cfg += dt_ptr[pa_ptr[j] * n_samples + s] * mult[j]
                        xv = var_col[s]
                        if 0 <= cfg < n_cfg and 0 <= xv < k:
                            hist[cfg * k + xv] += 1.0
            res = _c_tabular_ll_from_hist(hist, n_cfg, k, alpha)
    finally:
        free(hist)
        free(mult)

    return res


def tabular_k2_score(
    object data_T,
    object cardinality,
    int var,
    object parents,
    object weights,
    double alpha = 1.0,
):
    """Exact ``K2ScoringMethod.local_score`` in one C pass over ``data_T``."""
    cdef cnp.ndarray[int64_t, ndim=2] dt_arr = np.ascontiguousarray(data_T, dtype=np.int64)
    cdef cnp.ndarray[int64_t, ndim=1] card_arr = np.ascontiguousarray(cardinality, dtype=np.int64)
    cdef cnp.ndarray[int64_t, ndim=1] pa_arr = np.ascontiguousarray(parents, dtype=np.int64)
    cdef Py_ssize_t n_samples = dt_arr.shape[1]
    cdef Py_ssize_t n_pa = pa_arr.shape[0]
    cdef Py_ssize_t k = card_arr[var]
    cdef double alpha_k = alpha / <double>k
    cdef double lg_alpha = lgamma(alpha)
    cdef double lg_alpha_k = lgamma(alpha_k)
    cdef Py_ssize_t n_cfg = 1, j, s, r, cfg
    cdef int64_t xv

    cdef bint has_weights = weights is not None
    cdef cnp.ndarray[cnp.float64_t, ndim=1] w_arr
    cdef const double* w_ptr = NULL
    if has_weights:
        w_arr = np.ascontiguousarray(weights, dtype=np.float64)
        w_ptr = <const double*>cnp.PyArray_DATA(w_arr)

    for j in range(n_pa):
        n_cfg *= card_arr[pa_arr[j]]

    cdef double* hist = <double*>calloc(n_cfg * k, sizeof(double))
    cdef int64_t* mult = <int64_t*>malloc((n_pa if n_pa > 0 else 1) * sizeof(int64_t))
    if hist == NULL or mult == NULL:
        if hist != NULL: free(hist)
        if mult != NULL: free(mult)
        raise MemoryError()

    cdef const int64_t* dt_ptr = <const int64_t*>cnp.PyArray_DATA(dt_arr)
    cdef const int64_t* card_ptr = <const int64_t*>cnp.PyArray_DATA(card_arr)
    cdef const int64_t* pa_ptr = <const int64_t*>cnp.PyArray_DATA(pa_arr)
    cdef const int64_t* var_col = dt_ptr + var * n_samples
    cdef double res = 0.0

    try:
        with nogil:
            if n_pa == 0:
                if has_weights:
                    for s in range(n_samples):
                        xv = var_col[s]
                        if 0 <= xv < k:
                            hist[xv] += w_ptr[s]
                else:
                    for s in range(n_samples):
                        xv = var_col[s]
                        if 0 <= xv < k:
                            hist[xv] += 1.0
                res = _c_k2_ll_from_counts(hist, k, alpha, alpha_k, lg_alpha, lg_alpha_k)
            else:
                cfg = 1
                for j in range(n_pa):
                    mult[j] = cfg
                    cfg *= card_ptr[pa_ptr[j]]
                if has_weights:
                    for s in range(n_samples):
                        cfg = 0
                        for j in range(n_pa):
                            cfg += dt_ptr[pa_ptr[j] * n_samples + s] * mult[j]
                        xv = var_col[s]
                        if 0 <= cfg < n_cfg and 0 <= xv < k:
                            hist[cfg * k + xv] += w_ptr[s]
                else:
                    for s in range(n_samples):
                        cfg = 0
                        for j in range(n_pa):
                            cfg += dt_ptr[pa_ptr[j] * n_samples + s] * mult[j]
                        xv = var_col[s]
                        if 0 <= cfg < n_cfg and 0 <= xv < k:
                            hist[cfg * k + xv] += 1.0
                for r in range(n_cfg):
                    res += _c_k2_ll_from_counts(
                        hist + r * k, k, alpha, alpha_k, lg_alpha, lg_alpha_k
                    )
    finally:
        free(hist)
        free(mult)

    return res


# ===========================================================================
# Stratified Chi-Square CI test kernel (R3: PC, Stable-PC, Grow-Shrink)
# ===========================================================================

def chi2_ci_stat(
    object data_T,
    int x,
    int y,
    object cond,
    object cardinality,
    object weights,
):
    """Exact stratified chi-square ``(total_stat, total_dof)`` in one C pass."""
    cdef cnp.ndarray[int64_t, ndim=2] dt_arr = np.ascontiguousarray(data_T, dtype=np.int64)
    cdef cnp.ndarray[int64_t, ndim=1] card_arr = np.ascontiguousarray(cardinality, dtype=np.int64)
    cdef cnp.ndarray[int64_t, ndim=1] cond_arr = np.ascontiguousarray(cond, dtype=np.int64)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] w_arr = np.ascontiguousarray(weights, dtype=np.float64)

    cdef Py_ssize_t n_samples = dt_arr.shape[1]
    cdef Py_ssize_t n_cond = cond_arr.shape[0]
    cdef Py_ssize_t cx = card_arr[x]
    cdef Py_ssize_t cy = card_arr[y]
    cdef const int64_t* dt_ptr = <const int64_t*>cnp.PyArray_DATA(dt_arr)
    cdef const int64_t* card_ptr = <const int64_t*>cnp.PyArray_DATA(card_arr)
    cdef const int64_t* cond_ptr = <const int64_t*>cnp.PyArray_DATA(cond_arr)
    cdef const double* w_ptr = <const double*>cnp.PyArray_DATA(w_arr)
    cdef const int64_t* x_col = dt_ptr + x * n_samples
    cdef const int64_t* y_col = dt_ptr + y * n_samples

    cdef Py_ssize_t i, j, s, c_idx, n_strata = 1
    cdef int64_t xv, yv, mult, cfg
    cdef double n_tot, exp_val, diff, stat = 0.0
    cdef int total_dof = 0, act_r, act_c, dof

    cdef double* table = <double*>malloc(cx * cy * sizeof(double))
    cdef double* row_s = <double*>malloc(cx * sizeof(double))
    cdef double* col_s = <double*>malloc(cy * sizeof(double))
    cdef int32_t* head = NULL
    cdef int32_t* nxt = NULL
    cdef int32_t* touched = NULL
    cdef Py_ssize_t n_touched = 0

    if table == NULL or row_s == NULL or col_s == NULL:
        if table != NULL: free(table)
        if row_s != NULL: free(row_s)
        if col_s != NULL: free(col_s)
        raise MemoryError()

    try:
        if n_cond == 0:
            with nogil:
                memset(table, 0, cx * cy * sizeof(double))
                for s in range(n_samples):
                    xv = x_col[s]
                    yv = y_col[s]
                    if 0 <= xv < cx and 0 <= yv < cy:
                        table[xv * cy + yv] += w_ptr[s]
                n_tot = 0.0
                for i in range(cx):
                    row_s[i] = 0.0
                for j in range(cy):
                    col_s[j] = 0.0
                for i in range(cx):
                    for j in range(cy):
                        exp_val = table[i * cy + j]
                        row_s[i] += exp_val
                        col_s[j] += exp_val
                        n_tot += exp_val
                if n_tot > 0.0:
                    for i in range(cx):
                        if row_s[i] <= 0.0:
                            continue
                        for j in range(cy):
                            if col_s[j] <= 0.0:
                                continue
                            exp_val = (row_s[i] * col_s[j]) / n_tot
                            if exp_val > 0.0:
                                diff = table[i * cy + j] - exp_val
                                stat += (diff * diff) / exp_val
                    total_dof = <int>((cx - 1) * (cy - 1))
            return (float(stat), int(total_dof))

        # Check total conditioning configurations
        for j in range(n_cond):
            n_strata *= card_ptr[cond_ptr[j]]
            if n_strata > 1048576:
                break

        if n_strata <= 1048576:
            head = <int32_t*>malloc(n_strata * sizeof(int32_t))
            nxt = <int32_t*>malloc((n_samples if n_samples > 0 else 1) * sizeof(int32_t))
            touched = <int32_t*>malloc((n_samples if n_samples > 0 else 1) * sizeof(int32_t))
            if head == NULL or nxt == NULL or touched == NULL:
                raise MemoryError()
            with nogil:
                for i in range(n_strata):
                    head[i] = -1
                for s in range(n_samples):
                    cfg = 0
                    mult = 1
                    for j in range(n_cond):
                        cfg += dt_ptr[cond_ptr[j] * n_samples + s] * mult
                        mult *= card_ptr[cond_ptr[j]]
                    if 0 <= cfg < n_strata:
                        if head[cfg] == -1:
                            touched[n_touched] = <int32_t>cfg
                            n_touched += 1
                        nxt[s] = head[cfg]
                        head[cfg] = <int32_t>s

                for c_idx in range(n_touched):
                    cfg = touched[c_idx]
                    memset(table, 0, cx * cy * sizeof(double))
                    s = head[cfg]
                    while s != -1:
                        xv = x_col[s]
                        yv = y_col[s]
                        if 0 <= xv < cx and 0 <= yv < cy:
                            table[xv * cy + yv] += w_ptr[s]
                        s = nxt[s]
                    n_tot = 0.0
                    for i in range(cx):
                        row_s[i] = 0.0
                    for j in range(cy):
                        col_s[j] = 0.0
                    for i in range(cx):
                        for j in range(cy):
                            exp_val = table[i * cy + j]
                            row_s[i] += exp_val
                            col_s[j] += exp_val
                            n_tot += exp_val
                    if n_tot <= 0.0:
                        continue
                    act_r = 0
                    for i in range(cx):
                        if row_s[i] > 0.0:
                            act_r += 1
                    act_c = 0
                    for j in range(cy):
                        if col_s[j] > 0.0:
                            act_c += 1
                    dof = (act_r - 1) * (act_c - 1)
                    if dof <= 0:
                        continue
                    for i in range(cx):
                        if row_s[i] <= 0.0:
                            continue
                        for j in range(cy):
                            if col_s[j] <= 0.0:
                                continue
                            exp_val = (row_s[i] * col_s[j]) / n_tot
                            if exp_val > 0.0:
                                diff = table[i * cy + j] - exp_val
                                stat += (diff * diff) / exp_val
                    total_dof += dof
            return (float(stat), int(total_dof))
    finally:
        free(table)
        free(row_s)
        free(col_s)
        if head != NULL: free(head)
        if nxt != NULL: free(nxt)
        if touched != NULL: free(touched)

    # Fallback for huge conditioning tables (> 1M strata): group by unique rows in Python
    cond_data = np.asarray(dt_arr[cond_arr].T)
    _, inv = np.unique(cond_data, axis=0, return_inverse=True)
    n_u = int(inv.max()) + 1 if inv.size > 0 else 0
    for u in range(n_u):
        mask = inv == u
        t = np.zeros((cx, cy), dtype=np.float64)
        np.add.at(t, (dt_arr[x, mask], dt_arr[y, mask]), w_arr[mask])
        n_t = float(t.sum())
        if n_t <= 0.0:
            continue
        rs = t.sum(axis=1, keepdims=True)
        cs = t.sum(axis=0, keepdims=True)
        d = (int((rs[:, 0] > 0).sum()) - 1) * (int((cs[0, :] > 0).sum()) - 1)
        if d <= 0:
            continue
        exp = (rs @ cs) / n_t
        v_mask = exp > 0
        if np.any(v_mask):
            stat += float(np.sum(((t[v_mask] - exp[v_mask]) ** 2) / exp[v_mask]))
            total_dof += d
    return (float(stat), int(total_dof))


# ===========================================================================
# Group-Lasso Block Coordinate Descent kernel (R3: SARTRE / HSARTRE)
# ===========================================================================

cdef inline int _c_solve_small_spd(
    const double* A, const double* b, double* x, Py_ssize_t d, double* work
) noexcept nogil:
    """Solve d x d linear system A x = b via Gaussian elimination with partial pivoting."""
    cdef Py_ssize_t i, j, r, piv
    cdef double max_v, val, factor, tmp
    cdef double* M = work
    cdef double* rhs = work + d * d

    memcpy(M, A, d * d * sizeof(double))
    memcpy(rhs, b, d * sizeof(double))

    for i in range(d):
        piv = i
        max_v = fabs(M[i * d + i])
        for r in range(i + 1, d):
            val = fabs(M[r * d + i])
            if val > max_v:
                max_v = val
                piv = r
        if max_v < 1e-15:
            return -1
        if piv != i:
            for j in range(i, d):
                tmp = M[i * d + j]
                M[i * d + j] = M[piv * d + j]
                M[piv * d + j] = tmp
            tmp = rhs[i]
            rhs[i] = rhs[piv]
            rhs[piv] = tmp
        for r in range(i + 1, d):
            factor = M[r * d + i] / M[i * d + i]
            for j in range(i + 1, d):
                M[r * d + j] -= factor * M[i * d + j]
            rhs[r] -= factor * rhs[i]

    for i in range(d - 1, -1, -1):
        val = rhs[i]
        for j in range(i + 1, d):
            val -= M[i * d + j] * x[j]
        x[i] = val / M[i * d + i]
    return 0


def group_lasso_bcd(
    object phi,
    object y,
    object group_starts,
    object group_sizes,
    double lam,
    int max_iter = 200,
    double tol = 1e-5,
) -> np.ndarray:
    """Fast Cython block coordinate descent for ``0.5*||y - phi @ beta||^2 + lam * sum_g ||beta_g||_2``."""
    cdef cnp.ndarray[cnp.float64_t, ndim=2] phi_T = np.ascontiguousarray(np.asarray(phi, dtype=np.float64).T)
    cdef cnp.ndarray[cnp.float64_t, ndim=1] y_arr = np.ascontiguousarray(y, dtype=np.float64)
    cdef cnp.ndarray[int64_t, ndim=1] g_starts = np.ascontiguousarray(group_starts, dtype=np.int64)
    cdef cnp.ndarray[int64_t, ndim=1] g_sizes = np.ascontiguousarray(group_sizes, dtype=np.int64)

    cdef Py_ssize_t p = phi_T.shape[0]
    cdef Py_ssize_t n = phi_T.shape[1]
    cdef Py_ssize_t n_groups = g_starts.shape[0]
    cdef cnp.ndarray[cnp.float64_t, ndim=1] beta = np.zeros(p, dtype=np.float64)
    if p == 0 or n == 0 or n_groups == 0:
        return beta

    cdef Py_ssize_t max_d = 1, gi, d, st, i, j, s, it, inner
    for gi in range(n_groups):
        if g_sizes[gi] > max_d:
            max_d = g_sizes[gi]

    cdef const double* phiT_ptr = <const double*>cnp.PyArray_DATA(phi_T)
    cdef const double* y_ptr = <const double*>cnp.PyArray_DATA(y_arr)
    cdef const int64_t* gs_ptr = <const int64_t*>cnp.PyArray_DATA(g_starts)
    cdef const int64_t* gd_ptr = <const int64_t*>cnp.PyArray_DATA(g_sizes)
    cdef double* beta_ptr = <double*>cnp.PyArray_DATA(beta)

    cdef double* resid = <double*>malloc(n * sizeof(double))
    cdef double* grams = <double*>malloc(n_groups * max_d * max_d * sizeof(double))
    cdef double* z_buf = <double*>malloc(max_d * sizeof(double))
    cdef double* bg = <double*>malloc(max_d * sizeof(double))
    cdef double* bg_new = <double*>malloc(max_d * sizeof(double))
    cdef double* Gr = <double*>malloc(max_d * max_d * sizeof(double))
    cdef double* solve_work = <double*>malloc((max_d * max_d + max_d) * sizeof(double))

    if (resid == NULL or grams == NULL or z_buf == NULL or bg == NULL
            or bg_new == NULL or Gr == NULL or solve_work == NULL):
        if resid != NULL: free(resid)
        if grams != NULL: free(grams)
        if z_buf != NULL: free(z_buf)
        if bg != NULL: free(bg)
        if bg_new != NULL: free(bg_new)
        if Gr != NULL: free(Gr)
        if solve_work != NULL: free(solve_work)
        raise MemoryError()

    cdef double g00, old_b, new_b, diff, max_change, z_norm, nrm, step_diff, acc
    cdef const double* col_i
    cdef const double* col_j
    cdef double* G_ptr

    try:
        with nogil:
            memcpy(resid, y_ptr, n * sizeof(double))

            # Precompute per-group Gram matrices
            for gi in range(n_groups):
                st = gs_ptr[gi]
                d = gd_ptr[gi]
                G_ptr = grams + gi * max_d * max_d
                for i in range(d):
                    col_i = phiT_ptr + (st + i) * n
                    for j in range(i, d):
                        col_j = phiT_ptr + (st + j) * n
                        acc = 0.0
                        for s in range(n):
                            acc += col_i[s] * col_j[s]
                        G_ptr[i * d + j] = acc
                        G_ptr[j * d + i] = acc

            for it in range(max_iter):
                max_change = 0.0
                for gi in range(n_groups):
                    st = gs_ptr[gi]
                    d = gd_ptr[gi]
                    G_ptr = grams + gi * max_d * max_d

                    if d == 1:
                        col_i = phiT_ptr + st * n
                        old_b = beta_ptr[st]
                        g00 = G_ptr[0]
                        # z = col_i . (resid + old_b * col_i) = col_i . resid + old_b * g00
                        acc = 0.0
                        for s in range(n):
                            acc += col_i[s] * resid[s]
                        acc += old_b * g00
                        if acc > lam and g00 > 1e-12:
                            new_b = (acc - lam) / g00
                        elif acc < -lam and g00 > 1e-12:
                            new_b = (acc + lam) / g00
                        else:
                            new_b = 0.0
                        diff = new_b - old_b
                        if diff != 0.0:
                            beta_ptr[st] = new_b
                            for s in range(n):
                                resid[s] -= diff * col_i[s]
                            if fabs(diff) > max_change:
                                max_change = fabs(diff)
                    else:
                        # General d >= 2 group
                        for i in range(d):
                            col_i = phiT_ptr + (st + i) * n
                            acc = 0.0
                            for s in range(n):
                                acc += col_i[s] * resid[s]
                            for j in range(d):
                                acc += G_ptr[i * d + j] * beta_ptr[st + j]
                            z_buf[i] = acc

                        z_norm = 0.0
                        for i in range(d):
                            z_norm += z_buf[i] * z_buf[i]
                        z_norm = sqrt(z_norm)

                        if z_norm > lam:
                            # Initial ridge solve: (G + 1e-8 I) bg = z
                            memcpy(Gr, G_ptr, d * d * sizeof(double))
                            for i in range(d):
                                Gr[i * d + i] += 1e-8
                            if _c_solve_small_spd(Gr, z_buf, bg, d, solve_work) != 0:
                                for i in range(d):
                                    bg[i] = 0.0
                            for inner in range(25):
                                nrm = 0.0
                                for i in range(d):
                                    nrm += bg[i] * bg[i]
                                nrm = sqrt(nrm)
                                if nrm < 1e-12:
                                    break
                                memcpy(Gr, G_ptr, d * d * sizeof(double))
                                for i in range(d):
                                    Gr[i * d + i] += lam / nrm
                                if _c_solve_small_spd(Gr, z_buf, bg_new, d, solve_work) != 0:
                                    break
                                step_diff = 0.0
                                for i in range(d):
                                    diff = bg_new[i] - bg[i]
                                    step_diff += diff * diff
                                    bg[i] = bg_new[i]
                                if sqrt(step_diff) < 1e-9:
                                    break
                        else:
                            for i in range(d):
                                bg[i] = 0.0

                        step_diff = 0.0
                        for i in range(d):
                            diff = bg[i] - beta_ptr[st + i]
                            step_diff += diff * diff
                            if diff != 0.0:
                                beta_ptr[st + i] = bg[i]
                                col_i = phiT_ptr + (st + i) * n
                                for s in range(n):
                                    resid[s] -= diff * col_i[s]
                        step_diff = sqrt(step_diff)
                        if step_diff > max_change:
                            max_change = step_diff

                if max_change < tol:
                    break
    finally:
        free(resid)
        free(grams)
        free(z_buf)
        free(bg)
        free(bg_new)
        free(Gr)
        free(solve_work)

    return beta
