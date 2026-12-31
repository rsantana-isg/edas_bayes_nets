"""Pure-Python / NumPy reference implementations of acceleration kernels.

These functions serve two purposes:
1. Pure-Python fallback when Cython extension is not compiled or disabled.
2. Oracle for equivalence testing in tests/test_native_equivalence.py.
"""

from typing import List, Optional, Sequence, Union
import numpy as np
from scipy.special import gammaln


def _ensure_valid_probs(probs: np.ndarray) -> np.ndarray:
    """Normalise probabilities and guard against numerical noise."""
    p = np.asarray(probs, dtype=float)
    p = np.clip(p, 0.0, None)
    total = p.sum()
    if total <= 0.0:
        return np.ones_like(p) / len(p)
    return p / total


def config_index(
    values: np.ndarray,
    parent_card: Sequence[int],
) -> np.ndarray:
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
    v = np.asarray(values, dtype=np.int64)
    if v.ndim == 1:
        v = v.reshape(-1, 1)
    n_samples, n_parents = v.shape
    if n_parents == 0:
        return np.zeros(n_samples, dtype=np.int64)
    configs = np.zeros(n_samples, dtype=np.int64)
    mult = 1
    for j in range(n_parents):
        configs += v[:, j] * mult
        mult *= int(parent_card[j])
    return configs


def count_configs(
    data_col: np.ndarray,
    parent_cols: Union[np.ndarray, None],
    parent_card: Union[Sequence[int], int, None],
    k: int,
    weights: Optional[np.ndarray] = None,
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
    y = np.asarray(data_col, dtype=np.int64)
    w = None if weights is None else np.asarray(weights, dtype=np.float64)

    if parent_cols is None or (isinstance(parent_cols, np.ndarray) and parent_cols.size == 0):
        hist = np.bincount(y, weights=w, minlength=k).astype(np.float64)
        return hist.reshape(1, k)

    p_arr = np.asarray(parent_cols)
    if p_arr.ndim == 2:
        if p_arr.shape[1] == 0:
            hist = np.bincount(y, weights=w, minlength=k).astype(np.float64)
            return hist.reshape(1, k)
        card_list = [int(c) for c in parent_card] if parent_card is not None else []
        n_configs = int(np.prod(card_list)) if card_list else 1
        configs = config_index(p_arr, card_list)
    elif p_arr.ndim == 1:
        configs = p_arr.astype(np.int64)
        if isinstance(parent_card, (int, np.integer)):
            n_configs = int(parent_card)
        elif parent_card is not None and len(parent_card) > 0:
            n_configs = int(np.prod(parent_card))
        else:
            n_configs = int(configs.max()) + 1 if configs.size > 0 else 1
    else:
        raise ValueError(f"parent_cols must be 1D or 2D, got shape {p_arr.shape}")

    flat = configs * k + y
    hist = np.bincount(flat, weights=w, minlength=n_configs * k).astype(np.float64)
    return hist.reshape(n_configs, k)


def joint_hist(
    parent_col: np.ndarray,
    var_col: np.ndarray,
    cp: int,
    k: int,
    weights: Optional[np.ndarray] = None,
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
    p = np.asarray(parent_col, dtype=np.int64)
    v = np.asarray(var_col, dtype=np.int64)
    w = None if weights is None else np.asarray(weights, dtype=np.float64)
    flat = p * k + v
    return np.bincount(flat, weights=w, minlength=cp * k).astype(np.float64).reshape(cp, k)


def dt_ll_rows(hist: np.ndarray, alpha_k: float) -> np.ndarray:
    """MDL/BIC leaf log-likelihood for every row of a ``(cp, k)`` count histogram.

    Rows whose count sum is zero (absent parent value) return 0, matching the
    exact scorer which skips empty children.
    """
    h = np.asarray(hist, dtype=np.float64)
    present = h.sum(axis=1) > 0
    c = h + alpha_k
    totals = c.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        contrib = c * np.log(c / totals)
    contrib = np.where(c > 0, contrib, 0.0)
    ll = contrib.sum(axis=1)
    ll[~present] = 0.0
    return ll


def k2_ll_rows(hist: np.ndarray, alpha: float, alpha_k: float) -> np.ndarray:
    """K2 (Dirichlet-multinomial) leaf log-marginal for every histogram row.

    Rows whose count sum is zero return 0 (exact scorer skips empty children).
    """
    h = np.asarray(hist, dtype=np.float64)
    present = h.sum(axis=1) > 0
    n_eff = h.sum(axis=1)
    c = h + alpha_k
    row = (
        gammaln(alpha)
        - gammaln(n_eff + alpha)
        + np.sum(gammaln(c) - gammaln(alpha_k), axis=1)
    )
    row[~present] = 0.0
    return row


def ancestral_sample(
    topo_order: Sequence[int],
    parents_list: Sequence[Sequence[int]],
    cpd_tables: Sequence[np.ndarray],
    cardinality: Sequence[int],
    n_samples: int,
    rng: Optional[np.random.Generator] = None,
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
    n_vars = len(topo_order)
    population = np.zeros((n_samples, n_vars), dtype=np.int64)

    for var in topo_order:
        parents = parents_list[var]
        cpd = np.asarray(cpd_tables[var], dtype=np.float64)
        k = int(cardinality[var])

        if not parents:
            probs = _ensure_valid_probs(cpd.ravel())
            population[:, var] = rng.choice(k, size=n_samples, p=probs)
        else:
            parent_card = [int(cardinality[p]) for p in parents]
            configs = config_index(population[:, parents], parent_card)

            cpd_norm = np.clip(cpd, 0.0, None)
            row_sums = cpd_norm.sum(axis=1, keepdims=True)
            row_sums[row_sums == 0.0] = 1.0
            cpd_norm = cpd_norm / row_sums

            cdf = np.cumsum(cpd_norm, axis=1)
            cdf[:, -1] = 1.0

            u = rng.random(size=n_samples)
            sampled_cdf = cdf[configs, :]
            population[:, var] = (u[:, None] >= sampled_cdf).sum(axis=1)

    return population


def pairwise_mi(
    data: np.ndarray,
    cardinality: Sequence[int],
    weights: Optional[np.ndarray] = None,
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
    data = np.asarray(data, dtype=np.int64)
    n_samples, n_vars = data.shape
    if weights is None:
        w = np.ones(n_samples, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64) * n_samples
    wsum = float(w.sum())
    if wsum <= 0:
        return np.zeros((n_vars, n_vars), dtype=np.float64)

    marg = []
    for v in range(n_vars):
        c = np.bincount(data[:, v], weights=w, minlength=int(cardinality[v])).astype(np.float64)
        marg.append(c / wsum)

    mi = np.zeros((n_vars, n_vars), dtype=np.float64)
    for i in range(n_vars):
        ci = int(cardinality[i])
        for j in range(i + 1, n_vars):
            cj = int(cardinality[j])
            joint_idx = data[:, i] * cj + data[:, j]
            joint = np.bincount(joint_idx, weights=w, minlength=ci * cj).astype(np.float64)
            joint = (joint / wsum).reshape(ci, cj)
            outer = np.outer(marg[i], marg[j])
            mask = joint > 0
            val = float(np.sum(joint[mask] * np.log(joint[mask] / outer[mask])))
            mi[i, j] = mi[j, i] = max(val, 0.0)
    return mi


# ===========================================================================
# Pure-Python / NumPy fallbacks for R1 & R3 kernels
# ===========================================================================


def _py_dt_ll_counts(counts: np.ndarray, alpha_k: float) -> float:
    if float(counts.sum()) <= 0.0:
        return 0.0
    c = counts + alpha_k
    total = float(c.sum())
    if total <= 0.0:
        return 0.0
    nz = c > 0.0
    return float(np.sum(c[nz] * np.log(c[nz] / total)))


def _py_k2_ll_counts(counts: np.ndarray, alpha: float, alpha_k: float) -> float:
    n_eff = float(counts.sum())
    if n_eff <= 0.0:
        return 0.0
    return float(
        gammaln(alpha) - gammaln(n_eff + alpha)
        + np.sum(gammaln(counts + alpha_k) - gammaln(alpha_k))
    )


def dt_local_score(
    data_T: np.ndarray,
    cardinality: Sequence[int],
    var: int,
    parents: Sequence[int],
    weights: Optional[np.ndarray],
    alpha: float,
    max_depth: int = -1,
    max_leaves: int = -1,
) -> float:
    """Pure-Python fallback for ``dt_local_score``."""
    dt_arr = np.asarray(data_T, dtype=np.int64)
    card = np.asarray(cardinality, dtype=np.int64)
    n_total = dt_arr.shape[1]
    k = int(card[var])
    alpha_k = alpha / k
    w = np.ones(n_total, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    half_log_n = 0.5 * float(np.log(n_total)) if n_total > 0 else 0.0
    leaf_penalty = (k - 1) * half_log_n
    leaf_count = [1]

    def rec(idx: np.ndarray, avail: List[int], depth: int) -> float:
        if idx.size == 0:
            return -leaf_penalty
        cnt = np.bincount(dt_arr[var, idx], weights=w[idx], minlength=k).astype(np.float64)
        leaf_ll = _py_dt_ll_counts(cnt, alpha_k)
        leaf_score = leaf_ll - leaf_penalty
        if not avail or (max_depth >= 0 and depth >= max_depth):
            return leaf_score
        best_p = -1
        best_gain = 1e-12
        for p in avail:
            cp = int(card[p])
            if max_leaves >= 0 and leaf_count[0] + (cp - 1) > max_leaves:
                continue
            hist = joint_hist(dt_arr[p, idx], dt_arr[var, idx], cp, k, w[idx])
            ch_ll = float(dt_ll_rows(hist, alpha_k).sum())
            gain = ch_ll - leaf_ll - ((cp - 1) * (k - 1)) * half_log_n
            if gain > best_gain:
                best_gain = gain
                best_p = p
        if best_p < 0:
            return leaf_score
        cp = int(card[best_p])
        leaf_count[0] += cp - 1
        rem = [q for q in avail if q != best_p]
        pv = dt_arr[best_p, idx]
        return sum(rec(idx[pv == v], rem, depth + 1) for v in range(cp))

    return float(rec(np.arange(n_total, dtype=np.int64), [int(p) for p in parents], 0))


def dg_local_score(
    data_T: np.ndarray,
    cardinality: Sequence[int],
    var: int,
    parents: Sequence[int],
    weights: Optional[np.ndarray],
    alpha: float,
    max_depth: int = -1,
    max_leaves: int = -1,
    use_k2_split: bool = True,
) -> float:
    """Pure-Python fallback for ``dg_local_score``."""
    dt_arr = np.asarray(data_T, dtype=np.int64)
    card = np.asarray(cardinality, dtype=np.int64)
    n_total = dt_arr.shape[1]
    k = int(card[var])
    alpha_k = alpha / k
    w = np.ones(n_total, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    half_log_n = 0.5 * float(np.log(max(n_total, 1)))
    leaf_count = [1]

    def merge_first(leaves: List[np.ndarray]) -> List[np.ndarray]:
        changed = True
        while changed and len(leaves) > 1:
            changed = False
            for i in range(len(leaves)):
                if leaves[i].sum() <= 0.0:
                    continue
                si = _py_k2_ll_counts(leaves[i], alpha, alpha_k)
                for j in range(i + 1, len(leaves)):
                    if leaves[j].sum() <= 0.0:
                        continue
                    merged = leaves[i] + leaves[j]
                    gain = _py_k2_ll_counts(merged, alpha, alpha_k) - si - _py_k2_ll_counts(leaves[j], alpha, alpha_k)
                    if gain > 1e-12:
                        leaves = [leaves[l] for l in range(len(leaves)) if l not in (i, j)] + [merged]
                        changed = True
                        break
                if changed:
                    break
        return leaves

    def build(idx: np.ndarray, avail: List[int], depth: int) -> List[np.ndarray]:
        if idx.size == 0:
            return [np.zeros(k, dtype=np.float64)]
        cnt = np.bincount(dt_arr[var, idx], weights=w[idx], minlength=k).astype(np.float64)
        if not avail or (max_depth >= 0 and depth >= max_depth):
            return [cnt]
        base = _py_k2_ll_counts(cnt, alpha, alpha_k) if use_k2_split else _py_dt_ll_counts(cnt, alpha_k)
        best_p = -1
        best_gain = 1e-12
        for p in avail:
            cp = int(card[p])
            if max_leaves >= 0 and leaf_count[0] + (cp - 1) > max_leaves:
                continue
            hist = joint_hist(dt_arr[p, idx], dt_arr[var, idx], cp, k, w[idx])
            if use_k2_split:
                gain = float(k2_ll_rows(hist, alpha, alpha_k).sum()) - base
            else:
                gain = float(dt_ll_rows(hist, alpha_k).sum()) - base - ((cp - 1) * (k - 1)) * half_log_n
            if gain > best_gain:
                best_gain = gain
                best_p = p
        if best_p < 0:
            return [cnt]
        cp = int(card[best_p])
        leaf_count[0] += cp - 1
        rem = [q for q in avail if q != best_p]
        pv = dt_arr[best_p, idx]
        all_leaves: List[np.ndarray] = []
        for v in range(cp):
            all_leaves.extend(build(idx[pv == v], rem, depth + 1))
        return merge_first(all_leaves)

    leaves = build(np.arange(n_total, dtype=np.int64), [int(p) for p in parents], 0)
    return float(sum(_py_k2_ll_counts(lc, alpha, alpha_k) for lc in leaves))


def dt_best_split(
    data_T: np.ndarray,
    cardinality: Sequence[int],
    var: int,
    idx: np.ndarray,
    candidates: Sequence[int],
    weights: Optional[np.ndarray],
    alpha: float,
    n_eff_total: float,
    use_k2: bool = False,
    max_extra_leaves: int = -1,
):
    """Pure-Python fallback for ``dt_best_split``."""
    dt_arr = np.asarray(data_T, dtype=np.int64)
    card = np.asarray(cardinality, dtype=np.int64)
    idx_arr = np.asarray(idx, dtype=np.int64)
    cand_list = [int(c) for c in candidates]
    if idx_arr.size == 0 or not cand_list:
        return (-1, 0.0)
    k = int(card[var])
    alpha_k = alpha / k
    w_sub = None if weights is None else np.asarray(weights, dtype=np.float64)[idx_arr]
    cnt = np.bincount(dt_arr[var, idx_arr], weights=w_sub, minlength=k).astype(np.float64)
    base = _py_k2_ll_counts(cnt, alpha, alpha_k) if use_k2 else _py_dt_ll_counts(cnt, alpha_k)
    half_log_n = 0.5 * float(np.log(max(n_eff_total, 1.0)))
    best_pos, best_gain = -1, 1e-12
    for pos, p in enumerate(cand_list):
        cp = int(card[p])
        if max_extra_leaves >= 0 and (cp - 1) > max_extra_leaves:
            continue
        hist = joint_hist(dt_arr[p, idx_arr], dt_arr[var, idx_arr], cp, k, w_sub)
        if use_k2:
            gain = float(k2_ll_rows(hist, alpha, alpha_k).sum()) - base
        else:
            gain = float(dt_ll_rows(hist, alpha_k).sum()) - base - ((cp - 1) * (k - 1)) * half_log_n
        if gain > best_gain:
            best_gain = gain
            best_pos = pos
    return (best_pos, float(best_gain))


def merge_leaves_best_k2(leaf_counts: np.ndarray, alpha: float) -> List[List[int]]:
    """Pure-Python fallback for ``merge_leaves_best_k2``."""
    lc = np.asarray(leaf_counts, dtype=np.float64)
    k = lc.shape[1]
    alpha_k = alpha / k
    groups: List[List[int]] = [[i] for i in range(lc.shape[0])]
    counts: List[np.ndarray] = [lc[i].copy() for i in range(lc.shape[0])]
    changed = True
    while changed and len(groups) > 1:
        changed = False
        best = None
        for i in range(len(groups)):
            si = _py_k2_ll_counts(counts[i], alpha, alpha_k)
            for j in range(i + 1, len(groups)):
                merged = counts[i] + counts[j]
                gain = _py_k2_ll_counts(merged, alpha, alpha_k) - si - _py_k2_ll_counts(counts[j], alpha, alpha_k)
                if gain > 1e-12 and (best is None or gain > best[0]):
                    best = (gain, i, j, merged)
        if best is not None:
            _, i, j, merged = best
            groups[i] = groups[i] + groups[j]
            counts[i] = merged
            del groups[j]
            del counts[j]
            changed = True
    return groups


def tabular_ll_score(
    data_T: np.ndarray,
    cardinality: Sequence[int],
    var: int,
    parents: Sequence[int],
    weights: Optional[np.ndarray],
    alpha: float = 0.0,
) -> float:
    """Pure-Python fallback for ``tabular_ll_score``."""
    dt_arr = np.asarray(data_T, dtype=np.int64)
    k = int(cardinality[var])
    pa_list = [int(p) for p in parents]
    if not pa_list:
        counts = np.bincount(dt_arr[var], weights=weights, minlength=k).astype(np.float64) + alpha
        total = float(counts.sum())
        if total <= 0.0:
            return 0.0
        nz = counts > 0.0
        return float(np.sum(counts[nz] * np.log(counts[nz] / total)))
    parent_card = [int(cardinality[p]) for p in pa_list]
    hist = count_configs(dt_arr[var], dt_arr[pa_list].T, parent_card, k, weights)
    totals = hist.sum(axis=1)
    valid = (totals > 0) | (alpha > 0.0)
    if not np.any(valid):
        return 0.0
    c = hist[valid] + alpha
    rt = c.sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(np.where(c > 0, c * np.log(c / rt), 0.0).sum())


def tabular_k2_score(
    data_T: np.ndarray,
    cardinality: Sequence[int],
    var: int,
    parents: Sequence[int],
    weights: Optional[np.ndarray],
    alpha: float = 1.0,
) -> float:
    """Pure-Python fallback for ``tabular_k2_score``."""
    dt_arr = np.asarray(data_T, dtype=np.int64)
    k = int(cardinality[var])
    alpha_k = alpha / k
    pa_list = [int(p) for p in parents]
    if not pa_list:
        counts = np.bincount(dt_arr[var], weights=weights, minlength=k).astype(np.float64)
        return _py_k2_ll_counts(counts, alpha, alpha_k)
    parent_card = [int(cardinality[p]) for p in pa_list]
    hist = count_configs(dt_arr[var], dt_arr[pa_list].T, parent_card, k, weights)
    return float(k2_ll_rows(hist, alpha, alpha_k).sum())


def chi2_ci_stat(
    data_T: np.ndarray,
    x: int,
    y: int,
    cond: Sequence[int],
    cardinality: Sequence[int],
    weights: np.ndarray,
):
    """Pure-Python fallback for ``chi2_ci_stat``."""
    dt_arr = np.asarray(data_T, dtype=np.int64)
    w = np.asarray(weights, dtype=np.float64)
    cx, cy = int(cardinality[x]), int(cardinality[y])
    cond_list = [int(c) for c in cond]
    if not cond_list:
        t = np.zeros((cx, cy), dtype=np.float64)
        np.add.at(t, (dt_arr[x], dt_arr[y]), w)
        n = float(t.sum())
        if n <= 0.0:
            return (0.0, 0)
        rs = t.sum(axis=1, keepdims=True)
        cs = t.sum(axis=0, keepdims=True)
        exp = (rs @ cs) / n
        valid = exp > 0
        if not np.any(valid):
            return (0.0, 0)
        stat = float(np.sum(((t[valid] - exp[valid]) ** 2) / exp[valid]))
        return (stat, (cx - 1) * (cy - 1))

    mult = 1
    cond_idx = np.zeros(dt_arr.shape[1], dtype=np.int64)
    for var in cond_list:
        cond_idx += dt_arr[var] * mult
        mult *= int(cardinality[var])
    total_stat = 0.0
    total_dof = 0
    for cfg in range(mult):
        mask = cond_idx == cfg
        if not np.any(mask):
            continue
        t = np.zeros((cx, cy), dtype=np.float64)
        np.add.at(t, (dt_arr[x, mask], dt_arr[y, mask]), w[mask])
        n = float(t.sum())
        if n <= 0.0:
            continue
        rs = t.sum(axis=1, keepdims=True)
        cs = t.sum(axis=0, keepdims=True)
        dof = (int((rs[:, 0] > 0).sum()) - 1) * (int((cs[0, :] > 0).sum()) - 1)
        if dof <= 0:
            continue
        exp = (rs @ cs) / n
        valid = exp > 0
        if not np.any(valid):
            continue
        total_stat += float(np.sum(((t[valid] - exp[valid]) ** 2) / exp[valid]))
        total_dof += dof
    return (float(total_stat), int(total_dof))


def group_lasso_bcd(
    phi: np.ndarray,
    y: np.ndarray,
    group_starts: Sequence[int],
    group_sizes: Sequence[int],
    lam: float,
    max_iter: int = 200,
    tol: float = 1e-5,
) -> np.ndarray:
    """Pure-Python fallback for ``group_lasso_bcd``."""
    phi = np.asarray(phi, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    _, p = phi.shape
    beta = np.zeros(p, dtype=np.float64)
    residual = y.copy()
    groups = [np.arange(int(s), int(s) + int(d)) for s, d in zip(group_starts, group_sizes)]
    grams = [phi[:, g].T @ phi[:, g] for g in groups]
    invs = [np.linalg.pinv(G + 1e-8 * np.eye(G.shape[0])) for G in grams]
    for _ in range(max_iter):
        max_change = 0.0
        for gi, g in enumerate(groups):
            phg = phi[:, g]
            residual += phg @ beta[g]
            z = phg.T @ residual
            new_bg = np.zeros_like(beta[g])
            if np.linalg.norm(z) > lam:
                bg = invs[gi] @ z
                for _inner in range(25):
                    nrm = float(np.linalg.norm(bg))
                    if nrm < 1e-12:
                        break
                    Gr = grams[gi] + (lam / nrm) * np.eye(len(g))
                    bg_new = np.linalg.solve(Gr, z)
                    if float(np.linalg.norm(bg_new - bg)) < 1e-9:
                        bg = bg_new
                        break
                    bg = bg_new
                new_bg = bg
            change = float(np.linalg.norm(new_bg - beta[g]))
            if change > max_change:
                max_change = change
            beta[g] = new_bg
            residual -= phg @ beta[g]
        if max_change < tol:
            break
    return beta
