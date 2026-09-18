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
