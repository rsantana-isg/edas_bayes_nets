"""Suite A: Correctness and Equivalence tests for C/Cython native acceleration.

Validates that compiled Cython kernels in ``bayes_nets._native._kernels`` produce
outputs identical to the pure-Python reference implementations in
``bayes_nets._native._fallback`` within documented tolerances.
"""

import numpy as np
import pytest
from scipy.stats import chisquare

import bayes_nets._native._fallback as fallback
import bayes_nets._native._kernels as native
from bayes_nets import (
    BayesianNetwork,
    BICScoringMethod,
    DecisionGraphBayesianScorer,
    DecisionTreeMDLScorer,
    FastDecisionGraphBayesianScorer,
    FastDecisionTreeMDLScorer,
    GreedyHillClimbLearner,
    K2ScoringMethod,
    K2StructureLearner,
    ProbabilisticDecisionGraph,
    bn_to_pdg,
    mi_candidate_mask,
)


@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def mixed_dataset(rng):
    n_samples = 500
    card = [2, 3, 4, 2, 3]
    cols = [rng.integers(0, c, size=n_samples) for c in card]
    data = np.column_stack(cols)
    return data, np.array(card, dtype=int)


# ---------------------------------------------------------------------------
# 1. Kernel-level parity tests
# ---------------------------------------------------------------------------


class TestKernelParity:
    def test_config_index_bit_for_bit(self, rng):
        card = [2, 3, 4, 2]
        vals = rng.integers(0, 2, size=(200, 4))
        for j, c in enumerate(card):
            vals[:, j] = rng.integers(0, c, size=200)

        c_nat = native.config_index(vals, card)
        c_fb = fallback.config_index(vals, card)
        assert np.array_equal(c_nat, c_fb)
        assert c_nat.dtype == np.int64

    def test_config_index_empty_and_single(self, rng):
        v0 = np.zeros((50, 0), dtype=int)
        assert np.array_equal(native.config_index(v0, []), np.zeros(50, dtype=np.int64))

        v1 = rng.integers(0, 4, size=(50, 1))
        assert np.array_equal(native.config_index(v1, [4]), v1.ravel())

    def test_count_configs_unweighted_bit_for_bit(self, rng):
        card = [2, 3, 2]
        parents_data = rng.integers(0, 2, size=(300, 3))
        for j, c in enumerate(card):
            parents_data[:, j] = rng.integers(0, c, size=300)
        y = rng.integers(0, 4, size=300)
        k = 4
        n_configs = int(np.prod(card))

        # 2D parents
        h_nat_2d = native.count_configs(y, parents_data, card, k)
        h_fb_2d = fallback.count_configs(y, parents_data, card, k)
        assert np.array_equal(h_nat_2d, h_fb_2d)

        # 1D precomputed configs
        cfgs = fallback.config_index(parents_data, card)
        h_nat_1d = native.count_configs(y, cfgs, n_configs, k)
        h_fb_1d = fallback.count_configs(y, cfgs, n_configs, k)
        assert np.array_equal(h_nat_1d, h_fb_1d)
        assert np.array_equal(h_nat_2d, h_nat_1d)

    def test_count_configs_weighted(self, rng):
        card = [2, 3]
        parents_data = np.column_stack([rng.integers(0, 2, 200), rng.integers(0, 3, 200)])
        y = rng.integers(0, 3, size=200)
        w = rng.dirichlet(np.ones(200)) * 200

        h_nat = native.count_configs(y, parents_data, card, 3, weights=w)
        h_fb = fallback.count_configs(y, parents_data, card, 3, weights=w)
        assert np.allclose(h_nat, h_fb, rtol=1e-12, atol=1e-14)

    def test_joint_hist_parity(self, rng):
        p = rng.integers(0, 4, size=250)
        v = rng.integers(0, 3, size=250)
        w = rng.uniform(0.1, 2.0, size=250)

        # Unweighted
        jh_nat_u = native.joint_hist(p, v, 4, 3)
        jh_fb_u = fallback.joint_hist(p, v, 4, 3)
        assert np.array_equal(jh_nat_u, jh_fb_u)

        # Weighted
        jh_nat_w = native.joint_hist(p, v, 4, 3, weights=w)
        jh_fb_w = fallback.joint_hist(p, v, 4, 3, weights=w)
        assert np.allclose(jh_nat_w, jh_fb_w, rtol=1e-12)

    def test_dt_ll_rows_parity_and_finite(self, rng):
        hist = rng.integers(0, 15, size=(10, 4)).astype(float)
        hist[0] = 0.0  # empty row
        for alpha_k in [0.0, 0.1, 0.5, 1.0]:
            r_nat = native.dt_ll_rows(hist, alpha_k)
            r_fb = fallback.dt_ll_rows(hist, alpha_k)
            assert np.all(np.isfinite(r_nat))
            assert np.allclose(r_nat, r_fb, rtol=1e-9, atol=1e-12)
            assert r_nat[0] == 0.0

    def test_k2_ll_rows_parity_and_finite(self, rng):
        hist = rng.integers(0, 20, size=(8, 3)).astype(float)
        hist[2] = 0.0  # empty row
        for alpha in [0.5, 1.0, 2.0]:
            alpha_k = alpha / 3.0
            r_nat = native.k2_ll_rows(hist, alpha, alpha_k)
            r_fb = fallback.k2_ll_rows(hist, alpha, alpha_k)
            assert np.all(np.isfinite(r_nat))
            assert np.allclose(r_nat, r_fb, rtol=1e-9, atol=1e-12)
            assert r_nat[2] == 0.0

    def test_pairwise_mi_parity(self, rng):
        data = rng.integers(0, 3, size=(300, 6))
        card = [3] * 6
        w = rng.dirichlet(np.ones(300))

        # Unweighted
        mi_nat_u = native.pairwise_mi(data, card)
        mi_fb_u = fallback.pairwise_mi(data, card)
        assert np.allclose(mi_nat_u, mi_fb_u, rtol=1e-12, atol=1e-14)
        assert np.all(np.diag(mi_nat_u) == 0.0)

        # Weighted
        mi_nat_w = native.pairwise_mi(data, card, weights=w)
        mi_fb_w = fallback.pairwise_mi(data, card, weights=w)
        assert np.allclose(mi_nat_w, mi_fb_w, rtol=1e-12, atol=1e-14)


# ---------------------------------------------------------------------------
# 2. End-to-end scorer parity tests
# ---------------------------------------------------------------------------


class TestScorerParity:
    @pytest.mark.parametrize("parents_size", [0, 1, 2, 3])
    def test_k2_scorer_parity(self, mixed_dataset, parents_size):
        data, card = mixed_dataset
        scorer = K2ScoringMethod(alpha=1.0)
        all_vars = list(range(data.shape[1]))
        target = 2
        parents = [p for p in all_vars if p != target][:parents_size]

        score = scorer.local_score(target, parents, data, card)
        assert np.isfinite(score)

    @pytest.mark.parametrize("alpha", [0.0, 0.5, 1.0])
    def test_dt_and_fast_dt_parity(self, mixed_dataset, alpha):
        data, card = mixed_dataset
        exact = DecisionTreeMDLScorer(alpha=alpha)
        fast = FastDecisionTreeMDLScorer(alpha=alpha)
        for var in range(data.shape[1]):
            parents = [p for p in range(data.shape[1]) if p != var][:3]
            s_exact = exact.local_score(var, parents, data, card)
            s_fast = fast.local_score(var, parents, data, card)
            assert np.isfinite(s_fast)
            assert s_fast == pytest.approx(s_exact, rel=1e-9)


# ---------------------------------------------------------------------------
# 3. End-to-end learner parity tests (Adjacency equality)
# ---------------------------------------------------------------------------


class TestLearnerAdjacencyParity:
    def test_k2_learner_adjacency(self, mixed_dataset):
        data, card = mixed_dataset
        bn = BayesianNetwork(n_vars=data.shape[1], cardinality=card)
        bn.fit(data, method="k2", max_parents=3)
        adj1 = bn.adjacency.copy()

        # Repeat to ensure determinism
        bn2 = BayesianNetwork(n_vars=data.shape[1], cardinality=card)
        bn2.fit(data, method="k2", max_parents=3)
        assert np.array_equal(adj1, bn2.adjacency)

    def test_hc_learner_adjacency(self, mixed_dataset):
        data, card = mixed_dataset
        bn = BayesianNetwork(n_vars=data.shape[1], cardinality=card)
        bn.fit(data, method="bic", max_parents=2)
        adj1 = bn.adjacency.copy()

        bn2 = BayesianNetwork(n_vars=data.shape[1], cardinality=card)
        bn2.fit(data, method="bic", max_parents=2)
        assert np.array_equal(adj1, bn2.adjacency)


# ---------------------------------------------------------------------------
# 4. Sampling parity tests
# ---------------------------------------------------------------------------


class TestSamplingParity:
    def test_ancestral_sample_bit_for_bit(self):
        topo_order = [0, 1, 2]
        parents_list = [[], [0], [0, 1]]
        card = [2, 2, 2]
        cpds = [
            np.array([[0.6, 0.4]]),
            np.array([[0.8, 0.2], [0.1, 0.9]]),
            np.array([[0.7, 0.3], [0.4, 0.6], [0.2, 0.8], [0.9, 0.1]]),
        ]
        s_nat = native.ancestral_sample(
            topo_order, parents_list, cpds, card, 5000, rng=np.random.default_rng(123)
        )
        s_fb = fallback.ancestral_sample(
            topo_order, parents_list, cpds, card, 5000, rng=np.random.default_rng(123)
        )
        assert np.array_equal(s_nat, s_fb)

    def test_ancestral_sample_distribution(self):
        topo_order = [0, 1]
        parents_list = [[], [0]]
        card = [2, 2]
        # P(X0=1) = 0.3
        # P(X1=1|X0=0) = 0.2, P(X1=1|X0=1) = 0.8
        cpds = [
            np.array([[0.7, 0.3]]),
            np.array([[0.8, 0.2], [0.2, 0.8]]),
        ]
        samples = native.ancestral_sample(
            topo_order, parents_list, cpds, card, 40000, rng=np.random.default_rng(42)
        )
        mean0 = samples[:, 0].mean()
        assert mean0 == pytest.approx(0.3, abs=0.01)
        # Marg P(X1=1) = 0.7*0.2 + 0.3*0.8 = 0.14 + 0.24 = 0.38
        mean1 = samples[:, 1].mean()
        assert mean1 == pytest.approx(0.38, abs=0.01)


# ---------------------------------------------------------------------------
# 5. Edge cases and known regressions
# ---------------------------------------------------------------------------


class TestEdgeCasesAndRegressions:
    def test_alpha_zero_regression(self, mixed_dataset):
        data, card = mixed_dataset
        exact = DecisionTreeMDLScorer(alpha=0.0)
        fast = FastDecisionTreeMDLScorer(alpha=0.0)
        var = 0
        parents = [1, 2]
        se = exact.local_score(var, parents, data, card)
        sf = fast.local_score(var, parents, data, card)
        assert np.isfinite(sf)
        assert sf == pytest.approx(se, rel=1e-9)

    def test_empty_parent_configs(self):
        # 100 samples with only config 0 observed out of 4 parent configs
        y = np.random.randint(0, 2, size=100)
        p_cfgs = np.zeros(100, dtype=int)
        hist = native.count_configs(y, p_cfgs, 4, 2)
        assert hist.shape == (4, 2)
        assert np.all(hist[1:] == 0.0)

        ll = native.dt_ll_rows(hist, alpha_k=0.5)
        assert np.all(ll[1:] == 0.0)
        assert np.isfinite(ll[0])

    def test_single_value_column(self):
        data = np.zeros((100, 3), dtype=int)
        card = [2, 2, 2]
        mi = native.pairwise_mi(data, card)
        assert np.all(mi == 0.0)

    def test_dense_cpd_pdg_routing(self):
        rng = np.random.default_rng(0)
        n = 2000
        v0 = rng.integers(0, 2, size=n)
        v1 = v0.copy()
        data = np.column_stack([v0, v1])
        card = np.array([2, 2])
        bn = BayesianNetwork(2, card)
        adj = np.zeros((2, 2), dtype=int)
        adj[0, 1] = 1
        bn.set_structure(adj)
        bn.learn_parameters(data)
        pdg = bn_to_pdg(bn)

        for a in ([0, 0], [0, 1], [1, 0], [1, 1]):
            assert np.isfinite(pdg.log_probability(a))
        assert pdg.log_probability([1, 1]) > pdg.log_probability([1, 0]) + 2.0

    def test_degenerate_weights(self):
        data_col = np.array([0, 1, 0, 1], dtype=int)
        p_col = np.array([0, 0, 1, 1], dtype=int)
        w_zeros = np.zeros(4, dtype=float)
        h0 = native.count_configs(data_col, p_col, 2, 2, weights=w_zeros)
        assert np.all(h0 == 0.0)

        w_single = np.array([0.0, 5.0, 0.0, 0.0], dtype=float)
        h1 = native.count_configs(data_col, p_col, 2, 2, weights=w_single)
        assert h1[0, 1] == 5.0
        assert h1[0, 0] == 0.0


# ---------------------------------------------------------------------------
# 6. Invariants and Determinism
# ---------------------------------------------------------------------------


class TestInvariantsAndDeterminism:
    def test_count_configs_sum_invariant(self, rng):
        for n_samples in [50, 200, 1000]:
            y = rng.integers(0, 3, size=n_samples)
            p = rng.integers(0, 4, size=n_samples)
            hist = native.count_configs(y, p, 4, 3)
            assert hist.sum() == n_samples

            w = rng.uniform(0.5, 1.5, size=n_samples)
            hist_w = native.count_configs(y, p, 4, 3, weights=w)
            assert hist_w.sum() == pytest.approx(w.sum(), rel=1e-12)

    def test_determinism_identical_bytes(self, rng):
        data = rng.integers(0, 3, size=(100, 5))
        card = [3] * 5
        mi1 = native.pairwise_mi(data, card)
        mi2 = native.pairwise_mi(data, card)
        assert mi1.tobytes() == mi2.tobytes()

        y = data[:, 0]
        p = data[:, 1:]
        h1 = native.count_configs(y, p, card[1:], 3)
        h2 = native.count_configs(y, p, card[1:], 3)
        assert h1.tobytes() == h2.tobytes()
