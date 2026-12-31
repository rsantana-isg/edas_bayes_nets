"""Suite B: Performance and Scaling Gate Tests for C/Cython acceleration.

Checks that native kernels demonstrate meaningful speedups over the fallback
and do not regress on scaling.
"""

import time
import numpy as np
import pytest

from bayes_nets import _native
import bayes_nets._native._fallback as fallback
native = pytest.importorskip(
    "bayes_nets._native._kernels",
    reason="compiled kernels not available (pure-Python install)",
)


pytestmark = pytest.mark.skipif(not _native.HAVE_NATIVE, reason="Native kernels not compiled")


def _bench(fn, *args, repeat=3, **kwargs):
    # Warmup
    fn(*args, **kwargs)
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn(*args, **kwargs)
        times.append(time.perf_counter() - t0)
    return min(times)


class TestNativePerformanceGate:
    def test_count_configs_speedup(self):
        rng = np.random.default_rng(123)
        n_samples = 30000
        n_parents = 5
        card = [2] * n_parents
        parents_cols = rng.integers(0, 2, size=(n_samples, n_parents))
        y = rng.integers(0, 2, size=n_samples)

        def run_fb():
            for _ in range(20):
                fallback.count_configs(y, parents_cols, card, 2)

        def run_nat():
            for _ in range(20):
                native.count_configs(y, parents_cols, card, 2)

        t_fb = _bench(run_fb, repeat=3)
        t_nat = _bench(run_nat, repeat=3)

        speedup = t_fb / t_nat
        assert speedup >= 1.2, f"Expected speedup >= 1.2x, got {speedup:.2f}x (fb={t_fb:.4f}s, nat={t_nat:.4f}s)"

    def test_ancestral_sample_speedup(self):
        n_samples = 30000
        n_vars = 8
        topo_order = list(range(n_vars))
        parents_list = [list(range(max(0, i - 2), i)) for i in range(n_vars)]
        card = [2] * n_vars
        cpds = [np.full((2 ** len(parents_list[i]), 2), 0.5) for i in range(n_vars)]

        t_fb = _bench(fallback.ancestral_sample, topo_order, parents_list, cpds, card, n_samples)
        t_nat = _bench(native.ancestral_sample, topo_order, parents_list, cpds, card, n_samples)

        speedup = t_fb / t_nat
        assert speedup >= 1.3, f"Expected speedup >= 1.3x, got {speedup:.2f}x (fb={t_fb:.4f}s, nat={t_nat:.4f}s)"

    def test_no_severe_small_input_slowdown(self):
        rng = np.random.default_rng(123)
        n_samples = 50
        n_parents = 2
        card = [2, 2]
        parents_cols = rng.integers(0, 2, size=(n_samples, n_parents))
        y = rng.integers(0, 2, size=n_samples)

        t_fb = _bench(fallback.count_configs, y, parents_cols, card, 2, repeat=10)
        t_nat = _bench(native.count_configs, y, parents_cols, card, 2, repeat=10)

        # Native should not be much slower than fallback even on tiny inputs (ratio <= 2.0)
        ratio = t_nat / t_fb if t_fb > 0 else 1.0
        assert ratio <= 2.0, f"Native is too slow on small inputs: {ratio:.2f}x slower"
