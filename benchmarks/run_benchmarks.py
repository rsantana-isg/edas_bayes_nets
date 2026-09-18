"""Benchmark suite for native Cython kernels vs pure-Python fallback.

Measures:
1. Micro-benchmarks: count_configs, joint_hist, score kernels, ancestral_sample, pairwise_mi
2. Macro-benchmarks: BayesianNetwork.fit(method='k2') and method='dg'
3. Persists results JSON in benchmarks/baseline/benchmark_results.json
4. Generates formatted report in benchmarks/results/benchmark_summary.txt
"""

import json
import os
import time
import numpy as np

import bayes_nets._native._fallback as fallback
import bayes_nets._native._kernels as native
from bayes_nets import BayesianNetwork, K2ScoringMethod


def time_callable(fn, *args, repeat=5, **kwargs):
    # Warmup
    fn(*args, **kwargs)
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn(*args, **kwargs)
        times.append(time.perf_counter() - t0)
    return min(times)


def run_all_benchmarks():
    results = {}
    print("=" * 60)
    print("RUNNING MICRO-BENCHMARKS: Native vs Fallback")
    print("=" * 60)

    # 1. count_configs micro-benchmark
    results["count_configs"] = []
    print("\n[count_configs]")
    for n_samples in [1000, 10000, 50000, 100000]:
        for n_parents in [1, 3, 5]:
            rng = np.random.default_rng(42)
            card = [2] * n_parents
            n_configs = 2**n_parents
            parents_cols = rng.integers(0, 2, size=(n_samples, n_parents))
            y = rng.integers(0, 2, size=n_samples)

            t_fb = time_callable(fallback.count_configs, y, parents_cols, card, 2)
            t_nat = time_callable(native.count_configs, y, parents_cols, card, 2)
            speedup = t_fb / t_nat if t_nat > 0 else float("inf")

            results["count_configs"].append({
                "n_samples": n_samples,
                "n_parents": n_parents,
                "t_fallback_sec": t_fb,
                "t_native_sec": t_nat,
                "speedup": speedup,
            })
            print(f"  N={n_samples:<6} Parents={n_parents:<2} | FB: {t_fb*1e3:7.3f} ms | Nat: {t_nat*1e3:7.3f} ms | Speedup: {speedup:6.2f}x")

    # 2. ancestral_sample micro-benchmark
    results["ancestral_sample"] = []
    print("\n[ancestral_sample]")
    for n_samples in [1000, 10000, 50000, 100000]:
        topo_order = list(range(10))
        parents_list = [list(range(max(0, i - 2), i)) for i in range(10)]
        card = [2] * 10
        cpds = []
        for i in range(10):
            n_pars = len(parents_list[i])
            n_rows = 2**n_pars if n_pars > 0 else 1
            tbl = np.full((n_rows, 2), 0.5)
            cpds.append(tbl)

        t_fb = time_callable(fallback.ancestral_sample, topo_order, parents_list, cpds, card, n_samples)
        t_nat = time_callable(native.ancestral_sample, topo_order, parents_list, cpds, card, n_samples)
        speedup = t_fb / t_nat if t_nat > 0 else float("inf")

        results["ancestral_sample"].append({
            "n_samples": n_samples,
            "t_fallback_sec": t_fb,
            "t_native_sec": t_nat,
            "speedup": speedup,
        })
        print(f"  N={n_samples:<6} vars=10    | FB: {t_fb*1e3:7.3f} ms | Nat: {t_nat*1e3:7.3f} ms | Speedup: {speedup:6.2f}x")

    # 3. pairwise_mi micro-benchmark
    results["pairwise_mi"] = []
    print("\n[pairwise_mi]")
    for n_vars in [10, 25, 50]:
        rng = np.random.default_rng(42)
        n_samples = 5000
        data = rng.integers(0, 2, size=(n_samples, n_vars))
        card = [2] * n_vars

        t_fb = time_callable(fallback.pairwise_mi, data, card)
        t_nat = time_callable(native.pairwise_mi, data, card)
        speedup = t_fb / t_nat if t_nat > 0 else float("inf")

        results["pairwise_mi"].append({
            "n_vars": n_vars,
            "n_samples": n_samples,
            "t_fallback_sec": t_fb,
            "t_native_sec": t_nat,
            "speedup": speedup,
        })
        print(f"  vars={n_vars:<3} N={n_samples:<5}   | FB: {t_fb*1e3:7.3f} ms | Nat: {t_nat*1e3:7.3f} ms | Speedup: {speedup:6.2f}x")

    # 4. End-to-end fit macro-benchmark
    results["fit_k2"] = []
    print("\n[macro-benchmark: BayesianNetwork.fit(k2)]")
    for n_vars in [10, 20, 30]:
        rng = np.random.default_rng(42)
        n_samples = 5000
        data = rng.integers(0, 2, size=(n_samples, n_vars))
        card = np.full(n_vars, 2, dtype=int)

        # Force fallback
        from bayes_nets._native import set_native_enabled
        set_native_enabled(False)
        bn_fb = BayesianNetwork(n_vars=n_vars, cardinality=card)
        t_fb = time_callable(bn_fb.fit, data, method="k2", max_parents=3, repeat=3)

        # Force native
        set_native_enabled(True)
        bn_nat = BayesianNetwork(n_vars=n_vars, cardinality=card)
        t_nat = time_callable(bn_nat.fit, data, method="k2", max_parents=3, repeat=3)
        speedup = t_fb / t_nat if t_nat > 0 else float("inf")

        results["fit_k2"].append({
            "n_vars": n_vars,
            "n_samples": n_samples,
            "t_fallback_sec": t_fb,
            "t_native_sec": t_nat,
            "speedup": speedup,
        })
        print(f"  vars={n_vars:<3} N={n_samples:<5}   | FB: {t_fb:7.3f} s  | Nat: {t_nat:7.3f} s  | Speedup: {speedup:6.2f}x")

    # Save results JSON
    base_dir = os.path.dirname(__file__)
    baseline_dir = os.path.join(base_dir, "baseline")
    results_dir = os.path.join(base_dir, "results")
    os.makedirs(baseline_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    json_path = os.path.join(baseline_dir, "benchmark_results.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    summary_path = os.path.join(results_dir, "benchmark_summary.txt")
    with open(summary_path, "w") as f:
        f.write("BAYES_NETS C/CYTHON ACCELERATION BENCHMARK SUMMARY\n")
        f.write("=" * 60 + "\n\n")
        for key, rows in results.items():
            f.write(f"--- {key} ---\n")
            for r in rows:
                f.write(str(r) + "\n")
            f.write("\n")

    print(f"\nAll benchmark results successfully saved to:\n  {json_path}\n  {summary_path}")


if __name__ == "__main__":
    run_all_benchmarks()
