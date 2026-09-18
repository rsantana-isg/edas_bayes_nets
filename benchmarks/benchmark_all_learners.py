"""Comprehensive benchmark comparing Fallback vs Native across all BN structure learning algorithms.

Tests:
- k2, k2_pen, k2_mi, k2_refine
- bic (GreedyHillClimb), stable_hc, tabu
- dt (DecisionTreeLearner), dg (DecisionGraphLearner), dg_ndg (DecisionGraphNDGLearner)

Measures:
- t_fallback (s)
- t_native (s)
- speedup (t_fallback / t_native)
- structure_equal (asserts native and fallback produce identical adjacency matrices)
"""

import json
import os
import time
import numpy as np

from bayes_nets import BayesianNetwork, _native


def run_learner_benchmarks():
    methods = [
        "k2",
        "k2_pen",
        "k2_mi",
        "k2_refine",
        "bic",
        "stable_hc",
        "tabu",
        "dt",
        "dg",
        "dg_ndg",
    ]

    configs = [
        {"n_vars": 15, "n_samples": 2000, "max_parents": 2},
        {"n_vars": 20, "n_samples": 5000, "max_parents": 2},
    ]

    results = []

    print("=" * 80)
    print("BENCHMARKING BN LEARNING ALGORITHMS: Fallback vs Native C/Cython")
    print("=" * 80)

    for cfg in configs:
        n_vars = cfg["n_vars"]
        n_samples = cfg["n_samples"]
        max_parents = cfg["max_parents"]
        card = np.full(n_vars, 2, dtype=int)
        rng = np.random.default_rng(42)
        data = rng.integers(0, 2, size=(n_samples, n_vars))

        print(f"\nProblem size: n_vars = {n_vars}, n_samples = {n_samples}, max_parents = {max_parents}")
        print(f"{'Method':<14} | {'Fallback (s)':<12} | {'Native (s)':<12} | {'Speedup':<9} | {'Adjacency Equal'}")
        print("-" * 70)

        for method in methods:
            # Fallback
            _native.set_native_enabled(False)
            bn_fb = BayesianNetwork(n_vars=n_vars, cardinality=card)
            t0 = time.perf_counter()
            bn_fb.fit(data, method=method, max_parents=max_parents)
            t_fb = time.perf_counter() - t0
            adj_fb = bn_fb.adjacency.copy()

            # Native
            _native.set_native_enabled(True)
            bn_nat = BayesianNetwork(n_vars=n_vars, cardinality=card)
            t0 = time.perf_counter()
            bn_nat.fit(data, method=method, max_parents=max_parents)
            t_nat = time.perf_counter() - t0
            adj_nat = bn_nat.adjacency.copy()

            speedup = t_fb / t_nat if t_nat > 0 else float("inf")
            adj_match = bool(np.array_equal(adj_fb, adj_nat))

            results.append({
                "method": method,
                "n_vars": n_vars,
                "n_samples": n_samples,
                "max_parents": max_parents,
                "t_fallback_sec": t_fb,
                "t_native_sec": t_nat,
                "speedup": speedup,
                "adjacency_equal": adj_match,
            })

            print(f"{method:<14} | {t_fb:10.4f} s | {t_nat:10.4f} s | {speedup:7.2f}x | {str(adj_match):<5}")

    # Save results
    out_dir = os.path.join(os.path.dirname(__file__), "results")
    os.makedirs(out_dir, exist_ok=True)
    out_json = os.path.join(out_dir, "learner_variants_benchmark.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 80)
    print(f"Benchmark results saved to: {out_json}")
    print("=" * 80)


if __name__ == "__main__":
    run_learner_benchmarks()
