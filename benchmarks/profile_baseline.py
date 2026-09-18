"""Profiling harness for bayes_nets baseline.

Profiles:
1. BayesianNetwork.fit(method=...) for k2, dg
2. ScoringMethod.local_score in a tight loop
3. BayesianNetwork.sample for large n_samples

Saves cProfile pstats dumps and text summaries under benchmarks/profiles/.
"""

import cProfile
import io
import os
import pstats
import numpy as np

from bayes_nets import BayesianNetwork, DecisionTreeMDLScorer, K2ScoringMethod


def run_profiling():
    out_dir = os.path.join(os.path.dirname(__file__), "profiles")
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(42)

    print("Profiling: 1. ScoringMethod.local_score in a tight loop...")
    n_samples = 10000
    n_vars = 15
    card = np.full(n_vars, 2, dtype=int)
    data = rng.integers(0, 2, size=(n_samples, n_vars))
    scorer = K2ScoringMethod(alpha=1.0)

    pr = cProfile.Profile()
    pr.enable()
    for _ in range(50):
        for var in range(1, 10):
            scorer.local_score(var, list(range(max(0, var - 3), var)), data, card)
    pr.disable()

    prof_path = os.path.join(out_dir, "local_score_loop.prof")
    pr.dump_stats(prof_path)
    s = io.StringIO()
    ps = pstats.Stats(pr, stream=s).sort_stats("cumulative")
    ps.print_stats(30)
    with open(os.path.join(out_dir, "local_score_loop.txt"), "w") as f:
        f.write(s.getvalue())

    print("Profiling: 2. BayesianNetwork.fit with k2...")
    bn = BayesianNetwork(n_vars=12, cardinality=np.full(12, 2, dtype=int))
    data_fit = rng.integers(0, 2, size=(5000, 12))
    pr = cProfile.Profile()
    pr.enable()
    bn.fit(data_fit, method="k2", max_parents=3)
    pr.disable()

    prof_path = os.path.join(out_dir, "fit_k2.prof")
    pr.dump_stats(prof_path)
    s = io.StringIO()
    ps = pstats.Stats(pr, stream=s).sort_stats("cumulative")
    ps.print_stats(30)
    with open(os.path.join(out_dir, "fit_k2.txt"), "w") as f:
        f.write(s.getvalue())

    print("Profiling: 3. BayesianNetwork.fit with dg...")
    pr = cProfile.Profile()
    pr.enable()
    bn.fit(data_fit, method="dg", max_parents=3)
    pr.disable()

    prof_path = os.path.join(out_dir, "fit_dg.prof")
    pr.dump_stats(prof_path)
    s = io.StringIO()
    ps = pstats.Stats(pr, stream=s).sort_stats("cumulative")
    ps.print_stats(30)
    with open(os.path.join(out_dir, "fit_dg.txt"), "w") as f:
        f.write(s.getvalue())

    print("Profiling: 4. BayesianNetwork.sample...")
    pr = cProfile.Profile()
    pr.enable()
    bn.sample(n_samples=50000, rng=rng)
    pr.disable()

    prof_path = os.path.join(out_dir, "sample_ancestral.prof")
    pr.dump_stats(prof_path)
    s = io.StringIO()
    ps = pstats.Stats(pr, stream=s).sort_stats("cumulative")
    ps.print_stats(30)
    with open(os.path.join(out_dir, "sample_ancestral.txt"), "w") as f:
        f.write(s.getvalue())

    print(f"Done! Profiles saved to {out_dir}")


if __name__ == "__main__":
    run_profiling()
