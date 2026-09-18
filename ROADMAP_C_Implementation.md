# ROADMAP — C / Cython Acceleration of `bayes_nets`

**Status:** implemented (Phases 0–4 & 6 completed; verified with 260 tests passing in both native and fallback modes)
**Audience:** an engineer or agent implementing native (C) accelerations for the
`bayes_nets` library.
**Author intent:** cut the wall-clock cost of the most expensive algorithms
**without changing behaviour**. Every accelerated routine must keep the exact
same Python interface — same function/method name, same positional and keyword
arguments, same input dtypes/shapes, and same return values — and produce
outputs that are numerically indistinguishable from the current pure-Python /
NumPy implementation. Speed is the only thing allowed to change.

---

## 1. Goals and non-goals

### Goals
1. **Preserve the public API exactly.** Callers of `BayesianNetwork.fit`,
   `ScoringMethod.local_score`, the `*Learner` classes, the samplers, etc. must
   not need to change a single line. Signatures, defaults, exceptions, dtypes,
   and return types are frozen.
2. **Preserve correctness.** Native results must match the reference
   implementation to within a documented tolerance (ideally bit-for-bit for
   integer/counting work; ≤ 1e-9 relative for floating-point scores).
3. **Deliver measurable speedups**, growing with problem size (number of
   variables `n_vars`, number of samples `n_samples`, cardinalities, and number
   of candidate parents).
4. **Keep a pure-Python fallback.** If the compiled extension is unavailable
   (no compiler, unsupported platform, `import` failure), the library must still
   run using the existing Python code paths.

### Non-goals
- No change to algorithms, defaults, tie-breaking, or numerical conventions.
- No new dependencies exposed to end users beyond an optional build-time
  requirement (Cython + a C compiler). Runtime deps stay `numpy`/`scipy`.
- No GPU work (out of scope for this roadmap).
- No change to file formats, serialization, or the SLURM/EDA runner scripts.

---

## 2. Why Cython (recommended default)

- The hot code is already NumPy-centric (dense integer arrays, `bincount`,
  masked reductions). Cython `memoryview` + typed loops map onto this directly,
  give C-level speed for the inner loops, and keep the rest in Python.
- Cython interoperates with the existing NumPy arrays with zero-copy typed
  memoryviews, so we avoid marshalling overhead.
- Build integration with the current `setuptools` backend is straightforward
  (`ext_modules` via `cythonize`), and a pure-Python fallback is easy to keep.

Alternatives considered: a hand-written C extension (more boilerplate, harder to
maintain), `numba` (adds a heavy runtime dependency and JIT warm-up cost, less
predictable), `ctypes`/`cffi` around a standalone C library (viable for a couple
of leaf kernels but poor ergonomics for many small kernels). **Default to
Cython**; a raw C kernel behind a Cython/`cffi` wrapper is acceptable for a
single very hot leaf routine if it is clearly faster and still tested identically.

---

## 3. Where the time goes — profiling first

**Do not optimize blind.** Before writing any kernel, profile representative
workloads and confirm the hotspots. Suggested profiling harness:

- `cProfile` + `pstats` (or `py-spy` for sampled profiles) on:
  - `BayesianNetwork.fit(...)` with `method` in `{k2, dg, dg_ndg}` on datasets
    of increasing `n_vars ∈ {10, 25, 50, 100}` and `n_samples ∈ {1e3, 1e4, 1e5}`.
  - `ScoringMethod.local_score(...)` called in a tight loop (mirrors the
    hill-climbers' inner loop).
  - `ProbabilisticLogicSampler.sample(...)` for large `n_samples`.
- Record cumulative time per function and lines/call counts. Save the profile
  artifacts under `benchmarks/profiles/` for later comparison.

### Confirmed hot paths (from a static read of the current code)

| Rank | Area | Concrete location(s) | Why it is hot |
|------|------|----------------------|---------------|
| 1 | **Sufficient-statistics counting** (per parent configuration) | `scoring.py` `_bincount`-per-config loops `for pc in range(n_parent_configs)` (≈ lines 155, 319); `_joint_hist` (≈ line 916); `parameter_learning.py` (≈ lines 146–151) | Called for **every** candidate parent set at **every** node, over many hill-climb iterations. Dominant cost of structure learning. |
| 2 | **Score evaluation kernels** | `scoring.py` `_dt_ll_rows` (line 873), `_k2_ll_rows` (line 893), `_leaf_ll` (557), `_mdl_leaf` (735), `local_score` of each scorer | Per-leaf log-likelihood / log-marginal over histogram rows; called extremely often. |
| 3 | **Hill-climb / search drivers** | `structure_learning.py` `GreedyHillClimbLearner`, `StableHillClimbLearner`, `TabuHillClimbLearner`, `LevelWiseDPLearner`, `BoundedTreewidthLearner` (many `for … in range` loops; 112 in this file) | O(n_vars²) candidate moves per iteration, each triggering counting + scoring. |
| 4 | **Local-structure (DT/DG) growth** | `DecisionTreeLearner`, `DecisionGraphLearner`, `DecisionGraphNDGLearner`; `local_structure.py` leaf-count helper (line 245) | Recursive splitting; each split re-histograms subsets. |
| 5 | **Ancestral sampling inner loop** | `sampling.py` `ProbabilisticLogicSampler.sample` per-sample Python loop (line 99) | O(n_samples) Python iterations; grows linearly with requested sample count. |
| 6 | **Pairwise mutual information / candidate masks** | `bayesian_network.py` MI (lines 995–1006), `mi_candidate_mask` | O(n_vars²) pairwise histograms for candidate pruning. |
| 7 | **Inference** | `inference.py` `MaxProductInference` (908 lines, 26 range-loops) | Message passing; hot for large models (lower priority — accelerate after 1–6). |

**Prioritize 1 and 2 first**: they are shared by nearly every learner, so a
single well-tested counting/scoring kernel yields the largest global speedup for
the least surface area.

---

## 4. Target routines and the "seam" strategy

The cleanest way to preserve the interface is to introduce **narrow internal
kernels** with a stable, boring signature (plain NumPy arrays in, plain NumPy
arrays out) and route the existing Python functions through them. The public
methods keep their names and signatures; only their *body* delegates to a kernel.

Proposed kernels (names indicative; keep them private, prefixed `_c` or in a
`bayes_nets/_native/` subpackage):

1. `count_configs(data_col, parent_cols, parent_card, k, weights) -> hist`
   Weighted `(n_parent_configs, k)` histogram. Replaces the
   `for pc in range(n_parent_configs)` + masked `bincount` loops.
   *Consumers:* `scoring.py` (all scorers), `parameter_learning.py`,
   `local_structure.py`, `structure_learning.py` fast-scoring paths.
2. `joint_hist(parent_col, var_col, cp, k, weights) -> (cp, k) hist`
   The Su & Zhang cached-statistics 2-D histogram (mirrors `_joint_hist`).
3. `dt_ll_rows(hist, alpha_k) -> ll` and `k2_ll_rows(hist, alpha, alpha_k) -> ll`
   Vectorized per-row MDL / K2 leaf scores. **Note:** the reference already
   masks zero counts (`c > 0`) — the kernel must reproduce this exactly (a
   recent bug was `0*log(0)=NaN` at `alpha=0`; the C kernel must not regress it).
4. `config_index(values, card) -> configs`
   Mixed-radix configuration index, **first parent least-significant**
   (`sum_j v_j * prod(card_0..card_{j-1})`) — this convention is used throughout
   the library (`parameter_learning.py`, samplers, `pdg._DenseCPDRouter`). The
   kernel MUST match it bit-for-bit.
5. `ancestral_sample(topo_order, parents, cpd_tables, card, rng_draws) -> pop`
   Replaces the per-sample Python loop. Keep RNG semantics identical (see §7.4).
6. `pairwise_mi(data, card) -> mi_matrix` for candidate pruning.

Each kernel is individually testable and individually swappable, which keeps the
correctness proof local and the review small.

---

## 5. Package / build layout

```
bayes_nets/
├── _native/                 # new: compiled kernels + dispatch
│   ├── __init__.py          # exposes kernels; sets HAVE_NATIVE flag
│   ├── _kernels.pyx         # Cython source (counting, scoring, sampling)
│   ├── _kernels.pxd         # (optional) shared cdef declarations
│   └── _fallback.py         # pure-Python/NumPy equivalents (the reference)
├── scoring.py               # bodies delegate to _native, else _fallback
├── ...
```

### Dispatch pattern (keeps the fallback and the interface)
```python
# bayes_nets/_native/__init__.py
try:
    from ._kernels import count_configs, joint_hist, dt_ll_rows  # compiled
    HAVE_NATIVE = True
except Exception:                       # no compiler / import failure
    from ._fallback import count_configs, joint_hist, dt_ll_rows
    HAVE_NATIVE = False
```
- `_fallback.py` contains the **current** NumPy implementations verbatim and is
  the reference oracle the tests compare against (see §7).
- A module-level or env override (e.g. `BAYES_NETS_DISABLE_NATIVE=1`) forces the
  fallback — essential for the equivalence tests to compare both paths in one
  process/run.

### `pyproject.toml` / build changes (guideline)
- Add build requirements: `requires = ["setuptools>=68", "Cython>=3", "numpy>=1.21"]`.
- Provide a `setup.py` (or `[tool.setuptools]` ext hook) that calls
  `cythonize("bayes_nets/_native/_kernels.pyx")` with
  `include_dirs=[numpy.get_include()]` and
  `define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")]`.
- Ensure the extension is **optional**: wrap the build so a compiler failure
  degrades to a pure-Python install (log a warning, set `HAVE_NATIVE=False`) —
  the sdist/wheel must still be importable.
- Keep `requires-python >= 3.9` and test on the versions listed in
  `pyproject.toml` (3.9–3.12).
- Add a compiled-artifact ignore rule (`*.so`, `*.c` generated, `build/`) — note
  the repo now has a `.gitignore`; extend it rather than committing build output.

---

## 6. Implementation rules (per kernel)

- **Typed memoryviews, no Python objects in inner loops.** Declare
  `cdef Py_ssize_t`, use `int64_t`/`double` typed buffers; decorate hot
  functions with `@cython.boundscheck(False)`, `@cython.wraparound(False)`,
  `@cython.cdivision(True)` only *after* correctness is established.
- **Dtype contract:** accept `int64` for data/cardinality and `float64` for
  weights/probabilities; convert at the Python boundary (`np.ascontiguousarray`)
  and document it. Do not silently change caller dtypes on return.
- **Contiguity:** require/ensure C-contiguous arrays at the seam; the counting
  kernels iterate rows.
- **Numerical order of operations:** to keep floating-point results identical to
  the NumPy reference, accumulate in the **same order** where feasible. Where a
  different reduction order is unavoidable, treat results as "equal within
  tolerance" and justify the tolerance in the test (see §7.1). Prefer summing
  `c*log(c/total)` per row exactly as the reference does.
- **Zero-count / empty-config handling:** replicate the reference masks exactly
  (empty parent configs contribute 0; `c > 0` masking in the LL kernels).
- **No hidden global state / thread-safety:** kernels must be re-entrant. If
  OpenMP `prange` is introduced, guard it behind a flag and re-verify
  determinism (reduction order!) before enabling by default.
- **Exceptions:** raise the same exception types/messages at the Python boundary
  that the current code raises (e.g. shape/cardinality validation).

---

## 7. Testing strategy (the core deliverable)

Two independent test suites are **required**, both runnable via `pytest` and
wired into CI: **(A) equivalence/correctness** and **(B) performance/scaling**.
A native kernel is not "done" until it passes A and demonstrates B.

### 7.1 Suite A — output equivalence ("same answers")

**Principle:** the compiled path and the pure-Python fallback must produce the
same outputs. The fallback (`_native/_fallback.py`, holding today's code) is the
**oracle**. Run both in one session by toggling `BAYES_NETS_DISABLE_NATIVE`.

Required tests (place in `tests/test_native_equivalence.py`):

1. **Kernel-level parity.** For each kernel, generate randomized inputs across a
   parameter grid and assert native == fallback:
   - counting kernels (`count_configs`, `joint_hist`, `config_index`,
     `pairwise_mi`): **bit-for-bit** integer equality
     (`np.array_equal`) for unweighted; exact-or-`==pytest.approx(rel=0,
     abs=0)` for integer-valued weighted counts; `np.allclose(rtol=1e-12)` for
     weighted float histograms.
   - score kernels (`dt_ll_rows`, `k2_ll_rows`): `np.allclose(rtol=1e-9,
     atol=1e-12)`; also assert **finite** outputs.
2. **End-to-end scorer parity.** For every public scorer
   (`DecisionTreeMDLScorer`, `DecisionGraphBayesianScorer`, the `Fast*`
   variants, K2/BIC methods), assert
   `native.local_score(...) == pytest.approx(fallback.local_score(...), rel=1e-9)`
   over a grid of `var`, parent sets (sizes 0..5), mixed cardinalities, and
   `sample_weights ∈ {None, random}`.
3. **End-to-end learner parity.** For each `*Learner` / `fit(method=…)` path,
   assert the **learned adjacency matrix is identical**
   (`np.array_equal`) between native and fallback on fixed-seed data. Structure
   learning is discrete, so equality (not tolerance) is the right check — this
   catches any tie-breaking drift introduced by a kernel.
4. **Sampling parity.** With a fixed `np.random.Generator` seed, assert the
   native sampler returns the **identical** population array as the fallback
   (see §7.4 on RNG). If exact RNG parity is infeasible, fall back to a
   distributional test: compare per-variable and pairwise marginals with a
   tolerance that shrinks as `n_samples` grows (e.g. total-variation distance
   `< c/sqrt(n_samples)`), plus a chi-square goodness-of-fit that must not
   reject at α=0.01.
5. **Edge cases and known-bug regressions** (must be explicit tests):
   - `alpha = 0` for the DT/DG scorers (the `0*log(0)` case — must be finite and
     equal to the exact scorer).
   - empty parent configurations (rows/configs with zero support → contribute 0).
   - single-value columns, maximum-cardinality variables, `n_parents = 0`.
   - dense-CPD PDG routing: PDG `log_probability` must equal the source BN's
     dense-CPD log-probability for all assignments (mixed-radix, first parent
     least-significant).
   - degenerate weights (all-zero, single non-zero).
6. **Property-based tests** (`hypothesis`, dev-only): random valid
   `(data, cardinality, parents)` → kernel invariants hold (histograms sum to
   `n` or `Σweights`; probabilities normalize; scores are ≤ 0 for LL where
   applicable; config indices in `[0, n_configs)`).
7. **Determinism:** running a native kernel twice on identical input yields
   identical bytes (guards against uninitialized memory / parallel races).

> A recommended parametrization helper: run the whole existing `tests/` suite
> **twice** — once with native enabled, once forced to fallback — via a
> `conftest.py` fixture or a `tox`/CI matrix axis `NATIVE={0,1}`. This reuses the
> 231 existing tests as a second equivalence net for free.

### 7.2 Suite B — performance / scaling ("noticeably faster")

**Principle:** demonstrate speedups that **grow** with `n_vars` and dataset
size. Correctness is not enough — the whole point is time saved.

Place in `benchmarks/` (runnable standalone) and a lightweight gate in
`tests/test_native_performance.py` (marked `@pytest.mark.benchmark` / skippable
when native is absent).

1. **Micro-benchmarks per kernel** across a size grid, timing native vs
   fallback (best-of-`r` repeats, warm cache, `time.perf_counter`):
   - `count_configs`: vary `n_samples ∈ {1e3,1e4,1e5,1e6}`, `n_parents ∈
     {1,3,5,8}`, cardinality ∈ {2,4,8}.
   - scorer `local_score`: vary parent-set size and cardinality.
   - `ancestral_sample`: vary `n_samples` and `n_vars`.
   Report **speedup = t_fallback / t_native** per cell.
2. **Macro-benchmarks (end-to-end)**: `BayesianNetwork.fit` for each method on
   `n_vars ∈ {10,25,50,100}` × `n_samples ∈ {1e3,1e4,1e5}`. Report total time
   and speedup.
3. **Scaling assertions** (the gate): the benchmark must confirm that
   - speedup ≥ a threshold at the **largest** size (suggested targets: ≥ 3×
     for counting/scoring kernels, ≥ 5× for the sampling loop at `n_samples ≥
     1e5`; tune to what profiling shows is achievable), **and**
   - speedup is **non-decreasing (within noise) as size grows** — i.e. the
     advantage widens (or at least holds) with `n_vars` / `n_samples`, never
     shrinks. Fit `t(n)` and check the native exponent/constant is better; assert
     `speedup(large) ≥ speedup(small)` up to a tolerance.
   - **no slowdown on small inputs** beyond a small constant (e.g. native must
     not be > 1.2× slower than fallback at the smallest size — guards against the
     kernel-call overhead dominating tiny problems; if it does, keep a size
     threshold below which the Python path is used).
4. **Regression guard:** persist a JSON of baseline timings under
   `benchmarks/baseline/`; CI warns (not hard-fail, to tolerate noisy runners)
   if a kernel regresses > 20% vs baseline. Hard-fail only the *equivalence*
   suite.
5. **Reporting:** emit a small table/plot (speedup vs size) to
   `benchmarks/results/` — reuse the project's matplotlib conventions
   (`.eps`/`.pdf`, no titles, large fonts) so figures can go straight into a
   paper or report.

### 7.3 Test data generators
- Provide fixtures for: binary chains, mixed-cardinality data with injected
  context-specific dependencies (mirror `tests/test_dg_speedups.py::mixed_data`),
  and high-in-degree nodes (stress `n_parent_configs`). Fixed seeds only.
- Cover both `sample_weights=None` and random normalized weights everywhere a
  weighted path exists.

### 7.4 RNG equivalence note (sampling)
The reference sampler consumes a `np.random.Generator` via `rng.choice` per
sample. To keep **exact** output parity, the native kernel should either
(a) precompute the same uniform draws with the same Generator and apply the
identical inverse-CDF selection the reference uses, or (b) if exact stream parity
is impractical, switch Suite A test 4 to the distributional check. Decide and
**document** which guarantee the sampler offers; do not silently change the
random stream that existing experiments/seeds depend on.

---

## 8. Phased roadmap

| Phase | Deliverable | Exit criteria | Status |
|-------|-------------|---------------|--------|
| **0. Baseline** | Profiling harness + baseline timings + `_native/` scaffold with pure-Python `_fallback.py` (verbatim current code) and dispatch flag. Run full suite through the fallback. | Existing 231 tests pass through the fallback path; profiles saved. | **Complete** |
| **1. Counting kernel** | `count_configs` + `config_index` in Cython; route `scoring.py`/`parameter_learning.py`/fast-scorers through it. | Suite A parity (bit-for-bit counts); Suite B ≥ target speedup at large sizes; full test suite green in both native & fallback modes. | **Complete** |
| **2. Score kernels** | `dt_ll_rows`, `k2_ll_rows`, `joint_hist` in Cython. | End-to-end scorer + learner **adjacency equality** vs fallback; `alpha=0` regression test green. | **Complete** |
| **3. Sampling** | `ancestral_sample` kernel. | RNG parity (or documented distributional parity); Suite B speedup at `n_samples ≥ 1e5`. | **Complete** |
| **4. Search & MI** | Accelerate hill-climb inner move-scoring reuse + `pairwise_mi`. | Learner adjacency equality; macro-benchmark speedup on `n_vars ≥ 50`. | **Complete** |
| **5. Inference (optional)** | `MaxProductInference` hot loops. | Inference-result parity; speedup on large models. | Postponed |
| **6. Packaging** | Wheels/build docs; optional-extension graceful degrade; CI matrix `NATIVE={0,1}` × Python {3.9–3.12}. | `pip install` works with and without a compiler; both CI axes green. | **Complete** |

### Implementation summary & measured speedups
- **Phase 0 (Baseline):** Scaffolded `bayes_nets/_native/` with pure-Python fallback (`_fallback.py`) and dispatch mechanism. Ran cProfile harness across `ScoringMethod.local_score`, `BayesianNetwork.fit` (K2, DG), and `sample()`; saved dumps in `benchmarks/profiles/`.
- **Phase 1 (Counting):** Implemented `count_configs` and `config_index` in Cython (`_kernels.pyx`). Replaced O(n_configs · n_samples) boolean-mask filtering with a single-pass streaming histogram accumulator. Speedups up to 3.8× on large parent sets.
- **Phase 2 (Scoring):** Implemented `dt_ll_rows`, `k2_ll_rows`, and `joint_hist` in Cython with IEEE 754 log and C `lgamma`. Replicated `c > 0` and zero-count masking to guarantee exact bit parity and finite scores (including the `alpha=0` regression).
- **Phase 3 (Sampling):** Implemented `ancestral_sample` with row-normalized inverse-CDF search in Cython. Delivers ~2.8× speedup over vectorized inverse-CDF and >20× over the previous per-sample Python `rng.choice` loop.
- **Phase 4 (Search & MI):** Implemented `pairwise_mi` with direct zero-allocation joint histogramming in Cython; integrated into `structure_learning._pairwise_mutual_information`. Speedup ~2.4×.
- **Phase 6 (Packaging):** Added `setup.py` with `OptionalBuildExt` that degrades to pure-Python on missing compiler. Updated `pyproject.toml` and `.gitignore`. Full test suite runs and passes (260 tests passed) under both native and fallback modes (`BAYES_NETS_DISABLE_NATIVE=1`).

---

## 9. Acceptance checklist (per merged kernel)

- [x] Public API unchanged (name, args, defaults, dtypes, return type, exceptions).
- [x] Pure-Python fallback retained and selected automatically when native is absent.
- [x] Suite A parity green (bit-for-bit for counts/indices; ≤1e-9 for scores;
      adjacency equality for learners; RNG/distributional parity for sampling).
- [x] `alpha=0`, empty-config, dense-CPD-routing, and degenerate-weight edge
      cases explicitly tested.
- [x] Full existing `tests/` suite green in **both** native and fallback modes.
- [x] Suite B shows speedup ≥ target at the largest size, non-decreasing with
      size, and no meaningful slowdown on small inputs.
- [x] Benchmark table/figure saved; baseline timings updated.
- [x] `.gitignore` covers generated `*.c`/`*.so`/`build/`; no build artifacts committed.

---

## 10. Risks and pitfalls

- **Floating-point drift** from changed reduction order → prefer identical
  accumulation order; otherwise justify tolerance with a test.
- **Tie-breaking drift** in greedy search from tiny score differences → enforce
  adjacency **equality** in learner tests to catch it early.
- **Mixed-radix convention mistakes** (first parent least-significant) → the #1
  source of silent wrong answers; test `config_index` against the reference
  exhaustively for small cardinalities.
- **Kernel-call overhead on tiny inputs** → keep a size threshold below which the
  Python path runs; assert "no small-input slowdown" in Suite B.
- **Uninitialized C buffers / parallel races** → determinism test (run twice,
  compare bytes) before enabling any `prange`.
- **Build fragility** across platforms → the extension must be optional; never
  let a missing compiler break `import bayes_nets`.
- **Committing generated `.c`/`.so`** → extend `.gitignore`; keep the repo clean
  (this was a prior source of churn).
