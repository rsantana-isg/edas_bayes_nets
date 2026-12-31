# Changelog

## [0.4.0] - 2026-12-31

### Added
- Compiled Cython kernels (`bayes_nets._native._kernels`) for decision-tree and decision-graph
  scoring and split search, tabular log-likelihood/K2 scores, chi-square CI tests, SARTRE
  learning and ancestral sampling, with an incremental DAG search for decision graphs.
- Faster `BinaryNotearsLearner` (smooth L1 split) with a BLAS thread guard.
- Wheels: compiled manylinux wheels (CPython 3.10-3.12, x86_64 and aarch64) plus a pure-Python
  fallback wheel (`py3-none-any`) for every other platform, and an sdist that compiles the
  kernels when a C compiler is available.

### Fixed
- L1 / elastic-net logistic regression (`LogisticParameterLearner`-style CPDs and the logistic
  skeleton mask) works with recent scikit-learn, which removed the `penalty` argument.

### Notes
- The pure-Python fallback is always available and gives the same results: set
  `BAYES_NETS_DISABLE_NATIVE=1` to force it at run time. `BAYES_NETS_NO_BUILD_EXT=1` skips
  compilation when building from source.

## [0.3.0]
- Previous release (pure-Python wheel).
