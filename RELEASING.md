# Releasing bayes_nets to PyPI

The whole release is driven by one workflow, `.github/workflows/publish.yml`. It builds the
compiled manylinux wheels (CPython 3.10-3.12, x86_64 and aarch64), one pure-Python fallback wheel
(`py3-none-any`) and the sdist, checks them, and uploads them with PyPI Trusted Publishing. Nothing
is uploaded unless every build job succeeded and the run was started by a version tag.

**`bayes_nets` is released before `pateda`** (pateda depends on it).

## Steps

1. **Bump the version** in `bayes_nets/__init__.py` (the only place) and add a
   `## [X.Y.Z] - date` heading to `CHANGELOG.md`.
2. **Commit** the change on `main`.
3. **Pre-flight check** (never pushes or uploads anything):
   ```bash
   python3 scripts/prepare_release.py X.Y.Z
   ```
   It checks the clean tree, branch, free tag, version and changelog, builds the sdist and the
   pure wheel, runs `twine check`, and prints the commands below with the version filled in.
4. `git push origin main`, then wait for the **tests** workflow to be green (it tests the
   compiled and the pure-Python paths on Python 3.10-3.12, and the pure path on 3.9).
5. **Dry run** (optional, recommended for any change to packaging): `gh workflow run publish.yml
   --ref main && gh run watch`. It builds and verifies everything and does **not** publish.
6. **Release:** `gh release create vX.Y.Z --title "bayes_nets X.Y.Z" --generate-notes`.
   This creates the tag and starts the workflow; `gh run watch` follows it.
7. **Verify** in a clean environment:
   ```bash
   python3 -m venv /tmp/v && /tmp/v/bin/pip install bayes_nets==X.Y.Z
   /tmp/v/bin/python -c "import bayes_nets, bayes_nets._native as n; print(bayes_nets.__version__, n.HAVE_NATIVE)"
   ```
   `HAVE_NATIVE` is `True` on Linux x86_64/aarch64 with Python 3.10-3.12 and `False` (pure
   fallback, same results) elsewhere.

## Notes

* `BAYES_NETS_DISABLE_NATIVE=1` forces the pure-Python kernels at run time;
  `BAYES_NETS_NO_BUILD_EXT=1` skips compilation when building from source (used for the
  fallback wheel). Installing from the sdist compiles the kernels if a C compiler is present and
  falls back silently otherwise.
* PyPI never accepts the same version twice: if a bad version was published, *yank* it and
  release `X.Y.(Z+1)`. To redo a failed tag: `git push --delete origin vX.Y.Z && git tag -d vX.Y.Z
  && gh release delete vX.Y.Z`.
* One-time PyPI setup (already done for 0.3.0): Trusted Publisher for project `bayes_nets`, owner
  `rsantana-isg`, repository `edas_bayes_nets`, workflow `publish.yml`, environment `pypi`.
