---
summary: "For contributors: building from source, running the tests and CI locally, and the project layout."
---

# Building & contributing

`CONTRIBUTING.md` in the repository root is the authoritative build guide. It
covers environment provisioning, the rebuild paths and their trade-offs, and the
one-build-directory-per-interpreter rule. This page is an orientation map for
finding your way around the tree.

## Build from source

```bash
git clone https://github.com/lanl/bngsim.git
cd bngsim

# Provision the venv with the test dependencies.
# `--extra dev` is a superset, adding roadrunner, jax, pandas and ruff.
uv sync --extra test
```

The editable install does **not** auto-rebuild the C++ extension. After changing
C++, the fast path is an incremental cmake rebuild that touches nothing else in
the venv:

```bash
uv run --no-sync python scripts/rebuild_editable.py
```

It takes no arguments; `--help` lists the build type and the feature and tuning
options that an environment variable of the same name asks for, as
`BNGSIM_ENABLE_MIR=1` does.

`uv sync --extra test --reinstall-package bngsim` also works and is the slower,
more thorough option. Name every extra on that line: `uv sync` prunes the venv to
match exactly the extras passed, so omitting them strips the rest.

## Running the tests

```bash
python -m pytest python/tests/ -q     # Python suite
```

The C++ unit tests need their own build tree, because `pip` builds pass
`-DBNGSIM_BUILD_TESTS=OFF`:

```bash
cmake -S . -B build/tests -DBNGSIM_BUILD_TESTS=ON
cmake --build build/tests -j
ctest --test-dir build/tests --output-on-failure
```

Test counts are deliberately not quoted here. They moved by more than an order of
magnitude while this page said otherwise.

## Building the docs

The `docs` extra holds what the documentation build needs. Add it to the extras
you sync, then build as `lint.yml`'s docs job does:

```bash
uv sync --extra test --extra docs
uv run --no-sync python -m sphinx -W --keep-going -b html docs docs/_build/html
```

`-W` turns every Sphinx warning into an error, as in CI. CI builds with the
compiled core mocked and the tool versions pinned, so a local build that passes
is a strong sign, not a guarantee, that CI's passes too. Open `docs/_build/html/index.html` to read the result. CI and
Read the Docs install the pinned `docs/requirements-ci.txt` instead, without
building bngsim; after changing the extra, change `docs/requirements.txt` to
match and regenerate the pinned file with the command at its top.

## Project structure

```
bngsim/
├── CMakeLists.txt          # C++ build (SUNDIALS, ExprTk, libbngsim)
├── pyproject.toml          # single source of truth for the version
├── CONTRIBUTING.md         # the authoritative build guide
├── include/bngsim/         # C++ public headers
├── src/                    # C++ implementation
│   ├── model.cpp           # NetworkModel
│   ├── cvode_simulator.cpp # ODE and forward sensitivities
│   ├── cvode_impl.hpp      # what cvode_simulator.cpp shares with the held engine
│   ├── held_*.hpp, .cpp    # the held engine (docs/development/held-engine.md)
│   ├── ssa_simulator.cpp   # SSA and PSA
│   ├── nfsim_simulator.cpp # in-process NFsim
│   ├── net_file_loader.cpp # .net parsing
│   ├── expression.cpp      # ExprTk wrapper, the mratio single source
│   └── _bngsim_core.cpp    # pybind11 bindings
├── python/bngsim/          # Python package
│   ├── _model.py           # Model
│   ├── _simulator.py       # Simulator
│   ├── _result.py          # Result
│   ├── _codegen.py         # generated-C emitters
│   ├── _jacobian.py        # symbolic Jacobian
│   ├── _switch_sensitivity.py  # crossing detection and dt*/dp
│   ├── _sbml_loader.py     # SBML
│   └── _bngl_loader.py     # BNGL, via BNG2.pl
├── python/tests/           # Python test suite
├── tests/                  # C++ tests and shared test data
├── third_party/            # vendored: sundials, exprtk, nfsim, rulemonkey, mir
├── scripts/                # vendoring, rebuild and local-CI tooling
├── parity_checks/          # cross-engine parity harnesses
└── docs/                   # this documentation
```

Each vendored tree under `third_party/` is generated source with its own
`VENDOR.json` and a matching `scripts/*_VENDORING.md`. Do not edit those trees
directly. Land the change upstream and re-run the vendoring script, or it is lost
at the next refresh.

## Running CI locally

```bash
python scripts/local_ci.py wheel --python 3.12
```

`scripts/local_ci_smoke.py` is the quicker variant. The Linux wheels are
built and tested by CI (`wheels.yml`) on every pull request.

## Contributors

BNGsim is developed at Los Alamos National Laboratory by William S. Hlavacek.
Everyone whose code has merged is named in
[`CONTRIBUTORS.md`](https://github.com/lanl/bngsim/blob/HEAD/CONTRIBUTORS.md),
which gains a line when a first contribution merges. The
[Credit](https://github.com/lanl/bngsim/blob/HEAD/CONTRIBUTING.md#credit)
section of `CONTRIBUTING.md` says how a name is chosen and how to have it
changed.

To contribute, open a pull request against `main`. What it needs, from tests to
a changelog fragment, is under
[Before opening a PR](https://github.com/lanl/bngsim/blob/HEAD/CONTRIBUTING.md#before-opening-a-pr)
in `CONTRIBUTING.md`, not on this page.

The third-party software BNGsim redistributes, the engines vendored under
`third_party/` among it, is listed with its license terms in
[`NOTICE`](https://github.com/lanl/bngsim/blob/HEAD/NOTICE). The tools it
has been validated against are cited in
[`ACKNOWLEDGMENTS.md`](https://github.com/lanl/bngsim/blob/HEAD/ACKNOWLEDGMENTS.md).
