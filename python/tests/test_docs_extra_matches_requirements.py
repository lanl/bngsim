"""The ``docs`` extra and ``docs/requirements.txt`` name the same packages.

A dev environment gets the documentation build from the extra
(``uv sync --extra docs``); CI and Read the Docs get it from
``docs/requirements-ci.txt``, which is compiled from ``docs/requirements.txt``.
The two lists are kept by hand, so this fails when one moves without the other.
The file also lists numpy, for a build with the compiled core mocked and no
bngsim installed; the extra gets numpy from bngsim itself.
"""

from __future__ import annotations

from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parents[2]


def _requirements() -> list[str]:
    lines = (ROOT / "docs" / "requirements.txt").read_text(encoding="utf-8").splitlines()
    return [ln.split("#", 1)[0].strip() for ln in lines if ln.split("#", 1)[0].strip()]


def test_the_docs_extra_is_the_requirements_file_but_numpy():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extra = pyproject["project"]["optional-dependencies"]["docs"]
    listed = _requirements()
    assert [r for r in listed if not r.startswith("numpy")] == extra
    assert any(r.startswith("numpy") for r in listed)


def test_the_pinned_file_is_compiled_from_the_requirements_file():
    head = (ROOT / "docs" / "requirements-ci.txt").read_text(encoding="utf-8").splitlines()[:3]
    assert any("uv pip compile docs/requirements.txt" in line for line in head)
