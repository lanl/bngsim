"""The S3 and S4 timing scripts charge bngsim for ``Simulator()`` (issue #1812).

``Simulator(...)`` derives the analytic Jacobian and compiles the right-hand
side. Both scripts timed the model's load and the first ``run()`` and nothing
between them, so a report's cold cost left that time out: about 0.5 s on
BIOMD0000000667, whose first run takes under 0.01 s. S3's export check also solved
the model first, in the same codegen cache, so the compile it left out had been
done already.

The scripts' models are not in a checkout, so these run the two bngsim rows on a
first-order decay, with a ``Simulator`` that takes a known time.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import time
from pathlib import Path

import bngsim
import pytest
from bngsim import _codegen

from .test_pickle_refusals import DECAY_SBML

_SUITES = Path(__file__).resolve().parents[2] / "benchmarks" / "suites"
SCRIPTS = {
    "s3": _SUITES / "ode_engines_s3" / "run_s3_timing.py",
    "s4": _SUITES / "ode_engines_s4_sbml" / "run_s4_timing.py",
}
CACHE_VAR = "BNGSIM_CODEGEN_CACHE_DIR"
DECAY_NET = """begin parameters
 1 k 0.1
end parameters
begin species
 1 X() 100
end species
begin reactions
 1 1 0 k
end reactions
begin groups
 1 Xtot 1
end groups
"""
HORIZON = {
    "t_start": 0.0,
    "t_end": 20.0,
    "n_points": 21,
    "n_steps": 20,
    "rtol": 1e-6,
    "atol": 1e-9,
}


def _script(name, monkeypatch):
    # The scripts put parity_checks on sys.path; leave it as we found it.
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location(f"{name}_timing", SCRIPTS[name])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _slow_simulator(monkeypatch):
    """A ``Simulator`` that takes at least 0.05 s to build, and reports the two
    phases inside that as long ones, so that counting either again shows."""
    real = bngsim.Simulator

    def build(*args, **kwargs):
        time.sleep(0.06)
        sim = real(*args, **kwargs)
        monkeypatch.setattr(type(sim), "last_jacobian_sec", 70.0)
        monkeypatch.setattr(type(sim), "last_codegen_sec", 50.0)
        return sim

    monkeypatch.setattr(bngsim, "Simulator", build)


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_the_cold_cost_includes_simulator_once(name, tmp_path, monkeypatch):
    script = _script(name, monkeypatch)
    model = tmp_path / ("decay.net" if name == "s3" else "decay.xml")
    model.write_text(DECAY_NET if name == "s3" else DECAY_SBML)
    _slow_simulator(monkeypatch)

    row = script.eng_bngsim(model, HORIZON)

    assert row["status"] == "ok", row
    parts = row["build_breakdown"]
    assert parts["simulator_sec"] >= 0.05
    assert row["build_sec"] == pytest.approx(parts["load_sec"] + parts["simulator_sec"], abs=3e-6)
    assert row["cold_total_sec"] == pytest.approx(
        row["build_sec"] + row["integrate_cold_sec"], abs=3e-6
    )
    # Reported, and not added.
    assert (parts["jac_derive_sec"], parts["codegen_sec"]) == (70.0, 50.0)


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_the_converters_check_has_a_cache_of_its_own(name, tmp_path, monkeypatch):
    """What the check compiles must not be there for the timed row to load."""
    script = _script(name, monkeypatch)
    shared = tmp_path / "shared"
    monkeypatch.setenv(CACHE_VAR, str(shared))
    monkeypatch.setattr(_codegen, "CACHE_DIR", shared)
    seen = []

    class Converted(Exception):
        pass

    def convert(*args, **kwargs):
        seen.append((_codegen.CACHE_DIR, Path(os.environ[CACHE_VAR])))
        raise Converted

    source = tmp_path / "decay"
    source.write_text("")
    if name == "s3":
        monkeypatch.setattr(script, "OMEX_DIR", tmp_path / "omex")
        monkeypatch.setattr(script, "SBML_DIR", tmp_path / "sbml")
        monkeypatch.setattr("bngsim.convert.net_to_omex", convert)
        args = (source, source, "decay", "full", HORIZON)
        step = script.ensure_sbml
    else:
        monkeypatch.setattr(script, "NETS_DIR", tmp_path / "nets")
        monkeypatch.setattr(bngsim, "sbml_to_net", convert)
        args = (source, None, "decay", "full", HORIZON)
        step = script.ensure_net
    with pytest.raises(Converted):
        step(*args)

    ((cache_dir, variable),) = seen
    assert cache_dir == variable != shared
    assert (_codegen.CACHE_DIR, os.environ[CACHE_VAR]) == (shared, str(shared))


@pytest.mark.parametrize("was", [None, "elsewhere"])
def test_the_private_cache_is_empty_and_leaves_nothing_behind(was, monkeypatch):
    bc = _script("s3", monkeypatch).bc
    if was is None:
        monkeypatch.delenv(CACHE_VAR, raising=False)
    else:
        monkeypatch.setenv(CACHE_VAR, was)
    before = _codegen.CACHE_DIR
    with pytest.raises(ZeroDivisionError), bc.private_codegen_cache() as private:
        assert private == _codegen.CACHE_DIR == Path(os.environ[CACHE_VAR]) != before
        assert list(private.iterdir()) == []
        (private / "model.so").write_text("")
        raise ZeroDivisionError
    assert not private.exists()
    assert before == _codegen.CACHE_DIR
    assert os.environ.get(CACHE_VAR) == was
