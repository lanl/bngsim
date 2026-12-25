"""The ODE legs' ``--switches`` option reaches bngsim's Simulator (issue #2053).

Each leg's runner takes ``--switches {live,held}`` (``_core.switches``) and
hands it down to the place it builds its ODE Simulator. These tests build each
of those Simulators with a stand-in that records its keyword arguments: under
``held`` it is given ``switches="held"``, under ``live`` it is given nothing
new, so today's runs are built exactly as they were. A run of another method
or engine never takes the option. One test runs the real held engine through
a leg's adapter, so the option is also seen to change the engine.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import pytest

bngsim = pytest.importorskip("bngsim")

from _core import switches as SW  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
# The legs' own directories, which their runners put first on sys.path.
for _d in (
    "parity_checks/bng_parity",
    "parity_checks/fd_sens",
    "benchmarks/suites/sbml_test_suite",
):
    if str(REPO / _d) not in sys.path:
        sys.path.insert(0, str(REPO / _d))
NO_SWITCH_NET = REPO / "tests" / "data" / "derived_rate_const.net"

# A one-species SBML model whose rate switches on the species: both the held
# engine and today's engine run it (#2055).
STATE_SWITCH_SBML = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
  <model id="state_switch">
    <listOfCompartments>
      <compartment id="c" size="1" spatialDimensions="3" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="S" compartment="c" initialConcentration="1"
               hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k" value="1" constant="true"/>
    </listOfParameters>
    <listOfRules>
      <rateRule variable="S">
        <math xmlns="http://www.w3.org/1998/Math/MathML">
          <piecewise>
            <piece>
              <apply><minus/><ci>k</ci></apply>
              <apply><gt/><ci>S</ci><cn>0.5</cn></apply>
            </piece>
            <otherwise><cn>0</cn></otherwise>
          </piecewise>
        </math>
      </rateRule>
    </listOfRules>
  </model>
</sbml>
"""

# The runners of the legs that take the option (pr_legs.HELD_LEGS), as their
# jobs run them.
RUNNERS = (
    "parity_checks/bng_parity/bng_ode_run.py",
    "parity_checks/rr_parity/rr_run.py",
    "parity_checks/amici_parity/amici_sens_run.py",
    "parity_checks/fd_sens/fd_sens_run.py",
    "parity_checks/discontinuity/discontinuity_run.py",
    "benchmarks/suites/sbml_test_suite/run.py",
)


class _Built(Exception):
    """Raised by the stand-in Simulator once it has recorded its arguments."""


@pytest.fixture
def built(monkeypatch):
    """Every ``bngsim.Simulator(...)`` call's keyword arguments, in order; the
    call then raises ``_Built``."""
    calls: list[dict] = []

    def simulator(model, **kw):
        calls.append(kw)
        raise _Built

    monkeypatch.setattr(bngsim, "Simulator", simulator)
    return calls


# --------------------------------------------------------------------------- #
# The option itself
# --------------------------------------------------------------------------- #
def test_the_option_names_bngsims_engines():
    import _engines
    from bngsim import _held_engine

    assert SW.SWITCHES == _held_engine.SWITCHES == _engines.SWITCHES


@pytest.mark.parametrize(
    ("value", "kwargs"), [(None, {}), ("live", {}), ("held", {"switches": "held"})]
)
def test_live_adds_nothing_and_held_names_the_held_engine(value, kwargs):
    assert SW.simulator_kwargs(value) == kwargs


def test_another_value_is_refused():
    with pytest.raises(ValueError, match="switches must be one of"):
        SW.simulator_kwargs("fast")


def test_the_flag_defaults_to_live_and_takes_only_the_two():
    ap = argparse.ArgumentParser()
    SW.add_switches_arg(ap)
    assert ap.parse_args([]).switches == "live"
    assert ap.parse_args(["--switches", "held"]).switches == "held"
    with pytest.raises(SystemExit):
        ap.parse_args(["--switches", "fast"])


@pytest.mark.parametrize("runner", RUNNERS)
def test_each_ode_legs_runner_takes_the_flag(runner):
    done = subprocess.run(
        [sys.executable, str(REPO / runner), "--help"],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        cwd=REPO,
    )
    assert done.returncode == 0, done.stderr
    assert "--switches {live,held}" in done.stdout


# --------------------------------------------------------------------------- #
# Each leg's ODE Simulator takes it; nothing else does
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(("value", "expected"), [("live", None), ("held", "held")])
def test_bng_ode_builds_its_simulator_with_the_option(built, value, expected):
    import _bng_common as C

    with pytest.raises(_Built):
        C.bn_ode_net(NO_SWITCH_NET, 0.0, 1.0, 3, 1e-6, 1e-8, codegen=False, switches=value)
    assert built[-1].get("switches") == expected
    assert built[-1]["codegen"] is False


@pytest.mark.parametrize(("method", "expected"), [("ode", "held"), ("ssa", None)])
def test_a_protocol_replay_gives_the_option_to_its_ode_segments_only(built, method, expected):
    import _bng_common as C

    with pytest.raises(_Built):
        C.multi_segment_replay(
            NO_SWITCH_NET,
            [{"kind": "sim", "method": method}],
            0,
            track=method,
            atol=1e-8,
            rtol=1e-6,
            seed=1,
            poplevel=0.0,
            switches="held",
        )
    assert built[-1].get("switches") == expected


@pytest.mark.parametrize(("value", "expected"), [("live", None), ("held", "held")])
def test_rr_ode_builds_its_simulator_with_the_option(built, value, expected):
    import _rr_common as rc

    with pytest.raises(_Built):
        rc.bn_ode(STATE_SWITCH_SBML, 0.0, 1.0, 3, 1e-6, 1e-8, switches=value)
    assert built[-1].get("switches") == expected


@pytest.mark.parametrize(("value", "expected"), [("live", None), ("held", "held")])
def test_amici_sens_builds_its_simulator_with_the_option(built, value, expected):
    pytest.importorskip("libsbml")
    import _amici_sens as asens

    with pytest.raises(_Built):
        asens.bn_sens(STATE_SWITCH_SBML, 0.0, 1.0, 3, 1e-6, 1e-8, ["k"], "forward", switches=value)
    assert built[-1].get("switches") == expected
    assert built[-1]["sensitivity_params"] == ["k"]


@pytest.mark.parametrize(("value", "expected"), [("live", None), ("held", "held")])
def test_fd_sens_builds_all_three_of_its_simulators_with_the_option(built, value, expected):
    import fd_sens_run as F

    job = {"t_start": 0.0, "t_end": 1.0, "n_points": 3, "switches": value}
    param = F.candidate_params(F.load_model(NO_SWITCH_NET))[0]
    with pytest.raises(_Built):
        F._plain_species(NO_SWITCH_NET, param, 1.0, job)
    with pytest.raises(_Built):
        F._sweep_runs(NO_SWITCH_NET, [param], {**job, "sens_method": "forward"})
    assert [c.get("switches") for c in built] == [expected, expected]
    # The third, the analytic run in _worker, reads the spec make_specs writes.
    args = argparse.Namespace(
        switches=value, param_cap=2, timeout=60.0, rtol=1e-6, atol=1e-8, fd_tol=1e-2
    )
    job = {"model_id": "m", "path": str(NO_SWITCH_NET), "t_end": 1.0}
    specs = F.make_specs([job], args)
    assert specs and all(s["switches"] == value for s in specs)


@pytest.mark.parametrize(("value", "expected"), [("live", None), ("held", "held")])
def test_the_sbml_suite_builds_its_simulator_with_the_option(built, tmp_path, value, expected):
    import _engines

    path = tmp_path / "m.xml"
    path.write_text(STATE_SWITCH_SBML)
    settings = {"start": 0.0, "duration": 1.0, "steps": 2, "absolute": 1e-8, "relative": 1e-6}
    with pytest.raises(_engines.BngsimStageError) as err:
        _engines.build_bngsim_series(path, settings, switches=value)
    assert isinstance(err.value.__cause__, _Built)
    assert built[-1].get("switches") == expected


def test_the_discontinuity_sweep_gives_the_option_to_every_point_but_diffraxs(monkeypatch):
    import _sweep as S
    from _cases import BY_NAME

    case = BY_NAME["diffrax_gaussian"]
    row = next(iter(case.rows()))
    seen: dict = {}
    monkeypatch.setattr(S, "warm", lambda c, r, options=None: seen.setdefault("warm", options))
    monkeypatch.setattr(
        S, "run_point", lambda c, p, options=None: seen.setdefault(p, options) and None
    )
    monkeypatch.setattr(S, "converge_row", lambda c, g, judged: None)
    held = S.Options(sim={"switches": "held"})
    S.run_row(case, row, options=held)
    points = case.points(row)
    assert {p.engine for p in points} == {"ode", "diffrax"}
    assert seen["warm"] is held
    for p in points:
        assert seen[p] is (None if p.engine == "diffrax" else held), p


# --------------------------------------------------------------------------- #
# The real engine, through a leg's adapter
# --------------------------------------------------------------------------- #
def test_held_runs_the_held_engine_through_a_legs_adapter(tmp_path):
    """Today's engine gives an answer where two states are held on their surfaces
    at once and a rate reads the two together, which no rule settles (#2063); the
    held engine refuses it by name. So the option, given to the adapter, changes
    the engine that runs."""
    import _bng_common as C
    from bngsim._exceptions import SimulationError

    joint = tmp_path / "joint.net"
    joint.write_text(
        "begin parameters\n  1 th 0.5\nend parameters\n"
        "begin functions\n  1 f() if(Xobs>th,-1,1)\n  2 g() if(Yobs>th,-1,1)\n"
        "  3 h() if((Xobs>th)&&(Yobs>th),1,0)\nend functions\n"
        "begin species\n  1 X() 0\n  2 Y() 0.1\n  3 Z() 0\nend species\n"
        "begin reactions\n  1 0 1 f\n  2 0 2 g\n  3 0 3 h\nend reactions\n"
        "begin groups\n  1 Xobs 1\n  2 Yobs 2\nend groups\n"
    )
    C.bn_ode_net(joint, 0.0, 1.0, 3, 1e-6, 1e-8, codegen=False)
    with pytest.raises(SimulationError) as err:
        C.bn_ode_net(joint, 0.0, 1.0, 3, 1e-6, 1e-8, codegen=False, switches="held")
    assert err.value.code == "solver.slide_not_unique"
