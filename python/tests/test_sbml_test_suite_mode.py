"""The SBML Test Suite's conventions, off by default (issue #2177).

BNGsim reads SBML's ``avogadro`` csymbol as the SI value, 6.02214076e23. The
SBML Level 3 specification (§3.4.6) and the SBML Test Suite's references use
6.02214179e23, so cases 00960, 00961 and 01323 cannot match by default.
``sbml_test_suite=True`` on an SBML or Antimony load (or
``BNGSIM_SBML_TEST_SUITE=1``, or ``bngsim --sbml-test-suite``) reads it as the
spec's value, and says so in the model's source record, each run's record and
every file a result saves. These tests pin both values, BNGL's ``_NA`` (the SI
value either way: no SBML document reads it), the record, and that the mode
leaves the seeded random order of simultaneous events alone: the suite's
``RandomEventExecution`` cases assume a random choice, which is BNGsim's
default. The mode also refuses every ``AlgebraicRule``, including the empty
no-MathML form that is otherwise a no-op, so the suite's tag-level unsupported
declaration matches the loader and the official runner reports ``Unsupported``
rather than ``CannotSolve``.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import _sbml_loader

SI = 6.02214076e23
SPEC = 6.02214179e23
ENV = "BNGSIM_SBML_TEST_SUITE"

_HDR = '<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">'
_MATH = '<math xmlns="http://www.w3.org/1998/Math/MathML">'
_AVO = (
    '<csymbol encoding="text" '
    'definitionURL="http://www.sbml.org/sbml/symbols/avogadro">avogadro</csymbol>'
)
_TIME = (
    '<csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time">time</csymbol>'
)

#: ``p = avogadro`` at load (the numeric fold) and ``dx/dt = avogadro * 1e-24``
#: (the expression the integrator reads): x(1) is 0.602214076 or 0.602214179.
AVOGADRO_SBML = (
    f'{_HDR}<model id="m"><listOfParameters>'
    '<parameter id="p" constant="true"/>'
    '<parameter id="x" value="0" constant="false"/>'
    "</listOfParameters><listOfInitialAssignments>"
    f'<initialAssignment symbol="p">{_MATH}{_AVO}</math></initialAssignment>'
    "</listOfInitialAssignments><listOfRules>"
    f'<rateRule variable="x">{_MATH}<apply><times/>{_AVO}<cn>1e-24</cn></apply>'
    "</math></rateRule>"
    "</listOfRules></model></sbml>"
)

#: ``0 = ∅``: no constraint at all. bngsim loads it as a no-op in its own
#: conventions; the suite's conventions refuse it because the manifest declares
#: the whole ``AlgebraicRule`` tag unsupported.
EMPTY_ALGEBRAIC_RULE = (
    f'{_HDR}<model id="m"><listOfParameters>'
    '<parameter id="p" value="3" constant="false"/>'
    "</listOfParameters><listOfRules>"
    "<algebraicRule/>"
    "</listOfRules></model></sbml>"
)


def _tie_event(eid: str, var: str) -> str:
    """One of two events that fire together every 0.01 at priority 1, each
    disabling the other (suite case 00952's pair): which one fires is the draw."""
    return (
        f'<event id="{eid}" useValuesFromTriggerTime="true">'
        f'<trigger initialValue="true" persistent="false">{_MATH}'
        f"<apply><geq/><apply><minus/>{_TIME}<ci>reset</ci></apply><cn>0.01</cn></apply>"
        "</math></trigger>"
        f'<priority>{_MATH}<cn type="integer">1</cn></math></priority>'
        "<listOfEventAssignments>"
        f'<eventAssignment variable="reset">{_MATH}{_TIME}</math></eventAssignment>'
        f'<eventAssignment variable="{var}">{_MATH}'
        f"<apply><plus/><ci>{var}</ci><cn>1</cn></apply></math></eventAssignment>"
        "</listOfEventAssignments></event>"
    )


TIE_SBML = (
    f'{_HDR}<model id="tie"><listOfParameters>'
    '<parameter id="Q" value="0" constant="false"/>'
    '<parameter id="R" value="0" constant="false"/>'
    '<parameter id="reset" value="0" constant="false"/>'
    "</listOfParameters><listOfEvents>"
    f"{_tie_event('Qinc', 'Q')}{_tie_event('Rinc', 'R')}"
    "</listOfEvents></model></sbml>"
)


@pytest.fixture(autouse=True)
def _no_mode_in_the_environment(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)


def _x_at_1(model: bngsim.Model) -> float:
    r = bngsim.Simulator(model, method="ode").run(
        t_span=(0, 1), n_points=2, rtol=1e-12, atol=1e-14
    )
    return float(r.species["x"][-1])


# ─── The two values ──────────────────────────────────────────────────────────


def test_the_two_values_of_the_constant():
    assert _sbml_loader._AVOGADRO == SI
    assert _sbml_loader._AVOGADRO_SBML_SPEC == SPEC


def test_by_default_avogadro_is_the_si_value():
    m = bngsim.Model.from_sbml_string(AVOGADRO_SBML)
    assert m.get_param("p") == SI
    assert _x_at_1(m) == pytest.approx(SI * 1e-24, rel=1e-10)
    assert "sbml_test_suite" not in m.describe()["source"]


def test_in_the_suites_conventions_avogadro_is_the_specs_value():
    m = bngsim.Model.from_sbml_string(AVOGADRO_SBML, sbml_test_suite=True)
    assert m.get_param("p") == SPEC
    assert _x_at_1(m) == pytest.approx(SPEC * 1e-24, rel=1e-10)
    # The two differ by 1.7e-7 of the value, far more than the run's error.
    assert abs(SPEC - SI) / SI == pytest.approx(1.71e-7, rel=1e-2)


def test_a_file_load_takes_the_option_too(tmp_path):
    path = tmp_path / "avogadro.xml"
    path.write_text(AVOGADRO_SBML)
    assert bngsim.Model.from_sbml(path).get_param("p") == SI
    assert bngsim.Model.from_sbml(path, sbml_test_suite=True).get_param("p") == SPEC
    # Model.load reads the variable, as every SBML load does.
    assert bngsim.Model.load(path).get_param("p") == SI


def test_the_bngl_constant_stays_the_si_value(tmp_path, monkeypatch):
    # No SBML document reads _NA, so the suite's conventions leave it alone; and
    # _R = _NA * _kB holds for the SI values only.
    net = tmp_path / "na.net"
    net.write_text(
        "begin parameters\n    1 NA _NA\n    2 R _NA*_kB\nend parameters\n"
        "begin species\n    1 A() 1\nend species\nbegin reactions\nend reactions\n"
    )
    for value in ("0", "1"):
        monkeypatch.setenv(ENV, value)
        m = bngsim.Model.from_net(net)
        assert m.get_param("NA") == SI
        assert m.get_param("R") == pytest.approx(8.314462618153241, rel=1e-15)
        assert "sbml_test_suite" not in m.describe()["source"]


# ─── The environment variable ────────────────────────────────────────────────


@pytest.mark.parametrize(("value", "expected"), [("1", SPEC), ("0", SI), ("", SI)])
def test_the_variable_sets_the_mode_where_the_call_does_not(monkeypatch, value, expected):
    monkeypatch.setenv(ENV, value)
    m = bngsim.Model.from_sbml_string(AVOGADRO_SBML)
    assert m.get_param("p") == expected
    assert m.describe()["source"].get("sbml_test_suite") is (True if expected == SPEC else None)


def test_the_keyword_wins_over_the_variable(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    assert bngsim.Model.from_sbml_string(AVOGADRO_SBML, sbml_test_suite=False).get_param("p") == SI
    monkeypatch.setenv(ENV, "0")
    assert (
        bngsim.Model.from_sbml_string(AVOGADRO_SBML, sbml_test_suite=True).get_param("p") == SPEC
    )


@pytest.mark.parametrize("value", ["yes", "true", "2", "on"])
def test_another_value_of_the_variable_is_refused(monkeypatch, value):
    monkeypatch.setenv(ENV, value)
    with pytest.raises(bngsim.UsageError, match=ENV) as info:
        bngsim.Model.from_sbml_string(AVOGADRO_SBML)
    assert info.value.details == {"variable": ENV, "value": value}


def test_a_keyword_that_is_not_a_bool_is_refused():
    with pytest.raises(TypeError, match="sbml_test_suite"):
        bngsim.Model.from_sbml_string(AVOGADRO_SBML, sbml_test_suite=1)


# ─── The empty algebraic rule ────────────────────────────────────────────────


def test_an_empty_algebraic_rule_is_a_noop_except_in_the_suites_conventions():
    # Default: no constraint, so the parameter simply holds its value.
    m = bngsim.Model.from_sbml_string(EMPTY_ALGEBRAIC_RULE)
    assert m.get_param("p") == 3
    # Suite conventions: the tag is declared unsupported as a whole, so the
    # loader refuses even this no-op. The official runner then says Unsupported
    # rather than CannotSolve.
    with pytest.raises(bngsim.ModelError, match="AlgebraicRule") as info:
        bngsim.Model.from_sbml_string(EMPTY_ALGEBRAIC_RULE, sbml_test_suite=True)
    assert info.value.code == "model.unsupported_construct"
    assert "empty algebraicRule" in info.value.details["constructs"][0]["where"]


def test_the_variable_refuses_an_empty_algebraic_rule_too(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    with pytest.raises(bngsim.ModelError, match="AlgebraicRule"):
        bngsim.Model.from_sbml_string(EMPTY_ALGEBRAIC_RULE)


# ─── What records the mode ───────────────────────────────────────────────────


def test_the_model_its_runs_and_their_files_say_so(tmp_path):
    m = bngsim.Model.from_sbml_string(AVOGADRO_SBML, sbml_test_suite=True)
    assert m.describe()["source"]["sbml_test_suite"] is True
    assert "SBML Test Suite's conventions" in str(m.describe())
    r = bngsim.Simulator(m, method="ode").run(t_span=(0, 1), n_points=3)
    assert r.record["model"]["sbml_test_suite"] is True
    out = tmp_path / "run.npz"
    r.save(out)
    with np.load(out) as saved:
        assert json.loads(str(saved["record"]))["model"]["sbml_test_suite"] is True


def test_a_default_run_records_nothing_new():
    m = bngsim.Model.from_sbml_string(AVOGADRO_SBML)
    r = bngsim.Simulator(m, method="ode").run(t_span=(0, 1), n_points=3)
    assert "sbml_test_suite" not in r.record["model"]
    assert "SBML Test Suite" not in str(m.describe())


@pytest.mark.parametrize("mode", [False, True])
def test_a_rerun_loads_in_the_conventions_its_run_did(monkeypatch, mode):
    m = bngsim.Model.from_sbml_string(AVOGADRO_SBML, sbml_test_suite=mode)
    r = bngsim.Simulator(m, method="ode").run(t_span=(0, 1), n_points=3)
    # Whatever the variable says when the run is made again.
    monkeypatch.setenv(ENV, "0" if mode else "1")
    again = r.rerun()
    assert np.array_equal(again.species["x"], r.species["x"])
    assert again.record["model"].get("sbml_test_suite") == r.record["model"].get("sbml_test_suite")


def test_an_antimony_load_keeps_the_mark():
    pytest.importorskip("antimony")
    text = "x' = 1\nx = 0\n"
    assert "sbml_test_suite" not in bngsim.Model.from_antimony_string(text).describe()["source"]
    src = bngsim.Model.from_antimony_string(text, sbml_test_suite=True).describe()["source"]
    assert src["format"] == "antimony"
    assert src["sbml_test_suite"] is True


# ─── Simultaneous events ─────────────────────────────────────────────────────


@pytest.mark.parametrize("seed", [None, 7])
def test_the_mode_leaves_the_event_order_alone(seed):
    kw = {} if seed is None else {"seed": seed}
    runs = []
    for mode in (False, True):
        m = bngsim.Model.from_sbml_string(TIE_SBML, sbml_test_suite=mode)
        r = bngsim.Simulator(m, method="ode").run(t_span=(0, 1), n_points=11, **kw)
        runs.append((r.seed, np.asarray(r.observables["Q"]), np.asarray(r.observables["R"])))
    (seed0, q0, r0), (seed1, q1, r1) = runs
    assert seed0 == seed1
    assert np.array_equal(q0, q1) and np.array_equal(r0, r1)
    # It is a draw: neither event won every tie.
    assert 0 < q0[-1] < q0[-1] + r0[-1]


def test_the_event_order_is_a_draw_the_seed_moves():
    m = bngsim.Model.from_sbml_string(TIE_SBML, sbml_test_suite=True)
    q = {
        seed: np.asarray(
            bngsim.Simulator(m.clone(), method="ode")
            .run(t_span=(0, 1), n_points=11, seed=seed)
            .observables["Q"]
        )
        for seed in (1, 2)
    }
    assert not np.array_equal(q[1], q[2])


# ─── The command ─────────────────────────────────────────────────────────────


def _bngsim(*args: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    import os

    full = {k: v for k, v in os.environ.items() if k != ENV}
    full.update(env or {})
    return subprocess.run(
        [sys.executable, "-m", "bngsim", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
        env=full,
    )


@pytest.fixture
def sbml_file(tmp_path: Path) -> str:
    path = tmp_path / "avogadro.xml"
    path.write_text(AVOGADRO_SBML)
    return str(path)


@pytest.mark.parametrize(
    "args",
    [
        ("--sbml-test-suite", "run"),
        ("run", "--sbml-test-suite"),
    ],
)
def test_the_command_takes_the_flag_before_or_after_the_command(sbml_file, args):
    run = _bngsim(*args, sbml_file, "--t-end", "1", "--n-points", "2", "--json")
    assert run.returncode == 0, run.stderr
    d = json.loads(run.stdout)
    assert d["record"]["model"]["sbml_test_suite"] is True
    assert d["record"]["run"]["parameters"]["p"] == SPEC


def test_the_command_runs_in_bngsims_conventions_without_it(sbml_file):
    run = _bngsim("run", sbml_file, "--t-end", "1", "--n-points", "2", "--json")
    assert run.returncode == 0, run.stderr
    d = json.loads(run.stdout)
    assert "sbml_test_suite" not in d["record"]["model"]
    assert d["record"]["run"]["parameters"]["p"] == SI


def test_the_command_refuses_an_empty_algebraic_rule_in_suite_mode(tmp_path):
    path = tmp_path / "empty-algebraic.xml"
    path.write_text(EMPTY_ALGEBRAIC_RULE)
    run = _bngsim("--sbml-test-suite", "inspect", str(path), "--json")
    assert run.returncode == 3, run.stderr
    error = json.loads(run.stderr)
    assert error["code"] == "model.unsupported_construct"
    assert [c["construct"] for c in error["details"]["constructs"]] == ["AlgebraicRule"]
    assert "empty algebraicRule" in error["details"]["constructs"][0]["where"]


def test_inspect_says_so(sbml_file):
    run = _bngsim("--sbml-test-suite", "inspect", sbml_file)
    assert run.returncode == 0, run.stderr
    assert "SBML Test Suite's conventions" in run.stdout


@pytest.mark.parametrize("command", [("doctor",), ("examples",), ("guide",)])
def test_a_command_that_loads_no_model_refuses_the_flag(command):
    run = _bngsim("--sbml-test-suite", *command, "--json")
    assert run.returncode == 2, run.stderr
    assert run.stdout == ""
    error = json.loads(run.stderr)
    assert "--sbml-test-suite" in error["message"]


def test_a_network_refuses_the_flag(tmp_path):
    net = tmp_path / "a.net"
    net.write_text(
        "begin parameters\n    1 k 1\nend parameters\n"
        "begin species\n    1 A() 1\nend species\n"
        "begin reactions\n    1 1 0 k\nend reactions\n"
    )
    run = _bngsim("--sbml-test-suite", "run", str(net), "--t-end", "1", "--json")
    assert run.returncode == 2, run.stderr
    error = json.loads(run.stderr)
    assert error["code"] == "usage.invalid_argument"
    assert error["details"]["argument"] == "--sbml-test-suite"


def test_the_flag_leaves_the_variable_as_it_found_it(sbml_file, monkeypatch):
    import os

    from bngsim import _cli

    assert _cli.main(["--sbml-test-suite", "inspect", sbml_file, "--json"]) == 0
    assert ENV not in os.environ
    monkeypatch.setenv(ENV, "0")
    assert _cli.main(["--sbml-test-suite", "inspect", sbml_file, "--json"]) == 0
    assert os.environ[ENV] == "0"


# ─── The test runner's scripts ───────────────────────────────────────────────


def _testrunner() -> Path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _source_root import bngsim_source_root

    root = bngsim_source_root()
    runner = None if root is None else root / "benchmarks/suites/sbml_test_suite/testrunner"
    if runner is None or not (runner / "score.py").is_file():
        pytest.skip("benchmarks/suites/sbml_test_suite is not in this checkout")
    return runner


@pytest.fixture
def one_case_suite(tmp_path: Path) -> Path:
    """A suite of one case in the suite's layout, graded as 01323 is: its
    reference reads avogadro as the spec does, to a tolerance the SI value
    misses by far."""
    case = tmp_path / "suite" / "00001"
    case.mkdir(parents=True)
    (case / "00001-sbml-l3v2.xml").write_text(AVOGADRO_SBML)
    (case / "00001-model.m").write_text(
        "componentTags: CSymbolAvogadro, InitialAssignment, Parameter, RateRule\n"
        "testTags: NonConstantParameter\ntestType: TimeCourse\n"
    )
    (case / "00001-settings.txt").write_text(
        "start: 0\nduration: 1\nsteps: 2\nvariables: x\n"
        "absolute: 1e-15\nrelative: 1e-9\namount:\nconcentration:\n"
    )
    rows = "".join(f"{t},{SPEC * 1e-24 * t!r}\n" for t in (0.0, 0.5, 1.0))
    (case / "00001-results.csv").write_text("time,x\n" + rows)
    return case.parent


@pytest.fixture
def empty_algebraic_suite(tmp_path: Path) -> Path:
    """Case 01244 in miniature: the empty rule is a no-op, but its
    ``AlgebraicRule`` tag is declared unsupported."""
    case = tmp_path / "suite" / "01244"
    case.mkdir(parents=True)
    (case / "01244-sbml-l3v2.xml").write_text(EMPTY_ALGEBRAIC_RULE)
    (case / "01244-model.m").write_text(
        "componentTags: AlgebraicRule, Parameter\ntestTags: NoMathML\ntestType: TimeCourse\n"
    )
    (case / "01244-settings.txt").write_text(
        "start: 0\nduration: 10\nsteps: 2\nvariables: p\n"
        "absolute: 1e-12\nrelative: 1e-12\namount:\nconcentration:\n"
    )
    (case / "01244-results.csv").write_text("time,p\n0,3\n5,3\n10,3\n")
    return case.parent


def _script(runner: Path, name: str, *args: str) -> subprocess.CompletedProcess:
    import os

    env = {k: v for k, v in os.environ.items() if k != ENV}
    return subprocess.run(
        [sys.executable, str(runner / name), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
        env=env,
    )


@pytest.mark.parametrize(("flag", "outcome"), [((), "NoMatch"), (("--sbml-test-suite",), "Match")])
def test_score_grades_in_the_conventions_it_names(one_case_suite, tmp_path, flag, outcome):
    runner = _testrunner()
    out = tmp_path / "score.json"
    run = _script(
        runner, "score.py", "--suite-dir", str(one_case_suite), "--json", str(out), *flag
    )
    assert run.returncode == 0, run.stderr
    d = json.loads(out.read_text())
    assert d["sbml_test_suite"] is bool(flag)
    assert d["counts"] == {outcome: 1}
    assert ("SBML Test Suite (avogadro = 6.02214179e23)" in run.stdout) is bool(flag)


@pytest.mark.parametrize(
    ("flag", "outcome"),
    [((), "CannotSolve"), (("--sbml-test-suite",), "Unsupported")],
)
def test_score_refuses_an_empty_algebraic_rule_in_the_suites_conventions(
    empty_algebraic_suite, tmp_path, flag, outcome
):
    """The one case the official runner cannot classify from the manifest
    alone: in bngsim's own conventions the empty rule is a no-op and its CSV is
    set aside as CannotSolve; in the suite's conventions the loader refuses it,
    so no CSV is written and the declared AlgebraicRule tag makes it
    Unsupported."""
    runner = _testrunner()
    out = tmp_path / "score.json"
    run = _script(
        runner,
        "score.py",
        "--suite-dir",
        str(empty_algebraic_suite),
        "--json",
        str(out),
        *flag,
    )
    assert run.returncode == 0, run.stderr
    d = json.loads(out.read_text())
    assert d["sbml_test_suite"] is bool(flag)
    assert d["counts"] == {outcome: 1}


@pytest.mark.parametrize("flag", [(), ("--sbml-test-suite",)])
def test_export_writes_the_conventions_it_used(one_case_suite, tmp_path, flag):
    runner = _testrunner()
    out = tmp_path / "export"
    run = _script(
        runner,
        "export_results.py",
        "--suite-dir",
        str(one_case_suite),
        "--out-dir",
        str(out),
        "--no-zip",
        *flag,
    )
    assert run.returncode == 0, run.stderr
    summary = json.loads((out / "_export_summary.json").read_text())
    assert summary["sbml_test_suite"] is bool(flag)
    assert summary["written"] == ["00001"]
    assert ("SBML Test Suite conventions" in run.stdout) is bool(flag)
    last = (out / "00001.csv").read_text().splitlines()[-1].split(",")
    assert float(last[1]) == pytest.approx((SPEC if flag else SI) * 1e-24, rel=1e-10)


# ─── What follows the run's conventions, and what says so (issue #2196) ──────

#: S = avogadro*1e-23 at the start, decaying at k = 0.5: it starts at 6.02214076
#: or 6.02214179.
START_SBML = (
    f'{_HDR}<model id="m"><listOfCompartments>'
    '<compartment id="C" size="1" constant="true"/></listOfCompartments><listOfSpecies>'
    '<species id="S" compartment="C" initialAmount="0" hasOnlySubstanceUnits="false" '
    'boundaryCondition="false" constant="false"/></listOfSpecies><listOfParameters>'
    '<parameter id="k" value="0.5" constant="true"/></listOfParameters>'
    '<listOfInitialAssignments><initialAssignment symbol="S">'
    f"{_MATH}<apply><times/>{_AVO}<cn>1e-23</cn></apply></math></initialAssignment>"
    "</listOfInitialAssignments><listOfReactions>"
    '<reaction id="R" reversible="false"><listOfReactants>'
    '<speciesReference species="S" stoichiometry="1" constant="true"/></listOfReactants>'
    f"<kineticLaw>{_MATH}<apply><times/><ci>k</ci><ci>S</ci><ci>C</ci></apply></math>"
    "</kineticLaw></reaction></listOfReactions></model></sbml>"
)


@pytest.mark.parametrize(
    ("xml", "load_env", "keyword", "check_env"),
    [
        (START_SBML, None, True, None),  # the keyword, checked with no variable
        (START_SBML, None, None, "1"),  # a default load, checked with it at 1
        (START_SBML, "1", None, None),  # loaded under the variable, checked without
        (AVOGADRO_SBML, None, True, None),  # a parameter folded from avogadro
    ],
    ids=["keyword", "default-checked-at-1", "variable-checked-without", "parameter"],
)
def test_another_engine_reloads_the_file_in_the_runs_conventions(
    tmp_path, monkeypatch, xml, load_env, keyword, check_env
):
    """Result.check's second_engine and AMICI checks load the file again to
    see that the run started from it. That load followed the variable as it
    stood at the check, and the run's start or a parameter folded from avogadro
    then differed from the file's, so the check skipped, saying the run had not
    started from the file's initial state."""
    from bngsim import _check

    path = tmp_path / "m.xml"
    path.write_text(xml)
    if load_env is not None:
        monkeypatch.setenv(ENV, load_env)
    model = bngsim.Model.from_sbml(str(path), sbml_test_suite=keyword)
    r = bngsim.Simulator(model, method="ode").run(t_span=(0, 1), n_points=3)
    monkeypatch.delenv(ENV, raising=False)
    if check_env is not None:
        monkeypatch.setenv(ENV, check_env)
    run = _check.file_run(_check._Context(r, r.record, None), "second_engine", "libRoadRunner")
    assert isinstance(run, _check.FileRun), run


def test_the_second_engine_check_passes_in_the_suites_conventions(tmp_path):
    pytest.importorskip("roadrunner")
    path = tmp_path / "m.xml"
    path.write_text(START_SBML)
    model = bngsim.Model.from_sbml(str(path), sbml_test_suite=True)
    r = bngsim.Simulator(model, method="ode").run(t_span=(0, 1), n_points=11)
    v = r.check(["second_engine"])["checks"][0]
    assert v["status"] == "pass", v


def _suite_runner(runner: Path, suite: Path, results: Path, *args: str, env_value=None):
    import os

    env = {k: v for k, v in os.environ.items() if k != ENV}
    env["SBML_TEST_SUITE_DIR"] = str(suite)
    if env_value is not None:
        env[ENV] = env_value
    return subprocess.run(
        [
            sys.executable,
            str(runner.parent / "run.py"),
            "--mode",
            "correctness",
            "--engines",
            "bngsim",
            "--results-dir",
            str(results),
            *args,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
        env=env,
    )


@pytest.mark.parametrize(
    ("args", "env_value", "suite_mode", "status"),
    [
        ((), None, False, "value_mismatch"),
        (("--sbml-test-suite",), None, True, "pass"),
        ((), "1", True, "pass"),
    ],
    ids=["own", "flag", "variable"],
)
def test_the_harness_says_which_conventions_it_graded_in(
    one_case_suite, tmp_path, args, env_value, suite_mode, status
):
    """run.py followed the variable case by case and its results did not say
    so: the same case was value_mismatch with it unset and pass with it at 1."""
    runner = _testrunner()
    run = _suite_runner(runner, one_case_suite, tmp_path / "out", *args, env_value=env_value)
    assert run.returncode == 0, run.stdout + run.stderr
    d = json.loads((tmp_path / "out" / "sbml_test_suite_results.json").read_text())
    assert d["sbml_test_suite"] is suite_mode
    assert d["cases"][0]["bngsim_status"] == status
    assert ("6.02214179e23" in run.stdout) is suite_mode


@pytest.mark.parametrize(
    ("args", "status"),
    [((), "pass"), (("--sbml-test-suite",), "load_fail")],
    ids=["own", "suite"],
)
def test_the_fair_harness_refuses_an_empty_algebraic_rule_in_the_suites_conventions(
    empty_algebraic_suite, tmp_path, args, status
):
    runner = _testrunner()
    run = _suite_runner(runner, empty_algebraic_suite, tmp_path / "out", *args)
    assert run.returncode == 0, run.stdout + run.stderr
    d = json.loads((tmp_path / "out" / "sbml_test_suite_results.json").read_text())
    assert d["cases"][0]["bngsim_status"] == status


def test_the_harness_refuses_a_value_of_the_variable_bngsim_does_not_take(
    one_case_suite, tmp_path
):
    runner = _testrunner()
    run = _suite_runner(runner, one_case_suite, tmp_path / "out", env_value="true")
    assert run.returncode == 2
    assert f"{ENV}='true'" in run.stdout


def test_the_wrapper_refuses_a_value_of_the_variable_bngsim_does_not_take(
    one_case_suite, tmp_path
):
    """The official runner's wrapper failed every case closed instead: no CSV,
    exit 0 and nothing said, so the runner showed the whole suite failed with
    no hint why."""
    import os

    runner = _testrunner()
    out = tmp_path / "out"
    out.mkdir()
    for value, code in (("true", 2), ("1", 0)):
        run = subprocess.run(
            [sys.executable, str(runner / "bngsim_wrapper.py"), str(one_case_suite)]
            + ["00001", str(out), "3", "2"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=300,
            env={**os.environ, ENV: value},
        )
        assert run.returncode == code, run.stderr
        assert (f"{ENV}='true'" in run.stderr) is (code == 2)
        assert (out / "00001.csv").is_file() is (code == 0)


#: S decays at k from 1; at t = 5 an event sets it to avogadro*1e-24.
EVENT_SBML = (
    f'{_HDR}<model id="m"><listOfCompartments><compartment id="C" size="1" '
    'spatialDimensions="3" constant="true"/></listOfCompartments><listOfSpecies>'
    '<species id="S" compartment="C" initialConcentration="1" hasOnlySubstanceUnits="false" '
    'boundaryCondition="false" constant="false"/></listOfSpecies><listOfParameters>'
    '<parameter id="k" value="0.1" constant="true"/></listOfParameters><listOfReactions>'
    '<reaction id="R1" reversible="false"><listOfReactants>'
    '<speciesReference species="S" stoichiometry="1" constant="true"/></listOfReactants>'
    f"<kineticLaw>{_MATH}<apply><times/><ci>k</ci><ci>S</ci><ci>C</ci></apply></math>"
    '</kineticLaw></reaction></listOfReactions><listOfEvents><event id="E" '
    'useValuesFromTriggerTime="true"><trigger initialValue="false" persistent="true">'
    f"{_MATH}<apply><geq/>{_TIME}<cn>5</cn></apply></math></trigger>"
    '<listOfEventAssignments><eventAssignment variable="S">'
    f"{_MATH}<apply><times/>{_AVO}<cn>1e-24</cn></apply></math></eventAssignment>"
    "</listOfEventAssignments></event></listOfEvents></model></sbml>"
)


@pytest.mark.parametrize("value", [None, "1"])
def test_a_converted_event_writes_the_value_the_model_ran(tmp_path, monkeypatch, value):
    """Under the variable the converter wrote the SI value for avogadro in an
    event's value, setConcentration 0.602214076, while the model it converted
    set S to 0.602214179."""
    from bngsim.convert import sbml_to_bngl

    if value is not None:
        monkeypatch.setenv(ENV, value)
    path = tmp_path / "ev.xml"
    path.write_text(EVENT_SBML)
    ran = bngsim.Simulator(bngsim.Model.from_sbml(str(path)), method="ode").run(
        t_span=(0, 10), n_points=11
    )
    dose = float(ran.species["S"][5])
    assert dose == pytest.approx((SPEC if value else SI) * 1e-24, rel=1e-12)
    text = sbml_to_bngl(path, strict=False, t_span=(0, 10), n_points=11).output_text
    assert f'setConcentration("@comp1:S()",{dose!r})' in text
    assert f"atol=>{dose * 1e-8!r}" in text


def test_the_harness_says_nothing_of_bngsims_conventions_where_bngsim_did_not_run(
    one_case_suite, tmp_path
):
    import os

    runner = _testrunner()
    env = {k: v for k, v in os.environ.items() if k != ENV}
    env["SBML_TEST_SUITE_DIR"] = str(one_case_suite)
    run = subprocess.run(
        [sys.executable, str(runner.parent / "run.py"), "--mode", "correctness"]
        + ["--engines", "rr", "--sbml-test-suite", "--results-dir", str(tmp_path / "out")],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
        env=env,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    d = json.loads((tmp_path / "out" / "sbml_test_suite_results.json").read_text())
    assert d["sbml_test_suite"] is None
    assert "conventions" not in (tmp_path / "out" / "sbml_test_suite_results.md").read_text()


@pytest.mark.parametrize(("value", "status"), [(None, "value_mismatch"), ("1", "pass")])
def test_the_older_harness_follows_the_variable_and_says_so(
    one_case_suite, tmp_path, value, status
):
    """harness/sbml_test_suite/run_sbml_test_suite.py grades through run.py's
    run_case, whose mode is now passed to it rather than read from the
    variable case by case."""
    import os

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _source_root import bngsim_source_root

    root = bngsim_source_root()
    script = None if root is None else root / "harness/sbml_test_suite/run_sbml_test_suite.py"
    if script is None or not script.is_file():
        pytest.skip("harness/sbml_test_suite is not in this checkout")
    env = {k: v for k, v in os.environ.items() if k != ENV}
    env["SBML_TEST_SUITE_DIR"] = str(one_case_suite)
    if value is not None:
        env[ENV] = value
    out = tmp_path / "results.json"
    run = subprocess.run(
        [sys.executable, str(script), "--output", str(out)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=300,
        env=env,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    d = json.loads(out.read_text())
    assert d["sbml_test_suite"] is (value == "1")
    assert d["cases"][0]["status"] == status
