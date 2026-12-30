"""``Result.rerun()`` (issue #1703): the run a result records, made again.

A rerun builds the model from the recorded source and gives it the recorded
start, so the oracle here is the original run itself: an ODE run must come back
bit for bit, and a stochastic one too, on this build. Each case is a way a run
can start or be set up that the record has to carry for that to hold: a live
state after a ``set_param``, a delayed event still pending, each kind of
absolute tolerance, a Jacobian retried on a difference quotient, a batch row, a
replicate, a scan point, a ``run_until`` step. Where the record cannot promise
the same run, the rerun has to refuse with a code, not run something else.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import ExactAtol, Model, Result, Simulator, TrackingAtol
from bngsim._exceptions import ModelError, UsageError
from bngsim.convert._bng2 import find_bng2

NET = """\
begin parameters
    1 kf 0.5
    2 kr 0.25
    3 A0 100
end parameters
begin species
    1 A() A0
    2 B() 0
end species
begin reactions
    1 1 2 kf
    2 2 1 kr
end reactions
begin groups
    1 Atot 1
    2 Btot 2
end groups
"""

# B jumps to 100 one time unit after t = 0.5: a run over (0, 1) leaves the
# execution pending, and the run that continues from t = 1 applies it at 1.5.
DELAYED = """
model delayed
  J1: A -> B; k*A
  E1: at 1 after (time >= 0.5): B = 100
  k = 0.3
  A = 10
  B = 0
end
"""

# S empties at t = 2, where d/dS sqrt(S) is infinite: the analytical attempt
# fails and the run is made again on a difference quotient (GH #176, #867).
SINK = """
model sink
  J1: S -> ; k*sqrt(S)
  k = 1
  S = 1
end
"""


@pytest.fixture
def net_path(tmp_path: Path) -> Path:
    path = tmp_path / "ab.net"
    path.write_text(NET, encoding="utf-8")
    return path


def _same(a: Result, b: Result) -> None:
    """*b* holds *a*'s numbers, bit for bit."""
    np.testing.assert_array_equal(b.time, a.time)
    np.testing.assert_array_equal(np.asarray(b.species), np.asarray(a.species))
    np.testing.assert_array_equal(np.asarray(b.observables), np.asarray(a.observables))


# ─── The same numbers ──────────────────────────────────────────────────


def test_a_run_from_a_live_state_after_a_set_param_comes_back_bit_for_bit(
    net_path: Path,
) -> None:
    model = Model.from_net(net_path)
    sim = Simulator(model)
    model.set_param("kf", 0.9)
    sim.run(t_span=(0, 3), n_points=4)
    first = sim.run(t_span=(3, 8), n_points=11, start="live", rtol=1e-9)
    again = first.rerun()
    _same(first, again)
    assert again.record["run"]["parameters"] == first.record["run"]["parameters"]
    assert again.record["run"]["start_state_sha256"] == first.start_state_sha256
    assert again.notices == []


def test_the_model_the_run_used_is_neither_read_nor_changed(net_path: Path) -> None:
    """A rerun inherits nothing a later run left behind (issue #1701), and
    leaves the model a session is using as it was."""
    model = Model.from_net(net_path)
    sim = Simulator(model)
    first = sim.run(t_span=(0, 5), n_points=6)
    model.set_param("kf", 7.0)
    sim.run(t_span=(5, 9), n_points=3)
    state, kf = model.get_state(), model.get_param("kf")

    _same(first, first.rerun())
    np.testing.assert_array_equal(model.get_state(), state)
    assert model.get_param("kf") == kf
    # And the Simulator's next run continues from where it was.
    assert sim.run(t_span=(9, 10), n_points=2).started_from == "live"


def test_a_delayed_event_pending_at_the_start_is_carried() -> None:
    """The second run starts with B's jump pending at t = 1.5. A rerun from the
    state alone would never apply it."""
    sim = Simulator(Model.from_antimony_string(DELAYED))
    sim.run(t_span=(0, 1), n_points=3)
    second = sim.run(t_span=(1, 3), n_points=5)
    carry = second.record["run"]["start_carry"]
    assert carry == {
        "events": {
            "t": 1.0,
            "triggers": [True],
            "pending": [{"event": 0, "apply_time": 1.5, "values": [100.0]}],
        },
        "ssa_counts": False,
    }
    assert second.observables["B"][-1] > 100
    _same(second, second.rerun())
    # The record of a fresh start holds no carry.
    first = Simulator(Model.from_antimony_string(DELAYED)).run(t_span=(0, 1), n_points=2)
    assert first.record["run"]["start_carry"] is None


@pytest.mark.parametrize("method", ["ssa", "psa"])
def test_a_stochastic_run_comes_back_with_its_seed(net_path: Path, method: str) -> None:
    kw = {"poplevel": 20} if method == "psa" else {}
    sim = Simulator(Model.from_net(net_path), method=method, **kw)
    sim.run(t_span=(0, 2), n_points=3)
    second = sim.run(t_span=(2, 6), n_points=9)
    _same(second, second.rerun())
    other = second.rerun(seed=second.seed + 1)
    assert not np.array_equal(np.asarray(other.species), np.asarray(second.species))
    assert other.record["run"]["rerun_of"]["changed"] == {"seed": second.seed + 1}


@pytest.mark.parametrize(
    "atol",
    [
        None,
        1e-6,
        "auto",
        "tracking",
        TrackingAtol(decades=4),
        ExactAtol(1e-9),
        [1e-7, 1e-9],
    ],
    ids=["default", "scalar", "auto", "tracking", "tracking4", "exact", "vector"],
)
def test_every_absolute_tolerance_is_given_back_as_it_was_applied(
    net_path: Path, atol: object
) -> None:
    """A scalar is read as a ceiling over the start's scales (#1420), and a
    tracking ceiling is made from the start: given again as the call gave it,
    either would be a second reading. The record's applied values go back."""
    model = Model.from_net(net_path)
    sim = Simulator(model)
    sim.run(t_span=(0, 1), n_points=2)
    model.set_concentration("B()", 1e-6)
    r = sim.run(t_span=(1, 6), n_points=6, rtol=1e-7, atol=atol)
    again = r.rerun()
    _same(r, again)
    assert again.record["run"]["atol"] == r.record["run"]["atol"]


def test_tolerances_set_on_the_simulator_and_sample_times(net_path: Path) -> None:
    sim = Simulator(Model.from_net(net_path))
    sim.set_tolerances(rtol=1e-9, atol=1e-11)
    r = sim.run(sample_times=[0.0, 0.3, 2.0, 5.0])
    again = r.rerun()
    _same(r, again)
    assert again.record["run"]["sample_times"] == [0.0, 0.3, 2.0, 5.0]


def test_a_steady_state_run_and_a_step_bound(net_path: Path) -> None:
    r = Simulator(Model.from_net(net_path)).run(t_span=(0, 500), n_points=4, steady_state=True)
    _same(r, r.rerun())
    r = Simulator(Model.from_net(net_path)).run(t_span=(0, 5), n_points=4, max_step=0.1)
    _same(r, r.rerun())


@pytest.mark.previous_engine
def test_a_run_made_without_the_models_own_step_bound_is_made_without_it() -> None:
    """A periodic schedule gives the model a step bound (GH #88) that a run
    takes unless it passes ``max_step <= 0``. The record says ``None`` for no
    bound, and a rerun that passed ``None`` on would take the model's."""
    sys.path.insert(0, str(Path(__file__).parent))
    from test_sbml_periodic_floor_dosing import _EQ_GATED_PULSE

    model = Model.from_sbml_string(_EQ_GATED_PULSE)
    assert model._periodic_disc_max_step is not None
    sim = Simulator(model)
    unbounded = sim.run(t_span=(0, 3), n_points=7, max_step=0)
    assert unbounded.record["run"]["max_step"] is None
    bounded = sim.run(t_span=(0, 3), n_points=7, start="initial")
    assert bounded.record["run"]["max_step"] == model._periodic_disc_max_step
    # The bound does not bind on this schedule, so the record tells them apart.
    again = unbounded.rerun()
    assert again.record["run"]["max_step"] is None
    _same(unbounded, again)
    assert bounded.rerun().record["run"]["max_step"] == model._periodic_disc_max_step


def test_the_jacobian_a_retried_run_used_is_the_one_used_again() -> None:
    """The run's analytical attempt failed and it was made again on a
    difference quotient; a rerun that tried the analytical one first would
    take another path. So would a later run, which kept the quotient."""
    sim = Simulator(Model.from_antimony_string(SINK))
    r = sim.run(t_span=(0, 40), n_points=5)
    assert r.record["backend"]["jacobian_retried"] is True
    again = r.rerun()
    _same(r, again)
    assert again.record["backend"]["jacobian"] == "difference_quotient"
    # On a difference quotient from the start, as the result it returned ran:
    # no analytical attempt to fail and retry.
    assert again.notices == []
    kept = sim.run(t_span=(0, 40), n_points=5, start="initial")
    _same(kept, kept.rerun())


_CC = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")


@pytest.mark.skipif(_CC is None, reason="no C compiler for codegen")
@pytest.mark.parametrize("method", ["ode", "ssa"])
def test_the_code_a_run_was_asked_for_is_asked_for_again(
    net_path: Path, method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under a size threshold set above it this model runs interpreted under
    "auto", and compiled by default (every model compiles, issue #2167). A run
    that compiled because it was asked to compiles again under the default
    threshold; one that ran interpreted under "auto" runs interpreted again
    where "auto" would now compile; and one asked not to compile does not,
    where "auto" would."""
    part = "rhs" if method == "ode" else "propensities"

    def check(r: Result, expect: str) -> None:
        assert r.record["backend"][part] == expect
        again = r.rerun()
        assert again.record["backend"][part] == expect
        assert again.notices == []
        _same(r, again)

    monkeypatch.delenv("BNGSIM_CODEGEN_THRESHOLD", raising=False)
    if method == "ode":
        compiled = Simulator(Model.from_net(net_path), codegen=True).run(t_span=(0, 5), n_points=4)
        assert compiled.record["backend"]["rhs"] != "interpreted"
        check(compiled, compiled.record["backend"]["rhs"])
    monkeypatch.setenv("BNGSIM_CODEGEN_THRESHOLD", "256")
    auto = Simulator(Model.from_net(net_path), method=method).run(t_span=(0, 5), n_points=4)
    monkeypatch.delenv("BNGSIM_CODEGEN_THRESHOLD", raising=False)
    if method == "ode":  # SSA compiles its propensities under "auto" at any size
        check(auto, "interpreted")
    off = Simulator(Model.from_net(net_path), method=method, codegen=False).run(
        t_span=(0, 5), n_points=4
    )
    check(off, "interpreted")


@pytest.mark.parametrize("solver", ["dense", "fd"])
def test_the_requested_linear_solver_and_jacobian(net_path: Path, solver: str) -> None:
    kw = {"force_dense_linear_solver": True} if solver == "dense" else {"jacobian": "fd"}
    r = Simulator(Model.from_net(net_path), **kw).run(t_span=(0, 5), n_points=4)
    again = r.rerun()
    _same(r, again)
    # All but what the Simulator was asked for codegen: a run interpreted
    # under "auto" is made again with codegen=False, to run interpreted again.
    then, now = r.record["backend"], again.record["backend"]
    assert {k: v for k, v in now.items() if k != "rhs_requested"} == {
        k: v for k, v in then.items() if k != "rhs_requested"
    }


def test_every_setting_off_its_default_is_given_back(net_path: Path) -> None:
    """Each a setting a rerun that took its default would make otherwise."""
    model = Model.from_net(net_path)
    sim = Simulator(
        model,
        sensitivity_params=["kf"],
        sensitivity_ic=["A()"],
        sensitivity_method="simultaneous",
        force_sparse_linear_solver=True,
    )
    r = sim.run(
        t_span=(0, 50),
        n_points=6,
        max_steps=777,
        # Under the 10 s floor below which the sanitizer job's
        # BNGSIM_TEST_TIMEOUT_SCALE leaves a timeout alone (conftest): a hang
        # guard it stretches is stretched again by the rerun, which passes the
        # stretched value back (#1816). The run takes milliseconds.
        timeout=9.0,
        steady_state=True,
        steady_state_tol=1e-5,
    )
    again = r.rerun()
    _same(r, again)
    np.testing.assert_array_equal(np.asarray(again.sensitivities), np.asarray(r.sensitivities))
    keep = (
        "max_steps",
        "timeout",
        "steady_state",
        "steady_state_tol",
        "sensitivity_params",
        "sensitivity_ic",
        "sensitivity_method",
    )
    assert {k: again.record["run"][k] for k in keep} == {k: r.record["run"][k] for k in keep}
    assert again.record["backend"]["linear_solver_requested"] == "sparse"
    assert again.record["run"]["start"] == "live"


def test_a_sensitivity_run_comes_back_with_its_sensitivities(net_path: Path) -> None:
    sim = Simulator(Model.from_net(net_path), sensitivity_params=["kf", "A0"])
    r = sim.run(t_span=(0, 5), n_points=4)
    again = r.rerun()
    _same(r, again)
    np.testing.assert_array_equal(np.asarray(again.sensitivities), np.asarray(r.sensitivities))


def test_rows_of_a_batch_replicates_and_a_scan_and_run_until_steps(net_path: Path) -> None:
    sim = Simulator(Model.from_net(net_path))
    for row in sim.run_batch((0, 5), 4, params=[{"kf": 0.2}, {"kf": 2.0}], squeeze=False):
        _same(row, row.rerun())
    for point in sim.parameter_scan("kf", [0.2, 2.0], t_span=(0, 5), n_points=4):
        _same(point, point.rerun())
    for step in [sim.run_until(t) for t in (1.0, 2.5)]:
        _same(step, step.rerun())
    ssa = Simulator(Model.from_net(net_path), method="ssa")
    for rep in ssa.run_replicates(2, t_span=(0, 5), n_points=4, squeeze=False):
        _same(rep, rep.rerun())


def test_a_model_from_text_reruns_and_so_does_its_saved_result(tmp_path: Path) -> None:
    """A model loaded from a string has no file: the text is kept, and a saved
    result keeps it too."""
    pytest.importorskip("h5py")
    sim = Simulator(Model.from_antimony_string(DELAYED))
    sim.run(t_span=(0, 1), n_points=2)
    second = sim.run(t_span=(1, 3), n_points=5)
    assert second.record["model"]["path"] is None
    _same(second, second.rerun())
    second.save(tmp_path / "r.h5")
    loaded = Result.load(tmp_path / "r.h5")
    _same(second, loaded.rerun())


def test_a_saved_result_of_a_file_model_reruns(net_path: Path, tmp_path: Path) -> None:
    pytest.importorskip("h5py")
    model = Model.from_net(net_path)
    sim = Simulator(model)
    model.set_param("kr", 0.1)
    sim.run(t_span=(0, 2), n_points=2)
    r = sim.run(t_span=(2, 7), n_points=6, atol="auto")
    r.save(tmp_path / "r.h5")
    _same(r, Result.load(tmp_path / "r.h5").rerun())


@pytest.mark.parametrize("from_text", [False, True], ids=["file", "text"])
def test_the_compartment_sizes_a_load_set_are_set_again(from_text: bool) -> None:
    """``compartment_sizes=`` at load scales the initial amounts: the source
    record keeps them, and the rebuild passes them back."""
    from bngsim.examples import path as example_path

    file = example_path("chain", "sbml")
    sizes = {"default_compartment": 3.0}
    model = (
        Model.from_sbml_string(file.read_text(), compartment_sizes=sizes)
        if from_text
        else Model.from_sbml(file, compartment_sizes=sizes)
    )
    r = Simulator(model).run(t_span=(0, 5), n_points=4)
    assert r.record["model"]["compartment_sizes"] == sizes
    again = r.rerun()
    _same(r, again)
    assert again.record["columns"]["compartments"]["default_compartment"]["size"] == 3.0


def test_a_derived_parameter_set_by_hand_is_set_again() -> None:
    """``k2 = 2*k`` follows ``k`` unless set itself; the rerun sets only what
    differs, the primary parameter first, so neither reading is lost."""
    text = "model p\n  J1: A -> B; k2*A\n  k = 0.5\n  k2 = 2*k\n  A = 10\nend\n"
    model = Model.from_antimony_string(text)
    model.set_param("k", 0.9)
    r = Simulator(model).run(t_span=(0, 3), n_points=4)
    _same(r, r.rerun())
    model.set_param("k2", 5.0)
    r = Simulator(model).run(t_span=(0, 3), n_points=4, start="initial")
    assert r.record["run"]["parameters"]["k2"] == 5.0
    _same(r, r.rerun())


# ─── Changing a setting ────────────────────────────────────────────────


def test_a_changed_setting_is_recorded_and_the_rest_are_kept(net_path: Path) -> None:
    r = Simulator(Model.from_net(net_path)).run(t_span=(0, 5), n_points=4, atol="auto")
    tight = r.rerun(rtol=1e-11)
    rec, run = r.record, tight.record["run"]
    assert run["rtol"] == 1e-11
    # The absolute tolerances the run was given, kept.
    assert run["atol"]["per_species"] == rec["run"]["atol"]["per_species"]
    expected = hashlib.sha256(
        json.dumps(rec, sort_keys=True, default=repr).encode("utf-8")
    ).hexdigest()
    assert run["rerun_of"] == {"record_sha256": expected, "changed": {"rtol": 1e-11}}
    assert r.record["run"]["rerun_of"] is None
    np.testing.assert_allclose(tight.species, r.species, rtol=1e-6)
    assert not np.array_equal(np.asarray(tight.species), np.asarray(r.species))


def test_a_new_method_drops_the_old_ones_settings(net_path: Path) -> None:
    r = Simulator(Model.from_net(net_path)).run(t_span=(0, 5), n_points=4)
    ssa = r.rerun(method="ssa", seed=3)
    run = ssa.record["run"]
    assert run["method"] == "ssa" and run["seed"] == 3
    assert run["rtol"] is None and run["atol"] is None
    assert run["rerun_of"]["changed"] == {"method": "ssa", "seed": 3}


def test_new_times(net_path: Path) -> None:
    r = Simulator(Model.from_net(net_path)).run(t_span=(0, 5), n_points=4)
    assert r.rerun(n_points=11).n_times == 11
    assert r.rerun(sample_times=[0.0, 1.0]).n_times == 2
    longer = r.rerun(t_span=(0, 10))
    assert longer.time[-1] == 10.0
    assert longer.record["run"]["rerun_of"]["changed"] == {"t_span": [0.0, 10.0]}


# ─── What it refuses ───────────────────────────────────────────────────


def _code(exc: pytest.ExceptionInfo) -> tuple[str, dict]:
    return exc.value.code, exc.value.details


def test_a_setting_it_does_not_change(net_path: Path) -> None:
    r = Simulator(Model.from_net(net_path)).run(t_span=(0, 1), n_points=2)
    with pytest.raises(UsageError) as e:
        r.rerun(rtoll=1e-9)
    assert e.value.code == "rerun.unknown_setting"
    assert e.value.details["settings"] == ["rtoll"]
    with pytest.raises(UsageError) as e:
        r.rerun(n_points=3, sample_times=[0.0, 1.0])
    assert e.value.code == "usage.conflicting_arguments"


def test_a_model_file_changed_or_gone(net_path: Path) -> None:
    r = Simulator(Model.from_net(net_path)).run(t_span=(0, 1), n_points=2)
    net_path.write_text(NET.replace("1 kf 0.5", "1 kf 0.6"), encoding="utf-8")
    with pytest.raises(ModelError) as e:
        r.rerun()
    assert e.value.code == "rerun.model_changed"
    assert e.value.details["recorded_sha256"] == r.record["model"]["sha256"]
    net_path.unlink()
    with pytest.raises(ModelError) as e:
        r.rerun()
    assert _code(e) == ("rerun.model_missing", {"path": str(net_path.resolve())})


def test_a_stack_and_calls_that_record_no_run(net_path: Path) -> None:
    sim = Simulator(Model.from_net(net_path))
    stack = sim.run_batch((0, 1), 2, params=[{"kf": 0.2}, {"kf": 2.0}], squeeze=True)
    with pytest.raises(UsageError) as e:
        stack.rerun()
    assert _code(e) == ("rerun.unsupported", {"reason": "stack"})
    whole = sim.compute_all_sensitivities(t_span=(0, 1), n_points=3)
    with pytest.raises(UsageError) as e:
        whole.rerun()
    assert _code(e) == ("rerun.not_recorded", {"missing": "run"})


def test_a_model_built_in_python_with_no_source() -> None:
    # Through the core's builder: no calls kept. A ModelBuilder model reruns
    # from its calls (issue #2013, test_model_builder.py).
    from bngsim._bngsim_core import ModelBuilder as CoreBuilder

    builder = CoreBuilder()
    builder.add_parameter("k", 0.5)
    a = builder.add_species("A", 10.0)
    builder.add_reaction([a], [], "elementary", "k")
    r = Simulator(Model(_core=builder.build())).run(t_span=(0, 1), n_points=2)
    with pytest.raises(UsageError) as e:
        r.rerun()
    assert _code(e) == ("rerun.unsupported", {"reason": "no_source"})


def test_a_run_with_stop_conditions(net_path: Path) -> None:
    sim = Simulator(Model.from_net(net_path))
    sim.add_stop_condition("Atot < 1")
    r = sim.run(t_span=(0, 1), n_points=2)
    with pytest.raises(UsageError) as e:
        r.rerun()
    assert _code(e) == (
        "rerun.unsupported",
        {"reason": "stop_conditions", "stop_conditions": ["Atot < 1"]},
    )


def test_carried_and_declared_sensitivities(net_path: Path) -> None:
    model = Model.from_net(net_path)
    sim = Simulator(model, sensitivity_params=["kf"])
    sim.run(t_span=(0, 1), n_points=2)
    carried = sim.run(t_span=(1, 2), n_points=2, carry_sensitivities=True)
    with pytest.raises(UsageError) as e:
        carried.rerun()
    assert _code(e) == ("rerun.unsupported", {"reason": "carry_sensitivities"})

    model = Model.from_net(net_path)
    model.declare_ic_sensitivity({"A()": {"kf": 2.0}})
    declared = Simulator(model, sensitivity_params=["kf"]).run(t_span=(0, 1), n_points=2)
    assert declared.record["run"]["declared_ic_sensitivity"] is True
    with pytest.raises(UsageError) as e:
        declared.rerun()
    assert _code(e) == ("rerun.unsupported", {"reason": "declared_ic_sensitivity"})


def test_a_model_given_table_data_after_its_load(tmp_path: Path) -> None:
    text = """begin parameters
    1 k 1
end parameters
begin functions
    1 f() tfun([0, 10], [1, 2], time)
end functions
begin species
    1 A() 10
end species
begin reactions
    1 1 0 f
end reactions
"""
    path = tmp_path / "t.net"
    path.write_text(text, encoding="utf-8")
    model = Model.from_net(path)
    name = model.table_function_names[0]
    model.add_table_function(name, times=[0.0, 10.0], values=[3.0, 4.0])
    r = Simulator(model).run(t_span=(0, 1), n_points=2)
    assert r.record["model"]["edits"] == ["add_table_function"]
    with pytest.raises(UsageError) as e:
        r.rerun()
    assert _code(e) == (
        "rerun.unsupported",
        {"reason": "model_edited", "edits": ["add_table_function"]},
    )


@pytest.mark.skipif(not bngsim.HAS_NFSIM, reason="NFsim not compiled in")
def test_a_network_free_run() -> None:
    from bngsim.examples import path as example_path

    model = Model.load(example_path("binding", "net"))
    r = Simulator(model, method="nf", xml_path=str(example_path("binding", "bng-xml"))).run(
        t_span=(0, 1), n_points=2
    )
    with pytest.raises(UsageError) as e:
        r.rerun()
    assert _code(e) == ("rerun.unsupported", {"reason": "network_free", "method": "nfsim"})


# ─── What it says ──────────────────────────────────────────────────────


def _with_record_part(result: Result, part: str, value: dict) -> Result:
    """*result* with its record's *part* replaced, as a file written elsewhere
    would hold it."""
    from bngsim import _record

    parts = _record.frozen_parts(result)
    parts[part] = {**parts[part], **value}
    result._record_frozen = parts
    result._source_text = None
    return result


def test_another_build_runs_and_says_so(net_path: Path) -> None:
    r = Simulator(Model.from_net(net_path)).run(t_span=(0, 1), n_points=2)
    _with_record_part(r, "software", {"bngsim": "0.0.1", "build_commit": "f" * 40})
    with pytest.warns(UserWarning, match="0.0.1"):
        again = r.rerun()
    assert [n["code"] for n in again.notices] == ["rerun.different_build"]
    _same(r, again)


def test_other_code_runs_and_says_so(net_path: Path) -> None:
    r = Simulator(Model.from_net(net_path)).run(t_span=(0, 1), n_points=2)
    _with_record_part(r, "backend", {"linear_solver": "lapack_dense"})
    with pytest.warns(UserWarning, match="linear_solver"):
        again = r.rerun()
    assert [n["code"] for n in again.notices] == ["rerun.different_backend"]


def test_a_record_lacking_a_part(net_path: Path) -> None:
    r = Simulator(Model.from_net(net_path)).run(t_span=(0, 1), n_points=2)
    from bngsim import _record

    parts = _record.frozen_parts(r)
    del parts["run"]["start_carry"]
    r._record_frozen = parts
    with pytest.raises(UsageError) as e:
        r.rerun()
    assert _code(e) == ("rerun.not_recorded", {"missing": "run.start_carry"})


@pytest.mark.skipif(
    find_bng2() is None or shutil.which("perl") is None, reason="BNG2.pl / perl not available"
)
def test_a_bngl_model_reruns_from_its_file() -> None:
    """Built again from the .bngl, by way of the network BNG2.pl writes."""
    from bngsim.examples import path as example_path

    model = Model.load(example_path("binding", "bngl"))
    sim = Simulator(model)
    sim.run(t_span=(0, 1), n_points=2)
    r = sim.run(t_span=(1, 4), n_points=4)
    _same(r, r.rerun())


# ─── What the first review found (each its repro) ──────────────────────


def test_a_model_from_bytes_not_utf8_saves_and_reruns(tmp_path: Path) -> None:
    """libantimony takes bytes, hashed as given. Saving one with a Latin-1 byte
    decoded it as UTF-8, raised partway, and left the file it overwrote
    unreadable."""
    pytest.importorskip("h5py")
    text = "// caf\xe9\nmodel m\n J1: A -> B; k*A\n k = 0.3; A = 100; B = 0\nend\n"
    path = tmp_path / "r.h5"
    Simulator(Model.from_antimony_string(text)).run(t_span=(0, 5), n_points=4).save(path)
    r = Simulator(Model.from_antimony_string(text.encode("latin-1"))).run(
        t_span=(0, 5), n_points=4
    )
    r.save(path)
    loaded = Result.load(path)
    assert loaded._source_text == text.encode("latin-1")
    _same(r, r.rerun())
    _same(r, loaded.rerun())


def test_table_data_read_from_a_file_of_its_own(tmp_path: Path) -> None:
    """A .net's tfun reads a second file, which is in no hash of the .net:
    a changed table made the rerun another model, silently."""
    (tmp_path / "g.tfun").write_text("# time g\n0 0\n1 1\n2 2\n", encoding="utf-8")
    net = tmp_path / "g.net"
    net.write_text(
        "begin parameters\n    1 k 1\nend parameters\n"
        "begin functions\n    1 g() tfun('g.tfun', time)\nend functions\n"
        "begin species\n    1 A() 1\n    2 B() 0\nend species\n"
        "begin reactions\n    1 1 1,2 g\nend reactions\n",
        encoding="utf-8",
    )
    r = Simulator(Model.from_net(net)).run(t_span=(0, 2), n_points=3)
    assert r.record["model"]["tables_sha256"] is not None
    _same(r, r.rerun())
    (tmp_path / "g.tfun").write_text("# time g\n0 0\n1 5\n2 9\n", encoding="utf-8")
    with pytest.raises(ModelError) as e:
        r.rerun()
    assert e.value.code == "rerun.model_changed"
    assert e.value.details["reason"] == "table_data"


@pytest.mark.parametrize("method", ["ODE", "Ode"])
def test_the_methods_own_name_in_another_spelling_keeps_its_settings(
    net_path: Path, method: str
) -> None:
    r = Simulator(Model.from_net(net_path), jacobian="fd", force_dense_linear_solver=True).run(
        t_span=(0, 5), n_points=4, rtol=1e-3, atol=1e-3, max_steps=1234
    )
    again = r.rerun(method=method)
    _same(r, again)
    assert again.record["run"]["max_steps"] == 1234
    assert again.record["run"]["rerun_of"]["changed"] == {"method": "ode"}


def test_a_baseline_saved_before_a_sensitivity_run_is_refused(tmp_path: Path) -> None:
    """save_concentrations() retires the initial-condition seed, which the
    rebuilt model, with no such baseline, would seed: other sensitivities."""
    net = tmp_path / "s.net"
    net.write_text(
        "begin parameters\n    1 A0 4\n    2 B0 A0/4\n    3 k 0.5\nend parameters\n"
        "begin species\n    1 A() A0\n    2 B() B0\n    3 C() 0\nend species\n"
        "begin reactions\n    1 1 3 k\n    2 2 3 k\nend reactions\n",
        encoding="utf-8",
    )
    model = Model.from_net(net)
    model.save_concentrations()
    r = Simulator(model, sensitivity_params=["A0"]).run(t_span=(0, 5), n_points=4)
    with pytest.raises(UsageError) as e:
        r.rerun()
    assert e.value.code == "rerun.unsupported"
    assert e.value.details["reason"] == "ic_sensitivity_seed"
    # Without the baseline, the same run reruns.
    r = Simulator(Model.from_net(net), sensitivity_params=["A0"]).run(t_span=(0, 5), n_points=4)
    _same(r, r.rerun())


@pytest.mark.parametrize("how", ["pinned_at_its_value", "pinned_then_primary_moved"])
def test_a_derived_parameter_pinned_to_a_number_is_pinned_again(tmp_path: Path, how: str) -> None:
    """``kd = 2*kf``. Pinned, kd no longer follows kf, and its sensitivity to
    kf is zero: a rebuilt model where it still follows gives others."""
    net = tmp_path / "d.net"
    net.write_text(
        "begin parameters\n    1 kf 0.5\n    2 kd 2*kf\nend parameters\n"
        "begin species\n    1 A() 10\n    2 B() 0\nend species\n"
        "begin reactions\n    1 1 2 kf\n    2 2 0 kd\nend reactions\n",
        encoding="utf-8",
    )
    model = Model.from_net(net)
    if how == "pinned_at_its_value":
        model.set_param("kd", model.get_param("kd"), force_override=True)
    else:
        model.set_param("kd", 3.0)
        model.set_param("kf", 1.5)
    r = Simulator(model, sensitivity_params=["kf"]).run(t_span=(0, 5), n_points=4)
    assert r.record["run"]["parameters_pinned"] == ["kd"]
    again = r.rerun()
    _same(r, again)
    np.testing.assert_array_equal(np.asarray(again.sensitivities), np.asarray(r.sensitivities))
    assert again.record["run"]["parameters_pinned"] == ["kd"]
    # Pinned before a clone was made: the clone's run says so too.
    clone = model.clone()
    clone.reset()
    r = Simulator(clone, sensitivity_params=["kf"]).run(t_span=(0, 5), n_points=4)
    assert r.record["run"]["parameters_pinned"] == ["kd"]
    np.testing.assert_array_equal(np.asarray(r.rerun().sensitivities), np.asarray(r.sensitivities))
    # Unpinned, it is listed as following its expression.
    plain = Simulator(Model.from_net(net)).run(t_span=(0, 1), n_points=2)
    assert plain.record["run"]["parameters_pinned"] == []


def test_strict_ssa_and_reaction_stats_are_given_back(net_path: Path) -> None:
    r = Simulator(Model.from_net(net_path), method="ssa", reaction_stats=True).run(
        t_span=(0, 3), n_points=4
    )
    again = r.rerun()
    _same(r, again)
    assert again.has_reaction_stats and r.record["run"]["reaction_stats"] is True
    r = Simulator(Model.from_net(net_path), method="ssa", strict_ssa=False).run(
        t_span=(0, 3), n_points=4
    )
    assert r.rerun().record["run"]["strict_ssa"] is False


def test_a_new_span_for_a_run_at_sample_times(net_path: Path) -> None:
    r = Simulator(Model.from_net(net_path)).run(sample_times=[0.0, 1.0, 2.5, 4.0])
    with pytest.raises(UsageError) as e:
        r.rerun(t_span=(0, 10))
    assert e.value.code == "usage.conflicting_arguments"
    assert r.rerun(t_span=(0, 10), n_points=3).time[-1] == 10.0


def test_none_where_it_means_nothing_and_a_new_poplevel(net_path: Path) -> None:
    r = Simulator(Model.from_net(net_path)).run(t_span=(0, 3), n_points=4)
    for key in ("sample_times", "jacobian", "t_span", "rtol"):
        with pytest.raises(UsageError) as e:
            r.rerun(**{key: None})
        assert e.value.code == "usage.invalid_argument"
    psa = r.rerun(method="psa", poplevel=20, seed=4)
    assert psa.record["run"]["poplevel"] == 20


def test_a_batch_row_records_its_own_clones_declarations(net_path: Path) -> None:
    """A batch row's clone is reset, which drops the parent's declared rows:
    the row's record reads its clone's."""
    model = Model.from_net(net_path)
    model.declare_ic_sensitivity({"A()": {"kf": 2.0}})
    sim = Simulator(model, sensitivity_params=["kf"])
    rows = sim.run_batch((0, 1), 2, params=[{"kf": 0.2}], squeeze=False)
    assert rows[0].record["run"]["declared_ic_sensitivity"] is False
    _same(rows[0], rows[0].rerun())


def test_a_replicate_continuing_a_pending_event_carries_it() -> None:
    sim = Simulator(Model.from_antimony_string(DELAYED), method="ssa")
    sim.run(t_span=(0, 1), n_points=2, seed=1)
    reps = sim.run_replicates(2, t_span=(1, 3), n_points=5, squeeze=False)
    for rep in reps:
        assert rep.record["run"]["start_carry"]["events"]["pending"]
        _same(rep, rep.rerun())


def test_a_clone_keeps_its_parents_edits(tmp_path: Path) -> None:
    net = tmp_path / "t.net"
    net.write_text(
        "begin parameters\n    1 k 1\nend parameters\n"
        "begin functions\n    1 f() tfun([0, 10], [1, 2], time)\nend functions\n"
        "begin species\n    1 A() 10\nend species\n"
        "begin reactions\n    1 1 0 f\nend reactions\n",
        encoding="utf-8",
    )
    model = Model.from_net(net)
    Simulator(model).run(t_span=(0, 1), n_points=2)  # its record info is made here
    model.add_table_function(model.table_function_names[0], times=[0.0, 10.0], values=[3.0, 4.0])
    for m in (model, model.clone()):
        r = Simulator(m).run(t_span=(0, 1), n_points=2, start="initial")
        assert r.record["model"]["edits"] == ["add_table_function"]


@pytest.mark.parametrize(
    "tamper, code",
    [
        (lambda p, r: p["run"]["parameters"].update(nope=1.0), "rerun.model_changed"),
        (lambda p, r: setattr(r, "_start_state", np.ones(1)), "rerun.model_changed"),
        (lambda p, r: p["run"]["parameters"].update(kf=None), "rerun.not_recorded"),
    ],
    ids=["unknown_parameter", "species_count", "parameter_none"],
)
def test_a_record_the_rebuilt_model_cannot_hold(net_path: Path, tamper, code: str) -> None:
    from bngsim import _record

    r = Simulator(Model.from_net(net_path)).run(t_span=(0, 1), n_points=2)
    parts = _record.frozen_parts(r)
    tamper(parts, r)
    r._record_frozen = parts
    with pytest.raises((UsageError, ModelError)) as e:
        r.rerun()
    assert e.value.code == code


# ─── What the second review found ──────────────────────────────────────

DERIVED = (
    "begin parameters\n    1 kf 0.5\n    2 kd 2*kf\nend parameters\n"
    "begin species\n    1 A() 10\n    2 B() 0\nend species\n"
    "begin reactions\n    1 1 2 kf\n    2 2 0 kd\nend reactions\n"
)


def test_a_batch_row_that_pins_a_derived_parameter(tmp_path: Path) -> None:
    """The row's clone is pinned, not its parent: the row's record reads the
    clone's, and a stack of rows that differ there says so."""
    net = tmp_path / "d.net"
    net.write_text(DERIVED, encoding="utf-8")
    sim = Simulator(Model.from_net(net), sensitivity_params=["kf"])
    rows = sim.run_batch((0, 5), 4, params=[{"kd": 7.0}, {"kf": 2.0}], squeeze=False)
    assert [r.record["run"]["parameters_pinned"] for r in rows] == [["kd"], []]
    for row in rows:
        again = row.rerun()
        _same(row, again)
        np.testing.assert_array_equal(
            np.asarray(again.sensitivities), np.asarray(row.sensitivities)
        )
    stack = Result.squeeze(rows)
    assert stack.record["run"]["parameters_pinned"] is None
    assert "run.parameters_pinned" in stack.record["rows_differ"]
    same = sim.run_batch((0, 5), 4, params=[{"kf": 7.0}, {"kf": 2.0}], squeeze=True)
    assert same.record["run"]["parameters_pinned"] == []


def test_a_model_with_no_derived_parameter_records_none_pinned(net_path: Path) -> None:
    r = Simulator(Model.from_net(net_path)).run(t_span=(0, 1), n_points=2)
    assert r.record["run"]["parameters_pinned"] == []
    _same(r, r.rerun())


def test_reaction_stats_are_not_asked_of_another_method(net_path: Path) -> None:
    r = Simulator(Model.from_net(net_path), method="ssa", reaction_stats=True).run(
        t_span=(0, 3), n_points=4
    )
    ode = r.rerun(method="ode")
    assert ode.record["run"]["method"] == "ode"
    assert ode.record["run"]["reaction_stats"] is False


def test_every_write_to_a_models_core_parameters_says_it_may_pin() -> None:
    """A run reads which parameters are pinned only once a write may have
    pinned one (``Model._maybe_pinned``). A write to a model's core that did
    not set it would leave a pin out of the record, and its rerun would follow
    the expression the run did not. The NFsim and RuleMonkey sessions write
    cores of their own, which no record reads."""
    import re

    root = Path(bngsim.__file__).parent
    sessions = {"_nfsim_session.py", "_rulemonkey_session.py"}
    sites = []
    for path in sorted(root.glob("*.py")):
        if path.name in sessions:
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            if re.search(r"_core\.set_params?\(", line):
                before = "\n".join(lines[max(0, i - 6) : i])
                sites.append((path.name, i + 1, "_maybe_pinned = True" in before))
    assert sites, "no write to a core's parameters found: the pattern is stale"
    assert [s for s in sites if not s[2]] == []
