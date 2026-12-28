"""``Model.set_concentration`` refuses a species an assignment rule defines (#2461).

The species is a fixed slot: its rule gives it its value wherever a rate reads
it and at every output row. A write of a new value was accepted,
``get_concentration`` read it back, and the run then ignored it: ``S := k``
set to 0 still decayed ``A`` at rate ``k``. ``set_param`` already refused the
same write to a parameter a rule defines.

Oracles: the closed form ``A(t) = 100 exp(-k t)`` for the run that follows a
refused write, and the model's own state for what a refusal leaves.
"""

from __future__ import annotations

import math

import bngsim
import numpy as np
import pytest
from bngsim import ModelError
from bngsim.convert import write_net

pytestmark = pytest.mark.skipif(
    not (bngsim.HAS_LIBSBML and bngsim.HAS_ANTIMONY),
    reason="the models are written in Antimony",
)

# A rule that is a function (constant, nonlinear, of time) and a rule linear
# in species, which the loader reads as an observable.
RULES = {
    "parameter": "S := k",
    "nonlinear": "S := k*A/(1 + A)",
    "time": "S := 1 + time",
    "linear": "S := 2*A",
    "sum": "S := A + B",
}


def _model(rule: str = "S := k") -> bngsim.Model:
    return bngsim.Model.from_antimony_string(
        f"species A = 100, B = 4, $S, $F = 2\n{rule}\nk = 1\nA -> B; S*A\nB -> ; F*B\n"
    )


def _refused(model, call) -> ModelError:
    with pytest.raises(ModelError) as excinfo:
        call()
    assert excinfo.value.code == "species.rule_defined"
    return excinfo.value


@pytest.mark.parametrize("rule", list(RULES.values()), ids=list(RULES))
def test_a_new_value_for_a_rule_defined_species_is_refused(rule):
    model = _model(rule)
    before = model.get_state().copy()
    err = _refused(model, lambda: model.set_concentration("S", 77.0))
    assert "'S'" in str(err) and "assignment rule" in str(err)
    assert err.details == {"species": "S"}
    assert np.array_equal(model.get_state(), before)


def test_the_message_gives_the_rule_where_it_is_an_expression():
    assert "(S := k)" in str(_refused(m := _model(), lambda: m.set_concentration("S", 0)))
    linear = _model("S := 2*A")
    text = str(_refused(linear, lambda: linear.set_concentration("S", 0)))
    assert ":=" not in text and "set_param" in text


def test_the_issues_run_is_what_the_rule_gives_after_the_refusal():
    """S := k, k = 1: A(1) = 100/e. The write of 0 would have meant A stays 100."""
    model = _model()
    _refused(model, lambda: model.set_concentration("S", 0))
    assert model.get_concentration("S") == 1.0
    r = bngsim.Simulator(model, method="ode").run(
        t_span=(0, 1), n_points=2, rtol=1e-10, atol=1e-12
    )
    names = list(r.species_names)
    assert r.species[-1][names.index("A")] == pytest.approx(100 / math.e, rel=1e-7, abs=0)
    assert r.species[-1][names.index("S")] == 1.0


@pytest.mark.parametrize("rule", list(RULES.values()), ids=list(RULES))
def test_the_value_the_species_holds_may_be_written_back(rule):
    """Before a run and after one, so a state read off the model species by
    species can be written back."""
    model = _model(rule)
    model.set_concentration("S", model.get_concentration("S"))
    bngsim.Simulator(model, method="ode").run(t_span=(0, 1), n_points=3)
    held = model.get_concentration("S")
    before = model.get_state().copy()
    model.set_concentration("S", held)
    assert np.array_equal(model.get_state(), before)
    _refused(model, lambda: model.set_concentration("S", held + 1.0))


def test_a_fixed_species_spelled_with_its_dollar_is_refused_too():
    model = _model()
    _refused(model, lambda: model.set_concentration("$S", 5.0))


@pytest.mark.parametrize("rule", ["S := k", "S := 2*A"])
def test_an_increment_is_refused_and_an_increment_of_zero_is_not(rule):
    model = _model(rule)
    _refused(model, lambda: model.add_concentration("S", 1.0))
    model.add_concentration("S", 0.0)


@pytest.mark.parametrize("rule", ["S := k", "S := 2*A"])
def test_species_no_rule_defines_stay_writable(rule):
    """A fixed species with no rule, and species the reactions move."""
    model = _model(rule)
    for name, value in (("F", 9.0), ("$F", 8.0), ("A", 50.0), ("B", 0.0)):
        model.set_concentration(name, value)
        assert model.get_concentration(name.lstrip("$")) == value


def test_a_species_under_a_rate_rule_or_an_initial_assignment_stays_writable():
    model = bngsim.Model.from_antimony_string(
        "species A = 100, $R = 1, $I\nR' = -R\nI = 2*k\nk = 1\nA -> ; I*A\n"
    )
    model.set_concentration("R", 5.0)
    model.set_concentration("I", 7.0)
    assert (model.get_concentration("R"), model.get_concentration("I")) == (5.0, 7.0)


def test_an_unknown_species_is_still_not_found():
    with pytest.raises(ModelError) as excinfo:
        _model().set_concentration("nope", 1.0)
    assert excinfo.value.code == "species.not_found"


def test_a_clone_refuses_as_its_source_does():
    clone = _model("S := 2*A").clone()
    _refused(clone, lambda: clone.set_concentration("S", 1.0))
    clone.set_concentration("A", 3.0)


@pytest.mark.parametrize("rule", ["S := k", "S := 2*A"])
def test_set_state_is_not_refused(rule):
    """A whole state from a result row holds the rule species at that row's
    value; restoring it is not a write to the species, and the run recomputes
    it. Left as it was."""
    model = _model(rule)
    r = bngsim.Simulator(model, method="ode").run(t_span=(0, 1), n_points=3)
    row = np.asarray(r.species[1], dtype=float)
    model.set_state(row)
    assert np.array_equal(model.get_state(), row)


@pytest.mark.parametrize("rule", ["S := k*A/(1 + A)", "S := 2*A"])
def test_a_network_written_from_the_model_refuses_too(rule, tmp_path):
    """sbml_to_net writes the species fixed, with its rule under its own name;
    Model.from_net reads the pair as the rule."""
    path = tmp_path / "rule.net"
    write_net(_model(rule), str(path))
    model = bngsim.Model.from_net(str(path))
    _refused(model, lambda: model.set_concentration("S", 77.0))
    model.set_concentration("S", model.get_concentration("S"))
    model.set_concentration("A", 1.0)


def test_after_a_stochastic_run_the_held_value_is_still_writable(method="ssa"):
    """The species is stored as an SSA run stores it; the value read is the
    value that may be written."""
    model = bngsim.Model.from_antimony_string(
        "compartment c = 2\nspecies A in c = 50, $S in c\nS := 2*A\nA -> ; 0.1*A\n"
    )
    bngsim.Simulator(model, method=method).run(t_span=(0, 1), n_points=3, seed=3)
    model.set_concentration("S", model.get_concentration("S"))
    _refused(model, lambda: model.set_concentration("S", -1.0))


def test_the_core_refuses_the_function_kind_itself():
    """The C++ model, for a caller that does not go through Model: a
    ValueError, not the KeyError of a species that is not there."""
    core = _model()._core
    with pytest.raises(ValueError, match="assignment rule defines it"):
        core.set_concentration("S", 0.0)
    core.set_concentration("S", 1.0)
    with pytest.raises(KeyError):
        core.set_concentration("nope", 0.0)


# --- the run's own write of the rule's value ---------------------------------
#
# A run leaves each rule species at the value its last row reports, through the
# core's setter (Simulator._write_ar_targets_back). That write is of the rule's
# own value and is not refused: refused, every run below raised when it ended.

_FUNCTION_RULES = ["S := 1 + time", "S := k*A/(1 + A)"]


def _run_ssa(model):
    return bngsim.Simulator(model, method="ssa").run(t_span=(0, 1), n_points=3, seed=3)


@pytest.mark.parametrize("rule", [*_FUNCTION_RULES, "S := 2*A"])
@pytest.mark.parametrize("method", ["ssa", "psa"])
def test_a_stochastic_run_ends_with_the_species_at_its_rule(rule, method):
    model = _model(rule)
    kw = {"poplevel": 100} if method == "psa" else {}
    r = bngsim.Simulator(model, method=method, **kw).run(t_span=(0, 1), n_points=3, seed=3)
    last = r.species[-1][list(r.species_names).index("S")]
    assert model.get_concentration("S") == last
    if rule == "S := 1 + time":
        assert last == 2.0
    _refused(model, lambda: model.set_concentration("S", last + 1.0))


@pytest.mark.parametrize("rule", _FUNCTION_RULES)
def test_the_other_ways_to_run_end_as_a_run_does(rule):
    model = _model(rule)
    sim = bngsim.Simulator(model, method="ssa")
    sim.run_until(0.5, seed=1)
    sim.run_replicates(t_span=(0, 1), n_points=3, n_replicates=2, seed=1)
    bngsim.Simulator(_model(rule), method="ode").parameter_scan(
        "k", [1.0, 2.0], t_span=(0, 1), n_points=3
    )


def test_a_parameter_the_rule_reads_moves_the_species_through_a_run():
    """S := k, k set to 2: the run writes 2 over the 1 the species held."""
    model = _model("S := k")
    model.set_param("k", 2.0)
    _run_ssa(model)
    assert model.get_concentration("S") == 2.0


@pytest.mark.parametrize("rule", ["S := k", *_FUNCTION_RULES])
def test_an_amount_species_in_a_compartment_of_size_two_runs(rule):
    """The reported value is the rule's over the size, which is not what the
    slot holds, so the write after the run is of a new value."""
    model = bngsim.Model.from_antimony_string(
        f"compartment c = 2\nspecies A in c = 100\nsubstanceOnly species $S in c\n"
        f"{rule}\nk = 1\nA -> ; S*A\n"
    )
    r = bngsim.Simulator(model, method="ode").run(t_span=(0, 1), n_points=3)
    assert model.get_concentration("S") == r.species[-1][list(r.species_names).index("S")]
    _refused(model, lambda: model.set_concentration("S", 77.0))


@pytest.mark.parametrize("rule", _FUNCTION_RULES)
def test_a_run_whose_rows_end_before_it_does_runs(rule):
    model = _model(rule)
    r = bngsim.Simulator(model, method="ode").run(t_span=(0, 1), sample_times=[0.2, 0.4])
    assert r.species.shape[0] == 2


@pytest.mark.parametrize("rule", _FUNCTION_RULES)
def test_a_network_read_back_runs_under_ssa(rule, tmp_path):
    path = tmp_path / "rule.net"
    write_net(_model(rule), str(path))
    model = bngsim.Model.from_net(str(path))
    _run_ssa(model)
    _refused(model, lambda: model.set_concentration("S", 77.0))


@pytest.mark.parametrize("rule", ["S := 1 + time", "S := k*A/(1 + A)", "S := 2*A"])
def test_restore_puts_a_rule_species_back(rule):
    """Simulator.restore writes the snapshot's species one by one, and swallows
    what a write raises: refused, the rule species kept the later run's value."""
    model = _model(rule)
    sim = bngsim.Simulator(model, method="ode")
    sim.run_until(0.5)
    snap = sim.snapshot()
    at_snapshot = model.get_state().copy()
    sim.run_until(1.0)
    assert not np.array_equal(model.get_state(), at_snapshot)
    sim.restore(snap)
    assert np.array_equal(model.get_state(), at_snapshot)


# --- what the refusal says ----------------------------------------------------


def test_the_details_name_the_species_as_the_model_does():
    model = _model("S := 2*A")
    assert _refused(model, lambda: model.set_concentration("$S", 5.0)).details == {"species": "S"}
    model = _model("S := k")
    assert _refused(model, lambda: model.set_concentration("$S", 5.0)).details == {"species": "S"}


@pytest.mark.parametrize("rule", ["S := k", "S := 2*A"])
def test_the_message_says_how_to_put_a_whole_state_back(rule):
    model = _model(rule)
    assert "set_state" in str(_refused(model, lambda: model.set_concentration("S", 5.0)))


def test_the_two_kinds_are_refused_in_the_same_words_but_for_the_rule():
    function = _model("S := k")
    linear = _model("S := 2*A")
    a = str(_refused(function, lambda: function.set_concentration("S", 5.0)))
    b = str(_refused(linear, lambda: linear.set_concentration("S", 5.0)))
    assert a.replace(" (S := k)", "") == b


def test_the_core_takes_the_rules_own_value_when_told_it_is_one():
    core = _model()._core
    core.set_concentration("S", 4.0, rule_value=True)
    assert core.get_concentration("S") == 4.0


def test_a_species_that_holds_nan_may_be_written_nan():
    """S := 0/z with z = 0: a run leaves NaN, and NaN is the value it holds."""
    model = bngsim.Model.from_antimony_string(
        "species A = 100, $S\nS := 0/z\nz = 0\nk = 1\nA -> ; k*A\n"
    )
    bngsim.Simulator(model, method="ode").run(t_span=(0, 1), n_points=3)
    assert math.isnan(model.get_concentration("S"))
    model.set_concentration("S", float("nan"))
    _refused(model, lambda: model.set_concentration("S", 1.0))
