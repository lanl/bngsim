"""A clock threshold's verdict is worked out once per parameter point (issue #2158).

``clock_crossing_compensated`` was asked once for every rate law that spells an
atom, 246 times a run on Giordano 2020's 13 atoms, and the switch-time detector
asked ``_threshold_crossing_terms`` of each threshold again. Each answer is several
sympy round trips, and together they were 95% of a run with forward sensitivities.
The answers are kept now, by the text and what it reads, so a run works each one
out once, a warm run none, and a run that moves a parameter no threshold reads
none either.
"""

import bngsim
import numpy as np
import pytest
from bngsim import _switch_sensitivity as sw

pytest.importorskip("sympy")

# Two decays switched on at t = on, through two functions that spell the same
# atom, beside a third rate the switch does not read.
NET = """\
begin parameters
    1 k     0.5
    2 on    2.0
    3 c     0.3
    4 A0    10
end parameters
begin functions
    1 f1() if(time()>=on,k,0)
    2 f2() if(time()>=on,2*k,0)
end functions
begin species
    1 A() A0
    2 B() A0
    3 C() A0
end species
begin reactions
    1 1 0 f1
    2 2 0 f2
    3 3 0 c
end reactions
"""


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "switched.net"
    path.write_text(NET, encoding="utf-8")
    return bngsim.Model.from_net(str(path))


@pytest.fixture
def worked(monkeypatch):
    """Count the sympy work behind the two answers, from empty caches: the
    guard test every verdict starts with, and the threshold's partials."""
    counts = {"verdicts": 0, "partials": 0}
    guard, partials = sw._clock_guard_cannot_cross, sw._derived_expr_partials_numeric

    def counted_guard(*args, **kwargs):
        counts["verdicts"] += 1
        return guard(*args, **kwargs)

    def counted_partials(*args, **kwargs):
        counts["partials"] += 1
        return partials(*args, **kwargs)

    monkeypatch.setattr(sw, "_clock_guard_cannot_cross", counted_guard)
    monkeypatch.setattr(sw, "_derived_expr_partials_numeric", counted_partials)
    monkeypatch.setattr(sw, "_COMPENSATED_CACHE", {}, raising=False)
    monkeypatch.setattr(sw, "_CROSSING_TERMS_CACHE", {}, raising=False)
    return counts


def _run(sim):
    sim.model.reset()
    return sim.run(t_span=(0.0, 5.0), n_points=11, rtol=1e-10, atol=bngsim.ExactAtol(1e-12))


def test_a_run_works_out_each_verdict_once_and_a_warm_run_none(model, worked):
    sim = bngsim.Simulator(model, method="ode", sensitivity_params=["k", "on", "c"])
    first = _run(sim)
    # One atom, `time()>=on`, however many rate laws spell it and however many
    # passes ask, and one threshold, `on`.
    assert worked == {"verdicts": 1, "partials": 1}
    again = _run(sim)
    assert worked == {"verdicts": 1, "partials": 1}
    np.testing.assert_array_equal(again.sensitivities, first.sensitivities)


def test_a_parameter_no_threshold_reads_asks_nothing_again(model, worked):
    sim = bngsim.Simulator(model, method="ode", sensitivity_params=["k", "on", "c"])
    _run(sim)
    model.set_param("c", 0.4)
    _run(sim)
    assert worked == {"verdicts": 1, "partials": 1}
    model.set_param("on", 2.5)
    _run(sim)
    assert worked == {"verdicts": 2, "partials": 2}


def test_the_sensitivities_are_those_of_fresh_caches(model, monkeypatch):
    """A kept verdict gives the run it gave the first time, across a parameter
    change and back."""
    sim = bngsim.Simulator(model, method="ode", sensitivity_params=["k", "on", "c"])
    _run(sim)
    model.set_param("on", 2.5)
    _run(sim)
    model.set_param("on", 2.0)
    kept = np.asarray(_run(sim).sensitivities)
    monkeypatch.setattr(sw, "_COMPENSATED_CACHE", {}, raising=False)
    monkeypatch.setattr(sw, "_CROSSING_TERMS_CACHE", {}, raising=False)
    fresh = np.asarray(_run(sim).sensitivities)
    np.testing.assert_array_equal(kept, fresh)
    # The switch is in there: dA/d(on) at t = 5 is k*A(5), as the jump says.
    i_on = 1
    a5 = float(np.asarray(_run(sim).species)[-1, 0])
    assert fresh[-1, 0, i_on] == pytest.approx(0.5 * a5, rel=1e-6)


def test_models_that_spell_an_atom_alike_do_not_share_a_verdict(tmp_path, monkeypatch):
    """``time()>=on`` over ``on = a`` crosses where a moves it; over ``on =
    floor(a)`` it steps as a moves, which nothing compensates. Same text, same
    values, different answers."""
    monkeypatch.setattr(sw, "_COMPENSATED_CACHE", {}, raising=False)
    monkeypatch.setattr(sw, "_CROSSING_TERMS_CACHE", {}, raising=False)
    scopes = []
    for k, on in enumerate(("1*a", "floor(a)")):
        text = NET.replace("    2 on    2.0\n", f"    2 a     2.0\n    5 on    {on}\n")
        path = tmp_path / f"m{k}.net"
        path.write_text(text, encoding="utf-8")
        scopes.append(sw.switch_condition_scope(bngsim.Model.from_net(str(path))._core))
    assert sw.clock_crossing_compensated("time()>=on", scopes[0]) is True
    assert sw.clock_crossing_compensated("time()>=on", scopes[1]) is False
    assert sw._threshold_crossing_terms("on", scopes[0]) is not None
    assert sw._threshold_crossing_terms("on", scopes[1]) is None


def test_a_kept_answer_is_not_shared_with_its_caller(model, monkeypatch):
    monkeypatch.setattr(sw, "_CROSSING_TERMS_CACHE", {}, raising=False)
    scope = sw.switch_condition_scope(model._core)
    first = sw._threshold_crossing_terms("on", scope)
    first.partials["on"] = 99.0
    assert sw._threshold_crossing_terms("on", scope).partials == {"on": 1.0}
