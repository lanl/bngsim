"""A clock threshold's verdict is worked out once per parameter point (issue #2158).

``clock_crossing_compensated`` was asked once for every rate law that spells an
atom, 246 times a run on Giordano 2020's 13 atoms, and the switch-time detector
asked ``_threshold_crossing_terms`` of each threshold again. Each answer is several
sympy round trips, and together they were 95% of a run with forward sensitivities.
The answers are kept now, by the text and what it reads, so a run works each one
out once, a warm run none, and a run that moves a parameter no threshold reads
none either.
"""

import math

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


@pytest.mark.previous_engine
def test_a_run_works_out_each_verdict_once_and_a_warm_run_none(model, worked):
    sim = bngsim.Simulator(model, method="ode", sensitivity_params=["k", "on", "c"])
    first = _run(sim)
    # One atom, `time()>=on`, however many rate laws spell it and however many
    # passes ask, and one threshold, `on`.
    assert worked == {"verdicts": 1, "partials": 1}
    again = _run(sim)
    assert worked == {"verdicts": 1, "partials": 1}
    np.testing.assert_array_equal(again.sensitivities, first.sensitivities)


@pytest.mark.previous_engine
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


# A' = -f A, f = 1 until t = 2j and 3 after: A(2) = 4 exp(4j - 6), and
# dA(2)/dj = 4 A(2) = 16 exp(4j - 6).
PULSE = """\
begin parameters
    1 j 0.5
end parameters
begin species
    1 A() 4
end species
begin functions
    1 f() if(time() > {threshold}, 3, 1)
end functions
begin reactions
    1 1 0 f
end reactions
"""


def _pulse(tmp_path, threshold, name="pulse.net"):
    path = tmp_path / name
    path.write_text(PULSE.format(threshold=threshold), encoding="utf-8")
    return bngsim.Model.from_net(str(path))


def _dA_dj(sim):
    sim.model.reset()
    result = sim.run(sample_times=[0.0, 2.0], rtol=1e-10, atol=1e-12)
    return float(np.asarray(result.sensitivities)[-1, 0, 0])


def _empty_caches(monkeypatch):
    for cache in (
        "_COMPENSATED_CACHE",
        "_CROSSING_TERMS_CACHE",
        "_CROSSING_CACHE",
        "_SCHEDULE_CACHE",
        "_PERIODIC_SHAPES",
        "_GUARDED_CACHE",
    ):
        monkeypatch.setattr(sw, cache, {})


# `2j`, `2.j` and `1e0j` read `j` as ExprTk's lexer reads it, and a key built
# from a scan that finds no name after a digit or a dot held no `j` (issue
# #2209). `2*j` is the control.
GLUED = ["2j", "2.j", "1e0j*2", "2*j"]


@pytest.mark.parametrize("threshold", GLUED)
def test_a_threshold_written_as_an_implicit_product_follows_set_param(
    tmp_path, monkeypatch, threshold
):
    """After ``set_param`` the run got the first crossing back, stopped where
    nothing jumps, and left the real crossing uncompensated: dA/dj was 0."""
    _empty_caches(monkeypatch)
    model = _pulse(tmp_path, threshold)
    sim = bngsim.Simulator(model, method="ode", sensitivity_params=["j"])
    kept = []
    for j in (0.5, 0.6, 0.7):
        model.set_param("j", j)
        kept.append(_dA_dj(sim))
        assert kept[-1] == pytest.approx(16.0 * math.exp(4.0 * j - 6.0), rel=1e-6)
    _empty_caches(monkeypatch)
    assert _dA_dj(sim) == kept[-1]


def test_a_new_model_does_not_get_the_first_models_crossing(tmp_path, monkeypatch):
    """The caches are the module's: a second model with the same rate law and
    another ``j`` got the first one's crossing."""
    _empty_caches(monkeypatch)
    first = _pulse(tmp_path, "2j", "a.net")
    sim = bngsim.Simulator(first, method="ode", sensitivity_params=["j"])
    assert _dA_dj(sim) == pytest.approx(16.0 * math.exp(-4.0), rel=1e-6)
    second = _pulse(tmp_path, "2j", "b.net")
    second.set_param("j", 0.7)
    sim = bngsim.Simulator(second, method="ode", sensitivity_params=["j"])
    assert _dA_dj(sim) == pytest.approx(16.0 * math.exp(-3.2), rel=1e-6)


@pytest.mark.parametrize("threshold", GLUED)
def test_the_crossing_stop_follows_set_param(tmp_path, monkeypatch, threshold):
    """The stop a run lands on, kept by the same kind of key since issue #305."""
    _empty_caches(monkeypatch)
    model = _pulse(tmp_path, threshold)
    for j in (0.5, 0.7):
        model.set_param("j", j)
        scope = sw.switch_condition_scope(model._core)
        stop = sw._crossing_time_of_condition(f"time() > {threshold}", scope, 0.0, 2.0)
        assert stop == pytest.approx(2.0 * j, rel=1e-12)


# X' = 20 for 0.05 at the start of every period of 2j: one unit a pulse, and
# 50 pulses in (0, 50] at j = 0.5, 36 at j = 0.7.
PULSE_TRAIN = """\
begin parameters
    1 j 0.5
end parameters
begin species
    1 X() 0
end species
begin functions
    1 f() if(mod(time(), {period}) < 0.05, 20, 0)
end functions
begin reactions
    1 0 1 f
end reactions
"""


@pytest.mark.parametrize("period", ["2j", "2*j"])
def test_a_pulse_train_follows_set_param(tmp_path, monkeypatch, period):
    """The engine's scan (issue #904) placed the pulses' stops under a key
    that read no ``j`` in ``2j``. After ``set_param`` the run stopped on the
    old pulses and stepped over 17 of the 36."""
    _empty_caches(monkeypatch)
    path = tmp_path / "train.net"
    path.write_text(PULSE_TRAIN.format(period=period), encoding="utf-8")
    model = bngsim.Model.from_net(str(path))
    sim = bngsim.Simulator(model, method="ode")

    def pulses():
        model.reset()
        result = sim.run(t_span=(0.0, 50.0), n_points=2, rtol=1e-6, atol=1e-8)
        return float(np.asarray(result.species)[-1, 0])

    assert pulses() == pytest.approx(50.0, abs=1e-3)
    model.set_param("j", 0.7)
    assert pulses() == pytest.approx(36.0, abs=1e-3)


def test_the_stop_and_refusal_keys_read_a_glued_name(model):
    """The keys of the stop resolvers' memo and of the refusal gate's
    (``_stop_memo_key``, ``_reason_goes_by``) hold ``k`` and ``on`` read in
    ``2k`` and ``1.5on``."""
    scope = sw.switch_condition_scope(model._core)
    values = {"k": 0.5, "on": 2.0}
    stop_key = sw._stop_memo_key("mod(time(), 2k) < 1.5on", scope, 0.0, 5.0)
    assert {(n, v) for n, v, _const in stop_key[-1]} == set(values.items())
    reason_key = sw._reason_goes_by("if(time() >= 1.5on, 2k, 0)", scope)
    assert set(reason_key[1]) == set(values.items())


def test_a_derived_threshold_keys_on_what_its_expression_reads(tmp_path, monkeypatch):
    """``c = 2d`` and ``d = j*k``: a scan of ``2d`` that finds no ``d`` keyed
    the crossing on ``c`` alone, so a point with the same ``c`` and other
    partials got the first point's partials."""
    _empty_caches(monkeypatch)
    text = PULSE.format(threshold="c").replace(
        "    1 j 0.5\n", "    1 j 1.0\n    2 k 1.0\n    3 d j*k\n    4 c 2d\n"
    )
    path = tmp_path / "derived.net"
    path.write_text(text, encoding="utf-8")
    model = bngsim.Model.from_net(str(path))
    for j, k in ((1.0, 1.0), (2.0, 0.5)):
        model.set_param("j", j)
        model.set_param("k", k)
        terms = sw._threshold_crossing_terms("c", sw.switch_condition_scope(model._core))
        assert terms.value == pytest.approx(2.0)
        assert terms.partials == pytest.approx({"j": 2.0 * k, "k": 2.0 * j})


def test_the_key_reads_every_name_the_lexer_does():
    """Every name ExprTk's tokenizer reads, in the texts the threshold tests
    write and around numbers of every form."""
    from bngsim._codegen import _EXPRTK_TOKEN_RE

    texts = GLUED + ["time() > 2.5e-3j + .5k", "3E+2x - 1.e1y", "a1e5 + b_2", "x.y"]
    for text in texts:
        lexed = {
            part
            for m in _EXPRTK_TOKEN_RE.finditer(text)
            if m.lastgroup == "sym"
            for part in m.group().split(".")
        }
        assert set(sw._names_read(text)) == lexed, text
