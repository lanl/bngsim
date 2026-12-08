"""Issue #2223 — the partials of a derived initial condition are worked out once.

A forward-sensitivity run seeds ``∂x(0)/∂p`` for every species whose initial
condition names a derived parameter. Each run parsed the expression with sympy,
differentiated it and built a ``lambdify`` for every partial, and did all of it
twice (once to seed, once to report the seed): as long as the integration on a
small model. The parse and the derivatives depend on the expression's text and
the model's parameter names alone, so they are kept by those, and a run
evaluates them at its parameter values.

What must not change: the seed follows the parameter values of each run, an
expression read under other names is another expression, and a partial that
cannot be had is reported on every run.

Closed form (``B -> 0`` at kd from B(0) = Rt, no bngsim code):
``dB/dp = (∂Rt/∂p)·e^(−kd·t)``.
"""

from __future__ import annotations

import logging
import math

import bngsim
import bngsim._codegen as cg
import numpy as np
import pytest
import sympy as sp

T = np.array([0.0, 1.0, 2.0])
DECAY = np.exp(-0.5 * T)


def net(params: str, species: str = "1 B() Rt") -> str:
    return (
        f"begin parameters\n{params}\nend parameters\n"
        f"begin species\n    {species}\nend species\n"
        "begin reactions\n    1 1 0 kd\nend reactions\n"
    )


PRODUCT = net("    1 R0 10\n    2 scale 3\n    3 kd 0.5\n    4 Rt R0*scale")
POWER = net("    1 R0 4\n    2 n 1.5\n    3 kd 0.5\n    4 Rt R0^n")
NESTED = net("    1 R0 10\n    2 a 3\n    3 kd 0.5\n    4 Q a*R0\n    5 Rt Q*Q")


def load(tmp_path, text: str, name: str = "m.net"):
    path = tmp_path / name
    path.write_text(text)
    return bngsim.Model.from_net(str(path))


def columns(model, params):
    model.reset()
    sim = bngsim.Simulator(model, method="ode", sensitivity_params=list(params))
    res = sim.run(sample_times=T, rtol=1e-10, atol=1e-12)
    sens = np.asarray(res.sensitivities)  # (time, species, param)
    return {p: sens[:, 0, i] for i, p in enumerate(params)}


@pytest.fixture(autouse=True)
def _fresh_cache():
    kept = getattr(cg, "_kept_direct_partials", None)
    if kept is not None:
        kept.cache_clear()
    yield
    if kept is not None:
        kept.cache_clear()


# ── the work is done once ────────────────────────────────────────────


def test_a_second_run_does_not_parse_or_differentiate_again(tmp_path, monkeypatch):
    model = load(tmp_path, PRODUCT)
    sim = bngsim.Simulator(model, method="ode", sensitivity_params=["R0", "scale"])
    sim.run(sample_times=T)
    calls = {"prepare": 0, "lambdify": 0}
    prepare, lambdify = cg._prepare_derived_expr, sp.lambdify

    def counting_prepare(*a, **kw):
        calls["prepare"] += 1
        return prepare(*a, **kw)

    def counting_lambdify(*a, **kw):
        calls["lambdify"] += 1
        return lambdify(*a, **kw)

    monkeypatch.setattr(cg, "_prepare_derived_expr", counting_prepare)
    monkeypatch.setattr(sp, "lambdify", counting_lambdify)
    for _ in range(3):
        model.reset()
        res = sim.run(sample_times=T)
    assert calls == {"prepare": 0, "lambdify": 0}
    assert np.asarray(res.sensitivities)[:, 0, 0] == pytest.approx(3 * DECAY, rel=1e-5, abs=1e-9)


def test_a_run_asks_for_the_seed_once(tmp_path, monkeypatch):
    model = load(tmp_path, PRODUCT)
    sim = bngsim.Simulator(model, method="ode", sensitivity_params=["R0", "scale"])
    sim.run(sample_times=T)
    seen = []
    seed = cg.compute_ic_param_sens_seed
    monkeypatch.setattr(
        cg, "compute_ic_param_sens_seed", lambda core: seen.append(1) or seed(core)
    )
    model.reset()
    res = sim.run(sample_times=T)
    assert len(seen) == 1
    model.reset()  # the reader answers for the state a run would start from
    # The report that comes with the run is the one the public reader gives.
    assert res.ic_sensitivity_seed == model.effective_ic_sensitivity(["R0", "scale"])
    assert res.ic_sensitivity_seed == {"B()": {"R0": 3.0, "scale": 10.0}}


def test_the_first_expression_is_kept_and_a_second_model_reuses_it(tmp_path):
    info = cg._kept_direct_partials.cache_info
    columns(load(tmp_path, PRODUCT), ["R0"])
    after_first = info()
    assert after_first.misses >= 1
    columns(load(tmp_path, PRODUCT, "again.net"), ["R0"])
    assert info().misses == after_first.misses
    assert info().hits > after_first.hits


# ── and the answer is still the run's ────────────────────────────────


def test_the_seed_follows_the_parameter_values_of_each_run(tmp_path):
    model = load(tmp_path, PRODUCT)
    got = columns(model, ["R0", "scale"])
    assert got["R0"] == pytest.approx(3 * DECAY, rel=1e-7, abs=1e-12)
    assert got["scale"] == pytest.approx(10 * DECAY, rel=1e-7, abs=1e-12)
    model.set_param("scale", 5.0)
    model.set_param("R0", 2.0)
    got = columns(model, ["R0", "scale"])
    assert got["R0"] == pytest.approx(5 * DECAY, rel=1e-7, abs=1e-12)
    assert got["scale"] == pytest.approx(2 * DECAY, rel=1e-7, abs=1e-12)
    model.reset()
    assert model.effective_ic_sensitivity(["R0", "scale"]) == {"B()": {"R0": 5.0, "scale": 2.0}}


@pytest.mark.parametrize("r0, n", [(4.0, 1.5), (9.0, 0.5), (2.0, 3.0), (1.0, 2.0)])
def test_a_power_is_evaluated_at_each_point(tmp_path, r0, n):
    model = load(tmp_path, POWER)
    columns(model, ["R0", "n"])  # the first point fills the cache
    model.set_param("R0", r0)
    model.set_param("n", n)
    got = columns(model, ["R0", "n"])
    assert got["R0"] == pytest.approx(n * r0 ** (n - 1) * DECAY, rel=1e-7, abs=1e-12)
    assert got["n"] == pytest.approx(r0**n * math.log(r0) * DECAY, rel=1e-7, abs=1e-12)


def test_a_zero_base_reads_as_the_compiled_twin_does(tmp_path):
    """d(R0^n)/dn at R0 = 0 is 0 under the zero-base guard and d(R0^n)/dR0 at
    n = 1 is 1, at a point reached after the cache was filled elsewhere."""
    model = load(tmp_path, POWER)
    columns(model, ["R0", "n"])
    model.set_param("R0", 0.0)
    model.set_param("n", 1.0)
    model.reset()
    seed = model.effective_ic_sensitivity(["R0", "n"])
    assert seed == {"B()": {"R0": 1.0, "n": 0.0}}


def test_a_nested_derived_parameter_chains_at_each_point(tmp_path):
    model = load(tmp_path, NESTED)  # Rt = (a*R0)^2
    got = columns(model, ["R0", "a", "Q"])
    assert got["R0"] == pytest.approx(2 * 3 * 30 * DECAY, rel=1e-7)
    assert got["a"] == pytest.approx(2 * 10 * 30 * DECAY, rel=1e-7)
    assert got["Q"] == pytest.approx(2 * 30 * DECAY, rel=1e-7)
    model.set_param("a", 0.5)
    got = columns(model, ["R0", "a", "Q"])
    assert got["R0"] == pytest.approx(2 * 0.5 * 5 * DECAY, rel=1e-7)
    assert got["a"] == pytest.approx(2 * 10 * 5 * DECAY, rel=1e-7)
    assert got["Q"] == pytest.approx(2 * 5 * DECAY, rel=1e-7)


def test_one_text_under_other_names_is_another_expression(tmp_path):
    """``Rt = a*b`` with b a primary, then with b derived from c: the second
    model must not be answered from the first's entry."""
    first = load(tmp_path, net("    1 a 2\n    2 b 3\n    3 kd 0.5\n    4 Rt a*b"), "one.net")
    second = load(
        tmp_path, net("    1 a 2\n    2 c 4\n    3 kd 0.5\n    4 b c*c\n    5 Rt a*b"), "two.net"
    )
    assert first.effective_ic_sensitivity() == {"B()": {"a": 3.0, "b": 2.0, "Rt": 1.0}}
    assert second.effective_ic_sensitivity() == {
        "B()": {"a": 16.0, "c": 16.0, "b": 2.0, "Rt": 1.0}
    }
    assert first.effective_ic_sensitivity() == {"B()": {"a": 3.0, "b": 2.0, "Rt": 1.0}}


def test_a_name_that_is_a_parameter_in_one_model_only(tmp_path):
    """The same text where `E` is a parameter and where it is not declared:
    the first differentiates by it, the second is not read from the first."""
    with_e = load(tmp_path, net("    1 a 2\n    2 E 3\n    3 kd 0.5\n    4 Rt a+E"), "e.net")
    assert with_e.effective_ic_sensitivity(["a", "E"]) == {"B()": {"a": 1.0, "E": 1.0}}
    names = frozenset({"a", "kd"})
    got, reason = cg._direct_derived_partials_numeric(
        "a+E", names, frozenset({"Rt"}), {"a": 0, "kd": 1}, [2.0, 0.5], False
    )
    assert got is None and "unresolved symbol" in reason


def test_a_refusal_names_the_role_the_name_has_in_each_model():
    """The same text and the same names, with the shadowing name a primary in
    one model and a derived parameter in the other."""
    name = sorted(cg._DERIVED_RESERVED_NAMES)[0]
    text, idx = f"a*{name}", {"a": 0, name: 1}
    as_primary = cg._direct_derived_partials_numeric(
        text, frozenset({"a", name}), frozenset(), idx, [2.0, 3.0], False
    )
    as_derived = cg._direct_derived_partials_numeric(
        text, frozenset({"a"}), frozenset({name}), idx, [2.0, 3.0], False
    )
    assert as_primary == (None, "a primary parameter shadows a sympy name")
    assert as_derived == (None, "a derived parameter shadows a sympy name")


def test_a_partial_that_cannot_be_had_is_reported_on_every_run(tmp_path, caplog):
    model = load(tmp_path, net("    1 R0 2.5\n    2 kd 0.5\n    3 Rt floor(R0)+R0"))
    for _ in range(2):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="bngsim"):
            seed = model.effective_ic_sensitivity()
        assert any("could not differentiate" in r.getMessage() for r in caplog.records)
        assert seed == {"B()": {"Rt": 1.0}}


def test_a_cache_too_small_for_the_model_gives_the_same_columns(tmp_path, monkeypatch):
    """NESTED asks about two expressions; a cache of one forgets each in turn."""
    import functools

    model = load(tmp_path, NESTED)
    want = columns(model, ["R0", "a", "Q"])
    small = functools.lru_cache(maxsize=1)(cg._kept_direct_partials.__wrapped__)
    monkeypatch.setattr(cg, "_kept_direct_partials", small)
    for a in (3.0, 0.5, 3.0):
        model.set_param("a", a)
        got = columns(model, ["R0", "a", "Q"])
    assert small.cache_info().misses >= 6 and small.cache_info().currsize == 1
    for p in want:
        assert got[p] == pytest.approx(want[p], rel=1e-12, abs=0)


def test_one_evaluator_is_built_for_an_expression_not_one_for_each_partial(tmp_path, monkeypatch):
    """Each lambdify holds its own copy of numpy's namespace, which a model of
    thousands of derived initial conditions multiplied."""
    built = []
    lambdify = sp.lambdify
    monkeypatch.setattr(sp, "lambdify", lambda *a, **kw: built.append(a[1]) or lambdify(*a, **kw))
    text = net("    1 a 2\n    2 b 3\n    3 c 4\n    4 d 5\n    5 kd 0.5\n    6 Rt a*b*c*d")
    model = load(tmp_path, text)
    assert model.effective_ic_sensitivity(["a", "b", "c", "d"]) == {
        "B()": {"a": 60.0, "b": 40.0, "c": 30.0, "d": 24.0}
    }
    assert len(built) == 1 and len(built[0]) == 4


def test_what_a_full_stack_left_unread_is_read_the_next_time(monkeypatch):
    """A parse that fails for want of stack says where it was called from. Kept,
    it dropped the expression's chain rule for the rest of the process."""
    names, idx = frozenset({"a", "b"}), {"a": 0, "b": 1}
    prepare = cg._prepare_derived_expr
    monkeypatch.setattr(
        cg,
        "_prepare_derived_expr",
        lambda *a, **kw: (None, "RecursionError: maximum recursion depth exceeded"),
    )
    got = cg._direct_derived_partials_numeric("a*b", names, frozenset(), idx, [2.0, 3.0], False)
    assert got == (None, "RecursionError: maximum recursion depth exceeded")
    monkeypatch.setattr(cg, "_prepare_derived_expr", prepare)
    got = cg._direct_derived_partials_numeric("a*b", names, frozenset(), idx, [2.0, 3.0], False)
    assert got == ({"a": 3.0, "b": 2.0}, None)


def test_a_guard_a_full_stack_cut_short_is_tried_the_next_time(monkeypatch):
    import bngsim._jacobian as jac

    names, idx = frozenset({"a", "n"}), {"a": 0, "n": 1}
    rewrites = jac._emitter_rewrites

    def no_stack(_):
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(jac, "_emitter_rewrites", no_stack)
    unguarded = cg._direct_derived_partials_numeric(
        "a^n", names, frozenset(), idx, [0.0, 2.0], False
    )
    assert unguarded[0] is None or math.isnan(unguarded[0].get("n", 0.0))
    monkeypatch.setattr(jac, "_emitter_rewrites", rewrites)
    got = cg._direct_derived_partials_numeric("a^n", names, frozenset(), idx, [0.0, 1.0], False)
    assert got == ({"a": 1.0}, None)  # d/dn is 0 under the guard, and dropped as a zero


def test_a_reason_that_is_the_expressions_own_is_kept(monkeypatch):
    names = frozenset({"a"})
    for _ in range(2):
        got = cg._direct_derived_partials_numeric(
            "a+E", names, frozenset(), {"a": 0}, [2.0], False
        )
        assert got[0] is None and "unresolved symbol" in got[1]
    assert cg._kept_direct_partials.cache_info().hits == 1


# ── the evaluator, against the one it replaces ───────────────────────

x, y = sp.symbols("x y")


def partial_value_as_it_was(deriv, subs):
    """The evaluation each run made before: one lambdify per partial, numpy
    first, then sympy."""
    syms = sorted(deriv.free_symbols, key=str)
    try:
        fn = sp.lambdify(syms, deriv, modules=[cg._ENGINE_ROUNDING_NUMPY, "numpy"])
        with np.errstate(all="ignore"):
            return float(fn(*[np.float64(subs[s]) for s in syms]))
    except Exception:  # noqa: BLE001
        return float(deriv.subs(subs).evalf())


CASES = [
    (x * y, {x: 2.0, y: 3.0}, 6.0),
    (x ** (-sp.Rational(1, 2)), {x: 0.0}, math.inf),  # as C, not a ZeroDivisionError
    (sp.log(x) * x, {x: 0.0}, math.nan),
    (sp.Piecewise((x, x > 1), (2 * x, True)), {x: 0.5}, 1.0),
    (sp.Integer(7), {}, 7.0),
    (sp.zeta(x), {x: 2.0}, math.pi**2 / 6),  # numpy has no name for it: sympy's route
]


@pytest.mark.parametrize("deriv, point, want", CASES)
def test_a_kept_evaluator_reads_as_a_fresh_one(deriv, point, want):
    kept = cg._CompiledPartials([("p", deriv)])
    for _ in range(2):
        ((name, got),) = kept.values(point)
        assert name == "p"
        assert got == pytest.approx(want, rel=1e-12, nan_ok=True)
        assert got == pytest.approx(
            partial_value_as_it_was(deriv, point), rel=0, abs=0, nan_ok=True
        )


def test_partials_evaluated_together_read_as_each_alone():
    """One that numpy cannot evaluate beside ones it can, one sympy left
    unevaluated, and one that is not a number at the point."""
    derivs = [
        ("a", x * y),
        ("b", sp.zeta(x + 2)),
        ("c", None),
        ("d", x**y * sp.log(x)),
        ("e", sp.Symbol("z") + x),
    ]
    kept = cg._CompiledPartials(derivs)
    for point in ({x: 3.0, y: 2.0}, {x: 0.0, y: 0.5}, {x: 3.0, y: -1.0}):
        got = dict(kept.values(point))
        assert got["c"] is None
        assert isinstance(got["e"], TypeError)  # z has no value
        for name in "abd":
            want = partial_value_as_it_was(dict(derivs)[name], point)
            assert got[name] == pytest.approx(want, rel=0, abs=0, nan_ok=True)


def test_an_evaluator_is_compiled_once():
    kept = cg._CompiledPartials([("p", x * y + 1), ("q", x - y)])
    assert kept.values({x: 2.0, y: 3.0}) == [("p", 7.0), ("q", -1.0)]
    fn = kept._fn
    assert fn is not None
    assert kept.values({x: 1.0, y: 1.0}) == [("p", 2.0), ("q", 0.0)]
    assert kept._fn is fn


def test_a_partial_numpy_cannot_give_is_compiled_alone_once(monkeypatch):
    built = []
    lambdify = sp.lambdify
    monkeypatch.setattr(sp, "lambdify", lambda *a, **kw: built.append(a[1]) or lambdify(*a, **kw))
    kept = cg._CompiledPartials([("p", sp.zeta(x)), ("q", x * y)])
    for _ in range(3):
        got = dict(kept.values({x: 2.0, y: 3.0}))
        assert got == {"p": pytest.approx(math.pi**2 / 6, rel=1e-12), "q": 6.0}
    assert len(built) == 3  # the two together, then each alone
