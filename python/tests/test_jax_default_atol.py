"""``differentiable_solve`` takes ``atol`` as ``Simulator.run`` does, and its
default warns as ``run``'s does (issue #1420).

``run()`` raises :class:`bngsim.AtolScaleWarning` only where the caller chose no
atol (#1361). ``differentiable_solve`` declared ``atol = 1e-8`` and passed that
on, so ``run()`` read it as the caller's choice and never warned. That covered
two cases where the default's per-species scale does not reach: a model whose
species all start at 0, which came back 12% off, and the run a gradient takes on
a model whose sensitivities fall back to CVODES' difference quotient, which keeps
the scalar. ``float(atol)`` also refused every other form ``run`` takes:
``"auto"``, an ``ExactAtol``, a ``TrackingAtol``, a vector, and ``"tracking"``,
the remedy the warning names. The default is ``None`` now, which is
``Simulator``'s default with its warning, and every form is passed on.

That gradient's run now reads the scalar as the plain call does (issue #1446):
kept as given, it integrated another trajectory than the plain call's, and
``jax.value_and_grad`` returned that trajectory's value and gradient. Below
rtol 1e-8, finer than the quotient resolves, it integrates at rtol 1e-8.
"""

from __future__ import annotations

import os
import warnings

import bngsim
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")

from bngsim.jax import differentiable_solve  # noqa: E402

jax.config.update("jax_enable_x64", True)

# A made at kp from nothing and lost at kd, and B made from A: A(t) =
# (kp/kd)(1 - exp(-kd t)), which settles at 1e-9, from a start where every
# species is 0. The default per-species atol has no scale to take, so it is the
# scalar 1e-8, above both species all run.
FROM_ZERO = """begin parameters
    1 kp 1e-12
    2 kd 1e-3
end parameters
begin species
    1 A() 0
    2 B() 0
end species
begin reactions
    1 0 1 kp
    2 1 0 kd
    3 1 1,2 kd
    4 2 0 kd
end reactions
"""
KP, KD, T_END = 1e-12, 1e-3, 5000.0
A_END = KP / KD * (1.0 - np.exp(-KD * T_END))
# dA(T)/dkp and dA(T)/dkd of the closed form.
A_END_GRAD = [
    (1.0 - np.exp(-KD * T_END)) / KD,
    -KP / KD**2 * (1.0 - np.exp(-KD * T_END)) + KP / KD * T_END * np.exp(-KD * T_END),
]

# #1361's binding model, species near 1e-9 M. Each takes its own scale under the
# default, the same ceiling as an explicit 1e-8.
BINDING = """begin parameters
    1 kf 1e6
    2 kr 1e-3
end parameters
begin species
    1 A() 1e-9
    2 B() 2e-9
    3 C() 0
end species
begin reactions
    1 1,2 3 kf
    2 3 1,2 kr
end reactions
"""

# The binding model plus D made at a rate law the
# analytic sensitivity RHS declines (clamp with a parameter for its upper
# bound), which puts every column on CVODES' difference quotient. A plain run
# takes each species' scale from the start and gives A(5000) = 4.142e-10; a
# Simulator run with sensitivities on the quotient keeps the scalar
# (Simulator._run_atol), and gives -8.36e-10. D does not reach A, B or C.
#
# The bound is 1e3, not issue #1446's 1e300: each sensitivity column's
# tolerance is atol / |p|, which is subnormal at 1e300 under any atol below
# the scalar. In one call the gradient is then the same at 1e300 as at 1e3,
# but with chunk_size=1 the column of `big` fails alone, as it does under
# atol="tracking" on main too.
BINDING_ON_THE_QUOTIENT = """begin parameters
    1 kf 1e6
    2 kr 1e-3
    3 kc 1e-15
    4 big 1e3
end parameters
begin functions
    1 fD() kc*clamp(0.5,Aobs,big)
end functions
begin species
    1 A() 1e-9
    2 B() 2e-9
    3 C() 0
    4 D() 0
end species
begin reactions
    1 1,2 3 kf
    2 3 1,2 kr
    3 0 4 fD
end reactions
begin groups
    1 Aobs 1
end groups
"""
BINDING_A_END = 4.142139124e-10  # A(5000) at rtol 1e-12, atol 1e-22

# A at 10 lost at k, Y made at kb·A, from 0, beside B at 1e-4, and Z made at the
# same clamp, which puts every column on the difference quotient. Y(T) =
# 10·kb·(1 - exp(-k·T))/k. Y, Z and C start at 0, so their scale at the start is
# B's; to T = 6 they reach 29.9, 55.0 and 6.
MIXED_ON_THE_QUOTIENT = """begin parameters
    1 k 1.0
    2 kb 3.0
    3 kc 5.0
    4 one 1.0
    5 big 1e3
end parameters
begin functions
    1 fY() kb*Aobs
    2 fZ() kc*clamp(0.5,Aobs,big)
end functions
begin species
    1 A() 10.0
    2 Y() 0
    3 Z() 0
    4 C() 0
    5 B() 1e-4
end species
begin reactions
    1 1 0 k
    2 0 2 fY
    3 0 3 fZ
    4 0 4 one
end reactions
begin groups
    1 Aobs 1
end groups
"""

# A at 10 into I at k, and I lost at kd: I rises to 3.7 near t = 0.2 and is
# back near 1e-11 at T = 6. Z is made at a clamp, which puts every column on
# the difference quotient.
TRANSIENT_ON_THE_QUOTIENT = """begin parameters
    1 k 5.0
    2 kd 5.5
    3 kc 1.0
    4 big 1e3
end parameters
begin functions
    1 fZ() kc*clamp(0.5,Aobs,big)
end functions
begin species
    1 A() 10.0
    2 I() 0
    3 Z() 0
    4 B() 1e-4
end species
begin reactions
    1 1 2 k
    2 2 0 kd
    3 0 3 fZ
end reactions
begin groups
    1 Aobs 1
end groups
"""

# X grows from 1e-6 at r and is lost in pairs at rK, so it rises nine decades
# to about 1e3. D is made at a clamp, which puts every column on the difference
# quotient, and does not reach X: GROWTH_ON_THE_QUOTIENT without D, whose
# sensitivity RHS is analytic, is the reference.
GROWTH_ON_THE_QUOTIENT = """begin parameters
    1 r 1.0
    2 rK 1e-3
    3 kc 1e-15
    4 big 1e3
end parameters
begin functions
    1 fD() kc*clamp(0.5,Xobs,big)
end functions
begin species
    1 X() 1e-6
    2 D() 0
    3 S() 1.0
end species
begin reactions
    1 1 1,1 r
    2 1,1 1 rK
    3 0 2 fD
end reactions
begin groups
    1 Xobs 1
end groups
"""


def _load(tmp_path, text):
    path = tmp_path / "model.net"
    path.write_text(text)
    return bngsim.Model.from_net(str(path))


@pytest.fixture
def from_zero(tmp_path):
    return _load(tmp_path, FROM_ZERO)


def _scale_warnings(caught):
    return [w for w in caught if issubclass(w.category, bngsim.AtolScaleWarning)]


def _solve(model, **kw):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        y = differentiable_solve(model, jnp.array([KP, KD]), (0.0, T_END), 51, **kw)
    return np.asarray(y), _scale_warnings(caught)


@pytest.mark.parametrize("kw", [{}, {"chunk_size": 1}], ids=["one call", "chunked"])
def test_the_default_atol_warns_where_the_start_gives_no_scale(from_zero, kw):
    """It came back 12% off, with no warning, on either path."""
    y, scale = _solve(from_zero, **kw)
    assert len(scale) == 1
    assert "'A()', 'B()'" in str(scale[0].message)
    assert "atol='tracking'" in str(scale[0].message)
    assert abs(y[-1, 0] - A_END) > 0.1 * A_END  # the trajectory the warning is about


def test_an_atol_the_caller_chose_is_not_second_guessed(from_zero):
    _, scale = _solve(from_zero, atol=1e-8)
    assert scale == []


@pytest.mark.parametrize("kw", [{}, {"chunk_size": 1}], ids=["one call", "chunked"])
def test_the_remedy_the_warning_names_is_taken_and_differentiated(from_zero, kw):
    """``atol="tracking"`` was refused. It gives the closed form, value and
    gradient, with no warning."""
    y, scale = _solve(from_zero, atol="tracking", **kw)
    assert scale == []
    assert y[-1, 0] == pytest.approx(A_END, rel=1e-6)

    def a_end(p):
        return differentiable_solve(from_zero, p, (0.0, T_END), 51, atol="tracking", **kw)[-1, 0]

    grad = np.asarray(jax.grad(a_end)(jnp.array([KP, KD])))
    np.testing.assert_allclose(grad, A_END_GRAD, rtol=1e-6)


@pytest.mark.parametrize(
    "atol",
    [
        None,
        1e-8,
        "auto",
        "tracking",
        bngsim.ExactAtol(1e-8),
        bngsim.TrackingAtol(decades=6),
        [1e-20, 1e-20, 1e-20],
        np.array([1e-20, 1e-20, 1e-20]),
    ],
    ids=["None", "scalar", "auto", "tracking", "ExactAtol", "TrackingAtol", "list", "array"],
)
def test_every_atol_run_takes_reaches_run_as_given(tmp_path, atol):
    """The trajectory is ``Simulator.run``'s at the same atol, to the bit, on
    the binding model, where ``ExactAtol(1e-8)`` and the ceiling ``1e-8``
    differ. Every form but a number and None raised before."""
    p = jnp.array([1e6, 1e-3])
    y = differentiable_solve(_load(tmp_path, BINDING), p, (0.0, 5000.0), 51, atol=atol)
    run = bngsim.Simulator(_load(tmp_path, BINDING), method="ode").run(
        t_span=(0.0, 5000.0), n_points=51, atol=atol
    )
    np.testing.assert_array_equal(np.asarray(y), np.asarray(run.species))


@pytest.mark.parametrize("atol", ["fine", True], ids=["unknown token", "bool"])
def test_an_atol_run_does_not_take_is_refused(from_zero, atol):
    """By ``run``, which names what it takes. ``float(True)`` ran at 1.0."""
    with pytest.raises(ValueError, match=r"run\(atol=\.\.\.\)"):
        differentiable_solve(from_zero, jnp.array([KP, KD]), (0.0, 1.0), 3, atol=atol)


def test_the_warning_names_the_callers_line(from_zero):
    """Not a line of JAX's custom-JVP machinery, which the solve runs inside:
    ``jax/_src/api_util.py`` for the plain call and under ``jax.grad`` alike."""

    def a_end(p):
        return differentiable_solve(from_zero, p, (0.0, T_END), 51)[-1, 0]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        a_end(jnp.array([KP, KD]))
        jax.grad(a_end)(jnp.array([KP, KD]))
    scale = _scale_warnings(caught)
    assert len(scale) == 2
    assert {os.path.realpath(w.filename) for w in scale} == {os.path.realpath(__file__)}


def _binding_gradient(tmp_path):
    """dA(5000)/dkf and dA(5000)/dkr of the binding model, from its analytic
    sensitivity RHS at rtol 1e-12: the same as these columns of
    BINDING_ON_THE_QUOTIENT, whose D does not reach A, and taken off no
    difference quotient. A central difference of plain runs at the same
    tolerance agrees to 3e-9."""
    sim = bngsim.Simulator(_load(tmp_path, BINDING), method="ode", sensitivity_params=["kf", "kr"])
    assert sim.has_analytic_sens_rhs
    run = sim.run(t_span=(0.0, 5000.0), n_points=51, rtol=1e-12, atol=1e-24)
    return np.asarray(run.sensitivities)[-1, 0, :]


@pytest.mark.previous_engine
@pytest.mark.parametrize("kw", [{}, {"chunk_size": 1}], ids=["one call", "chunked"])
def test_a_gradient_on_the_difference_quotient_is_the_plain_calls(tmp_path, kw):
    """Issue #1446. The run a gradient takes on a model whose sensitivities
    fall back to the difference quotient kept the scalar, and A went to
    -8.36e-10 under it, with a warning, where the plain call gave 4.14e-10 and
    none. ``jax.value_and_grad`` returned that run's value, and its dA/dkr was
    4.5 times the analytic one in one call and 6.9 times chunked. It reads the
    scalar as the plain call does now: one trajectory, the right one, and the
    gradient of it."""
    reference = _binding_gradient(tmp_path)
    model = _load(tmp_path, BINDING_ON_THE_QUOTIENT)
    probe = bngsim.Simulator(model.clone(), method="ode", sensitivity_params=["kr"])
    assert not probe.has_analytic_sens_rhs
    p = jnp.array([model.get_param(n) for n in model.primary_param_names])

    def solve(q):
        return differentiable_solve(model, q, (0.0, 5000.0), 51, **kw)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        plain = np.asarray(solve(p))
        primal, _ = jax.jvp(solve, (p,), (jnp.ones_like(p),))
        value, grad = jax.value_and_grad(lambda q: solve(q)[-1, 0])(p)
    assert _scale_warnings(caught) == []
    # The gradient's run includes the sensitivities in its error test, so its
    # steps are not the plain call's: the same trajectory, not the same bits.
    np.testing.assert_allclose(np.asarray(primal), plain, rtol=1e-5, atol=1e-15)
    assert float(value) == pytest.approx(plain[-1, 0], rel=1e-5)
    assert float(value) == pytest.approx(BINDING_A_END, rel=1e-5)
    grad = np.asarray(grad)
    np.testing.assert_allclose(grad[:2], reference, rtol=1e-4)
    np.testing.assert_array_equal(grad[2:], 0.0)  # kc and big make only D


def test_an_atol_the_caller_chose_reaches_the_gradient_as_the_plain_call(tmp_path):
    """A scalar the caller passes is read as a ceiling by the plain call, and
    so by the gradient's run (issue #1446). At ``atol=1e-8`` that run's value
    was -8.36e-10 too, with no warning."""
    model = _load(tmp_path, BINDING_ON_THE_QUOTIENT)
    p = jnp.array([model.get_param(n) for n in model.primary_param_names])

    def a_end(q):
        return differentiable_solve(model, q, (0.0, 5000.0), 51, atol=1e-8)[-1, 0]

    plain = float(a_end(p))
    value, _ = jax.value_and_grad(a_end)(p)
    assert float(value) == pytest.approx(plain, rel=1e-5)
    assert float(value) == pytest.approx(BINDING_A_END, rel=1e-5)


def _count_steps(monkeypatch):
    """The steps of every ``Simulator.run`` from here on, each failing past
    20 s, where a run that would not end fails."""
    steps = []
    run = bngsim.Simulator.run

    def counted(self, *args, **kwargs):
        kwargs.setdefault("timeout", 20.0)
        result = run(self, *args, **kwargs)
        steps.append(result.solver_stats["n_steps"])
        return result

    monkeypatch.setattr(bngsim.Simulator, "run", counted)
    return steps


@pytest.mark.previous_engine
def test_a_tight_rtol_gradient_on_the_difference_quotient_ends(tmp_path, monkeypatch):
    """Read at rtol of each species' scale at the start, the scalar held Y, Z
    and C to 1e-16 at rtol 1e-12, and the difference quotient cannot resolve a
    sensitivity that finely. With the ceiling read at rtol 1e-8 and the run at
    1e-12, the gradient's run took 23 million steps and 35 s, its
    ``max_steps`` notwithstanding. Run at rtol 1e-8, it takes 222 (issue
    #1446)."""
    model = _load(tmp_path, MIXED_ON_THE_QUOTIENT)
    probe = bngsim.Simulator(model.clone(), method="ode", sensitivity_params=["k"])
    assert not probe.has_analytic_sens_rhs
    steps = _count_steps(monkeypatch)
    p = jnp.array([model.get_param(n) for n in model.primary_param_names])
    t_end = 6.0
    value, grad = jax.value_and_grad(
        lambda q: differentiable_solve(model, q, (0.0, t_end), 3, rtol=1e-12)[-1, 1]
    )(p)
    assert steps and max(steps) < 5_000
    k, kb = 1.0, 3.0
    tail = np.exp(-k * t_end)
    assert float(value) == pytest.approx(10.0 * kb * (1.0 - tail) / k, rel=1e-7)
    grad = np.asarray(grad)
    dk = 10.0 * kb * (t_end * tail / k - (1.0 - tail) / k**2)
    np.testing.assert_allclose(grad[:2], [dk, 10.0 * (1.0 - tail) / k], rtol=1e-6)
    np.testing.assert_array_equal(grad[2:], 0.0)  # kc, one and big do not reach Y


def test_a_tight_rtol_gradient_at_two_points_ends(tmp_path, monkeypatch):
    """A gradient of Z(6) at two output points, at rtol 1e-12. I peaks between
    them and is near 1e-11 at both, so no reading of the points gives it its
    scale: held to 1e-8 of its peak at those points, the gradient's run did
    not end in 60 s. Run at rtol 1e-8, it takes 600 steps (issue #1446)."""
    model = _load(tmp_path, TRANSIENT_ON_THE_QUOTIENT)
    steps = _count_steps(monkeypatch)
    p = jnp.array([model.get_param(n) for n in model.primary_param_names])
    value, grad = jax.value_and_grad(
        lambda q: differentiable_solve(model, q, (0.0, 6.0), 2, rtol=1e-12)[-1, 2]
    )(p)
    assert steps and max(steps) < 5_000
    # A = 10·exp(-k·t) falls to the clamp's 0.5 at t1 = ln(20)/k, so
    # Z(T) = kc·((9.5 - 0.5·ln 20)/k + 0.5·T), whichever way I goes.
    k, kc, t_end = 5.0, 1.0, 6.0
    bend = 9.5 - 0.5 * np.log(20.0)
    assert float(value) == pytest.approx(kc * (bend / k + 0.5 * t_end), rel=1e-8)
    grad = np.asarray(grad)
    np.testing.assert_allclose(
        grad[[0, 2]], [-kc * bend / k**2, bend / k + 0.5 * t_end], rtol=1e-6
    )
    assert grad[1] == 0.0  # kd moves only I


def _gradient_runs(tmp_path, monkeypatch, text, rtol, **kw):
    """The rtol and tolerance each run a gradient of Y(6) takes on ``text`` at
    ``rtol`` through the JAX bridge integrates at: the default atol's vector,
    ``None`` where every species takes the scalar, or an ``atol`` given in
    ``kw`` as it reaches the run."""
    readings = []
    run_atol = bngsim.Simulator._run_atol

    def spy(self, atol, run_rtol, *args, **kwargs):
        out = run_atol(self, atol, run_rtol, *args, **kwargs)
        if self._ceiling_on_the_quotient:
            readings.append((run_rtol, list(getattr(out, "vector", out) or []) or None))
        return out

    monkeypatch.setattr(bngsim.Simulator, "_run_atol", spy)
    model = _load(tmp_path, text)
    p = jnp.array([model.get_param(n) for n in model.primary_param_names])
    jax.grad(lambda q: differentiable_solve(model, q, (0.0, 6.0), 3, rtol=rtol, **kw)[-1, 1])(p)
    assert readings
    return readings


@pytest.mark.previous_engine
@pytest.mark.parametrize("kw", [{}, {"chunk_size": 1}], ids=["one call", "chunked"])
def test_the_gradients_run_on_the_quotient_integrates_at_what_it_resolves(
    tmp_path, monkeypatch, kw
):
    """At the bridge's default rtol and looser, the gradient's run on the
    quotient takes the plain call's tolerance (issue #1446). Below it, it
    integrates at rtol 1e-8, with the plain call's tolerance at 1e-8. Beside A
    at 1e6, every species takes the scalar, as in the plain call. A vector
    ``atol`` is the caller's own answer, and the run takes it and ``rtol`` as
    given."""
    plain = bngsim.Simulator(_load(tmp_path, MIXED_ON_THE_QUOTIENT), method="ode")
    for rtol, share in ((1e-6, 1e-10), (1e-8, 1e-12)):
        expected = [1e-8, share, share, share, share]
        assert plain._run_atol(None, rtol).vector == pytest.approx(expected, rel=1e-12)
        for run_rtol, vector in _gradient_runs(
            tmp_path, monkeypatch, MIXED_ON_THE_QUOTIENT, rtol, **kw
        ):
            assert run_rtol == rtol
            assert vector == pytest.approx(expected, rel=1e-12)
    for run_rtol, vector in _gradient_runs(
        tmp_path, monkeypatch, MIXED_ON_THE_QUOTIENT, 1e-12, **kw
    ):
        assert run_rtol == 1e-8
        assert vector == pytest.approx([1e-8, 1e-12, 1e-12, 1e-12, 1e-12], rel=1e-12)
    counts = MIXED_ON_THE_QUOTIENT.replace("1 A() 10.0", "1 A() 1e6")
    assert set(_gradient_runs(tmp_path, monkeypatch, counts, 1e-12, **kw)) == {(1e-8, None)}
    given = [1e-8] * 5
    runs = _gradient_runs(tmp_path, monkeypatch, MIXED_ON_THE_QUOTIENT, 1e-12, atol=given, **kw)
    assert {(run_rtol, tuple(vector)) for run_rtol, vector in runs} == {(1e-12, tuple(given))}


@pytest.mark.parametrize("kw", [{}, {"chunk_size": 1}], ids=["one call", "chunked"])
def test_a_tight_rtol_gradient_of_a_species_that_grows_by_decades_is_right(tmp_path, kw):
    """X grows nine decades from 1e-6, at rtol 1e-9. With the ceiling read at
    rtol 1e-8 over each species' peak, X was held to 1e-8 while it was near
    1e-6, and X(20) came out 1.2% off the plain call and dX/dr 0.9% off, as on
    main at every rtol, the default too. Run at rtol 1e-8, both are within
    6e-7, in one call and chunked (issue #1446)."""
    analytic = _load(tmp_path, GROWTH_ON_THE_QUOTIENT.replace("    3 0 2 fD\n", ""))
    sim = bngsim.Simulator(analytic, method="ode", sensitivity_params=["r"])
    assert sim.has_analytic_sens_rhs
    run = sim.run(t_span=(0.0, 20.0), n_points=5, rtol=1e-12, atol=1e-24)
    x_end, reference = run.species[-1, 0], np.asarray(run.sensitivities)[-1, 0, 0]
    assert x_end > 1e2
    model = _load(tmp_path, GROWTH_ON_THE_QUOTIENT)
    p = jnp.array([model.get_param(n) for n in model.primary_param_names])

    def x_at_20(q):
        return differentiable_solve(model, q, (0.0, 20.0), 5, rtol=1e-9, **kw)[-1, 0]

    assert float(x_at_20(p)) == pytest.approx(x_end, rel=1e-6)
    value, grad = jax.value_and_grad(x_at_20)(p)
    assert float(value) == pytest.approx(x_end, rel=1e-5)
    assert float(np.asarray(grad)[0]) == pytest.approx(reference, rel=1e-5)


@pytest.mark.parametrize("kw", [{}, {"chunk_size": 1}], ids=["one call", "chunked"])
def test_a_tight_rtol_gradient_beside_a_large_species_is_the_plain_calls(tmp_path, kw):
    """The binding model beside E, at 10 and barely consumed, at rtol 1e-10.
    With each species' tolerance floored at a hundredth of the largest's, A
    and B, near 1e-9, were held to 1e-9, their own size: the value came out
    2.9% off the plain call and dA/dkr 59% off. Run at rtol 1e-8, the
    gradient's run is within 6e-5 of the plain call, where E's 1e-6 share of
    the floor holds A and B to 1e-4 of their size (issue #1446)."""
    reference = _binding_gradient(tmp_path)
    text = BINDING_ON_THE_QUOTIENT.replace("    4 D() 0\n", "    4 D() 0\n    5 E() 10\n")
    text = text.replace("    3 0 4 fD\n", "    3 0 4 fD\n    4 5 0 kc\n")
    model = _load(tmp_path, text)
    p = jnp.array([model.get_param(n) for n in model.primary_param_names])

    def a_end(q):
        return differentiable_solve(model, q, (0.0, 5000.0), 51, rtol=1e-10, **kw)[-1, 0]

    plain = float(a_end(p))
    assert plain == pytest.approx(BINDING_A_END, rel=1e-6)
    value, grad = jax.value_and_grad(a_end)(p)
    assert float(value) == pytest.approx(plain, rel=1e-3)
    np.testing.assert_allclose(np.asarray(grad)[:2], reference, rtol=1e-3)


@pytest.mark.parametrize("kw", [{}, {"chunk_size": 1}], ids=["one call", "chunked"])
def test_a_tight_rtol_gradient_with_an_analytic_rhs_is_held_to_its_rtol(tmp_path, kw):
    """Running at rtol 1e-8 is the difference quotient's. On a model with an
    analytic sensitivity RHS, the gradient's run at rtol 1e-12 holds each
    species to 1e-12 of its scale, and its gradient is within 1e-9 of the
    reference; held as on the quotient, it was 4e-8 off. The chunked path's
    Simulator builds its sensitivity code only when it runs, and before that
    took every model for one on the quotient."""
    reference = _binding_gradient(tmp_path)
    model = _load(tmp_path, BINDING)
    p = jnp.array([model.get_param(n) for n in model.primary_param_names])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", bngsim.AtolScaleWarning)
        value, grad = jax.value_and_grad(
            lambda q: differentiable_solve(model, q, (0.0, 5000.0), 51, rtol=1e-12, **kw)[-1, 0]
        )(p)
    assert float(value) == pytest.approx(BINDING_A_END, rel=1e-9)
    np.testing.assert_allclose(np.asarray(grad), reference, rtol=1e-9)


def test_the_default_trajectory_and_gradient_are_unchanged(tmp_path):
    """``None`` resolves to the Simulator's own default, the 1e-8 that was
    passed before: the numbers are the same bits."""
    model = _load(tmp_path, BINDING)

    def total(p, **kw):
        return jnp.sum(differentiable_solve(model, p, (0.0, 5000.0), 51, **kw))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", bngsim.AtolScaleWarning)
        p = jnp.array([model.get_param(n) for n in model.primary_param_names])
        default = jax.value_and_grad(total)(p)
        explicit = jax.value_and_grad(lambda q: total(q, atol=1e-8))(p)
    assert float(default[0]) == float(explicit[0])
    np.testing.assert_array_equal(np.asarray(default[1]), np.asarray(explicit[1]))
