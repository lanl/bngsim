"""Sensitivities that came from finite differences where an exact derivative exists.

Two places on the default engine:

- Issue #2096: the sensitivity jump at an event read the derivatives of the
  value it assigns from a central difference. ``X = xr`` gave dX/dxr =
  1.0000000000437586 for 1, the same at every rtol. They now come from dual
  numbers, and the difference only says whether the value is smooth there.
- Issue #2081: a rate law that calls ``hypot``, ``erf``, ``asinh``, ``acosh``,
  ``atanh``, ``cot``, ``sec`` or ``csc`` put the whole model on CVODES'
  difference quotient, which cannot meet a tight rtol: ``erf`` took 41,337
  steps at rtol 1e-10, where a law with an exact right-hand side takes about
  200.

Every expected value is a closed form, or an integral of one by quadrature.
"""

from __future__ import annotations

import math

import bngsim
import numpy as np
import pytest


def _has_cc() -> bool:
    from bngsim import _codegen as cg

    try:
        cg._find_c_compiler()
        return True
    except Exception:
        return False


needs_cc = pytest.mark.skipif(not _has_cc(), reason="no C compiler available")

EPS = np.finfo(float).eps

# ─── What an event assigns (issue #2096) ─────────────────────────────────────


def _after_event(text, params, species="X", rtol=1e-12):
    """The row of ``species`` just after the event at 1.37, before anything flows."""
    model = bngsim.Model.from_antimony_string(text)
    run = bngsim.Simulator(model, method="ode", sensitivity_params=params).run(
        sample_times=[0.0, 1.5, 3.0], rtol=rtol, atol=rtol * 1e-2
    )
    row = list(run.species_names).index(species)
    return np.asarray(run.species)[1, row], np.asarray(run.sensitivities)[1, row, :]


@pytest.mark.parametrize("xr", [2.0, 3.7, 4.5])
@pytest.mark.parametrize("rtol", [1e-6, 1e-12])
def test_a_species_set_to_a_parameter_has_a_slope_of_one(xr, rtol):
    text = f"species X; X = 1; xr = {xr}; J0: -> X; 1; E1: at (time >= 1.37): X = xr\n"
    _x, s = _after_event(text, ["xr"], rtol=rtol)
    assert s[0] == 1.0


#: The value assigned, and its partials in A, p and q at A = 2.5, p = 0.7 and q = 3.
ASSIGNED = {
    "a-product": ("p*A", lambda A, p, q: (p, A, 0.0)),
    "a-dose-beside-a-large-offset": ("A + p + 1e6*q", lambda A, p, q: (1.0, 1.0, 1e6)),
    "a-hill-law": (
        "p*A^4/(q^4 + A^4)",
        lambda A, p, q: (
            p * 4 * A**3 * q**4 / (q**4 + A**4) ** 2,
            A**4 / (q**4 + A**4),
            -p * A**4 * 4 * q**3 / (q**4 + A**4) ** 2,
        ),
    ),
    "a-branch-away-from-its-edge": (
        "piecewise(p*A, A > 1, q)",
        lambda A, p, q: (p, A, 0.0),
    ),
    "an-exponential": (
        "exp(-p*A) + q",
        lambda A, p, q: tuple(v * math.exp(-p * A) for v in (-p, -A)) + (1.0,),
    ),
}


@pytest.mark.parametrize("name", sorted(ASSIGNED))
def test_the_partials_of_an_assigned_value_are_exact(name):
    """A does not flow, so dX/dA0, dX/dp and dX/dq after the event are the partials."""
    value, partials = ASSIGNED[name]
    text = (
        "species A, X; A0 = 2.5; A = A0; X = 1; p = 0.7; q = 3\n"
        f"J0: -> X; 1\nJ1: A -> ; 0*A\nE1: at (time >= 1.37): X = {value}\n"
    )
    _x, s = _after_event(text, ["A0", "p", "q"])
    np.testing.assert_allclose(s, partials(2.5, 0.7, 3.0), rtol=64 * EPS, atol=0)


def test_a_value_read_through_a_rule_and_a_derived_parameter_is_exact():
    text = (
        "species A, X; A = 2.5; X = 1; p = 0.7; pd := p*p\n"
        "u := pd*A; J0: -> X; 1; E1: at (time >= 1.37): X = u*A\n"
    )
    _x, s = _after_event(text, ["p"])
    assert s[0] == pytest.approx(2 * 0.7 * 2.5**2, rel=64 * EPS)


def test_a_value_that_reads_the_time_moves_with_the_time_of_the_event():
    """X = sin(time) at te, then X' = 1: dX/dte = cos(te) - 1."""
    text = "species X; X = 1; te = 1.37; J0: -> X; 1; E1: at (time >= te): X = sin(time)\n"
    _x, s = _after_event(text, ["te"])
    assert s[0] == pytest.approx(math.cos(1.37) - 1.0, rel=1e-14)


def test_a_compartment_volume_that_the_value_follows_keeps_its_difference():
    """A's amount is 3 whatever V is, so dX/dV = q. The run holds A's concentration, 3/V, and
    reads the amount as V times that: -2 of dX/dV comes through the concentration and +2
    through V, which the dual evaluation does not follow. It would leave 999,998, too near
    the difference's 1,000,002 less 2 for the check between the two to see."""
    text = (
        "compartment V = 1.5; substanceOnly species A in V; species X; A = 3; X = 1; q = 1e6\n"
        "J0: -> X; 1; E1: at (time >= 1.37): X = q*V + A\n"
    )
    x, s = _after_event(text, ["V"])
    assert x == pytest.approx(1.5e6 + 3 + 0.13, rel=1e-12)
    assert s[0] == pytest.approx(1e6, rel=1e-8)


def test_without_the_dual_evaluation_the_difference_stands(monkeypatch):
    monkeypatch.setenv("BNGSIM_NO_DUAL_NUMBERS", "1")
    text = "species X; X = 1; xr = 3.7; J0: -> X; 1; E1: at (time >= 1.37): X = xr\n"
    _x, s = _after_event(text, ["xr"])
    assert s[0] == pytest.approx(1.0, rel=1e-9)
    assert s[0] != 1.0


@pytest.mark.parametrize("value", ["abs(X - 2.37)", "piecewise(p, X >= 2.37, 0)"])
def test_a_value_that_bends_or_steps_where_it_is_read_is_still_refused(value):
    """X reaches 2.37 as the event fires."""
    text = (
        "species X, Z; X = 1; Z = 0; p = 1; k = 1\n"
        f"J0: -> X; k; E1: at (time >= 1.37): Z = {value}\n"
    )
    with pytest.raises(bngsim.SimulationError, match="not smooth"):
        _after_event(text, ["k"], "Z")


# ─── Rate laws that call a smooth function (issue #2081) ─────────────────────

DRAIN = """begin parameters
    1 kd 0.2
    2 x0 10.0
    3 c 1.0
end parameters
begin functions
    1 xr() -kd
    2 yr() {law}
end functions
begin species
    1 X() x0
    2 Y() 0
end species
begin reactions
    1 0 1 xr
    2 0 2 yr
end reactions
begin groups
    1 Xobs 1
end groups
"""

#: law, its value at x with c = 1, and its partial in c.
LAWS = {
    "hypot": ("hypot(Xobs,c)", lambda x: math.hypot(x, 1), lambda x: 1 / math.hypot(x, 1)),
    "erf": (
        "erf(c*Xobs/5)",
        lambda x: math.erf(x / 5),
        lambda x: x / 5 * 2 / math.sqrt(math.pi) * math.exp(-((x / 5) ** 2)),
    ),
    "asinh": ("asinh(c*Xobs)", math.asinh, lambda x: x / math.sqrt(1 + x * x)),
    "acosh": ("acosh(c*Xobs)", math.acosh, lambda x: x / math.sqrt(x * x - 1)),
    "atanh": (
        "atanh(c*Xobs/20)",
        lambda x: math.atanh(x / 20),
        lambda x: x / 20 / (1 - (x / 20) ** 2),
    ),
    "cot": (
        "cot(c*Xobs/9)",
        lambda x: 1 / math.tan(x / 9),
        lambda x: -x / 9 / math.sin(x / 9) ** 2,
    ),
    "sec": (
        "sec(c*Xobs/9)",
        lambda x: 1 / math.cos(x / 9),
        lambda x: x / 9 * math.tan(x / 9) / math.cos(x / 9),
    ),
    "csc": (
        "csc(c*Xobs/9)",
        lambda x: 1 / math.sin(x / 9),
        lambda x: -x / 9 / math.tan(x / 9) / math.sin(x / 9),
    ),
}


def _gauss(f, a, b, pieces=40):
    """The integral of a smooth f over (a, b), to rounding."""
    nodes, weights = np.polynomial.legendre.leggauss(20)
    edges = np.linspace(a, b, pieces + 1)
    half = (edges[1] - edges[0]) / 2
    return math.fsum(
        w * f(mid + half * z) * half
        for mid in (edges[:-1] + edges[1:]) / 2
        for z, w in zip(nodes, weights, strict=True)
    )


def _drain(tmp_path, law, rtol):
    path = tmp_path / "drain.net"
    path.write_text(DRAIN.format(law=law))
    sim = bngsim.Simulator(
        bngsim.Model.from_net(str(path)), method="ode", sensitivity_params=["kd", "c"]
    )
    run = sim.run(t_span=(0, 20), n_points=5, rtol=rtol, atol=rtol * 1e-2, max_steps=20_000)
    return sim, run


@needs_cc
@pytest.mark.parametrize("name", sorted(LAWS))
def test_a_smooth_call_gets_the_exact_right_hand_side(tmp_path, name):
    """X = 10 - kd t reaches 6 at T = 20, so Y(T) is the integral of the law over X from 6 to
    10, over kd, and dY/dkd, the integral of -t f'(X), is (T f(6) - Y)/kd by parts."""
    law, f, f_c = LAWS[name]
    sim, run = _drain(tmp_path, law, 1e-12)
    assert sim.has_analytic_sens_rhs, sim.sens_rhs_decline_reason
    # About 41,000 for erf at rtol 1e-10 on the difference quotient.
    assert run.solver_stats["n_steps"] < 1500
    kd, t_end = 0.2, 20.0
    y = _gauss(f, 6.0, 10.0) / kd
    assert np.asarray(run.species)[-1, 1] == pytest.approx(y, rel=1e-10)
    dkd, dc = np.asarray(run.sensitivities)[-1, 1, :]
    assert dkd == pytest.approx((t_end * f(6.0) - y) / kd, rel=1e-9)
    assert dc == pytest.approx(_gauss(f_c, 6.0, 10.0) / kd, rel=1e-9)


ORIGIN = """begin parameters
    1 k 0.3
    2 q 1.0
    3 z 0
end parameters
begin functions
    1 f() {law}
end functions
begin species
    1 X() 0
    2 Y() 0
    3 P() 0
end species
begin reactions
    1 0 1 k
    2 1 0 q
    3 0 2 k
    4 2 0 q
    5 0 3 f
end reactions
begin groups
    1 Xo 1
    2 Yo 2
end groups
"""


@needs_cc
@pytest.mark.parametrize(("law", "size"), [("hypot(Xo,Yo)", math.sqrt(2)), ("hypot(Xo,z)", 1.0)])
def test_hypot_runs_from_its_origin(tmp_path, law, size):
    """X = Y = k(1 - e^-t), so P(5) = size k (5 - 1 + e^-5). The partial of hypot is 0/0
    at t = 0, where a run has to start all the same."""
    path = tmp_path / "origin.net"
    path.write_text(ORIGIN.format(law=law))
    sim = bngsim.Simulator(
        bngsim.Model.from_net(str(path)), method="ode", sensitivity_params=["k"]
    )
    assert sim.has_analytic_sens_rhs
    run = sim.run(t_span=(0, 5), n_points=3, rtol=1e-10, atol=1e-12)
    want = size * (4 + math.exp(-5))
    assert np.asarray(run.species)[-1, 2] == pytest.approx(0.3 * want, rel=1e-8)
    assert np.asarray(run.sensitivities)[-1, 2, 0] == pytest.approx(want, rel=1e-8)


# ─── The laws #2081 was filed for, which the default engine settled ──────────


@needs_cc
@pytest.mark.parametrize("law", ["max(Xobs,0)^1.5", "abs(Xobs)^1.5"])
def test_a_clamp_under_a_power_takes_the_steps_of_the_law_without_it(tmp_path, law):
    """On the previous engine these took 19 million steps at rtol 1e-12."""
    _sim, plain = _drain(tmp_path, "Xobs^1.5", 1e-12)
    _sim, run = _drain(tmp_path, law, 1e-12)
    assert run.solver_stats["n_steps"] <= 1.5 * plain.solver_stats["n_steps"]
    exact = 2 * (10**2.5 - 6**2.5)
    assert np.asarray(run.species)[-1, 1] == pytest.approx(exact, rel=1e-10)


# d(body)/dA at K = 2, for a function of the state that no rate law calls (issue #1744).
OUTPUTS = {
    "hypot(Atot,K)": lambda a: a / math.hypot(a, 2.0),
    "cot(Atot/K)": lambda a: -0.5 / math.sin(a / 2) ** 2,
    "sec(Atot/K/5)": lambda a: 0.1 * math.tan(a / 10) / math.cos(a / 10),
    "csc(Atot/K)": lambda a: -0.5 * math.cos(a / 2) / math.sin(a / 2) ** 2,
}


@pytest.mark.parametrize("body", sorted(OUTPUTS))
def test_an_output_that_calls_one_has_its_sensitivity(tmp_path, body):
    net = tmp_path / "m.net"
    net.write_text(
        "begin parameters\n 1 s 1.5\n 2 k 0.3\n 3 K 2.0\nend parameters\n"
        "begin species\n 1 A() 1.0\nend species\n"
        "begin reactions\n 1 0 1 s\n 2 1 0 k\nend reactions\n"
        "begin groups\n 1 Atot 1\nend groups\n"
        f"begin functions\n 1 out() {body}\nend functions\n"
    )
    sim = bngsim.Simulator(bngsim.Model.from_net(net), method="ode", sensitivity_params=["k"])
    result = sim.run(sample_times=[0.0, 1.0, 2.0], rtol=1e-10, atol=1e-12)
    slope = result.output_sensitivities("expression:out")[-1, 0, 0]
    expected = OUTPUTS[body](result.species[-1, 0]) * result.sensitivities[-1, 0, 0]
    assert slope == pytest.approx(expected, rel=1e-12)


# ─── hypot at its corner, where nothing moves off it ─────────────────────────

AT_REST = """begin parameters
    1 ks 0
    2 kd 0.5
    3 a 0
    4 b 0
    5 kr {kr}
end parameters
begin functions
    1 amp() hypot(Xobs,Xobs)
    2 rate() {law}
end functions
begin species
    1 X() 0
    2 P() 0
end species
begin reactions
    1 0 1 ks
    2 1 0 kd
    3 0 2 rate
end reactions
begin groups
    1 Xobs 1
end groups
"""


def _at_rest(tmp_path, params, kr="1", law="kr"):
    net = tmp_path / "m.net"
    net.write_text(AT_REST.format(kr=kr, law=law))
    sim = bngsim.Simulator(bngsim.Model.from_net(net), method="ode", sensitivity_params=params)
    return sim.run(sample_times=[0.0, 2.0, 4.0], rtol=1e-9, atol=1e-12)


def test_an_output_on_the_corner_of_hypot_reports_no_slope(tmp_path):
    """0 is the slope of neither side, and an optimizer stops on it."""
    result = _at_rest(tmp_path, ["ks"])
    assert np.isnan(result.output_sensitivities("expression:amp")[1:, 0, 0]).all()


@pytest.mark.parametrize("params", [["a"], ["b"]])
@pytest.mark.parametrize("written", [{"kr": "1+hypot(a,b)"}, {"law": "1+hypot(a,b)"}])
def test_a_parameter_on_the_corner_of_hypot_is_refused(tmp_path, params, written):
    with pytest.raises(bngsim.SensitivityUnsupportedError, match="hypot"):
        _at_rest(tmp_path, params, **written)


def test_a_law_that_is_smooth_through_the_corner_is_not_refused(tmp_path):
    result = _at_rest(tmp_path, ["a"], law="1+hypot(a^2,a^2)+3*a")
    assert result.sensitivities[-1, 1, 0] == pytest.approx(12.0, rel=1e-8)


# ─── What the event reads through a volume ───────────────────────────────────


@pytest.mark.parametrize(
    ("value", "slope"),
    [("A", 0.0), ("R", 0.0), ("A*B", None)],
)
def test_a_value_that_reads_an_amount_moves_with_the_volume(value, slope):
    """An amount is a concentration times a volume that the value does not name."""
    text = (
        "compartment V = 2, W = 5; substanceOnly species A in V; species B in V, X in W;"
        "A = 2.5; B = 1; X = 1; R := 3*A; J1: A -> ; 0.1*A;"
        f"E1: at (time >= 1.37): X = {value}"
    )

    def run(volume, **kw):
        model = bngsim.Model.from_antimony_string(text)
        model.set_param("V", volume)
        sim = bngsim.Simulator(model, method="ode", **kw)
        return sim.run(sample_times=[0.0, 1.5, 3.0], rtol=1e-11, atol=1e-13)

    result = run(2.0, sensitivity_params=["V"])
    x = list(result.species_names).index("X")
    if slope is None:
        h = 1e-4
        slope = (run(2.0 + h).species[-1, x] - run(2.0 - h).species[-1, x]) / (2 * h)
    assert result.sensitivities[-1, x, 0] == pytest.approx(slope, abs=1e-6)
