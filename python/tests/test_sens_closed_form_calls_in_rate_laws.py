"""A rate law written with ``sum()``, ``avg()``, ``mul()`` or ExprTk's other
smooth calls is read as its closed form wherever a sensitivity reads it (issue
#1803).

The analytic sensitivity right-hand side declined such a law ("calls unsupported
function(s): sum"), so the model ran on CVODES' difference quotient, which is
wrong over a narrow bend (issue #1126). A train of three max()/abs() triangles
of a clock, written with ``sum()``, gave dY/dk_clock = -1.61 for the exact
-1.771375 at rtol 1e-10 and -5.80 at rtol 1e-6, where the ``+`` spelling is right
to 2e-6. Nothing reached Python's warnings. The #1332 kink check, the clock
threshold solver, the comoving and counter-power readers and the smooth-bump
stops parsed the law their own way too, so ``sum()`` was missed or refused where
``+`` was not, and a train of Gaussian bumps written with ``sum()`` had no stops:
Y came back 0 for 8.3 on a plain run.

Oracles: the closed form of the pulse model, Y(30) = 10(1 - exp(-kx·1.5/k_clock));
the ``+`` spelling as a twin, which ``sum`` and ``mul`` must equal bit for bit,
since they are the same arithmetic; and central differences of plain runs.
"""

from __future__ import annotations

import math

import bngsim
import numpy as np
import pytest
from bngsim import _codegen as cg

# ── The issue's model: three triangles of area 0.5 in a clock T ─────────────

PULSE = """begin parameters
    1 k_clock 2.0
    2 kx 1.0
    3 w 0.01
    4 t1 7.0
end parameters
begin functions
    1 pulse() {law}
end functions
begin species
    1 T() 0
    2 X() 10
    3 Y() 0
end species
begin reactions
    1 0 1 k_clock
    2 2 3 pulse
end reactions
begin groups
    1 Tobs 1
end groups
"""

_AREA, _KC, _KX = 1.5, 2.0, 1.0
EXACT = -10 * math.exp(-_KX * _AREA / _KC) * _KX * _AREA / _KC**2  # dY(30)/dk_clock


def _tri(c: int) -> str:
    return f"max(0,1-abs(Tobs-{c})/(w/2))"


_TRIS = [_tri(c) for c in (10, 20, 30)]
PLUS = "kx*(1/w)*(" + "+".join(_TRIS) + ")"
# The same arithmetic as PLUS, so the same column to the last bit.
SAME_ARITHMETIC = {
    "sum": "kx*(1/w)*sum(" + ",".join(_TRIS) + ")",
    "nested_sum": f"kx*(1/w)*sum({_TRIS[0]},sum({_TRIS[1]},{_TRIS[2]}))",
    "mul": "mul(kx,1/w,(" + "+".join(_TRIS) + "))",
}
# Other arithmetic for the same law, so the same column to rounding.
OTHER_ARITHMETIC = {
    "avg": "kx*(3/w)*avg(" + ",".join(_TRIS) + ")",
    "log1p": "log1p(kx)/log(2)*(1/w)*sum(" + ",".join(_TRIS) + ")",
}


def _net(tmp_path, template: str, law: str, name: str = "m.net"):
    path = tmp_path / name
    path.write_text(template.replace("{law}", law))
    return path


def _gate(tmp_path, template: str, law: str) -> str | None:
    """Why the analytic sensitivity RHS declines the model, or None."""
    core = bngsim.Model.from_net(str(_net(tmp_path, template, law, "gate.net")))._core
    return cg._functional_dfdp_terms(core, core.codegen_data())[1]


def _run(tmp_path, template, law, params, t_end, rtol, **values):
    model = bngsim.Model.from_net(str(_net(tmp_path, template, law)))
    for name, value in values.items():
        model.set_param(name, value)
    sim = bngsim.Simulator(model, method="ode", sensitivity_params=params or None)
    return sim.run(t_span=(0.0, t_end), n_points=4, rtol=rtol, atol=rtol / 100)


def _final(tmp_path, template, law, params, t_end, rtol, row, **values):
    result = _run(tmp_path, template, law, params, t_end, rtol, **values)
    y = float(np.asarray(result.species)[-1, row])
    s = np.asarray(result.sensitivities)[-1, row, :] if params else None
    return y, s


@pytest.mark.parametrize("spelling", [*SAME_ARITHMETIC, *OTHER_ARITHMETIC])
def test_a_pulse_train_with_the_call_takes_the_analytic_rhs(tmp_path, spelling):
    law = {**SAME_ARITHMETIC, **OTHER_ARITHMETIC}[spelling]
    assert _gate(tmp_path, PULSE, law) is None


@pytest.mark.parametrize("rtol", [1e-6, 1e-8, 1e-10])
@pytest.mark.parametrize("spelling", list(SAME_ARITHMETIC))
def test_a_pulse_train_written_with_sum_or_mul_is_the_plus_spelling_bit_for_bit(
    tmp_path, spelling, rtol
):
    params = ["kx", "k_clock"]
    y_plus, s_plus = _final(tmp_path, PULSE, PLUS, params, 30.0, rtol, 2)
    y, s = _final(tmp_path, PULSE, SAME_ARITHMETIC[spelling], params, 30.0, rtol, 2)
    assert y == y_plus
    np.testing.assert_array_equal(s, s_plus)


@pytest.mark.parametrize("spelling", list(OTHER_ARITHMETIC))
def test_a_pulse_train_written_with_avg_or_log1p_converges_to_the_exact_column(tmp_path, spelling):
    """On the difference quotient the column was 2.3x off at rtol 1e-6 and 9%
    off at 1e-10, and did not converge."""
    law = OTHER_ARITHMETIC[spelling]
    params = ["kx", "k_clock"]
    _, s_plus = _final(tmp_path, PULSE, PLUS, params, 30.0, 1e-6, 2)
    _, s = _final(tmp_path, PULSE, law, params, 30.0, 1e-6, 2)
    assert s[1] == pytest.approx(s_plus[1], rel=2e-3)
    _, s = _final(tmp_path, PULSE, law, params, 30.0, 1e-10, 2)
    assert s[1] == pytest.approx(EXACT, rel=2e-5)


def test_the_rate_law_jacobian_reads_sum_and_avg_as_their_sums():
    """The J·yS half of the sensitivity RHS, and the analytic Jacobian."""
    from bngsim._jacobian import differentiate_rate_law

    obs, consts = {"A", "B"}, {"k"}
    plus = differentiate_rate_law("k*(A + 2*B)*(A + B)/2", {}, obs, consts)
    called = differentiate_rate_law("k*sum(A, B, B)*avg(A, B)", {}, obs, consts)
    assert plus is not None and called is not None
    assert set(called) == set(plus) == obs
    for name in obs:
        assert (called[name] - plus[name]).simplify() == 0


# ── Smooth laws: the analytic RHS, where they fell back or were refused ─────

SMOOTH = """begin parameters
    1 k1 0.7
    2 K 2.0
    3 k2 0.3
    4 t_on 1.5
end parameters
begin functions
    1 f() {law}
end functions
begin species
    1 A() 1.0
    2 B() 0.5
end species
begin reactions
    1 1 2 f
    2 2 1 k2
end reactions
begin groups
    1 Atot 1
    2 Btot 2
end groups
"""
SMOOTH_PARAMS = ["k1", "K", "k2"]
SMOOTH_VALUES = {"k1": 0.7, "K": 2.0, "k2": 0.3}

#: name: (twin, law with the call). Each twin takes the analytic RHS.
SMOOTH_TWINS = {
    "sum_avg": ("k1*(Atot+K)/(1+(Atot+Btot)/2)", "k1*sum(Atot,K)/(1+avg(Atot,Btot))"),
    "mul": ("k1*Atot*K*0.5", "mul(k1,Atot,K,0.5)"),
    "log1p": ("k1*log(1+Atot/K)", "k1*log1p(Atot/K)"),
    "expm1": ("k1*(exp(Atot/K)-1)", "k1*expm1(Atot/K)"),
    # Refused outright before: the difference quotient took them for calls it
    # does not read.
    "logn": ("k1*log(Atot+K)/log(3)", "k1*logn(Atot+K,3)"),
    "deg2rad": ("k1*(1+sin(Atot*K*_pi/180))", "k1*(1+sin(deg2rad(Atot*K)))"),
}
#: Laws whose twin is declined too (erf has no closed form here): central
#: differences of plain runs are the oracle.
SMOOTH_NO_TWIN = {"erfc": "k1*erfc(Atot/K)", "ncdf": "k1*ncdf(Atot-K)"}


@pytest.mark.parametrize("name", list(SMOOTH_TWINS))
def test_a_smooth_law_with_the_call_takes_the_analytic_rhs_and_matches_its_twin(tmp_path, name):
    twin, law = SMOOTH_TWINS[name]
    assert _gate(tmp_path, SMOOTH, law) is None
    y_twin, s_twin = _final(tmp_path, SMOOTH, twin, SMOOTH_PARAMS, 3.0, 1e-10, 1)
    y, s = _final(tmp_path, SMOOTH, law, SMOOTH_PARAMS, 3.0, 1e-10, 1)
    assert y == pytest.approx(y_twin, rel=1e-12)
    np.testing.assert_allclose(s, s_twin, rtol=1e-9)


def _central_difference(tmp_path, template, law, params, t_end, row, values):
    out = []
    for p in params:
        h = 1e-5 * max(abs(values[p]), 1.0)
        up, _ = _final(tmp_path, template, law, None, t_end, 1e-12, row, **{p: values[p] + h})
        down, _ = _final(tmp_path, template, law, None, t_end, 1e-12, row, **{p: values[p] - h})
        out.append((up - down) / (2 * h))
    return np.asarray(out)


@pytest.mark.parametrize("name", list(SMOOTH_NO_TWIN))
def test_a_smooth_law_with_erfc_or_ncdf_takes_the_analytic_rhs(tmp_path, name):
    law = SMOOTH_NO_TWIN[name]
    assert _gate(tmp_path, SMOOTH, law) is None
    _, s = _final(tmp_path, SMOOTH, law, SMOOTH_PARAMS, 3.0, 1e-10, 1)
    fd = _central_difference(tmp_path, SMOOTH, law, SMOOTH_PARAMS, 3.0, 1, SMOOTH_VALUES)
    np.testing.assert_allclose(s, fd, rtol=1e-5)


# ── Rate laws with conditions: the twin's gate, and the twin's column ───────

#: name: (twin, law with the call). Each twin takes the analytic RHS.
SWITCHED_TWINS = {
    "sum_in_a_value": (
        "if(time() > t_on, k1*Atot + k2, 0)",
        "if(time() > t_on, sum(k1*Atot, k2), 0)",
    ),
    "avg_in_a_value": (
        "if(time() > t_on, (k1*Atot + k2)/2, 0)",
        "if(time() > t_on, avg(k1*Atot, k2), 0)",
    ),
    "mul_in_a_value": (
        "if(time() > t_on, k1*Atot*k2, 0)",
        "if(time() > t_on, mul(k1, Atot, k2), 0)",
    ),
    # The clock threshold solver ran Python's sum, and could not solve mul: the
    # run was refused as a crossing no machinery can locate.
    "sum_in_a_clock_condition": (
        "if(time() - t_on > 0, k1, 0)",
        "if(sum(time(), -t_on) > 0, k1, 0)",
    ),
    "mul_in_a_clock_condition": (
        "if(k2*time() > t_on*k2, k1, 0)",
        "if(mul(k2, time()) > mul(t_on, k2), k1, 0)",
    ),
    "avg_in_a_state_condition": (
        "if((Atot + Btot)/2 > 0.7, k1, 0.1*k1)",
        "if(avg(Atot, Btot) > 0.7, k1, 0.1*k1)",
    ),
}
SWITCHED_PARAMS = ["k1", "k2", "t_on"]


@pytest.mark.parametrize("name", list(SWITCHED_TWINS))
def test_a_switched_law_with_the_call_gets_its_twins_gate_and_column(tmp_path, name):
    twin, law = SWITCHED_TWINS[name]
    assert _gate(tmp_path, SMOOTH, twin) is None
    assert _gate(tmp_path, SMOOTH, law) is None
    y_twin, s_twin = _final(tmp_path, SMOOTH, twin, SWITCHED_PARAMS, 3.0, 1e-10, 1)
    y, s = _final(tmp_path, SMOOTH, law, SWITCHED_PARAMS, 3.0, 1e-10, 1)
    assert y == pytest.approx(y_twin, rel=1e-12)
    np.testing.assert_allclose(s, s_twin, rtol=1e-9, atol=1e-14)


@pytest.mark.parametrize(
    "law",
    ["if(Tobs > t1, sum(kx*0.1, kx*0.05), 0)", "if(Tobs > t1, mul(kx, 0.15), 0)"],
)
def test_a_counter_switched_sum_is_not_taken_for_a_singular_power(tmp_path, law):
    """The counter-power and edge readers parsed a law they could not read as
    holding a singular power of every counter, so the run was refused at the
    crossing ("the edge of a rate law's power that is singular")."""
    twin = "if(Tobs > t1, kx*0.1 + kx*0.05, 0)"
    params = ["kx", "k_clock", "t1"]
    y_twin, s_twin = _final(tmp_path, PULSE, twin, params, 10.0, 1e-8, 2)
    y, s = _final(tmp_path, PULSE, law, params, 10.0, 1e-8, 2)
    assert y == pytest.approx(y_twin, rel=1e-12)
    np.testing.assert_allclose(s, s_twin, rtol=1e-9)


# A window on a counter that starts at T0 and runs at r (issue #948's model), as
# a cube that closes with no singular power: the counter's own columns are plain.
WINDOW = """begin parameters
    1 k0 0.1
    2 k1 2.0
    3 a 3.0
    4 on 4.0
    5 D 4.0
    6 kdeg 0.3
    7 r 1
    8 T0 1.0
end parameters
begin functions
    1 s() (t-on)/D
    2 prod() k0+if(t>=on,if(t<=(on+D),k1*{law},0),0)
end functions
begin species
    1 X() 0
    2 Tc() T0
end species
begin reactions
    1 0 1 prod
    2 1 0 kdeg
    3 0 2 r
end reactions
begin groups
    1 t 2
end groups
"""


@pytest.mark.parametrize("param", ["T0", "r"])
@pytest.mark.parametrize("law", ["sum(s(),0)*(1-s())^(a-1)", "mul(s(),(1-s())^(a-1))"])
def test_a_counters_own_column_under_the_call_is_its_twins(tmp_path, law, param):
    """The counter-power reader took a law it could not read for a singular
    power of every counter, so the counter's own column was refused ("a rate
    law of the model has a power of that counter")."""
    twin = "s()*(1-s())^(a-1)"
    y_twin, s_twin = _final(tmp_path, WINDOW, twin, [param], 10.0, 1e-8, 0)
    y, s = _final(tmp_path, WINDOW, law, [param], 10.0, 1e-8, 0)
    assert y == pytest.approx(y_twin, rel=1e-12)
    np.testing.assert_allclose(s, s_twin, rtol=1e-9)


# ── A parameter on a bend inside the call (issue #1332) ─────────────────────

KINK = """begin parameters
    1 q 0.0
    2 s 1.0
    3 kd 0.5
end parameters
begin functions
    1 f() {law}
end functions
begin species
    1 X() 0
end species
begin reactions
    1 0 1 f
    2 1 0 kd
end reactions
begin groups
    1 Xtot 1
end groups
"""


@pytest.mark.parametrize(
    ("twin", "law"),
    [
        ("10*(abs(q) + s)", "10*sum(abs(q), s)"),
        ("10*(abs(q) + s)/2", "10*avg(abs(q), s)"),
        ("10*min(q, 0)*s + s", "mul(10, min(q, 0), s) + s"),
    ],
)
def test_a_parameter_on_a_bend_inside_the_call_is_refused_like_its_twin(tmp_path, twin, law):
    """``10*sum(abs(q), s)`` at q = 0 has slopes -10 and +10 in q. Read with
    Python's sum, the kink check did not parse it, and found no bend."""
    from bngsim._parameter_kinks import parameters_on_a_kink

    for text in (twin, law):
        core = bngsim.Model.from_net(str(_net(tmp_path, KINK, text, "kink.net")))._core
        assert parameters_on_a_kink(core, ["q", "s"])
        with pytest.raises(bngsim.SensitivityUnsupportedError, match="sits on a kink"):
            _run(tmp_path, KINK, text, ["q", "s"], 20.0, 1e-8)


# ── Smooth bumps of a clock in a plain run (issue #1286's stops) ────────────


@pytest.mark.parametrize("spelling", ["plus", "sum"])
def test_a_train_of_bumps_written_with_sum_has_its_stops(tmp_path, spelling):
    """Two Gaussians of width 0.01 in a clock at 2 per unit time, each of area
    w·√π in T. With no stop, a step spans them and Y is 0."""
    bumps = [f"exp(-((Tobs-{c})/w)^2)" for c in (10, 20)]
    joined = "+".join(bumps) if spelling == "plus" else "sum(" + ",".join(bumps) + ")"
    law = f"kx*(1/w)*{'(' + joined + ')' if spelling == 'plus' else joined}"
    model = bngsim.Model.from_net(str(_net(tmp_path, PULSE, law)))
    run = bngsim.Simulator(model, method="ode").run(
        t_span=(0.0, 30.0), n_points=4, rtol=1e-10, atol=1e-12
    )
    exact = 10 * (1 - math.exp(-_KX * 2 * math.sqrt(math.pi) / _KC))
    assert float(np.asarray(run.species)[-1, 2]) == pytest.approx(exact, rel=1e-8)
