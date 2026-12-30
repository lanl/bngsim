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


# ── A condition that counts comparisons, or compares a step ─────────────────

# Atot is two species here, so a crossing surface has more than one direction.
TWO_SPECIES = """begin parameters
    1 k1 0.7
    2 K 2.0
    3 k2 0.3
    4 k3 0.2
end parameters
begin functions
    1 f() {law}
end functions
begin species
    1 A() 1.0
    2 B() 0.5
    3 C() 0.1
end species
begin reactions
    1 1 2 f
    2 2 1 k2
    3 1 3 k3
    4 3 2 k3
end reactions
begin groups
    1 Atot 1,3
    2 Btot 2
end groups
"""
# Atot is A alone, and nothing conserves A + B.
THREE_SPECIES = TWO_SPECIES.replace("    1 Atot 1,3\n", "    1 Atot 1\n")

# quotient(Atot, 0.1) as the SBML loader writes it: ceil() below 0, floor()
# above.
QUOTIENT = (
    "(if(((((Atot)<0) and (not(((0.1)<0)))) or ((not(((Atot)<0))) and ((0.1)<0))),"
    "ceil((Atot)/(0.1)),floor((Atot)/(0.1))))"
)

#: name: (template, law). Each condition compares a value that jumps where a
#: comparison read as a number flips or a step of the state steps, and nothing
#: roots the jump. Each was admitted with nothing logged, and nearly all came
#: back wrong: the sum(), avg() and mul() spellings once those are read, the
#: others on main too.
STEPPED_CONDITIONS = {
    # Btot > 0.1 holds for the whole run, so each is if(Atot > 0.8, k1, 2*k1),
    # whose dB/dk1 is 0.354186. Reaching the count lands the residual on 0,
    # where no root is reported: 0.347417 at rtol 1e-6, 1e-8 and 1e-10.
    "sum": (SMOOTH, "if(sum(Atot > 0.8, Btot > 0.1) >= 2, k1, 2*k1)"),
    "avg": (SMOOTH, "if(avg(Atot > 0.8, Btot > 0.1) >= 1, k1, 2*k1)"),
    "mul": (SMOOTH, "if(mul(Atot > 0.8, Btot > 0.1) >= 1, k1, 2*k1)"),
    "below_the_count": (SMOOTH, "if(sum(Atot > 0.8, Btot > 0.1) < 2, 2*k1, k1)"),
    "count_on_the_right": (SMOOTH, "if(2 <= sum(Atot > 0.8, Btot > 0.1), k1, 2*k1)"),
    "count_with_a_constant": (SMOOTH, "if(sum(Atot > 0.8, Btot > 0.1, 1) >= 3, k1, 2*k1)"),
    "off_to_on": (SMOOTH, "if(sum(Atot < 0.8, Btot > 0.1) > 1, k1, 2*k1)"),
    # dB/dt_on and dB/dK came back 0 for -0.0313 and -0.0148.
    "clock_in_the_count": (SMOOTH, "if(sum(time() > t_on, Btot > 0.1) >= 2, 2*k1, k1)"),
    "parameter_in_the_count": (SMOOTH, "if(sum(Atot < K*0.4, Btot > 0.1) >= 2, k1, 2*k1)"),
    "plus": (SMOOTH, "if((Atot > 0.8) + (Btot > 0.1) >= 2, k1, 2*k1)"),
    "plus_zero": (SMOOTH, "if((Atot > 0.8) + 0 >= 1, k1, 2*k1)"),
    "sqrt": (SMOOTH, "if(sqrt(Atot > 0.8) >= 1, k1, 2*k1)"),
    "floor": (SMOOTH, "if(floor(Atot*10) >= 8, k1, 2*k1)"),
    "negated": (SMOOTH, "if(not(sum(Atot > 0.8, Btot > 0.1) >= 2), 2*k1, k1)"),
    "in_a_conjunction": (SMOOTH, "if((floor(Atot*10) >= 8) && (Btot > 0.1), k1, 2*k1)"),
    # A bound between the levels is crossed, and dt*/dθ read off finite
    # differences taken across the jump: a ratio of probe steps, right on one
    # species at a bound proportional to K, and 11 times off in dA/dK on two.
    "between_the_levels": (SMOOTH, "if(sum(Atot > 0.8, Btot > 0.1) > 1.5, k1, 2*k1)"),
    "between_the_levels_on_two_species": (
        TWO_SPECIES,
        "if(sum(Atot > 0.6 + 0.1*K, 0) > 0.5, k1, 2*k1)",
    ),
    "product_on_two_species": (
        TWO_SPECIES,
        "if((Atot > 0.6 + 0.1*K)*(Btot > 0.01) > 0.5, k1, 2*k1)",
    ),
    "floor_between_the_levels": (TWO_SPECIES, "if(floor(Atot*10) > 7.5, k1, 2*k1)"),
    # A comparison in the bound: dB/dK 0.0460 for 0.0153, and the same under
    # floor(). Nothing roots where a comparison read as a number flips, so it
    # is refused in a residual that moves too.
    "comparison_in_the_bound": (SMOOTH, "if(Atot*(Btot > 0.4 + 0.1*K) > 0.5, k1, 2*k1)"),
    "step_of_a_comparison": (SMOOTH, "if(Atot*floor(Btot > 0.4 + 0.1*K) > 0.5, k1, 2*k1)"),
    # A step of the state behind an if(): the if()'s own condition reads the
    # state but is flat between its flips. 0.347417 again, and the quotient
    # between the levels gave dA/dk3 -0.161 for -0.185.
    "guarded_step": (SMOOTH, "if(if(Atot > 0, floor(Atot*10), 0) >= 8, k1, 2*k1)"),
    "quotient": (SMOOTH, f"if({QUOTIENT} >= 8, k1, 2*k1)"),
    "quotient_between_the_levels": (TWO_SPECIES, f"if({QUOTIENT} > 7.5, k1, 2*k1)"),
    "nested_steps": (SMOOTH, "if(floor(Atot*floor(Btot*4)) >= 2, k1, 2*k1)"),
    # A step of the state in a residual that moves is not rooted as an edge of
    # its own: dB/dK -0.0336 for -0.0048.
    "step_in_a_residual_that_moves": (
        THREE_SPECIES,
        "if(Atot > 0.1 + 0.25*floor((Btot - 0.05*K)*5), k1, 2*k1)",
    ),
    # Right on main, where the condition never holds in the run; refused as
    # the case above is.
    "step_beside_the_state": (SMOOTH, "if(floor(Btot*10)*0.1 + Atot > 1.5, k1, 2*k1)"),
    # A step of the clock behind an if() that reads the state leaves the
    # residual flat: dB/dt_on came back 0 for -0.0313.
    "guarded_clock_step": (SMOOTH, "if(if(Atot > 0, floor(time()/t_on), 0) >= 1, 2*k1, k1)"),
}


@pytest.mark.previous_engine
@pytest.mark.parametrize("name", list(STEPPED_CONDITIONS))
def test_a_condition_that_compares_a_step_is_refused(tmp_path, name):
    from bngsim._switch_sensitivity import UncompensatedCrossingReason

    template, law = STEPPED_CONDITIONS[name]
    reason = _gate(tmp_path, template, law)
    assert isinstance(reason, UncompensatedCrossingReason)
    assert "compares a value that steps" in reason
    params = ["k1", "K", "k2", "t_on" if template is SMOOTH else "k3"]
    with pytest.raises(bngsim.SensitivityUnsupportedError, match="compares a value that steps"):
        _run(tmp_path, template, law, params, 3.0, 1e-8)


SMOOTH_DERIVED = SMOOTH.replace("    4 t_on 1.5\n", "    4 t_on 1.5\n    5 Kq 1.25*K\n")

#: name: (template, twin, law). Each side is a surface the trajectory crosses: a
#: call, a continuous if(), or a step of run-constants alone. Each is rooted.
SURFACE_TWINS = {
    "sum_of_a_species": (
        SMOOTH,
        "if(Atot > K*0.4, k1, 2*k1)",
        "if(sum(Atot, 0) > K*0.4, k1, 2*k1)",
    ),
    "continuous_if": (
        SMOOTH,
        "if(Atot > K*0.4, k1, 2*k1)",
        "if(if(Atot > 0.9, 0.9, Atot) > K*0.4, k1, 2*k1)",
    ),
    "floor_of_a_parameter": (
        SMOOTH,
        "if(Atot > 0.8, k1, 2*k1)",
        "if(Atot > 0.6 + 0.1*floor(K*1.25), k1, 2*k1)",
    ),
    "floor_of_a_derived_parameter": (
        SMOOTH_DERIVED,
        "if(Atot > 0.8, k1, 2*k1)",
        "if(Atot > 0.6 + 0.1*floor(Kq), k1, 2*k1)",
    ),
    "comparison_of_a_parameter": (
        SMOOTH,
        "if(Atot > 0.8, k1, 2*k1)",
        "if(Atot > 0.8*(K > 1), k1, 2*k1)",
    ),
    "comparison_of_a_derived_parameter": (
        SMOOTH_DERIVED,
        "if(Atot > 0.8, k1, 2*k1)",
        "if(Atot > 0.8*(Kq > 1), k1, 2*k1)",
    ),
}


#: A step of the clock in a residual that moves between the steps: the steps
#: are stopped at (the schedule of issue #436's held stops is one), and the
#: crossing between them is rooted as before. Right on main.
MOVING_CLOCK_STEPS = [
    "if(Atot > floor(time())*0.1 + 0.7, k1, 2*k1)",
    "if(Atot > 0.5 + 0.2*floor(time()), k1, 2*k1)",
    "if(time() - floor(time()) < 0.3 + 0.5*Atot, k1, 2*k1)",
    "if(time() - 1.3*t_on*floor(time()/(1.3*t_on)) >= 1, 2*k1, k1)",
]


@pytest.mark.parametrize("law", MOVING_CLOCK_STEPS)
def test_a_step_of_the_clock_in_a_residual_that_moves_is_still_rooted(tmp_path, law):
    assert _gate(tmp_path, SMOOTH, law) is None
    params = ["k1", "k2", "t_on"]
    values = {"k1": 0.7, "k2": 0.3, "t_on": 1.5}
    _, s = _final(tmp_path, SMOOTH, law, params, 3.0, 1e-10, 1)
    fd = _central_difference(tmp_path, SMOOTH, law, params, 3.0, 1, values)
    np.testing.assert_allclose(s, fd, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("name", list(SURFACE_TWINS))
def test_a_side_that_moves_is_still_rooted(tmp_path, name):
    template, twin, law = SURFACE_TWINS[name]
    assert _gate(tmp_path, template, law) is None
    params = ["k1", "K", "k2"]
    y_twin, s_twin = _final(tmp_path, template, twin, params, 3.0, 1e-10, 1)
    y, s = _final(tmp_path, template, law, params, 3.0, 1e-10, 1)
    assert y == pytest.approx(y_twin, rel=1e-9)
    np.testing.assert_allclose(s, s_twin, rtol=1e-7, atol=1e-12)


@pytest.mark.parametrize(
    ("name", "moved"),
    [("clock_in_the_count", "t_on"), ("step_in_a_residual_that_moves", "K")],
)
def test_the_difference_quotient_path_does_not_pin_a_parameter_of_a_stepped_condition(
    tmp_path, name, moved
):
    """Its atom test is the gate's, so the two agree that this crossing is not
    compensated, and the parameter that moves it is not held at its value."""
    from bngsim._switch_sensitivity import (
        _switch_params_in_uncompensated_conditions,
        switch_condition_scope,
    )

    template, law = STEPPED_CONDITIONS[name]
    core = bngsim.Model.from_net(str(_net(tmp_path, template, law)))._core
    scope = switch_condition_scope(core)
    assert _switch_params_in_uncompensated_conditions(scope, [law], {moved, "k2"}) == {moved}


def _sbml_with_condition(condition: str) -> str:
    """A <-> B, with A -> B at piecewise(k1, *condition*, 2*k1)*A."""
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="m">
    <listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>
    <listOfSpecies>
      <species id="A" compartment="c" initialAmount="1.0" hasOnlySubstanceUnits="true"
               boundaryCondition="false" constant="false"/>
      <species id="B" compartment="c" initialAmount="0.5" hasOnlySubstanceUnits="true"
               boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k1" value="0.7" constant="true"/>
      <parameter id="k2" value="0.3" constant="true"/>
    </listOfParameters>
    <listOfReactions>
      <reaction id="r1" reversible="false">
        <listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/>
        </listOfReactants>
        <listOfProducts><speciesReference species="B" stoichiometry="1" constant="true"/>
        </listOfProducts>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><times/>
            <piecewise>
              <piece><ci>k1</ci>{condition}</piece>
              <otherwise><apply><times/><cn>2</cn><ci>k1</ci></apply></otherwise>
            </piecewise>
            <ci>A</ci>
          </apply>
        </math></kineticLaw>
      </reaction>
      <reaction id="r2" reversible="false">
        <listOfReactants><speciesReference species="B" stoichiometry="1" constant="true"/>
        </listOfReactants>
        <listOfProducts><speciesReference species="A" stoichiometry="1" constant="true"/>
        </listOfProducts>
        <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><times/><ci>k2</ci><ci>B</ci></apply>
        </math></kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>
"""


@pytest.mark.previous_engine
def test_an_sbml_quotient_of_the_state_in_a_condition_is_refused(tmp_path):
    """The loader writes quotient(A, 0.1) as an if() of ceil() and floor().
    dB/dk1 came back 0.347417 for 0.354186, with nothing logged."""
    pytest.importorskip("libsbml")
    path = tmp_path / "quotient.xml"
    path.write_text(
        _sbml_with_condition(
            "<apply><geq/><apply><quotient/><ci>A</ci><cn>0.1</cn></apply><cn>8</cn></apply>"
        )
    )
    sim = bngsim.Simulator(
        bngsim.Model.from_sbml(str(path)), method="ode", sensitivity_params=["k1", "k2"]
    )
    with pytest.raises(bngsim.SensitivityUnsupportedError, match="compares a value that steps"):
        sim.run(t_span=(0.0, 3.0), n_points=4, rtol=1e-8, atol=1e-10)


def test_an_atom_is_scanned_once_and_judged_against_each_model(tmp_path, monkeypatch):
    """The scan is kept by the atom's text, and what its pieces read is judged
    against the model each time: a name that is a parameter in one model and
    the state in another gets an answer of its own in each."""
    from bngsim import _switch_sensitivity as sw

    atom = "Atot > 0.6 + 0.1*floor(X)"
    law = f"if({atom}, k1, 2*k1)"
    as_parameter = SMOOTH.replace("    4 t_on 1.5\n", "    4 t_on 1.5\n    5 X 2.0\n")
    as_state = SMOOTH.replace("    2 Btot 2\n", "    2 Btot 2\n    3 X 2\n")
    scopes = [
        sw.switch_condition_scope(bngsim.Model.from_net(str(_net(tmp_path, t, law)))._core)
        for t in (as_parameter, as_state)
    ]
    scanned = []
    real = sw._jumping_pieces
    monkeypatch.setattr(
        sw, "_jumping_pieces", lambda side, c=None: scanned.append(side) or real(side, c)
    )
    monkeypatch.setattr(sw, "_SIDE_PIECES_CACHE", {})
    assert sw._jumping_side_reason(atom, scopes[0]) is None
    assert "floor(X)" in sw._jumping_side_reason(atom, scopes[1])
    assert sw._jumping_side_reason(atom, scopes[0]) is None
    assert scanned == ["Atot", "0.6 + 0.1*floor(X)"]


@pytest.mark.parametrize(
    ("side", "pieces"),
    [
        ("sum(A > 1, B > 2)", [("A > 1", True), ("B > 2", True)]),
        ("(A && B) + not(C)", [("A && B", True), ("not(C)", True)]),
        ("(A and B)*2", [("A and B", True)]),
        (
            "floor(A > 1) + inrange(0, B, 1)",
            [("floor(A > 1)", True)] + [("inrange(0, B, 1)", True)] * 3,
        ),
        ("if(A > 1, 2, A) + if(B > 1, (C > 1), floor(D))", [("C > 1", True), ("floor(D)", False)]),
        ("time() - 24*floor(time()/24)", [("floor(time()/24)", False)]),
        ("floor(A*floor(B*4))", [("floor(B*4)", False), ("floor(A*floor(B*4))", False)]),
        ("mod(time(), P) + A % 3 + frac(B)", []),
        ("sum(A, 0) + log1p(B) + rate_floor(C)", []),
    ],
)
def test_the_pieces_of_a_side_that_step(side, pieces):
    """An if()'s own condition is passed over; it is rooted as an atom of its
    own. mod(), % and frac() move between their jumps."""
    from bngsim._switch_sensitivity import _jumping_pieces

    found = _jumping_pieces(side)
    assert [(p.shown, p.boolean) for p in found] == pieces
    assert all(side[p.start : p.end] == p.shown for p in found)


def test_a_step_inside_a_step_is_written_out_with_it():
    from bngsim._switch_sensitivity import _written_out

    side = "a + floor(b*floor(c)) + d"
    outer, inner = (4, 21), (12, 20)
    assert side[outer[0] : outer[1]] == "floor(b*floor(c))"
    assert _written_out(side, [inner, outer]) == "a +  0  + d"


def test_a_step_in_an_ifs_own_condition_is_a_piece_and_its_comparison_is_not():
    """Only the step calls of an if()'s own condition are pieces; the condition
    is an atom of its own. Its span is handed back, to be written out."""
    from bngsim._switch_sensitivity import _jumping_pieces

    side = "if(floor(A) > (B > 1), 2, C) + if(D > 1, E, F)"
    conditions = []
    found = _jumping_pieces(side, conditions)
    assert [(p.shown, p.step, p.in_condition) for p in found] == [("floor(A)", True, True)]
    assert [side[a:b] for a, b in conditions] == ["floor(A) > (B > 1)", "D > 1"]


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
