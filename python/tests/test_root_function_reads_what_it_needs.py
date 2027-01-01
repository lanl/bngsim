"""What CVODE's root function costs per call (issue #1669).

Two costs made bngsim several times slower than libRoadRunner on re-runs of a
tail of BioModels:

* The root function evaluated every observable and every model function on
  each call, though most triggers read the clock alone. CVODE calls it after
  every step and at every output row. It now refreshes only what its
  expressions read (``NetworkModel::read_plan``). That changes no value, so
  the tests for it are controls: crossings read through each path the plan
  has to follow, found by CVODE's root search between output rows, where a
  plan that left something out would read it stale.
* A state switch's residual is its condition with every function it reads
  written in, so a rule read three times is written three times, at every
  level of a chain of rules. BIOMD0000000385's ten residuals came to 64,746
  nodes of 183 different subexpressions. Each repeated parenthesised group is
  now computed once (``ExprTkEvaluator::compile_preprocessed_shared``).
"""

from __future__ import annotations

import math
import re
import time

import bngsim
import numpy as np
import pytest

# ─── The root function's read plan: controls ─────────────────────────────────
#
# S' = -S from 10 crosses 5 at t = ln 2, between the rows at 0 and 3, so CVODE's
# root search finds the crossing. The condition reads S itself, or a chain of
# functions d2 := d := S, or S through a function that also reads parameters;
# the plan has to follow each. Closed forms at t = 3. (A clock, q' = 1, would
# not do: a crossing of the clock is a stop the run schedules, not a root.)

_TIGHT = dict(rtol=1e-10, atol=1e-14)
_READS = [
    pytest.param("S", "", id="the species"),
    pytest.param("d2", "d := S; d2 := d;", id="a chain of functions"),
    pytest.param("2*h - 5", "h := (S + 5)/2;", id="a function of a parameter"),
]


def _at3(text: str, name: str) -> float:
    model = bngsim.Model.from_antimony_string(text)
    r = bngsim.Simulator(model, method="ode").run(sample_times=[0.0, 3.0], **_TIGHT)
    return float(np.asarray(r.species)[-1, list(r.species_names).index(name)])


@pytest.mark.parametrize(("x", "defs"), _READS)
def test_an_event_fires_at_its_crossing(x, defs):
    """Control. A' = on, and the event turns on on where S reaches 5:
    A(3) = 3 - ln 2."""
    text = (
        f"species S = 10; J1: S -> ; S; {defs} A = 0; A' = on; on = 0; E1: at ({x} <= 5): on = 1;"
    )
    assert _at3(text, "A") == pytest.approx(3.0 - math.log(2.0), rel=1e-8)


@pytest.mark.parametrize(("x", "defs"), _READS)
def test_a_rate_law_switches_at_its_crossing(x, defs):
    """Control. B is made at rate 1 once S is below 5: B(3) = 3 - ln 2."""
    text = (
        f"species S = 10; species B = 0; J1: S -> ; S; {defs} J2: -> B; piecewise(1, {x} < 5, 0)"
    )
    assert _at3(text, "B") == pytest.approx(3.0 - math.log(2.0), rel=1e-8)


@pytest.mark.parametrize(("x", "defs"), _READS)
def test_a_state_switch_bends_at_its_crossing(x, defs):
    """Control. S' = -S (1 + |x - 5|) bends where S reaches 5, at
    t1 = ln(3)/4 (above it S = 4/(1 - 0.6 exp(-4t))); below it
    S = 6/(1 + 0.2 exp(6 (t - t1)))."""
    text = f"species S = 10; {defs} J1: S -> ; S*(1 + abs({x} - 5))"
    t1 = math.log(3.0) / 4.0
    exact = 6.0 / (1.0 + 0.2 * math.exp(6.0 * (3.0 - t1)))
    assert _at3(text, "S") == pytest.approx(exact, rel=1e-6)


def test_an_assignment_reads_what_the_trigger_does_not():
    """Control. ``S = w`` reads w := 10*q, which the trigger does not, so the
    root function no longer evaluates it. The event fires at t = ln 2, and
    reads w there (10 ln 2), not where the plan left it."""
    text = (
        "species S = 10; species T = 3; J1: S -> ; S;"
        " q = 0; q' = 1; w := 10*q; E1: at (S <= 5): T = w;"
    )
    assert _at3(text, "T") == pytest.approx(10.0 * math.log(2.0), rel=1e-8)


def test_a_trigger_read_through_rate_of():
    """Control. A trigger that reads rateOf takes the whole model: S' = -S
    reaches -5 where S reaches 5."""
    text = (
        "species S = 10; J1: S -> ; S; A = 0; A' = on; on = 0; E1: at (rateOf(S) >= -5): on = 1;"
    )
    assert _at3(text, "A") == pytest.approx(3.0 - math.log(2.0), rel=1e-8)


# ─── A state switch's residual, its repeats computed once ────────────────────


def _chain(n: int, law: str) -> str:
    """r_i reads r_(i-1) three times, so r_n written in reads S 3**n times."""
    rules = "; ".join(
        f"r{i} := (r{i - 1} + r{i - 1}*r{i - 1} + 1/(1 + r{i - 1}))/3" for i in range(1, n + 1)
    )
    return f"species S = 10; k = 1; r0 := S/10; {rules}; J1: S -> ; k*S*(1 + {law})"


def test_the_residual_compiles_its_repeats_once():
    """The residual of |r_4 - 0.5| is 3**4 copies of the chain's bottom; what is
    compiled for it computes each level once."""
    model = bngsim.Model.from_antimony_string(_chain(4, "abs(r4 - 0.5)"))
    (cond,) = model.state_switch_root_conditions()
    source, program = model._core._state_switch_residual_program(cond)
    assert source and program
    assert program.count("var ") >= 4
    assert len(program) < len(source) / 3


@pytest.mark.parametrize(
    "law",
    [
        pytest.param("abs(r4 - 0.5)", id="abs over a chain"),
        pytest.param("max(r3, 2*r3*r3 - 0.25)", id="max over a chain"),
        pytest.param("min(r3, 0.4 + 0*r3^2)", id="min over a chain"),
    ],
)
def test_the_residual_reads_as_it_is_written(law):
    """What the run reads of the residual is the value of its text as written,
    to the bit, at states along the run and off it."""
    model = bngsim.Model.from_antimony_string(_chain(4, law))
    conds = model.state_switch_root_conditions()
    assert conds
    r = bngsim.Simulator(model, method="ode").run(t_span=(0.0, 10.0), n_points=51)
    rng = np.random.default_rng(1669)
    for cond in conds:
        for t, y in zip(r.time, np.asarray(r.species, float), strict=True):
            for scale in (1.0, 1.0 + 0.3 * rng.standard_normal()):
                compiled, written = model._core._state_switch_residual_values(
                    cond, float(t), (y * scale).tolist()
                )
                assert compiled == written, (cond, t)


def test_a_group_exprtk_folds_is_no_variable_of_the_residual():
    """A group read twice that ExprTk folds to a constant, ``(-3)`` or
    ``sqrt(9)``, stays as it is written in the residual's program: as a
    variable, ExprTk would raise ``A`` to it with std::pow, where the
    condition's ``A^(-3)`` is 1/(A*A*A), and the two part in the last bit. With
    ``x`` between the two, the residual then took the side the condition did
    not, at a third of the ``A`` tried (lanl/bngsim #1802). So does a group
    ExprTk folds through a zero it computes first, ``(1-1)*x`` or
    ``log(1)*x``. A group ExprTk does not fold is still computed once."""
    import random

    model = bngsim.Model.from_antimony_string(
        "species A = 0.9; x = 1.3; z = 2; k = 1; J1: A -> ; k*A"
    )
    for cond in (
        "A^(-3) > x + z^(-3)",
        "A^(1+2) > x + z^(1+2)",
        "A^sqrt(9) > x + z^sqrt(9)",
        # A group that reads a variable but that ExprTk folds, by its zero,
        # written or computed, or by a power of 0.
        "A^(0*x-3) > x + z^(0*x-3)",
        "A^((1-1)*x-3) > x + z^((1-1)*x-3)",
        "A^(log(1)*x-3) > x + z^(log(1)*x-3)",
        "A^((2<1)*x-3) > x + z^((2<1)*x-3)",
        "A^(x^(1-1)*3) > x + z^(x^(1-1)*3)",
    ):
        source, program = model._core._state_switch_residual_program(cond)
        assert source and program == "", (cond, program)
    _, program = model._core._state_switch_residual_program("(A+x)^(-3) > x + (A+x)*z^(-3)")
    assert ":= (A+x);" in program and "^(-3)" in program, program
    _, program = model._core._state_switch_residual_program("(A+0.5*x)^3 > (A+0.5*x)*z")
    assert ":= (A+0.5*x);" in program, program
    for cond in (
        "A^(-3) > x + z^(-3)",
        "A^((1-1)*x-3) > x + z^((1-1)*x-3)",
        "A^(log(1)*x-3) > x + z^(log(1)*x-3)",
    ):
        rng = random.Random(1802)
        apart = 0
        for _ in range(400):
            a = rng.uniform(0.85, 0.95)
            multiplied, powered = 1.0 / (a * a * a), math.pow(a, -3.0)
            if multiplied == powered:
                continue
            apart += 1
            # x + z^(-3) is the smaller of the two, so the condition holds
            # where ExprTk's 1/(A*A*A) is the larger.
            model._core.set_param("x", min(multiplied, powered) - 0.125)
            residual, _ = model._core._state_switch_residual_values(cond, 0.0, [a])
            assert (residual > 0) == (multiplied > powered), (cond, a, residual)
        assert apart > 50


# Conditions whose residual took the side of the switch the condition did not,
# at 6 to 39 in a hundred of the A tried within a rounding error of the switch:
# ExprTk regrouped or folded what reads a repeated group otherwise once the
# group was a variable.
_APART_BY_SHARING = [
    pytest.param("A + 0.7-(A+0.1) > x + 0.7*(A+0.1)", "0.7-({c})", id="a constant less a sum"),
    pytest.param(
        "A + 3.3*(1.1*A) > x + 0.7*(1.1*A)", "3.3*({c})", id="a constant times a product"
    ),
    pytest.param("A + 3.3/(z/A) > x + 0.7*(z/A)", "3.3/({c})", id="a constant over a quotient"),
    pytest.param(
        "A + y/(3.3*(1.1*A)) > x + 0.7*(1.1*A)", "y/(3.3*({c}))", id="a group in a group"
    ),
    # Beside a zero, a group stays as it is written.
    pytest.param("A^(0*(y+1)+3) > x + (y+1)", "(0*(y+1)+3)", id="a zero in an exponent"),
    pytest.param("A^((1-1)*(y+1)+3) > x + (y+1)", "((1-1)*(y+1)+3)", id="a zero ExprTk works out"),
    pytest.param("A^((y+1)*z*0+3) > x + (y+1)", "((y+1)*z*0+3)", id="a zero that ends a product"),
    pytest.param("A^(0/(y+1)-3) > x + (y+1)", "(0/(y+1)-3)", id="a zero over a group"),
    pytest.param("A^(0*(z*y)^2+3) > x + 0.7*(z*y)", "(0*(z*y)^2+3)", id="a zero times a square"),
    pytest.param(
        "A^((6%3)*(y+1)+3) > x + (y+1)", "(6%3*(y+1)+3)", id="a zero of unbracketed constants"
    ),
    pytest.param(
        "A^(1e-200*1e-200*(y+1)+3) > x + (y+1)", "*(y+1)+3)", id="a product that underflows"
    ),
    pytest.param("A^((y+1)*(-(0*z))+3) > x + (y+1)", "((y+1)*(-(0*z))+3)", id="a zero negated"),
    pytest.param(
        "A^((y+1)*(pow(z,0)-1)+3) > x + (y+1)", "((y+1)*(pow(z,0)-1)+3)", id="a zero by a call"
    ),
    pytest.param("A^((y+1)*0.1^400+3) > x + (y+1)", "((y+1)*0.1^400+3)", id="a power that does"),
]


@pytest.mark.parametrize(("cond", "reads"), _APART_BY_SHARING)
def test_the_residual_is_on_the_conditions_side_of_the_switch(cond, reads):
    """The residual is the condition's own value to the bit, with ``x`` put so
    that the condition is within a rounding error of its switch. The groups are
    still computed once, but for one beside a zero (``reads`` is what the
    residual reads there, ``{c}`` a variable)."""
    import random

    model = bngsim.Model.from_antimony_string(
        "species A = 0.9; x = 1.3; z = 2; y = 0.5; k = 1; J1: A -> ; k*A"
    )
    core = model._core
    source, program = core._state_switch_residual_program(cond)
    assert source
    shared = re.findall(r"var (\w+) :=", program)
    assert len(shared) == 1, program
    assert reads.format(c=shared[0]) in program
    rng = random.Random(2174)
    for _ in range(500):
        a = rng.uniform(0.85, 0.95)
        core.set_param("x", 0.0)
        _, written = core._state_switch_residual_values(cond, 0.0, [a])
        core.set_param("x", written)
        residual, written = core._state_switch_residual_values(cond, 0.0, [a])
        assert residual == written, (a, residual, written)


@pytest.mark.parametrize(
    "cond",
    [
        "A + (1-1)/(z-2) > x + (1-1)/(z-2)",
        "A + (1-1)*(z*y) > x + (1-1)*(z*y)",
        "A + 0*(z*y) > x + 1/(z*y)",
        "A + 0*(z*y)^2 > x + 1/(z*y)",
    ],
)
def test_a_zero_beside_a_group_reads_as_the_condition_reads_it(cond):
    """0 over a group that is 0, and 0 times one that is infinite, are what
    they are in the condition, which is NaN for some and not for others."""
    model = bngsim.Model.from_antimony_string(
        "species A = 1.5; x = 1.3; z = 2; y = 1; k = 1; J1: A -> ; k*A"
    )
    core = model._core
    for y in (1.0, math.inf):
        core.set_param("y", y)
        residual, written = core._state_switch_residual_values(cond, 0.0, [1.5])
        assert residual == written or (math.isnan(residual) and math.isnan(written)), (
            y,
            residual,
            written,
        )


def test_an_added_zero_leaves_the_repeats_shared():
    """``X + 0`` is X but for the sign of a zero, so the rules in X are still
    computed once, where nothing reads that sign: written out, the residual of
    a chain of rules doubles with each one."""
    model = bngsim.Model.from_antimony_string(
        "species A = 0.9; x = 1.3; z = 2; y = 0.5; k = 1; J1: A -> ; k*A"
    )
    core = model._core
    chain = "A"
    for _ in range(12):
        chain = f"(({chain})*0.7+1/(1+({chain}))+0)"
    source, program = core._state_switch_residual_program(f"{chain} + 0 > x")
    assert len(source) > 50_000
    assert program.count("var ") >= 12
    assert len(program) < 3_000
    for a in (0.3, 0.9, 7.0):
        residual, written = core._state_switch_residual_values(f"{chain} + 0 > x", 0.0, [a])
        assert residual == written


@pytest.mark.parametrize(
    "cond",
    [
        "1/(abs(y)*z+0) + A > x + abs(y)*z",
        "A + (abs(y)*z+0)^(-1) > x + abs(y)*z",
        "A + pow(abs(y)*z+0,-1) > x + abs(y)*z",
        "A + pow(0+sqrt(y)/k,z-2) > x + sqrt(y)*sqrt(y)",
        "A + atan2(0+sqrt(y)/k,z) > x + sqrt(y)",
    ],
)
def test_an_added_zero_counts_where_its_sign_is_read(cond):
    """ExprTk reads ``g + 0`` as g for some g, -0 and all, and computes it for
    others, which makes a -0 a 0. A divisor, a power and a call may each tell
    the two apart, so there the residual adds the zero as the condition does."""
    model = bngsim.Model.from_antimony_string(
        "species A = 0.9; x = 1.3; z = 2; y = 0.5; k = 1; J1: A -> ; k*A"
    )
    core = model._core
    for y in (0.0, -0.0, 0.5):
        for z in (-2.0, -0.0, 0.0, 1.0, 2.0):
            core.set_param("y", y)
            core.set_param("z", z)
            residual, written = core._state_switch_residual_values(cond, 0.0, [0.9])
            assert residual == written or (math.isnan(residual) and math.isnan(written)), (
                y,
                z,
                residual,
                written,
            )


def test_generated_residuals_are_their_conditions_values():
    """Random conditions of a few groups, each group read more than once, with
    zeros and ones among the constants: the residual is the condition's value
    to the bit."""
    import random

    rng = random.Random(21740)
    names = ["A", "x", "y", "z"]
    consts = ["0", "1", "3", "1.1", "3.3", "0.7", "(1-1)", "(-3)", "2", "6%3", "0.1^400"]

    def text(depth: int, groups: list[str]) -> str:
        r = rng.random()
        if groups and r < 0.35:
            return rng.choice(groups)
        if depth <= 0 or r < 0.45:
            return rng.choice(names + consts)
        if r < 0.52:
            return f"{rng.choice(['exp', 'abs', 'sin', '-'])}({text(depth - 1, groups)})"
        if r < 0.58:
            return f"({text(depth - 1, groups)})^{rng.choice(['2', '3', '(-2)', '1.7'])}"
        left, right = text(depth - 1, groups), text(depth - 1, groups)
        return f"({left}{rng.choice('+-**/')}{right})"

    model = bngsim.Model.from_antimony_string(
        "species A = 0.9; x = 1.3; z = 2; y = 0.5; k = 1; J1: A -> ; k*A"
    )
    core = model._core
    shared = 0
    for _ in range(600):
        groups: list[str] = []
        for _ in range(3):
            groups.append(f"({text(1, groups)}{rng.choice('+-*/')}{rng.choice(names)})")
        cond = f"A+{text(3, groups)} > {text(3, groups)}"
        source, program = core._state_switch_residual_program(cond)
        if not source:
            continue
        shared += "var " in program
        for _ in range(12):
            for n in ("x", "y", "z"):
                core.set_param(n, rng.choice((0.0, -0.0, 1.0, math.inf, rng.uniform(-3.0, 3.0))))
            a = rng.uniform(-2.0, 2.0)
            residual, written = core._state_switch_residual_values(cond, 0.0, [a])
            assert residual == written or (math.isnan(residual) and math.isnan(written)), (
                cond,
                program,
                residual,
                written,
            )
    assert shared > 200, shared


def test_a_chain_of_rules_under_a_switch_costs_what_the_chain_does():
    """BIOMD0000000385's shape, made larger. A re-run of the model with the
    switch costs a few times one without it (the root search reads the
    residual at every step); with the residual written out in full it cost
    ~50-60 times (9.6 ms against 0.2 ms here), and costs ~4 times now."""

    def rerun(law: str) -> float:
        model = bngsim.Model.from_antimony_string(_chain(6, law))
        sim = bngsim.Simulator(model, method="ode", jacobian="fd")
        sim.run(t_span=(0.0, 10.0), n_points=101)
        best = math.inf
        for _ in range(5):
            model.reset()
            t0 = time.perf_counter()
            sim.run(t_span=(0.0, 10.0), n_points=101)
            best = min(best, time.perf_counter() - t0)
        return best

    with_switch = rerun("abs(r6 - 0.5)")
    smooth = rerun("(r6 - 0.5)^2")
    assert with_switch < 15.0 * smooth, (with_switch, smooth)
