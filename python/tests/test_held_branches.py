"""The held copy: a model whose switches read a branch vector (issue #2051).

Phase 3.4 of #1781. Each switch #1922's table lists in a function or a derived
parameter reads a branch slot ``b[k]`` in the held copy, in the interpreter and
in generated C alike, its analytic Jacobian and sensitivity right-hand side
included. The previous engine keeps its own model and code; no engine sets ``b``
yet. What is checked here:

* at the branches the previous engine's comparisons give, the held copy's right-hand side is
  the previous engine's, bit for bit, for every construct the table lists, ties and NaN
  included;
* with a branch held past its surface, the held copy reads that branch, and
  its generated C reads it too, bit for bit;
* contract D8: a branch marked not finite past its surface is read at the
  surface while the state is past it (one species clamped, more projected), and
  one not finite on its surface is refused by name;
* the oracle in ``parity_checks/branch_vector`` on a few of the discontinuity
  suite's cases (all of them: ``python parity_checks/branch_vector/oracle.py``).
"""

from __future__ import annotations

import importlib.util
import math
import random
import sys
import tempfile
import warnings
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import SimulationError
from bngsim._held import SLOT_PREFIX, HeldCopyError, held_model

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _source_root import bngsim_source_root  # noqa: E402

_ROOT = bngsim_source_root() or Path(__file__).resolve().parents[2]


def _net(
    function: str, *, params: str = "", extra_functions: str = "", extra_groups: str = ""
) -> str:
    return f"""begin parameters
    1 c 1.5
    2 k1 2
    3 k2 0.25
    4 p 0.5
{params}end parameters
begin functions
    1 f() {function}
{extra_functions}end functions
begin species
    1 X() 1
    2 Y() 1
    3 Z() 0
end species
begin reactions
    1 0 3 f
end reactions
begin groups
    1 Xobs 1
    2 Yobs 2
{extra_groups}end groups
"""


def _load(tmp_path: Path, text: str) -> bngsim.Model:
    path = tmp_path / "held.net"
    path.write_text(text)
    return bngsim.Model.from_net(str(path))


def _held(model):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return held_model(model)


def _same(a, b) -> bool:
    """Bit for bit, a NaN being any NaN."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        return False
    both_nan = np.isnan(a) & np.isnan(b)
    return bool(np.all(both_nan | (a.view(np.int64) == b.view(np.int64))))


# ─── The previous engine's branches give its right-hand side ─────────────────

#: One function per construct the switch table lists, over X (the first
#: species) and c = 1.5.
CONSTRUCTS = {
    "greater": "if(Xobs > c, k1*Xobs, k2)",
    "greater_equal": "if(Xobs >= c, k1, k2*Xobs)",
    "less": "if(Xobs < c, k1, k2)",
    "less_equal": "if(Xobs <= c, k1, k2)",
    "equal": "if(Xobs == c, k1, k2)",
    "not_equal": "if(Xobs != c, k1, k2)",
    "and": "if(Xobs > 0 && Xobs < 2*c, k1, k2)",
    "truth": "if(Xobs, k1, k2)",
    "equal_call": "k1 + equal(Xobs, c)",
    "not_equal_call": "k1 + not_equal(Xobs, c)",
    "inrange": "k1*inrange(c, Xobs, 2*c)",
    "max": "max(Xobs, c, k1)",
    "min": "min(Xobs, c)",
    "abs": "abs(Xobs - c)",
    "clamp": "clamp(c, Xobs, 2*c)",
    "iclamp": "iclamp(c, Xobs, 2*c)",
    "floor": "floor(Xobs)",
    "ceil": "ceil(Xobs)",
    "trunc": "trunc(Xobs)",
    "round": "round(Xobs)",
    "rint": "rint(Xobs)",
    "roundn": "roundn(Xobs, 1)",
    "sgn": "sgn(Xobs - c)",
    "frac": "frac(Xobs)",
    "mod": "Xobs % c",
    "table_linear": "tfun([0,1,2,4],[0,5,1,3],Xobs)",
    "table_step": 'tfun([0,1,2,4],[0,5,1,3],Xobs,method=>"step")',
    "table_time": "tfun([0,1,2],[1,4,2],time())",
    "nested": "if(Xobs > c, max(Xobs - 2*c, 0), floor(Xobs))*abs(Yobs - 1)",
}

#: Ties on every surface above (c, 2c, the knots, integers and halves, the
#: midpoint of iclamp's bounds), both zeros, and NaN.
STATES = [
    -2.5,
    -1.5,
    -1.0,
    -0.5,
    -0.0,
    0.0,
    0.25,
    0.5,
    1.0,
    1.25,
    1.5,
    2.0,
    2.25,
    2.5,
    3.0,
    3.5,
    4.0,
    5.0,
    math.nan,
]


@pytest.mark.parametrize("construct", sorted(CONSTRUCTS))
def test_todays_branches_give_todays_rhs(tmp_path, construct):
    model = _load(tmp_path, _net(CONSTRUCTS[construct]))
    held = _held(model)
    assert held.slots, f"{construct}: the table lists no switch"
    live = held._live
    for t in (0.0, 1.0, 1.5, 3.0):
        for x in STATES:
            for y in (0.0, 1.0, 2.0):
                state = [x, y, 0.0]
                held.fill(t, state)
                want = live._eval_rhs(t, state)
                got = held.rhs(t, state)
                assert _same(got, want), f"{construct} at t={t}, X={x}, Y={y}: {got} != {want}"


def test_the_slots_are_internal_parameters_at_the_end(tmp_path):
    model = _load(tmp_path, _net(CONSTRUCTS["nested"]))
    held = _held(model)
    names = [q["name"] for q in held.model._core.codegen_data()["parameters"]]
    n = len(held.slots)
    assert names[-n:] == [s.name for s in held.slots]
    assert all(s.name.startswith(SLOT_PREFIX) for s in held.slots)
    assert names[:-n] == [q["name"] for q in model._core.codegen_data()["parameters"]]
    # The model it was made from is untouched.
    assert model._core._branch_values == []
    assert all(SLOT_PREFIX not in q for q in model.param_names)


# ─── A branch held past its surface ──────────────────────────────────────────


def test_a_branch_held_past_its_surface_is_read(tmp_path):
    model = _load(tmp_path, _net("if(Xobs > c, k1*Xobs, k2)"))
    held = _held(model)
    held.fill(0.0, [3.0, 1.0, 0.0])  # X > c: the first branch
    assert held.rhs(0.0, [1.0, 1.0, 0.0])[2] == 2.0 * 1.0  # k1*X past the surface
    held.fill(0.0, [1.0, 1.0, 0.0])  # X < c: the second
    assert held.rhs(0.0, [3.0, 1.0, 0.0])[2] == 0.25  # k2 past it the other way
    # The previous engine's model reads its comparison.
    assert held._live._eval_rhs(0.0, [1.0, 1.0, 0.0])[2] == 0.25


def test_a_held_table_is_its_text(tmp_path):
    """A table that is a function's whole body is left out of the held copy:
    the function's value is its held text, which generated C would otherwise
    bypass, calling the table by the function's name."""
    model = _load(
        tmp_path, _net("2*g()", extra_functions="    2 g() tfun([0,1,2],[0,5,1],Xobs)\n")
    )
    assert model._core.n_table_functions == 1
    held = _held(model)
    assert held.model._core.n_table_functions == 0
    g = next(f for f in held.model._core.codegen_data()["functions"] if f["name"] == "g")
    assert "tfun_" not in g["expression"] and SLOT_PREFIX in g["expression"]
    held.fill(0.0, [0.5, 1.0, 0.0])  # the first interval, 0 to 5
    assert held.rhs(0.0, [1.5, 1.0, 0.0])[2] == 2 * 7.5  # its line read past its knot


def _oracle():
    path = _ROOT / "parity_checks" / "branch_vector" / "oracle.py"
    spec = importlib.util.spec_from_file_location("_branch_vector_oracle", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_generated_c_reads_the_branch_vector(tmp_path):
    oracle = _oracle()
    model = _load(tmp_path, _net(CONSTRUCTS["nested"]))
    held = _held(model)
    with tempfile.TemporaryDirectory() as d:
        comp = oracle.Compiled(held, Path(d))
        assert comp.has_jac and comp.has_sens
        rng = random.Random(2051)
        for _ in range(200):
            src = [rng.uniform(-1, 6), rng.uniform(-1, 3), 0.0]
            dst = [rng.uniform(-1, 6), rng.uniform(-1, 3), 0.0]
            held.fill(0.0, src)
            p = list(map(float, held.model._core.get_param_values()))
            f = held.rhs(0.0, dst)
            assert _same(comp.f(0.0, dst, p), f), (src, dst)


# ─── Contract D8 ─────────────────────────────────────────────────────────────


def test_a_drain_is_read_at_its_surface(tmp_path):
    model = _load(tmp_path, _net("if(Xobs > 0, k1*sqrt(Xobs), 0)"))
    held = _held(model)
    held.fill(0.0, [1.0, 1.0, 0.0])
    assert held.rhs(0.0, [-1.0, 1.0, 0.0])[2] == 0.0  # sqrt read at X = 0
    assert held.rhs(0.0, [4.0, 1.0, 0.0])[2] == 4.0
    # Unclamped, the branch held there is k1*sqrt(-1).
    held.set_branches([1.0])
    assert not math.isnan(held.rhs(0.0, [-1e-300, 1.0, 0.0])[2])


def test_a_clamp_moves_every_observable_of_its_species(tmp_path):
    """X2obs counts X twice, so clamping Xobs from 0.5 to c = 1.5 moves it
    from 1 to 3."""
    function = "if(Xobs > c, k1*(sqrt(Xobs - c) + X2obs), 0)"
    model = _load(tmp_path, _net(function, extra_groups="    3 X2obs 2*1\n"))
    held = _held(model)
    held.fill(0.0, [2.0, 1.0, 0.0])
    assert held.rhs(0.0, [0.5, 1.0, 0.0])[2] == 6.0


@pytest.mark.parametrize("root", ["sqrt(Xobs - p*Yobs)", "(Xobs - p*Yobs)^0.5"])
def test_a_surface_two_species_read_is_projected(tmp_path, root):
    """Past X = p*Y, the branch is read where the state's projection on that
    surface is: X - g/(1 + p^2) with g = X - p*Y. The root reads a residue of
    a few ulps there, either side of 0, and is read as 0 where it is below."""
    model = _load(tmp_path, _net(f"k1*if(Xobs - p*Yobs > 0, {root} + Xobs, 0)"))
    held = _held(model)
    held.set_branches([1.0])
    rng = random.Random(1781)
    read = 0
    for _ in range(2000):
        q = rng.uniform(0.1, 7.0)
        held.set_param("p", q)
        x, y = rng.uniform(0, 5), rng.uniform(0, 5)
        g = x - q * y
        if g > 0:
            continue
        f = held.rhs(0.0, [x, y, 0.0])[2]
        on = x - g / (1 + q * q)
        assert abs(f - 2.0 * on) < 1e-6, (q, x, y, f, 2.0 * on)
        read += 1
    assert read > 500


def test_a_branch_not_finite_on_its_surface_is_refused(tmp_path):
    model = _load(tmp_path, _net("if(Xobs > 0, k1*log(Xobs), 0)"))
    held = _held(model)
    assert any(r.on_surface for r in held.refusals)
    held.fill(0.0, [1.0, 1.0, 0.0])
    assert held.rhs(0.0, [0.5, 1.0, 0.0])[2] == 2.0 * math.log(0.5)
    for x in (0.0, -1.0):
        with pytest.raises(SimulationError) as e:
            held.rhs(0.0, [x, 1.0, 0.0])
        assert e.value.code == "solver.branch_not_finite"
        assert e.value.details["owner"] == "f"
        assert e.value.details["side"] == 0
        assert "log(Xobs)" in str(e.value)
    # The other branch is finite everywhere and never refused.
    held.fill(0.0, [-1.0, 1.0, 0.0])
    assert held.rhs(0.0, [-1.0, 1.0, 0.0])[2] == 0.0


def test_a_division_by_abs_is_refused_on_its_surface(tmp_path):
    model = _load(tmp_path, _net("k1*Xobs/abs(Xobs)"))
    held = _held(model)
    held.fill(0.0, [1.0, 1.0, 0.0])
    with pytest.raises(SimulationError) as e:
        held.rhs(0.0, [0.0, 1.0, 0.0])
    assert e.value.code == "solver.branch_not_finite"


def test_a_power_is_refused_only_where_it_is_not_finite_on_the_surface(tmp_path):
    """A power a parameter sets is marked past its surface, not on it: read at
    the surface it is 0 for p > 0, and refused for p < 0, where it is not
    finite there either."""
    model = _load(tmp_path, _net("if(Xobs > c, k1*(Xobs - c)^p, 0)"))
    held = _held(model)
    assert held.refusals and not any(r.on_surface for r in held.refusals)
    held.fill(0.0, [2.0, 1.0, 0.0])
    assert held.rhs(0.0, [1.0, 1.0, 0.0])[2] == 0.0
    held.set_param("p", -0.5)
    for x in (1.0, 1.5):  # past the surface, and on it
        with pytest.raises(SimulationError) as e:
            held.rhs(0.0, [x, 1.0, 0.0])
        assert e.value.code == "solver.branch_not_finite"
        assert e.value.details["on_surface"] is False
    # On its own side it is the previous engine's, whatever p is.
    assert _same(held.rhs(0.0, [2.5, 1.0, 0.0]), held._live._eval_rhs(0.0, [2.5, 1.0, 0.0]))


def test_a_derived_parameter_reads_its_branch(tmp_path):
    """A switch on parameters alone, in a derived parameter: the parameter
    follows its slot."""
    model = _load(tmp_path, _net("kd", params="    5 kd if(p > 1, 2, 0.5)\n"))
    held = _held(model)
    assert [s.construct for s in held.slots] == ["compare"]
    held.fill(0.0, [1.0, 1.0, 0.0])  # p = 0.5: the second branch
    assert held.rhs(0.0, [1.0, 1.0, 0.0])[2] == 0.5
    held.set_branches([1.0])
    assert held.rhs(0.0, [1.0, 1.0, 0.0])[2] == 2.0


def test_a_residual_that_reads_another_switch_is_clamped(tmp_path):
    """The threshold max(c, k1) is a slot of its own, which holds between
    crossings: the residual is affine in Xobs, clamped to 2."""
    model = _load(tmp_path, _net("if(Xobs > max(c, k1), k1*sqrt(Xobs - max(c, k1)) + Xobs, 0)"))
    held = _held(model)
    held.fill(0.0, [3.0, 1.0, 0.0])
    assert held.rhs(0.0, [1.0, 1.0, 0.0])[2] == 2.0


def test_an_arm_not_read_on_its_surface_is_not_refused(tmp_path):
    """At X = 0, Xobs != 0 picks the other arm, so Yobs/Xobs is not read and
    the value is the previous engine's 0; past the surface, held, it is refused."""
    model = _load(tmp_path, _net("if(Xobs >= 0 && Xobs != 0, Yobs/Xobs, 0)"))
    held = _held(model)
    assert any(r.on_surface for r in held.refusals)
    held.fill(0.0, [0.0, 1.0, 0.0])
    assert held.rhs(0.0, [0.0, 1.0, 0.0])[2] == 0.0
    held.fill(0.0, [1.0, 1.0, 0.0])
    with pytest.raises(SimulationError) as e:
        held.rhs(0.0, [-1.0, 1.0, 0.0])
    assert e.value.code == "solver.branch_not_finite"


# ─── The copy itself ─────────────────────────────────────────────────────────


def test_held_copy_refuses_a_taken_slot_name(tmp_path):
    core = _load(tmp_path, _net("k1"))._core
    for name in ("c", "Xobs", "f", "", "s1"):
        names = [name] if name != "s1" else ["s1", "s1"]
        with pytest.raises(ValueError, match="branch slot name"):
            core._held_copy(names, [], [])
    with pytest.raises(ValueError, match="no function"):
        core._held_copy(["s1"], [("nope", "1")], [])
    with pytest.raises(ValueError, match="no derived parameter"):
        core._held_copy(["s1"], [], [("c", "1")])


def test_probes_that_do_not_compile_are_refused(tmp_path):
    core = _load(tmp_path, _net("k1"))._core
    with pytest.raises(Exception, match="did not compile"):
        core._set_probes(["Xobs >", "1"])


def test_a_probe_reads_the_state_given_and_leaves_the_model_as_it_was():
    """An expression, a function that reads a clock, and a rate of change, at a
    state and a time that are not the model's."""
    core = bngsim.Model.from_antimony_string(
        "species X, Y, c; X = 2; Y = 0; c = 1; k = 0.5\n"
        "J0: X -> Y; k*X\n"
        "c' = 1; r := rateOf(X); h := c*X + time\n"
    )._core
    core._set_probes(["r", "h", "X - c > 0"])
    core._evaluate_at(0.0, core.get_state())
    assert core.get_param("h") == 2.0
    assert core._evaluate_probes(1.0, [4.0, 0.0, 3.0]) == [-2.0, 13.0, 1.0]
    assert core.get_param("h") == 2.0
    assert core.current_time == 0.0
    assert core._evaluate_probes(1.0, [4.0, 0.0, 5.0])[1:] == [21.0, 0.0]
    with pytest.raises(ValueError, match="expected 3 species values, got 2"):
        core._evaluate_at(0.0, [1.0, 2.0])


def test_a_model_the_held_copy_cannot_build_says_why(tmp_path):
    """A residual not affine in what it reads cannot be projected on."""
    model = _load(tmp_path, _net("if(Xobs*Yobs > c, sqrt(Xobs*Yobs - c), 0)"))
    with pytest.raises(HeldCopyError, match="not affine"):
        held_model(model)


# ─── The oracle, on a few of the suite's cases ───────────────────────────────


@pytest.mark.parametrize(
    "name",
    ["guard_sqrt", "log_surface", "counter_onset_sbml", "table_index_function", "min_state"],
)
def test_the_oracle_passes(name):
    oracle = _oracle()
    (case,) = oracle.spec_cases([name])
    with tempfile.TemporaryDirectory() as d:
        row = oracle.check_case(case, Path(d))
    assert row["problems"] == []
    assert row["states"] > 0 and row["c"] > 0
