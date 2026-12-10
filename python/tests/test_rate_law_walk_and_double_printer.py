"""Two leftovers from #1380 (issue #1458).

The switch scan and the kink check each walked a model's functional rate laws
with a loop of their own. They must read the same laws: a law the kink check
skipped would be a bend it never judged. Both now read them through
:func:`bngsim._switch_sensitivity.functional_rate_laws`.

``_lambdify_doubles`` handed lambdify a printer without the settings lambdify
gives a printer it builds itself, so ``exp`` printed as ``math.exp`` and failed
with a NameError on ``math``. The step-edge reader reaches it with the argument
of a step that holds another step, so ``floor(sqrt(floor(time()))) >= 2`` was
declined and the run got no stop at its edge. ``exp`` of a step also wrote
``re()`` of it, until the steps' symbols were declared real.

A printer that prints an unknown call by name also printed the engine's
``round`` into a namespace where it is Python's builtin, which rounds a half to
even. The kink check's printer always had that setting, so ``abs(q - round(p))``
at p = 0.5 and q = 1, on its kink as the engine computes it, was left alone,
and q = 0 was refused instead.

The step-edge reader read ``frac`` as sympy's x - floor(x), where the engine's
is x - trunc(x), so a frac of steps that goes negative got wrong stops or none.
"""

from __future__ import annotations

import math
from decimal import ROUND_HALF_UP, Decimal

import bngsim
import bngsim._parameter_kinks as pk
import bngsim._switch_sensitivity as sw
import pytest
import sympy as sp

NET = """begin parameters
    1 q 0.5
    2 s 1.3
    3 k1 0.21
    4 t0 2.0
end parameters
begin species
    1 X() 0
    2 E() 1
end species
begin groups
    1 Xo 1
end groups
begin functions
    1 g() 10*abs(q)+s
    2 f() if(time()>=t0, g(), 0)
end functions
begin reactions
    1 0 1 f
    2 1 0 k1
end reactions
"""


# --- one walk ----------------------------------------------------------------


def test_a_law_is_its_functions_body_or_its_own_text_written_out():
    func_map = {"g": "10*abs(q)+s", "f": "if(time()>=t0, g(), 0)"}
    laws = [(0, "f", None), (1, None, "a % 3 + g()"), (2, "missing", None), (3, None, "")]
    got = sw.functional_rate_laws(laws, func_map)
    assert [where for where, _ in got] == ["reaction 1 (f)", "reaction 2"]
    first, second = (text for _, text in got)
    # The function each law calls is written out in it, and `%` is the call the
    # scanners read.
    assert "g(" not in first and "abs(q)" in first and "time()>=t0" in first
    assert "g(" not in second and "abs(q)" in second and "mod(" in second and "%" not in second


def test_the_switch_scan_and_the_kink_check_read_the_same_laws(tmp_path, monkeypatch):
    path = tmp_path / "walk.net"
    path.write_text(NET)
    core = bngsim.Model.from_net(str(path))._core

    read: list[tuple[str, list]] = []
    walk = sw.functional_rate_laws

    def spy(laws, func_map):
        laws = list(laws)
        out = walk(laws, func_map)
        read.append((laws, out))
        return out

    monkeypatch.setattr(sw, "functional_rate_laws", spy)

    names, _is_expr, _exprs, reactions, functions, species, ic_refs = pk._shape(core)
    kink_laws, _roots = pk._rate_law_texts(names, reactions, functions, species, ic_refs)
    scope = sw.switch_condition_scope(core)
    sw._condition_only_params(core, {"t0"}, scope.derived_exprs)

    assert len(read) == 2, "each caller reads the laws through the one walk"
    (kink_in, kink_out), (scan_in, scan_out) = read
    assert kink_out == kink_laws
    # The same reactions, by the same names, to the same text. The kink check
    # keeps no expression beside a function's name, which the walk ignores there.
    assert [(i, f) for i, f, _ in kink_in] == [(i, f) for i, f, _ in scan_in] == [(0, "f")]
    assert kink_out == scan_out
    assert "abs(q)" in kink_out[0][1]


# --- _lambdify_doubles ----------------------------------------------------------

x = sp.Symbol("x")


@pytest.mark.parametrize(
    ("expr", "at", "want"),
    [
        (sp.Abs(x) / 24, -3.0, 0.125),
        (sp.exp(x), 0.0, 1.0),
        (sp.exp(x), 1.0, math.exp(1.0)),
        # A Float is the double it holds, not its 15-digit spelling.
        (sp.exp(x) * sp.Float(1 / 24), 1.0, math.exp(1.0) * (1 / 24)),
    ],
)
def test_lambdify_doubles_evaluates_exp_and_keeps_each_double(expr, at, want):
    assert sw._lambdify_doubles([x], expr)(at) == want


def _scope():
    return sw.SwitchConditionScope(
        core=None,
        clocks={},
        clock_symbols=frozenset({"time", "time()"}),
        param_names=(),
        param_pats={},
        primary_names=frozenset(),
        param_idx={},
        values=(),
        derived_exprs={},
        run_constants=frozenset(),
        function_names=frozenset(),
    )


@pytest.mark.parametrize(
    ("atom", "edge"),
    [
        # sqrt(n) >= 2 first at n = 4.
        ("floor(sqrt(floor(time()))) >= 2", 4.0),
        # exp(n/4) >= 3 first at n = 5, as 4*ln(3) = 4.39.
        ("floor(exp(floor(time())/4)) >= 3", 5.0),
        # log(n + 1) >= 1 first at n = 2, as e - 1 = 1.72.
        ("floor(log(floor(time())+1)) >= 1", 2.0),
        # floor(sqrt(floor(t/2))) + floor(t) is 6 on [5, 6) and 7 at 6.
        ("floor(sqrt(floor(time()/2))) + floor(time()) >= 7", 6.0),
        # C's round(0.5) is 1; Python's builtin, a half to even, is 0 and
        # put the edge at 2.
        ("round(floor(time())/2) >= 1", 1.0),
        # ExprTk's frac(-1.5) is -0.5, so floor(t) >= 2.5; sympy's frac read
        # 0.5 and put the edge at 2.
        ("floor(time()) + frac(-1.5) >= 2", 3.0),
    ],
)
def test_a_step_of_a_function_of_a_step_has_its_edge_found(atom, edge):
    assert sw._resolve_step_edge_stop_times(atom, _scope(), 0.0, 10.0) == [edge]


@pytest.mark.parametrize(
    ("atom", "edges"),
    [
        # n/3 - 2 for n = 0..6 has x - trunc(x) of 0, -2/3, -1/3, 0, -2/3, -1/3,
        # 0: below -0.4 at n = 1 and 4 only. sympy's x - floor(x) listed none.
        ("frac(floor(time())/3 - 2) < -0.4", [1.0, 2.0, 4.0, 5.0]),
        # Never above 0.4. sympy's frac listed 2, 3 and 5.
        ("frac(floor(time())/3 - 2) > 0.4", []),
    ],
)
def test_frac_of_a_step_is_the_engines(atom, edges):
    assert sw._resolve_step_edge_stop_times(atom, _scope(), 0.0, 6.0) == edges


@pytest.mark.parametrize(
    "x",
    [
        0.5,
        1.5,
        2.5,
        -0.5,
        -2.5,
        0.49999999999999994,
        -0.49999999999999994,
        2.0,
        -3.7,
        0.0,
        -0.0,
        -0.3,
        2.0**52 + 0.5,
        1e300,
        -1e300,
        5e-324,
    ],
)
def test_the_printer_writes_round_as_cs(x):
    got = _lambdified_round()(x)
    want = float(Decimal(x).to_integral_value(rounding=ROUND_HALF_UP))
    # C's sign of zero too: round(-0.3) is -0.0.
    assert got == want and math.copysign(1.0, got) == math.copysign(1.0, x)


@pytest.mark.parametrize("x", [math.inf, -math.inf, math.nan])
def test_the_printer_writes_round_as_cs_past_the_finite_doubles(x):
    got = _lambdified_round()(x)
    assert got == x or (math.isnan(x) and math.isnan(got))


def _lambdified_round():
    from bngsim._jacobian import builtin_shadow_bindings

    y = sp.Symbol("y", real=True)
    return sw._lambdify_doubles([y], builtin_shadow_bindings(sp)["round"](y))


def _kink_model(tmp_path, p, q, name="p"):
    path = tmp_path / f"round_{name}_{p}_{q}.net"
    path.write_text(
        NET.replace("    4 t0 2.0\n", f"    4 t0 2.0\n    5 {name} {p}\n")
        .replace(
            "    1 g() 10*abs(q)+s\n    2 f() if(time()>=t0, g(), 0)\n",
            f"    1 f() 10*abs(q-round({name}))+s\n",
        )
        .replace("    1 q 0.5\n", f"    1 q {q}\n")
    )
    return bngsim.Model.from_net(str(path))


@pytest.mark.parametrize(("p", "q", "on"), [(0.5, 1, True), (0.5, 0, False), (2.5, 3, True)])
# Parameters named as math functions a round could be written with.
@pytest.mark.parametrize("name", ["p", "trunc", "copysign"])
def test_the_kink_check_reads_round_as_cs(tmp_path, p, q, on, name):
    found = pk.parameters_on_a_kink(_kink_model(tmp_path, p, q, name)._core, ["q"])
    assert bool(found) is on, found
