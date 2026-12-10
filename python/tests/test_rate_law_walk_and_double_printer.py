"""Two leftovers from #1380 (issue #1458).

The switch scan and the kink check each walked a model's functional rate laws
with a loop of their own. They must read the same laws: a law the kink check
skipped would be a bend it never judged. Both now read them through
:func:`bngsim._switch_sensitivity.functional_rate_laws`.

``_lambdify_doubles`` handed lambdify a printer without the settings lambdify
gives a printer it builds itself, so ``exp`` printed as ``math.exp`` and failed
with a NameError on ``math``.
"""

from __future__ import annotations

import math

import bngsim
import bngsim._parameter_kinks as pk
import bngsim._switch_sensitivity as sw
import pytest

sp = pytest.importorskip("sympy")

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
