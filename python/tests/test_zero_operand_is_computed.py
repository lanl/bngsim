"""A constant zero operand of ``*``, ``/`` or ``+`` is computed, as IEEE does (#1514).

Stock ExprTk folds an operation with a constant 0 operand when it parses the
text, whatever the other operand holds: ``0*x`` and ``0/x`` became 0, ``x/0``
became NaN, and ``0+x`` became ``x``. IEEE arithmetic, which the compiled C,
JAX and BNG2.pl's run_network compute, gives NaN for ``0*x`` where ``x`` is
infinite or NaN, NaN for ``0/x`` where ``x`` is 0 or NaN, ±inf for ``x/0``, and
+0 for ``0+(-0)``. So ``if(0*k1/k3<1,k1,k5)`` at k3 = 0 took the ``k1`` branch
interpreted and the ``k5`` branch compiled and in run_network, with no warning.
The vendored ``exprtk.hpp`` now carries a patch that deletes those folds
(``scripts/exprtk_vendor_patches/``, carry 0001), so every reader of ExprTk
text computes the operation: the interpreter, SSA's functional propensities,
NFsim's function parser, the dual-number Jacobian, derived parameters and a
state switch's residual.

The oracle for a value is IEEE double arithmetic in numpy on the same text,
which shares no code with ExprTk. For a run it is the closed form of a model
whose rate is constant (``X(1) = f()``), with the values BNG2.pl 2.9.3's
run_network gave for the same ``.net`` in the issue: 0.5, 2.5, and a refusal.

SymPy folds ``0*x`` to 0 too, and it reads the text for the analytical
Jacobian and the sensitivities. That matters only where a NaN would not reach
the rate (a condition, a comparison, ``max``...), since elsewhere the rate is
NaN and the run stops on it. A law with such a zero is given no closed-form
derivative, so the run differences the compiled right-hand side instead: the
last tests here hold ``Model.jacobian`` and a sensitivity to the closed form.
"""

from __future__ import annotations

import contextlib
import io
import math
import os
import re
import struct
import sys
from pathlib import Path

import bngsim
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_expr_tree as T  # noqa: E402


def _has_cc() -> bool:
    try:
        from bngsim import _codegen

        _codegen._find_c_compiler()
        return True
    except Exception:
        return False


needs_cc = pytest.mark.skipif(not _has_cc(), reason="no C compiler available")


def _same(a: float, b: float) -> bool:
    """The same double, bit for bit, any NaN matching any NaN."""
    if math.isnan(a) and math.isnan(b):
        return True
    return struct.pack("<d", a) == struct.pack("<d", b)


# ─── The engine's value of each shape ────────────────────────────────────────

# Each shape of stock ExprTk's folds: a constant zero beside a name (cov, voc),
# a call (cob, boc), and a constant-and-branch node it regroups with (cocob,
# coboc), as a literal and as a constant that folds to zero. The last few were
# computed already on main; they keep the folds' neighbours honest.
_TEXTS = [
    "0*a", "a*0", "0/a", "a/0", "-0*a", "a*0.0", "a/0.0", "0+a", "a+0", "0*a+b",
    "(1-1)*a", "a/(1-1)", "(2-2)/a", "(0*a)*3", "3*(0*a)", "b*(0*a)", "0*a/b",
    "0*log(a)", "log(a)*0", "0/log(a)", "log(a)/0", "0*exp(a)", "0*sin(a)*b",
    "0+sin(a)", "sin(a)+0", "0*(2+sin(a))", "(2+sin(a))*0", "0*(2*sin(a))",
    "(2*sin(a))*0", "(2/sin(a))*0", "(sin(a)/2)/0", "(2-sin(a))/0", "0/(2+sin(a))",
    "if(0*a<1,3,4)", "if(a/0>1,3,4)", "max(0*a,2)", "equal(0*a,0)",
    "0*(a/b)", "(a/b)/0", "0*(a+1)", "0*(a*10)", "0*(1/a)", "a-0", "0-a",
    # ExprTk regroups c*a +/- c*b to c*(a +/- b) and a/c +/- b/c to (a +/- b)/c,
    # which IEEE arithmetic is not at c = 0 or c = inf: a/0 - b/0 is NaN at a =
    # 1.5, where (a - b)/0 is -inf; inf*a + inf*b is NaN at a = 0; and
    # 1/(a*0 + b*(-0.0)) is -inf at a = -1.5, where 1/(0*(a + b)) is +inf.
    # Each regroup has a shape at c = 0 or -0 and one at c = inf here.
    "a/0-b/0", "a/0+b/0", "a/0-b/(-0.0)", "1/(a/(1/0)-b/(1/0))",
    "a*(1/0)+b*(1/0)", "1/(a*0+b*(-0.0))", "(1/0)*a+(1/0)*b", "1/((-0.0)*a+(-0.0)*b)",
    "(1/0)*a+b*(1/0)", "1/((-0.0)*a+b*(-0.0))", "a*(1/0)+(1/0)*b", "1/(a*(-0.0)+(-0.0)*b)",
    "a/2-b/2",
]  # fmt: skip
_A = [math.inf, -math.inf, math.nan, 0.0, -0.0, 1.5, -1.5]

_NUMPY = {
    "log": np.log,
    "exp": np.exp,
    "sin": np.sin,
    # ExprTk's max is std::max: (a < b) ? b : a.
    "max": lambda x, y: y if x < y else x,
    "equal": lambda x, y: np.float64(1.0) if x == y else np.float64(0.0),
}


def _ieee(text: str, a: float, b: float = 2.0) -> float:
    """``text`` in IEEE double arithmetic: numpy's float64, as C computes."""
    m = re.fullmatch(r"if\((.*)<1,3,4\)|if\((.*)>1,3,4\)", text)
    with np.errstate(all="ignore"):
        if m:
            inner = m.group(1) or m.group(2)
            v = _ieee(inner, a, b)
            return 3.0 if (v < 1 if m.group(1) else v > 1) else 4.0
        env = dict(_NUMPY, a=np.float64(a), b=np.float64(b), _f=np.float64)
        # Every literal is a double, as in C: Python's -0 is the integer 0,
        # which would drop the sign IEEE gives -0*a, and Python's 1.0/0.0
        # raises where C's is inf.
        text = re.sub(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.])", r"_f(\1)", text)
        return float(eval(text, {"__builtins__": {}}, env))  # noqa: S307 - test-only texts


@pytest.fixture(scope="module")
def probe(tmp_path_factory):
    return T.Probe(tmp_path_factory.mktemp("zero_probe"), {"a", "b"})


@pytest.mark.parametrize("text", _TEXTS)
def test_the_engine_computes_a_constant_zero_operand(probe, text):
    """The interpreter's value of ``text`` is IEEE arithmetic's, to the bit
    (the sign of a zero included), at infinite, NaN, zero and finite ``a``.
    On main 36 of these differed: 0*a was 0 at a = inf, a/0 was NaN at 1.5,
    and 0+a was -0.0 at a = -0.0. With those folds gone and the regroups
    left, a/0-b/0 read -inf at a = 1.5 and a*(1/0)+b*(1/0) read inf at a = 0."""
    probe.core.set_function_eval_expression("zz_f0", text)
    wrong = []
    for a in _A:
        probe.core.set_param("a", a)
        probe.core.set_param("b", 2.0)
        with contextlib.redirect_stderr(io.StringIO()):
            got = probe.core._eval_functions(0.0, [1.0])["zz_f0"]
        want = _ieee(text, a)
        if not _same(got, want):
            wrong.append((a, got, want))
    assert not wrong, (text, wrong)


# ─── Runs: the issue's model ─────────────────────────────────────────────────

_NET = """begin parameters
    1 k1 2.5
    2 k3 0.0
    3 k5 0.5
    4 kx 1.0
end parameters
begin species
    1 X() 0
end species
begin functions
    1 f() {body}
end functions
begin reactions
    1 0 1 f
end reactions
begin groups
    1 Xtot 1
end groups
"""

# X(1) = f(), as IEEE arithmetic gives it and BNG2.pl 2.9.3's run_network ran
# it (the issue's table); None where the rate is NaN, which both refuse.
_RUN_CASES = {
    "if(0*k1/k3<1,k1,k5)": 0.5,
    "if(kx/0>1,k1,k5)": 2.5,
    "0*k1/k3": None,
    # inf - inf is NaN; ExprTk's regroup to (k1 - k5)/0 made it 2/0 = inf, so
    # interpreted it took k1, once x/0 was no longer folded to NaN.
    "if(k1/0-k5/0>1,k1,k5)": 0.5,
}


def _x1(tmp_path: Path, body: str, **kw) -> float | None:
    net = tmp_path / "m.net"
    net.write_text(_NET.format(body=body))
    with contextlib.redirect_stderr(io.StringIO()):
        sim = bngsim.Simulator(bngsim.Model.from_net(str(net)), method="ode", **kw)
        try:
            r = sim.run(t_span=(0, 1), n_points=2, rtol=1e-10, atol=1e-12)
        except bngsim.SimulationError:
            return None
    return float(np.asarray(r.species)[-1, 0])


@pytest.mark.parametrize("body", list(_RUN_CASES))
def test_an_interpreted_run_reads_the_rate_as_run_network_does(tmp_path, body):
    """codegen=False ran 2.5, 0.5 and 0 on main, and finished each time. The
    last case main ran right, by its fold of k1/0 to NaN, and with the folds
    alone deleted it ran 2.5."""
    want = _RUN_CASES[body]
    got = _x1(tmp_path, body, codegen=False)
    if want is None:
        assert got is None, got
    else:
        assert got == pytest.approx(want, rel=1e-9)


@needs_cc
@pytest.mark.parametrize("body", list(_RUN_CASES))
def test_compiled_and_interpreted_runs_agree(tmp_path, body):
    """Compiled, the rate was IEEE's on main too; both paths now agree."""
    assert _x1(tmp_path, body, codegen=True) == _x1(tmp_path, body, codegen=False)


def test_an_ssa_functional_propensity_is_computed(tmp_path):
    """SSA reads a functional propensity with the interpreter. Zo counts a
    species nothing makes, so 0*k1/Zo is 0/0 = NaN, the condition is false
    and the propensity is k5 = 500: X(1) is Poisson with mean 500. On main the
    fold made it k1 = 2500 (2490 to 2581 over five seeds in the issue). Eight
    standard deviations either side of 500 is 321 to 679."""
    net = tmp_path / "ssa.net"
    net.write_text(
        _NET.replace("1 k1 2.5", "1 k1 2500")
        .replace("3 k5 0.5", "3 k5 500")
        .replace("    1 X() 0\n", "    1 X() 0\n    2 Z() 0\n")
        .replace("    1 Xtot 1\n", "    1 Xtot 1\n    2 Zo 2\n")
        .format(body="if(0*k1/Zo<1,k1,k5)")
    )
    model = bngsim.Model.from_net(str(net))
    for seed in (1, 2, 3):
        r = bngsim.Simulator(model, method="ssa").run(
            t_span=(0, 1), n_points=2, seed=seed, start="initial"
        )
        x1 = float(np.asarray(r.species)[-1, 0])
        assert 500 - 8 * math.sqrt(500) < x1 < 500 + 8 * math.sqrt(500), (seed, x1)


def test_a_derived_parameter_is_computed(tmp_path):
    """A parameter's expression is compiled by the same evaluator: kx/0 is
    +inf (it was NaN), and the condition over 0*k1/k3 takes k5 (it took k1)."""
    net = tmp_path / "p.net"
    net.write_text(
        _NET.replace(
            "    4 kx 1.0\n",
            "    4 kx 1.0\n    5 kinf kx/0\n    6 kpick if(0*k1/k3<1,k1,k5)\n",
        ).format(body="k5")
    )
    with contextlib.redirect_stderr(io.StringIO()):
        model = bngsim.Model.from_net(str(net))
    assert model.get_param("kinf") == math.inf
    assert model.get_param("kpick") == 0.5


def test_a_state_switch_residual_reads_its_condition():
    """A state switch's residual computes each repeated group once, into a
    variable. Sharing ``(z-2)`` made the residual read ``0/(c1)``, which stock
    ExprTk folded to 0, where the condition as written computed 0/0 = NaN:
    the residual read 0.2 at z = 2 and the condition NaN (#2174's comment).
    Both are NaN now, and both read 0.2 at z = 3."""
    model = bngsim.Model.from_antimony_string(
        "species A = 1.5; x = 1.3; z = 2; y = 0.5; k = 1; J1: A -> ; k*A"
    )
    core = model._core
    cond = "A + (1-1)/(z-2) > x + (1-1)/(z-2)"
    residual, written = core._state_switch_residual_values(cond, 0.0, [1.5])
    assert math.isnan(written)
    assert math.isnan(residual)
    core.set_param("z", 3.0)
    residual, written = core._state_switch_residual_values(cond, 0.0, [1.5])
    assert residual == pytest.approx(0.2) and written == pytest.approx(0.2)


# ─── NFsim's own parser of the same header ───────────────────────────────────

_NF_FUNCTIONS = {
    # frac counts molecules of F, which no rule touches: 7 for all time.
    "zero_over_zero": ("0*frac/(frac-7)", math.nan),
    "over_zero": ("frac/0", math.inf),
    "hidden_zero": ("if(0*frac/(frac-7)&lt;1,2,3)", 3.0),
}


@pytest.mark.skipif(not getattr(bngsim, "HAS_NFSIM", False), reason="NFsim not compiled in")
def test_nfsim_computes_a_constant_zero_operand(data_dir, tmp_path):
    """NFsim's function parser includes the same exprtk.hpp. On main the three
    columns read 0, NaN and 2."""
    from bngsim._bngsim_core import NfsimSimulator, TimeSpec

    text = (data_dir / "nfsim" / "exprtk_shim_parity.xml").read_text()
    added = "".join(
        f'      <Function id="{name}">\n        <ListOfReferences>\n'
        '          <Reference name="frac" type="Observable"/>\n'
        f"        </ListOfReferences>\n        <Expression> {expr} </Expression>\n"
        "      </Function>\n"
        for name, (expr, _) in _NF_FUNCTIONS.items()
    )
    assert text.count("    </ListOfFunctions>") == 1
    xml = tmp_path / "zero_operand.xml"
    xml.write_text(text.replace("    </ListOfFunctions>", added + "    </ListOfFunctions>"))
    sim = NfsimSimulator(str(xml))
    ts = TimeSpec()
    ts.t_start, ts.t_end, ts.n_points = 0.0, 1.0, 2
    res = sim.run(ts, 12345)
    names = list(res.expression_names)
    last = np.asarray(res.expression_data[res.n_times - 1]).ravel()
    for name, (_, want) in _NF_FUNCTIONS.items():
        assert _same(float(last[names.index(name)]), want), (name, last[names.index(name)])


@pytest.mark.skipif(
    not getattr(bngsim, "HAS_RULEMONKEY", False), reason="RuleMonkey not compiled in"
)
def test_rulemonkey_computes_a_constant_zero_operand(data_dir, tmp_path):
    """RuleMonkey reads its rate laws with the engine's ExprTk too (it links
    bngsim::expression). B -> 0 at g()*B, g() = if(B/0>1,2,0): B/0 is +inf
    while B > 0, so g() is 2 and B decays. On main ExprTk folded B/0 to NaN,
    NaN > 1 is false, g() was 0, and B stayed at 10. (An observable is a
    finite count, so of the folds only x/0 can reach a RuleMonkey rate; and
    ExprTk computed 0*B/(B-10) on main as well.)"""
    src = data_dir / "nfsim"
    texts = {
        "net": src.joinpath("nan_rate_law.net").read_text(),
        "xml": src.joinpath("nan_rate_law.xml").read_text(),
    }
    edits = [
        ("net", "g() sqrt(k)", "g() if(B/0>1,2,0)"),
        (
            "xml",
            "<Expression> sqrt(k) </Expression>",
            "<Expression> if(B/0&gt;1,2,0) </Expression>",
        ),
        (
            "xml",
            '<Reference name="k" type="Constant"/>',
            '<Reference name="B" type="Observable"/>',
        ),
    ]
    for which, old, new in edits:
        assert texts[which].count(old) == 1, old
        texts[which] = texts[which].replace(old, new)
    (tmp_path / "zero.net").write_text(texts["net"])
    (tmp_path / "zero.xml").write_text(texts["xml"])
    model = bngsim.Model.from_net(str(tmp_path / "zero.net"))
    sim = bngsim.Simulator(model, method="rulemonkey", xml_path=str(tmp_path / "zero.xml"))
    b = sim.run(t_span=(0.0, 1.0), n_points=11, seed=1, start="initial").observables["B"]
    # At 2 per B, that no B goes by t = 1 has probability exp(-20).
    assert b[0] == 10 and b[-1] < 10, list(b)


# ─── The derivatives: no closed form through a hidden zero ───────────────────

_DECAY = """begin parameters
    1 k1 2.5
    2 k3 0.0
    3 k5 0.5
    4 kd 1.0
end parameters
begin species
    1 X() 1
end species
begin functions
    1 f() {body}
end functions
begin reactions
    1 1 0 f
end reactions
begin groups
    1 Xtot 1
end groups
"""


def test_model_jacobian_takes_the_branch_the_rate_takes(tmp_path):
    """X -> 0 at f()*X, with f() = if(0*k1/k3<1,k1,k5) = k5 (IEEE). The rate
    and its Jacobian are -k5*X and -k5. On main the interpreter's rate read
    -k1*X, and SymPy's closed-form Jacobian -k1."""
    net = tmp_path / "d.net"
    net.write_text(_DECAY.format(body="if(0*k1/k3<1,k1,k5)"))
    with contextlib.redirect_stderr(io.StringIO()):
        model = bngsim.Model.from_net(str(net))
        rhs = np.asarray(model.rhs([2.0], 0.0), dtype=float)
        jac = np.asarray(model.jacobian([2.0], 0.0), dtype=float)
    assert rhs[0] == pytest.approx(-0.5 * 2.0, rel=1e-12)
    assert jac[0, 0] == pytest.approx(-0.5, rel=1e-6)


def _decay_sensitivity_run(tmp_path, jacobian: str):
    net = tmp_path / "s.net"
    net.write_text(_DECAY.format(body="kd*if(0*k1/k3<1,k1,k5)"))
    with contextlib.redirect_stderr(io.StringIO()):
        sim = bngsim.Simulator(
            bngsim.Model.from_net(str(net)),
            "ode",
            jacobian=jacobian,
            sensitivity_params=["kd"],
        )
        return sim.run(t_span=(0, 1), n_points=2, rtol=1e-10, atol=1e-12)


@needs_cc
@pytest.mark.parametrize("jacobian", ["auto", "fd"])
def test_a_sensitivity_through_a_hidden_zero_is_the_closed_form(tmp_path, jacobian):
    """X -> 0 at kd*f()*X: X(t) = exp(-kd*k5*t), so dX/dkd = -k5*t*X(t) =
    -0.30327 at t = 1 and kd = 1. On main the run was right (X(1) = 0.60653)
    and dX/dkd read -1.51633, the k1 branch's -k1*t*X(t), with no warning:
    sympy read 0*k1/k3 as 0 and took the k1 branch. The law has no closed-form
    derivative now, and the sensitivity right-hand side is the engine's."""
    r = _decay_sensitivity_run(tmp_path, jacobian)
    x1 = math.exp(-0.5)
    assert float(np.asarray(r.species)[-1, 0]) == pytest.approx(x1, rel=1e-7)
    assert float(np.asarray(r.sensitivities)[-1].ravel()[0]) == pytest.approx(-0.5 * x1, rel=1e-5)


@needs_cc
def test_an_analytical_jacobian_through_a_hidden_zero_is_refused(tmp_path):
    """The law above has no closed-form Jacobian here, and asked for one, the
    run says so, as for any law sympy cannot differentiate: on main it ran
    with the k1 branch's."""
    with pytest.raises(bngsim.SimulationError, match="analytical Jacobian is not available"):
        _decay_sensitivity_run(tmp_path, "analytical")


def test_a_sensitivity_through_a_derived_parameter_s_hidden_zero(tmp_path, caplog):
    """X -> 0 at kpick*X, kpick = if(0*k1/k3<1,k1,k5) = k5: dX/dk5 = -t*X(t)
    and dX/dk1 = 0. With the header patch alone the run read kpick = k5, but
    sympy's chain rule through kpick read 0*k1/k3 as 0 and gave k1's column,
    dX/dk1 = -0.60653 and dX/dk5 = 0, with no warning. The derived parameter
    has no closed-form partial now, and the run says it differences instead."""
    net = tmp_path / "dp.net"
    net.write_text(
        _DECAY.replace("    4 kd 1.0\n", "    4 kd 1.0\n    5 kpick if(0*k1/k3<1,k1,k5)\n").format(
            body="kpick"
        )
    )
    with caplog.at_level("WARNING", logger="bngsim"):
        sim = bngsim.Simulator(
            bngsim.Model.from_net(str(net)), "ode", sensitivity_params=["k5", "k1"]
        )
        r = sim.run(t_span=(0, 1), n_points=2, rtol=1e-10, atol=1e-12)
    assert "sympy would read a zero operand" in caplog.text
    x1 = math.exp(-0.5)
    assert float(np.asarray(r.species)[-1, 0]) == pytest.approx(x1, rel=1e-7)
    d_k5, d_k1 = (float(v) for v in np.asarray(r.sensitivities)[-1].ravel())
    assert d_k5 == pytest.approx(-x1, rel=1e-5)
    assert abs(d_k1) < 1e-6


@needs_cc
@pytest.mark.parametrize("jacobian", ["analytical", "auto"])
def test_a_zero_times_an_observable_keeps_its_closed_form(tmp_path, caplog, jacobian):
    """X -> 0 at kd*if(0*Xtot<1,k5,k1)*X: the observable Xtot is finite, so
    0*Xtot is 0 to the engine as to sympy and the rate is kd*k5*X. The law
    keeps its closed-form Jacobian and sensitivity right-hand side, as on
    main, where a check that read Xtot as a parameter, which may be infinite,
    declined both. dX/dkd = -k5*t*X(t)."""
    net = tmp_path / "o.net"
    net.write_text(_DECAY.format(body="kd*if(0*Xtot<1,k5,k1)"))
    with caplog.at_level("WARNING", logger="bngsim"), contextlib.redirect_stderr(io.StringIO()):
        sim = bngsim.Simulator(
            bngsim.Model.from_net(str(net)),
            "ode",
            jacobian=jacobian,
            sensitivity_params=["kd"],
        )
        r = sim.run(t_span=(0, 1), n_points=2, rtol=1e-10, atol=1e-12)
    assert "could not be parsed" not in caplog.text
    x1 = math.exp(-0.5)
    assert float(np.asarray(r.species)[-1, 0]) == pytest.approx(x1, rel=1e-7)
    assert float(np.asarray(r.sensitivities)[-1].ravel()[0]) == pytest.approx(-0.5 * x1, rel=1e-5)


def _sens_run(tmp_path, net_text: str, params: list[str], **kw):
    net = tmp_path / "z.net"
    net.write_text(net_text)
    with contextlib.redirect_stderr(io.StringIO()):
        sim = bngsim.Simulator(
            bngsim.Model.from_net(str(net)), "ode", sensitivity_params=params, **kw
        )
        r = sim.run(t_span=(0, 1), n_points=2, rtol=1e-10, atol=1e-12)
    return float(np.asarray(r.species)[-1, 0]), np.asarray(r.sensitivities)[-1].ravel()


_KZ = "    4 kd 1.0\n    5 kz k1/k3\n"
_NET_DECAY_KX = _DECAY.replace("    4 kd 1.0\n", "    4 kd 1.0\n    5 kx 1.0\n")


@pytest.mark.parametrize("product", ["0kz", "(0)(kz)", "0e0kz"])
@pytest.mark.parametrize("where", ["law", "derived parameter"])
def test_a_zero_written_beside_a_name_is_a_product(tmp_path, where, product):
    """ExprTk reads 0kz, (0)(kz) and 0e0kz as 0*kz, which is NaN at kz = k1/k3
    = inf, so if(0kz<1,k1,k5) is k5, and X -> 0 at that rate times X has
    dX/dk5 = -t*X(t) and dX/dk1 = 0. The check that keeps such a law from
    sympy looked for a `*` in it, and these have none: sympy read 0*kz as 0
    and gave k1's column, dX/dk1 = -0.60653 and dX/dk5 = 0, with no warning
    (the review of #1514's fix). A derived parameter's products are written
    out before that check reads it, so it read these right; it is held here
    too."""
    law = f"if({product}<1,k1,k5)"
    if where == "law":
        text = _DECAY.replace("    4 kd 1.0\n", _KZ).format(body=law)
    else:
        text = _DECAY.replace("    4 kd 1.0\n", _KZ + f"    6 kpick {law}\n").format(body="kpick")
    x1, (d_k5, d_k1) = _sens_run(tmp_path, text, ["k5", "k1"])
    assert x1 == pytest.approx(math.exp(-0.5), rel=1e-7)
    assert d_k5 == pytest.approx(-math.exp(-0.5), rel=1e-5)
    assert abs(d_k1) < 1e-6


# A 0 times a number that is finite wherever the run computes it: a plain
# parameter; and, the review's second round found, a product or a sum of
# finite names, a whole power of one, a function built of them, and a derived
# parameter that is (2*kx), which the check read as names that may be infinite.
_FINITE_ZEROS = {
    "0*kx": _NET_DECAY_KX,
    "kx*k1*0": _NET_DECAY_KX,
    "0*(kx+k1)": _NET_DECAY_KX,
    "0*Xtot^2": _NET_DECAY_KX,
    "0*g()": _NET_DECAY_KX.replace("    1 f() {body}\n", "    1 g() kx*Xtot\n    2 f() {body}\n"),
    "0*kz": _NET_DECAY_KX.replace("    5 kx 1.0\n", "    5 kx 1.0\n    6 kz 2*kx\n"),
}


@needs_cc
@pytest.mark.parametrize("zero", list(_FINITE_ZEROS))
def test_a_zero_times_a_plain_parameter_keeps_the_closed_form(tmp_path, zero):
    """X -> 0 at kd*if(Xtot>0*kx+0.5,k1,k5)*X. A plain parameter holds a
    finite number, so 0*kx is 0 to the engine as to sympy: X decays at k1
    until X = 0.5, at t1 = ln 2/(kd*k1), and at k5 after, so X(1) =
    0.5*exp(-kd*k5*(1 - t1)), dX/dkd = -k5*X(1), dX/dk1 = -k5*ln 2*X(1)/k1^2
    and dX/dk5 = (ln 2/k1 - kd)*X(1). Main ran these; a check that read kx as
    a number that may be infinite refused the sensitivities outright. The
    same for each 0 times a sum, a product or a whole power of finite
    numbers."""
    assert "{body}" in _FINITE_ZEROS[zero]
    text = _FINITE_ZEROS[zero].format(body=f"kd*if(Xtot>{zero}+0.5,k1,k5)")
    x1, (d_kd, d_k1, d_k5) = _sens_run(tmp_path, text, ["kd", "k1", "k5"])
    t1 = math.log(2) / 2.5
    want = 0.5 * math.exp(-0.5 * (1 - t1))
    assert x1 == pytest.approx(want, rel=1e-7)
    assert d_kd == pytest.approx(-0.5 * want, rel=1e-4)
    assert d_k1 == pytest.approx(-0.5 * math.log(2) * want / 2.5**2, rel=1e-4)
    assert d_k5 == pytest.approx((math.log(2) / 2.5 - 1) * want, rel=1e-4)


@needs_cc
def test_a_zero_times_a_plain_parameter_keeps_the_analytical_jacobian(tmp_path):
    """X -> 0 at kd*max(k5,0*kx+k1*Xtot)*X, which is kd*k1*X^2 while k1*X >
    k5: X(t) = 1/(1 + kd*k1*t), so X(1) = 1/3.5 and dX/dkd = -k1*t*X(t)^2.
    Main ran this with jacobian="analytical"; the check above refused it."""
    text = _NET_DECAY_KX.format(body="kd*max(k5,0*kx+k1*Xtot)")
    x1, (d_kd,) = _sens_run(tmp_path, text, ["kd"], jacobian="analytical")
    assert x1 == pytest.approx(1 / 3.5, rel=1e-7)
    assert d_kd == pytest.approx(-2.5 / 3.5**2, rel=1e-5)


def test_the_finite_parameters_are_the_plain_ones_and_what_they_build(tmp_path):
    """What the derivatives read as finite: the model's plain parameters, and
    a derived one built of them by sums, products and whole powers, through a
    chain (k2 = 2*k1, kw = (k2 + kd)^2). Not a quotient (kz = k1/k3 is inf at
    k3 = 0, and kq = k1/k5 at k5 = 0 though it is 5 where it is built), nor
    what reads one (kr = 2*kq), nor one whose value is an infinity, written as
    arithmetic the build folds (kinf 1/0)."""
    from bngsim._jacobian import finite_parameter_names

    net = tmp_path / "p.net"
    built = "    6 kinf 1/0\n    7 k2 2*k1\n    8 kw (k2+kd)^2\n    9 kq k1/k5\n    10 kr 2*kq\n"
    net.write_text(_DECAY.replace("    4 kd 1.0\n", _KZ + built).format(body="kd*Xtot"))
    with contextlib.redirect_stderr(io.StringIO()):
        core = bngsim.Model.from_net(str(net))._core
    names = set(core.param_names)
    assert {"kz", "kinf", "k2", "kw", "kq", "kr"} <= names
    assert finite_parameter_names(core, names) == {"k1", "k3", "k5", "kd", "k2", "kw"}
    # Of the constants it is given: a law reads no other name as a parameter.
    assert finite_parameter_names(core, {"k1", "kz", "kinf", "kw"}) == {"k1", "kw"}


def test_finite_through_follows_a_chain_and_nothing_else():
    """A name a definition makes finite wherever the names it reads are, in
    any order of definition; not through a quotient, a call, a name that is
    not finite, a cycle, or a text that does not parse."""
    from bngsim._expr_c import finite_through

    definitions = {
        "a3": "a2^2 + 1",
        "a2": "-a1*kx",
        "a1": "2*kx",
        "q": "kx/a1",
        "c": "exp(kx)",
        "u": "a1 + kn",
        "v": "q*2",
        "y1": "y2 + 1",
        "y2": "y1*2",
        "bad": "2*(kx",
    }
    assert finite_through({"kx"}, definitions) == {"kx", "a1", "a2", "a3"}
    assert finite_through({"kx", "kn"}, definitions) == {"kx", "kn", "a1", "a2", "a3", "u"}
    assert finite_through(set(), definitions) == set()


@needs_cc
def test_a_zero_times_a_derived_quotient_is_kept_from_sympy(tmp_path):
    """X -> 0 at kd*if(0*kq<1,k1,k5)*X, kq = k1/k3, built at k3 = 1 and run at
    k3 = 0: kq is inf, 0*kq is NaN, the condition fails, and X decays at k5,
    X(1) = exp(-kd*k5) and dX/dkd = -k5*X(1). kq is 2.5 where the model is
    built, but a derived parameter is finite only where its expression is:
    read as finite, sympy took k1's branch for dX/dkd."""
    net = tmp_path / "q.net"
    net.write_text(
        _DECAY.replace("    2 k3 0.0\n", "    2 k3 1.0\n")
        .replace("    4 kd 1.0\n", "    4 kd 1.0\n    5 kq k1/k3\n")
        .format(body="kd*if(0*kq<1,k1,k5)")
    )
    with contextlib.redirect_stderr(io.StringIO()):
        model = bngsim.Model.from_net(str(net))
        sim = bngsim.Simulator(model, "ode", sensitivity_params=["kd"])
        model.set_param("k3", 0.0)
        r = sim.run(t_span=(0, 1), n_points=2, rtol=1e-10, atol=1e-12)
    x1 = math.exp(-0.5)
    assert float(np.asarray(r.species)[-1, 0]) == pytest.approx(x1, rel=1e-7)
    assert float(np.asarray(r.sensitivities)[-1].ravel()[0]) == pytest.approx(-0.5 * x1, rel=1e-5)


def test_a_derived_parameter_that_reads_0_times_a_plain_one_keeps_its_partials(tmp_path, caplog):
    """kpick = if(0*kx<1,k1,k5) is k1: kx is a plain parameter, so 0*kx is 0
    to the engine as to sympy, and X -> 0 at kd*kpick*X has dX/dk1 =
    -kd*t*X(t) and dX/dk5 = 0 through kpick's closed-form partials, as on
    main, with no word of a difference quotient."""
    text = _NET_DECAY_KX.replace(
        "    5 kx 1.0\n", "    5 kx 1.0\n    6 kpick if(0*kx<1,k1,k5)\n"
    ).format(body="kd*kpick")
    with caplog.at_level("WARNING", logger="bngsim"):
        x1, (d_k1, d_k5) = _sens_run(tmp_path, text, ["k1", "k5"])
    assert "sympy would read a zero operand" not in caplog.text
    assert x1 == pytest.approx(math.exp(-2.5), rel=1e-7)
    assert d_k1 == pytest.approx(-math.exp(-2.5), rel=1e-5)
    assert abs(d_k5) < 1e-6


# ─── What else reads a law through sympy ─────────────────────────────────────

_KINK_NET = """begin parameters
    1 s   1.3
    2 k1  0.21
    3 q   1.0
end parameters
begin species
    1 X() 0
end species
begin groups
    1 Xo 1
end groups
begin functions
    1 r() {law}
end functions
begin reactions
    1 0 1 r
    2 1 0 k1
end reactions
"""


@pytest.mark.parametrize("zero", ["0*s", "0*Xo"])
def test_a_kink_beside_a_zero_times_a_finite_name_is_refused(tmp_path, zero):
    """r() = 10*min(q + 0*s, 1) + s at q = 1 sits on min's kink in q, as
    10*min(q, 1) + s does, and a sensitivity to q is refused (issue #1332).
    The kink check reads the law through the sympy parse, which declines a 0
    times a name under min unless it is told the name is finite. It was told
    nothing, so it skipped the law, and the run returned the compiled column
    at the tie with no word."""
    from bngsim._parameter_kinks import parameters_on_a_kink

    path = tmp_path / "kink.net"
    path.write_text(_KINK_NET.format(law=f"10*min(q + {zero}, 1) + s"))
    m = bngsim.Model.from_net(str(path))
    assert parameters_on_a_kink(m._core, ["q"]) == [
        "'q' in reaction 1 (r): min(1, q), whose arguments [1, q] tie at 1"
    ]
    with (
        contextlib.redirect_stderr(io.StringIO()),
        pytest.raises(bngsim.SensitivityUnsupportedError, match="sits on a kink of a rate law"),
    ):
        bngsim.Simulator(m, method="ode", sensitivity_params=["s", "q"]).run(
            t_span=(0, 100), n_points=2
        )


@pytest.mark.parametrize("reader", ["if(0*kx > 1, 0, 1)", "min(1 + 0*Tobs, 2)"])
def test_a_pulse_beside_a_zero_times_a_finite_name_is_stopped_on(tmp_path, reader):
    """X -> Y at a Gaussian of area 0.5 in a counter T fed at rate 2, centred
    at T = 50 (t = 25), times a factor that is 1: Y(30) = 10*(1 - e^(-1/4)),
    as in test_smooth_pulse_stops. The search for the pulse reads the law
    through the sympy parse, which declines a 0 times a name under a reader
    unless it is told the name is finite. It was told nothing, so the pulse
    went unseen, the run stepped over it, and Y(30) was 0."""
    from bngsim._smooth_pulses import smooth_pulse_stops

    gauss = "kx*0.5/(s*sqrt(_pi))*exp(-((Tobs-c)/s)^2)"
    path = tmp_path / "pulse.net"
    path.write_text(
        "begin parameters\n 1 kx 1\n 2 k_clock 2\n 3 c 50.0\n 4 s 0.005\nend parameters\n"
        "begin species\n 1 T() 0\n 2 X() 10\n 3 Y() 0\nend species\n"
        f"begin functions\n 1 f() {reader}*{gauss}\nend functions\n"
        "begin reactions\n 1 0 1 k_clock\n 2 2 3 f #_FUNC\nend reactions\n"
        "begin groups\n 1 Tobs 1\nend groups\n"
    )
    m = bngsim.Model.from_net(str(path))
    assert [stop.time for stop in smooth_pulse_stops(m._core, 0.0, 30.0)] == pytest.approx([25.0])
    with contextlib.redirect_stderr(io.StringIO()):
        r = bngsim.Simulator(m, method="ode").run(
            t_span=(0, 30), n_points=3, rtol=1e-9, atol=1e-11
        )
    assert float(np.asarray(r.species)[-1, 2]) == pytest.approx(
        10.0 * (1.0 - math.exp(-0.25)), rel=1e-6
    )


@needs_cc
def test_an_output_sensitivity_beside_a_zero_times_a_finite_name(tmp_path):
    """0 -> A at s, A -> 0 at k, A(0) = 1, so A(t) = s/k + (1 - s/k)e^(-kt).
    F = sc*root(Atot + 0*K, 2) is sc*sqrt(A): dF/dsc = sqrt(A) and dF/dk =
    sc*(dA/dk)/(2*sqrt(A)), and the same with 0*Atot and with 0*Kz, Kz a
    derived parameter set to 2*K. The output partials read
    the body through the sympy parse, which declines a 0 times a name under
    root unless it is told the name is finite. It was told nothing, and both
    were refused, where main gave them. A 0 times a function's value is still
    refused there: the function may be NaN or infinite."""
    s, k, big_k, sc, t = 1.5, 0.3, 2.0, 1.37, 2.0
    path = tmp_path / "out.net"
    path.write_text(
        f"begin parameters\n 1 s {s}\n 2 k {k}\n 3 K {big_k}\n 4 sc {sc}\n 5 Kz 2*K\n"
        "end parameters\n"
        "begin species\n 1 A() 1.0\nend species\n"
        "begin reactions\n 1 0 1 s\n 2 1 0 k\nend reactions\n"
        "begin groups\n 1 Atot 1\nend groups\nbegin functions\n"
        " 1 o_k() sc*root(Atot + 0*K, 2)\n 2 o_a() sc*root(Atot + 0*Atot, 2)\n"
        " 3 o_f() sc*root(Atot + 0*o_k(), 2)\n 4 o_z() sc*root(Atot + 0*Kz, 2)\n"
        "end functions\n"
    )
    with contextlib.redirect_stderr(io.StringIO()):
        sim = bngsim.Simulator(
            bngsim.Model.from_net(str(path)), method="ode", sensitivity_params=["k", "sc"]
        )
        r = sim.run(sample_times=[0.0, 1.0, t], rtol=1e-10, atol=1e-12)
    e = math.exp(-k * t)
    a = s / k + (1 - s / k) * e
    da_dk = -(s / k**2) * (1 - e) - t * (1 - s / k) * e
    want = [sc * da_dk / (2 * math.sqrt(a)), math.sqrt(a)]
    for name in ["o_k", "o_a", "o_z"]:
        got = r.output_sensitivities(f"expression:{name}")[-1, 0, :]
        np.testing.assert_allclose(got, want, rtol=1e-7, err_msg=name)
    with pytest.raises(bngsim.UsageError, match="could not parse expression"):
        r.output_sensitivities("expression:o_f")


def _sbml_size_cases() -> dict[str, tuple[str, np.ndarray]]:
    """Each SBML document, and cv at t = 0, 1, 2: cv sized at 2 + 0.1*S3, or
    2 + 0.1*P with P' = -0.1*P from 2, or 2 + rateOf(S3), written with a 0
    times a name under a reader, by the rule, the rate rule its size reads,
    or the law S3 decays by. The name is a species, a constant parameter or
    compartment, a rate rule's variable, a local parameter, or what an
    assignment rule sets to a product of those (Q = 2*k)."""
    import test_size_rate_unknown_refused as R

    a, ci, cn = R.a, R.ci, R.cn
    k = '<parameter id="k" value="1" constant="true"/>'
    p = '<parameter id="P" value="2" constant="false"/>'
    s3 = a("times", cn(0.1), ci("S3"))
    cv = 2 + 0.1 * R.S3_T

    def zero(name):
        return a("times", cn(0), ci(name))

    piece = (
        f"<piecewise><piece>{cn(1)}{a('lt', zero('k'), cn(1))}</piece>"
        f"<otherwise>{cn(2)}</otherwise></piecewise>"
    )
    p_decays = [("P", a("times", cn(-0.1), ci("P")))]
    law = a("times", cn(0.1), ci("S3"), ci("c"))
    xml = R.doc([("cv", a("plus", cn(2), R.ROF_S3))])
    plain = f"<kineticLaw><math {R._M}>{law}</math></kineticLaw>"
    assert xml.count(plain) == 1
    local = (
        f"<kineticLaw><math {R._M}>{a('times', law, a('max', cn(1), zero('kl')))}</math>"
        '<listOfLocalParameters><localParameter id="kl" value="1"/>'
        "</listOfLocalParameters></kineticLaw>"
    )
    docs = {
        "piecewise(1, 0*k < 1, 2)": R.doc(
            [("cv", a("plus", cn(2), a("times", s3, piece)))], params=k
        ),
        "max(0*k, 0.1*S3)": R.doc([("cv", a("plus", cn(2), a("max", zero("k"), s3)))], params=k),
        "max(0*S3, 0.1*S3)": R.doc([("cv", a("plus", cn(2), a("max", zero("S3"), s3)))]),
        "max(0*c, 0.1*S3), c a constant compartment": R.doc(
            [("cv", a("plus", cn(2), a("max", zero("c"), s3)))]
        ),
        "max(0*P, 0.1*P), P a rate rule's": R.doc(
            [("cv", a("plus", cn(2), a("max", zero("P"), a("times", cn(0.1), ci("P")))))],
            params=p,
            rate_rules=p_decays,
        ),
        "max(0*Q, 0.1*S3), Q an assignment rule's 2*k": R.doc(
            [
                ("Q", a("times", cn(2), ci("k"))),
                ("cv", a("plus", cn(2), a("max", zero("Q"), s3))),
            ],
            params=k + '<parameter id="Q" value="2" constant="false"/>',
        ),
        "P' = -0.1*P*max(1, 0*k)": R.doc(
            [("cv", a("plus", cn(2), a("times", cn(0.1), ci("P"))))],
            params=k + p,
            rate_rules=[("P", a("times", cn(-0.1), ci("P"), a("max", cn(1), zero("k"))))],
        ),
    }
    out = {name: (doc, cv) for name, doc in docs.items()}
    # The rate of rateOf(S3) is read off the law S3 decays by (#1281).
    out["rateOf(S3), S3 at 0.1*S3*c*max(1, 0*kl), kl a local parameter"] = (
        xml.replace(plain, local),
        2 + R.RATE_T,
    )
    return out


@pytest.mark.parametrize("case", list(_sbml_size_cases()))
def test_a_size_beside_a_zero_times_a_finite_name_is_diluted(case):
    """X in cv at 0.25*X*cv, and cv at 2 + 0.1*S3 (S3 decaying at 0.1*S3
    from 2), 2 + 0.1*P (P the same) or 2 + rateOf(S3), as each case writes
    it: [X] is X's
    amount over cv(t), as in test_size_rate_unknown_refused. The loader reads
    the rule, a rate rule it reads and the law S3 decays by through the sympy
    parse for cv's rate, which declines a 0 times a name under a reader
    unless it is told the name is finite. It was told nothing, and each
    model, which main loads, was refused as one whose size moves at a rate
    bngsim cannot follow."""
    import test_size_rate_unknown_refused as R

    xml, cv = _sbml_size_cases()[case]
    with contextlib.redirect_stderr(io.StringIO()):
        x = R._x(xml)
    np.testing.assert_allclose(x, R._amount_over(cv), rtol=1e-5)


@pytest.mark.parametrize("partner", ["kx", "kx + Q"])
def test_an_sbml_law_beside_a_zero_times_a_finite_name_keeps_its_jacobian(partner):
    """S -> 0 at k*S*c*max(1, 0*kx) in an SBML model, kx a constant parameter,
    or at k*S*c*max(1, 0*(kx + Q)), Q what an assignment rule sets to 2*kx:
    max(1, 0) is 1, so S(t) =
    exp(-k*t), and the law's Jacobian is -k. An SBML law takes its Jacobian
    per species, and that path read kx as a name that may be infinite unless
    told otherwise: jacobian="analytical" was refused, where main ran it."""
    import test_size_rate_unknown_refused as R

    a, ci, cn = R.a, R.ci, R.cn
    times = ci("kx") if partner == "kx" else a("plus", ci("kx"), ci("Q"))
    law = a("times", ci("k"), ci("S"), ci("c"), a("max", cn(1), a("times", cn(0), times)))
    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">'
        '<model id="m"><listOfCompartments><compartment id="c" size="1" constant="true"/>'
        "</listOfCompartments><listOfSpecies>"
        '<species id="S" compartment="c" initialConcentration="1" constant="false" '
        'hasOnlySubstanceUnits="false" boundaryCondition="false"/></listOfSpecies>'
        '<listOfParameters><parameter id="k" value="0.5" constant="true"/>'
        '<parameter id="kx" value="3" constant="true"/>'
        '<parameter id="Q" value="6" constant="false"/></listOfParameters>'
        f'<listOfRules><assignmentRule variable="Q"><math {R._M}>'
        f"{a('times', cn(2), ci('kx'))}</math></assignmentRule></listOfRules>"
        '<listOfReactions><reaction id="r" reversible="false"><listOfReactants>'
        '<speciesReference species="S" stoichiometry="1" constant="true"/></listOfReactants>'
        f"<kineticLaw><math {R._M}>{law}</math></kineticLaw></reaction></listOfReactions>"
        "</model></sbml>"
    )
    with contextlib.redirect_stderr(io.StringIO()):
        model = bngsim.Model.from_sbml_string(xml)
        r = bngsim.Simulator(model, method="ode", jacobian="analytical").run(
            sample_times=[0.0, 1.0], rtol=1e-10, atol=1e-12
        )
    s = np.asarray(r.species)[:, list(r.species_names).index("S")]
    assert s[-1] == pytest.approx(math.exp(-0.5), rel=1e-7)


# ─── Which laws sympy reads otherwise ────────────────────────────────────────


def _engine_at(probe, text: str, a: float) -> float:
    probe.core.set_function_eval_expression("zz_f0", text)
    probe.core.set_param("a", a)
    probe.core.set_param("b", 2.0)
    with contextlib.redirect_stderr(io.StringIO()):
        return probe.core._eval_functions(0.0, [1.0])["zz_f0"]


def test_the_functions_that_read_a_nan_as_a_number_are_the_engines(probe):
    """The check that keeps a law from sympy (sympy_drops_a_nan) takes a NaN
    to reach the rate, but in the nodes that read one as a number. Those are
    the engine's: each built-in function, with a NaN in each place and the
    other arguments any of ten values, gives a number for some of them exactly
    where NAN_TO_A_NUMBER names it; and of the operators, a comparison, a
    logical one, an if()'s condition and a power read a NaN as a number, and
    arithmetic, a negation and an if()'s branch pass it on."""
    from bngsim._expr_c import NAN_TO_A_NUMBER
    from bngsim._expr_tree import BUILTIN_FUNCTIONS

    fills = ["1.5", "0", "-2", "1/0", "-1/0", "1", "3", "0.5", "-0.5", "100"]
    to_a_number = set()
    for name, (least, most) in sorted(BUILTIN_FUNCTIONS.items()):
        for k in range(max(least, 1), (most or 4) + 1):
            for place in range(k):
                for fill in fills:
                    args = [fill] * k
                    args[place] = "a"
                    text = f"{name}({','.join(args)})"
                    if name in to_a_number or not probe.accepts(text):
                        continue
                    try:
                        v = _engine_at(probe, text, math.nan)
                    except RuntimeError:
                        continue
                    if not math.isnan(v):
                        to_a_number.add(name)
    assert to_a_number == NAN_TO_A_NUMBER
    reads_a_number = [
        "a<1",
        "a>=1",
        "a==a",
        "a!=1",
        "a and 1",
        "a or 0",
        "if(a,1,2)",
        "a^0",
        "1^a",
    ]
    passes_it_on = ["a+1", "a-1", "a*2", "a/2", "2/a", "a%2", "-a", "if(1,a,2)", "if(0,2,a)"]
    assert [t for t in reads_a_number if math.isnan(_engine_at(probe, t, math.nan))] == []
    assert [t for t in passes_it_on if not math.isnan(_engine_at(probe, t, math.nan))] == []


_ZERO_SHAPES = [
    "0*a", "a*0", "0/a", "a/0", "-0*a", "(1-1)*a", "log(1)*a", "0*sin(a)", "0*a/b", "b*(0*a)",
    "a/(1-1)", "a/log(1)", "1/(0*a)", "(0*a)^(-1)", "pow(0*a,-1)", "0^(-b)*a",
    "(1-1)^(-1)", "pow(1-1,-1)", "a/exp(1000)^(-1)",
]  # fmt: skip
_READERS = [
    "if({}<1,3,4)", "if({}>1,3,4)", "if({},3,4)", "max({},2)", "min(2,{})", "2^({})",
    "({})^0", "sgn({})", "(({})<1) and (b>1)", "not({})", "equal({},0)", "if(b>1,{},4)",
    "3+{}", "exp({})", "exp(-{})", "atan({})", "0.5^({})", "1/({})", "tanh({})",
    "({}<1)+2", "({} and 1)+2",
]  # fmt: skip


def _sympy_value(expr, a: float) -> float | None:
    import sympy as sp

    try:
        if not expr.free_symbols:
            return float(expr)
        f = sp.lambdify(sorted(expr.free_symbols, key=str), expr, "numpy")
        with np.errstate(all="ignore"):
            return float(
                f(*(a if str(s) == "a" else 2.0 for s in sorted(expr.free_symbols, key=str)))
            )
    except Exception:
        return None


def test_every_law_sympy_reads_otherwise_is_kept_from_it(probe, monkeypatch):
    """Each zero shape read by each node, with ``a`` infinite, NaN, 0 or 1.5:
    where the engine's value is a finite number and sympy's parse of the law
    (the check switched off) gives another, or none, the check names the law,
    and the parse with the check on declines it. A parse that holds sympy's
    complex infinity or nan (``exp(-a/0)`` is ``exp(zoo*a)`` to sympy, 0 to the
    engine at a = 1.5) the parse declines itself, the check on or off, where
    the zoo is read (here, in a function) or is a nan; the laws left are
    those whose zero sympy folds away unseen. Where the engine's value
    is NaN or infinite (``3+0*a`` at a = inf) the rate is too and the run stops
    on it, so sympy's 3 is never used; and a zero's sign (``0/a`` is -0.0 at a
    = -inf, where sympy reads 0) is no other value to a rate. A zero whose
    partner is a finite constant is no such law."""
    from bngsim import _jacobian
    from bngsim._expr_c import sympy_drops_a_nan

    monkeypatch.setattr(_jacobian, "sympy_drops_a_nan", lambda text, finite=(): False)
    differs, missed = [], []
    for reader in _READERS:
        for shape in _ZERO_SHAPES:
            text = reader.format(shape)
            expr = _jacobian._exprtk_to_sympy(text, closed_forms=True)
            if expr is None:
                continue
            for a in (math.inf, -math.inf, math.nan, 0.0, 1.5):
                got = _sympy_value(expr, a)
                engine = _engine_at(probe, text, a)
                # Compared as numbers: -0.0 is 0.0 to a rate's reader.
                if math.isfinite(engine) and (got is None or got != engine):
                    differs.append(text)
                    if not sympy_drops_a_nan(text):
                        missed.append((text, a))
                    break
    assert not missed
    # Not vacuous: past the parse's own refusal of a zoo or a nan, sympy reads
    # 89 of them otherwise (sympy 1.14), 33 as no number.
    assert len(differs) >= 80, (len(differs), differs)
    monkeypatch.undo()
    assert all(_jacobian._exprtk_to_sympy(t, closed_forms=True) is None for t in differs)
    for text in [
        "if(0*3<1,a,b)", "max(0/2,a)", "if(a-0<1,3,4)", "if(0+a<1,3,4)", "a*b<1", "0*a",
        "a/b", "exp(-a/2)", "kcat*a*b/(1+b)", "(0*a)^2", "0^2*a", "a^(0*b)", "1/(a+0)",
        "(0*a)^0", "0^0*a",
    ]:  # fmt: skip
        assert not sympy_drops_a_nan(text), text


def test_a_zoo_is_refused_where_something_reads_it():
    """sympy's nan and its AccumBounds, anywhere, and its complex infinity in
    a power, a function or a condition, stand for no number the engine
    computes there: exp(-1/(t-t)) is nan to sympy and 0 to the engine, and
    atan(1/(t-t)) is AccumBounds(-pi/2, pi/2) to sympy and pi/2 to it. A zoo
    reached through sums, products and an if's values alone is the law's own
    value, an infinity to the engine as well, and the law is parsed, so what
    reads its derivative says where (SIR_v4's k*A/if(t<=10,a2,0), whose reason
    test_zero_base_power_derivative holds)."""
    from bngsim import _jacobian

    for text in ["k*A/if(t<=10,a2,0)", "k*A+1/(t-t)", "if(t<1,1/(t-t),2)*A"]:
        assert _jacobian._exprtk_to_sympy(text) is not None, text
    for text in [
        "k*A+exp(-1/(t-t))",
        "atan(1/(t-t))*A",
        "0^(-b)*a",
        "if(0^(-b)<1,k1,k5)",
        "if(1/(t-t)>1,k1,k5)",
    ]:
        assert _jacobian._exprtk_to_sympy(text) is None, text


def test_a_zero_times_a_finite_name_is_a_written_zero(probe, monkeypatch):
    """A species or an observable holds a finite number wherever a run
    computes a law, and so does the clock: a 0 times one is 0 to the engine as
    to sympy, and a law that writes one keeps its derivatives, as on main (the
    discontinuity suite's clock_sawtooth_literal reads ``3.0*time()-0.0*Tobs``
    in a condition). Each zero shape read by each node again, ``a`` now named
    finite and only finite: where sympy reads a number other than the
    engine's, the check still names the law. A 0 over a finite name is 0/0
    where the name is 0, and 0 times one is a written 0 in a quotient's
    divisor or a power's base."""
    from bngsim import _jacobian
    from bngsim._expr_c import sympy_drops_a_nan

    for text in [
        "if(3.0*time()-0.0*Tobs>c,1,0)",
        "max(0*Tobs,k)",
        "if(0*(-Tobs)<1,k,2)",
    ]:
        assert sympy_drops_a_nan(text), text
        assert not sympy_drops_a_nan(text, {"Tobs"}), text
        assert _jacobian._exprtk_to_sympy(text, finite={"Tobs"}) is not None, text
    for text in [
        "if(0/Tobs<1,k,2)",
        "if(1/(1/(0*Tobs))<1,k,2)",
        "exp(-(0*Tobs)^(-1))",
        "if(0*Tobs*k<1,k,2)",
    ]:
        assert sympy_drops_a_nan(text, {"Tobs"}), text
    # A sum, a difference, a product or a negation of finite numbers is one,
    # and so is one to a whole power of 0 or more, but not a quotient, a root,
    # a call, a power below 0 or of no whole number, nor anything with a name
    # that may not be finite in it (the review's second round).
    for partner in ["(Tobs+Tobs)", "(Tobs-1)", "(-Tobs*2)", "Tobs^2", "pow(Tobs,3)", "(2*Tobs)^2"]:
        text = f"if(0*{partner}<1,k,2)"
        assert sympy_drops_a_nan(text), text
        assert not sympy_drops_a_nan(text, {"Tobs"}), text
        assert not sympy_drops_a_nan(f"if({partner}*0<1,k,2)", {"Tobs"}), text
    for partner in [
        "(Tobs/Tobs)",
        "Tobs^-1",
        "Tobs^0.5",
        "Tobs^k",
        "exp(Tobs)",
        "sqrt(Tobs)",
        "(Tobs+k)",
        "(Tobs+1e999)",
    ]:
        text = f"if(0*{partner}<1,k,2)"
        assert sympy_drops_a_nan(text, {"Tobs"}), text
    # The clock is finite in every law. And 0^b sympy keeps as written, as the
    # engine computes it (#541 differentiates it).
    for text in ["if(0*time()<1,k,2)", "0^b*a", "(0*a)^b", "max(0^b,a)"]:
        assert not sympy_drops_a_nan(text), text

    monkeypatch.setattr(_jacobian, "sympy_drops_a_nan", lambda text, finite=(): False)
    differs, missed, freed = [], [], []
    for reader in _READERS:
        for shape in _ZERO_SHAPES:
            text = reader.format(shape)
            expr = _jacobian._exprtk_to_sympy(text, closed_forms=True)
            if expr is None:
                continue
            if sympy_drops_a_nan(text) and not sympy_drops_a_nan(text, {"a"}):
                freed.append(text)
            for a in (0.0, -0.0, 1.5, -1.5):
                got = _sympy_value(expr, a)
                engine = _engine_at(probe, text, a)
                # A number only: sympy keeps sgn(0) a call it does not work out.
                if math.isfinite(engine) and got is not None and got != engine:
                    differs.append(text)
                    if not sympy_drops_a_nan(text, {"a"}):
                        missed.append((text, a))
                    break
    assert not missed
    # Not vacuous: sympy reads 8 of them otherwise (sympy 1.14), 0/a and a/0 at
    # a = 0; and the finite name takes 55 laws off the check's list, each
    # of which sympy reads as the engine does.
    assert len(differs) >= 8, (len(differs), differs)
    assert len(freed) >= 50, (len(freed), freed)
