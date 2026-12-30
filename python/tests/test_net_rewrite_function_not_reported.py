"""A legacy .net Sat/Hill law's rewrite function is not a reported expression
(issue #2239).

The .net loader rewrites ``Sat``/``Hill`` into a Functional reaction whose rate
function it names ``__bngsim_net_rewrite_<law>_<reaction>``. The model keeps the
function, since the rate law reads it, but the .net never declares it and
run_network never writes it: like the rewrite's scaffolding observables (issue
#61), it is left out of a result's expression names, values, sensitivity rows
and ``.gdat`` function columns. For Hill it carried the zero guard's ``if()``, so
its expression-sensitivity row was NaN everywhere on a time course. A steady
state answered that row by dual numbers and counted it among its returned rows,
so ``sens_output_source`` read "codegen+automatic-differentiation" where the
compiled chain rule had answered every declared function.

Oracles, named at each test: the functions the .net declares (the reported
names), the closed form of the declared function from the run's own observables
(its values), the chain rule through the species sensitivities (its sensitivity
row), and the closed-form steady state of the drained Hill network (its
steady-state rows).
"""

from __future__ import annotations

import contextlib
import io
import shutil

import bngsim
import numpy as np
import pytest

pytestmark = pytest.mark.filterwarnings("ignore:Legacy/deprecated BioNetGen .net rate law token")

_CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
# Expression sensitivities come from the compiled chain rule.
needs_cc = pytest.mark.skipif(_CC is None, reason="no C compiler on PATH for the codegen leg")

# S fed at kin, turned into P by the legacy law, P drained at kdeg. With
# Vmax = 2, Kh = 2, h = 3 and kin = 1 the Hill law's steady state is
# S^3 = Kh^3*kin/(Vmax - kin) = 8, so S = 2, and with kdeg = 0.25,
# P = kin/kdeg = 4: the two differ, so a value read from the wrong column
# cannot pass for the right one.
NET = """begin parameters
    1 Vmax 2
    2 Kh 2
    3 h 3
    4 kin 1
    5 kdeg 0.25
end parameters
begin species
    1 S() 5
    2 P() 0
end species
begin reactions
    1 1 2 {law}
    2 0 1 kin
    3 2 0 kdeg
end reactions
begin groups
    1 Stot 1
    2 Ptot 2
end groups
begin functions
    1 ratio() Ptot/(Stot+Ptot)
end functions
"""

LAWS = {"Hill": "Hill Vmax Kh h", "Sat": "Sat Vmax Kh"}
INTERNAL = {"Hill": "__bngsim_net_rewrite_Hill_1", "Sat": "__bngsim_net_rewrite_Sat_1"}
PARAMS = ["Vmax", "Kh", "kin", "kdeg"]


def _model(tmp_path, law):
    path = tmp_path / f"{law}.net"
    path.write_text(NET.format(law=LAWS[law]), encoding="utf-8")
    return bngsim.Model.from_net(str(path))


def _run(model, **kw):
    with contextlib.redirect_stderr(io.StringIO()):
        sim = bngsim.Simulator(model, "ode", **kw)
        return sim.run(t_span=(0.0, 4.0), n_points=9, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("law", ["Hill", "Sat"])
def test_the_model_keeps_the_function_and_the_result_reports_only_declared_ones(tmp_path, law):
    """Oracle: the .net declares one function, ratio. The loader still makes the
    rewrite function, which the rate law reads, so the model and the result's
    raw names keep it; every reported list is the declared one."""
    model = _model(tmp_path, law)
    assert INTERNAL[law] in model.function_names
    result = _run(model)
    assert result.expression_names == ["ratio"]
    assert result.n_expressions == 1
    assert result.gdat_expression_names == ["ratio"]
    assert np.asarray(result.expressions).shape == (9, 1)
    assert INTERNAL[law] in result.raw_expression_names


@pytest.mark.parametrize("law", ["Hill", "Sat"])
def test_the_xarray_expression_axis_is_the_declared_function(tmp_path, law):
    """Oracle: the .net's one declared function, ratio."""
    pytest.importorskip("xarray")
    result = _run(_model(tmp_path, law))
    assert list(result.to_xarray().coords["expression"].values) == ["ratio"]


@pytest.mark.parametrize("law", ["Hill", "Sat"])
def test_the_reported_column_is_the_declared_function(tmp_path, law):
    """Oracle: ratio = Ptot/(Stot + Ptot) from the run's own observables. The
    rewrite function comes after ratio in the raw columns, so dropping it must
    not move ratio's column; this checks the values, not only the names.
    Tolerance: both sides are the same doubles through one division, 1e-14."""
    result = _run(_model(tmp_path, law))
    obs = np.asarray(result.observables)
    want = obs[:, 1] / (obs[:, 0] + obs[:, 1])
    np.testing.assert_allclose(np.asarray(result.expressions)[:, 0], want, rtol=1e-14, atol=0)


@needs_cc
@pytest.mark.parametrize("law", ["Hill", "Sat"])
def test_the_sensitivity_rows_are_the_declared_function_and_finite(tmp_path, law):
    """Oracle: the chain rule through the species sensitivities,
    d ratio/dp = (dP*(S + P) - P*(dS + dP))/(S + P)^2. The expression row comes
    from the compiled output chain rule, the species columns from CVODES, so the
    two are independent reads of one solve. On main, Hill's rewrite function had
    a second, all-NaN row. Tolerance: the two differ by rounding in the chain
    rule only; 1e-9 relative, 1e-12 absolute where the derivative crosses 0."""
    result = _run(_model(tmp_path, law), sensitivity_params=PARAMS)
    rows = np.asarray(result.sensitivities_expressions)
    assert rows.shape == (9, 1, len(PARAMS))
    assert np.isfinite(rows).all()
    y = np.asarray(result.species)
    s, p = y[:, 0][:, None], y[:, 1][:, None]
    ys = np.asarray(result.sensitivities)  # (time, species, parameter)
    ds, dp = ys[:, 0, :], ys[:, 1, :]
    want = (dp * (s + p) - p * (ds + dp)) / (s + p) ** 2
    np.testing.assert_allclose(rows[:, 0, :], want, rtol=1e-9, atol=1e-12)


@needs_cc
def test_the_hill_function_has_no_output_sensitivity_to_ask_for(tmp_path):
    """Oracle: the reported names. The rewrite function is no output, so a
    selector naming it is refused as an unknown name, not with the if() reason
    of a function the .net never declared."""
    result = _run(_model(tmp_path, "Hill"), sensitivity_params=PARAMS)
    np.asarray(result.output_sensitivities("ratio"))  # the declared one is served
    with pytest.raises(Exception) as info:
        result.output_sensitivities(INTERNAL["Hill"])
    assert "if() conditional" not in str(info.value)


@pytest.mark.parametrize("law", ["Hill", "Sat"])
@pytest.mark.parametrize("rate_laws", [False, True])
def test_the_gdat_function_columns_are_the_declared_ones(tmp_path, law, rate_laws):
    """Oracle: run_network writes the .net's own functions only. The rewrite
    function is no .gdat column, with print_rate_laws or without (it is not a
    BNG2.pl _rateLawN). The column written is ratio's values (to 12 digits, the
    file's precision)."""
    result = _run(_model(tmp_path, law))
    path = tmp_path / "out.gdat"
    result.to_gdat(path, print_functions=True, print_rate_laws=rate_laws)
    lines = path.read_text().splitlines()
    assert lines[0].split() == ["#", "time", "Stot", "Ptot", "ratio"]
    written = np.loadtxt(lines[1:])
    np.testing.assert_allclose(written[:, 3], np.asarray(result.expressions)[:, 0], rtol=1e-11)


def test_a_result_holding_the_function_writes_only_the_declared_columns(tmp_path):
    """A result built from arrays that still hold the rewrite function (as one
    saved before this fix does) reports and writes the declared function only.
    Oracle: the declared names, and ratio's own column, by value."""
    t = np.array([0.0, 1.0])
    obs = np.array([[5.0, 0.0], [4.0, 1.0]])
    expr = np.array([[0.0, 0.2], [0.2, 0.3]])  # ratio, then the rewrite function
    result = bngsim.Result(
        _time=t,
        _species=obs.copy(),
        _observables=obs,
        _expressions=expr,
        _species_names=["S()", "P()"],
        _observable_names=["Stot", "Ptot"],
        _expression_names=["ratio", INTERNAL["Hill"]],
    )
    assert result.gdat_expression_names == ["ratio"]
    path = tmp_path / "loaded.gdat"
    result.to_gdat(path, print_functions=True)
    lines = path.read_text().splitlines()
    assert lines[0].split() == ["#", "time", "Stot", "Ptot", "ratio"]
    np.testing.assert_array_equal(np.loadtxt(lines[1:])[:, 3], expr[:, 0])


@needs_cc
def test_a_steady_state_reports_the_declared_function_answered(tmp_path):
    """Oracle: the closed-form steady state. With S^3 = Kh^3*kin/(Vmax - kin) and
    P = kin/kdeg, ratio = P/(S + P), and its derivatives in kin and kdeg follow
    from dS/dkin = S*Vmax/(3*kin*(Vmax - kin)), dP/dkin = 1/kdeg and
    dP/dkdeg = -kin/kdeg^2. The rewrite function is no row, so the source names
    the compiled chain rule alone, which answered ratio (on main the rewrite
    function's row, answered by dual numbers, made it
    "codegen+automatic-differentiation"). Tolerance: a Newton solve and a
    linear solve at 1e-10 scale; 1e-8 relative."""
    model = _model(tmp_path, "Hill")
    with contextlib.redirect_stderr(io.StringIO()):
        found = bngsim.Simulator(model, "ode").steady_state(sensitivity_params=["kin", "kdeg"])
    assert found.converged
    vmax, kh, kin, kdeg = 2.0, 2.0, 1.0, 0.25
    s = kh * (kin / (vmax - kin)) ** (1.0 / 3.0)
    p = kin / kdeg
    np.testing.assert_allclose(found.concentrations, [s, p], rtol=1e-8)
    assert list(found.expression_names) == ["ratio"]
    assert found.sens_output_source == "codegen"
    ds = np.array([s * vmax / (3.0 * kin * (vmax - kin)), 0.0])
    dp = np.array([1.0 / kdeg, -kin / kdeg**2])
    want = (dp * (s + p) - p * (ds + dp)) / (s + p) ** 2
    rows = np.asarray(found.sensitivities_expressions)
    assert rows.shape == (1, 2)
    np.testing.assert_allclose(rows[0], want, rtol=1e-8)


# S* = 2 under both laws: Hill reads 2*S^3/(8 + S^3) = kin = 1 and Sat reads
# 2*S/(2 + S) = 1. dS*/dkin by implicit differentiation of rate(S*) = kin.
DS_DKIN = {
    "Hill": lambda s, vmax, kin: s * vmax / (3.0 * kin * (vmax - kin)),
    "Sat": lambda s, vmax, kin: 2.0 * vmax / (vmax - kin) ** 2,
}


@needs_cc
@pytest.mark.parametrize("law", ["Hill", "Sat"])
def test_a_steady_state_reports_the_declared_observables(tmp_path, law):
    """Oracle: the closed-form steady state S* = 2, P* = kin/kdeg = 4, with
    Stot = S and Ptot = P. The rewrite's scaffolding observable is no reported
    observable here either (issue #61 left it out of a run's Result only), on a
    plain solve and on a sensitivity one, and the values and rows that remain
    are Stot's and Ptot's own. Tolerance: a Newton solve and a linear solve at
    1e-10 scale; 1e-8 relative, 1e-12 absolute for the exact zero dS/dkdeg."""
    model = _model(tmp_path, law)
    vmax, kin, kdeg = 2.0, 1.0, 0.25
    s, p = 2.0, kin / kdeg
    with contextlib.redirect_stderr(io.StringIO()):
        plain = bngsim.Simulator(model, "ode").steady_state()
        found = bngsim.Simulator(model, "ode").steady_state(sensitivity_params=["kin", "kdeg"])
    for solve in (plain, found):
        assert solve.converged
        assert list(solve.observable_names) == ["Stot", "Ptot"]
        np.testing.assert_allclose(solve._observable_values, [s, p], rtol=1e-8)
    want = np.array([[DS_DKIN[law](s, vmax, kin), 0.0], [1.0 / kdeg, -kin / kdeg**2]])
    rows = np.asarray(found.sensitivities_observables)
    assert rows.shape == (2, 2)
    np.testing.assert_allclose(rows, want, rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("law", ["Hill", "Sat"])
def test_protocol_runs_report_the_declared_names(tmp_path, law):
    """A run of no time builds its one row from the model's own lists, not a
    run's Result; a parameter scan's runs are Results. Oracle: the .net's
    declared observables and function, and the initial amounts S = 5, P = 0,
    so the row reads Stot = 5, Ptot = 0 and ratio = 0/(5 + 0) = 0 exactly."""
    from bngsim.convert import parse_bngl_protocol

    model = _model(tmp_path, law)
    spec = parse_bngl_protocol(
        "begin model\nend model\n"
        "generate_network({overwrite=>1})\n"
        'simulate({method=>"ode",t_start=>0,t_end=>0})\n'
        'parameter_scan({method=>"ode",parameter=>"kin",par_scan_vals=>[1,1.5],'
        "t_end=>1,n_steps=>2,print_functions=>1})\n"
    )
    with (
        contextlib.redirect_stderr(io.StringIO()),
        pytest.warns(bngsim.ConversionWarning, match="writes the one row at t_start"),
    ):
        out = bngsim.run_protocol(model, spec)
    one_row = out[0].result
    assert one_row.observable_names == ["Stot", "Ptot"]
    assert np.asarray(one_row.observables).tolist() == [[5.0, 0.0]]
    assert one_row.expression_names == ["ratio"]
    assert np.asarray(one_row.expressions).tolist() == [[0.0]]
    assert [r.expression_names for r in out[1].scan_results] == [["ratio"], ["ratio"]]
    assert [r.observable_names for r in out[1].scan_results] == [["Stot", "Ptot"]] * 2


@pytest.mark.parametrize("law", ["Hill", "Sat"])
def test_codegen_differentiates_the_declared_function_alone(tmp_path, law):
    """The expression-sensitivity analysis starts from the functions a result
    reports. The rewrite function (one per legacy reaction) is outside that set
    and nothing declared reads it, so sympy does not differentiate it, and a
    .net that declares no function has nothing to differentiate at all.
    Oracle: the .net's own functions block (one function, ratio), and none
    once that block is removed."""
    from bngsim import _codegen

    infos = {
        i["name"]: i for i in _codegen._analyze_output_sens(_model(tmp_path, law))["func_infos"]
    }
    assert infos["ratio"]["status"] == "ok"
    assert infos[INTERNAL[law]]["status"] == "skipped"
    bare = tmp_path / "bare"
    bare.mkdir()
    (bare / f"{law}.net").write_text(
        NET.format(law=LAWS[law]).replace(
            "begin functions\n    1 ratio() Ptot/(Stot+Ptot)\nend functions\n", ""
        ),
        encoding="utf-8",
    )
    analysis = _codegen._analyze_output_sens(bngsim.Model.from_net(str(bare / f"{law}.net")))
    assert analysis["decline"] == "model has no user-selectable global functions"


@pytest.mark.parametrize(
    ("name", "user"),
    [
        ("ratio", True),
        ("_rateLaw", True),  # no digits: not an auto rate law
        ("_bngsim_f", True),  # one underscore: not the reserved prefix
        ("__bngsim_", True),  # the bare prefix names nothing bngsim makes
        ("_rateLaw7", False),
        ("__bngsim_net_rewrite_Hill_1", False),
        ("__bngsim_net_rewrite_Sat_12", False),
    ],
)
def test_the_user_function_rule_is_one_rule(name, user):
    """The rule is written three times (function_columns.hpp, _result,
    _codegen); this table is the header's, written out, for the two Python
    copies. The C++ copy is the one the result tests above read. Oracle: the
    header's definitions (is_auto_rate_law: _rateLaw then one or more digits;
    is_internal_name: __bngsim_ then at least one more character)."""
    from bngsim import _codegen, _result

    assert _result._is_user_function(name) is user
    assert _codegen._is_user_function(name) is user
    assert _result._is_internal_name(name) is (name.startswith("__bngsim_") and not user)


@needs_cc
@pytest.mark.parametrize("law", ["Hill", "Sat"])
def test_a_steady_state_spends_nothing_on_the_rewrite_functions_row(tmp_path, monkeypatch, law):
    """The compiled chain rule answers ratio, the one row a result returns. The
    rewrite function is outside its closure, so it leaves that row at the NaN
    pre-fill, and the dual-number pass, which an unanswered internal row no
    longer starts on its own, does not run for it either. Oracle: the raw block, read at the
    core, where the rewrite function's row is the pre-fill, all NaN; on main
    the compiled chain rule (Sat) or the dual-number pass (Hill) filled it.

    The core's result is kept as steady_state() makes it. Its compiled code is
    for the model it solves, which may be a copy of the one given with more
    parameters; run on the model given, that code read past the end of the
    parameters, and a solve in ten came back unconverged."""
    solved = []
    with contextlib.redirect_stderr(io.StringIO()):
        sim = bngsim.Simulator(_model(tmp_path, law), "ode")
        solve = type(sim)._core_steady_state

        def kept(self, model, opts):
            solved.append(solve(self, model, opts))
            return solved[-1]

        monkeypatch.setattr(type(sim), "_core_steady_state", kept)
        sim.steady_state(method="integration", sensitivity_params=["kin", "kdeg"])
    (core,) = solved
    assert core.converged
    assert core.sens_output_source == "codegen"
    raw = list(core.raw_expression_names)
    assert raw == ["ratio", INTERNAL[law]]
    rows = np.asarray(core.raw_expression_sensitivity_data)
    assert np.isfinite(rows[0]).all()
    assert np.isnan(rows[1]).all()


@pytest.mark.parametrize("law", ["Hill", "Sat"])
def test_a_reaction_kernel_names_the_observables_it_returns(tmp_path, law):
    """ReactionKernel.observables() is a run's Result row, which leaves the
    rewrite's scaffolding observable out; its names and count are the same
    list. Oracle: the .net's declared groups, and the initial amounts S = 5,
    P = 0 before any step."""
    from bngsim.kernel import ReactionKernel

    kernel = ReactionKernel(_model(tmp_path, law))
    assert kernel.observable_names == ["Stot", "Ptot"]
    assert kernel.n_observables == 2
    assert kernel.observables().tolist() == [5.0, 0.0]
    with contextlib.redirect_stderr(io.StringIO()):
        kernel.advance(0.5)
    assert len(kernel.observables()) == kernel.n_observables


def test_a_protocol_row_keeps_a_function_a_run_keeps(tmp_path):
    """A declared function whose name starts with _rateLaw but is not
    _rateLaw<digits> is a user function to a run's Result (the C++ and Python
    rule alike); the one row of a run of no time reports it too. Oracle: the
    names a time course reports for the same model, and at t = 0 the
    values ratio = 0/(5 + 0) = 0 and Stot = 5, in that order."""
    from bngsim.convert import parse_bngl_protocol

    path = tmp_path / "named.net"
    path.write_text(
        NET.format(law=LAWS["Sat"]).replace(
            "    1 ratio() Ptot/(Stot+Ptot)\n",
            "    1 ratio() Ptot/(Stot+Ptot)\n    2 _rateLawTotal() Stot\n",
        ),
        encoding="utf-8",
    )
    model = bngsim.Model.from_net(str(path))
    assert _run(model).expression_names == ["ratio", "_rateLawTotal"]
    spec = parse_bngl_protocol(
        "begin model\nend model\n"
        "generate_network({overwrite=>1})\n"
        'simulate({method=>"ode",t_start=>0,t_end=>0})\n'
    )
    with (
        contextlib.redirect_stderr(io.StringIO()),
        pytest.warns(bngsim.ConversionWarning, match="writes the one row at t_start"),
    ):
        one_row = bngsim.run_protocol(bngsim.Model.from_net(str(path)), spec)[0].result
    assert one_row.expression_names == ["ratio", "_rateLawTotal"]
    assert np.asarray(one_row.expressions).tolist() == [[0.0, 5.0]]
