"""A long table on the time is a constant to a derivation on the held engine.

The held copy of a model writes a table as text. SymPy read the whole of it for the
Jacobian and the sensitivity right-hand side, to find that no species and no parameter
moves it, and that was most of the set-up of a Simulator. ``_jacobian.TimeTables`` leaves
the table as a name. The oracle here is the same derivation with the table as text: a
table is short enough for both, and the length that parts them is moved.
"""

from __future__ import annotations

import bngsim
import numpy as np
import pytest
from bngsim import _codegen, _jacobian
from bngsim._held import held_model

pytest.importorskip("sympy")

_NET = """begin parameters
    1 k 1.5
    2 kr 0.5
    3 on 2.25
end parameters
begin functions
    1 t() tfun({xs},{ys},{index})
    2 r() {law}
end functions
begin species
    1 A() 1
    2 B() 0
end species
begin reactions
    1 {source} 2 {rate}
    2 2 1 kr
end reactions
begin groups
    1 Atot 1
    2 Btot 2
end groups
"""

LAWS = {
    "the table alone": "t",
    "times a parameter": "k*t",
    "with the state": "k*t*Atot^2/(kr+Atot)",
    "through a condition": "if(Atot>0.6,k*t,kr*t^2)",
    # Singular at `on`, which a column shifts the clock for: the table moves with it.
    "with an onset": "if(time()>on,k*(time()-on)^0.5*t,0)",
}


def _model(tmp_path, n: int, law: str = "k*t", *, index="time", scale=1.0, source=1):
    xs = [10.0 * i / (n - 1) for i in range(n)]
    # Each point a break, and one value whose text has an exponent.
    ys = [scale * (1.5 + np.sin(2.0 * x) + 0.01 * (i % 2)) for i, x in enumerate(xs)]
    ys[1] = 2e-05
    path = tmp_path / "m.net"
    rate = "t" if law == "t" else "r"
    path.write_text(
        _NET.format(
            xs=xs, ys=[float(y) for y in ys], index=index, law=law, rate=rate, source=source
        )
    )
    return bngsim.Model.from_net(str(path))


def _tables(model) -> _jacobian.TimeTables:
    return _jacobian.TimeTables(model._core.functional_jacobian_context()["function_map"])


@pytest.mark.parametrize("codegen", [True, False], ids=["compiled", "interpreted"])
@pytest.mark.parametrize("law", LAWS.values(), ids=list(LAWS))
def test_a_table_as_a_name_gives_what_its_text_gives(tmp_path, monkeypatch, law, codegen):
    if codegen and not _compiler():
        pytest.skip("no C compiler available")
    kw = {"sensitivity_params": ["k", "kr", "on"]} if codegen else {"codegen": False}
    got = []
    for pieces in (10**9, 10):
        # Which of the two derived the code is not in its key.
        cache = tmp_path / f"cache{pieces}"
        cache.mkdir()
        monkeypatch.setattr(_codegen, "CACHE_DIR", cache)
        monkeypatch.setattr(_jacobian, "_LONG_TABLE_PIECES", pieces)
        model = _model(tmp_path, 40, law)
        assert set(_tables(held_model(model).model).names) == ({"t"} if pieces == 10 else set())
        sim = bngsim.Simulator(model, method="ode", **kw)
        assert sim._held.model.analytical_jacobian_status == "complete"
        if codegen:
            assert sim.has_analytic_sens_rhs, sim.sens_rhs_decline_reason
        got.append(sim.run(t_span=(0.0, 9.0), n_points=19, rtol=1e-10, atol=1e-12))
    text, name = got
    np.testing.assert_allclose(name.species, text.species, rtol=1e-9, atol=1e-11)
    if codegen:
        np.testing.assert_allclose(name.sensitivities, text.sensitivities, rtol=1e-8, atol=1e-9)


ODD = {
    # (the functions, the reactions): what the laws above do not have.
    "a law of each species": ("1 t() {t}\n2 r() k*t*Atot^2/(1+Btot)+kr*t", "1 0 2 r\n2 2 1 kr"),
    "named by a keyword": ("1 lambda() {t}\n2 r() k*lambda*Atot", "1 1 2 r\n2 2 1 kr"),
    "read through a function": (
        "1 t() {t}\n2 q() 1+t()\n3 r() k*q()*Atot",
        "1 1 2 r\n2 2 1 kr",
    ),
    "two of one text": ("1 t() {t}\n2 t_2() {t}\n3 r() k*t_2*Atot+t", "1 1 2 r\n2 2 1 t_2"),
    "in the base of a power": ("1 t() {t}\n2 r() (k*t)^0.5*Atot", "1 1 2 r\n2 2 1 kr"),
}


@pytest.mark.parametrize("functions, reactions", ODD.values(), ids=list(ODD))
def test_a_table_is_read_by_name_wherever_it_stands(tmp_path, monkeypatch, functions, reactions):
    """As above, for the places and the names a table can have."""
    if not _compiler():
        pytest.skip("no C compiler available")
    xs = [10.0 * i / 39 for i in range(40)]
    ys = [float(1.5 + np.sin(2.0 * x) + 0.01 * (i % 2)) for i, x in enumerate(xs)]
    net = _NET.replace("    1 t() tfun({xs},{ys},{index})\n    2 r() {law}", "{functions}")
    net = net.replace("    1 {source} 2 {rate}\n    2 2 1 kr", "{reactions}")
    path = tmp_path / "m.net"
    path.write_text(
        net.format(functions=functions.format(t=f"tfun({xs},{ys},time)"), reactions=reactions)
    )
    model, run = bngsim.Model.from_net(str(path)), dict(t_span=(0.0, 5.0), n_points=6)
    got = []
    for pieces in (10**9, 10):
        cache = tmp_path / f"cache{pieces}"
        cache.mkdir()
        monkeypatch.setattr(_codegen, "CACHE_DIR", cache)
        monkeypatch.setattr(_jacobian, "_LONG_TABLE_PIECES", pieces)
        sim = bngsim.Simulator(model.clone(), method="ode", sensitivity_params=["k", "kr"])
        assert len(_tables(sim._held.model).names) == (
            functions.count("{t}") if pieces == 10 else 0
        )
        assert sim._held.model.analytical_jacobian_status == "complete"
        assert sim.has_analytic_sens_rhs, sim.sens_rhs_decline_reason
        got.append(sim.run(**run, rtol=1e-10, atol=1e-12))
    np.testing.assert_allclose(got[1].species, got[0].species, rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(got[1].sensitivities, got[0].sensitivities, rtol=1e-8, atol=1e-9)


def test_an_onset_is_still_shifted_beside_a_long_table(tmp_path):
    """The slope by the onset of ``sqrt(time - on)`` is infinite at the onset. A column in
    shifted time has no such term, and working it out takes the table's own text. Without
    it the column is off by 2% after the onset, and by 4e-6 here. Oracle: a central
    difference of runs."""
    h = 1e-4
    run = dict(t_span=(0.0, 6.0), n_points=7, rtol=1e-10, atol=1e-12)
    model = _model(tmp_path, 60, LAWS["with an onset"])
    ends = []
    for on in (2.25 + h, 2.25 - h):
        moved = model.clone()
        moved.set_param("on", on)
        ends.append(np.asarray(bngsim.Simulator(moved, method="ode").run(**run).species)[-1])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_jacobian, "_LONG_TABLE_PIECES", 10)
        patch.setattr(_codegen, "CACHE_DIR", tmp_path)
        sim = bngsim.Simulator(model, method="ode", sensitivity_params=["on"])
        columns = np.asarray(sim.run(**run).sensitivities)[-1, :, 0]
    np.testing.assert_allclose(columns, (ends[0] - ends[1]) / (2 * h), rtol=5e-7)


@pytest.mark.parametrize("index", ["Atot", "k"])
def test_a_table_on_anything_else_is_left_as_text(tmp_path, index):
    model = held_model(_model(tmp_path, 150, index=index)).model
    tables = _tables(model)
    context = model._core.functional_jacobian_context()["function_map"]
    assert tables.names == {} and tables.func_map == dict(context)


def test_a_model_that_is_no_held_copy_has_none(tmp_path):
    assert _tables(_model(tmp_path, 150)).names == {}


@pytest.mark.parametrize("source, order", [(1, 3), (0, 2)], ids=["of a species", "of none"])
def test_the_interpreted_jacobian_reads_the_table_at_its_own_time(tmp_path, source, order):
    """Its terms are evaluated before the model's functions, whose values are those of the
    last state. A reaction with a reactant has the functions evaluated once more for it."""
    model = held_model(_model(tmp_path, 150, "k*t*Atot^2", source=source)).model
    assert model.prepare_analytical_jacobian()
    core, y = model._core, [0.7, 0.2]
    for piece in (3.0, 80.0, 141.0):
        core._set_branch_values([piece])
        for t in (0.21, 9.4):
            core._eval_rhs(1.0, [2.0, 1.0])
            jac = np.array(core.fill_dense_analytical_jacobian(t, y))
            rate = core._eval_rhs(t, y)[1] + 0.5 * y[1]
            np.testing.assert_allclose(jac[1], [order * rate / y[0], -0.5], rtol=1e-12)


def test_the_terms_kept_for_one_table_are_not_another_tables(tmp_path, monkeypatch):
    """The laws of the two models are the same, over two tables of the same points."""
    kept = tmp_path / "terms"
    kept.mkdir()
    monkeypatch.setenv("BNGSIM_JAC_TERMS_CACHE", "1")
    monkeypatch.setattr(_jacobian, "_TERMS_CACHE_DIR", kept)
    for scale in (1.0, 3.0, 1.0):
        model = held_model(_model(tmp_path, 150, "k*t*Atot^2", scale=scale)).model
        assert model.prepare_analytical_jacobian(), model.analytical_jacobian_status
    assert len(list(kept.iterdir())) == 2


@pytest.mark.parametrize("n, kept", [(110, True), (1000, False)], ids=["short", "long"])
def test_only_terms_too_long_to_derive_as_text_count_to_the_limit(tmp_path, monkeypatch, n, kept):
    """The interpreter compiles the table once for each term that reads it. A network whose
    terms are each short keeps its Jacobian however many there are, as with the table as
    text."""
    monkeypatch.setattr(_jacobian, "_WRITTEN_TABLES_LIMIT", 1000)
    model = held_model(_model(tmp_path, n, "k*t*Atot")).model
    assert _tables(model).names
    assert model.prepare_analytical_jacobian() == kept, model.analytical_jacobian_status
    if not kept:
        assert model.analytical_jacobian_decline["kind"] == "written_out"
        assert "with their tables written out" in model.analytical_jacobian_decline["reason"]


def _compiler() -> bool:
    try:
        _codegen._find_c_compiler()
    except Exception:
        return False
    return True
