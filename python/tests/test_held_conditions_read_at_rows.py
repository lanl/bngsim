"""A condition that only outputs read is read at the output rows (issue #2551).

A plain run searched every step for where such a condition turns, which took longer than the steps
of a small model. Nothing the run integrates reads it, and a row reads it by the condition itself
at the row's state (contract D17), so the run watches for none of its crossings.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path

import bngsim
import numpy as np
import pytest

RUN = {"rtol": 1e-9, "atol": 1e-11}


def _net(
    tmp_path: Path, functions: list[str], *, rate: str = "k", name: str = "m.net"
) -> bngsim.Model:
    """X falls from 1 as exp(-t), and Y takes what it loses."""
    sections = {
        "parameters": ["k 1.0", "th 0.5"],
        "functions": functions,
        "species": ["X() 1.0", "Y() 0"],
        "reactions": [f"1 2 {rate}"],
        "groups": ["Xo 1", "Yo 2"],
    }
    text = ""
    for section, rows in sections.items():
        text += f"begin {section}\n"
        text += "".join(f"    {i} {row}\n" for i, row in enumerate(rows, 1))
        text += f"end {section}\n"
    path = tmp_path / name
    path.write_text(text)
    return bngsim.Model.from_net(str(path))


def _antimony(text: str) -> bngsim.Model:
    pytest.importorskip("antimony")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bngsim.Model.from_antimony_string(f"model m\n{text}\nend")


def _run(model, switches="held", *, t_end=3.0, n_points=61, **kw):
    sim = bngsim.Simulator(model, method="ode", switches=switches, **kw)
    return sim.run(t_span=(0.0, t_end), n_points=n_points, **RUN)


def _column(result, name: str) -> np.ndarray:
    names = [str(n).removesuffix("()") for n in result.expression_names]
    return np.asarray(result.expressions)[:, names.index(name)]


def _plan(model, columns=()):
    engine = bngsim.Simulator(model, method="ode", switches="held")._held
    return engine.plan(0.0, 3.0, model._core.get_state(), columns=list(columns))


# ── What a row reads ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("law", "value"),
    [
        ("if(Xo>th,1,0)", lambda x, t: x > 0.5),
        ("if(Xo<=th,Yo/Xo,Xo/th)", lambda x, t: (1 - x) / x if x <= 0.5 else x / 0.5),
        ("max(Xo,Yo)", lambda x, t: max(x, 1 - x)),
        ("abs(Xo-th)", lambda x, t: abs(x - 0.5)),
        ("floor(7.3*Xo)", lambda x, t: math.floor(7.3 * x)),
        ("if(if(Xo>th,1,0)>0.5,Xo,-Xo)", lambda x, t: x if x > 0.5 else -x),
        ("if((Xo<0.8)&&(Xo>0.2),1,0)", lambda x, t: 0.2 < x < 0.8),
        ("if(time()>=1,if(Xo>0.2,2,1),0)", lambda x, t: (1 + (x > 0.2)) if t >= 1 else 0),
    ],
)
def test_a_row_reads_the_condition_at_its_state(tmp_path, law, value):
    result = _run(_net(tmp_path, [f"f() {law}"]))
    x = np.asarray(result.species)[:, 0]
    expected = [float(value(xi, ti)) for xi, ti in zip(x, np.asarray(result.time), strict=True)]
    np.testing.assert_allclose(_column(result, "f"), expected, rtol=1e-12, atol=1e-12)


def test_a_condition_on_another_function_reads_that_one_first(tmp_path):
    """``g`` turns on ``f``, which is listed after it and turns itself."""
    model = _net(tmp_path, ["f() if(Xo>th,2,1)", "g() if(f()>1.5,Xo,-Xo)", "h() max(g(),f()-2)"])
    result = _run(model)
    x = np.asarray(result.species)[:, 0]
    f, g, h = (_column(result, name) for name in "fgh")
    np.testing.assert_array_equal(f, np.where(x > 0.5, 2.0, 1.0))
    np.testing.assert_array_equal(g, np.where(x > 0.5, x, -x))
    np.testing.assert_array_equal(h, np.maximum(g, f - 2))


def test_windows_between_the_looks_at_a_step_are_not_missed(tmp_path):
    """``sin(200*X) > 0.9`` is true in 32 short windows, some far shorter than a step."""
    result = _run(_net(tmp_path, ["f() if(sin(200*Xo)>0.9,1,0)"]), n_points=2001)
    x = np.asarray(result.species)[:, 0]
    expected = np.where(np.sin(200 * x) > 0.9, 1.0, 0.0)
    assert np.count_nonzero(np.diff(expected)) > 20
    np.testing.assert_array_equal(_column(result, "f"), expected)


def test_an_assigned_species_is_read_at_the_rows():
    model = _antimony("species S, A; S = 1; S' = -S; A := piecewise(1, S > 0.5, 0)")
    result = _run(model)
    names = list(result.species_names)
    s, a = (np.asarray(result.species)[:, names.index(n)] for n in "SA")
    np.testing.assert_array_equal(a, np.where(s > 0.5, 1.0, 0.0))


def test_a_rate_of_change_is_read_at_the_rows():
    model = _antimony("species S, A; S = 1; S' = -S; A := piecewise(1, rateOf(S) < -0.5, 0)")
    result = _run(model)
    names = list(result.species_names)
    s, a = (np.asarray(result.species)[:, names.index(n)] for n in "SA")
    np.testing.assert_array_equal(a, np.where(s > 0.5, 1.0, 0.0))


@pytest.mark.parametrize("codegen", [False, True])
def test_compiled_outputs_read_what_the_row_set(tmp_path, codegen):
    """The compiled outputs take their parameters from a copy, the slots among them."""
    result = _run(_net(tmp_path, ["f() if(Xo>th,Xo,7)"]), codegen=codegen)
    x = np.asarray(result.species)[:, 0]
    np.testing.assert_array_equal(_column(result, "f"), np.where(x > 0.5, x, 7.0))


# ── What the run does ───────────────────────────────────────────────────────


@pytest.mark.parametrize("law", ["if(Xo>th,1,0)", "if(sin(200*Xo)>0,1,0)"])
def test_the_run_is_the_one_without_the_condition(tmp_path, law):
    """To the bit, and in as many steps, however often the condition turns in one."""
    with_it = _run(_net(tmp_path, [f"f() {law}"]))
    without = _run(_net(tmp_path, ["f() Xo"], name="without.net"))
    np.testing.assert_array_equal(np.asarray(with_it.species), np.asarray(without.species))
    for count in ("n_steps", "n_rhs_evals"):
        assert with_it.solver_stats[count] == without.solver_stats[count]


def test_a_repeated_run_starts_from_its_own_state(tmp_path):
    """The slots a run left, on the side X ended on, are not what the next one starts with."""
    model = _net(tmp_path, ["f() if(Xo>th,1,0)"])
    sim = bngsim.Simulator(model, method="ode", switches="held")
    first = _column(sim.run(t_span=(0.0, 3.0), n_points=61, **RUN), "f")
    model.reset()
    again = _column(sim.run(t_span=(0.0, 3.0), n_points=61, **RUN), "f")
    assert (first[0], first[-1]) == (1.0, 0.0)
    np.testing.assert_array_equal(first, again)


# ── Which conditions are left to the rows ───────────────────────────────────


def test_only_what_no_rate_reads_is_left_to_the_rows(tmp_path):
    """The rate bends at 0.3, with no jump to slide along."""
    plan = _plan(_net(tmp_path, ["r() max(Xo,0.3)", "f() if(Xo>th,1,0)"], rate="r"))
    assert len(plan.roots) == 1 and len(plan.at_rows) == 1
    assert {slot.slot for slot in plan.roots[0].slots}.isdisjoint({plan.at_rows[0].slot})


def test_a_sum_of_amounts_that_dies_out_is_watched():
    """Contract D8: a run does not read it as written, which divides one rounding error by
    another once both are gone. One amount alone is read at the rows."""
    decay = "species S, I; S = 5; I = 1; S -> ; S; I -> ; I; "
    of_the_sum = _plan(_antimony(decay + "f := piecewise(S/(S+I), S+I > 0, 0)"))
    of_one = _plan(_antimony(decay + "f := piecewise(I/S, S > 0, 0)"))
    assert len(of_the_sum.roots) == 1 and not of_the_sum.at_rows
    assert not of_one.roots and len(of_one.at_rows) == 1


def test_a_condition_left_to_the_rows_is_not_named_for_a_rate_that_fails(tmp_path):
    """Between two rows its slot is the last row's. ``ln(X - th)`` past th is then no reason that
    a rate is not finite (``HeldPlan.refusals``)."""
    model = _net(tmp_path, ["f() if(Xo>th,ln(Xo-th),0)"])
    assert _plan(model, columns=["k"]).refusals
    assert _plan(model).at_rows and not _plan(model).refusals


def test_a_surface_a_rate_reads_too_is_watched(tmp_path):
    plan = _plan(_net(tmp_path, ["r() if(Xo>th,1,2)", "f() if(Xo<=th,1,0)"], rate="r"))
    assert len(plan.roots) == 1 and not plan.at_rows


#: X rises at 2 below 1 and falls at 1 above it, so from t = 0.5 on it slides, a third of the
#: time below.
SLIDE = "species X, Y; X = 0; Y = 0; J0: -> X; piecewise(2, X < 1, -1); J1: -> Y; 1\n"


@pytest.mark.parametrize(
    "outputs",
    [
        "out := piecewise(1, 2*X < 2, 0)",
        "on := piecewise(1, X < 1, 0); out := piecewise(1, on > 0.5, 0);"
        " other := piecewise(1, Y > 3, 0)",
    ],
    ids=["the threshold written another way", "through another function"],
)
def test_an_output_on_a_slide_reads_its_share(outputs):
    """Contract G8. At a state within rounding of the surface the condition gives 0 or 1."""
    result = _run(_antimony(SLIDE + outputs), t_end=4.0)
    on_it = np.asarray(result.time) > 0.5
    np.testing.assert_allclose(_column(result, "out")[on_it], 1 / 3, rtol=1e-9)


def test_a_run_with_columns_watches_them_all(tmp_path):
    plan = _plan(_net(tmp_path, ["f() if(Xo>th,1,0)"]), columns=["k"])
    assert len(plan.roots) == 1 and not plan.at_rows


def test_a_model_with_an_event_watches_them_all():
    plan = _plan(
        _antimony("S = 1; S' = -S; A := piecewise(1, S > 0.5, 0); z = 0; at S < 0.3: z = 1")
    )
    assert plan.roots and not plan.at_rows
