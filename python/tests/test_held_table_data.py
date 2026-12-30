"""A model's table functions on the held engine (issue #2489).

The held engine writes a table's data into the laws of its copy of the model, so the copy has no
table. A result's record then said that the model had none, and ``Result.rerun()`` refused every
model with a table; and a table given new data by ``Model.add_table_function`` after the Simulator
was made was read with its old data, with no error.
"""

from __future__ import annotations

from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim._exceptions import ModelError

NET = """begin parameters
    1 k 1
end parameters
begin functions
    1 g() tfun('g.tfun', time)
end functions
begin species
    1 A() 1
    2 B() 0
end species
begin reactions
    1 1 1,2 g
end reactions
begin groups
    1 Btot 2
end groups
"""
T = [0.0, 1.0, 2.0]
SPAN = {"t_span": (0.0, 2.0), "n_points": 5}


def _model(tmp_path: Path, values=(0.0, 1.0, 2.0)) -> bngsim.Model:
    rows = "\n".join(f"{t} {v}" for t, v in zip(T, values, strict=True))
    (tmp_path / "g.tfun").write_text(f"# time g\n{rows}\n")
    path = tmp_path / "g.net"
    path.write_text(NET)
    return bngsim.Model.from_net(str(path))


def _held(model, **kwargs) -> bngsim.Simulator:
    return bngsim.Simulator(model, switches="held", **kwargs)


def _b(result) -> float:
    return float(np.asarray(result.species)[-1, 1])


def test_a_run_is_made_again_from_its_record(tmp_path):
    held = _held(_model(tmp_path)).run(**SPAN)
    live = bngsim.Simulator(_model(tmp_path), switches="live").run(**SPAN)
    assert held.record["model"] == live.record["model"]
    assert held.record["model"]["tables_sha256"] is not None
    again = held.rerun()
    assert again.record["run"]["switches"] == "held"
    np.testing.assert_array_equal(again.species, held.species)
    _model(tmp_path, values=(0.0, 5.0, 9.0))  # the file has other data now
    with pytest.raises(ModelError) as e:
        held.rerun()
    assert e.value.details["reason"] == "table_data"


@pytest.mark.parametrize("columns", [None, ["k"]], ids=["plain", "columns"])
def test_new_data_is_read_by_a_simulator_made_before_it(columns, tmp_path):
    """B' is the table, so B at 2 is the area under its data: 2, and then 9.5."""
    model = _model(tmp_path)
    sim = _held(model, sensitivity_params=columns)
    sim.set_tolerances(rtol=1e-10, atol=1e-12)
    assert _b(sim.run(**SPAN)) == pytest.approx(2.0, rel=1e-8)
    model.reset()
    model.add_table_function("g", times=T, values=[0.0, 5.0, 9.0])
    run = sim.run(**SPAN)
    assert _b(run) == pytest.approx(9.5, rel=1e-8)  # and the tolerances set are kept
    assert run.record["model"]["edits"] == ["add_table_function"]
    # Data with more knots, and a jump: the run stops at each.
    model.reset()
    model.add_table_function(
        "g", times=[0.0, 0.5, 1.25, 1.5, 2.0], values=[4.0, 0.0, 3.0, 1.0, 0.0], method="step"
    )
    assert _b(sim.run(**SPAN)) == pytest.approx(4 * 0.5 + 3 * 0.25 + 1 * 0.5, rel=1e-8)


@pytest.mark.parametrize("n", [1, 3])
def test_new_data_is_read_by_a_batch_a_scan_and_a_restored_run(n, tmp_path):
    model = _model(tmp_path)
    sim = _held(model)
    tight = {"rtol": 1e-10, "atol": 1e-12}
    first = sim.run_batch(params=[{"k": 1.0}] * 3, num_processors=n, **SPAN, **tight)
    assert [_b(r) for r in first] == pytest.approx([2.0] * 3, rel=1e-8)
    sim.run(t_span=(0.0, 1.0), n_points=2, **tight)
    snapshot = sim.snapshot()
    model.add_table_function("g", times=T, values=[0.0, 5.0, 9.0])
    batch = sim.run_batch(params=[{"k": 1.0}] * 3, num_processors=n, **SPAN, **tight)
    assert [_b(r) for r in batch] == pytest.approx([9.5] * 3, rel=1e-8)
    model.reset()
    scan = sim.parameter_scan("k", [1.0, 2.0], t_span=(0.0, 2.0), n_points=2, **tight)
    assert [_b(r) for r in scan] == pytest.approx([9.5] * 2, rel=1e-8)
    # From the state saved at 1, where B was 0.5: the area from 1 on is of the data there now.
    sim.restore(snapshot)
    end = sim.run(t_span=(1.0, 2.0), n_points=2, **tight)
    assert _b(end) == pytest.approx(0.5 + 7.0, rel=1e-8)
