"""A sensitivity run holds its sensitivities once (issue #2553).

The run's result was copied whole on its way out of the solver and again for
NumPy, and ``record="species"`` computed every observable's and function's
sensitivities before it dropped them: at 300 observables the run held four times
the array it returned.
"""

from __future__ import annotations

import subprocess
import sys

import bngsim
import numpy as np
import pytest

from ._core_results import core_of
from .test_ar_species_output_sensitivities import LINEAR, NONLINEAR  # S := A, S2 := A*A

CHAIN = 120
ROWS = 2001


def _chain(path, n=CHAIN):
    """S1 -> S2 -> ... -> Sn, one constant a step, one group and one function a species."""
    lines = ["begin parameters", *(f" {i} k{i} {0.5 + 0.01 * i}" for i in range(1, n))]
    lines += ["end parameters", "begin species"]
    lines += [f" {i} S{i}() {100 if i == 1 else 0}" for i in range(1, n + 1)]
    lines += ["end species", "begin reactions"]
    lines += [f" {i} {i} {i + 1} k{i}" for i in range(1, n)]
    lines += ["end reactions", "begin groups", *(f" {i} T{i} {i}" for i in range(1, n + 1))]
    lines += ["end groups", "begin functions", *(f" {i} f{i}() 2*T{i}" for i in range(1, n + 1))]
    path.write_text("\n".join([*lines, "end functions", ""]), encoding="utf-8")
    return path


PEAK = """
import resource, sys
import bngsim
model = bngsim.Model.from_net(sys.argv[1])
names = [p for p in model.param_names if p.startswith("k")]
sim = bngsim.Simulator(model, method="ode", sensitivity_params=names)
def peak():
    # Linux carries ru_maxrss over from the process that started this one.
    if sys.platform == "linux":
        with open("/proc/self/status") as f:
            return 1024 * next(int(x.split()[1]) for x in f if x.startswith("VmHWM"))
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
sim.run(t_span=(0, 20), n_points=3, record=sys.argv[2])
before = peak()
res = sim.run(
    t_span=(20, 40), n_points=int(sys.argv[3]), record=sys.argv[2], carry_sensitivities=True
)
print((peak() - before) / res.sensitivities.nbytes)
"""


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-specific: the resource module")
@pytest.mark.parametrize(("record", "blocks"), [("species", 1), ("all", 3)])
def test_a_run_holds_each_block_once(tmp_path, record, blocks):
    """The peak over the run, in units of the species' block (229 MB): one block
    for the species, and one each for the observables and the functions where the
    result reports them. Half a block is left for all else."""
    net = _chain(tmp_path / "chain.net")
    out = subprocess.run(
        [sys.executable, "-c", PEAK, str(net), record, str(ROWS)],
        capture_output=True,
        text=True,
        check=True,
    )
    times = float(out.stdout.split()[-1])
    assert times < blocks + 0.5
    assert times > 0.5  # the block is in the figure


def _sens_run(net, **kw):
    sim = bngsim.Simulator(
        bngsim.Model.from_net(str(net)),
        method="ode",
        sensitivity_params=["k1", "k2"],
        sensitivity_ic=["S1()"],
    )
    return sim.run(t_span=(0.0, 5.0), n_points=6, **kw)


BLOCKS = {
    "sensitivity_data": "_sensitivities",
    "sensitivity_ic_data": "_sensitivities_ic",
    "observable_sensitivity_data": "_observable_sensitivities",
    "observable_sensitivity_ic_data": "_observable_sensitivities_ic",
    "expression_sensitivity_data": "_expression_sensitivities",
    "expression_sensitivity_ic_data": "_expression_sensitivities_ic",
}


def test_a_block_handed_over_is_refused_and_not_empty(tmp_path):
    res = _sens_run(_chain(tmp_path / "c.net", 4))
    for name, attr in BLOCKS.items():
        assert getattr(res, attr).size > 0
        with pytest.raises(RuntimeError, match="handed to its bngsim.Result"):
            getattr(res._core, name)
    with pytest.raises(RuntimeError, match="can no longer change"):
        res._core.keep_rows(1, 3)
    # What the core still serves after the run.
    assert res.state.shape == (6, 4)


@pytest.mark.parametrize("dropped", [(), (1,), (3,), (1, 2, 4), (2, 3, 4, 5)])
def test_a_block_taken_is_the_block_copied(tmp_path, dropped):
    """Every function kept; most, which are moved up in place, from the first or
    from a middle one; and few. Dropped ones are BNG2.pl's own ``_rateLawN``."""
    net = _chain(tmp_path / "c.net", 5)
    text = net.read_text(encoding="utf-8")
    for i in dropped:
        text = text.replace(f" f{i}() ", f" _rateLaw{i}() ")
    net.write_text(text, encoding="utf-8")
    core = core_of(lambda: _sens_run(net))
    assert core.expression_sensitivity_data.shape[1] == 5 - len(dropped)
    for name in BLOCKS:
        copied = np.array(getattr(core, name))
        taken = core._take_sensitivity_block(name)
        assert copied.size > 0 and taken.flags.c_contiguous and taken.flags.writeable
        np.testing.assert_array_equal(taken, copied)


def test_a_species_only_run_leaves_the_outputs_sensitivities_out(tmp_path, monkeypatch):
    """Not computed, rather than computed and dropped; with a stop condition too."""
    net = _chain(tmp_path / "c.net", 4)
    full = _sens_run(net)
    alone = _sens_run(net, record="species")
    np.testing.assert_array_equal(alone.sensitivities, full.sensitivities)
    np.testing.assert_array_equal(alone.sensitivities_ic, full.sensitivities_ic)

    def stopped():
        sim = bngsim.Simulator(
            bngsim.Model.from_net(str(net)), method="ode", sensitivity_params=["k1"]
        )
        sim.add_stop_condition("T1 < -1", label="never")
        sim.run(t_span=(0.0, 5.0), n_points=6, record="species")

    for run in (lambda: _sens_run(net, record="species"), stopped):
        core = core_of(run)
        # Dropped after the run as well, so ask what the solver was told.
        assert core.sensitivity_data.size > 0
    told = []
    from bngsim import _simulator

    real = _simulator.Simulator._run_ode_with_jacobian_fallback

    def spy(self, times, opts, *a, **k):
        out = real(self, times, opts, *a, **k)
        told.append((out.observable_sensitivity_data.size, out.expression_sensitivity_data.size))
        return out

    monkeypatch.setattr(_simulator.Simulator, "_run_ode_with_jacobian_fallback", spy)
    _sens_run(net, record="species")
    stopped()
    assert told == [(0, 0), (0, 0)]


@pytest.mark.parametrize("sbml", [LINEAR, NONLINEAR], ids=["observable", "function"])
@pytest.mark.parametrize("switches", ["held", "live"])
def test_a_rule_species_keeps_the_row_it_is_read_from(sbml, switches):
    model = bngsim.Model.from_sbml_string(sbml)
    sim = bngsim.Simulator(model, method="ode", sensitivity_params=["k", "kd"], switches=switches)
    full = sim.run(t_span=(0.0, 5.0), n_points=6)
    model.reset()
    alone = sim.run(t_span=(0.0, 5.0), n_points=6, record="species")
    assert np.isfinite(full.sensitivities).all()
    np.testing.assert_array_equal(alone.sensitivities, full.sensitivities)


def test_a_sharded_runs_chunks_are_handed_over_too(tmp_path):
    sim = bngsim.Simulator(
        bngsim.Model.from_net(str(_chain(tmp_path / "c.net", 5))),
        method="ode",
        sensitivity_params=["k1", "k2", "k3", "k4"],
    )
    sharded = sim.compute_all_sensitivities(t_span=(0.0, 5.0), n_points=6, chunk_size=2)
    assert sharded.sensitivities.shape == (6, 5, 4)
    with pytest.raises(RuntimeError, match="handed to its bngsim.Result"):
        _ = sharded._core.sensitivity_data


def test_a_species_only_result_reads_as_having_no_outputs(tmp_path):
    """Its core too: nothing of the observables' was handed over, and none is held."""
    core = _sens_run(_chain(tmp_path / "c.net", 4), record="species")._core
    for name in BLOCKS:
        if not name.startswith("sens"):
            assert getattr(core, name).shape == (0, 0, 0)


@pytest.mark.parametrize("sbml", [LINEAR, NONLINEAR], ids=["observable", "function"])
def test_so_does_one_whose_rule_species_needed_an_output(sbml):
    sim = bngsim.Simulator(
        bngsim.Model.from_sbml_string(sbml), method="ode", sensitivity_params=["k", "kd"]
    )
    core = sim.run(t_span=(0.0, 5.0), n_points=6, record="species")._core
    assert core.observable_sensitivity_data.shape == (0, 0, 0)
    assert core.expression_sensitivity_data.shape == (0, 0, 0)


def test_a_batch_rows_sensitivities_are_handed_over_too(tmp_path):
    model = bngsim.Model.from_net(str(_chain(tmp_path / "c.net", 4)))
    sim = bngsim.Simulator(model, method="ode", sensitivity_params=["k1", "k2"])
    rows = sim.run_batch(t_span=(0.0, 5.0), n_points=6, params=[{"k3": 0.4}, {"k3": 0.8}])
    for k3, row in zip((0.4, 0.8), rows, strict=True):
        model.reset()
        model.set_param("k3", k3)
        np.testing.assert_array_equal(
            row.sensitivities, sim.run(t_span=(0.0, 5.0), n_points=6).sensitivities
        )
        with pytest.raises(RuntimeError, match="handed to its bngsim.Result"):
            _ = row._core.sensitivity_data
