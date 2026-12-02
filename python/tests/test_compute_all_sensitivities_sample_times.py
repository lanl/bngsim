"""``compute_all_sensitivities(sample_times=...)``: the chunked tensor at explicit times.

Issue #2100: it wrote only a uniform grid of ``n_points`` over ``t_span``, so a log-spaced grid
(0, then 1e-2 to 1e8) or measurement times could not come from it: no uniform grid
from 0 lands on both 1e-2 and 10**-1.5. It now takes ``sample_times`` as
:meth:`Simulator.run` does (#2012's reading of ``t_span`` beside them included),
and every chunk reports at those times.
"""

from __future__ import annotations

import warnings

import bngsim
import numpy as np
import pytest
from bngsim import SimulationError, UsageError

NET = """\
begin parameters
    1 k1 0.5
    2 k2 0.2
    3 k3 0.05
end parameters
begin species
    1 A() 10
    2 B() 0
    3 C() 0
end species
begin reactions
    1 1 2 k1
    2 2 3 k2
    3 3 0 k3
end reactions
begin groups
    1 Atot 1
    2 Btot 2
    3 Ctot 3
end groups
"""

PARAMS = ["k1", "k2", "k3"]
TOL = {"rtol": 1e-10, "atol": 1e-12}
# The issue's grid, shortened: 0, then half decades from 1e-2 to 1e2.
GRID = [0.0, *np.logspace(-2, 2, 9).tolist()]


@pytest.fixture
def path(tmp_path):
    p = tmp_path / "m.net"
    p.write_text(NET)
    return p


def _sim(path, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bngsim.Simulator(bngsim.Model.from_net(str(path)), method="ode", **kw)


def _same(a, b):
    assert np.array_equal(a.time, b.time)
    assert np.array_equal(a.species, b.species)
    assert np.array_equal(a.sensitivities, b.sensitivities)
    # The output blocks too: drop_added_rows trims them as it trims the species.
    for block in ("sensitivities_observables", "sensitivities_expressions"):
        if getattr(a, f"has_{block}") or getattr(b, f"has_{block}"):
            assert np.array_equal(getattr(a, block), getattr(b, block), equal_nan=True), block


# ─── the times asked for ────────────────────────────────────────────────────


def test_the_tensor_is_at_the_times_asked_for(path):
    got = _sim(path).compute_all_sensitivities(sample_times=GRID, params=PARAMS, **TOL)
    assert got.time.tolist() == GRID
    assert got.sensitivities.shape == (len(GRID), 3, 3)
    assert list(got.sensitivity_params) == PARAMS


def test_one_chunk_is_run_s_answer_to_the_bit(path):
    # Every parameter in one chunk is one CVODES solve, the one run() makes.
    got = _sim(path).compute_all_sensitivities(
        sample_times=GRID, params=PARAMS, chunk_size=3, **TOL
    )
    _same(got, _sim(path, sensitivity_params=PARAMS).run(sample_times=GRID, **TOL))


FUNCTIONAL = """\
begin parameters
    1 k1 0.5
    2 k2 0.2
    3 Km 2.0
    4 ton 3.0
end parameters
begin species
    1 A() 10
    2 B() 0
end species
begin reactions
    1 1 2 f1
    2 2 0 k2
end reactions
begin groups
    1 Atot 1
    2 Btot 2
end groups
begin functions
    1 f1() if(time()>ton, k1*Atot/(Km+Atot), 0.1*k1)
end functions
"""


@pytest.mark.parametrize(
    "call",
    [
        {"sample_times": [0.0, 0.5, 2.0, 3.5, 10.0]},
        {"t_span": (0.0, 12.0), "sample_times": [1.0, 4.0, 10.0]},
    ],
    ids=["times", "t_span-and-times"],
)
def test_one_chunk_is_run_s_answer_on_a_functional_law_with_a_time_switch(tmp_path, call):
    # The two routes build their code apart (compute_all_sensitivities re-preps
    # the output-sensitivity artifact), and a switch at t = 3 is crossed.
    p = tmp_path / "f.net"
    p.write_text(FUNCTIONAL)
    params = ["k1", "k2", "Km"]
    got = _sim(p).compute_all_sensitivities(params=params, chunk_size=3, **call, **TOL)
    _same(got, _sim(p, sensitivity_params=params).run(**call, **TOL))


@pytest.mark.parametrize("n_workers", [1, 3])
def test_each_chunk_is_its_own_run_on_the_same_times(path, n_workers):
    # chunk_size=1: each column is a solve of its own, serial or in parallel,
    # and each is run()'s for that one parameter.
    got = _sim(path).compute_all_sensitivities(
        sample_times=GRID, params=PARAMS, chunk_size=1, n_workers=n_workers, **TOL
    )
    assert got.time.tolist() == GRID
    for j, name in enumerate(PARAMS):
        ref = _sim(path, sensitivity_params=[name]).run(sample_times=GRID, **TOL)
        assert np.array_equal(got.sensitivities[:, :, j], ref.sensitivities[:, :, 0]), name


def test_unsorted_and_repeated_times_are_read_as_run_reads_them(path):
    times = [3.0, 0.0, 1.0, 1.0]
    got = _sim(path).compute_all_sensitivities(sample_times=times, params=PARAMS, **TOL)
    assert got.time.tolist() == [0.0, 1.0, 1.0, 3.0]
    assert np.array_equal(got.sensitivities[1], got.sensitivities[2])


# ─── t_span beside them, as run() reads it (#2012) ─────────────────────────


def test_t_span_is_the_interval_and_the_rows_are_the_sample_times(path):
    call = {"t_span": (0.0, 20.0), "sample_times": [5.0, 10.0]}
    got = _sim(path).compute_all_sensitivities(params=PARAMS, chunk_size=3, **call, **TOL)
    assert got.time.tolist() == [5.0, 10.0]
    _same(got, _sim(path, sensitivity_params=PARAMS).run(**call, **TOL))
    # Integrated from 0, not started at 5 from the state meant for 0: at 5 the
    # columns are those of a run from 0.
    from_zero = _sim(path).compute_all_sensitivities(sample_times=[0.0, 5.0], params=PARAMS, **TOL)
    np.testing.assert_allclose(got.sensitivities[0], from_zero.sensitivities[1], rtol=1e-8)
    started_at_five = _sim(path).compute_all_sensitivities(
        sample_times=[5.0, 10.0], params=PARAMS, **TOL
    )
    assert not np.allclose(got.sensitivities[0], started_at_five.sensitivities[0])


def test_n_points_beside_sample_times_is_not_read(path):
    # As in run(): the rows are the sample times, and n_points=0, which a
    # uniform grid refuses, is not looked at.
    got = _sim(path).compute_all_sensitivities(
        sample_times=[0.0, 1.0, 2.0], n_points=0, params=PARAMS
    )
    assert got.time.tolist() == [0.0, 1.0, 2.0]


@pytest.mark.parametrize("t_span", [(10.0, 0.0), (0.0, float("nan"))], ids=["reversed", "nan"])
def test_a_t_span_run_refuses_beside_sample_times_is_refused_alike(path, t_span):
    call = {"t_span": t_span, "sample_times": [1.0, 2.0]}
    with pytest.raises(ValueError) as here:
        _sim(path).compute_all_sensitivities(params=PARAMS, **call)
    with pytest.raises(ValueError) as there:
        _sim(path, sensitivity_params=PARAMS).run(**call)
    assert type(here.value) is type(there.value)
    assert str(here.value) == str(there.value)


def test_a_sample_time_outside_t_span_is_refused(path):
    with pytest.raises(UsageError, match="lies outside t_span") as info:
        _sim(path).compute_all_sensitivities(
            t_span=(0.0, 5.0), sample_times=[1.0, 10.0], params=PARAMS
        )
    assert info.value.code == "usage.conflicting_arguments"


@pytest.mark.parametrize(
    "times", [[1.0], [0.0, float("nan")], [0.0, float("inf")]], ids=["one", "nan", "inf"]
)
def test_times_run_refuses_are_refused_here_too(path, times):
    with pytest.raises(ValueError) as here:
        _sim(path).compute_all_sensitivities(sample_times=times, params=PARAMS)
    with pytest.raises(ValueError) as there:
        _sim(path, sensitivity_params=PARAMS).run(sample_times=times)
    assert str(here.value) == str(there.value)


# ─── the column-by-column retry keeps the times ────────────────────────────


def test_a_retried_chunk_is_on_the_sample_times(path, monkeypatch):
    # GH #243: a chunk that fails is retried one column at a time; each column
    # must be on the grid asked for, or the stitch would mix grids.
    real = bngsim.Simulator._run_sensitivity_chunk

    def fail_as_a_group(self, sens_params, *args, **kwargs):
        if len(sens_params) > 1:
            raise SimulationError(
                f"Sensitivity chunk failed (params={list(sens_params)}): flag=-4"
            )
        return real(self, sens_params, *args, **kwargs)

    monkeypatch.setattr(bngsim.Simulator, "_run_sensitivity_chunk", fail_as_a_group)
    call = {"t_span": (0.0, 20.0), "sample_times": [0.5, 5.0, 10.0]}
    with pytest.warns(UserWarning, match="integrated on its own"):
        got = _sim(path).compute_all_sensitivities(params=PARAMS, chunk_size=3, **call, **TOL)
    assert got.time.tolist() == [0.5, 5.0, 10.0]
    for j, name in enumerate(PARAMS):
        ref = _sim(path, sensitivity_params=[name]).run(**call, **TOL)
        assert np.array_equal(got.sensitivities[:, :, j], ref.sensitivities[:, :, 0]), name


# ─── the uniform grid, as before ───────────────────────────────────────────


def test_without_sample_times_the_grid_is_uniform_as_before(path):
    default = _sim(path).compute_all_sensitivities(params=["k1"])
    assert default.time.tolist() == np.linspace(0.0, 100.0, 101).tolist()
    positional = _sim(path).compute_all_sensitivities((0.0, 10.0), 6, params=["k1"])
    assert positional.time.tolist() == [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]


# ─── the names that are not bngsim's ───────────────────────────────────────


@pytest.mark.parametrize("name", ["t_eval", "times"])
def test_scipy_s_and_other_names_say_sample_times(path, name):
    with pytest.raises(TypeError, match=rf"Use sample_times={name}\.") as info:
        _sim(path).compute_all_sensitivities(**{name: [0.0, 1.0]}, params=["k1"])
    assert "sim.compute_all_sensitivities(sample_times=[0, 1]" in str(info.value)
