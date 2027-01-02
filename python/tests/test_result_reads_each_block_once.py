"""``Result(core)`` reads each output matrix of the core once (issue #2163).

``hasattr(core, "expression_data")`` runs the property, which builds the whole
expression matrix, and the next line read it again: on BIOMD0000000575 (1,001
rows, 124 functions) that one test cost as much as the read it guarded. And
``observable_data`` and ``expression_data`` gathered their kept columns into a
vector one value at a time and copied that vector again into the array. They now
write the kept columns straight into the array, so the values must still be the
raw columns the names select.

The same went for the four output-sensitivity blocks (issue #2210): read twice,
through a ``hasattr`` guard, and gathered into a vector one value at a time.
"""

from __future__ import annotations

import warnings
from collections import Counter

import bngsim
import numpy as np
import pytest
from bngsim import Simulator
from bngsim._bngsim_core import ResultCore

from ._core_results import core_of
from .test_result_state import SBML_PROMOTED_PARAMETER  # an event promotes k to a state entry

MATRICES = ("species_data", "observable_data", "expression_data")
SENS_BLOCKS = (
    "sensitivity_data",
    "sensitivity_ic_data",
    "observable_sensitivity_data",
    "expression_sensitivity_data",
    "observable_sensitivity_ic_data",
    "expression_sensitivity_ic_data",
)


class _CountingCore:
    """A core that counts each read of the blocks *counted* and passes every read on."""

    def __init__(self, core, counted=MATRICES):
        self._wrapped = core
        self._counted = counted
        self.reads: Counter[str] = Counter()

    def __getattr__(self, name):
        if name in self._counted:
            self.reads[name] += 1
        return getattr(self._wrapped, name)


def _run(model, n_points=11):
    return Simulator(model, method="ode").run(t_span=(0.0, 10.0), n_points=n_points)


def test_each_matrix_is_read_once(data_dir):
    # fRate0 and fRate_cond are kept; _rateLaw1 and _rateLaw2 are not.
    res = _run(bngsim.Model.from_net(str(data_dir / "func_composition.net")))
    counting = _CountingCore(res._core)
    again = bngsim.Result(counting)
    assert dict(counting.reads) == dict.fromkeys(MATRICES, 1)
    assert again.expression_names == ["fRate0", "fRate_cond"]
    np.testing.assert_array_equal(again.expressions, res.expressions)
    np.testing.assert_array_equal(again.observables, res.observables)
    np.testing.assert_array_equal(again.species, res.species)


def test_a_model_with_no_function_builds_no_expression_matrix(data_dir):
    res = _run(bngsim.Model.from_net(str(data_dir / "simple_decay.net")))
    counting = _CountingCore(res._core)
    again = bngsim.Result(counting)
    assert counting.reads["expression_data"] == 0
    assert again.expressions.shape == (11, 0)
    assert again.expression_names == []


def test_kept_function_columns_are_the_raw_ones(data_dir):
    core = _run(bngsim.Model.from_net(str(data_dir / "func_composition.net")))._core
    raw_names = list(core.raw_expression_names)
    assert raw_names == ["fRate0", "_rateLaw1", "_rateLaw2", "fRate_cond"]
    raw = np.asarray(core.raw_expression_data)
    kept = np.asarray(core.expression_data)
    assert kept.shape == (11, 2) and kept.flags.c_contiguous
    np.testing.assert_array_equal(kept, raw[:, [0, 3]])
    assert np.isfinite(kept).all() and kept[:, 1].any()


def test_kept_observable_columns_are_the_public_ones(data_dir):
    # The legacy Hill law is rewritten with a scaffolding observable after Stot,
    # which observable_data drops (issue #61). Stot counts S, the first species.
    with pytest.warns(UserWarning):
        model = bngsim.Model.from_net(str(data_dir / "hill_rewrite.net"))
    assert list(model._core.observable_names) == ["Stot", "__bngsim_net_rewrite_obs_r1_1"]
    core = _run(model)._core
    obs = np.asarray(core.observable_data)
    assert list(core.observable_names) == ["Stot"] and obs.shape == (11, 1)
    np.testing.assert_array_equal(obs[:, 0], np.asarray(core.species_data)[:, 0])
    assert obs[0, 0] == 100.0 and obs[-1, 0] < 100.0


def test_every_observable_kept_is_one_copy_of_the_block(data_dir):
    res = _run(bngsim.Model.from_net(str(data_dir / "func_composition.net")))
    obs = np.asarray(res._core.observable_data)
    species = np.asarray(res._core.species_data)
    # A_tot, B_tot and C_tot count species 1, 2 and 3, one each.
    np.testing.assert_array_equal(obs, species)
    # Each read is an array of its own, not a view of another read.
    obs[0, 0] = -1.0
    assert res._core.observable_data[0, 0] == species[0, 0]


def test_reported_species_columns_are_the_state_ones(tmp_path):
    path = tmp_path / "promoted.xml"
    path.write_text(SBML_PROMOTED_PARAMETER)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = bngsim.Model.from_sbml(str(path))
    core = Simulator(model, method="ode").run(t_span=(0.0, 2.0), n_points=21)._core
    state_names = list(core.state_names)
    assert "k" in state_names and "k" not in list(core.species_names)
    keep = [state_names.index(n) for n in core.species_names]
    np.testing.assert_array_equal(
        np.asarray(core.species_data), np.asarray(core.state_data)[:, keep]
    )


def test_an_empty_core_has_empty_blocks():
    core = ResultCore()
    for name in MATRICES:
        assert getattr(core, name).shape == (0, 0)
    res = bngsim.Result(core)
    assert res.expressions.shape == (0, 0)


# A -> B at g1, B -> A at _rateLaw1, C -> 0 at g2. The expression rows kept are
# raw rows 0 and 2, so the second is read from past a dropped one.
SENS_NET = """\
begin parameters
    1 k1 0.1
    2 k2 0.05
end parameters
begin species
    1 A() 100
    2 B() 0
    3 C() 50
end species
begin functions
    1 g1() k1*A_tot
    2 _rateLaw1() k2*B_tot
    3 g2() k2*C_tot
end functions
begin reactions
    1 1 2 g1
    2 2 1 _rateLaw1
    3 3 0 g2
end reactions
begin groups
    1 A_tot 1
    2 B_tot 2
    3 C_tot 3
end groups
"""


def _sens_run(tmp_path, n_points=11):
    path = tmp_path / "sens.net"
    path.write_text(SENS_NET, encoding="utf-8")
    model = bngsim.Model.from_net(str(path))
    sim = Simulator(model, method="ode", sensitivity_params=["k1", "k2"], sensitivity_ic=["A()"])
    return sim.run(t_span=(0.0, 10.0), n_points=n_points, rtol=1e-10, atol=1e-12)


def test_each_sensitivity_block_is_read_once(tmp_path):
    runs = []
    core = core_of(lambda: runs.append(_sens_run(tmp_path)))
    res = runs[0]
    counting = _CountingCore(core, MATRICES + SENS_BLOCKS)
    again = bngsim.Result(counting)
    assert dict(counting.reads) == dict.fromkeys(MATRICES + SENS_BLOCKS, 1)
    for name in ("observable_sensitivities", "expression_sensitivities"):
        for suffix in ("", "_ic"):
            attr = f"_{name}{suffix}"
            assert getattr(again, attr).shape[0] == 11
            np.testing.assert_array_equal(getattr(again, attr), getattr(res, attr))


def test_kept_sensitivity_rows_are_the_raw_ones(tmp_path):
    """Each kept row at its own offset: ``g1 = k1*A_tot`` and ``g2 = k2*C_tot``,
    either side of a dropped ``_rateLaw1``; and the observables, all kept, count
    one species each."""
    core = core_of(lambda: _sens_run(tmp_path))
    species = np.asarray(core.species_data)
    sens = np.asarray(core.sensitivity_data)  # (t, species, [k1, k2])
    sens_ic = np.asarray(core.sensitivity_ic_data)  # (t, species, [A])
    obs = np.asarray(core.observable_sensitivity_data)
    assert obs.shape == (11, 3, 2) and obs.flags.c_contiguous
    np.testing.assert_array_equal(obs, sens)
    np.testing.assert_array_equal(np.asarray(core.observable_sensitivity_ic_data), sens_ic)
    expr = np.asarray(core.expression_sensitivity_data)
    expr_ic = np.asarray(core.expression_sensitivity_ic_data)
    assert list(core.raw_expression_names) == ["g1", "_rateLaw1", "g2"]
    assert list(core.expression_names) == ["g1", "g2"]
    assert expr.shape == (11, 2, 2) and expr.flags.c_contiguous
    assert expr_ic.shape == (11, 2, 1) and expr_ic.flags.c_contiguous
    k1, k2 = 0.1, 0.05
    a, c = species[:, 0], species[:, 2]
    close = {"rtol": 1e-12, "atol": 1e-12}
    np.testing.assert_allclose(expr[:, 0, 0], a + k1 * sens[:, 0, 0], **close)
    np.testing.assert_allclose(expr[:, 0, 1], k1 * sens[:, 0, 1], **close)
    np.testing.assert_allclose(expr[:, 1, 0], k2 * sens[:, 2, 0], **close)
    np.testing.assert_allclose(expr[:, 1, 1], c + k2 * sens[:, 2, 1], **close)
    np.testing.assert_allclose(expr_ic[:, 0, 0], k1 * sens_ic[:, 0, 0], **close)
    np.testing.assert_allclose(expr_ic[:, 1, 0], k2 * sens_ic[:, 2, 0], **close)
    # g2's row is neither zeros nor g1's.
    assert (expr[:, 1, 1] != 0.0).all() and not np.allclose(expr[:, 0], expr[:, 1])
    # Each read is an array of its own.
    expr[0, 0, 0] = -1.0
    assert core.expression_sensitivity_data[0, 0, 0] != -1.0


def test_a_run_without_sensitivities_has_empty_sensitivity_blocks(data_dir):
    core = _run(bngsim.Model.from_net(str(data_dir / "func_composition.net")))._core
    for name in SENS_BLOCKS:
        assert getattr(core, name).shape == (0, 0, 0)
    res = bngsim.Result(core)
    assert res._observable_sensitivities.shape == (0, 0, 0)
    assert res._expression_sensitivities_ic.shape == (0, 0, 0)


def test_a_steady_state_reads_each_sensitivity_block_once(tmp_path, monkeypatch):
    from bngsim import _bngsim_core

    blocks = ("observable_sensitivity_data", "expression_sensitivity_data")
    counted = []
    solve = _bngsim_core.find_steady_state

    def counting_solve(*args):
        counted.append(_CountingCore(solve(*args), blocks))
        return counted[-1]

    monkeypatch.setattr(_bngsim_core, "find_steady_state", counting_solve)
    # 0 -> A at k1, A -> 0 at kd: A = k1/kd = 2 at the steady state.
    path = tmp_path / "ss.net"
    path.write_text(
        "begin parameters\n    1 k1 1.0\n    2 kd 0.5\nend parameters\n"
        "begin species\n    1 A() 0\nend species\n"
        "begin functions\n    1 g() kd*A_tot\nend functions\n"
        "begin reactions\n    1 0 1 k1\n    2 1 0 kd\nend reactions\n"
        "begin groups\n    1 A_tot 1\nend groups\n",
        encoding="utf-8",
    )
    sim = Simulator(bngsim.Model.from_net(str(path)), method="ode")
    ss = sim.steady_state(sensitivity_params=["k1", "kd"])
    assert ss.converged
    (core,) = counted
    assert dict(core.reads) == dict.fromkeys(blocks, 1)
    # g = kd*A = k1 at the steady state: dg/dk1 = 1, dg/dkd = 0.
    np.testing.assert_allclose(
        ss.output_sensitivities("expression:g"), [[1.0, 0.0]], rtol=1e-6, atol=1e-6
    )
