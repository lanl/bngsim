"""``Result(core)`` reads each output matrix of the core once (issue #2163).

``hasattr(core, "expression_data")`` runs the property, which builds the whole
expression matrix, and the next line read it again: on BIOMD0000000575 (1,001
rows, 124 functions) that one test cost as much as the read it guarded. And
``observable_data`` and ``expression_data`` gathered their kept columns into a
vector one value at a time and copied that vector again into the array. They now
write the kept columns straight into the array, so the values must still be the
raw columns the names select.
"""

from __future__ import annotations

import warnings
from collections import Counter

import bngsim
import numpy as np
import pytest
from bngsim import Simulator
from bngsim._bngsim_core import ResultCore

from .test_result_state import SBML_PROMOTED_PARAMETER  # an event promotes k to a state entry

MATRICES = ("species_data", "observable_data", "expression_data")


class _CountingCore:
    """A core that counts each read of an output matrix and passes every read on."""

    def __init__(self, core):
        self._wrapped = core
        self.reads: Counter[str] = Counter()

    def __getattr__(self, name):
        if name in MATRICES:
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
