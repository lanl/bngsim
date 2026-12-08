"""method="rulemonkey" refuses a rate that is NaN, infinite or negative, and draws
a slow channel against the right total (issues #1788, #1789, #1667).

RuleMonkey used to clamp such a rate to 0 and run on. Its one sign was a line on
stderr, so a Python caller saw a run that looked valid: under ``B -> 0`` at
``sqrt(k)``, k = -1, B stayed at 10 for the whole run (#1788), and a table read
at a NaN index gave its last value (#1789). ssa, ode and nfsim refuse the same
models. RuleMonkey now refuses one, naming the rule, its rate function, the value
and the time (richardposner/RuleMonkey#146, #147, #152), and bngsim raises that
as a ``SimulationError``.

RuleMonkey also kept its total propensity as a running sum that it re-summed only
every 4,096 events. Once a fast channel emptied, the rounding it left behind was
the whole total, and a slow channel was drawn against it: ``0 -> D`` at 1e-6 ran
1.9 times too fast at kf = 1e4, and never at kf = 123456.7 (#1667,
richardposner/RuleMonkey#150).

The fixtures are in ``tests/data/nfsim``, each with the BNGL it was written from.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import RuleMonkeySession

pytestmark = pytest.mark.skipif(
    not getattr(bngsim, "HAS_RULEMONKEY", False), reason="RuleMonkey not compiled in"
)


def _fixture(data_dir: Path, name: str) -> str:
    return str(data_dir / "nfsim" / name)


def _run(model: bngsim.Model, xml: str, seed: int = 1, t_end: float = 1.0):
    sim = bngsim.Simulator(model, method="rulemonkey", xml_path=xml)
    return sim.run(t_span=(0.0, t_end), n_points=11, seed=seed, start="initial")


# ─── #1788: a rate law that is NaN from the start ─────────────────────────────

NAN_RULE = r"rule 'RR2' \(_R2\): rate function 'g' evaluated to NaN at t=0;"


def test_a_nan_rate_in_the_file_is_refused_and_named(data_dir: Path) -> None:
    # A -> 0 at k1 beside B -> 0 at g() = sqrt(k), k = -1. Before: A ran, and B
    # stayed at 10 for the whole run, with no error.
    model = bngsim.Model.from_net(_fixture(data_dir, "nan_rate_law.net"))
    with pytest.raises(bngsim.SimulationError, match=NAN_RULE):
        _run(model, _fixture(data_dir, "nan_rate_law.xml"))


def test_a_fitting_loop_is_refused_at_the_bad_point_only(data_dir: Path) -> None:
    # The route a fitting driver takes: one Simulator, its parameters set
    # before each run. The refused run must not change the runs around it.
    model = bngsim.Model.from_net(_fixture(data_dir, "nan_rate_law.net"))
    xml = _fixture(data_dir, "nan_rate_law.xml")
    sim = bngsim.Simulator(model, method="rulemonkey", xml_path=xml)

    def run():
        return sim.run(t_span=(0.0, 1.0), n_points=11, seed=7, start="initial")

    model.set_param("k", 4.0)
    before = run()
    model.set_param("k", -1.0)
    with pytest.raises(bngsim.SimulationError, match=NAN_RULE):
        run()
    model.set_param("k", 4.0)
    after = run()
    for name in ("A", "B"):
        np.testing.assert_array_equal(after.observables[name], before.observables[name])
    # And B decays at sqrt(4) = 2: it no longer sits at 10.
    assert before.observables["B"][-1] < 10.0


def test_a_session_refuses_at_initialize(data_dir: Path) -> None:
    with RuleMonkeySession(_fixture(data_dir, "nan_rate_law.xml")) as rm:
        with pytest.raises(bngsim.SimulationError, match=NAN_RULE):
            rm.initialize(seed=1)
        assert not rm.initialized
        rm.set_param("k", 1.0)
        rm.initialize(seed=1)
        assert rm.simulate(0.0, 1.0, 3).observables["B"][-1] < 10.0


# ─── A rate that turns NaN, infinite or negative partway through ──────────────

MID_RUN = [
    # B -> 0 at kb*(A - thr): negative once A falls below 50, near t = 0.69.
    # Before: clamped to 0, so B stopped decaying there.
    pytest.param(
        "rate_goes_negative",
        r"rule 'RR2' \(_R2\): rate function 'g' evaluated to -",
        2.0,
        id="negative",
    ),
    # R(g~T) -> R(g~D) at kgap/RT: infinite once the last R(g~T) is gone.
    pytest.param(
        "rate_nan_in_reached_state",
        r"rule 'RR3' \(_R3\): rate function '_rateLaw1' evaluated to inf",
        200.0,
        id="infinite",
    ),
]


@pytest.mark.parametrize("name,refusal,t_end", MID_RUN)
@pytest.mark.parametrize("advance", ["simulate", "step_to"])
def test_a_session_refused_mid_run_says_it_must_be_initialized_again(
    data_dir: Path, name: str, refusal: str, t_end: float, advance: str
) -> None:
    with RuleMonkeySession(_fixture(data_dir, name + ".xml")) as rm:
        rm.initialize(seed=1)
        with pytest.raises(bngsim.SimulationError, match=refusal) as err:
            if advance == "simulate":
                rm.simulate(0.0, t_end, 11)
            else:
                rm.step_to(t_end)
        assert "a rate must be a finite, non-negative number" in str(err.value)
        # RuleMonkey ended its session at the refusal. Every call after it used
        # to fail with RuleMonkey's bare "No active session".
        assert "call initialize() to start it again" in str(err.value)
        assert not rm.initialized
        with pytest.raises(bngsim.SimulationError, match="not initialized"):
            _ = rm.current_time
        with pytest.raises(bngsim.SimulationError, match="not initialized"):
            rm.simulate(0.0, 1.0, 2)
        # A new session runs, up to where the rate law is still sound.
        rm.initialize(seed=1)
        assert rm.simulate(0.0, 0.05, 2).n_times == 2


def test_the_one_shot_run_refuses_a_rate_that_goes_negative(data_dir: Path) -> None:
    model = bngsim.Model.from_net(_fixture(data_dir, "rate_goes_negative.net"))
    with pytest.raises(bngsim.SimulationError, match=MID_RUN[0].values[1]):
        _run(model, _fixture(data_dir, "rate_goes_negative.xml"), t_end=2.0)


# ─── #1789: a table function read at a NaN index ──────────────────────────────


@pytest.fixture(params=["step", "linear"])
def tfun_xml(request, data_dir: Path, tmp_path: Path) -> str:
    # BNG2.pl writes every inline table as linear, whatever method the BNGL
    # gives, so the step copy is written here. The issue's table was a step
    # one, which gave its last value at a NaN index; the linear one read a
    # value past the end of the table.
    text = Path(_fixture(data_dir, "tfun_nan_index.xml")).read_text()
    assert text.count('method="linear"') == 2
    path = tmp_path / f"tfun_nan_index_{request.param}.xml"
    path.write_text(text.replace('method="linear"', f'method="{request.param}"'))
    return str(path)


def test_tables_at_finite_indices_run(tfun_xml: str) -> None:
    with RuleMonkeySession(tfun_xml) as rm:
        rm.initialize(seed=1)
        assert rm.simulate(0.0, 0.2, 2).n_times == 2


def test_a_table_indexed_by_a_nan_function_is_refused(tfun_xml: str, data_dir: Path) -> None:
    # G() = tfun(..., h) with h() = sqrt(kh): kh = -1 is a finite parameter,
    # and the table has no value at h() = NaN. Before: the step table ran at 7,
    # as at an index of 2.5.
    refusal = r"rule 'RR2' \(_R2\): rate function 'G' evaluated to NaN at t=0;"
    with RuleMonkeySession(tfun_xml) as rm:
        rm.set_param("kh", -1.0)
        with pytest.raises(bngsim.SimulationError, match=refusal):
            rm.initialize(seed=1)
    model = bngsim.Model.from_net(_fixture(data_dir, "tfun_nan_index.net"))
    model.set_param("kh", -1.0)
    with pytest.raises(bngsim.SimulationError, match=refusal):
        _run(model, tfun_xml, t_end=0.2)


def test_a_parameter_index_that_goes_nan_is_refused(tfun_xml: str, data_dir: Path) -> None:
    # The issue's route: F() = tfun(..., d) with d = sqrt(k), and k set to -1.
    refusal = r"parameter 'd' \(sqrt\(k\)\) evaluates to NaN"
    with RuleMonkeySession(tfun_xml) as rm, pytest.raises(bngsim.ParameterError, match=refusal):
        rm.set_param("k", -1.0)
    model = bngsim.Model.from_net(_fixture(data_dir, "tfun_nan_index.net"))
    model.set_param("k", -1.0)
    with pytest.raises(bngsim.SimulationError, match=refusal):
        _run(model, tfun_xml, t_end=0.2)


# ─── #1667: a slow channel once a fast one empties ────────────────────────────


@pytest.mark.parametrize("kf", [1e4, 123456.7, 1e5, 1.0])
def test_a_slow_channel_fires_at_its_rate_after_a_fast_one_empties(
    data_dir: Path, kf: float
) -> None:
    # 0 -> D at ks = 1e-6 beside A + B -> C at kf, 1000 each, to T = 2e7.
    # D(T) is Poisson with mean ks*T = 20 at every kf. Before, over seeds
    # 1..100: 38.14 at kf = 1e4 and 0 at kf = 123456.7; 19.81 at the other two.
    n = 100
    xml = _fixture(data_dir, "slow_channel_after_fast_empties.xml")
    finals = []
    for seed in range(1, n + 1):
        with RuleMonkeySession(xml) as rm:
            rm.set_param("kf", kf)
            rm.initialize(seed=seed)
            finals.append(rm.simulate(0.0, 2e7, 2).observables["D"][-1])
    mean = float(np.mean(finals))
    se = math.sqrt(20.0 / n)  # the Poisson's own, not the sample's
    assert abs(mean - 20.0) < 5 * se, mean


# ─── Parameters that reach a point together ───────────────────────────────────
#
# d = sqrt(b - a) and e = sqrt(a*b), from a = 1, b = 2. RuleMonkey refuses a
# parameter that evaluates to NaN, and checked each parameter as it was handed
# over, so a valid point could be refused on the way there: a = 5, b = 10
# passes d = NaN when a goes first, and a = -1, b = -1 (d = 0, e = 1) passes
# e = NaN whichever goes first (richardposner/RuleMonkey#159).

TWO = "two_params_one_sqrt"
E_NAN = r"parameter 'e' \(sqrt\(\(a\*b\)\)\) evaluates to NaN"


def test_a_one_shot_run_takes_a_point_its_parameters_reach_together(data_dir: Path) -> None:
    model = bngsim.Model.from_net(_fixture(data_dir, TWO + ".net"))
    xml = _fixture(data_dir, TWO + ".xml")
    model.set_param("a", -1.0)
    model.set_param("b", -1.0)
    result = _run(model, xml)
    # d = 0: A never decays. e = 1: B does.
    np.testing.assert_array_equal(result.observables["A"], 100.0)
    assert result.observables["B"][-1] < 100.0
    model.set_param("a", 5.0)
    model.set_param("b", 10.0)
    result = _run(model, xml)
    assert result.observables["A"][-1] < 100.0


def test_a_one_shot_run_refuses_a_point_that_is_nan(data_dir: Path) -> None:
    # a = -1 with b = 2: e = sqrt(-2). Before: B's rate was clamped to 0, and B
    # stayed at 100 for the whole run.
    model = bngsim.Model.from_net(_fixture(data_dir, TWO + ".net"))
    xml = _fixture(data_dir, TWO + ".xml")
    model.set_param("a", -1.0)
    with pytest.raises(bngsim.SimulationError, match=E_NAN):
        _run(model, xml)
    model.set_param("a", 1.0)
    assert _run(model, xml).observables["B"][-1] < 100.0


@pytest.mark.parametrize("name", ["a", "d"])
def test_a_one_shot_run_refuses_a_parameter_set_to_nan(data_dir: Path, name: str) -> None:
    # One the model was told to hold at NaN, base or derived, is handed over
    # as it is and refused. Left out, RuleMonkey would run it at the XML's value.
    model = bngsim.Model.from_net(_fixture(data_dir, TWO + ".net"))
    model.set_param(name, math.nan)
    with pytest.raises(bngsim.SimulationError, match=f"value for '{name}' is NaN"):
        _run(model, _fixture(data_dir, TWO + ".xml"))


def test_a_derived_parameter_held_at_nan_is_refused_without_its_expression(
    data_dir: Path, tmp_path: Path
) -> None:
    # Older BNG XML gives a parameter its value alone, with no expr=, and
    # RuleMonkey then holds d at the XML's 1 whatever a and b are. The model
    # holds d = sqrt(2 - 5) = NaN, and that must not run at 1.
    text = Path(_fixture(data_dir, TWO + ".xml")).read_text()
    bare = re.sub(r' expr="[^"]*"', "", text)
    assert bare.count("expr=") == 0 and text.count("expr=") == 4
    xml = tmp_path / "bare.xml"
    xml.write_text(bare)
    model = bngsim.Model.from_net(_fixture(data_dir, TWO + ".net"))
    model.set_param("a", 5.0)
    with pytest.raises(bngsim.SimulationError, match="value for 'd' is NaN"):
        _run(model, str(xml))
    # At a valid point the model's d reaches RuleMonkey, which on this XML
    # holds the XML's 1 for d: at a = b = 2, d = 0, and A never decays.
    with RuleMonkeySession(str(xml)) as rm:
        rm.set_params({"a": 2.0, "b": 2.0})
        assert rm.get_parameter("d") == 1.0
    model.set_param("a", 2.0)
    model.set_param("b", 2.0)
    np.testing.assert_array_equal(_run(model, str(xml)).observables["A"], 100.0)


def test_a_session_sets_parameters_together(data_dir: Path) -> None:
    with RuleMonkeySession(_fixture(data_dir, TWO + ".xml")) as rm:
        with pytest.raises(bngsim.ParameterError, match=E_NAN):
            rm.set_param("a", -1.0)
        assert rm.get_parameter("a") == 1.0
        rm.set_params({"a": -1.0, "b": -1.0})
        assert (rm.get_parameter("d"), rm.get_parameter("e")) == (0.0, 1.0)
        rm.initialize(seed=1)
        first = rm.simulate(0.0, 1.0, 3)
        np.testing.assert_array_equal(first.observables["A"], 100.0)

        # On the live session: the pool and the clock go across, and a refusal
        # sets nothing and leaves the session running.
        rm.set_params({"a": 5.0, "b": 10.0})
        assert rm.initialized and rm.current_time == 1.0
        assert rm.get_parameter("d") == math.sqrt(5.0)
        with pytest.raises(bngsim.ParameterError, match=r"parameter 'd' .* evaluates to NaN"):
            rm.set_params({"a": 20.0, "e": 3.0})
        with pytest.raises(bngsim.ParameterError, match="Unknown parameter 'nope'"):
            rm.set_params({"a": 6.0, "nope": 1.0})
        assert (rm.get_parameter("a"), rm.get_parameter("b")) == (5.0, 10.0)
        assert rm.initialized and rm.current_time == 1.0
        second = rm.simulate(1.0, 2.0, 3)
        assert second.observables["A"][0] == first.observables["A"][-1]
        assert second.observables["A"][-1] < 100.0
