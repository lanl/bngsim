"""Conditions on the time whose crossings the planner cannot list, in the held engine.

The run meets such a condition as a root (contract D11), and no step is bounded by how fast it
turns: ``sin(time()^2) > 0`` crosses many times in one. So each is searched ahead of the run
(``src/held_clock.hpp``, issue #2057). Every answer here is the time a condition holds, which is
checked against the condition itself on a grid of millions of points.
"""

from __future__ import annotations

import warnings

import bngsim
import numpy as np
import pytest

T_END = 10.0
TIGHT = {"rtol": 1e-8, "atol": 1e-10, "timeout": 60.0}

_EDGES = np.linspace(0.0, T_END, 4_000_001)
_MID = 0.5 * (_EDGES[1:] + _EDGES[:-1])


def _holds(condition: str) -> np.ndarray:
    """Whether the condition holds at each point of the grid."""
    names = {"sin": np.sin, "cos": np.cos, "exp": np.exp, "floor": np.floor, "time": _MID}
    return np.asarray(eval(condition.replace("^", "**"), {"__builtins__": {}}, names))


def _time_it_holds(holds: np.ndarray) -> float:
    return T_END * float(np.mean(holds))


def _grid_error(holds: np.ndarray) -> float:
    """What the grid can be off by: a cell a crossing."""
    return T_END / holds.size * (2 + int(np.count_nonzero(holds[1:] != holds[:-1])))


def _sim(text: str, **kw) -> bngsim.Simulator:
    model = bngsim.Model.from_antimony_string(text)
    return bngsim.Simulator(model, method="ode", switches="held", **kw)


def _y(sim: bngsim.Simulator, n_points: int = 3, t_end: float = T_END) -> float:
    r = sim.run(t_span=(0.0, t_end), n_points=n_points, start="initial", **TIGHT)
    return float(r.species["Y"][-1])


def _counts(condition: str) -> str:
    return f"species Y; Y = 0; k = 1\nJ0: -> Y; piecewise(k, {condition}, 0)\n"


CONDITIONS = {
    # Ever faster.
    "chirp": "sin(time^2) > 0",
    "fast chirp": "sin(30*time^2) > 0.3",
    "exponential chirp": "sin(exp(time/2)) > 0",
    # A fast ripple on a slow wave: whether it crosses, and how often, is the ripple's doing.
    "ripple": "sin(3*time) + 0.01*sin(700*time) > 1.0",
    "ripple through a crossing": "cos(time) + 0.001*cos(5000*time) > 0.5",
    "ripple at the crest": "sin(time) + 0.02*sin(50*time) > 0.99",
    "ripple over the crest": "sin(time) + 0.05*sin(200*time) > 1.03",
    # Its period fits any even spacing of the places, and one that goes by the golden ratio.
    "ripple in step": "0.2038*cos(2.165*time) + 0.7223*sin(764.8*time + 4.492) > 0.519329",
    # Shorter than any step the run would take of itself.
    "pulse": "1.03*sin(1.147*time + 4.921) + 0.3481*exp(-(time - 6.439)^2*19100) > -0.0569211",
    "jumps": "0.6805*sin(0.3033*time^2 + 4.184) + 0.025*(time - 2.329*floor(time/2.7))"
    " + 0.07921*cos(243.1*time) > -0.20473",
    # Touches the level, and only just.
    "short window": "sin(0.7*time) > 0.9999999",
}


@pytest.mark.parametrize("columns", [[], ["k"]], ids=["plain", "columns"])
@pytest.mark.parametrize("condition", CONDITIONS.values(), ids=CONDITIONS.keys())
def test_every_crossing_is_found(condition, columns):
    holds = _holds(condition)
    sim = _sim(_counts(condition), **({"sensitivity_params": columns} if columns else {}))
    assert _y(sim) == pytest.approx(_time_it_holds(holds), abs=_grid_error(holds) + 1e-7)


@pytest.mark.parametrize("part", [200, 1000, 2000])
def test_a_pulse_of_a_two_thousandth_of_the_run_is_found(part):
    """Seven minutes in ten days. A pulse's width away it is 0 to the last digit, and
    nothing in the slow wave tells that it is there."""
    half = T_END / part / 2.0
    for middle in (0.77, 1.234567, 3.7, 4.4321, 5.55, 6.439, 7.77, 9.1):
        condition = f"exp(-((time - {middle})/{half!r})^8) + 0.1*sin(time) > 0.4"
        holds = _holds(condition)
        assert _y(_sim(_counts(condition))) == pytest.approx(
            _time_it_holds(holds), abs=_grid_error(holds) + 1e-7
        )


def test_the_rows_of_a_run_move_no_crossing():
    sim = _sim(_counts(CONDITIONS["ripple"]))
    assert _y(sim, n_points=2) == _y(sim, n_points=1001)


def test_a_run_that_ends_sooner_agrees_as_far_as_it_goes():
    sim = _sim(_counts(CONDITIONS["chirp"]))
    whole = sim.run(t_span=(0.0, T_END), n_points=11, start="initial", **TIGHT)
    for k in (1, 4, 7):
        assert _y(sim, t_end=float(k)) == pytest.approx(whole.species["Y"][k], rel=1e-9)


def test_a_condition_whose_level_an_event_moves_is_looked_at_again():
    text = (
        "species Y; Y = 0; level = 0.9\n"
        "J0: -> Y; piecewise(1, sin(time^2) > level, 0)\n"
        "E1: at (time >= 4): level = -0.5\n"
    )
    holds = np.where(_MID < 4.0, _holds("sin(time^2) > 0.9"), _holds("sin(time^2) > -0.5"))
    assert _y(_sim(text)) == pytest.approx(_time_it_holds(holds), abs=_grid_error(holds) + 1e-7)


def test_a_condition_whose_level_another_switch_moves_is_looked_at_again():
    text = (
        "species Y; Y = 0\n"
        "level := piecewise(0.8, sin(time^2) > 0.1, -0.8)\n"
        "J0: -> Y; piecewise(1, cos(1.3*time^2) > level, 0)\n"
    )
    level = np.where(_holds("sin(time^2) > 0.1"), 0.8, -0.8)
    holds = _holds("cos(1.3*time^2)") > level
    assert _y(_sim(text)) == pytest.approx(_time_it_holds(holds), abs=_grid_error(holds) + 1e-7)


def test_many_conditions_at_once_each_keep_their_own_crossings():
    n = 12
    conditions = [f"sin({0.5 + 0.13 * i}*time^2) + 0.3*cos({3 + i}*time) > 0.2" for i in range(n)]
    text = "species " + ", ".join(f"Y{i}" for i in range(n)) + "\n"
    text += "\n".join(f"Y{i} = 0" for i in range(n)) + "\n"
    text += "\n".join(f"J{i}: -> Y{i}; piecewise(1, {c}, 0)" for i, c in enumerate(conditions))
    r = _sim(text).run(t_span=(0.0, T_END), n_points=3, **TIGHT)
    for i, condition in enumerate(conditions):
        holds = _holds(condition)
        assert r.species[f"Y{i}"][-1] == pytest.approx(
            _time_it_holds(holds), abs=_grid_error(holds) + 1e-7
        )


def test_an_event_on_such_a_condition_fires_at_every_rise():
    text = "species N; N = 0\nE1: at (sin(3*time) + 0.1*sin(100*time) > 1.0): N = N + 1\n"
    holds = _holds("sin(3*time) + 0.1*sin(100*time) > 1.0")
    r = _sim(text).run(t_span=(0.0, T_END), n_points=3, **TIGHT)
    assert r.species["N"][-1] == np.count_nonzero(holds[1:] & ~holds[:-1])


@pytest.mark.parametrize("seed", range(40))
def test_random_conditions(seed):
    """A slow wave with up to two terms of any kind on it, at a level it goes through."""
    rng = np.random.default_rng(seed)

    def between(lo, hi):
        return float(f"{np.exp(rng.uniform(np.log(lo), np.log(hi))):.4g}")

    def term(size, speeds):
        a, w, p = between(*size), between(*speeds), round(rng.uniform(0, 6), 3)
        kinds = [f"{a}*sin({w}*time + {p})", f"{a}*sin({w}*time)^3", f"{a}*cos({w}*time)"]
        if speeds[1] > 10:
            c = round(rng.uniform(1, 9), 3)
            kinds += [
                f"{a}*exp(-(time - {c})^2*{between(10, 1e5)})",
                f"{a}*sin({between(1, 20)}*time^2 + {p})",
                f"{a}*floor({between(0.3, 4)}*time)*0.2",
            ]
        return kinds[rng.integers(len(kinds))]

    terms = [term((0.2, 3), (0.2, 6))]
    terms += [term((0.003, 1), (5, 800)) for _ in range(rng.integers(0, 3))]
    wave = " + ".join(terms)
    level = float(f"{np.quantile(_holds(wave)[::100], rng.uniform(0.02, 0.98)):.6g}")
    condition = f"{wave} > {level}"
    holds = _holds(condition)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        y = _y(_sim(_counts(condition)))
    assert y == pytest.approx(_time_it_holds(holds), abs=_grid_error(holds) + 1e-6), condition
