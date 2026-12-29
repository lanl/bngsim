"""An event that puts its own trigger back on the threshold, where the flow makes it true again at
once (#2060, contract G10). ``at (N > 3): N = 3`` with N growing fires without end at one instant.
The held engine fired it once and let N grow past 3. Now it refuses the run.
"""

from __future__ import annotations

import math
from pathlib import Path

import bngsim
import numpy as np
import pytest

EVENT_MODELS = Path(__file__).resolve().parents[2] / "benchmarks" / "sbml_events"

LEFT_BEHIND = {
    "a cap": ("species N = 1; N' = N; E: at (N > 3): N = 3;", 2.0),
    "a cap that counts": ("species N = 1, F = 0; N' = N; E: at (N > 3): N = 3, F = F + 1;", 2.0),
    "a cap a hair below": ("species N = 1; N' = N; E: at (N > 3): N = 3 - 1e-9;", 2.0),
    "a cap on a reaction": ("species N = 1; -> N; 0.7*N; E: at (N > 3): N = 3;", 2.0),
    "a floor": ("species N = 1; N' = -1; E: at (N < 0): N = 0;", 2.0),
    "a clock": ("species N = 0; N' = 1; E: at (N > 1): N = 1;", 2.0),
    "from the start": ("species N = 3; N' = N; E: at (N > 3): N = 3;", 1.0),
    "a cap that falls": (
        "species N = 1, K = 5; K' = -K; N' = 1; E: at (N > K): N = K;",
        3.0,
    ),
    "a cap that falls on a species at rest": (
        "species N = 1, K = 2; K' = -K; E: at (N > K): N = K;",
        3.0,
    ),
    "a clock set past its cap": (
        "species N = 1.95; N' = 0.1; S: at (time >= 1): N = 5; E: at (N > 2): N = 2;",
        4.0,
    ),
    "a flow that turns": ("species N = 1; N' = 2 - time; E: at (N > 2): N = 2;", 2.0),
    "a little past it": ("species N = 1; N' = N; E: at (N > 3): N = 3;", math.log(3.01)),
}


@pytest.mark.parametrize("n_rows", [2, 2001])
@pytest.mark.parametrize("name", LEFT_BEHIND)
def test_a_limit_that_an_event_cannot_hold_is_refused(name: str, n_rows: int) -> None:
    text, end = LEFT_BEHIND[name]
    sim = bngsim.Simulator(bngsim.Model.from_antimony_string(text), switches="held")
    with pytest.raises(bngsim.SimulationError, match="Zeno behaviour") as refused:
        sim.run((0.0, end), n_rows, rtol=1e-6, atol=1e-9, timeout=20)
    assert "'E'" in str(refused.value) and "'N'" in str(refused.value)


def test_it_is_refused_in_the_next_leg_too() -> None:
    """The leg that fires the event ends with N at 3, within the tolerances of the cap."""
    model = bngsim.Model.from_antimony_string("species N = 1; N' = N; E: at (N > 3): N = 3;")
    sim = bngsim.Simulator(model, switches="held")
    sim.run((0.0, math.log(3.0) + 1e-8), 2, timeout=20)
    with pytest.raises(bngsim.SimulationError, match="Zeno behaviour"):
        sim.run_until(2.0)


GO_ON = {
    # The trigger is false after each of these for a time, or for good, or was never made false.
    "set to what it is": ("N' = N; E: at (N > 3): F = F + 1, N = N;", 1, math.exp(2)),
    "kept above 0": (
        "N' = N; E: at (N > 3): F = F + 1, N = piecewise(N, N > 0, 0);",
        1,
        math.exp(2),
    ),
    "halved": ("N' = N; E: at (N > 3): F = F + 1, N = N/2;", 2, math.exp(2) / 4),
    "turned round": (
        "species g = 1; N' = g*N; E: at (N > 3): F = F + 1, N = 3, g = -1;",
        1,
        9 * math.exp(-2),
    ),
    "stopped": ("species g = 1; N' = g*N; E: at (N > 3): F = F + 1, N = 3, g = 0;", 1, 3.0),
    "true on it": ("N' = N; E: at (N >= 3): F = F + 1, N = 3;", 1, math.exp(2)),
    "a timer": ("N' = 4; E: at (N > 3): F = F + 1, N = 0;", 2, 3.0),
    "a timer set to what it is": ("N' = 2; E: at (N > 3): F = F + 1, N = N;", 1, 5.0),
}


@pytest.mark.parametrize("name", GO_ON)
def test_one_that_does_not_undo_it_goes_on(name: str) -> None:
    law, fires, want = GO_ON[name]
    model = bngsim.Model.from_antimony_string("species N = 1, F = 0; " + law)
    got = bngsim.Simulator(model, switches="held").run(
        (0.0, 2.0), 3, rtol=1e-9, atol=1e-12, timeout=20
    )
    last = dict(zip(got.species_names, np.asarray(got.species)[-1], strict=True))
    assert last["F"] == fires
    assert last["N"] == pytest.approx(want, rel=1e-7)


def test_an_event_that_keeps_a_decayed_species_at_0() -> None:
    """A virus load that has decayed from 2e5 to 0 falls below 0 by the solver's error alone."""
    path = EVENT_MODELS / "MODEL2202230002.xml"
    sim = bngsim.Simulator(bngsim.Model.from_sbml(str(path)), switches="held")
    got = sim.run((0.0, 800.0), 81, rtol=1e-9, atol=1e-12, timeout=60)
    load = np.asarray(got.species)[:, list(got.species_names).index("V_tratamento")]
    assert load.max() > 1e5
    assert load.min() > -1e-3


def test_a_cap_overrun_by_a_few_hundred_tolerances_goes_on() -> None:
    """N = 1 + 2.001*sin(t) is past 3 by 0.001 at most, 333 of its tolerances, and then falls."""
    text = "species N = 1; N' = 2.001*cos(time); E: at (N > 3): N = 3;"
    sim = bngsim.Simulator(bngsim.Model.from_antimony_string(text), switches="held")
    got = sim.run((0.0, 3.0), 3001, rtol=1e-6, atol=1e-9, timeout=20)
    assert np.asarray(got.species)[-1, 0] == pytest.approx(1 + 2.001 * np.sin(3.0), abs=2e-3)


def test_one_draw_for_one_execution() -> None:
    """The event reads what it assigns a little past its crossing too, with the same draw."""
    ends = []
    for threshold in ("1.7", "2.2", "2.7", "3", "3.1", "3.3", "4.1"):
        b = bngsim.ModelBuilder()
        b.add_species("N", 1.0)
        b.add_species("a", 0.0)
        b.add_reaction([], ["N"], rate="0.5*N")
        b.add_event(f"N > {threshold}", {"a": "a + distrib_normal(0, 1)"}, name="E")
        b.add_event("N > 5", {"a": "a + 10*distrib_normal(0, 1)"}, name="L")
        got = bngsim.Simulator(b.build(), switches="held").run((0.0, 5.0), 2, seed=7, timeout=20)
        ends.append(float(np.asarray(got.species)[-1, 1]))
    assert ends[0] != 0.0
    assert ends == [ends[0]] * len(ends)
