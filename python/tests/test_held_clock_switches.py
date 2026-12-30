"""Switches on a counter clock on the held engine, plain runs (issue #2054).

Phase 3.7 of #1781. A counter clock (#1922: a species no reaction consumes,
made at constant rates) follows ``T(t) = T(t_start) + k·(t - t_start)`` from
where a run starts, so a switch on it is placed as a time switch is (contract
D7): the schedule (#2050) gives its crossings ahead of the run, the plan reads
each slot with the clock where it stands at the time it is read, and the run
stops on each crossing exactly and flips the branch there, whatever value the
integrated clock holds. What is checked here:

* G2, G4 on a clock: a step, a pulse, a narrow pulse, a sawtooth and a
  weakly coupled residual ``a·t - b·T`` are each integrated to their closed
  form, and the witness clock keeps ``T0 + k·t`` across each crossing;
* G6, D1: a row exactly on a clock crossing reads the switch as its condition
  gives it there, the side before it for ``Tobs > c``;
* SBML's nested piecewise, whose truth holds its value until the comparison
  inside it crosses (SBML test suite 01199, 01201 and 01204, here as models of
  the same form), on the run's end too; a switch beside another in one
  function takes none of its crossings; and the same on the time alone: a
  switch whose value only a switch inside it changes, plain and with columns;
* a crossing a few ulps before the run's end, where the probe's clock rounds
  to either side of it or to the side before it, is read past the end; a
  crossing the schedule misses on the run's last piece is still refused;
* a clock switch the schedule cannot place is refused as a time root (its
  columns are in ``test_held_clock_columns.py``);
* a clock's rate is read at the state given, where it reads a clock nothing
  makes;
* a run's plan is kept for later runs that read the same, a clock model's
  included (and one on an observable of two clocks), each such run to the
  bit as on a Simulator built for it alone;
* the run state, one round trip at a time, against the previous engine and the
  closed form, at values the model has not had: a parameter set and set
  back, ``reset()``, ``save_concentrations()``, ``set_concentration()`` on the
  clock, ``start="initial"``, a run continued from one that ended on a
  crossing and from one that ended before it, and ``rerun()``.
"""

from __future__ import annotations

import math
import warnings
from pathlib import Path
from types import SimpleNamespace

import bngsim
import numpy as np
import pytest
from bngsim import NotSupportedError, _held_engine

TIGHT = {"rtol": 1e-10, "atol": 1e-12}
EXACT = {"rtol": 1e-12, "atol": 1e-14}
# The previous engine steps across a clock crossing to its own tolerance.
TODAY = 1e-8


def _net(law: str, *, params: str = "", t0: str = "T0") -> str:
    """T is the counter clock, made at k_clock from T0; Z is made at f(); X
    decays at k2, a rate no plan reads."""
    return f"""begin parameters
    1 T0 0.5
    2 k_clock 2
    3 c 10
    4 k1 3
    5 k2 0.25
{params}end parameters
begin functions
    1 f() {law}
end functions
begin species
    1 T() {t0}
    2 Z() 0
    3 X() 1
end species
begin reactions
    1 0 1 k_clock
    2 0 2 f
    3 3 0 k2
end reactions
begin groups
    1 Tobs 1
    2 Zobs 2
    3 Xobs 3
end groups
"""


def _load(tmp_path: Path, text: str, name: str = "clock") -> bngsim.Model:
    path = tmp_path / f"{name}.net"
    path.write_text(text)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bngsim.Model.from_net(str(path))


def _sim(model: bngsim.Model, switches: str = "held", **kwargs) -> bngsim.Simulator:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return bngsim.Simulator(model, method="ode", switches=switches, **kwargs)


def _set(model: bngsim.Model, **values: float) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, value in values.items():
            model.set_param(name, value)


def _col(res, i: int) -> np.ndarray:
    return np.asarray(res.species)[:, i]


def _bytes(res) -> tuple[bytes, ...]:
    return tuple(np.ascontiguousarray(a, dtype=float).tobytes() for a in (res.time, res.species))


def _step(t, *, t_s=0.0, T_s=0.5, Z_s=0.0, c=10.0, k=2.0, k1=3.0) -> np.ndarray:
    """Z under f = if(Tobs > c, k1, 0) from (T_s, Z_s) at t_s: the clock
    passes c at t_s + (c - T_s)/k, or before the start."""
    on = max(t_s + (c - T_s) / k, t_s)
    return Z_s + k1 * np.maximum(np.asarray(t, dtype=float) - on, 0.0)


# ── Closed forms (G2, G4, G6, D1 (a)) ──────────────────────────────────────


def test_a_step_on_a_clock_is_a_stop_hit_exactly(tmp_path):
    """T = 0.5 + 2t crosses c = 10 at t = 4.75, a row: Z is 3·(t - 4.75)
    after it to rounding, the row on it reads the rate ``Tobs > c`` gives
    there, the one before the crossing (D1), and the clock keeps 0.5 + 2t
    across it."""
    res = _sim(_load(tmp_path, _net("if(Tobs>c,k1,0)"))).run(
        t_span=(0.0, 8.0), n_points=33, **TIGHT
    )
    t = np.asarray(res.time)
    np.testing.assert_allclose(_col(res, 1), _step(t), rtol=0, atol=1e-12)
    np.testing.assert_allclose(_col(res, 0), 0.5 + 2.0 * t, rtol=1e-14, atol=0)
    f = np.asarray(res.expressions["f"])
    on = int(np.flatnonzero(t == 4.75)[0])
    assert (f[on - 1], f[on], f[on + 1]) == (0.0, 0.0, 3.0)


@pytest.mark.parametrize("width", [3.0, 2e-6], ids=["wide", "narrow"])
def test_a_pulse_on_a_clock_is_integrated_exactly(tmp_path, width):
    """Z' = k1 while 4 < T < 4 + 2·width, so for ``width`` in time from
    t = 1.75. A pulse a millionth wide, between two rows 8 apart, is never
    stepped over."""
    law = "if(Tobs>4,if(Tobs<4+2*w,k1,0),0)"
    model = _load(tmp_path, _net(law, params=f"    6 w {width!r}\n"))
    res = _sim(model).run(t_span=(0.0, 8.0), n_points=33, **TIGHT)
    t = np.asarray(res.time)
    exact = 3.0 * np.clip(t - 1.75, 0.0, (4.0 + 2.0 * width - 4.0) / 2.0)
    np.testing.assert_allclose(_col(res, 1), exact, rtol=0, atol=1e-12)
    np.testing.assert_allclose(_col(res, 0), 0.5 + 2.0 * t, rtol=1e-14, atol=0)


def test_a_sawtooth_on_a_clock_is_integrated_exactly(tmp_path):
    """Z' = k1·(T mod P) with P = 3: the sawtooth drops at T = 3, 6, …, 15
    over the run, each a stop, and Z is k1/k·(F(T) - F(T0)) with
    F(U) = floor(U/P)·P²/2 + (U mod P)²/2."""
    model = _load(tmp_path, _net("k1*(Tobs-P*floor(Tobs/P))", params="    6 P 3\n"))
    res = _sim(model).run(t_span=(0.0, 8.0), n_points=33, **TIGHT)
    t = np.asarray(res.time)

    def big_f(u):
        n = np.floor(u / 3.0)
        return n * 4.5 + (u - 3.0 * n) ** 2 / 2.0

    exact = 1.5 * (big_f(0.5 + 2.0 * t) - big_f(0.5))
    # The rate is linear in time between the drops, and the run restarts
    # from a first-order step at each: Z is owed to the run's tolerance.
    np.testing.assert_allclose(_col(res, 1), exact, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("b", [0.49, 0.4999, 0.499999], ids=["1e-2", "1e-4", "1e-6"])
def test_a_weakly_coupled_residual_is_a_stop(tmp_path, b):
    """f = if(time() - b·T > c2, k1, 0) with T = 2t from 0: the residual moves
    at 1 - 2b, as slowly as 2e-6, and is a stop at t* = c2/(1 - 2b) whatever
    the coupling, where the previous engine stalls on the weakest (#1779)."""
    c2 = 0.5 * (1.0 - 2.0 * b)
    model = _load(
        tmp_path,
        _net("if(time()-b*Tobs>c2,k1,0)", params=f"    6 b {b!r}\n    7 c2 {c2!r}\n", t0="0"),
    )
    res = _sim(model).run(t_span=(0.0, 2.0), n_points=9, **TIGHT)
    t = np.asarray(res.time)
    on = c2 / (1.0 - b * 2.0)
    assert on == pytest.approx(0.5, rel=1e-9)
    np.testing.assert_allclose(_col(res, 1), 3.0 * np.maximum(t - on, 0.0), rtol=0, atol=1e-9)
    np.testing.assert_allclose(_col(res, 0), 2.0 * t, rtol=1e-14, atol=1e-15)


# ── SBML's nested piecewise (test suite 01199, 01201, 01204) ───────────────


def _ci(name: str) -> str:
    return f"<ci> {name} </ci>"


def _cn(value) -> str:
    return f"<cn> {value} </cn>"


def _apply(op: str, *args: str) -> str:
    return f"<apply><{op}/>{''.join(args)}</apply>"


def _piecewise(value: str, condition: str, otherwise: str) -> str:
    return (
        f"<piecewise><piece>{value}{condition}</piece>"
        f"<otherwise>{otherwise}</otherwise></piecewise>"
    )


def _truth(condition: str) -> str:
    """``piecewise(true, condition, false)``: a truth read off an ``if``."""
    return _piecewise("<true/>", condition, "<false/>")


def _sbml(z: str) -> str:
    """x' = 1 from 0 and y' = -2 from 2, both counter clocks; z by rule."""
    rate = (
        '<rateRule variable="{v}"><math xmlns="http://www.w3.org/1998/Math/MathML">'
        "{m}</math></rateRule>"
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
  <model id="nested">
    <listOfParameters>
      <parameter id="x" value="0" constant="false"/>
      <parameter id="y" value="2" constant="false"/>
      <parameter id="z" constant="false"/>
    </listOfParameters>
    <listOfRules>
      {rate.format(v="x", m=_cn(1))}
      {rate.format(v="y", m=_cn(-2))}
      <assignmentRule variable="z"><math xmlns="http://www.w3.org/1998/Math/MathML">
        {z}
      </math></assignmentRule>
    </listOfRules>
  </model>
</sbml>
"""


_TWO_OR_ONE = _piecewise(_cn(2), _apply("gt", _ci("y"), _cn(1.49)), _cn(1))
_NESTED = {
    # piecewise(1, piecewise(true, x >= 0.49, false), 0)
    "01199": (
        _piecewise(_cn(1), _truth(_apply("geq", _ci("x"), _cn(0.49))), _cn(0)),
        lambda t: np.where(t >= 0.49, 1.0, 0.0),
    ),
    # piecewise(piecewise(2, y > 1.49, 1), piecewise(true, x <= 0.49, false), 0)
    "01201": (
        _piecewise(_TWO_OR_ONE, _truth(_apply("leq", _ci("x"), _cn(0.49))), _cn(0)),
        lambda t: np.where(t <= 0.49, np.where(2 - 2 * t > 1.49, 2.0, 1.0), 0.0),
    ),
    # ... with piecewise(1, y > 0.49, 0) as its otherwise
    "01204": (
        _piecewise(
            _TWO_OR_ONE,
            _truth(_apply("leq", _ci("x"), _cn(0.49))),
            _piecewise(_cn(1), _apply("gt", _ci("y"), _cn(0.49)), _cn(0)),
        ),
        lambda t: np.where(
            t <= 0.49,
            np.where(2 - 2 * t > 1.49, 2.0, 1.0),
            np.where(2 - 2 * t > 0.49, 1.0, 0.0),
        ),
    ),
}


@pytest.mark.parametrize("case", sorted(_NESTED))
def test_a_truth_read_off_a_nested_piecewise_flips_where_its_comparison_crosses(case):
    """The inner piecewise is a truth whose value changes only where the
    comparison inside it crosses: the schedule places no crossing of its own
    for it, and the plan splits its stretches at the comparison's. Each row
    is the closed form, on the suite's grid, as on the previous engine."""
    z, exact = _NESTED[case]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = bngsim.Model.from_sbml_string(_sbml(z))
    table = _sim(model)._held.held.table
    assert any(s.construct == "truth" for s in table)
    assert all(s.reads == "clock" for s in table)
    runs = {}
    for switches in ("held", "live"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = bngsim.Model.from_sbml_string(_sbml(z))
        runs[switches] = _sim(model, switches).run(t_span=(0.0, 1.0), n_points=11, **TIGHT)
    held = runs["held"]
    t = np.asarray(held.time)
    np.testing.assert_allclose(np.asarray(held.expressions["z"]), exact(t), rtol=0, atol=0)
    np.testing.assert_array_equal(held.expressions["z"], runs["live"].expressions["z"])


@pytest.mark.parametrize(
    "first, second, area",
    [
        ("1,0", "-1,0", 0.0),  # true for the one double between
        ("1,2", "-2,0", 8.0),  # true throughout: 2, 1, -1
        ("1,2", "-1,0", 4.75),  # false from the second
        ("1,0", "1,0", 3.25),  # true from the first
    ],
)
def test_a_truth_flips_where_a_step_inside_it_does(tmp_path, first, second, area):
    """A truth read off a sum of two ``if``s, which step a double apart, at
    t = 4.75 and the next double. It changes at the steps that take the sum to
    or from 0, and the schedule has those as crossings of its own (issue
    #2428): with no double between the two, they are all that tells its value
    there."""
    a = 4.75
    b = math.nextafter(a, math.inf)
    law = f"if(if(Tobs>2*{a!r}+0.5,{first})+if(Tobs>2*{b!r}+0.5,{second}),k1,0)"
    model = _load(tmp_path, _net(law))
    assert [s.construct for s in _sim(model)._held.held.table].count("truth") == 1
    res = _sim(model).run(t_span=(0.0, 8.0), n_points=3, **TIGHT)
    np.testing.assert_allclose(_col(res, 1)[-1], 3.0 * area, rtol=0, atol=1e-11)


def test_a_switch_of_many_values_that_crosses_a_double_apart_is_refused(tmp_path):
    """The magnitude of the same kind of sum is no truth: between two crossings
    a double apart there is no time to read its value at."""
    a = 4.75
    b = math.nextafter(a, math.inf)
    law = f"if(abs(if(Tobs>2*{a!r}+0.5,1,0)*if(Tobs>2*{b!r}+0.5,-1,1)),k1,0)"
    with pytest.raises(NotSupportedError, match="they are a double apart") as e:
        _sim(_load(tmp_path, _net(law))).run(t_span=(0.0, 8.0), n_points=3, **TIGHT)
    assert e.value.code == "held.not_supported"


def test_a_switch_beside_another_takes_none_of_its_crossings(tmp_path):
    """Only a switch inside a slot's expression changes it where it crosses.
    Here a switch deeper in the same function, but in the other term, crosses
    at t = 4.75, a double before the first term's own crossing: the first
    term's slot is not split there, and the run goes on past both."""
    a = 4.75
    b = math.nextafter(a, math.inf)
    law = f"if(Tobs>2*{b!r}+0.5,k1,0)+if(Tobs>1,if(Tobs>2*{a!r}+0.5,1,0),0)"
    model = _load(tmp_path, _net(law))
    sim = _sim(model)
    assert [len(s.path) for s in sim._held.held.table] == [2, 2, 3]
    res = sim.run(t_span=(0.0, 8.0), n_points=33, **TIGHT)
    t = np.asarray(res.time)
    np.testing.assert_allclose(_col(res, 1), 4.0 * np.maximum(t - a, 0.0), rtol=0, atol=1e-11)


def test_a_truth_crossing_on_the_runs_end_reports_the_side_after_it():
    """``piecewise(1, piecewise(true, x >= 0.49 && x < 0.6, false), 0)``: the
    truth has no crossing of its own, and the two comparisons inside it
    cross at 0.49 and 0.6. A run ending at 0.49 reports the side after it
    there (contract D1 (a)), which holds until 0.6, not the side after 0.6."""
    inside = _apply(
        "and",
        _apply("geq", _ci("x"), _cn(0.49)),
        _apply("lt", _ci("x"), _cn(0.6)),
    )
    z = _piecewise(_cn(1), _truth(inside), _cn(0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = bngsim.Model.from_sbml_string(_sbml(z))
    sim = _sim(model)
    for span, n in (((0.0, 0.49), 8), ((0.0, 1.0), 11)):
        model.reset()
        res = sim.run(t_span=span, n_points=n, **TIGHT)
        t = np.asarray(res.time)
        exact = np.where((t >= 0.49) & (t < 0.6), 1.0, 0.0)
        np.testing.assert_array_equal(np.asarray(res.expressions["z"]), exact)
        assert exact[-1] == (1.0 if span[1] == 0.49 else 0.0)


# ── A crossing within the clock's rounding of the run's end ────────────────


@pytest.mark.parametrize(
    ("base", "ulps"),
    [
        # Both reads of the last piece read 40, the side before the crossing.
        (30.0, 1),
        (30.0, 2),
        # The two reads fall on either side of 40.
        (30.0, 3),
        # A clock far from zero: its rounding is wider than an instant of the
        # time, and the two reads fall on either side of 10040.
        (10030.0, 1),
    ],
    ids=["1 ulp", "2 ulps", "3 ulps", "far from zero"],
)
def test_a_crossing_a_few_ulps_before_the_runs_end_is_read_past_the_end(tmp_path, base, ulps):
    """A clock from ``base`` + a few ulps at rate 1 crosses ``T <= base + 10``
    a few ulps before t = 10, as ATG_model_v14's table does on a run continued
    from where another ended (from 30 + 3 ulps). The probe reads the clock at
    ``T0 + t``, rounded once more than the schedule's crossing time is. From 30
    + 3 ulps its two reads of the last piece fall on either side of 40, and the
    run was refused as a crossing the schedule missed; from 30 + 1 or 2 ulps
    both read 40, and the last row gave the rate before the crossing. The
    piece is narrower than the probes can read a side in, within one instant
    of the end, or with the clock within one instant of where it ends, so the
    plan reads the slot past the run's end instead. Z is made at k1 = 3 until
    the crossing, and the last row's rate is 0, the side after it."""
    t0 = base
    for _ in range(ulps):
        t0 = math.nextafter(t0, math.inf)
    c = base + 10.0
    crossing = c - t0
    assert crossing < 10.0
    near = 10.0 - 64 * math.ulp(10.0) < crossing
    assert near == (base == 30.0)
    switches = ("held", "live") if near else ("held",)
    runs = {}
    for sw in switches:
        model = _load(tmp_path, _net("if(Tobs<=c,k1,0)", t0=repr(t0)), sw)
        _set(model, k_clock=1.0, c=c)
        runs[sw] = _sim(model, sw).run(t_span=(0.0, 10.0), n_points=11, **TIGHT)
    t = np.asarray(runs["held"].time)
    exact = 3.0 * np.minimum(t, crossing)
    np.testing.assert_allclose(_col(runs["held"], 1), exact, rtol=0, atol=1e-11)
    assert np.asarray(runs["held"].expressions["f"])[-1] == 0.0
    if near:
        np.testing.assert_allclose(
            _col(runs["live"], 1), _col(runs["held"], 1), rtol=0, atol=TODAY
        )
        assert np.asarray(runs["live"].expressions["f"])[-1] == 0.0


@pytest.mark.parametrize(
    "on",
    [
        # The clock moves 10.5 across the floor's last piece.
        "clock",
        # No clock moves at all.
        "time",
        # The model has a clock, made at rate 0: none moves.
        "stopped clock",
    ],
)
def test_a_crossing_missed_on_the_runs_last_piece_is_still_refused(tmp_path, on):
    """Reading past the run's end is only for a last piece narrower than the
    probes can read a side in. Here the floor's slot holds two ``if``
    switches, crossing at t = 4.75 and t = 7 on the clock (at 2.5 and 7 on the
    time alone, with a clock in the model or none), and the schedule is made
    to drop every crossing after t = 5: the floor's two reads of its last
    piece, one before t = 7 and one after it, differ, and the run is refused
    by name rather than held at the later value from the first crossing on."""
    if on == "clock":
        law = "floor(if(Tobs>c,1.5,0.5)+if(Tobs>c2,1,0))*k1"
        model = _load(tmp_path, _net(law, params="    6 c2 14.5\n"))
    elif on == "time":
        law = "floor(if(time()>p,1.5,0.5)+if(time()>7,1,0))*k1"
        model = _load(tmp_path, _on_time(law))
    else:
        law = "floor(if(time()>p,1.5,0.5)+if(time()>7,1,0))*k1"
        model = _load(tmp_path, _net(law, params="    6 p 2.5\n"))
        _set(model, k_clock=0.0)
    sim = _sim(model)
    floor = [s.id for s in sim._held.held.table if s.construct == "floor"]
    assert len(floor) == 1

    class Blind:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def evaluate(self, *args, **kwargs):
            ev = self._inner.evaluate(*args, **kwargs)
            return SimpleNamespace(
                crossings=[c for c in ev.crossings if c.time <= 5.0],
                pulses=ev.pulses,
                over_budget=ev.over_budget,
                root_on_t=ev.root_on_t,
            )

    sim._held.schedule = Blind(sim._held.schedule)
    with pytest.raises(NotSupportedError) as e:
        sim.run(t_span=(0.0, 10.0), n_points=3, **TIGHT)
    assert e.value.code == "held.not_supported"
    assert f"cannot place every crossing of switch {floor[0]}" in str(e.value)


# ── A switch inside another, on the time alone ─────────────────────────────


def _on_time(law: str) -> str:
    """Z made at f(), a law on the time alone: no clock in the model."""
    return f"""begin parameters
    1 p 2.5
    2 k1 3
end parameters
begin functions
    1 f() {law}
end functions
begin species
    1 Z() 0
end species
begin reactions
    1 0 1 f
end reactions
begin groups
    1 Zobs 1
end groups
"""


@pytest.mark.parametrize(
    ("law", "exact"),
    [
        # floor's argument is 0.5, then 1.5 from t = p: f = k1, then k1 + 1.
        ("floor(if(time()>p,1.5,0.5))+k1", lambda t: 3.0 * t + np.maximum(t - 2.5, 0.0)),
        # The outer if reads the inner one as its truth.
        ("if(if(time()>p,1,0),k1,0)", lambda t: 3.0 * np.maximum(t - 2.5, 0.0)),
    ],
    ids=["floor", "truth"],
)
def test_a_switch_whose_value_only_a_switch_inside_it_changes(tmp_path, law, exact):
    """The outer switch has no crossing of its own: its value changes where
    the ``if`` inside it crosses, at t = p. The plan splits the outer slot's
    stretches there, as for SBML's nested piecewise, so each row is the
    closed form and the previous engine's to its tolerance. Before, the held
    engine read the floor's value once and held it over the whole run, and
    the truth raised a bare AssertionError."""
    runs = {}
    for switches in ("held", "live"):
        model = _load(tmp_path, _on_time(law), switches)
        runs[switches] = _sim(model, switches).run(t_span=(0.0, 8.0), n_points=17, **TIGHT)
    t = np.asarray(runs["held"].time)
    np.testing.assert_allclose(_col(runs["held"], 0), exact(t), rtol=0, atol=1e-11)
    np.testing.assert_allclose(_col(runs["live"], 0), _col(runs["held"], 0), rtol=0, atol=TODAY)


def test_columns_where_a_bend_holds_a_jump(tmp_path):
    """``max(if(t>1,1,0), if(t>p,2,0))`` jumps from 1 to 2 at t = p, where
    the max takes its second argument: the max's flip there carries the
    inner jump's τ, so dZ/dp is the closed form, -1 after p and 0 before.
    Before, the two flips at one instant disagreed, and the run was refused."""
    law = "max(if(time()>1,1,0),if(time()>p,2,0))"
    runs = {}
    for switches in ("held", "live"):
        model = _load(tmp_path, _on_time(law), switches)
        sim = _sim(model, switches, sensitivity_params=["p"])
        runs[switches] = sim.run(t_span=(0.0, 8.0), n_points=17, **TIGHT)
    held = runs["held"]
    t = np.asarray(held.time)
    z = np.where(t > 2.5, 2.0 * t - 3.5, np.maximum(t - 1.0, 0.0))
    np.testing.assert_allclose(_col(held, 0), z, rtol=0, atol=1e-11)
    dz = np.asarray(held.sensitivities)[:, 0, 0]
    np.testing.assert_allclose(dz, np.where(t >= 2.5, -1.0, 0.0), rtol=0, atol=1e-9)
    np.testing.assert_allclose(
        np.asarray(runs["live"].sensitivities)[:, 0, 0], dz, rtol=0, atol=TODAY
    )


# ── Refusals ────────────────────────────────────────────────────────────────


def test_columns_beside_a_clock_with_no_switch_on_it_are_given(tmp_path):
    """A model with a clock and a switch on the time gives its columns, Z's
    column in c the closed form -k1 after the crossing."""
    model = _load(tmp_path, _net("if(time()>c/4,k1,0)"))
    res = _sim(model, sensitivity_params=["c"]).run(t_span=(0.0, 4.0), n_points=9, **TIGHT)
    t = np.asarray(res.time)
    dz = np.asarray(res.sensitivities)[:, 1, 0]
    np.testing.assert_allclose(dz, np.where(t >= 2.5, -0.75, 0.0), rtol=0, atol=1e-9)


def test_a_clock_switch_the_schedule_cannot_place_runs_plain_and_sens(tmp_path):
    """A clock switch whose crossings have no closed form (``root_on_t``) runs
    both plain and forward-sensitivity columns via the rootfinder (#2055)."""
    model = _load(tmp_path, _net("if(sin(Tobs)+sin(1.4142135623730951*Tobs)>0.8,k1,0)"))
    held_res = _sim(model).run(t_span=(0.0, 6.0), n_points=13, **TIGHT)
    live_res = bngsim.Simulator(model, switches="live").run(
        t_span=(0.0, 6.0), n_points=13, start="initial", **TIGHT
    )
    np.testing.assert_allclose(
        np.asarray(held_res.species), np.asarray(live_res.species), rtol=1e-6, atol=1e-8
    )
    held_sens = _sim(model, sensitivity_params=["k1"]).run(
        t_span=(0.0, 6.0), n_points=13, start="initial", **TIGHT
    )
    live_sens = bngsim.Simulator(model, sensitivity_params=["k1"], switches="live").run(
        t_span=(0.0, 6.0), n_points=13, start="initial", **TIGHT
    )
    np.testing.assert_allclose(
        np.asarray(held_sens.species), np.asarray(live_sens.species), rtol=1e-6, atol=1e-8
    )
    np.testing.assert_allclose(
        np.asarray(held_sens.sensitivities),
        np.asarray(live_sens.sensitivities),
        rtol=1e-6,
        atol=1e-8,
    )


# ── Plans kept (#2059) ──────────────────────────────────────────────────────


@pytest.fixture
def worked(monkeypatch):
    """How many plans each engine works out."""
    calls: list = []
    work_out = _held_engine.HeldEngine._work_out

    def counted(self, *args, **kwargs):
        calls.append(self)
        return work_out(self, *args, **kwargs)

    monkeypatch.setattr(_held_engine.HeldEngine, "_work_out", counted)
    return lambda sim: sum(e is sim._held for e in calls)


def test_a_clock_model_keeps_its_plan_for_runs_that_read_the_same(tmp_path, worked):
    """The plan reads c, k_clock and the clock where the run starts. Runs
    moving k1 and k2, which it does not read, are given the first run's plan;
    one moving c, and one starting the clock at a new T0, work theirs out.
    Each run is, to the bit, the same run on a Simulator built for it, and
    its closed form."""
    text = _net("if(Tobs>c,k1,0)")
    model = _load(tmp_path, text, "warm")
    sim = _sim(model)
    args = {"t_span": (0.0, 8.0), "n_points": 9, "start": "initial", **EXACT}
    given: dict[str, float] = {}
    steps = [({}, 1), ({"k1": 4.5}, 1), ({"k2": 0.7}, 1), ({"c": 7.3}, 2), ({"T0": 1.9}, 3)]
    for n, (settings, plans) in enumerate(steps):
        _set(model, **settings)
        given.update(settings)
        res = sim.run(**args)
        assert worked(sim) == plans
        cold = _load(tmp_path, text, f"cold{n}")
        _set(cold, **given)
        assert _bytes(res) == _bytes(_sim(cold).run(**args))
        t = np.asarray(res.time)
        exact = _step(
            t,
            T_s=given.get("T0", 0.5),
            c=given.get("c", 10.0),
            k1=given.get("k1", 3.0),
        )
        np.testing.assert_allclose(_col(res, 1), exact, rtol=0, atol=1e-12)


_TWO_CLOCKS = """begin parameters
    1 k_a 2
    2 k_b 0.5
    3 c 10
    4 k1 3
end parameters
begin functions
    1 f() if(Tsum>c,k1,0)
end functions
begin species
    1 A() 0.5
    2 B() 0
    3 Z() 0
end species
begin reactions
    1 0 1 k_a
    2 0 2 k_b
    3 0 3 f
end reactions
begin groups
    1 Tsum 1,2
end groups
"""


def test_a_switch_on_an_observable_of_two_clocks_keeps_its_plan(tmp_path, worked):
    """Tsum = A + B, two clocks made at 2 and 0.5, passes c = 10 at
    t = (10 - 0.5)/2.5 = 3.8. Tsum is neither clock's own observable, but it
    reads clocks alone, so it is read at the run's start as they are: runs
    moving k1, which the plan does not read, keep its plan, and one moving
    k_b works its own out."""
    model = _load(tmp_path, _TWO_CLOCKS)
    sim = _sim(model)
    args = {"t_span": (0.0, 8.0), "n_points": 9, "start": "initial", **EXACT}
    for settings, plans, on, k1 in (
        ({}, 1, 3.8, 3.0),
        ({"k1": 4.5}, 1, 3.8, 4.5),
        ({"k_b": 1.0}, 2, 9.5 / 3.0, 4.5),
    ):
        _set(model, **settings)
        res = sim.run(**args)
        assert worked(sim) == plans
        t = np.asarray(res.time)
        np.testing.assert_allclose(_col(res, 2), k1 * np.maximum(t - on, 0.0), rtol=0, atol=1e-11)


_RATE_ON_A_HELD_CLOCK = """begin parameters
    1 k 2
    2 c 10
    3 k1 3
end parameters
begin functions
    1 g() k*Hobs
    2 f() if(Tobs>c,k1,0)
end functions
begin species
    1 H() 1
    2 T() 0.5
    3 Z() 0
end species
begin reactions
    1 0 2 g
    2 0 3 f
end reactions
begin groups
    1 Hobs 1
    2 Tobs 2
end groups
"""


def test_a_clock_rate_is_read_at_the_state_given(tmp_path):
    """T is made at k·H, where H is a clock nothing makes: its rate is read
    with H as the state given holds it, not as the model holds it, and the
    model's observables are left as they were. A run from H = 3 crosses
    c = 10 at (10 - 0.5)/6."""
    model = _load(tmp_path, _RATE_ON_A_HELD_CLOCK)
    sim = _sim(model)
    schedule = sim._held.schedule
    assert schedule.clock_rates(model, 0.0) == {1: 2.0}
    assert schedule.clock_rates(model, 0.0, [3.0, 0.5, 0.0]) == {1: 6.0}
    assert schedule.clock_rates(model, 0.0) == {1: 2.0}
    model.set_concentration("H()", 3.0)
    res = sim.run(**ROWS, **TIGHT)
    t = np.asarray(res.time)
    np.testing.assert_allclose(
        _col(res, 2), 3.0 * np.maximum(t - 9.5 / 6.0, 0.0), rtol=0, atol=1e-11
    )


# ── The run state, one round trip at a time ────────────────────────────────


def _both(tmp_path, steps):
    """Each of ``steps`` on a held Simulator and on the previous engine's, each on a model
    of its own: a step is called with the model and the Simulator and returns
    a result, or None."""
    out: dict[str, list] = {}
    for switches in ("held", "live"):
        model = _load(tmp_path, _net("if(Tobs>c,k1,0)"), switches)
        sim = _sim(model, switches)
        out[switches] = [r for step in steps if (r := step(model, sim)) is not None]
    return out["held"], out["live"]


def _agree(held, live, exact_z) -> None:
    """Each held run is its closed form, and the previous engine's is held's to its own
    tolerance; their times are one."""
    assert len(held) == len(live) == len(exact_z)
    for h, x, z in zip(held, live, exact_z, strict=True):
        assert _bytes(h)[0] == _bytes(x)[0]
        np.testing.assert_allclose(_col(h, 1), z(np.asarray(h.time)), rtol=0, atol=1e-11)
        np.testing.assert_allclose(
            np.asarray(x.species), np.asarray(h.species), rtol=0, atol=TODAY
        )


ROWS = {"t_span": (0.0, 8.0), "n_points": 17}


def test_a_parameter_set_and_set_back(tmp_path):
    """c is moved to 7.3, a value the model has not had, and back to 10."""

    def run_at(c):
        def step(model, sim):
            _set(model, c=c)
            return sim.run(**ROWS, start="initial", **TIGHT)

        return step

    held, live = _both(tmp_path, [run_at(7.3), run_at(10.0)])
    _agree(held, live, [lambda t: _step(t, c=7.3), lambda t: _step(t)])


def test_a_reset(tmp_path):
    """A run, a reset, and the run again: from the clock's start both times."""

    def run(model, sim):
        return sim.run(**ROWS, **TIGHT)

    def reset(model, sim):
        model.reset()

    held, live = _both(tmp_path, [run, reset, run])
    _agree(held, live, [_step, _step])
    assert _bytes(held[0]) == _bytes(held[1])


def test_save_concentrations_moves_where_start_initial_starts_the_clock(tmp_path):
    """The clock set to 3.3 and saved, then moved to 1.1: start="initial"
    runs the clock from 3.3, and its crossing is at (10 - 3.3)/2."""

    def step(model, sim):
        model.set_concentration("T()", 3.3)
        model.save_concentrations()
        model.set_concentration("T()", 1.1)
        return sim.run(**ROWS, start="initial", **TIGHT)

    held, live = _both(tmp_path, [step])
    _agree(held, live, [lambda t: _step(t, T_s=3.3)])
    assert _col(held[0], 0)[0] == 3.3


def test_set_concentration_on_the_clock(tmp_path):
    """The clock set to 2.7 between runs: the next run starts it there, and
    its crossing moves to (10 - 2.7)/2; then set past c, to 11.5, where the
    switch is on from the start."""

    def at(value):
        def step(model, sim):
            model.reset()
            model.set_concentration("T()", value)
            return sim.run(**ROWS, **TIGHT)

        return step

    held, live = _both(tmp_path, [at(2.7), at(11.5)])
    _agree(held, live, [lambda t: _step(t, T_s=2.7), lambda t: _step(t, T_s=11.5)])


def test_start_initial_after_a_run(tmp_path):
    """A run to t = 3 from a clock set to 4.4, then start="initial": the
    second run starts the clock at T0 again, not where the first ended."""

    def first(model, sim):
        model.set_concentration("T()", 4.4)
        return sim.run(t_span=(0.0, 3.0), n_points=7, **TIGHT)

    def second(model, sim):
        return sim.run(**ROWS, start="initial", **TIGHT)

    held, live = _both(tmp_path, [first, second])
    _agree(held, live, [lambda t: _step(t, T_s=4.4), _step])


def test_a_run_continued_from_one_that_ended_on_a_crossing(tmp_path):
    """A run over (0, 4.75) ends on the crossing; one from there over
    (4.75, 8) starts from the integrated clock and goes on on the branch
    after it: together they are the run over (0, 8)."""

    def first(model, sim):
        return sim.run(t_span=(0.0, 4.75), n_points=20, **TIGHT)

    def second(model, sim):
        return sim.run(t_span=(4.75, 8.0), n_points=14, **TIGHT)

    held, live = _both(tmp_path, [first, second])
    _agree(held, live, [_step, _step])
    assert _col(held[0], 1)[-1] == 0.0
    assert _col(held[1], 0)[-1] == pytest.approx(16.5, rel=1e-14)


def test_a_run_continued_from_one_that_ended_before_its_crossing(tmp_path):
    """A run over (0, 2), then one from there over (2, 8): the second follows
    the clock from where the first left it, 4.5 at t = 2, so it crosses at
    4.75 as the run over (0, 8) does, not at a time read from t = 0."""

    def first(model, sim):
        return sim.run(t_span=(0.0, 2.0), n_points=5, **TIGHT)

    def second(model, sim):
        return sim.run(t_span=(2.0, 8.0), n_points=25, **TIGHT)

    held, live = _both(tmp_path, [first, second])
    _agree(held, live, [_step, _step])


def test_rerun_makes_a_clock_run_again_on_the_held_engine(tmp_path):
    """Result.rerun() of a held run on a clock switch is the held run again,
    to the bit, at the values it ran at, though the model has moved since."""
    model = _load(tmp_path, _net("if(Tobs>c,k1,0)"))
    sim = _sim(model)
    _set(model, c=8.1, k_clock=1.7)
    first = sim.run(**ROWS, start="initial", **TIGHT)
    _set(model, c=10.0, k_clock=2.0)
    again = first.rerun()
    assert again.record["run"]["switches"] == "held"
    assert _bytes(again) == _bytes(first)
    np.testing.assert_allclose(
        _col(first, 1), _step(np.asarray(first.time), c=8.1, k=1.7), rtol=0, atol=1e-11
    )


def _two_paces(f1: int, f2: int, beats: int) -> str:
    """Z is made at f() over the first third of each beat: ``beats`` beats at f1 a minute, then
    beats at f2. Like MODEL1006230027's piecewise, f() has no value where no piece holds."""
    phase = "if(time()<=D,time()-T1*floor(time()/T1),(time()-D)-T2*floor((time()-D)/T2))"
    return f"""begin parameters
    1 f1 {f1}
    2 f2 {f2}
    3 T1 60/f1
    4 T2 60/f2
    5 D {beats}*T1
    6 k 1
end parameters
begin functions
    1 ph() {phase}
    2 T() if(time()<=D,T1,T2)
    3 f() if(ph()>=0&&ph()<T()/3,if(time()<=D,1,2),if(ph()>=T()/3&&ph()<T(),0,0/0))
end functions
begin species
    1 Z() 1
end species
begin reactions
    1 0 1 f
    2 1 0 k
end reactions
begin groups
    1 Zobs 1
end groups
"""


def _two_paces_exact(f1: int, f2: int, beats: int, t_end: float, k: float = 1.0) -> float:
    t1, t2 = 60 / f1, 60 / f2
    on = beats * t1
    edges = [e for i in range(beats) for e in ((i * t1, 1.0), (i * t1 + t1 / 3, 0.0))]
    for i in range(int((t_end - on) / t2) + 1):
        edges += [(on + i * t2, 2.0), (on + i * t2 + t2 / 3, 0.0)]
    edges = [e for e in edges if e[0] < t_end] + [(t_end, 0.0)]
    z = 1.0
    for (a, made), (b, _) in zip(edges, edges[1:], strict=False):
        z = made / k + (z - made / k) * math.exp(k * (a - b))
    return z


@pytest.mark.parametrize("f1, f2, beats", [(135, 220, 5), (60, 110, 5), (85, 40, 9)])
def test_a_beat_that_another_pace_ticks_beside_starts_on_its_first_piece(tmp_path, f1, f2, beats):
    """Where a beat starts, its phase jumps from T to 0, and ``phase >= 0`` holds on both sides.
    A beat of the other pace, whose branch is not the one in use, falls on the same instant but
    for the rounding of the two times: with no double between them, the plan took
    ``phase >= 0`` for turned there, so that no piece held, and the run was refused for a rate
    that is not a number (MODEL1006230027, 135 beats a minute and then 220; issue #2059)."""
    model = _load(tmp_path, _two_paces(f1, f2, beats))
    res = _sim(model).run(t_span=(0.0, 65.0), n_points=3, **TIGHT)
    exact = _two_paces_exact(f1, f2, beats, 65.0)
    np.testing.assert_allclose(_col(res, 0)[-1], exact, rtol=0, atol=1e-8)

    model = _load(tmp_path, _two_paces(f1, f2, beats), "column")
    res = _sim(model, sensitivity_params=["k"]).run(t_span=(0.0, 65.0), n_points=66, **TIGHT)
    h = 1e-4
    up, down = (_two_paces_exact(f1, f2, beats, 65.0, k=k) for k in (1 + h, 1 - h))
    np.testing.assert_allclose(_col(res, 0)[-1], exact, rtol=0, atol=1e-8)
    column = np.asarray(res.sensitivities)[-1, 0, 0]
    np.testing.assert_allclose(column, (up - down) / (2 * h), rtol=0, atol=1e-7)
