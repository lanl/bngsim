"""The exact SSA takes plain mass-action rates from a flat table.

After every firing the discrete loop recomputed each affected propensity from
its reaction record. A plain mass-action rate is a constant times one or two
counts times a volume, so a run now lays those out in a table when it starts
and updates them from there. What the table does not hold (a rate that reads a
function, a live compartment volume, a held rate) and any value that is
negative or not a number takes the old path, at its own place in the order.

The oracle is the old path itself: ``BNGSIM_SSA_NO_RATE_TABLE=1`` keeps it, and
one seed must give the same trajectory bit for bit. The runs write a row at every
firing: the time of a firing carries the last digit of every propensity, which
counts at a few output times do not show. ``rate_table_size`` says how many
reactions the last run took from the table, so a comparison that never reached
it fails instead of passing.
"""

from __future__ import annotations

import math
import random
import warnings

import bngsim
import numpy as np
import pytest
from bngsim._bngsim_core import ModelBuilder, TimeSpec

OFF = "BNGSIM_SSA_NO_RATE_TABLE"


@pytest.fixture(autouse=True)
def _plain_environment(monkeypatch):
    for flag in (
        OFF,
        "BNGSIM_SSA_NO_CODEGEN",
        "BNGSIM_SSA_PROP_CC",
        "BNGSIM_SSA_PROP_JIT",
        "BNGSIM_SSA_RECOMPUTE_ALL",
        "BNGSIM_SSA_GRAPH_LOOP",
        "BNGSIM_SSA_SELECT",
    ):
        monkeypatch.delenv(flag, raising=False)


# ── Models ────────────────────────────────────────────────────────────


def _build(species, params, reactions, functions=(), events=()):
    """species: (name, start, options); reactions: (reactants, products, rate,
    options), the species by name."""
    b = ModelBuilder()
    for name, value in params.items():
        b.add_parameter(name, value)
    index = {name: b.add_species(name, start, **kw) for name, start, kw in species}
    for name, text in functions:
        b.add_function(name, text)
    for left, right, rate, kw in reactions:
        kw = dict(kw)
        kind = kw.pop("type", "elementary")
        b.add_reaction([index[s] for s in left], [index[s] for s in right], kind, rate, **kw)
    for name, trigger, assigned in events:
        b.add_event(name, trigger, [(index[s], text) for s, text in assigned])
    return bngsim.Model(_core=b.build())


# Every shape a row or a slot can take: no reactant, one, two, two equal, three
# equal, two equal and one other, three different; a statistical factor; a fixed
# species that stays 7; a catalyst on both sides.
SHAPES = [
    ((), ("A",), "k0", {}),
    (("A",), (), "k1", {}),
    (("A", "B"), ("C",), "k2", {}),
    (("C",), ("A", "B"), "k1", {"stat_factor": 2.0}),
    (("A", "A"), ("D",), "k2", {"stat_factor": 0.5}),
    (("D",), ("A", "A"), "k3", {}),
    (("A", "A", "A"), ("E",), "k4", {}),
    (("E",), ("A", "A", "A"), "k3", {}),
    (("A", "B", "A"), ("A", "D"), "k4", {}),
    (("A", "B", "C"), ("F",), "k4", {}),
    (("F",), ("C", "B", "A"), "k3", {}),
    (("S", "B"), ("S", "A"), "k5", {}),
    (("A", "S"), ("B", "S"), "k5", {}),
    (("C", "D"), ("C", "B", "B"), "k5", {}),
]
SHAPE_PARAMS = {"k0": 6.1, "k1": 0.07, "k2": 0.013, "k3": 0.31, "k4": 0.0017, "k5": 0.021}


def _shapes(**kw):
    plain = [("A", 40.0, {}), ("B", 30.0, {}), ("C", 5.0, {}), ("D", 0.0, {}), ("E", 0.0, {})]
    fixed = [("F", 0.0, {}), ("S", 7.0, {"fixed": True})]
    return _build(plain + fixed, {**SHAPE_PARAMS, **kw}, SHAPES)


def _volumes():
    """The same network in a compartment of size 2.3, half its species held as
    amounts: a stored value is n/2.3, and an amount reads it times 2.3."""
    v = 2.3
    amounts = {"B", "D", "F"}
    counts = {"A": 40, "B": 30, "C": 5, "D": 0, "E": 0, "F": 0, "S": 7}
    species = [
        (s, n / v, {"volume_factor": v, "amount_valued": s in amounts, "fixed": s == "S"})
        for s, n in counts.items()
    ]
    reactions = [(a, b, k, {**kw, "ssa_volume_factor": v}) for a, b, k, kw in SHAPES]
    return _build(species, dict(SHAPE_PARAMS), reactions)


def _unit_amounts():
    """Amounts in a compartment of size 1, as most SBML count models are."""
    counts = {"A": 40, "B": 30, "C": 5, "D": 0, "E": 0, "F": 0, "S": 7}
    species = [
        (s, float(n), {"amount_valued": True, "fixed": s == "S"}) for s, n in counts.items()
    ]
    return _build(species, dict(SHAPE_PARAMS), SHAPES)


def _zeros():
    """A rate constant of 0, and a chain that runs out of what it starts with."""
    return _shapes(k0=0.0, k5=0.0)


def _negative():
    """A constant sink takes X below 0 and Y brings it back, over and over: the
    mass-action rates that read X turn negative, fire in reverse and turn
    positive again. N -> M runs backward throughout."""
    return _build(
        [("X", 4.0, {}), ("Y", 90.0, {}), ("Z", 3.0, {}), ("M", 40.0, {}), ("N", 60.0, {})],
        {"flux": 4.3, "k": 0.05, "back": -0.02, "kz": 0.013},
        [
            (("X",), (), "sink", {"type": "functional", "apply_species_factor": False}),
            ((), ("Y",), "flux", {}),
            (("X",), ("Y",), "k", {}),
            (("Y",), ("X",), "k", {}),
            (("X", "Z"), ("Y", "Z"), "kz", {}),
            (("N",), ("M",), "back", {}),
            (("M",), ("N",), "k", {}),
        ],
        functions=[("sink", "flux")],
    )


def _written():
    """A mass-action rate constant and a volume that functions write as B moves:
    both reactions read a function, whatever their kind says."""
    b = ModelBuilder()
    for name, value in {"a": 0.013, "k": 1.0, "V": 1.0}.items():
        b.add_parameter(name, value)
    s = [b.add_species(n, x) for n, x in (("A", 90.0), ("B", 30.0), ("C", 7.0))]
    b.add_observable("Btot", [(s[1], 1.0)])
    b.add_function("k", "a*Btot/3")
    b.add_function("V", "1+Btot/70")
    b.add_reaction([s[0]], [s[1]], "elementary", "k")
    scaled = b.add_reaction([s[1]], [s[2]], "elementary", "a")
    b.set_reaction_ssa_volume_param(scaled, 2)
    b.add_reaction([s[2], s[1]], [s[0], s[1]], "elementary", "a")
    b.add_reaction([s[1]], [s[0]], "elementary", "a", stat_factor=7.0)
    return bngsim.Model(_core=b.build())


def _mixed():
    """Rates that read a function between the mass-action ones, so the two kinds
    take turns in a firing's list."""
    b = ModelBuilder()
    for name, value in {"k1": 0.05, "k2": 0.004, "v": 6.0, "K": 25.0}.items():
        b.add_parameter(name, value)
    s = [b.add_species(n, x) for n, x in (("A", 50.0), ("B", 20.0), ("C", 0.0), ("D", 10.0))]
    b.add_observable("Atot", [(s[0], 1.0), (s[2], 2.0)])
    b.add_function("sat", "v*Atot/(K+Atot)")
    b.add_function("inh", "k1/(1+Atot/K)")
    for left, right, kind, rate in (
        ((0,), (1,), "elementary", "k1"),
        ((), (0,), "functional", "sat"),
        ((0, 1), (2,), "elementary", "k2"),
        ((2,), (0, 1), "functional", "inh"),
        ((1,), (0,), "elementary", "k1"),
        ((0, 0), (3,), "elementary", "k2"),
        ((3,), (0, 0), "functional", "inh"),
        ((3,), (), "elementary", "k1"),
        ((), (3,), "functional", "sat"),
        ((1,), (), "elementary", "k1"),
    ):
        b.add_reaction([s[i] for i in left], [s[i] for i in right], kind, rate)
    return bngsim.Model(_core=b.build())


def _events():
    """Events that move counts: one on the clock, one on a count, one that
    leaves a species on a fraction of a molecule."""
    return _build(
        [("A", 40.0, {}), ("B", 30.0, {}), ("C", 5.0, {}), ("D", 0.0, {}), ("E", 0.0, {})]
        + [("F", 0.0, {}), ("S", 7.0, {"fixed": True})],
        dict(SHAPE_PARAMS),
        SHAPES,
        events=[
            ("clock", "time() >= 3", [("A", "A + 25"), ("C", "0")]),
            ("count", "D >= 12", [("D", "D - 9"), ("B", "B + 3")]),
            ("fraction", "time() >= 7", [("B", "12.3"), ("E", "4.5")]),
        ],
    )


def _random_network(seed, nr=150, ns=24):
    """Above the size the events-free loop takes, on the sum tree."""
    rng = random.Random(seed)
    names = [f"X{i}" for i in range(ns)]
    species = [(n, float(rng.randint(0, 60)), {"fixed": i % 11 == 5}) for i, n in enumerate(names)]
    params = {f"k{j}": 10 ** rng.uniform(-3, -1) for j in range(12)}
    reactions = []
    for _ in range(nr):
        order = rng.choice([1, 1, 1, 2, 2, 2, 2, 3])
        left = tuple(rng.choices(names, k=order))
        if rng.random() < 0.25:
            left = (left[0],) * order
        # As many out as in, so nothing runs away.
        right = tuple(rng.choices(names, k=order))
        rate = f"k{rng.randrange(12)}"
        scale = {1: 1.0, 2: 0.01, 3: 0.0001}[order]
        reactions.append((left, right, rate, {"stat_factor": scale * rng.choice([1.0, 0.5, 3.0])}))
    return _build(species, params, reactions)


# (the model, how long to run it, how many of its reactions the table holds)
MODELS = {
    "shapes": (_shapes, 12.0, 14),
    "volumes": (_volumes, 12.0, 14),
    "unit_amounts": (_unit_amounts, 12.0, 14),
    "zeros": (_zeros, 12.0, 14),
    "negative": (_negative, 40.0, 6),
    "mixed": (_mixed, 20.0, 6),
    "written": (_written, 12.0, 2),
    "events": (_events, 12.0, 14),
    "network_1": (lambda: _random_network(1), 6.0, 150),
    "network_2": (lambda: _random_network(2), 6.0, 150),
}


# ── Running both ways ─────────────────────────────────────────────────


def _use_table(monkeypatch, on):
    if on:
        monkeypatch.delenv(OFF, raising=False)
    else:
        monkeypatch.setenv(OFF, "1")


def _facts(result):
    """What two runs that fired the same reactions at the same times share."""
    diag = dict(result.ssa_diagnostics)
    return (
        np.asarray(result.time),
        np.asarray(result.species),
        np.asarray(result.observables),
        np.asarray(result.expressions),
        float(result.solver_stats["n_steps"]),
        {k: v for k, v in diag.items() if k != "propensity_backend"},
    )


def _assert_same(got, want):
    for g, w in zip(_facts(got)[:4], _facts(want)[:4], strict=True):
        np.testing.assert_array_equal(g, w)
    assert _facts(got)[4:] == _facts(want)[4:]


def _run(monkeypatch, make, t_end, *, on, seed=3, codegen=False, held=None):
    _use_table(monkeypatch, on)
    sim = bngsim.Simulator(make(), method="ssa", codegen=codegen)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", bngsim.SsaBoundaryWarning)
        result = sim.run(t_span=(0.0, t_end), n_points=37, seed=seed, output_step_interval=1)
    assert sim._sim.rate_table_size() == ((held or 0) if on else 0)
    return result


@pytest.mark.parametrize("seed", [3, 4, 5])
@pytest.mark.parametrize("name", sorted(MODELS))
def test_the_table_gives_the_old_trajectory(name, seed, monkeypatch):
    make, t_end, held = MODELS[name]
    got = _run(monkeypatch, make, t_end, on=True, seed=seed, held=held)
    want = _run(monkeypatch, make, t_end, on=False, seed=seed)
    assert float(want.solver_stats["n_steps"]) > 100  # enough to tell
    _assert_same(got, want)


@pytest.mark.parametrize("name", ["shapes", "volumes", "mixed", "events"])
def test_the_flat_selection_gives_the_old_trajectory(name, monkeypatch):
    """BNGSIM_SSA_SELECT=flat keeps the propensities in an array, not the tree."""
    monkeypatch.setenv("BNGSIM_SSA_SELECT", "flat")
    make, t_end, held = MODELS[name]
    got = _run(monkeypatch, make, t_end, on=True, held=held)
    _assert_same(got, _run(monkeypatch, make, t_end, on=False))


def test_a_model_the_kernel_serves_takes_its_mass_action_from_the_table(monkeypatch):
    """The compiled kernel has a case for every mass-action rate of a model
    whose other rates read functions. The table holds those, the kernel keeps
    the rest, and the run is still the interpreter's."""
    monkeypatch.setenv("BNGSIM_SSA_GRAPH_LOOP", "1")
    monkeypatch.setenv("BNGSIM_SSA_SELECT", "flat")
    make, t_end, held = MODELS["mixed"]
    got = _run(monkeypatch, make, t_end, on=True, codegen=None, held=held)
    _assert_same(got, _run(monkeypatch, make, t_end, on=False, codegen=None))
    _assert_same(got, _run(monkeypatch, make, t_end, on=False, codegen=False))


def test_the_negative_model_goes_below_zero_and_comes_back(monkeypatch):
    """The model above does what it is there for, with the table on."""
    make, t_end, held = MODELS["negative"]
    result = _run(monkeypatch, make, t_end, on=True, held=held)
    assert result.ssa_diagnostics["n_reverse_fires"] > 10
    assert result.ssa_diagnostics["n_negative_crossings"] > 3


@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan])
def test_a_rate_that_is_no_number_is_refused_in_the_same_words(value, monkeypatch):
    def message(on):
        with pytest.raises(Exception, match="propensity of reaction") as caught:
            _run(monkeypatch, lambda: _shapes(k3=value, k0=50.0), 12.0, on=on, held=14)
        return type(caught.value), str(caught.value)

    # At the start D and E are 0: 0 times an infinity is no number there.
    assert message(True) == message(False)


def test_a_rate_that_overflows_mid_run_is_refused_in_the_same_words(monkeypatch):
    def message(on):
        # A only grows, and at 5 of them the rate is past the largest double.
        model = _build([("A", 1.0, {})], {"big": 4e307}, [(("A",), ("A", "A"), "big", {})])
        _use_table(monkeypatch, on)
        with pytest.raises(Exception, match="propensity of reaction.*is inf") as caught:
            bngsim.Simulator(model, method="ssa", codegen=False).run(
                t_span=(0.0, 1.0), n_points=3, seed=1
            )
        return type(caught.value), str(caught.value)

    assert message(True) == message(False)


# ── What a firing moves ───────────────────────────────────────────────


def _firing_model():
    """The shapes above, with counts an event leaves on fractions."""
    return _build(
        [
            (n, x, {"fixed": n == "S"})
            for n, x in zip("ABCDEFS", (40, 30, 5, 0, 0, 0, 7), strict=True)
        ],
        dict(SHAPE_PARAMS),
        SHAPES,
        events=[("fraction", "time() >= 2", [("A", "31.7"), ("B", "12.3"), ("D", "4.1")])],
    )


@pytest.mark.parametrize("name", ["whole", "fractions", "below_zero"])
def test_a_firing_moves_its_reactants_down_and_its_products_up(name):
    """Each row is one firing after the row before it. Its counts are those of
    that row with one reaction's reactants taken and its products given (or the
    reverse, at a negative rate), a molecule at a time: the same doubles."""
    if name == "below_zero":
        model, start, t_end, species = _negative(), 0.0, 40.0, "XYZMN"
        shapes = ["X>", ">Y", "X>Y", "Y>X", "XZ>YZ", "N>M", "M>N"]
        reactions = [tuple(side) for side in (s.split(">") for s in shapes)]
        fixed = ""
    else:
        model, t_end, species, fixed = _firing_model(), 12.0, "ABCDEFS", "S"
        start = 2.0 if name == "fractions" else 0.0
        reactions = [("".join(left), "".join(right)) for left, right, _, _ in SHAPES]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", bngsim.SsaBoundaryWarning)
        result = bngsim.Simulator(model, method="ssa", codegen=False).run(
            t_span=(0.0, t_end), n_points=2, seed=8, output_step_interval=1
        )
    rows = np.asarray(result.species)
    times = np.asarray(result.time)
    keep = times > start if name != "whole" else times < 2.0
    rows = rows[keep]
    assert len(rows) > 50
    if name == "fractions":
        assert not np.array_equal(rows, np.round(rows))

    def fired(row, left, right, step):
        out = dict(zip(species, row.tolist(), strict=True))
        for s in left:
            out[s] -= step * (s not in fixed)
        for s in right:
            out[s] += step * (s not in fixed)
        return tuple(out.values())

    used, crossings = set(), 0
    for before, after in zip(rows[:-1], rows[1:], strict=True):
        if np.array_equal(before, after):
            continue  # a catalyst's own firing, or the last row at t_end
        hits = {
            i
            for i, (left, right) in enumerate(reactions)
            for step in (1.0, -1.0)
            if fired(before, left, right, step) == tuple(after.tolist())
        }
        assert hits, (before, after)
        used |= hits
        crossings += int(np.sum((before >= 0) & (after < 0)))
    assert len(used) >= 5
    if name == "below_zero":
        assert crossings == result.ssa_diagnostics["n_negative_crossings"] > 3


# ── What a run must read again ────────────────────────────────────────


def test_a_parameter_set_between_runs_is_read(monkeypatch):
    def runs(on):
        _use_table(monkeypatch, on)
        model = _shapes()
        sim = bngsim.Simulator(model, method="ssa", codegen=False)
        out = [sim.run(t_span=(0.0, 8.0), n_points=17, seed=3, output_step_interval=1)]
        for change in ({"k2": 0.09, "k0": 11.0}, {"k4": 0.0, "k1": 0.3}):
            model.reset()
            for name, value in change.items():
                model.set_param(name, value)
            out.append(sim.run(t_span=(0.0, 8.0), n_points=17, seed=3, output_step_interval=1))
            assert sim._sim.rate_table_size() == (14 if on else 0)
        return out

    got, want = runs(True), runs(False)
    for g, w in zip(got, want, strict=True):
        _assert_same(g, w)
    assert not np.array_equal(np.asarray(want[0].species), np.asarray(want[1].species))
    assert not np.array_equal(np.asarray(want[1].species), np.asarray(want[2].species))


def _sized():
    """Volumes read from a compartment's size, a parameter a run can set."""
    b = ModelBuilder()
    b.add_parameter("k1", 0.05)
    b.add_parameter("k2", 0.02)
    size = b.add_parameter("V", 2.0, is_compartment_size=True)
    s = []
    for name, count, amount in (("A", 40, False), ("B", 30, True), ("C", 5, False)):
        s.append(b.add_species(name, count / 2.0, volume_factor=2.0, amount_valued=amount))
        b.set_species_volume_param(s[-1], size, float(count))
    for left, right, rate in (
        ((0,), (1,), "k1"),
        ((1,), (0,), "k1"),
        ((0, 1), (2,), "k2"),
        ((2,), (0, 1), "k1"),
        ((0, 0), (2,), "k2"),
        ((2,), (0, 0), "k1"),
    ):
        r = b.add_reaction(
            [s[i] for i in left], [s[i] for i in right], "elementary", rate, ssa_volume_factor=2.0
        )
        b.set_reaction_ssa_volume_param(r, size)
    return bngsim.Model(_core=b.build())


def test_a_volume_set_between_runs_is_read_by_a_firing():
    """What a firing changes is laid out once for a simulator. A size set after
    its first run gives the run of a simulator that never saw the old one."""

    def run(sim):
        return sim.run(t_span=(0.0, 20.0), n_points=81, seed=3, output_step_interval=1)

    used, fresh = _sized(), _sized()
    sim = bngsim.Simulator(used, method="ssa", codegen=False)
    first = run(sim)
    for model in (used, fresh):
        model.reset()
        model.set_param("V", 3.7)
    got, want = run(sim), run(bngsim.Simulator(fresh, method="ssa", codegen=False))
    _assert_same(got, want)
    assert not np.array_equal(np.asarray(first.species), np.asarray(got.species))
    counts = np.asarray(got.species) * 3.7
    np.testing.assert_allclose(counts, np.round(counts), atol=1e-9)


@pytest.mark.parametrize("change", [("k2", 0.3), ("V", 3.7)])
def test_what_a_stop_callback_sets_is_read_from_there_on(change, monkeypatch):
    def run(on, change):
        _use_table(monkeypatch, on)
        model = _sized()
        sim = bngsim.Simulator(model, method="ssa", codegen=False)

        def stop(row, t, species, observables, at_root):
            if change and row == 20:
                model._core.set_param(*change)
            return False

        times = TimeSpec()
        times.t_start, times.t_end, times.n_points = 0.0, 20.0, 81
        result = sim._sim.run(times, 3, 0.0, stop)
        assert sim._sim.rate_table_size() == (6 if on else 0)
        return np.asarray(result.species_data).reshape(81, 3)

    got, want, untouched = run(True, change), run(False, change), run(True, None)
    np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(got[:21], untouched[:21])
    assert not np.array_equal(got[21:], untouched[21:])
    # A firing divides its count by the size as it stands.
    counts = got[-1] * (3.7 if change[0] == "V" else 2.0)
    np.testing.assert_allclose(counts, np.round(counts), atol=1e-9)


def test_a_large_network_beside_a_compiled_library_reads_what_a_callback_sets(monkeypatch):
    """Above 2,000 reactions the library holds the rates that read functions
    alone, so a mass-action rate constant set part way is read from there on."""
    rng = random.Random(1)
    b = ModelBuilder()
    for j in range(4):
        b.add_parameter(f"k{j}", 0.002 * (j + 1))
    s = [b.add_species(f"X{i}", 20.0) for i in range(40)]
    b.add_observable("O", [(s[0], 1.0), (s[1], 1.0)])
    b.add_function("f", "k1/(1+O/25)")
    for r in range(2001):
        left, right = rng.sample(s, 1), rng.sample(s, 1)
        if r % 500 == 7:
            b.add_reaction(left, right, "functional", "f")
        else:
            b.add_reaction(left, right, "elementary", f"k{r % 4}")
    model = bngsim.Model(_core=b.build())

    def run(on, change):
        _use_table(monkeypatch, on)
        model.reset()
        model.set_param("k3", 0.008)
        sim = bngsim.Simulator(model, method="ssa")
        # Loads the library, where there is a compiler.
        sim.run(t_span=(0.0, 0.01), n_points=2, seed=1)
        model.reset()

        def stop(row, t, species, observables, at_root):
            if change and row == 5:
                model._core.set_param("k3", 0.5)
            return False

        times = TimeSpec()
        times.t_start, times.t_end, times.n_points = 0.0, 0.5, 21
        result = sim._sim.run(times, 3, 0.0, stop)
        assert sim._sim.rate_table_size() == (1997 if on else 0)
        return np.asarray(result.species_data).reshape(21, 40)

    got, want, untouched = run(True, True), run(False, True), run(True, False)
    np.testing.assert_array_equal(got, want)
    np.testing.assert_array_equal(got[:6], untouched[:6])
    assert not np.array_equal(got[6:], untouched[6:])


def test_threads_give_the_old_trajectories(monkeypatch):
    def runs(on, workers):
        _use_table(monkeypatch, on)
        sim = bngsim.Simulator(_volumes(), method="ssa", codegen=False)
        return sim.run_replicates(
            8, seed=21, t_span=(0.0, 8.0), n_points=17, num_processors=workers
        )

    threaded, serial, old = runs(True, 4), runs(True, 1), runs(False, 1)
    for a, b, c in zip(threaded, serial, old, strict=True):
        _assert_same(a, c)
        _assert_same(b, c)
    assert not np.array_equal(np.asarray(old[0].species), np.asarray(old[1].species))


# ── SBML: compartments, amounts and events as the loader writes them ──

COMPARTMENTS = """
compartment C = 2.5, N = 0.4;
species A in C, B in C, D in C, $S in C;
substanceOnly species P in N, Q in N;
A = 16; B = 12; D = 0; S = 2; P = 30; Q = 0;
kon = 0.05; koff = 0.2; kd = 0.1; ks = 0.03; kp = 0.02; kq = 0.3;
J1: A + B => D; C*kon*A*B;
J2: D => A + B; C*koff*D;
J3: 2 A => B; C*kd*A^2;
J4: B => 2 A; C*koff*B;
J5: $S + A => $S + B; C*ks*S*A;
J6: 2 P => Q; kp*P^2;
J7: Q => 2 P; kq*Q;
"""

EVENTS = (
    COMPARTMENTS
    + """
E1: at time >= 3: kd = kd/4;
E2: at time >= 5: A = A + 10, kon = 2*kon;
E3: at Q >= 12: Q = 2, kp = kp/2;
"""
)

# A rate in the compartment that grows is scaled by its size as it stands, which
# the table leaves out. J5 is refused there: $S makes it no plain mass action.
RESIZED = (
    "".join(row for row in COMPARTMENTS.splitlines(True) if not row.startswith("J5"))
    + """
E1: at time >= 3: C = 5;
E2: at Q >= 11: Q = 1;
"""
)

# A rate that a step in time holds between two breakpoints, beside plain mass
# action.
HELD = """
species A = 40, B = 0, D = 0;
kr = 0.2; k2 = 0.02;
k := piecewise(0.4, time > 4, 0.1);
J1: A => B; k*A;
J2: B => A; kr*B;
J3: 2 B => D; k2*B^2;
J4: D => 2 B; kr*D;
"""


def _antimony(text):
    pytest.importorskip("antimony")
    return bngsim.Model.from_antimony_string(text)


def _loaded(monkeypatch, text, t_end, *, on, change=None, codegen=False, seed=5):
    _use_table(monkeypatch, on)
    model = _antimony(text)
    sim = bngsim.Simulator(model, method="ssa", codegen=codegen)
    out = [sim.run(t_span=(0.0, t_end), n_points=41, seed=seed, output_step_interval=1)]
    held = [sim._sim.rate_table_size()]
    if change:
        model.reset()
        for name, value in change.items():
            model.set_param(name, value)
        out.append(sim.run(t_span=(0.0, t_end), n_points=41, seed=seed, output_step_interval=1))
        held.append(sim._sim.rate_table_size())
    return out, held


@pytest.mark.parametrize(
    ("text", "change"),
    [
        (COMPARTMENTS, {"C": 3.7}),
        (COMPARTMENTS, {"N": 1.0, "kon": 0.11}),
        (EVENTS, {"koff": 0.5}),
        (RESIZED, {"koff": 0.5}),
        (HELD, {"kr": 0.6}),
    ],
    ids=["compartment", "amounts", "events", "resized", "held"],
)
def test_a_loaded_model_gives_the_old_trajectory(text, change, monkeypatch):
    got, held = _loaded(monkeypatch, text, 10.0, on=True, change=change)
    want, none = _loaded(monkeypatch, text, 10.0, on=False, change=change)
    assert min(held) > 0, held
    assert none == [0, 0]
    assert min(float(w.solver_stats["n_steps"]) for w in want) > 50
    for g, w in zip(got, want, strict=True):
        _assert_same(g, w)
    assert not np.array_equal(np.asarray(want[0].species), np.asarray(want[1].species))


def test_the_kernel_and_the_table_share_a_loaded_model(monkeypatch):
    """Compiled, an event model selects from the flat array, so the interpreter
    is asked to as well."""
    monkeypatch.setenv("BNGSIM_SSA_SELECT", "flat")
    got, held = _loaded(monkeypatch, EVENTS, 10.0, on=True, codegen=None)
    want, _ = _loaded(monkeypatch, EVENTS, 10.0, on=False, codegen=None)
    assert held[0] > 0
    _assert_same(got[0], want[0])


# ── What the table leaves alone ───────────────────────────────────────


def test_psa_reaction_statistics_and_moving_rates_do_not_use_the_table(monkeypatch):
    model = _shapes()
    psa = bngsim.Simulator(model, method="psa", poplevel=10, codegen=False)
    psa.run(t_span=(0.0, 5.0), n_points=6, seed=1)
    assert psa._sim.rate_table_size() == 0

    model = _shapes()
    stats = bngsim.Simulator(model, method="ssa", codegen=False, reaction_stats=True)
    stats.run(t_span=(0.0, 5.0), n_points=6, seed=1)
    assert stats._sim.rate_table_size() == 0

    moving = _build(
        [("A", 40.0, {})],
        {"k": 0.1},
        [(("A",), (), "k", {}), ((), ("A",), "wave", {"type": "functional"})],
        functions=[("wave", "2+sin(time())")],
    )
    sim = bngsim.Simulator(moving, method="ssa", codegen=False)
    sim.run(t_span=(0.0, 5.0), n_points=6, seed=1)
    assert sim._sim.rate_table_size() == 0
