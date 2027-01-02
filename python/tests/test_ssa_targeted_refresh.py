"""SSA refreshes only what a firing moved (issue #2349).

After every firing the SSA re-evaluated every function and every observable
whenever any rate law was Functional, which is every SBML kinetic law that is
not plain mass action, and made each Functional rate depend on every species in
any observable. On the repressilator and UCH-L1 (BIOMD12, BIOMD293) that
refresh was over half the run. A rate that reads a function now depends on the
species it reads, and a firing refreshes only the observables and function
groups that an affected rate (or, with events, a trigger) reads and that the
firing could have moved: an observable over a species it changed, a group
whose value reads one, or the clock.

The oracle is the run before the change: ``BNGSIM_SSA_FULL_REFRESH=1``
restores the old dependency graph and the refresh of every slot, and the same
seed must give the same trajectory bit for bit. The function passes a run makes
show the refresh is no longer one per firing.
"""

from __future__ import annotations

import random

import bngsim
import numpy as np
import pytest

pytest.importorskip("antimony")

# A law written into a function and read divided by the compartment, as the
# SBML loader writes it (`R` read through `_vd_R`), that reads a product: the
# firing moves what the rate reads but is not one of its reactants.
DIMERISATION = """
compartment C = 2;
species P2 in C;
P2 = 0;
k1 = 0.002; k2 = 0.1;
J1: => P2; k1*(100 - 2*P2*C)*((100 - 2*P2*C) - 1)/2;
J2: P2 => ; k2*P2;
"""

# The repressilator's shape: constants set by assignment rules, Hill laws on a
# species that is not a reactant, decays on species read through constants.
REPRESSILATOR = """
species X = 0, Y = 20, Z = 0, PX = 0, PY = 0, PZ = 0;
tau_m = 2; tau_p = 10; eff = 20; KM = 40; n = 2; a = 0.5; a0 = 0.0005;
kd_m := log(2)/tau_m;
kd_p := log(2)/tau_p;
k_tl := eff/(tau_m/log(2));
a_tr := (a - a0)*60;
a0_tr := a0*60;
R1: X => ; kd_m*X;
R2: Y => ; kd_m*Y;
R3: Z => ; kd_m*Z;
R4: => PX; k_tl*X;
R5: => PY; k_tl*Y;
R6: => PZ; k_tl*Z;
R7: PX => ; kd_p*PX;
R8: PY => ; kd_p*PY;
R9: PZ => ; kd_p*PZ;
R10: => X; a0_tr + a_tr*KM^n/(KM^n + PZ^n);
R11: => Y; a0_tr + a_tr*KM^n/(KM^n + PX^n);
R12: => Z; a0_tr + a_tr*KM^n/(KM^n + PY^n);
"""

# A function read through another (a total), and a rate that reads a second
# function as well as its own reactants.
CHAIN = """
species A = 40, B = 10, C = 0;
k = 0.01; v = 5; K = 20;
tot := A + B;
frac := tot/(K + tot);
J1: A => B; k*A*frac;
J2: B => A; v*frac*B/(K + B);
J3: => C; 0.2*tot;
J4: C => ; 0.05*C;
"""

# Events: one triggered by a species a Functional rate reads, one by the
# clock, each assigning a species that a rate reads through a function.
EVENTS = """
species S = 0, P = 0, E = 5;
k = 3; kd = 0.1; kc = 0.4;
act := E/(2 + E);
J1: => S; k*act;
J2: S => P; kd*S;
J3: P => ; kc*P*act;
E1: at S >= 25: E = E/2;
E2: at time >= 30: E = 8;
E3: at P >= 20: S = S - 5;
"""

# A rate held between breakpoints: a step in time inside a law that also reads
# a species through a function (a clock group the refresh must re-read). J5
# reads that group and X, which the group does not read: a firing that moves X
# alone past the step at 10 must re-read the group on the step's new side,
# where the breakpoint's refresh left it on the old one.
STEP = """
species X = 0, Y = 5, Z = 0;
ky = 0.3;
g := piecewise(4, time > 10, 1)*Y/(3 + Y);
J1: => X; g;
J2: X => ; 0.2*X;
J3: => Y; 1;
J4: Y => ; ky*Y;
J5: => Z; g*(1 + X);
"""

# A rate that reads the clock everywhere (the continuous loop) beside static
# Functional rates whose refresh the loop's lean path now targets.
MOVING = """
species X = 0, Y = 10, Z = 0;
f := 1 + sin(time);
h := Y/(4 + Y);
J1: => X; 2*f;
J2: X => Z; 0.5*X*h;
J3: Z => Y; 0.3*Z;
J4: Y => ; 0.05*Y;
"""

# Triggers that read the clock through a function, one of them with a species:
# between two firings the triggers are looked at with the state held, and the
# look re-reads only the groups of theirs that read the clock (issue #2349).
CLOCK_TRIGGER = """
species S = 0, P = 0, E = 5;
ramp := time*E/40;
J1: => S; 2*E/(1 + E);
J2: S => P; 0.1*S;
J3: P => ; 0.2*P;
E1: at ramp >= 6: E = 1;
E2: at ramp*S >= 40: S = floor(S/2);
"""

# E1 reads only the clock, rising and falling five times in the run: after a
# window in which the probe saw no trigger move, the sweep after a firing
# leaves it out. E2 reads the clock and S, through g, so is read after every
# firing all the same.
PERIODIC = """
species S = 0, P = 0, X = 0, Y = 0;
g := S*time/50;
J1: => S; 3;
J2: S => P; 0.1*S;
J3: P => ; 0.2*P;
E1: at sin(time/2) > 0.5: X = X + 1;
E2: at g > 30: S = floor(S/2), Y = Y + 1;
"""

MODELS = {
    "clock_trigger": (CLOCK_TRIGGER, 60.0),
    "periodic": (PERIODIC, 60.0),
    "dimerisation": (DIMERISATION, 50.0),
    "repressilator": (REPRESSILATOR, 200.0),
    "chain": (CHAIN, 40.0),
    "events": (EVENTS, 60.0),
    "step": (STEP, 30.0),
    "moving": (MOVING, 20.0),
}


def _species(text, t_end, *, method="ssa", seed=7, n=4, monkeypatch, full, **kw):
    if full:
        monkeypatch.setenv("BNGSIM_SSA_FULL_REFRESH", "1")
    else:
        monkeypatch.delenv("BNGSIM_SSA_FULL_REFRESH", raising=False)
    model = bngsim.Model.from_antimony_string(text)
    sim = bngsim.Simulator(model, method=method, codegen=False, **kw)
    res = sim.run_replicates(n, seed=seed, t_span=(0.0, t_end), n_points=41)
    return np.stack([np.asarray(r.species) for r in res]), [
        float((r.solver_stats or {}).get("n_steps", 0)) for r in res
    ]


@pytest.mark.parametrize("name", sorted(MODELS))
def test_the_targeted_refresh_gives_the_full_refresh_trajectory(name, monkeypatch):
    text, t_end = MODELS[name]
    got, steps = _species(text, t_end, monkeypatch=monkeypatch, full=False)
    want, want_steps = _species(text, t_end, monkeypatch=monkeypatch, full=True)
    assert min(steps) > 50, steps  # the runs fire enough to tell
    assert steps == want_steps
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("name", ["repressilator", "chain", "events"])
def test_the_targeted_refresh_gives_the_full_refresh_trajectory_under_psa(name, monkeypatch):
    text, t_end = MODELS[name]
    got, _ = _species(text, t_end, method="psa", poplevel=50, monkeypatch=monkeypatch, full=False)
    want, _ = _species(text, t_end, method="psa", poplevel=50, monkeypatch=monkeypatch, full=True)
    np.testing.assert_array_equal(got, want)


def test_a_replaced_function_body_is_read_on_the_next_run(monkeypatch):
    """The graph is kept across runs; a function body replaced between them can
    read other species, so the graph is found again (definitions_epoch). A and B
    move apart: a graph kept from the first run would leave J2 on its first
    value of f through every firing that moves B alone."""

    def runs(full):
        if full:
            monkeypatch.setenv("BNGSIM_SSA_FULL_REFRESH", "1")
        else:
            monkeypatch.delenv("BNGSIM_SSA_FULL_REFRESH", raising=False)
        model = bngsim.Model.from_antimony_string(
            "species A = 30, B = 0, C = 0; f := 0.1*A; J1: => A; 1; J3: A => ; 0.05*A;"
            "J4: => B; 2; J5: B => ; 0.05*B; J2: => C; f; J6: C => ; 0.1*C;"
        )
        sim = bngsim.Simulator(model, method="ssa", codegen=False)
        first = sim.run(t_span=(0.0, 20.0), n_points=11, seed=3)
        assert model._core.set_function_eval_expression("f", "0.1*B")
        model.reset()
        second = sim.run(t_span=(0.0, 20.0), n_points=11, seed=4)
        return np.asarray(first.species), np.asarray(second.species)

    got = runs(False)
    want = runs(True)
    np.testing.assert_array_equal(got[0], want[0])
    np.testing.assert_array_equal(got[1], want[1])
    # The second run's J2 reads B, which starts at 0 and only J4 raises.
    assert want[1][-1, 2] > 0


def test_a_firing_does_not_refresh_every_function(monkeypatch):
    """The repressilator's 17 functions were evaluated after every firing:
    tens of thousands of passes over all of them in a run. The runs make one
    pass per output row and a handful more."""
    monkeypatch.delenv("BNGSIM_SSA_FULL_REFRESH", raising=False)
    model = bngsim.Model.from_antimony_string(REPRESSILATOR)
    sim = bngsim.Simulator(model, method="ssa", codegen=False)
    before = model._core.function_pass_count
    res = sim.run(t_span=(0.0, 200.0), n_points=21, seed=5)
    passes = model._core.function_pass_count - before
    steps = float(res.solver_stats["n_steps"])
    assert steps > 1000, steps
    assert passes < 100, (passes, steps)


REPLACEABLE = (
    "species A = 30, B = 0, C = 0; f := 0.1*A; J1: => A; 1; J3: A => ; 0.05*A;"
    "J4: => B; 2; J5: B => ; 0.05*B; J2: => C; f; J6: C => ; 0.1*C;"
)


def _set_full(monkeypatch, full):
    if full:
        monkeypatch.setenv("BNGSIM_SSA_FULL_REFRESH", "1")
    else:
        monkeypatch.delenv("BNGSIM_SSA_FULL_REFRESH", raising=False)


def _run(model, seed):
    model.reset()
    sim = bngsim.Simulator(model, method="ssa", codegen=False)
    return np.asarray(sim.run(t_span=(0.0, 20.0), n_points=11, seed=seed).species)


@pytest.mark.parametrize("changed", ["parent", "clone"])
def test_a_clone_reads_its_own_function_bodies(changed, monkeypatch):
    """What the walks found is shared with clones made before a body changes
    (issue #2349: an engine per batch row walked every function again). A body
    replaced on either side after the clone is read there and only there: a
    slot left shared would hold J2 on the old body's species through every
    firing that moves B alone."""

    def runs(full):
        _set_full(monkeypatch, full)
        parent = bngsim.Model.from_antimony_string(REPLACEABLE)
        first = _run(parent, 3)  # the walks run here, before the clone
        clone = parent.clone()
        target = parent if changed == "parent" else clone
        assert target._core.set_function_eval_expression("f", "0.1*B")
        return first, _run(parent, 4), _run(clone, 5)

    got = runs(False)
    want = runs(True)
    for g, w in zip(got, want, strict=True):
        np.testing.assert_array_equal(g, w)
    changed_run = want[1] if changed == "parent" else want[2]
    assert changed_run[-1, 2] > 0


def test_batch_rows_share_the_walks_and_keep_their_trajectories(monkeypatch):
    """Each run_batch row runs a fresh engine on a clone. The first row walks
    the functions; the rest read what it found, and every row keeps the
    trajectory the full refresh gives."""

    def rows(full):
        _set_full(monkeypatch, full)
        model = bngsim.Model.from_antimony_string(REPRESSILATOR)
        sim = bngsim.Simulator(model, method="ssa", codegen=False)
        params = [{"n": 2.0}, {"n": 2.5}, {"n": 3.0}]
        res = sim.run_batch(t_span=(0.0, 100.0), n_points=21, params=params, seed=11)
        return [np.asarray(r.species) for r in res]

    got = rows(False)
    want = rows(True)
    for g, w in zip(got, want, strict=True):
        np.testing.assert_array_equal(g, w)


def test_a_clone_reads_what_its_parent_walked(monkeypatch):
    """The walks' answers are indices, the same for every clone with the same
    definitions: a clone's engine walks nothing its parent walked already."""
    monkeypatch.delenv("BNGSIM_SSA_FULL_REFRESH", raising=False)
    parent = bngsim.Model.from_antimony_string(REPRESSILATOR)
    _ = bngsim.Simulator(parent, method="ssa", codegen=False).run(
        t_span=(0.0, 5.0), n_points=3, seed=1
    )
    assert parent._core.read_walk_count == 2  # the rates and the groups
    clones = [parent.clone() for _ in range(3)]
    for c in clones:
        c.reset()
        bngsim.Simulator(c, method="ssa", codegen=False).run(t_span=(0.0, 5.0), n_points=3, seed=2)
        assert c._core.read_walk_count == 0
    # A clone made before anything walked shares the slot its siblings fill.
    fresh = bngsim.Model.from_antimony_string(REPRESSILATOR)
    a, b = fresh.clone(), fresh.clone()
    bngsim.Simulator(a, method="ssa", codegen=False).run(t_span=(0.0, 5.0), n_points=3, seed=2)
    bngsim.Simulator(b, method="ssa", codegen=False).run(t_span=(0.0, 5.0), n_points=3, seed=2)
    assert (a._core.read_walk_count, b._core.read_walk_count) == (2, 0)


def _reading_clock(core):
    """The functions found to read the clock, but for the builder's own (each
    law it is given is written into a function `_rateN`)."""
    return {name for name in core.functions_reading_clock if not name.startswith("_rate")}


def _clock_network(seed):
    """A random network, and what reads the clock in it by how it was written."""
    rng = random.Random(seed)
    b = bngsim.ModelBuilder()
    b.add_parameter("k", 1.5)
    for name in ("A", "C"):
        b.add_species(name, 10.0)
    clocked, bodies = set(), []
    for i in range(rng.randint(2, 9)):
        name = f"f{i}"
        reads = rng.sample(bodies, rng.randint(0, min(2, len(bodies))))
        own = rng.random() < 0.25
        terms = [rng.choice(["k", "A", "k*C"]), *reads, *(["sin(time())"] if own else [])]
        b.add_function(name, " + ".join(terms))
        bodies.append(name)
        if own or clocked.intersection(reads):
            clocked.add(name)
    rates = [rng.choice([*bodies, "k"]) for _ in range(rng.randint(1, 4))]
    for law in rates:
        if law == "k":
            b.add_reaction(["A"], ["C"], rate="k")
        else:
            b.add_reaction(["A"], ["C"], law=law)
    return b.build(), clocked, bool(clocked.intersection(rates))


def test_what_reads_the_clock_is_found_through_every_definition():
    """Issue #2371: one pass answers for every function and rate. The expected
    answers come from how each network was written, not from bngsim."""
    seen = set()
    for seed in range(150):
        model, clocked, rate = _clock_network(seed)
        for core in (model._core, model.clone()._core):
            assert _reading_clock(core) == clocked, seed
            assert core.rate_laws_read_clock == rate, seed
            assert core.ssa_reads_clock == rate, seed
        seen.add((bool(clocked), rate))
    assert seen == {(False, False), (True, False), (True, True)}


def test_a_clone_asks_what_reads_the_clock_of_its_parents_walk():
    """Issue #2371: each clone's first run read every definition again, once a
    reaction. A body replaced on a clone is its own, and not its parent's."""
    b = bngsim.ModelBuilder()
    b.add_parameter("k", 1.5)
    b.add_species("A", 50.0)
    b.add_function("inner", "1 + 0.5*sin(time())")
    b.add_function("outer", "k*inner")
    b.add_reaction(["A"], [], law="outer")
    parent = b.build()
    run = {"t_span": (0.0, 1.0), "n_points": 3, "seed": 1}
    bngsim.Simulator(parent, method="ssa", codegen=False).run(**run)
    clone = parent.clone()
    bngsim.Simulator(clone, method="ssa", codegen=False).run(**run)
    assert parent._core.read_walk_count > 0
    assert clone._core.read_walk_count == 0

    assert clone._core.set_function_eval_expression("outer", "k*time()")
    assert clone._core.set_function_eval_expression("inner", "1")
    other = parent.clone()
    assert clone._core.read_walk_count == 0
    assert _reading_clock(clone._core) == {"inner", "outer"}
    assert clone._core.read_walk_count == 1
    assert _reading_clock(parent._core) == {"inner", "outer"}
    assert _reading_clock(other._core) == {"inner", "outer"}
    assert other._core.read_walk_count == 0


# A run whose rates or rate rules move between firings steps over panels, and
# looks several times inside each at what those rates, or the triggers, read.
# Each model has a function that only its rows or a static rate read.
PANELS = {
    # Two reads of the clock, one through a chain with a species in it, and a
    # static rate that reads a function.
    "clock_rates": """
species S = 5, P = 0, Q = 0;
swing := 1 + 0.5*sin(3*time);
up := 4*swing*(1 + Q/20);
sat := 3*P/(5 + P);
shown := S*P + time;
J1: => S; up;
J2: S => P; 0.3*S;
J3: P => Q; sat;
J4: Q => ; 0.2*Q;
""",
    "rate_rule": """
species S = 5, P = 0;
X = 1;
X' = 0.4*pull;
pull := 6 - X + 0.1*P;
up := 2*X/(1 + X)*3;
shown := X*S;
J1: => S; up;
J2: S => P; 0.3*S;
J3: P => ; 0.2*P;
""",
    # Triggers on the clock, on a target that moves between firings and on a
    # function no rate reads, and an event that writes what the rates read.
    "events": """
species S = 5, P = 0, n1 = 0, n2 = 0;
X = 1;
X' = 0.4*(6 - X);
up := 3*X*(1 + 0.2*sin(time));
watched := X*P + time/10;
shown := X + S;
J1: => S; up;
J2: S => P; 0.3*S;
J3: P => ; 0.2*P;
E1: at watched > 20: X = 1, n1 = n1 + 1;
E2: at 0.5 after (sin(time) > 0.5): S = S + 3, n2 = n2 + 1;
""",
    "clock_events": """
species S = 5, P = 0, n1 = 0;
up := 4*(1 + 0.5*sin(3*time));
gate := cos(2*time)*(1 + P);
J1: => S; up;
J2: S => P; 0.3*S;
J3: P => ; 0.2*P;
E1: at gate > 3: P = 0, n1 = n1 + 1;
""",
}


@pytest.mark.parametrize("method", ["ssa", "psa"])
@pytest.mark.parametrize("name", sorted(PANELS))
def test_a_panels_looks_give_the_full_refresh_run(name, method, monkeypatch):
    """Rows, functions included, and the parameters the run leaves behind."""

    def run(full):
        _set_full(monkeypatch, full)
        model = bngsim.Model.from_antimony_string(PANELS[name])
        kw = {"poplevel": 5} if method == "psa" else {}
        sim = bngsim.Simulator(model, method=method, codegen=False, **kw)
        rows, steps, passes = [], 0, model._core.function_pass_count
        for seed in range(1, 5):
            model.reset()
            res = sim.run(t_span=(0.0, 20.0), n_points=41, seed=seed)
            rows += [np.asarray(res.species), np.asarray(res.expressions)]
            rows.append(np.array([model.get_param(p) for p in model.param_names]))
            steps += int(res.solver_stats["n_steps"])
        return rows, steps, model._core.function_pass_count - passes

    got, steps, passes = run(False)
    want, want_steps, want_passes = run(True)
    assert steps == want_steps > 200
    for a, b in zip(got, want, strict=True):
        np.testing.assert_array_equal(a, b)
    if "events" in name:
        fired = np.asarray(got[0])[-1]
        assert fired[-1] > 0, fired  # the last species counts an event's firings
    # Every look was narrowed: what is left is per firing, event and row.
    assert want_passes > 4 * 4000, want_passes
    assert passes < want_passes - 4 * 4000, (passes, want_passes)


def test_a_short_run_does_not_evaluate_every_function_at_every_panel(monkeypatch):
    """A run takes at least 1000 panels however short it is, and each looked at
    every function in the model: BIOMD0000000235 (734 functions) made 8007
    passes over them, 72 ms, in a run of nothing."""
    text = "species S = 5; up := 4*(1 + sin(time)); J1: => S; up; J2: S => ; 0.3*S;"
    text += "".join(f"g{i} := S*{i} + time;" for i in range(20)) + "E1: at time > 50: S = 0;"

    def passes(full):
        _set_full(monkeypatch, full)
        model = bngsim.Model.from_antimony_string(text)
        sim = bngsim.Simulator(model, method="ssa", codegen=False)
        before = model._core.function_pass_count
        sim.run(t_span=(0.0, 1e-9), n_points=2, seed=1)
        return model._core.function_pass_count - before

    assert passes(False) < 20
    assert passes(True) >= 8000


@pytest.mark.parametrize("name", ["clock_rates", "rate_rule"])
def test_a_grid_that_ends_early_leaves_the_model_read_at_the_runs_end(name, monkeypatch):
    """The last look is then a panel's, not a row's, and reads only what the
    rates do. `shown`, which no rate reads, is left at the state the run ended
    in all the same, as `up`, which one does, is."""
    _set_full(monkeypatch, False)
    core = bngsim._bngsim_core
    times = core.TimeSpec()
    times.t_start, times.t_end, times.sample_times = 0.0, 3.0, [0.0, 0.5, 1.0]
    model = bngsim.Model.from_antimony_string(PANELS[name])
    core.SsaSimulator(model._core).run(times, 3)
    at = {s: model.get_concentration(s) for s in model.species_names}
    if name == "clock_rates":
        shown = at["S"] * at["P"] + 3.0
        up = 4 * (1 + 0.5 * np.sin(9.0)) * (1 + at["Q"] / 20)
    else:
        shown = at["X"] * at["S"]
        up = 2 * at["X"] / (1 + at["X"]) * 3
    assert at["S"] > 0
    assert model.get_param("shown") == pytest.approx(shown, rel=1e-12)
    assert model.get_param("up") == pytest.approx(up, rel=1e-12)


TABLE_RATE = """begin parameters
  1 k 0.3
  2 _up 0
end parameters
begin functions
  1 tab() tfun([0,1,2,3,4,5],[2,9,1,8,3,6],time)
  2 up() tab()*(1+0.1*B)
end functions
begin species
  1 A() 5
  2 B() 1
end species
begin reactions
  1 0 1 up
  2 1 2 k
  3 2 0 k
end reactions
begin groups
  1 A 1
  2 B 2
end groups
"""


def test_a_panel_of_a_rate_whose_reads_are_not_known_refreshes_everything(tmp_path, monkeypatch):
    """What a rate reads is not decided in a model with a table function."""
    path = tmp_path / "table.net"
    path.write_text(TABLE_RATE)

    def run(full):
        _set_full(monkeypatch, full)
        model = bngsim.Model.from_net(path)
        before = model._core.function_pass_count
        sim = bngsim.Simulator(model, method="ssa", codegen=False)
        res = sim.run(t_span=(0.0, 5.0), n_points=11, seed=2)
        return np.asarray(res.species), model._core.function_pass_count - before

    got, passes = run(False)
    want, want_passes = run(True)
    np.testing.assert_array_equal(got, want)
    assert got[-1].sum() > 10, got[-1]
    assert passes == want_passes > 4000
