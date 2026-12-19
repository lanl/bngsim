"""GH #1062: NFsim runs a function with an argument that reads a changing observable outside it.

In ``fA(x) = k*(1+AC(x))*(1+0.01*MAB)`` the ``AC(x)`` term follows the molecule
and ``MAB`` is read outside the argument. NFsim used to evaluate such a function
again only on the complexes a reaction produced, so on every other molecule the
``MAB`` term kept the value it had at that molecule's last event
(RuleWorld/nfsim#104): on ``tests/data/nfsim/local_function_outside_observable``
AB at t = 10 was 50.1 against 55.6 for the network under SSA, with no error, and
bngsim refused such a read on NFsim. Upstream's fix, which the refresh to
1c45c85 brought in (GH #519), left two shapes stale, and
bngsim/carry-local-function-refresh covers them:

* a function tagged on a type its observables do not count
  (``local_function_tag_type_not_observed``: C1 at t = 50 was 38.9 against 49.5);
* a composite rate law whose global function or table counter reads an
  observable (``fB(x)*g()``, ``fB(x)*tfun(..., MAB)``, ``fB(x)*tf()``).

Since v2.0.2 NFsim reads a function that calls another, and
bngsim/carry-nested-function-refresh follows the calls: ``fB(x)*c()`` with
``c() = 2*g()``, and ``h(x)*g()`` with ``h(x) = 2*fB(x)``, kept stale values too.

bngsim/carry-local-function-refresh-trigger walks the values again only when a
count they read has moved, as upstream's walk at every firing cost minutes. It
walks too where a value was taken at a count that then went back: a firing puts
its products back into their reactions before it tops a fixed species back up
(``local_function_fixed_species_rate``: C1 at t = 100 was 68.9 against 17.9),
and a snapshot restore recounts observables without noting it.

NFsim also evaluated no local function on a molecule added after setup, by a
rule that creates it, by the fixed-species top-up or by a session edit, unless a
firing happened to reach its complex, so a rule whose rate reads one never fired
on it (bngsim/carry-new-molecule-local-functions).

Each test runs NFsim against BioNetGen's network under SSA, or against
RuleMonkey where a session edits counts, which runs all of these as the network
does. NFsim refuses a local function that reads a table of time, and one that
gives a reactant a negative rate.
"""

from __future__ import annotations

import time
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import SimulationError

pytestmark = pytest.mark.skipif(
    not getattr(bngsim, "HAS_NFSIM", False),
    reason="NFsim not compiled in",
)

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"
SEEDS = range(1, 41)
Z_MAX = 4.5

# (NFsim's XML, the network it is checked against, end time, observable)
AGREE = [
    # RuleWorld/nfsim#104's model: AB was 50.1 against 55.6 at t = 10.
    ("local_function_outside_observable", "local_function_outside_observable", 10, "AB"),
    # The same, tagged on the molecule (A%x): read with molecule scope.
    (
        "local_function_outside_observable_molecule_tag",
        "local_function_outside_observable_molecule_tag",
        10,
        "AB",
    ),
    # The outside term read through a Species observable.
    (
        "local_function_outside_species_observable",
        "local_function_outside_species_observable",
        10,
        "AB",
    ),
    # SpSrc: Src is named in no rule, but A(d)+A(d) merges the complexes that hold it.
    ("local_function_species_merge", "local_function_species_merge", 10, "AB"),
    # Xtot = X(): no rule adds or deletes an X, but $X is topped back up.
    ("local_function_fixed_species_total", "local_function_fixed_species_total", 10, "AX"),
    # Atot = A(), which no rule changes.
    ("local_function_conserved_total", "local_function_conserved_total", 10, "AB"),
    # fB(x)*g(), g() = 1+0.01*MAB: BNG2.pl writes _rateLaw1(x), which calls g().
    ("rate_law_local_times_global", "rate_law_local_times_global", 10, "AB"),
    # fB(x)*tfun(..., MAB), the counter kept only in ctrName, and the same table
    # named, fB(x)*tf(). Their networks hold the table in a constant parameter,
    # which no network can load; AC(x) is 1 on every A, so the global
    # 2*k*tfun(..., MAB) is the same rate.
    ("rate_law_table_function_counter", "rate_law_table_function_counter_global", 10, "AB"),
    ("rate_law_named_table_counter", "rate_law_table_function_counter_global", 10, "AB"),
    # Since v2.0.2 NFsim reads a function that calls another. fB(x)*c() reads
    # MAB through c() = 2*g(), and h(x)*g() reaches its local function through
    # h(x) = 2*fB(x): both were 49.8 against 55.5 at t = 10 before
    # bngsim/carry-nested-function-refresh. h(x) = fB(x)*g() as the whole rate
    # law marks its own local function.
    ("rate_law_local_times_nested_global", "rate_law_local_times_nested_global", 10, "AB"),
    ("rate_law_nested_local_times_global", "rate_law_nested_local_times_global", 10, "AB"),
    ("rate_law_nested_local_reads_global", "rate_law_nested_local_reads_global", 10, "AB"),
    # Tagged on C, which no observable of fC counts and which never meets an A
    # or a B: C1 was 38.9 against 49.5 at t = 50 before the carry.
    ("local_function_tag_type_not_observed", "local_function_tag_type_not_observed", 50, "C1"),
    (
        "local_function_tag_type_not_observed_molecule",
        "local_function_tag_type_not_observed_molecule",
        50,
        "C1",
    ),
    # C binds A, so complexes with an A and without one mix.
    ("local_function_tag_mixed_complexes", "local_function_tag_mixed_complexes", 50, "C1"),
    # f(x) = k*(Aon + Aon(x)) reads Aon bare and through the tag: the network
    # reads the bare one system-wide (RuleMonkey reads both at the molecule, and
    # bngsim refuses it there).
    ("mixed_scope_observable", "mixed_scope_observable", 1, "Aon"),
    # 0 -> C(s~0) creates the C's fC is tagged on: none turned over (C1 0.0
    # against 21.8 at t = 10), as NFsim gave them no value of fC.
    ("local_function_created_molecule", "local_function_created_molecule", 10, "C1"),
    # $C(a) is topped back up after each C binds an A, with the same gap: only
    # the 100 seeded C's ever bound.
    ("local_function_fixed_species_top_up", "local_function_fixed_species_top_up", 20, "AC"),
    # g() reads the fixed Xtot beside fC(x). A firing that takes an X put C
    # back into its reactions at Xtot = 49 (g() = 11) before it topped X back up,
    # and the refresh, finding Xtot where it left it, kept that rate: C1 was
    # 68.9 against 17.9 at t = 100. Then the same with fC reading Xtot, tagged on
    # the molecule, which NFsim evaluates afresh for each rate.
    ("local_function_fixed_species_rate", "local_function_fixed_species_rate", 100, "C1"),
    (
        "local_function_fixed_species_rate_molecule",
        "local_function_fixed_species_rate_molecule",
        100,
        "C1",
    ),
    # 2*(Xtot-49.5) is 1 at every state and -1 at Xtot = 49 (and below), where
    # setup and a firing take a rate before the counts settle. NFsim refuses a
    # negative rate only once they have, so these run: read in fC tagged on the
    # molecule (setup counts C before X), and in g() beside fC(x).
    (
        "local_function_rate_negative_between_counts",
        "local_function_rate_negative_between_counts",
        100,
        "C1",
    ),
    (
        "local_function_rate_negative_before_top_up",
        "local_function_rate_negative_before_top_up",
        100,
        "C1",
    ),
]


def _column(result, name: str) -> float:
    return float(np.asarray(result.observables)[-1, list(result.observable_names).index(name)])


def _z(a: list[float], b: list[float]) -> float:
    x, y = np.array(a), np.array(b)
    se = np.sqrt(x.var(ddof=1) / len(x) + y.var(ddof=1) / len(y))
    return float((x.mean() - y.mean()) / se) if se else 0.0


def _ssa(net: str, t_end: float, obs: str) -> list[float]:
    return [
        # A fresh Model each time: run() writes its final state back into it.
        _column(
            bngsim.Simulator(bngsim.Model.from_net(str(DATA / f"{net}.net")), method="ssa").run(
                t_span=(0, t_end), n_points=2, seed=seed
            ),
            obs,
        )
        for seed in SEEDS
    ]


@pytest.mark.parametrize("xml, net, t_end, obs", AGREE, ids=[c[0] for c in AGREE])
def test_nfsim_agrees_with_the_network(xml, net, t_end, obs):
    nf = []
    for seed in SEEDS:
        with bngsim.NfsimSession(str(DATA / f"{xml}.xml")) as s:
            s.initialize(seed=seed)
            nf.append(_column(s.simulate(0, t_end, n_points=2), obs))
    ssa = _ssa(net, t_end, obs)
    z = _z(nf, ssa)
    assert abs(z) < Z_MAX, (np.mean(nf), np.mean(ssa), z)


def test_a_restore_takes_the_counts_again():
    # fC reads Dimer, a Species observable, outside its argument, and the two S
    # dimerize, taking it from 0 to 1. A restore to t = 0 counted Dimer back at 0
    # without noting the change, and the refresh, which still had it at 1, took
    # the next dimerization as none: C1 ten time units after the restore was 0.2
    # against 314.
    name = "local_function_species_observable_restore"
    nf = []
    for seed in SEEDS:
        with bngsim.NfsimSession(str(DATA / f"{name}.xml")) as s:
            s.initialize(seed=seed)
            s.save_concentrations("start")
            s.simulate(0, 10, n_points=2)
            s.restore_concentrations("start")
            nf.append(_column(s.simulate(10, 20, n_points=2), "C1"))
    ssa = _ssa(name, 10, "C1")
    z = _z(nf, ssa)
    assert abs(z) < Z_MAX, (np.mean(nf), np.mean(ssa), z)


def test_the_simulator_runs_one():
    xml = DATA / "local_function_outside_observable.xml"
    m = bngsim.Model.from_net(str(DATA / "local_function_outside_observable.net"))
    r = bngsim.Simulator(m, method="nf", xml_path=str(xml)).run(t_span=(0, 10), n_points=3, seed=1)
    assert np.asarray(r.observables).shape == (3, 3)


def _add_then_remove(s):
    s.add_molecules("A", 1000)
    s.remove_species("A(b,c)", 1000)


EDITS = [
    # fA(x) reads Atot = A(), which no rule changes, so only an edit moves it
    # and the factor Atot/50 every A's rate carries. NfsimSession refused these
    # edits while NFsim kept that factor stale on the molecules it left alone.
    ("local_function_conserved_total", "AB", lambda s: s.add_molecules("A", 100)),
    ("local_function_conserved_total", "AB", lambda s: s.remove_species("A(b,c)", 20)),
    # Each new A takes fA at the Atot it is counted at, up to 1100, and the
    # removal brings Atot back to where the last refresh saw it, so the refresh
    # has to walk anyway. Before an edit gave each new A a value of fA, AB at
    # t = 10 was 41.8 here against 59.4 on RuleMonkey.
    ("local_function_conserved_total", "AB", _add_then_remove),
    # No count fC reads changes, so no refresh reaches the new C's.
    ("local_function_created_molecule", "C1", lambda s: s.add_species("C(s~0)", 100)),
]


@pytest.mark.parametrize(
    "xml, obs, edit",
    EDITS,
    ids=["add_molecules", "remove_species", "add_then_remove", "add_species_holding_a_value"],
)
def test_a_session_edit_agrees_with_rulemonkey(xml, obs, edit):
    path = str(DATA / f"{xml}.xml")

    def run(session_type, seed):
        with session_type(path) as s:
            s.initialize(seed=seed)
            s.simulate(0, 5, n_points=2)
            edit(s)
            return _column(s.simulate(5, 10, n_points=2), obs)

    nf = [run(bngsim.NfsimSession, seed) for seed in SEEDS]
    rm = [run(bngsim.RuleMonkeySession, seed) for seed in SEEDS]
    z = _z(nf, rm)
    assert abs(z) < Z_MAX, (np.mean(nf), np.mean(rm), z)


def test_the_refresh_waits_for_a_count_the_local_function_reads():
    # fA(x) reads a total no rule changes, and the unbinding rate gU() reads
    # MAB, which every event changes. NFsim evaluates fA again on all 10000 A's
    # only when a count fA reads moves: walking them at every firing, as
    # ruleworld/nfsim#104's fix did, took 24.3 s to t = 1, against 0.02 s.
    with bngsim.NfsimSession(str(DATA / "local_function_constant_total_busy_global.xml")) as s:
        s.initialize(seed=1)
        start = time.perf_counter()
        r = s.simulate(0, 1, n_points=2)
        elapsed = time.perf_counter() - start
    assert _column(r, "AB") > 2000
    assert elapsed < 5.0, elapsed


def test_nfsim_refuses_a_local_function_that_gives_a_negative_rate():
    # fA(x) = k*(1+AC(x))*(20-MAB) is negative once a second binding rule takes
    # MAB past 20. NFsim summed it into the rule's rate as it was, and once the
    # total propensity fell to zero or below the run jumped to its end with no
    # error: AB held at 21 to t = 20, with no unbinding. (The AGREE cases
    # local_function_rate_negative_* are negative only between settled counts,
    # and run.)
    with bngsim.NfsimSession(str(DATA / "local_function_negative_rate.xml")) as s:
        s.initialize(seed=1)
        with pytest.raises(SimulationError) as err:
            s.simulate(0, 20, n_points=3)
    msg = " ".join(str(err.value).split())
    assert "ReactionRule _R1 has rate law _rateLaw1 = -" in msg, msg
    assert "on one of its reactants at time" in msg, msg
    assert "and a rate cannot be negative" in msg, msg


def test_a_write_that_makes_a_local_rate_negative_is_refused_at_the_write(tmp_path):
    # The counts are settled after a set_param or an edit, so a rate either
    # makes negative is refused there, not at the next simulate(), which would
    # name the wrong call.
    with bngsim.NfsimSession(str(DATA / "local_function_negative_rate.xml")) as s:
        s.initialize(seed=1)
        s.simulate(0, 0.1, n_points=2)
        with pytest.raises(bngsim.ParameterError, match="a rate cannot be negative"):
            s.set_param("k", -0.001)
    # fA(x) read at (150-Atot)/50 is positive at the 100 seeded A's and
    # negative once an edit adds 100 more.
    src = (DATA / "local_function_conserved_total.xml").read_text()
    old = "<Expression> (k*(1+AC(x)))*(Atot/50) </Expression>"
    assert src.count(old) == 1
    xml = tmp_path / "local_function_total_cap.xml"
    xml.write_text(src.replace(old, "<Expression> (k*(1+AC(x)))*((150-Atot)/50) </Expression>"))
    with bngsim.NfsimSession(str(xml)) as s:
        s.initialize(seed=1)
        s.simulate(0, 1, n_points=2)
        with pytest.raises(SimulationError, match="a rate cannot be negative"):
            s.add_molecules("A", 100)


@pytest.mark.parametrize("ctr", ["time", "Time", " time", "TIME()"])
def test_nfsim_refuses_a_local_function_that_reads_a_table_of_time(tmp_path, ctr):
    # NFsim keeps such a rate on each molecule until it reacts, so it would not
    # follow the table (AX at t = 12 was 19.1 against 69.1 on RuleMonkey). It
    # trims and lowercases the counter and reads time, t, time() or t() as the
    # clock before any model symbol, and refuses the rate law at load.
    src = (DATA / "rate_law_time_table.xml").read_text()
    old = 'ctrName="time" xData="0,10" yData="0.1,5" method="linear"'
    assert src.count(old) == 1
    xml = tmp_path / "clock_spelling.xml"
    xml.write_text(src.replace(old, f'ctrName="{ctr}" xData="0,10" yData="0.1,5" method="step"'))
    with (
        bngsim.NfsimSession(str(xml)) as s,
        pytest.raises(
            SimulationError,
            match=r"'_rateLaw1', which takes arguments and reads a table function of time",
        ),
    ):
        s.initialize(seed=1)


@pytest.mark.parametrize(
    "xml",
    [
        "rate_law_tag_reads_no_local_function",
        "rate_law_product_factor_reads_no_local_function",
        "rate_law_zero_argument_call_lists_local_function",
    ],
)
def test_nfsim_refuses_a_tagged_rate_law_that_reads_no_local_function(xml):
    # Since v2.0.2 NFsim reads a function that calls another, so a rule tagged
    # on a molecule can pass the tag to a function that reads no local
    # function, hh(x) = 2*k*g(). NFsim takes a tagged rule's rate on a molecule
    # again only when a local function it reads is evaluated there, so the
    # rate kept the value of g() at the molecule's last reaction: AB at t = 10
    # was 49.8 against 55.5, and a set_param of k to 0 left the rule firing.
    # The NFsim before v2.0.2 refused such a rate law at load, and
    # bngsim/carry-nested-function-refresh refuses it again. A function called
    # with no arguments counts as reading none, even when a hand-written file
    # lists a local function among its references (the third file).
    with (
        bngsim.NfsimSession(str(DATA / f"{xml}.xml")) as s,
        pytest.raises(SimulationError, match=r"reads no local function"),
    ):
        s.initialize(seed=1)


def test_nfsim_refuses_a_cycle_of_function_calls():
    # c() = 2*d(), d() = 0.5*e(), e() = 1*c(): BioNetGen refuses such a model,
    # but NFsim v2.0.2 read a hand-written one and overflowed the stack.
    with (
        bngsim.NfsimSession(str(DATA / "function_call_cycle.xml")) as s,
        pytest.raises(SimulationError, match=r"calls itself \(e -> c -> d -> e\)"),
    ):
        s.initialize(seed=1)
