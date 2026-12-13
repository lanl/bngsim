"""NFsim's traversal limit (``-utl``, ``traversal_limit=``) on method="nf" and
``NfsimSession``.

After a firing, NFsim looks for the matches the firing may have changed only
within the limit less one bonds of the molecules it changed, and leaves the
matches past that out of date. Its command line sets the limit, when ``-utl`` is
not given,
to one more than the molecules in the model's largest pattern, and to none where
a rule or a Molecules observable has a pattern that joins molecules with '.' and
no bond (``A().B()``), which can match molecules any distance apart in a complex
(RuleWorld/nfsim 8d64624, in NFsim 2.0.0). bngsim took the pattern-size limit
alone, so a model with such a pattern ran wrong by default, with no error. It
now sets the limit as the command line does, and refuses a ``traversal_limit``
below it, any where it is none, and any below 1.

The fixtures in ``tests/data/nfsim/`` hold 200 complexes, each with one A and
one B. B flips between t~0 and t~1 at rate 1 each way; A is phosphorylated at
rate 1 while B is in t~0, and dephosphorylated at rate 1. ``traversal_dot_far``
writes the rule ``A(s~U).B(t~0)`` on an A and a B six bonds apart;
``traversal_bonded_chain`` writes it through the bonds of a four-molecule chain.
The chain's steady state is A(s~P) = 3/10 of 200, 60, which BNG2.pl's network
reaches by t = 10 (60.00 with the ODE solver, an engine that does not use
NFsim). One run's count there is Binomial(200, 3/10), sd 6.5; each test averages
ten seeds, and the bands are 5 standard errors (10.2). Out of date, A(s~P) falls
to 9.3, 25 standard errors below.
"""

from __future__ import annotations

import math
import statistics
from pathlib import Path

import bngsim
import pytest
from bngsim import ArgumentTypeError, NfsimSession, UsageError

pytestmark = pytest.mark.skipif(
    not getattr(bngsim, "HAS_NFSIM", False), reason="NFsim not compiled in"
)

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"
DOT = DATA / "traversal_dot_far"
CHAIN = DATA / "traversal_bonded_chain"

T_END = 10.0
SEEDS = range(1, 11)
N = 200
STEADY = 0.3 * N
BAND = 5 * math.sqrt(N * 0.3 * 0.7) / math.sqrt(len(SEEDS))

# The limit NFsim's command line sets: none for the '.' pattern, and one more
# than the four molecules of the chain's pattern.
AUTOMATIC = {DOT: None, CHAIN: 5}


def _network(stem: Path) -> float:
    model = bngsim.Model.load(str(stem.with_suffix(".net")))
    run = bngsim.Simulator(model, method="ode").run(t_span=(0, T_END), n_points=2)
    return float(run.observables["AP"][-1])


def _session(stem: Path, **kwargs) -> float:
    counts = []
    for seed in SEEDS:
        with NfsimSession(str(stem.with_suffix(".xml")), **kwargs) as nf:
            nf.initialize(seed=seed)
            counts.append(float(nf.simulate(0, T_END, n_points=2).observables["AP"][-1]))
    return statistics.fmean(counts)


def _simulator(stem: Path, **kwargs) -> float:
    model = bngsim.Model.load(str(stem.with_suffix(".net")))
    sim = bngsim.Simulator(model, method="nf", xml_path=str(stem.with_suffix(".xml")), **kwargs)
    return statistics.fmean(
        float(sim.run(t_span=(0, T_END), n_points=2, seed=seed).observables["AP"][-1])
        for seed in SEEDS
    )


def _core(stem: Path, limit: int) -> float:
    """The core simulator, under a limit its refusal would stop."""
    from bngsim._bngsim_core import NfsimSimulator

    counts = []
    for seed in SEEDS:
        sim = NfsimSimulator(str(stem.with_suffix(".xml")))
        sim._set_traversal_limit_unchecked(limit)
        sim.initialize(seed)
        run = sim.simulate(0.0, T_END, 2)
        counts.append(float(run.observable_data[-1][list(run.observable_names).index("AP")]))
    return statistics.fmean(counts)


ENTRIES = {"session": _session, "simulator": _simulator}


@pytest.mark.parametrize("stem", [DOT, CHAIN], ids=["dot", "chain"])
def test_the_network_reaches_three_tenths(stem):
    assert _network(stem) == pytest.approx(STEADY, abs=0.05)


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("stem", [DOT, CHAIN], ids=["dot", "chain"])
def test_the_default_limit_matches_the_network(stem, entry):
    """The '.' pattern ran under the pattern-size limit and gave 9.3."""
    assert ENTRIES[entry](stem) == pytest.approx(_network(stem), abs=BAND)


@pytest.mark.parametrize("stem", [DOT, CHAIN], ids=["dot", "chain"])
def test_the_automatic_limit_is_the_command_lines(stem):
    from bngsim._bngsim_core import NfsimSimulator

    sim = NfsimSimulator(str(stem.with_suffix(".xml")))
    assert sim.automatic_traversal_limit() == AUTOMATIC[stem]


@pytest.mark.parametrize(
    ("stem", "limit"),
    [(DOT, 6), (CHAIN, 3)],
    ids=["dot-6", "chain-3"],
)
def test_the_core_under_a_smaller_limit_leaves_matches_out_of_date(stem, limit):
    """The evidence the refusals rest on: B's flips never reach A's match.
    Drop the refusals if this stops holding for every limit below the
    automatic one."""
    assert _core(stem, limit) < _network(stem) - 4 * BAND


def test_the_core_refuses_the_limit_wherever_it_loads_the_model():
    from bngsim._bngsim_core import NfsimSimulator

    sim = NfsimSimulator(str(CHAIN.with_suffix(".xml")))
    sim.set_traversal_limit(3)
    with pytest.raises(UsageError, match="below the limit NFsim sets for this model, 5"):
        sim.initialize(1)
    assert not sim.has_session()
    sim._set_traversal_limit_unchecked(3)
    sim.initialize(1)
    sim.set_traversal_limit(3)
    with pytest.raises(UsageError, match="below the limit NFsim sets for this model, 5"):
        sim.initialize(1)


def _refused(stem: Path, entry: str, limit: int, **automatic) -> UsageError:
    """The refusal from *entry*'s constructor. ``automatic`` is the
    ``automatic_limit`` its details name, ``AUTOMATIC[stem]`` by default."""
    xml = str(stem.with_suffix(".xml"))
    with pytest.raises(UsageError) as info:
        if entry == "session":
            NfsimSession(xml, traversal_limit=limit)
        else:
            model = bngsim.Model.load(str(stem.with_suffix(".net")))
            bngsim.Simulator(model, method="nf", xml_path=xml, traversal_limit=limit)
    err = info.value
    assert err.code == "usage.invalid_argument"
    assert err.details == {
        "argument": "traversal_limit",
        "value": limit,
        **automatic,
    }
    assert err.remedies == [
        {"kind": "pass_argument", "argument": "traversal_limit", "value": None}
    ]
    return err


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("limit", [7, 1000])
def test_any_limit_is_refused_where_nfsim_sets_none(entry, limit):
    """7 and more are right on this model, whose complexes are 7 molecules; a
    model whose complexes grow has no limit that is."""
    err = _refused(DOT, entry, limit, automatic_limit=None)
    assert "with '.' and no bond" in str(err)


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("limit", [1, 4])
def test_a_limit_below_the_automatic_one_is_refused(entry, limit):
    """4 runs right on this chain, whose rule reaches 3 bonds; NFsim's own
    limit keeps one more for a rule that makes or breaks a bond."""
    err = _refused(CHAIN, entry, limit, automatic_limit=5)
    assert "below the limit NFsim sets for this model, 5" in str(err)


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("limit", [0, -1])
def test_a_limit_below_one_is_refused(entry, limit):
    """The core takes a negative limit for its automatic one, which is not
    what a caller passing one meant."""
    err = _refused(CHAIN, entry, limit)
    assert "traversal_limit must be 1 or more" in str(err)


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize(
    ("limit", "error"), [(4.9, UsageError), ("6", ArgumentTypeError)], ids=["fraction", "string"]
)
def test_a_limit_that_is_not_a_whole_number_is_refused(entry, limit, error):
    """Taken with int(), 4.9 was refused as a limit of 4, never passed, 5.9 ran
    as 5, and "6" as 6."""
    xml = str(CHAIN.with_suffix(".xml"))
    with pytest.raises(error, match="traversal_limit"):
        if entry == "session":
            NfsimSession(xml, traversal_limit=limit)
        else:
            model = bngsim.Model.load(str(CHAIN.with_suffix(".net")))
            bngsim.Simulator(model, method="nf", xml_path=xml, traversal_limit=limit)


def test_a_whole_float_limit_is_that_limit():
    with NfsimSession(str(CHAIN.with_suffix(".xml")), traversal_limit=5.0) as nf:
        nf.initialize(seed=1)
        assert nf.initialized


@pytest.mark.parametrize("entry", ENTRIES)
@pytest.mark.parametrize("limit", [5, 50])
def test_a_limit_at_or_above_the_automatic_one_runs(entry, limit):
    assert ENTRIES[entry](CHAIN, traversal_limit=limit) == pytest.approx(_network(CHAIN), abs=BAND)


def test_a_model_that_does_not_load_yet_is_checked_at_initialize():
    """Below its seed counts the molecule limit stops the load, so the
    constructor cannot make the check; initialize() makes it, once the
    session has raised the molecule limit."""
    xml = str(CHAIN.with_suffix(".xml"))
    with NfsimSession(xml, molecule_limit=100, traversal_limit=4) as nf:
        nf.set_molecule_limit(10_000)
        with pytest.raises(UsageError, match="below the limit NFsim sets for this model, 5"):
            nf.initialize(seed=1)
        assert not nf.initialized
        assert nf.seed is None
    with NfsimSession(xml, molecule_limit=100, traversal_limit=5) as nf:
        nf.set_molecule_limit(10_000)
        nf.initialize(seed=1)
        assert nf.initialized


def test_a_model_that_does_not_load_fails_at_its_run_as_before():
    model = bngsim.Model.load(str(CHAIN.with_suffix(".net")))
    sim = bngsim.Simulator(
        model, method="nf", xml_path=str(CHAIN.with_suffix(".xml")), gml=100, traversal_limit=4
    )
    with pytest.raises(bngsim.SimulationError):
        sim.run(t_span=(0, T_END), n_points=2, seed=1)


def test_a_simulator_whose_model_loads_only_at_its_run_is_refused_there():
    """The constructor's load stops at the molecule limit, below the XML's 200
    complexes, so the run's load, at 40, makes the check. The run wraps a plain
    RuntimeError in SimulationError and passes the UsageError up as it is,
    though a UsageError is a RuntimeError too."""
    model = bngsim.Model.load(str(CHAIN.with_suffix(".net")))
    sim = bngsim.Simulator(
        model, method="nf", xml_path=str(CHAIN.with_suffix(".xml")), gml=100, traversal_limit=4
    )
    model.set_concentration("A(c!1,s~U).B(c!2,t~0).C(l!1,r!3).C(l!3,r!2)", 40)
    with pytest.raises(UsageError, match="below the limit NFsim sets for this model, 5") as info:
        sim.run(t_span=(0, T_END), n_points=2, seed=1)
    assert info.value.details["automatic_limit"] == 5


def test_a_model_with_no_pattern_takes_any_limit(nfsim_empty_model_xml):
    """NFsim sets no limit here because nothing needs one."""
    from bngsim._bngsim_core import NfsimSimulator

    assert NfsimSimulator(str(nfsim_empty_model_xml)).automatic_traversal_limit() is None
    with NfsimSession(str(nfsim_empty_model_xml), traversal_limit=1) as nf:
        nf.initialize(seed=1)
        assert nf.initialized


def test_finding_the_limit_records_no_rounded_seed():
    """``rounded_seed_amounts()`` reports the last run, and finding the limit
    loads the XML without running it."""
    from bngsim._bngsim_core import NfsimSimulator

    sim = NfsimSimulator(str(DATA / "fractional_init.xml"))
    assert sim.automatic_traversal_limit() is not None
    assert sim.rounded_seed_amounts() == []
    sim.initialize(1)
    assert sim.rounded_seed_amounts() != []
