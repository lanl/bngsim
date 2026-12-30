"""An NFsim run replays bit for bit, however bngsim stops and restarts it (GH #519).

bngsim drives NFsim along paths its command-line tool never takes. It stops at
every sample time with ``stepTo()``, runs a protocol in segments, and starts a
session over with ``initialize()``. Upstream's 2026 performance work caches
propensities, selector positions and energy-pattern masks. A cache that is
stale after a stop, or that survives a restart, changes the trajectory from
that point on, and a test of the final numbers can miss it. Before the refresh,
each of these holds bit for bit on every fixture the session runs:

- a second session at the same seed repeats the run;
- extra sample times between the grid's leave the values at the grid as they were;
- the run made in two segments equals the run made in one;
- ``initialize(seed)`` after a run repeats the run.

A fixture that bngsim refuses, or that stops with an error, has to stop the
same way twice. ``test_the_fixtures_that_run_are_not_fewer`` keeps a refresh
from passing by refusing what it used to run.

``set_param`` to a parameter's own value is not among the checks. A write
drops NFsim's stepTo cache (``NfsimSimulator::set_param``), so the next segment
draws its firing times afresh and the trajectory moves on, as it may.
"""

from __future__ import annotations

import sys
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import BngsimError, NfsimSession

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _source_root import bngsim_source_root  # noqa: E402

if not bngsim._bngsim_core.HAS_NFSIM:
    pytest.skip("NFsim not compiled in", allow_module_level=True)

_DATA = (bngsim_source_root() or Path(__file__).resolve().parents[2]) / "tests" / "data" / "nfsim"
FIXTURES = sorted(_DATA.glob("*.xml"))

T_END = 10.0
N_POINTS = 51
GRID = np.linspace(0.0, T_END, N_POINTS)
SEED = 1

# Fixtures that run to T_END (GH #519): 81 of 130 when this file was written,
# 82 of 133 with #1955's fixtures, and 90 of 142 after the refresh to upstream
# 1c45c85: the 88 of the 139 before it that ran then too, and two of the three
# fixtures it adds. mm_match_once_every_copy and products_split_or_stay_joined
# run, and mm_match_once_repeated_site, which the refreshed NFsim stops mid-run,
# is refused. 111 of 157 once NFsim runs a function with an argument that
# reads an observable outside it (#1062, under #519): seven of the nine
# fixtures that refusal stopped run (the compartment one stays refused for its
# compartments, and NFsim refuses the table of time itself), and 14 of the 15
# fixtures added with it run (NFsim refuses local_function_negative_rate when
# its rate goes negative). The four compartment fixtures #519 adds for the
# compartment refusal's tripwire are refused. 119 of 171 with the eight
# fixtures for #2310's fixed species (113 of 163 before them): six run, and
# fixed_species_with_a_bond and fixed_species_of_a_population_type are refused.
# 136 of 192 with the refusal of a local function beside a context reactant
# lifted (132 of 190 before): the two fixtures it stopped run, and so do the two
# fixtures added with the lift. 137 of 193 with the fixture for the refresh of a
# local function read over a complex, which runs. 138 of 194 with the fixture for
# a population no seed species lists, which runs. 140 of 196 with the fixtures for
# a population nothing seeds or makes and for one that pairs with itself, which
# run. 143 of 199 with the three fixtures for a reactant a rule does not change
# under block_same_complex_binding=False, which run. 144 of 200 with
# whole_complex_deletion_untracked, which runs. 145 of 200 with Arrhenius rules
# run on NFsim: energy_arrhenius runs. 161 of 205 with compartment models run
# (#519): the twelve fixtures the compartment refusal stopped run, and four of
# the five fixtures added with the lift; NFsim refuses
# compartment_wildcard_binding_sizes at load for its compartment sizes. 165 of
# 219 with the shapes NFsim runs otherwise than BioNetGen refused before it
# loads them: compartment_transport_bound (species transport) stops, and of the
# fourteen fixtures added with those refusals, five run and nine are refused.
# 168 of 229 with the ten fixtures a second review of those refusals added:
# three run, and seven are refused. 172 of 233 with the fixture for a bond moved
# to a rule's first reactant and the three added with RuleMonkey 3.15.0, which run.
# 174 of 236 with the three added with RuleMonkey 3.15.1: rm_negative_base is
# refused on NFsim, which reads its -2^k as -(2^k). 175 of 240 with the four
# table-function fixtures BNG2.pl writes with a table missing: tfun_split_calls
# runs, and tfun_two_calls, tfun_if_branches and tfun_as_rate are refused.
# 176 of 241 with xml_layout, the model whose XML is rewritten with other line breaks.
# 177 of 242 with BNG2.pl 2.9.5's XML of rm_param_disagreement, which runs.
# 177 of 243 with tfun_as_seed_amount, whose seed amount is a table: refused.
# 181 of 247 with the four xml_digits fixtures, which run.
FIXTURES_THAT_RUN = 181


def _observables(result) -> np.ndarray:
    return np.asarray(result.observables, dtype=float)


def _plain_run(xml: Path) -> np.ndarray:
    session = NfsimSession(xml)
    session.initialize(seed=SEED)
    return _observables(session.simulate(0.0, T_END, N_POINTS))


def _outcome(xml: Path) -> np.ndarray | str:
    """The run's observables, or the error that stopped it, as text."""
    try:
        return _plain_run(xml)
    except BngsimError as exc:
        return f"{type(exc).__name__}: {exc}"


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and bool(np.array_equal(a, b, equal_nan=True))


@pytest.mark.parametrize("xml", FIXTURES, ids=lambda p: p.stem)
def test_a_run_replays_bit_for_bit(xml: Path) -> None:
    first = _outcome(xml)
    again = _outcome(xml)
    if isinstance(first, str):
        assert again == first, "a second attempt did not stop the way the first did"
        return
    assert isinstance(again, np.ndarray) and _same(again, first), (
        "a second session at the same seed did not repeat the run"
    )

    session = NfsimSession(xml)
    session.initialize(seed=SEED)
    midpoints = (GRID[:-1] + GRID[1:]) / 2
    times = np.sort(np.concatenate([GRID, midpoints]))
    dense = _observables(session.simulate(0.0, T_END, sample_times=times.tolist()))
    assert _same(dense[::2], first), "extra sample times moved the values at the grid"

    session = NfsimSession(xml)
    session.initialize(seed=SEED)
    half = (N_POINTS + 1) // 2
    head = _observables(session.simulate(0.0, T_END / 2, half))
    tail = _observables(session.simulate(T_END / 2, T_END, half))
    assert _same(np.vstack([head, tail[1:]]), first), "two segments differ from one run"

    session = NfsimSession(xml)
    session.initialize(seed=SEED)
    session.simulate(0.0, T_END, N_POINTS)
    session.initialize(seed=SEED)
    rerun = _observables(session.simulate(0.0, T_END, N_POINTS))
    assert _same(rerun, first), "initialize() after a run did not repeat it"


def test_the_fixtures_that_run_are_not_fewer() -> None:
    stopped = {xml.name: o for xml in FIXTURES if isinstance(o := _outcome(xml), str)}
    ran = len(FIXTURES) - len(stopped)
    assert ran >= FIXTURES_THAT_RUN, (
        f"{ran} of {len(FIXTURES)} fixtures ran to t = {T_END}, not {FIXTURES_THAT_RUN}. "
        "The ones that did not:\n" + "\n".join(f"  {k}: {v[:160]}" for k, v in stopped.items())
    )


@pytest.mark.parametrize("xml", FIXTURES, ids=lambda p: p.stem)
def test_a_run_without_complex_bookkeeping_ends_cleanly(xml: Path) -> None:
    # With block_same_complex_binding=False, no Species observable and no
    # reactant a rule leaves unchanged, NFsim keeps no complexes, a path the
    # runs above never take. NFsim's base before the refresh to 1c45c85 raised
    # IndexError ("vector") there on models with dot patterns and segfaulted on
    # ring models, which ends the caller's process (GH #2296), and upstream
    # 1c45c85 aborted on a fixed species (RuleWorld/nfsim#178). A run has to end
    # in output or in an error bngsim raises; in an xdist worker a segfault fails
    # this test as a crashed worker.
    try:
        session = NfsimSession(xml, block_same_complex_binding=False)
        session.initialize(seed=SEED)
        out = _observables(session.simulate(0.0, T_END, N_POINTS))
    except BngsimError:
        return
    assert out.shape[0] == N_POINTS
