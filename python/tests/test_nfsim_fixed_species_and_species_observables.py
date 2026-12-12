"""method="nfsim": a rate law that reads a fixed species or a Species observable
is computed from the counts the model is in (issue #2256).

Three faults, each in the vendored NFsim:

* a fixed species (``$A() 50``) was put back at its count after a firing had
  computed the rates it changed, so a rate law that reads it was computed one
  molecule off the fixed count, and refused there when it is negative;
* a firing counted a Species observable without updating the rates that read
  it, so such a rate kept its value until something else computed it;
* a molecule added or taken out between firings (a session edit, or a fixed
  species being put back) was counted into the Molecules observables only.

The vendored NFsim fixes all three: upstream's own for the second (afad408) and
the third (783d09e, RuleWorld/nfsim#163, since the refresh to 1c45c85), and
bngsim/carry-fixed-species-in-firing for the first.
"""

from __future__ import annotations

import functools
import math
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import NfsimSession, SimulationError


def _has_nfsim() -> bool:
    return getattr(bngsim, "HAS_NFSIM", False)


pytestmark = pytest.mark.skipif(not _has_nfsim(), reason="NFsim not compiled in")

# $A() 50, A() -> 0, 0 -> A(), and B() -> 0 at kb*(1 - 2*(A - 50)^2): kb at
# A = 50, -kb at 49 and at 51.
FIXED = {
    "Molecules": "fixed_species_read_by_a_rate.xml",
    "Species": "fixed_species_read_by_a_species_observable.xml",
}
# Species A A(); A() -> 0 at k, 0 -> A() at ks = 0, and B() -> 0 at
# kb*sgn*(thr - A), A = thr = 100.
SPECIES_RATE = "rate_reads_a_species_observable.xml"


def _xml(data_dir: Path, name: str) -> str:
    return str(data_dir / "nfsim" / name)


def _observables(nf: NfsimSession) -> dict[str, float]:
    return dict(zip(nf.get_observable_names(), nf.get_observable_values(), strict=True))


def _refused_for_a_negative_rate(err: BaseException, value: str) -> bool:
    text = " ".join(str(err).split())
    return (
        "evaluates to a value less than zero" in text
        and f"Function currently evaluates to: {value} " in text
    )


def _within_5_se(values: np.ndarray, expected: float) -> bool:
    se = float(values.std(ddof=1) / math.sqrt(values.size))
    return abs(float(values.mean()) - expected) < 5 * se


# ─── A fixed species ───────────────────────────────────────────────────────────


@functools.cache
def _fixed_run(xml: str, kdeg: float, ksyn: float, n_seeds: int) -> tuple[tuple[float, ...], ...]:
    """(A(0.5), B(0.5), events) for each seed."""
    out = []
    with NfsimSession(xml) as nf:
        nf.set_param("kdeg", kdeg)
        nf.set_param("ksyn", ksyn)
        for seed in range(1, n_seeds + 1):
            nf.initialize(seed=seed)
            result = nf.simulate(0.0, 0.5, 2)
            out.append(
                (
                    float(result.observables["A"][-1]),
                    float(result.observables["B"][-1]),
                    float(result.solver_stats["n_steps"]),
                )
            )
    return tuple(out)


@pytest.mark.parametrize("kind", ["Molecules", "Species"])
@pytest.mark.parametrize(
    ("kdeg", "ksyn"),
    [(1.0, 0.0), (0.0, 50.0), (1.0, 50.0)],
    ids=["one-taken", "one-made", "both"],
)
def test_a_rate_that_reads_a_fixed_species_is_computed_at_its_count(
    data_dir: Path, kind: str, kdeg: float, ksyn: float
) -> None:
    # Before: refused at the first A() -> 0 or 0 -> A(), with g() = -1.
    runs = np.asarray(_fixed_run(_xml(data_dir, FIXED[kind]), kdeg, ksyn, 200))
    a, b, events = runs[:, 0], runs[:, 1], runs[:, 2]
    assert np.all(a == 50)
    # B decays at kb = 1 and nothing else: 1000*exp(-0.5) = 606.5.
    assert _within_5_se(b, 1000.0 * math.exp(-0.5)), b.mean()
    # A's rules fired, about 25 times each in 0.5: more events than B's decays.
    assert np.all(events > 1000 - b)


@pytest.mark.parametrize("kind", ["Molecules", "Species"])
def test_a_fixed_species_stays_at_its_count_from_step_to_step(data_dir: Path, kind: str) -> None:
    # step_to() calls System::stepTo for each span, as simulate() does for each
    # output row: A is read after each. Before, with a Species observable, A
    # fell by one at each A() -> 0 that the refusal did not stop.
    with NfsimSession(_xml(data_dir, FIXED[kind])) as nf:
        nf.initialize(seed=3)
        for t in np.linspace(0.05, 0.5, 10):
            nf.step_to(float(t))
            assert _observables(nf)["A"] == 50
        assert _observables(nf)["B"] < 1000


@pytest.mark.parametrize("kind", ["Molecules", "Species"])
def test_a_fixed_species_is_put_back_without_complex_bookkeeping(
    data_dir: Path, kind: str
) -> None:
    # With block_same_complex_binding=False and no Species observable, the
    # System keeps no complexes. Upstream's replenishing looked each molecule's
    # complex up anyway, and the first one put back raised IndexError
    # ("vector") out of the run; upstream NFsim 1c45c85 aborts the same way
    # with -no-bscb (RuleWorld/nfsim#178, issue #519). The Species fixture keeps
    # complexes for its observable, so it ran either way.
    with NfsimSession(_xml(data_dir, FIXED[kind]), block_same_complex_binding=False) as nf:
        nf.initialize(seed=3)
        for t in np.linspace(0.05, 0.5, 10):
            nf.step_to(float(t))
            assert _observables(nf)["A"] == 50
        assert _observables(nf)["B"] < 1000


def test_a_rate_negative_at_the_fixed_count_is_still_refused(data_dir: Path) -> None:
    # kb = -1 makes g() -1 at A = 50, the state the model is in.
    with NfsimSession(_xml(data_dir, FIXED["Molecules"])) as nf:
        nf.set_param("kb", -1.0)
        with pytest.raises(SimulationError) as err:
            nf.initialize(seed=1)
    assert _refused_for_a_negative_rate(err.value, "-1"), str(err.value)


# ─── A rate law that reads a Species observable ────────────────────────────────


def _expected_b_at(t: float, kb: float = 0.01, k: float = 1.0) -> float:
    """Mean of B(t) for B -> 0 at kb*(100 - A), A -> 0 at k from 100.

    A B survives with probability E[exp(-kb*(100*t - S))], S the time the 100
    A molecules live before t in all: each lives min(tau, t), tau exponential
    at rate k, and E[exp(kb*min(tau, t))] is in closed form.
    """
    one = k * (1.0 - math.exp(-(k - kb) * t)) / (k - kb) + math.exp(-(k - kb) * t)
    return 1000.0 * math.exp(-kb * 100.0 * t) * one**100


@functools.cache
def _species_rate_b(xml: str, n_seeds: int) -> tuple[float, ...]:
    values = []
    with NfsimSession(xml) as nf:
        for seed in range(1, n_seeds + 1):
            nf.initialize(seed=seed)
            values.append(float(nf.simulate(0.0, 5.0, 2).observables["B"][-1]))
    return tuple(values)


def test_a_rate_follows_the_species_observable_it_reads(data_dir: Path) -> None:
    # Before: g() was computed at setup, at A = 100, where it is 0, and never
    # again: B(5) = 1000 for every seed.
    assert _expected_b_at(5.0) == pytest.approx(18.28, abs=0.01)
    b = np.asarray(_species_rate_b(_xml(data_dir, SPECIES_RATE), 200))
    assert _within_5_se(b, _expected_b_at(5.0)), b.mean()


@functools.cache
def _b_as_a_is_made(xml: str, n_seeds: int) -> tuple[float, ...]:
    values = []
    with NfsimSession(xml) as nf:
        nf.set_param("k", 0.0)
        nf.set_param("ks", 10.0)
        nf.set_param("sgn", -1.0)
        for seed in range(1, n_seeds + 1):
            nf.initialize(seed=seed)
            values.append(float(nf.simulate(0.0, 5.0, 2).observables["B"][-1]))
    return tuple(values)


def test_a_rate_follows_a_species_observable_that_rises(data_dir: Path) -> None:
    # The count going up in a firing, where the tests above have it go down:
    # 0 -> A() at ks = 10 and g() = kb*(A - 100), 0 at the start. A B survives
    # with probability E[exp(-kb*S)], S the sum over the A made before t of
    # the time since each: for arrivals at rate ks that is
    # exp(ks*((1 - exp(-kb*t))/kb - t)), 0.2925 at t = 5. Before: 1000.
    kb, ks, t = 0.01, 10.0, 5.0
    expected = 1000.0 * math.exp(ks * ((1.0 - math.exp(-kb * t)) / kb - t))
    assert expected == pytest.approx(292.5, abs=0.1)
    b = np.asarray(_b_as_a_is_made(_xml(data_dir, SPECIES_RATE), 200))
    assert _within_5_se(b, expected), b.mean()


# ─── A session edit ────────────────────────────────────────────────────────────


def _session_with_a_held(data_dir: Path) -> NfsimSession:
    """A() -> 0 off, so only an edit moves A."""
    nf = NfsimSession(_xml(data_dir, SPECIES_RATE))
    nf.set_param("k", 0.0)
    nf.initialize(seed=1)
    return nf


def test_each_edit_is_counted_in_a_species_observable(data_dir: Path) -> None:
    # Before: A read 100 after every one of these.
    with _session_with_a_held(data_dir) as nf:
        assert _observables(nf)["A"] == 100
        nf.remove_species("A()", 30)
        assert _observables(nf)["A"] == 70
        nf.add_species("A()", 20)
        assert _observables(nf)["A"] == 90
        nf.add_molecules("A", 5)
        assert _observables(nf)["A"] == 95
        nf.set_species_count("A()", 40)
        assert _observables(nf)["A"] == 40
        nf.set_species_count("A()", 60)
        assert _observables(nf)["A"] == 60
        assert nf.get_species_count("A()") == 60


@functools.cache
def _b_after_taking_30(xml: str, n_seeds: int) -> tuple[float, ...]:
    values = []
    with NfsimSession(xml) as nf:
        nf.set_param("k", 0.0)
        for seed in range(1, n_seeds + 1):
            nf.initialize(seed=seed)
            nf.remove_species("A()", 30)
            values.append(float(nf.simulate(0.0, 5.0, 2).observables["B"][-1]))
    return tuple(values)


def test_a_rate_follows_an_edit_to_the_species_observable_it_reads(data_dir: Path) -> None:
    # A = 70 after the edit, so g() = kb*(100 - 70) = 0.3 and the mean of B(5)
    # is 1000*exp(-1.5) = 223.1. Before: g() stayed 0 and B(5) was 1000.
    b = np.asarray(_b_after_taking_30(_xml(data_dir, SPECIES_RATE), 200))
    assert _within_5_se(b, 1000.0 * math.exp(-1.5)), b.mean()


@pytest.mark.parametrize("call", ["add_species", "add_molecules", "set_species_count"])
def test_an_edit_that_makes_the_rate_negative_is_refused(data_dir: Path, call: str) -> None:
    # A = 150 makes g() = kb*(100 - 150) = -0.5. Before: not refused, and the
    # session went on with 150 A, A reading 100 and g() at 0.
    with _session_with_a_held(data_dir) as nf, pytest.raises(SimulationError) as err:
        if call == "add_species":
            nf.add_species("A()", 50)
        elif call == "add_molecules":
            nf.add_molecules("A", 50)
        else:
            nf.set_species_count("A()", 150)
    assert _refused_for_a_negative_rate(err.value, "-0.5"), str(err.value)
