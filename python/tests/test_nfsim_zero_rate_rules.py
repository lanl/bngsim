"""A rule whose rate is 0 lists no matches until its rate leaves 0 (GH #2357).

bngsim hands NFsim every XML parameter as one ``set_param`` may change, so
NFsim keeps a rule whose rate is 0 at load: it can be switched on later (GH
#44). Such a rule used to keep its lists of matching molecules up to date at
every firing, though it could not fire, and a model with many of them ran
markedly slower. It now lists nothing while its rate is 0, and lists the
molecules that match when a parameter change gives it a rate.

These tests pin what that must not change. A rule switched on before the first
step gives, at the same seed, the trajectory of the model loaded with the rule
on. A rule switched on mid-run, off again and on again reaches the equilibrium
worked out exactly from its rates. Molecules added, or restored from a saved
state, while a rule is off are all found when it comes on. Whether the rule
really lists nothing while off is checked in C++ (Test 15 of
tests/test_nfsim_library.cpp), where the lists can be seen.
"""

from __future__ import annotations

import math
from pathlib import Path

import bngsim
import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    not getattr(bngsim, "HAS_NFSIM", False),
    reason="NFsim not compiled in",
)

NA = 200  # A molecules at load
NB = 100  # B molecules at load

# NFsim's reaction connectivity refreshes a molecule's reactions along a path
# of its own, and complex bookkeeping changes how a pair is checked before it
# binds: each combination of the two is run.
ENGINES = [
    pytest.param(False, True, id="plain"),
    pytest.param(True, True, id="connectivity"),
    pytest.param(False, False, id="no-bookkeeping"),
    pytest.param(True, False, id="connectivity-no-bookkeeping"),
]


@pytest.fixture
def zero_rate_xml(data_dir: Path) -> Path:
    """A(a)+A(a) <-> A.A at kd, ku and A(b)+B(a) <-> A.B at kb, kr, with kd = kb = 0.

    The two forward rules are at rate 0 at load, so they list nothing until a
    parameter change gives them a rate (tests/data/nfsim/zero_rate_rules.bngl).
    """
    return data_dir / "nfsim" / "zero_rate_rules.xml"


def _session(xml: Path, connectivity: bool, bookkeeping: bool) -> bngsim.NfsimSession:
    return bngsim.NfsimSession(
        str(xml), connectivity=connectivity, block_same_complex_binding=bookkeeping
    )


def _columns(nf: bngsim.NfsimSession, result) -> dict[str, np.ndarray]:
    names = list(nf.get_observable_names())
    obs = np.asarray(result.observables)
    return {name: obs[:, i] for i, name in enumerate(names)}


def _xml_loaded_on(xml: Path, tmp_path: Path, rates: dict[str, float]) -> Path:
    """A copy of the model XML with each rate in ``rates`` set at load instead."""
    text = xml.read_text()
    for name, value in rates.items():
        at_zero = f'<Parameter id="{name}" type="Constant" value="0" expr="0"/>'
        assert text.count(at_zero) == 1, f"{name} is not at 0 in {xml.name}"
        text = text.replace(
            at_zero, f'<Parameter id="{name}" type="Constant" value="{value!r}" expr="{value!r}"/>'
        )
    out = tmp_path / "loaded_on.xml"
    out.write_text(text)
    return out


def _stationary_mean_sd(forward, backward, top: int) -> tuple[float, float]:
    """Exact mean and standard deviation of a birth-death chain on 0..top at rest.

    A chain in one variable that moves by one step is in detailed balance, so
    the weight of state k + 1 over that of state k is forward(k) / backward(k + 1).
    """
    log_w = [0.0]
    for k in range(top):
        f = forward(k)
        if f <= 0:
            break
        log_w.append(log_w[-1] + math.log(f) - math.log(backward(k + 1)))
    peak = max(log_w)
    w = np.exp(np.asarray(log_w) - peak)
    w /= w.sum()
    k = np.arange(len(w))
    mean = float((k * w).sum())
    return mean, float(math.sqrt(((k - mean) ** 2 * w).sum()))


SWITCHED_ON = [
    pytest.param({"kd": 0.01}, id="homodimer"),
    pytest.param({"kb": 0.01}, id="heterodimer"),
    pytest.param({"kd": 0.01, "kb": 0.01}, id="both"),
]


@pytest.mark.parametrize("rates", SWITCHED_ON)
@pytest.mark.parametrize(("connectivity", "bookkeeping"), ENGINES)
def test_switched_on_before_the_first_step_runs_as_loaded_on(
    zero_rate_xml, tmp_path, rates, connectivity, bookkeeping
):
    """Same seed, same trajectory: on at load, on before initialize, on after it.

    A rule switched on lists the molecules in the order setup lists them for a
    rule on at load, so the three runs draw the same molecules every firing.
    """
    seed = 11

    with _session(_xml_loaded_on(zero_rate_xml, tmp_path, rates), connectivity, bookkeeping) as nf:
        nf.initialize(seed=seed)
        loaded_on = _columns(nf, nf.simulate(0, 20, n_points=41))

    with _session(zero_rate_xml, connectivity, bookkeeping) as nf:
        for name, value in rates.items():
            nf.set_param(name, value)
        nf.initialize(seed=seed)
        on_before_init = _columns(nf, nf.simulate(0, 20, n_points=41))

    with _session(zero_rate_xml, connectivity, bookkeeping) as nf:
        nf.initialize(seed=seed)
        for name, value in rates.items():
            nf.set_param(name, value)
        on_after_init = _columns(nf, nf.simulate(0, 20, n_points=41))

    # The rules switched on fired.
    if "kd" in rates:
        assert loaded_on["A_a_free"][-1] < NA
    if "kb" in rates:
        assert loaded_on["AB"][-1] > 0
    for name in loaded_on:
        np.testing.assert_array_equal(on_before_init[name], loaded_on[name], err_msg=name)
        np.testing.assert_array_equal(on_after_init[name], loaded_on[name], err_msg=name)


@pytest.mark.parametrize(("connectivity", "bookkeeping"), ENGINES)
def test_switched_on_mid_run_reaches_the_exact_equilibrium(
    zero_rate_xml, connectivity, bookkeeping
):
    """Off at load, on, off, on again: each pair of rules settles where its rates say.

    A's a and b sites are independent, so the A.A dimers d and the A.B bonds c
    are two birth-death chains, each with an exact stationary law. NFsim fires
    A(a) + A(a) on an ordered pair at half kd and refuses a pair that is one
    molecule, so d rises at kd * n (n - 1) / 2 with n = NA - 2d free a sites.
    """
    kd = kb = 0.01
    d_mean, d_sd = _stationary_mean_sd(
        lambda d: kd * (NA - 2 * d) * (NA - 2 * d - 1) / 2, lambda d: 1.0 * d, NA // 2
    )
    c_mean, c_sd = _stationary_mean_sd(
        lambda c: kb * (NA - c) * (NB - c), lambda c: 1.0 * c, min(NA, NB)
    )

    with _session(zero_rate_xml, connectivity, bookkeeping) as nf:
        nf.initialize(seed=7)
        off = _columns(nf, nf.simulate(0, 5, n_points=6))
        assert (off["A_a_free"] == NA).all() and (off["AB"] == 0).all()

        nf.set_param("kd", kd)
        nf.set_param("kb", kb)
        nf.simulate(5, 25, n_points=2)

        # Off again: only the unbinding rules fire, so every bond comes apart
        # (each lasts an exponential time of mean 1) and none forms.
        nf.set_param("kd", 0.0)
        nf.set_param("kb", 0.0)
        off = _columns(nf, nf.simulate(25, 65, n_points=41))
        assert (np.diff(off["A_a_free"]) >= 0).all()
        assert (np.diff(off["AB"]) <= 0).all()
        assert off["A_a_free"][-1] == NA and off["AB"][-1] == 0

        nf.set_param("kd", kd)
        nf.set_param("kb", kb)
        nf.simulate(65, 85, n_points=2)
        # Samples 5 apart, where both chains relax at a rate near 3: as good
        # as independent.
        n = 400
        on = _columns(nf, nf.simulate(85, 85 + 5 * n, n_points=n + 1))

    d = (NA - on["A_a_free"][1:]) / 2
    c = on["AB"][1:]
    # 4.5 standard errors: a correct run lands outside one with odds near 1 in 150,000.
    assert abs(d.mean() - d_mean) < 4.5 * d_sd / math.sqrt(n), (d.mean(), d_mean, d_sd)
    assert abs(c.mean() - c_mean) < 4.5 * c_sd / math.sqrt(n), (c.mean(), c_mean, c_sd)


@pytest.mark.parametrize(("connectivity", "bookkeeping"), ENGINES)
def test_molecules_added_while_off_are_found_when_on(zero_rate_xml, connectivity, bookkeeping):
    """Molecules added while a rule is at rate 0 all bind once it comes on."""
    with _session(zero_rate_xml, connectivity, bookkeeping) as nf:
        nf.initialize(seed=5)
        nf.add_molecules("A", 40)
        nf.add_molecules("B", 30)
        off = _columns(nf, nf.simulate(0, 1, n_points=3))
        assert (off["A_a_free"] == NA + 40).all() and (off["AB"] == 0).all()

        # Fast binding and no unbinding: every B binds an A, and the A pair up.
        nf.set_param("ku", 0.0)
        nf.set_param("kr", 0.0)
        nf.set_param("kd", 100.0)
        nf.set_param("kb", 100.0)
        on = _columns(nf, nf.simulate(1, 6, n_points=3))
    assert on["AB"][-1] == NB + 30
    assert on["B_free"][-1] == 0
    assert on["A_a_free"][-1] == 0


@pytest.mark.parametrize(("connectivity", "bookkeeping"), ENGINES)
def test_restored_while_off_stays_off_then_comes_on(zero_rate_xml, connectivity, bookkeeping):
    """A state saved with the rules on and restored with them off: bonds only break."""
    with _session(zero_rate_xml, connectivity, bookkeeping) as nf:
        nf.set_param("kd", 0.01)
        nf.set_param("kb", 0.01)
        nf.initialize(seed=9)
        saved = _columns(nf, nf.simulate(0, 20, n_points=2))
        nf.save_concentrations("on")
        assert saved["A_a_free"][-1] < NA and saved["AB"][-1] > 0

        nf.set_param("kd", 0.0)
        nf.set_param("kb", 0.0)
        nf.simulate(20, 25, n_points=2)
        nf.restore_concentrations("on")
        off = _columns(nf, nf.simulate(25, 65, n_points=41))
        assert off["A_a_free"][0] == saved["A_a_free"][-1]
        assert off["AB"][0] == saved["AB"][-1]
        assert (np.diff(off["A_a_free"]) >= 0).all()
        assert (np.diff(off["AB"]) <= 0).all()
        assert off["A_a_free"][-1] == NA and off["AB"][-1] == 0

        nf.set_param("ku", 0.0)
        nf.set_param("kr", 0.0)
        nf.set_param("kd", 100.0)
        nf.set_param("kb", 100.0)
        on = _columns(nf, nf.simulate(65, 70, n_points=2))
    assert on["AB"][-1] == NB
    assert on["A_a_free"][-1] == 0


@pytest.mark.parametrize(("connectivity", "bookkeeping"), ENGINES)
def test_restored_while_on_lists_the_restored_molecules(zero_rate_xml, connectivity, bookkeeping):
    """A state saved with the rules off and restored with them on: they fire on it."""
    with _session(zero_rate_xml, connectivity, bookkeeping) as nf:
        nf.initialize(seed=13)
        nf.save_concentrations("off")

        nf.set_param("kd", 1.0)
        nf.set_param("kb", 1.0)
        on = _columns(nf, nf.simulate(0, 10, n_points=2))
        assert on["A_a_free"][-1] < NA and on["AB"][-1] > 0

        nf.restore_concentrations("off")
        # Only the unbinding rules change rate here, so the binding rules list
        # what the restore listed for them.
        nf.set_param("ku", 0.0)
        nf.set_param("kr", 0.0)
        after = _columns(nf, nf.simulate(10, 60, n_points=3))
    assert after["A_a_free"][0] == NA and after["AB"][0] == 0
    assert after["AB"][-1] == NB
    assert after["A_a_free"][-1] == 0
