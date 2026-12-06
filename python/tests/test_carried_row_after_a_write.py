"""A species written between two carried sensitivity runs (issue #2194).

``set_concentration`` between two runs keeps the ``dx/dθ`` the first run left
and replaces the written species' row (issue #1950). It is handed a number,
and a number may be a dose, whose row is 0, or a value computed from the
carried state, whose row is the carried one: BNGL's ``addConcentration("A()",
5)`` written as ``set_concentration("A()", get_concentration("A()") + 5)``.
The row used to be 0 either way, so the increment's derivatives came back wrong
with no warning (dA(9)/dkb off by 41%, dA(9)/dA0 = 0). Where the carried row is
not 0 the write now leaves the row unknown and the next carried run raises,
until the caller says which; ``add_concentration`` writes the increment and
keeps the row.

And an ``on_point`` hook that writes through ``model._core`` is measured
again: the scan read the seed it had installed before the hook as one the hook
installed, and took the written row as the core left it.

Oracle: the issue's one decay, ``A() -> 0`` at kb from A0, where every
derivative has a closed form.
"""

import bngsim
import numpy as np
import pytest

DECAY_NET = """\
begin parameters
    1 kb 0.1
    2 A0 10
    3 L  0
end parameters
begin species
    1 A() A0
end species
begin reactions
    1 1 0 kb
end reactions
"""

# A ligand L() from none, which decays at kl, so the first run leaves its row
# at 0; L0 is the dose a protocol gives it, and Lz a parameter that is 0.
DECAY_AND_L_NET = """\
begin parameters
    1 kb 0.1
    2 A0 10
    3 kl 0.2
    4 L0 3
    5 Lz 0
end parameters
begin species
    1 A() A0
    2 L() 0
end species
begin reactions
    1 1 0 kb
    2 2 0 kl
end reactions
"""
KL = 0.2
PL = ["kb", "A0", "L0", "Lz"]

KB, A0, DOSE = 0.1, 10.0, 5.0
P = ["kb", "A0"]
TOL = dict(rtol=1e-10, atol=bngsim.ExactAtol(1e-12))


@pytest.fixture
def decay(tmp_path):
    path = tmp_path / "decay.net"
    path.write_text(DECAY_NET, encoding="utf-8")
    return str(path)


def _phase1(net):
    m = bngsim.Model.from_net(net)
    sim = bngsim.Simulator(m, method="ode", sensitivity_params=P)
    sim.run(t_span=(0.0, 5.0), n_points=2, **TOL)
    return m, sim


def _phase2(sim):
    r = sim.run(t_span=(5.0, 9.0), n_points=2, carry_sensitivities=True, **TOL)
    return np.asarray(r.sensitivities)[:, 0, :]


def _increment_rows():
    """dA/d[kb, A0] at t = 5 and 9 for A(9) = (A0 e^{-5 kb} + 5) e^{-4 kb}."""
    a5 = A0 * np.exp(-5 * KB)
    at5 = [-5 * a5, np.exp(-5 * KB)]
    e4 = np.exp(-4 * KB)
    at9 = [-5 * a5 * e4 - 4 * (a5 + DOSE) * e4, np.exp(-9 * KB)]
    return np.array([at5, at9])


def test_add_concentration_keeps_the_carried_row(decay):
    m, sim = _phase1(decay)
    before = m.get_concentration("A()")
    m.add_concentration("A()", DOSE)
    assert m.get_concentration("A()") == before + DOSE
    np.testing.assert_allclose(_phase2(sim), _increment_rows(), rtol=1e-7)


def test_it_matches_the_scan_that_measures_the_increment(decay):
    m, sim = _phase1(decay)
    scan = sim.parameter_scan(
        "L",
        [0.0],
        t_span=(5.0, 9.0),
        n_points=2,
        squeeze=True,
        on_point=lambda mm, v: mm.add_concentration("A()", DOSE),
        **TOL,
    )
    scanned = np.asarray(scan.sensitivities)[:, 0, :]
    np.testing.assert_allclose(scanned, _increment_rows(), rtol=1e-6)
    m.add_concentration("A()", DOSE)
    np.testing.assert_allclose(_phase2(sim), scanned, rtol=1e-6)


def test_an_increment_through_set_concentration_raises_rather_than_return_a_zero_row(decay):
    """The issue's repro: the row came back 0 at t = 5, and at t = 9 dA/dkb was
    -29.67 for -50.00 and dA/dA0 0 for 0.4066."""
    m, sim = _phase1(decay)
    m.set_concentration("A()", m.get_concentration("A()") + DOSE)
    with pytest.raises(bngsim.UsageError, match=r"row of 'A\(\)' is not known"):
        _phase2(sim)


def test_a_dose_declared_after_the_write(decay):
    """A number declared as one: the row is 0, and A(9) = 15 e^{-4 kb}."""
    m, sim = _phase1(decay)
    m.set_concentration("A()", 15.0)
    m.declare_ic_sensitivity({"A()": {}})
    e4 = np.exp(-4 * KB)
    np.testing.assert_allclose(_phase2(sim), [[0.0, 0.0], [-4 * 15.0 * e4, 0.0]], atol=1e-9)


def test_a_value_declared_from_the_carried_row(decay):
    """The longhand of add_concentration: declare the carried row by hand."""
    m, sim = _phase1(decay)
    carried = np.array(m._core.pending_sensitivity_seed())[0]
    m.set_concentration("A()", m.get_concentration("A()") + DOSE)
    m.declare_ic_sensitivity({"A()": dict(zip(P, carried, strict=True))})
    np.testing.assert_allclose(_phase2(sim), _increment_rows(), rtol=1e-7)


def test_adding_nothing_keeps_the_row_bit_for_bit(decay):
    runs = []
    for add in (False, True):
        m, sim = _phase1(decay)
        if add:
            m.add_concentration("A()", 0.0)
        runs.append(_phase2(sim))
    np.testing.assert_array_equal(runs[1], runs[0])


@pytest.mark.parametrize(
    ("value", "row_at_5"),
    [
        # L := L0, a dose computed from a differentiated parameter: dL/dL0 = 1.
        (lambda m: m.get_param("L0"), [0.0, 0.0, 1.0, 0.0]),
        # L := A, a value read from another species' carried state.
        (lambda m: m.get_concentration("A()"), None),
        # L := Lz = 0, the value L holds, computed from a parameter: dL/dLz = 1.
        (lambda m: m.get_param("Lz"), [0.0, 0.0, 0.0, 1.0]),
        # A number: its row is 0.
        (lambda m: 7.0, [0.0, 0.0, 0.0, 0.0]),
    ],
    ids=["parameter", "carried-state", "the-value-it-holds", "dose"],
)
def test_a_write_over_a_row_that_is_zero_is_not_taken_for_a_dose(tmp_path, value, row_at_5):
    """Nothing makes L(), so the first run leaves its row at 0. A dose and an
    increment agree there, but a value computed from a parameter or from the
    carried state does not, even one equal to the value L holds: its row came
    back 0 with no warning. Each now raises until the row is declared."""
    path = tmp_path / "decay_l.net"
    path.write_text(DECAY_AND_L_NET, encoding="utf-8")
    m = bngsim.Model.from_net(str(path))
    sim = bngsim.Simulator(m, method="ode", sensitivity_params=PL)
    sim.run(t_span=(0.0, 5.0), n_points=2, **TOL)
    carried = np.array(m._core.pending_sensitivity_seed())
    assert not carried[1].any()
    m.set_concentration("L()", value(m))
    with pytest.raises(bngsim.UsageError, match=r"row of 'L\(\)' is not known"):
        sim.run(t_span=(5.0, 9.0), n_points=2, carry_sensitivities=True, **TOL)
    row = carried[0] if row_at_5 is None else np.array(row_at_5)
    m.declare_ic_sensitivity({"L()": dict(zip(PL, row, strict=True))})
    r = sim.run(t_span=(5.0, 9.0), n_points=2, carry_sensitivities=True, **TOL)
    s = np.asarray(r.sensitivities)
    np.testing.assert_allclose(s[0, 1], row, atol=1e-12)
    np.testing.assert_allclose(s[1, 1], row * np.exp(-4 * KL), rtol=1e-7, atol=1e-12)


def test_add_concentration_on_a_fresh_model_keeps_the_initial_condition_row(decay):
    """A(t) = (A0 + 5) e^{-kb t}, so dA/dA0 = e^{-kb t}: the 5 does not take the
    initial condition's A0 away, as a set_concentration of A0 + 5 would."""
    t = np.array([0.0, 4.0])
    m = bngsim.Model.from_net(decay)
    m.add_concentration("A()", DOSE)
    r = bngsim.Simulator(m, method="ode", sensitivity_params=P).run(
        t_span=(0.0, 4.0), n_points=2, **TOL
    )
    expected = np.stack([-t * (A0 + DOSE) * np.exp(-KB * t), np.exp(-KB * t)], axis=1)
    np.testing.assert_allclose(np.asarray(r.sensitivities)[:, 0, :], expected, rtol=1e-7)


def test_add_concentration_on_a_fresh_model_after_a_write_keeps_its_literal(decay):
    """A() := 15, a literal with dA(0)/dA0 = 0, then -5 back to A0 = 10: the
    initial condition's row of 1 came back, declared {} or not."""
    for declare in (False, True):
        m = bngsim.Model.from_net(decay)
        m.set_concentration("A()", 15.0)
        if declare:
            m.declare_ic_sensitivity({"A()": {}})
        m.add_concentration("A()", -5.0)
        assert m.get_concentration("A()") == A0
        r = bngsim.Simulator(m, method="ode", sensitivity_params=P).run(
            t_span=(0.0, 1.0), n_points=2, **TOL
        )
        np.testing.assert_array_equal(np.asarray(r.sensitivities)[0, 0, :], 0.0)


def test_a_scan_from_a_state_with_an_unknown_row_raises(decay):
    m, sim = _phase1(decay)
    m.set_concentration("A()", m.get_concentration("A()") + DOSE)
    with pytest.raises(bngsim.UsageError, match="not known"):
        sim.parameter_scan("L", [0.0], t_span=(5.0, 9.0), n_points=2, **TOL)


@pytest.mark.parametrize(
    "hook, expected",
    [
        # A := 2*A0: dA/dA0 = 2.
        (lambda mm, v: mm._core.set_concentration("A()", 2 * mm.get_param("A0")), [0.0, 2.0]),
        # A := A + 5: the carried row.
        (
            lambda mm, v: mm._core.set_concentration("A()", mm.get_concentration("A()") + DOSE),
            _increment_rows()[0],
        ),
    ],
    ids=["computed", "increment"],
)
def test_an_on_point_hook_that_writes_through_the_core_is_measured(decay, hook, expected):
    """The issue's second repro came back [0, 0] for A := 2*A0."""
    _, sim = _phase1(decay)
    r = sim.parameter_scan(
        "L", [0.0], t_span=(5.0, 9.0), n_points=2, on_point=hook, squeeze=True, **TOL
    )
    np.testing.assert_allclose(np.asarray(r.sensitivities)[0, 0, :], expected, rtol=1e-6)
