"""Forward sensitivities carried across a species reset between ODE phases (issue #1950).

BNGL's ``simulate; setConcentration("S", "2*S0"); simulate`` writes one species
between two phases of a protocol whose state carries over. The species written
starts the next phase at the value given, with the derivative of that value: the
row ``declare_ic_sensitivity`` gives, ``{}`` for a literal (a write the next run
cannot know the row of raises, issue #2194). Every other species is still
the earlier phase's ``x(θ)``, with the derivative that phase left. A
``set_concentration`` used to drop the whole carried seed, so a run with
``carry_sensitivities=True`` after it raised, and no public call gave the answer,
which a parameter scan's ``on_point`` hook already computed.
"""

import bngsim
import numpy as np
import pytest

# The issue's model: two independent decays, so every sensitivity is closed form.
DECAYS_NET = """\
begin parameters
    1 kd    0.3
    2 S0    2.0
    3 kb    0.1
    4 A0    10
end parameters
begin species
    1 S() S0
    2 A() A0
end species
begin reactions
    1 1 0 kd
    2 2 0 kb
end reactions
"""

# A coupled one, checked against central differences: S binds A into C, and S
# decays, so the row carried for A and C feeds the reset species' phase too.
BINDING_NET = """\
begin parameters
    1 kf    0.5
    2 kr    0.2
    3 kd    0.3
    4 S0    2.0
    5 A0    3.0
end parameters
begin species
    1 S() S0
    2 A() A0
    3 C() 0
end species
begin reactions
    1 1,2 3 kf
    2 3 1,2 kr
    3 1 0 kd
end reactions
"""

P = ["kd", "S0", "kb", "A0"]
TOL = dict(rtol=1e-10, atol=bngsim.ExactAtol(1e-12))
KD, S0, KB, A0 = 0.3, 2.0, 0.1, 10.0
iS, iA = 0, 1


@pytest.fixture
def decays(tmp_path):
    path = tmp_path / "decays.net"
    path.write_text(DECAYS_NET, encoding="utf-8")
    return str(path)


@pytest.fixture
def binding(tmp_path):
    path = tmp_path / "binding.net"
    path.write_text(BINDING_NET, encoding="utf-8")
    return str(path)


def _phase1(net):
    m = bngsim.Model.from_net(net)
    sim = bngsim.Simulator(m, method="ode", sensitivity_params=P)
    sim.run(t_span=(0.0, 5.0), n_points=2, **TOL)
    return m, sim


def _phase2(sim):
    r = sim.run(t_span=(5.0, 9.0), n_points=2, carry_sensitivities=True, **TOL)
    return np.asarray(r.sensitivities)


def _a_row(t):
    """(dA/dkd, dA/dS0, dA/dkb, dA/dA0) of A = A0 e^{-kb t}, carried untouched."""
    e = np.exp(-KB * t)
    return np.array([0.0, 0.0, -A0 * t * e, e])


def _s_row_after(t, s5, ds5_dS0):
    """S's row at time t of phase 2, from S(5) = s5 with dS(5)/dS0 = ds5_dS0."""
    u = t - 5.0
    e = np.exp(-KD * u)
    return np.array([-s5 * u * e, ds5_dS0 * e, 0.0, 0.0])


class TestTheIssuesProtocol:
    def test_a_literal_reset_carries_every_other_species(self, decays):
        m, sim = _phase1(decays)
        m.set_concentration("S()", 4.0)
        m.declare_ic_sensitivity({"S()": {}})
        s = _phase2(sim)
        np.testing.assert_allclose(s[0, iS], [0.0, 0.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(s[1, iS], _s_row_after(9.0, 4.0, 0.0), rtol=1e-7)
        np.testing.assert_allclose(s[0, iA], _a_row(5.0), rtol=1e-7)
        np.testing.assert_allclose(s[1, iA], _a_row(9.0), rtol=1e-7)

    def test_a_declared_reset_is_the_closed_form(self, decays):
        m, sim = _phase1(decays)
        m.set_concentration("S()", 2 * m.get_param("S0"))
        m.declare_ic_sensitivity({"S()": {"S0": 2.0}})
        s = _phase2(sim)
        # The issue's numbers: dS/dS0 = 2 at 5+, 2 e^-1.2 = 0.602388 at 9;
        # dS/dkd = -16 e^-1.2 = -4.81911 and dA/dkb = -90 e^-0.9 = -36.5913 at 9.
        np.testing.assert_allclose(s[0, iS], [0.0, 2.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(s[1, iS], [-4.81910739, 0.60238842, 0.0, 0.0], rtol=1e-7)
        np.testing.assert_allclose(s[0, iA], [0.0, 0.0, -30.32653299, 0.60653066], rtol=1e-7)
        np.testing.assert_allclose(s[1, iA], [0.0, 0.0, -36.59126938, 0.40656966], rtol=1e-7)

    def test_it_matches_the_scan_that_already_had_it(self, decays, tmp_path):
        """A one-point parameter_scan whose on_point hook makes the reset measured
        this closed form already; the run gives it too, declared."""
        path = tmp_path / "decays_lig.net"
        path.write_text(
            DECAYS_NET.replace("    4 A0    10\n", "    4 A0    10\n    5 Lig   0\n"),
            encoding="utf-8",
        )
        m, sim = _phase1(str(path))
        hook = lambda model, v: model.set_concentration("S()", 2 * model.get_param("S0"))  # noqa: E731
        scan = sim.parameter_scan(
            "Lig", [0.0], t_span=(5.0, 9.0), n_points=2, on_point=hook, squeeze=True, **TOL
        )
        m.set_concentration("S()", 2 * m.get_param("S0"))
        m.declare_ic_sensitivity({"S()": {"S0": 2.0}})
        s = _phase2(sim)
        np.testing.assert_allclose(s, np.asarray(scan.sensitivities), rtol=1e-6, atol=1e-9)

    def test_a_third_phase_continues_from_the_second(self, decays):
        """The scan puts the model back where it found it, so it gave no third
        phase; the run leaves the second phase's seed for one."""
        m, sim = _phase1(decays)
        m.set_concentration("S()", 2 * m.get_param("S0"))
        m.declare_ic_sensitivity({"S()": {"S0": 2.0}})
        _phase2(sim)
        r = sim.run(t_span=(9.0, 12.0), n_points=2, carry_sensitivities=True, **TOL)
        s = np.asarray(r.sensitivities)
        np.testing.assert_allclose(s[1, iS], _s_row_after(12.0, 2 * S0, 2.0), rtol=1e-7)
        np.testing.assert_allclose(s[1, iA], _a_row(12.0), rtol=1e-7)

    def test_a_write_after_restoring_a_saved_state(self, decays):
        """BNG2.pl's resetConcentrations("eq") then setConcentration: the restored
        seed is carried, with the written row replaced."""
        m, sim = _phase1(decays)
        m.save_concentrations("eq")
        sim.run(t_span=(5.0, 7.0), n_points=2, carry_sensitivities=True, **TOL)
        m.restore_concentrations("eq")
        m.set_concentration("S()", 4.0)
        m.declare_ic_sensitivity({"S()": {}})
        s = _phase2(sim)
        np.testing.assert_allclose(s[0, iS], [0.0, 0.0, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(s[1, iS], _s_row_after(9.0, 4.0, 0.0), rtol=1e-7)
        np.testing.assert_allclose(s[1, iA], _a_row(9.0), rtol=1e-7)


class TestTheSeedTheWriteLeaves:
    def test_only_the_written_row_changes(self, decays):
        """The written row is left unknown (NaN), for the next run to refuse
        until it is declared (issue #2194)."""
        m, _ = _phase1(decays)
        core = m._core
        before = np.array(core.pending_sensitivity_seed())
        m.set_concentration("S()", 4.0)
        after = np.array(core.pending_sensitivity_seed())
        assert list(core.pending_sensitivity_seed_param_names) == P
        assert np.isnan(after[iS]).all()
        np.testing.assert_array_equal(after[iA], before[iA])
        # Still a carried state: a run must opt in.
        assert core.ic_state_dirty is True

    def test_a_declared_row_names_every_column(self, decays):
        """A declared row is fully specified, as in a scan: a parameter it does not
        name gets 0, and one that is not differentiated is not a column."""
        m, _ = _phase1(decays)
        m.declare_ic_sensitivity({"A()": {"A0": 0.5, "kd": 7.0}, "S()": {}})
        seed = np.array(m._core.pending_sensitivity_seed())
        np.testing.assert_array_equal(seed[iA], [7.0, 0.0, 0.0, 0.5])
        np.testing.assert_array_equal(seed[iS], np.zeros(len(P)))

    def test_a_parameter_requested_twice_gets_the_declared_value_twice(self, decays):
        m = bngsim.Model.from_net(decays)
        sim = bngsim.Simulator(m, method="ode", sensitivity_params=["S0", "kd", "S0"])
        sim.run(t_span=(0.0, 5.0), n_points=2, **TOL)
        m.set_concentration("S()", 2 * m.get_param("S0"))
        m.declare_ic_sensitivity({"S()": {"S0": 2.0}})
        seed = np.array(m._core.pending_sensitivity_seed())
        np.testing.assert_array_equal(seed[iS], [2.0, 0.0, 2.0])

    def test_a_write_after_the_declaration_drops_it(self, decays):
        m, _ = _phase1(decays)
        m.declare_ic_sensitivity({"S()": {"S0": 2.0}})
        m.set_concentration("S()", 4.0)
        assert np.isnan(np.array(m._core.pending_sensitivity_seed())[iS]).all()
        assert "S()" not in m._declared_ic_sens

    def test_a_fresh_model_has_no_seed_to_keep(self, decays):
        m = bngsim.Model.from_net(decays)
        m.set_concentration("S()", 4.0)
        m.declare_ic_sensitivity({"S()": {"S0": 2.0}})
        assert m._core.has_pending_sensitivity_seed is False

    def test_a_run_without_the_opt_in_still_raises(self, decays):
        m, sim = _phase1(decays)
        m.set_concentration("S()", 4.0)
        with pytest.raises(bngsim.SimulationError, match="carried-over species state"):
            sim.run(t_span=(5.0, 9.0), n_points=2, **TOL)

    def test_simulator_restore_leaves_no_seed(self, decays):
        """Simulator.restore writes every species of a snapshot, which holds no
        dx/dθ: a carry run after it raises, as it did when each write dropped the
        seed, rather than start every row at 0."""
        m, sim = _phase1(decays)
        snap = sim.snapshot()
        sim.run(t_span=(5.0, 7.0), n_points=2, carry_sensitivities=True, **TOL)
        sim.restore(snap)
        assert m._core.has_pending_sensitivity_seed is False
        with pytest.raises(bngsim.SimulationError, match="no matching forward-sensitivity seed"):
            sim.run(t_span=(5.0, 9.0), n_points=2, carry_sensitivities=True, **TOL)


def test_a_three_phase_protocol_matches_central_differences(binding):
    """Equilibrate, reset S := 2*S0, run, then a third phase, on a network where the
    carried rows of A and C feed S's: every phase's sensitivities against central
    differences of plain solves at a tighter tolerance."""
    params = ["kf", "kr", "kd", "S0", "A0"]
    spans = [(0.0, 4.0), (4.0, 8.0), (8.0, 10.0)]

    def protocol(sim, model, *, sens):
        out = []
        for k, span in enumerate(spans):
            if k == 1:
                model.set_concentration("S()", 2 * model.get_param("S0"))
                if sens:
                    model.declare_ic_sensitivity({"S()": {"S0": 2.0}})
            kw = {"carry_sensitivities": True} if sens and k > 0 else {}
            tol = TOL if sens else dict(rtol=1e-12, atol=bngsim.ExactAtol(1e-14))
            r = sim.run(t_span=span, n_points=5, **tol, **kw)
            out.append(np.asarray(r.sensitivities if sens else r.species))
        return np.concatenate(out)

    m = bngsim.Model.from_net(binding)
    got = protocol(bngsim.Simulator(m, method="ode", sensitivity_params=params), m, sens=True)

    plain_model = bngsim.Model.from_net(binding)
    plain = bngsim.Simulator(plain_model, method="ode")
    cols = []
    for p in params:
        nominal = plain_model.get_param(p)
        h = 1e-5 * abs(nominal)
        trajectories = []
        for value in (nominal + h, nominal - h):
            plain_model.set_param(p, value)
            plain_model.reset()
            trajectories.append(protocol(plain, plain_model, sens=False))
        plain_model.set_param(p, nominal)
        cols.append((trajectories[0] - trajectories[1]) / (2 * h))
    fd = np.stack(cols, axis=-1)
    peak = np.max(np.abs(fd), axis=0, keepdims=True)
    assert np.max(np.abs(got - fd) / np.maximum(peak, 1e-12)) < 1e-6
    # The reset is in there: dS/dS0 starts the second phase at 2.
    assert got[5, 0, params.index("S0")] == pytest.approx(2.0, abs=1e-12)
