"""Issue #2120: a species set off its initial condition stays off it.

``set_concentration`` gives a species a literal start: its initial condition no
longer reaches it, so its parameter-graph sensitivity seed is dropped (GH #113)
and ``set_param`` does not re-dose it (issue #79). Both read "off its initial
condition" as a value test, ``concentration != initial_conc``. A ``set_param``
that moved the condition onto the value set made the two equal again, and the
species was taken for its condition: dB/dk0 = 2 where a central difference over
the same calls gives 0, and the next write of k0 re-dosed the caller's B away.

Each case is checked against a central difference over the same calls, with
Richardson extrapolation, or against the value the caller set.
"""

from __future__ import annotations

from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import Simulator, _check

# B starts at 2*k0 (an initialAssignment), and decays into D at kr.
SBML = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
  <model id="ia">
    <listOfCompartments>
      <compartment id="c" size="1" spatialDimensions="3" constant="true"/>
    </listOfCompartments>
    <listOfSpecies>
      <species id="B" compartment="c" initialConcentration="0"
               hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
      <species id="D" compartment="c" initialConcentration="0"
               hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
    </listOfSpecies>
    <listOfParameters>
      <parameter id="k0" value="1.5" constant="true"/>
      <parameter id="kr" value="0.05" constant="true"/>
    </listOfParameters>
    <listOfInitialAssignments>
      <initialAssignment symbol="B">
        <math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><times/><cn>2</cn><ci>k0</ci></apply>
        </math>
      </initialAssignment>
    </listOfInitialAssignments>
    <listOfReactions>
      <reaction id="J1" reversible="false">
        <listOfReactants>
          <speciesReference species="B" stoichiometry="1" constant="true"/>
        </listOfReactants>
        <listOfProducts>
          <speciesReference species="D" stoichiometry="1" constant="true"/>
        </listOfProducts>
        <kineticLaw>
          <math xmlns="http://www.w3.org/1998/Math/MathML">
            <apply><times/><ci>kr</ci><ci>B</ci></apply>
          </math>
        </kineticLaw>
      </reaction>
    </listOfReactions>
  </model>
</sbml>
"""

# A <-> B, A's start the parameter A0 itself (the .net reader's direct ref).
NET = """\
begin parameters
    1 kf  1
    2 kr  0.5
    3 A0  1.5
end parameters
begin species
    1 A() A0
    2 B() 0
end species
begin reactions
    1 1 2 kf
    2 2 1 kr
end reactions
begin groups
    1 Atot 1
end groups
"""

# A declared in amounts, 10 in c of size 2: its stored start is 10/c.
AMOUNT = (
    SBML.replace('size="1"', 'size="2"')
    .replace(
        '<species id="B" compartment="c" initialConcentration="0"\n'
        '               hasOnlySubstanceUnits="false"',
        '<species id="B" compartment="c" initialAmount="10"\n'
        '               hasOnlySubstanceUnits="true"',
    )
    .replace(
        """    <listOfInitialAssignments>
      <initialAssignment symbol="B">
        <math xmlns="http://www.w3.org/1998/Math/MathML">
          <apply><times/><cn>2</cn><ci>k0</ci></apply>
        </math>
      </initialAssignment>
    </listOfInitialAssignments>
""",
        "",
    )
)

TIMES = {"t_span": (0.0, 5.0), "n_points": 6}
TIGHT = {"rtol": 1e-10, "atol": 1e-12}


def _sbml(tmp_path: Path, text: str = SBML) -> bngsim.Model:
    path = tmp_path / "m.xml"
    path.write_text(text, encoding="utf-8")
    return bngsim.Model.load(str(path))


def _net(tmp_path: Path) -> bngsim.Model:
    path = tmp_path / "ab.net"
    path.write_text(NET, encoding="utf-8")
    return bngsim.Model.from_net(str(path))


def _coincident(tmp_path: Path, k0: float = 2.0) -> bngsim.Model:
    """B set to 4 over the file's 3, then k0 moved to 2, where the file's
    condition gives B 4 too: the case of the issue."""
    m = _sbml(tmp_path)
    m.set_concentration("B", 4.0)
    m.set_param("k0", k0)
    return m


def _central(trajectory, theta: float) -> np.ndarray:
    """dY/dθ by central differences at h and h/2, Richardson-extrapolated."""

    def at(h: float) -> np.ndarray:
        return (trajectory(theta + h) - trajectory(theta - h)) / (2.0 * h)

    h = 1e-3 * max(abs(theta), 1.0)
    return (4.0 * at(h / 2.0) - at(h)) / 3.0


def _sens(model: bngsim.Model, param: str, species: str) -> np.ndarray:
    r = Simulator(model, method="ode", sensitivity_params=[param]).run(**TIMES, **TIGHT)
    return np.asarray(r.sensitivities)[:, r.species_names.index(species), 0]


# ─── The issue ───────────────────────────────────────────────────────────────


def test_a_set_species_keeps_a_zero_seed_where_set_param_moves_its_condition_onto_it(tmp_path):
    def b(k0: float) -> np.ndarray:
        return (
            Simulator(_coincident(tmp_path, k0), method="ode").run(**TIMES, **TIGHT).species["B"]
        )

    oracle = _central(b, 2.0)
    assert np.allclose(oracle, 0.0, atol=1e-9)
    bngsim_b = _sens(_coincident(tmp_path), "k0", "B")
    np.testing.assert_allclose(bngsim_b, oracle, atol=1e-7)
    # D, downstream of B, likewise follows nothing of k0.
    np.testing.assert_allclose(_sens(_coincident(tmp_path), "k0", "D"), 0.0, atol=1e-7)
    assert _coincident(tmp_path).effective_ic_sensitivity() == {}
    assert _coincident(tmp_path)._core.ic_superseded_species.tolist() == [0]


def test_the_next_set_param_leaves_the_value_the_caller_set(tmp_path):
    # The re-dose half of the same rule: B read as its condition, the next
    # write of k0 set it to 2*k0 = 5 over the caller's 4, with no word.
    m = _coincident(tmp_path)
    m.set_param("k0", 2.5)
    assert m.get_concentration("B") == 4.0
    assert Simulator(m, method="ode").run(**TIMES).species["B"][0] == 4.0
    # reset() takes it back to its condition, which follows k0 again.
    m.reset()
    assert m.get_concentration("B") == 5.0
    assert m._core.ic_superseded_species.tolist() == []
    m.set_param("k0", 3.0)
    assert m.get_concentration("B") == 6.0


def test_a_net_species_named_by_its_parameter_and_the_core_seeding(tmp_path, monkeypatch):
    # `A() A0`: the core's own refs, which the C++ fallback seeds where no
    # seeds are handed to it, and the steady state's seeding too.
    def coincident() -> bngsim.Model:
        m = _net(tmp_path)
        m.set_concentration("A()", 4.0)
        m.set_param("A0", 4.0)
        return m

    def steady(model: bngsim.Model) -> float:
        ss = Simulator(model, method="ode").steady_state(sensitivity_params=["A0"])
        return float(np.asarray(ss.sensitivities_observables)[0, 0])

    def a(a0: float) -> np.ndarray:
        m = _net(tmp_path)
        m.set_concentration("A()", 4.0)
        m.set_param("A0", a0)
        return Simulator(m, method="ode").run(**TIMES, **TIGHT).species["A()"]

    np.testing.assert_allclose(_central(a, 4.0), 0.0, atol=1e-9)
    assert np.allclose(_sens(coincident(), "A0", "A()"), 0.0, atol=1e-9)
    assert steady(coincident()) == 0.0
    # Where nothing is handed to the core (no sympy), its own loops seed.
    import bngsim._codegen as codegen

    monkeypatch.setattr(codegen, "compute_ic_param_sens_seed", lambda core: [])
    assert coincident()._ic_sensitivity_triples() == ([], False)
    assert np.allclose(_sens(coincident(), "A0", "A()"), 0.0, atol=1e-9)
    assert steady(coincident()) == 0.0
    assert coincident().effective_ic_sensitivity() == {}
    # Control: unset, A follows A0 through both loops (dA_ss/dA0 = kr/(kf+kr)).
    assert np.allclose(_sens(_net(tmp_path), "A0", "A()")[0], 1.0)
    assert steady(_net(tmp_path)) == pytest.approx(1.0 / 3.0, rel=1e-6)


def test_a_compartment_size_that_moves_an_amount_onto_a_set_value(tmp_path):
    # B, 10 in amounts, starts at 10/c. Set to 4 at c = 2 (5), then c = 2.5
    # moves its start onto 4: B stays the caller's, and c = 5 leaves it there.
    def model(c: float) -> bngsim.Model:
        m = _sbml(tmp_path, AMOUNT)
        m.set_concentration("B", 4.0)
        m.set_param("c", c)
        return m

    def b0(c: float) -> np.ndarray:
        return Simulator(model(c), method="ode").run(**TIMES, **TIGHT).species["B"][:1]

    assert model(2.5).get_concentration("B") == 4.0
    np.testing.assert_allclose(_central(b0, 2.5), 0.0, atol=1e-9)
    assert _sens(model(2.5), "c", "B")[0] == 0.0
    m = model(2.5)
    m.set_param("c", 5.0)
    assert m.get_concentration("B") == 4.0


def test_set_state_marks_each_species_it_takes_off_its_condition(tmp_path):
    def model() -> bngsim.Model:
        m = _sbml(tmp_path)
        state = m.get_state()
        state[m.species_names.index("B")] = 4.0
        m.set_state(state)
        m.set_param("k0", 2.0)
        return m

    assert model()._core.ic_superseded_species.tolist() == [0]
    assert np.allclose(_sens(model(), "k0", "B"), 0.0, atol=1e-9)
    m = model()
    m.set_param("k0", 2.5)
    assert m.get_concentration("B") == 4.0


def test_a_species_set_to_the_value_its_condition_gives_still_follows_it(tmp_path):
    """Control: the ambiguous case GH #113 keeps the condition for, by
    set_concentration and by set_state alike, before and after this fix."""
    m = _sbml(tmp_path)
    m.set_concentration("B", 3.0)
    m.set_param("k0", 2.0)
    assert m.get_concentration("B") == 4.0
    assert _sens(m, "k0", "B")[0] == pytest.approx(2.0)
    m = _coincident(tmp_path)
    m.set_state(m.get_state())
    assert _sens(m, "k0", "B")[0] == pytest.approx(2.0)


# ─── What puts a state back puts the mark back ───────────────────────────────


def test_the_mark_survives_a_scan_snapshots_replicates_and_a_clone(tmp_path):
    # A scan over k0 from the case: every point starts B at the caller's 4,
    # as it does where the condition gives B another value. It re-dosed B to
    # 2*k0 at each point, the scan's own restore reading the mark from values.
    m = _coincident(tmp_path)
    with pytest.warns(bngsim.ScanDoseWarning, match="'B'"):
        points = Simulator(m, method="ode").parameter_scan("k0", [1.0, 3.0], **TIMES)
    assert [p.species["B"][0] for p in points] == [4.0, 4.0]
    assert m.get_concentration("B") == 4.0 and m._core.ic_superseded_species.tolist() == [0]

    def holds(model: bngsim.Model) -> bool:
        model.set_param("k0", 2.5)
        return model.get_concentration("B") == 4.0

    # A named snapshot, restored after a reset.
    m = _coincident(tmp_path)
    m.save_concentrations("dose")
    m.reset()
    m.restore_concentrations("dose")
    assert holds(m)
    # A snapshot restored is an assignment of its values: B saved at 3, the
    # condition at k0 = 1.5, restored at k0 = 2 (B's condition 4), is the
    # caller's 3 from then on, where k0 = 1.5 moves the condition onto it.
    m = _sbml(tmp_path)
    m.save_concentrations("unset")
    m.set_param("k0", 2.0)
    m.restore_concentrations("unset")
    m.set_param("k0", 1.5)
    m.set_param("k0", 2.5)
    assert m.get_concentration("B") == 3.0
    # Simulator.snapshot, restored after a run, and on a model at k0 = 2 that
    # no run advanced, where restore's set_concentration of B = 4 is the
    # value B's condition gives: the snapshot's mark goes back with it.
    m = _coincident(tmp_path)
    sim = Simulator(m, method="ode")
    snap = sim.snapshot()
    sim.run(**TIMES)
    sim.restore(snap)
    assert holds(m)
    other = _sbml(tmp_path)
    other.set_param("k0", 2.0)
    Simulator(other, method="ode").restore(snap)
    assert holds(other)
    # run_replicates puts the model back as it found it.
    m = _coincident(tmp_path)
    Simulator(m, method="ssa").run_replicates(2, t_span=(0, 1), n_points=2, seed=1)
    assert holds(m)
    # A clone keeps it.
    assert holds(_coincident(tmp_path).clone())


def test_a_failed_run_from_the_initial_state_puts_the_mark_back(tmp_path, monkeypatch):
    m = _coincident(tmp_path)
    sim = Simulator(m, method="ode")

    def fail(*a, **kw):
        raise RuntimeError("no solve")

    with monkeypatch.context() as patch:
        patch.setattr(Simulator, "_ode_run", fail)
        with pytest.raises(bngsim.SimulationError):
            sim.run(**TIMES, start="initial")
    assert m.get_concentration("B") == 4.0 and m._core.ic_superseded_species.tolist() == [0]
    m.set_param("k0", 2.5)
    assert m.get_concentration("B") == 4.0


def test_a_saved_baseline_is_seeded_by_no_parameter_in_the_core_seeding(tmp_path, monkeypatch):
    # After save_concentrations() no parameter reaches a species' start. The
    # core's own seeding, where nothing is handed to it, seeded A from A0 = 1
    # (dA/dA0 = 1 at the start, a central difference 0), and
    # effective_ic_sensitivity reported the same row.
    import bngsim._codegen as codegen

    monkeypatch.setattr(codegen, "compute_ic_param_sens_seed", lambda core: [])

    def saved(a0: float = 1.5) -> bngsim.Model:
        m = _net(tmp_path)
        m.set_concentration("A()", 4.0)
        m.save_concentrations()
        m.set_param("A0", a0)
        return m

    def a(a0: float) -> np.ndarray:
        return Simulator(saved(a0), method="ode").run(**TIMES, **TIGHT).species["A()"]

    np.testing.assert_allclose(_central(a, 1.5), 0.0, atol=1e-9)
    assert np.allclose(_sens(saved(), "A0", "A()"), 0.0, atol=1e-9)
    assert saved().effective_ic_sensitivity() == {}


# ─── The record, a rerun and the engine checks ───────────────────────────────


def test_the_record_and_a_rerun_say_the_start_is_the_callers(tmp_path):
    r = Simulator(_coincident(tmp_path), method="ode", sensitivity_params=["k0"]).run(**TIMES)
    assert r.record["run"]["concentrations_set"] == {"B": 4.0}
    again = r.rerun()
    b = r.species_names.index("B")
    assert np.asarray(again.sensitivities)[0, b, 0] == 0.0
    assert again.record["run"]["concentrations_set"] == {"B": 4.0}
    (c,) = r.check(["sensitivity"])["checks"]
    assert c["status"] == "pass", c
    # A mark the model's own record of set species does not explain (a write
    # past set_concentration, then the condition moved onto it) is no claim.
    m = _sbml(tmp_path)
    m._core.set_concentration("B", 4.0)
    m.set_param("k0", 2.0)
    r = Simulator(m, method="ode").run(**TIMES)
    assert r.record["run"]["concentrations_set"] is None
    # A species set to the value its condition gives follows it, and is no
    # start of the caller's.
    m = _sbml(tmp_path)
    m.set_concentration("B", 3.0)
    r = Simulator(m, method="ode").run(**TIMES)
    assert r.record["run"]["concentrations_set"] == {}


def test_the_engines_are_given_a_set_start_equal_to_the_files(tmp_path):
    # The file at k0 = 2 starts B at 4, the caller's value: the engines are
    # given it all the same, since its derivative is 0 in bngsim and the
    # file's is 2 (AMICI read it from the file and gave a false diff).
    path = tmp_path / "m.xml"
    path.write_text(SBML, encoding="utf-8")
    m = bngsim.Model.load(str(path))
    m.set_concentration("B", 4.0)
    m.set_param("k0", 2.0)
    r = Simulator(m, method="ode", sensitivity_params=["k0"]).run(**TIMES)
    run = _check.file_run(_check._Context(r, r.record, None), "second_engine", "libRoadRunner")
    assert isinstance(run, _check.FileRun), run
    assert run.starts == {"B": 4.0} and run.parameters == {"k0": 2.0}
