"""The ``simulate`` actions ``sbml_to_bngl`` writes for a model's fixed-time
events name their tolerances (issue #1830).

BNG2.pl runs a ``simulate`` that names none at ``atol = rtol = 1e-8``. A model
in molar units holds species below that absolute tolerance, so the actions as
written ran BIOMD0000000571 with 57 of its 76 species over 1e-4 of their peak
off the SBML, under a report that listed nothing lost. The phases now carry
``rtol`` and an ``atol`` taken from the scale of the model's species.

The last test runs BNG2.pl and skips without it.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import warnings
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim.convert import sbml_to_bngl, sbml_to_net
from bngsim.convert._bng2 import find_bng2
from bngsim.convert._protocol import Experiment, parse_bngl_protocol

pytestmark = pytest.mark.skipif(not bngsim.HAS_LIBSBML, reason="SBML conversion requires libsbml")

REPO = Path(__file__).resolve().parents[2]
NISHIO = REPO / "benchmarks" / "sbml_events" / "BIOMD0000000571.xml"

_M = '<math xmlns="http://www.w3.org/1998/Math/MathML">'
_TIME = (
    '<csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time">time</csymbol>'
)


def _sbml(
    species: dict[str, float],
    sets: dict[str, float],
    boundary: tuple[str, ...] = (),
    moving: dict[str, float] | None = None,
    catalyst: str | None = None,
    boundary_reacts: bool = False,
) -> str:
    """Each of *species* decaying at k = 0.1, and one event at t = 1 that sets
    *sets*. A species in *boundary* is a boundary condition and does not decay.
    *moving* are parameters that are not constant, which an event may set.
    *catalyst* is a species that does not decay: it is a reactant and a product
    of one more reaction, which consumes the first other species. With
    *boundary_reacts* a boundary species is its decay's reactant all the same,
    and the reaction does not change it."""
    moved = "".join(
        f'<parameter id="{pid}" value="{value!r}" constant="false"/>'
        for pid, value in (moving or {}).items()
    )
    listed = "".join(
        f'<species id="{sid}" compartment="C" initialConcentration="{x0!r}" '
        f'hasOnlySubstanceUnits="false" boundaryCondition="{str(sid in boundary).lower()}" '
        'constant="false"/>'
        for sid, x0 in species.items()
    )
    decays = "".join(
        f'<reaction id="J{sid}" reversible="false"><listOfReactants>'
        f'<speciesReference species="{sid}" stoichiometry="1" constant="true"/>'
        f"</listOfReactants><kineticLaw>{_M}<apply><times/><ci>k</ci><ci>{sid}</ci></apply>"
        "</math></kineticLaw></reaction>"
        for sid in species
        if (boundary_reacts or sid not in boundary) and sid != catalyst
    )
    if catalyst is not None:
        first = next(sid for sid in species if sid != catalyst)
        decays += (
            '<reaction id="Jcat" reversible="false"><listOfReactants>'
            f'<speciesReference species="{first}" stoichiometry="1" constant="true"/>'
            f'<speciesReference species="{catalyst}" stoichiometry="1" constant="true"/>'
            "</listOfReactants><listOfProducts>"
            f'<speciesReference species="{catalyst}" stoichiometry="1" constant="true"/>'
            f"</listOfProducts><kineticLaw>{_M}<apply><times/><ci>k</ci><ci>{first}</ci>"
            f"<ci>{catalyst}</ci></apply></math></kineticLaw></reaction>"
        )
    assignments = "".join(
        f'<eventAssignment variable="{sid}">{_M}<cn>{value!r}</cn></math></eventAssignment>'
        for sid, value in sets.items()
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">'
        '<model id="m"><listOfCompartments>'
        '<compartment id="C" size="1" spatialDimensions="3" constant="true"/>'
        f"</listOfCompartments><listOfSpecies>{listed}</listOfSpecies>"
        '<listOfParameters><parameter id="k" value="0.1" constant="true"/>'
        f"{moved}</listOfParameters>"
        f"<listOfReactions>{decays}</listOfReactions>"
        '<listOfEvents><event id="E" useValuesFromTriggerTime="true">'
        f'<trigger initialValue="true" persistent="true">{_M}<apply><geq/>{_TIME}<cn>1</cn>'
        f"</apply></math></trigger><listOfEventAssignments>{assignments}"
        "</listOfEventAssignments></event></listOfEvents></model></sbml>"
    )


def _convert(tmp_path: Path, xml: str):
    path = tmp_path / "m.xml"
    path.write_text(xml, encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sbml_to_bngl(path, None, strict=True, t_span=(0.0, 3.0), n_points=7)


def _phases(report) -> list[Experiment]:
    assert report.protocol is not None
    phases = [s for s in report.protocol.steps if isinstance(s, Experiment)]
    assert len(phases) == 2  # up to the event at t = 1, and on to the horizon
    return phases


def _tolerances(report) -> tuple[float, float]:
    """The ``(atol, rtol)`` the phases name: every phase names the same ones."""
    named = {(p.extra.get("atol"), p.extra.get("rtol")) for p in _phases(report)}
    assert len(named) == 1, named
    atol, rtol = named.pop()
    assert atol is not None and rtol is not None
    return float(atol), float(rtol)


def test_a_molar_models_phases_name_an_atol_under_its_species(tmp_path):
    """Species at 3e-9 and 7e-8: BNG2.pl's own 1e-8 is above one and a seventh
    of the other. The phases name rtol of the smaller."""
    report = _convert(tmp_path, _sbml({"A": 3e-9, "B": 7e-8}, {"A": 5e-9}))
    atol, rtol = _tolerances(report)
    assert rtol == 1e-8
    assert atol == pytest.approx(1e-8 * 3e-9, rel=1e-12, abs=0.0)


def test_the_tolerances_are_in_the_text_of_every_simulate(tmp_path):
    report = _convert(tmp_path, _sbml({"A": 3e-9, "B": 7e-8}, {"A": 5e-9}))
    calls = re.findall(r"^simulate\(\{.*\}\)$", report.output_text, flags=re.M)
    assert len(calls) == 2
    for call in calls:
        assert "atol=>3e-17" in call and "rtol=>1e-08" in call, call
    assert "continue=>1" not in calls[0] and "continue=>1" in calls[1]


def test_a_model_of_counts_keeps_bng2s_own_tolerances(tmp_path):
    """Species at 1 and 2 are above 1e-8: the phases say BNG2.pl's defaults."""
    report = _convert(tmp_path, _sbml({"A": 1.0, "B": 2.0}, {"A": 5.0}))
    assert _tolerances(report) == (1e-8, 1e-8)


def test_a_value_an_event_sets_gives_the_scale_too(tmp_path):
    """The species start at 1e-3 and 2e-3; the event sets A to 5e-7, which the
    second phase integrates from."""
    report = _convert(tmp_path, _sbml({"A": 1e-3, "B": 2e-3}, {"A": 5e-7}))
    atol, _ = _tolerances(report)
    assert atol == pytest.approx(1e-8 * 5e-7, rel=1e-12, abs=0.0)


def test_a_species_far_below_the_largest_does_not_set_the_scale(tmp_path):
    """One species at 1e-12 beside one at 0.5: the scale stops at 1e-6 of the
    largest, as the default of Simulator.run does."""
    report = _convert(tmp_path, _sbml({"A": 1e-12, "B": 0.5}, {"B": 0.25}))
    atol, _ = _tolerances(report)
    assert atol == pytest.approx(1e-8 * 0.5e-6, rel=1e-12, abs=0.0)


def test_a_boundary_species_gives_no_scale(tmp_path):
    """BNG2.pl does not integrate a ``$``-fixed species, so its value, however
    small or large, is no scale: A at 1e-9 is fixed, B and D are at 1e-3."""
    xml = _sbml({"A": 1e-9, "B": 1e-3, "D": 1e-3}, {"B": 2e-3}, boundary=("A",))
    atol, _ = _tolerances(_convert(tmp_path, xml))
    assert atol == pytest.approx(1e-8 * 1e-3, rel=1e-12, abs=0.0)


def test_a_boundary_species_a_reaction_consumes_gives_no_scale(tmp_path):
    """A is the reactant of a reaction and is held all the same: its 1e-9 is
    no scale beside species at 1e-3 that move."""
    xml = _sbml(
        {"A": 1e-9, "B": 1e-3, "D": 1e-3}, {"B": 2e-3}, boundary=("A",), boundary_reacts=True
    )
    atol, _ = _tolerances(_convert(tmp_path, xml))
    assert atol == pytest.approx(1e-8 * 1e-3, rel=1e-12, abs=0.0)


def test_a_catalyst_gives_no_scale(tmp_path):
    """E is a reactant and a product of its one reaction, so nothing changes
    it: at 1e-9 beside species at 1e-3 it does not set the scale."""
    xml = _sbml({"A": 1e-3, "B": 2e-3, "E": 1e-9}, {"A": 2e-3}, catalyst="E")
    atol, _ = _tolerances(_convert(tmp_path, xml))
    assert atol == pytest.approx(1e-8 * 1e-3, rel=1e-12, abs=0.0)


def test_species_that_all_start_at_zero_keep_bng2s_own_tolerance(tmp_path):
    """No positive value to take a scale from, but for the one the event sets."""
    report = _convert(tmp_path, _sbml({"A": 0.0, "B": 0.0}, {"A": 0.0}))
    assert _tolerances(report) == (1e-8, 1e-8)


def test_a_parameter_an_event_sets_gives_no_scale(tmp_path):
    """The loader holds a parameter an event sets as a species nothing changes.
    A rate constant of 1e6 beside species at 1e-9 put the floor, 1e-6 of the
    largest, at 1: the phases named ``atol=>1e-08`` and BNG2.pl ran the species
    0.4 to 3.6 times their peak off."""
    xml = _sbml({"A": 1e-9, "B": 2e-9}, {"kon": 2e6}, moving={"kon": 1e6})
    atol, _ = _tolerances(_convert(tmp_path, xml))
    assert atol == pytest.approx(1e-8 * 1e-9, rel=1e-12, abs=0.0)


def test_a_small_parameter_an_event_sets_leaves_a_model_of_counts_alone(tmp_path):
    xml = _sbml({"A": 14.0, "B": 60.0}, {"p": 7e-5}, moving={"p": 4e-5})
    assert _tolerances(_convert(tmp_path, xml)) == (1e-8, 1e-8)


@pytest.mark.parametrize(("start", "set_to"), [(1e-9, 0.0), (0.0, 1e-9)])
def test_species_that_start_at_zero_take_the_scale_of_a_fixed_one(tmp_path, start, set_to):
    """A stimulus held at 1e-9, or switched to it by the event, drives species
    of that size. They all start at 0, so they give no scale, and at
    ``atol=>1e-08`` BNG2.pl ran them a fifth of their peak off."""
    xml = _sbml({"S": start, "A": 0.0, "B": 0.0}, {"S": set_to}, boundary=("S",))
    atol, _ = _tolerances(_convert(tmp_path, xml))
    assert atol == pytest.approx(1e-8 * 1e-9, rel=1e-12, abs=0.0)


def test_species_that_start_at_zero_take_the_scale_of_a_parameter_an_event_sets(tmp_path):
    """Nothing else gives one: MODEL7743528808's species all start at 0, and
    the parameter its event sets to 0.0025 is what they grow to the size of."""
    xml = _sbml({"A": 0.0, "B": 0.0}, {"p": 2.5e-3}, moving={"p": 0.0})
    atol, _ = _tolerances(_convert(tmp_path, xml))
    assert atol == pytest.approx(1e-8 * 2.5e-3, rel=1e-12, abs=0.0)


def test_the_written_tolerances_read_back(tmp_path):
    """The reader of a .bngl's actions keeps what the writer wrote."""
    report = _convert(tmp_path, _sbml({"A": 3e-9, "B": 7e-8}, {"A": 5e-9}))
    actions = report.output_text[report.output_text.index("begin actions") :]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        read = parse_bngl_protocol(actions)
    phases = [s for s in read.steps if isinstance(s, Experiment)]
    assert len(phases) == 2
    for phase in phases:
        assert float(phase.extra["atol"]) == pytest.approx(3e-17, rel=1e-12, abs=0.0)
        assert float(phase.extra["rtol"]) == 1e-8


def test_the_issues_model_names_a_tolerance_below_its_species():
    """BIOMD0000000571: the species BNG2.pl integrates start between 1.8e-13 and
    1e-4. The scale is 1e-6 of the largest, far under 1e-8."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = sbml_to_bngl(NISHIO, None, strict=True, t_span=(0.0, 1000.0), n_points=201)
        model = bngsim.Model.from_sbml(NISHIO)
    assert report.ok and not report.lossy and not report.dropped
    atol, rtol = _tolerances(report)
    state = np.asarray(model.get_state())[~np.asarray(model._core.species_is_fixed, dtype=bool)]
    assert rtol == 1e-8
    assert atol == pytest.approx(1e-8 * 1e-6 * state.max(), rel=1e-12, abs=0.0)
    assert atol < 1e-8 * 1e-8


def test_sbml_to_nets_dropped_events_note_names_sbml_to_bngl(tmp_path):
    """The note said to "emit them as a SED-ML sidecar", which no converter
    does for an event; ``sbml_to_bngl`` carries the fixed-time ones."""
    path = tmp_path / "m.xml"
    path.write_text(_sbml({"A": 1.0, "B": 2.0}, {"A": 5.0}), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = sbml_to_net(path, None, strict=False)
    notes = [n for n in report.dropped if "event" in n]
    assert len(notes) == 1
    assert "sbml_to_bngl" in notes[0] and "SED-ML sidecar" not in notes[0]


_BNG2 = find_bng2()


@pytest.mark.skipif(
    _BNG2 is None or shutil.which("perl") is None, reason="BNG2.pl / perl not available"
)
def test_bng2_runs_the_issues_model_onto_the_sbml(tmp_path):
    """BNG2.pl on the actions as written, against bngsim on the SBML at tight
    tolerances, at every output time but the event's: no species is over 1e-4
    of its peak off. With no tolerances in the actions, 57 of 76 were, the
    worst at 2.6 times its peak."""
    assert _BNG2 is not None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sbml_to_bngl(
            NISHIO, tmp_path / "nishio.bngl", strict=True, t_span=(0.0, 1000.0), n_points=201
        )
    env = {**os.environ, "BNGPATH": str(_BNG2.parent)}
    proc = subprocess.run(
        ["perl", str(_BNG2), "--outdir", str(tmp_path), str(tmp_path / "nishio.bngl")],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
    )
    gdat = tmp_path / "nishio.gdat"
    assert gdat.is_file(), proc.stdout[-1500:] + proc.stderr[-500:]
    names = gdat.read_text().splitlines()[0].lstrip("#").split()
    rows = np.loadtxt(gdat)
    rows = rows[np.r_[True, np.diff(rows[:, 0]) > 0]]  # the event's time is written twice
    times = rows[:, 0]
    assert times[-1] == 1000.0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = bngsim.Model.from_sbml(NISHIO)
        result = bngsim.Simulator(model, method="ode").run(
            sample_times=[float(t) for t in times], rtol=1e-10, atol=1e-14
        )
    species = np.asarray(result.species)
    away = np.abs(times - 500.0) > 1e-9
    compared = 0
    off = {}
    for j, name in enumerate(result.species_names):
        sid = name.split(":")[-1].replace("()", "").lstrip("@")
        if sid not in names:
            continue
        compared += 1
        ours = species[away, j]
        peak = float(np.max(np.abs(ours))) or 1.0
        error = float(np.max(np.abs(rows[away, names.index(sid)] - ours))) / peak
        if error > 1e-4:
            off[sid] = error
    assert compared == 76
    assert off == {}
