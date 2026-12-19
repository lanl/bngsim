"""A population no seed species lists starts at 0.

A rule that makes a molecule of a population type maps its product, when the
model is read, to the one molecule that carries the type's count. When no seed
species listed the population, NFsim v2.0.2 printed a hint to add one with a
count of 0 and called exit(1): the Python process ended, with no exception and
no output. BioNetGen's network starts such a species at 0. bngsim carries a fix
(bngsim/carry-unseeded-population in ``scripts/vendor_nfsim.py``) that makes
the population at 0, as a seed species of count 0 would.

In ``tests/data/nfsim/population_type_without_a_seed_species.bngl`` the 40 PN
turn into QN, which no seed species lists, at rate kf nE and back at kb nE,
each unit on its own, so PN at t is binomial with the probability ``_p_pn``
gives. The back reaction reads the population made at 0, so a population left
out of the reactant lists would keep every unit in QN. The E also make RN, which
no seed species lists and no rule consumes, so the RN count is Poisson.

Each run is in a subprocess, so that an exit fails the test rather than pytest.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path

import bngsim
import pytest

pytestmark = pytest.mark.skipif(
    not getattr(bngsim, "HAS_NFSIM", False), reason="NFsim not compiled in"
)

N0, N_E, KF, KB, KR = 40, 3, 0.05, 0.02, 0.1
T_END = 10.0
SEEDS = 200


def _p_pn(t: float) -> float:
    """Probability that a unit is PN at t, with every unit PN at 0."""
    a, b = KF * N_E, KB * N_E
    return (b + a * math.exp(-(a + b) * t)) / (a + b)


_RUNS = """
import json
import sys

import bngsim

xml, seeds, t_end = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
ends, start = [], set()
for seed in range(1, seeds + 1):
    with bngsim.NfsimSession(xml) as session:
        session.initialize(seed)
        names = session.get_observable_names()
        start.add(tuple(session.get_observable_values()))
        session.step_to(t_end)
        ends.append(dict(zip(names, session.get_observable_values(), strict=True)))
print(json.dumps({"names": names, "start": sorted(start), "ends": ends}))
"""


def _run(script: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", script, *args],
        capture_output=True,
        text=True,
        timeout=600,
    )


def test_nfsim_starts_a_population_no_seed_species_lists_at_zero(data_dir: Path) -> None:
    xml = data_dir / "nfsim" / "population_type_without_a_seed_species.xml"
    proc = _run(_RUNS, str(xml), str(SEEDS), str(T_END))
    assert proc.returncode == 0, (proc.returncode, proc.stderr[-2000:])
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    start = dict(zip(out["names"], out["start"][0], strict=True))
    assert len(out["start"]) == 1 and start == {"Pop": N0, "Qop": 0, "Qsp": 0, "Rop": 0}
    ends = out["ends"]
    # Each firing moves one unit between PN and QN.
    assert {end["Pop"] + end["Qop"] for end in ends} == {N0}
    # A Species observable counts a population as a Molecules one does.
    assert all(end["Qsp"] == end["Qop"] for end in ends)
    p = _p_pn(T_END)
    band = 5 * math.sqrt(N0 * p * (1 - p) / SEEDS)
    assert sum(end["Pop"] for end in ends) / SEEDS == pytest.approx(N0 * p, abs=band)
    made = KR * N_E * T_END
    assert sum(end["Rop"] for end in ends) / SEEDS == pytest.approx(
        made, abs=5 * math.sqrt(made / SEEDS)
    )


_SAME = """
import sys

import numpy as np

import bngsim


def runs(xml):
    out = []
    for seed in range(1, 21):
        with bngsim.NfsimSession(xml) as session:
            session.initialize(seed)
            out.append(np.asarray(session.simulate(0.0, 10.0, 101).observables).copy())
    return out


unseeded, seeded = runs(sys.argv[1]), runs(sys.argv[2])
assert all(np.array_equal(a, b) for a, b in zip(unseeded, seeded, strict=True))
print("same")
"""


# The seed species the tests below add, as BioNetGen writes them.
_PN = (
    '      <Species id="{sid}"  concentration="{count}" name="PN()">\n'
    "        <ListOfMolecules>\n"
    '          <Molecule id="{sid}_M1" name="PN"/>\n'
    "        </ListOfMolecules>\n"
    "      </Species>\n"
)
_QN = _PN.replace("PN", "QN")
_RN = _PN.replace("PN", "RN")


def _with_species(xml: Path, out: Path, *species: str) -> Path:
    """``xml`` with the seed species given added, written to ``out``."""
    text = xml.read_text()
    assert text.count("    </ListOfSpecies>") == 1
    added = "".join(species)
    out.write_text(text.replace("    </ListOfSpecies>", added + "    </ListOfSpecies>"))
    return out


def test_nfsim_runs_an_unseeded_population_as_one_seeded_at_zero(
    data_dir: Path, tmp_path: Path
) -> None:
    """Seed for seed, the model runs as it does with QN() 0 and RN() 0 among
    its seed species, which NFsim v2.0.2 ran."""
    xml = data_dir / "nfsim" / "population_type_without_a_seed_species.xml"
    seeded = _with_species(
        xml,
        tmp_path / "seeded_at_zero.xml",
        _QN.format(sid="S3", count="0"),
        _RN.format(sid="S4", count="0"),
    )
    proc = _run(_SAME, str(xml), str(seeded))
    assert proc.returncode == 0, (proc.returncode, proc.stderr[-2000:])
    assert proc.stdout.strip().splitlines()[-1] == "same"


_LOAD = """
import sys

import bngsim

try:
    with bngsim.NfsimSession(sys.argv[1]) as session:
        session.initialize(1)
        session.step_to(1.0)
except Exception as exc:
    print(type(exc).__name__, repr(str(exc)))
else:
    print("ran")
"""


def test_nfsim_refuses_two_seed_species_a_population_product_matches(
    data_dir: Path, tmp_path: Path
) -> None:
    """A second seed species PN() gives the rule that makes PN two molecules to
    put its product in. NFsim v2.0.2 called exit(1) there too; the load now
    fails with an exception. QN and RN are seeded at 0 here, so the load
    reaches this check on main as well."""
    xml = _with_species(
        data_dir / "nfsim" / "population_type_without_a_seed_species.xml",
        tmp_path / "two_seed_species_of_one_population.xml",
        _PN.format(sid="S3", count="5"),
        _QN.format(sid="S4", count="0"),
        _RN.format(sid="S5", count="0"),
    )
    proc = _run(_LOAD, str(xml))
    assert proc.returncode == 0, (proc.returncode, proc.stderr[-2000:])
    last = proc.stdout.strip().splitlines()[-1]
    assert last.startswith("SimulationError"), last
    assert "more than one seed species" in last, last
