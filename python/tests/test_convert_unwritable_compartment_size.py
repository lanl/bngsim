"""A compartment size the SBML model refuses to change is not written as a
free parameter (issue #1992).

``Model.unwritable_compartment_size_params`` lists the compartment sizes of an
SBML model that ``set_param`` refuses: here, a size an initialAssignment folds
into another compartment's size (``c2 = 2*c1``), a quantity no parameter
holds. They are not in ``Model.frozen_params``, which the converters read
(issue #1792), so ``sbml_to_net`` and ``sbml_to_bngl`` wrote one as an ordinary
parameter, and the model loaded from the file took the write: it moved a rate
law that names the size and not the volume the species are divided by, which
the file holds as a number.

Now such a size is handled as a frozen parameter is: left out of the file
where nothing in it reads the size, and marked ``folded_at_load=`` where
something does, so that the model loaded from the file refuses the write.

Oracle: closed forms. ``A`` in ``c1`` (size 2), ``B`` in ``c2``, concentrations.

* ``A -> B`` at ``k A c1`` (the issue's model): ``dA/dt = -k A``, so
  ``A(t) = exp(-k t)`` and ``B(t) = (1 - exp(-k t)) c1 / c2 = (1 - exp(-k t)) / 2``,
  whatever ``c1`` is, since ``c2 = 2 c1``.
* ``A -> 0`` at ``k A c1``: ``A(t) = exp(-k t)``. The file folds ``c1`` into
  numbers and names it nowhere else.
* ``A -> 0`` at ``k A``: ``A(t) = exp(-k t / c1)``. The file reads ``c1`` in
  the rate's volume ratio.
"""

from __future__ import annotations

import math
import shutil
import warnings
from pathlib import Path
from types import SimpleNamespace

import bngsim
import pytest
from bngsim import ParameterError
from bngsim.convert import _frozen, sbml_to_bngl, sbml_to_net
from bngsim.convert._bng2 import find_bng2

needs_sbml = pytest.mark.skipif(not bngsim.HAS_LIBSBML, reason="SBML loading requires libsbml")

_FOUND = find_bng2()
BNG2 = Path(_FOUND).resolve() if _FOUND else None
HAS_BNG2 = BNG2 is not None and BNG2.is_file() and bool(shutil.which("perl"))
needs_bng2 = pytest.mark.skipif(not HAS_BNG2, reason="BNG2.pl not found")

K, C1 = 1.0, 2.0
# As in test_convert_frozen_parameters.py: the solver's default tolerances are
# 1e-8, and 1e-6 is orders below the smallest effect tested (e^-2 against e^-3).
REL = 1e-6
MATH = 'xmlns="http://www.w3.org/1998/Math/MathML"'
TIMES = "<apply><times/>{}</apply>"


def _sbml(*, product: bool, law_reads_c1: bool) -> str:
    """``A -> B`` (*product*) or ``A -> 0`` in ``c1``, with ``c2 = 2*c1`` set by
    an initialAssignment, at ``k A c1`` or at ``k A``."""
    names = "<ci>k</ci><ci>A</ci>" + ("<ci>c1</ci>" if law_reads_c1 else "")
    products = (
        '<listOfProducts><speciesReference species="B" stoichiometry="1" constant="true"/>'
        "</listOfProducts>"
        if product
        else ""
    )
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
 <model id="sizes">
  <listOfCompartments>
   <compartment id="c1" size="{C1}" constant="true"/>
   <compartment id="c2" constant="true"/>
  </listOfCompartments>
  <listOfSpecies>
   <species id="A" compartment="c1" initialConcentration="1" hasOnlySubstanceUnits="false"
    boundaryCondition="false" constant="false"/>
   <species id="B" compartment="c2" initialConcentration="0" hasOnlySubstanceUnits="false"
    boundaryCondition="false" constant="false"/>
  </listOfSpecies>
  <listOfParameters><parameter id="k" value="{K}" constant="true"/></listOfParameters>
  <listOfInitialAssignments>
   <initialAssignment symbol="c2"><math {MATH}>
    <apply><times/><cn>2</cn><ci>c1</ci></apply></math></initialAssignment>
  </listOfInitialAssignments>
  <listOfReactions>
   <reaction id="R1" reversible="false" fast="false">
    <listOfReactants><speciesReference species="A" stoichiometry="1" constant="true"/>
    </listOfReactants>{products}
    <kineticLaw><math {MATH}>{TIMES.format(names)}</math></kineticLaw>
   </reaction>
  </listOfReactions>
 </model>
</sbml>
"""


WRITERS = [
    pytest.param(sbml_to_net, ".net", id="net"),
    pytest.param(sbml_to_bngl, ".bngl", id="bngl", marks=needs_bng2),
]


def _source(tmp_path: Path, **shape) -> Path:
    source = tmp_path / "s.xml"
    source.write_text(_sbml(**shape), encoding="utf-8")
    return source


def _convert(tmp_path: Path, writer, ext: str, **shape):
    """The SBML written by *writer*: ``(report, file)``."""
    source = _source(tmp_path, **shape)
    out = tmp_path / f"s{ext}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = writer(str(source), str(out))
    return report, out


def _load(path: Path) -> bngsim.Model:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if path.suffix == ".net":
            return bngsim.Model.from_net(str(path))
        return bngsim.Model.from_bngl(str(path), cache=False)


def _at(model: bngsim.Model, t: float) -> dict[str, float]:
    result = bngsim.Simulator(model, method="ode").run(t_span=(0, t), n_points=3)
    names = [n.split("::")[-1].split("(")[0].split(":")[-1] for n in result.species_names]
    return {n: float(result.species[-1][i]) for i, n in enumerate(names)}


def _parameters(text: str) -> dict[str, str]:
    """The parameters block of a written file: name -> the rest of its line."""
    block = text.split("begin parameters")[1].split("end parameters")[0]
    lines = [line.split(None, 2) for line in block.splitlines() if line.strip()]
    assert [int(index) for index, _, _ in lines] == list(range(1, len(lines) + 1))
    return {name: rest for _, name, rest in lines}


# --- the source model, as a control -----------------------------------------


@needs_sbml
@pytest.mark.parametrize("law_reads_c1", [False, True])
def test_the_sbml_model_refuses_the_write(tmp_path, law_reads_c1):
    model = bngsim.Model.from_sbml(
        str(_source(tmp_path, product=False, law_reads_c1=law_reads_c1))
    )
    assert model.unwritable_compartment_size_params == ["c1"]
    assert model.frozen_params == []
    with pytest.raises(ValueError, match="cannot resolve to a live volume"):
        model.set_param("c1", 3.0)
    want = math.exp(-K * 2.0) if law_reads_c1 else math.exp(-K * 2.0 / C1)
    assert _at(model, 2.0)["A"] == pytest.approx(want, rel=REL)


# --- the issue's model: the rate law reads the size, marked -------------------


@needs_sbml
@needs_bng2
def test_the_issues_model_marks_the_size_and_refuses_the_write(tmp_path):
    # sbml_to_net refuses this model (a cross-compartment reaction between
    # compartments of different sizes); sbml_to_bngl writes it.
    report, out = _convert(tmp_path, sbml_to_bngl, ".bngl", product=True, law_reads_c1=True)
    assert report.ok
    assert (report.folded_left_out, report.folded_marked) == ([], ["c1"])
    (note,) = [n for n in report.bngsim_only if "folded" in n]
    assert "(c1)" in note
    line = _parameters(out.read_text(encoding="utf-8"))["c1"]
    assert "folded_at_load=what the SBML model fixed from the size of compartment c1" in line

    model = _load(out)
    assert model.frozen_params == ["c1"]
    with pytest.raises(ParameterError, match="unwritable_compartment_size_params") as refused:
        model.set_param("c1", 3.0)
    assert "folded_at_load comment" in str(refused.value)
    # The value it holds is no change, and is taken.
    model.set_param("c1", C1)
    at = _at(model, 2.0)
    assert at["A"] == pytest.approx(math.exp(-2.0), rel=REL)
    assert at["B"] == pytest.approx((1 - math.exp(-2.0)) / 2, rel=REL)


@needs_sbml
@needs_bng2
def test_the_write_main_took_moved_the_rate_law_alone(tmp_path):
    # What the refusal prevents, on the file with its mark taken off: the write
    # gives A(2) = e^-3 where the SBML model at c1 = 3 gives e^-2.
    _, out = _convert(tmp_path, sbml_to_bngl, ".bngl", product=True, law_reads_c1=True)
    text = out.read_text(encoding="utf-8")
    bare = tmp_path / "bare.bngl"
    bare.write_text(text.replace(_frozen.MARKER, "note="), encoding="utf-8")
    model = _load(bare)
    assert model.frozen_params == []
    model.set_param("c1", 3.0)
    assert _at(model, 2.0)["A"] == pytest.approx(math.exp(-3.0), rel=REL)


# --- the volume ratio reads the size: marked ---------------------------------


@needs_sbml
@pytest.mark.parametrize(("writer", "ext"), WRITERS)
def test_a_size_the_rate_ratio_reads_is_marked(tmp_path, writer, ext):
    # The refusal is the SBML model's: here a write would have been whole (the
    # file follows c1 in the rate's ratio, and nothing reads c2's folded
    # volume), so it is refused to match the source, not because it is wrong.
    report, out = _convert(tmp_path, writer, ext, product=False, law_reads_c1=False)
    assert (report.folded_left_out, report.folded_marked) == ([], ["c1"])
    parameters = _parameters(out.read_text(encoding="utf-8"))
    assert _frozen.MARKER in parameters["c1"]
    # What still reads it: the mass-action scalar's ratio to the load size.
    assert any("c1" in rest for name, rest in parameters.items() if name != "c1")

    model = _load(out)
    assert model.frozen_params == ["c1"]
    with pytest.raises(ParameterError, match="cannot be changed after the model is loaded"):
        model.set_param("c1", 3.0)
    assert _at(model, 2.0)["A"] == pytest.approx(math.exp(-2.0 / C1), rel=REL)


# --- nothing reads it: left out -----------------------------------------------


@needs_sbml
@pytest.mark.parametrize(("writer", "ext"), WRITERS)
def test_a_size_nothing_reads_is_left_out(tmp_path, writer, ext):
    report, out = _convert(tmp_path, writer, ext, product=False, law_reads_c1=True)
    assert (report.folded_left_out, report.folded_marked) == (["c1"], [])
    (note,) = [n for n in report.dropped if "folded" in n]
    assert "(c1)" in note and "Model.unwritable_compartment_size_params" in note
    assert report.ok and not report.bngsim_only
    text = out.read_text(encoding="utf-8")
    assert "c1" not in _parameters(text)

    model = _load(out)
    assert "c1" not in model.param_names
    with pytest.raises(ParameterError, match="'c1' not found"):
        model.set_param("c1", 3.0)
    assert _at(model, 2.0)["A"] == pytest.approx(math.exp(-2.0), rel=REL)


@needs_sbml
def test_the_round_trip_checks_pass_with_a_size_left_out(tmp_path):
    # L1 compares the source's parameter count with the reloaded file's, less
    # what the writer left out, a size among them.
    source = _source(tmp_path, product=False, law_reads_c1=True)
    out = tmp_path / "s.net"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = sbml_to_net(str(source), str(out), validate="L1")
    assert report.folded_left_out == ["c1"]
    assert report.structural is not None and report.structural.passed, report.structural
    assert report.structural.n_parameters[0] == report.structural.n_parameters[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = sbml_to_net(str(source), str(out), validate="full")
    assert report.validation is not None and report.ok, report.validation
    first = report.validation.level("L1")
    assert first is not None and first.status == "pass"
    assert first.metrics["n_parameters"][0] == first.metrics["n_parameters"][1], first.metrics


# --- another kind of size: one mass-action scalar for two compartments ---------

SHARED = f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
 <model id="shared">
  <listOfCompartments>
   <compartment id="c1" size="1" constant="true"/>
   <compartment id="c2" size="1" constant="true"/>
  </listOfCompartments>
  <listOfSpecies>
   <species id="A" compartment="c1" initialConcentration="1" hasOnlySubstanceUnits="false"
    boundaryCondition="false" constant="false"/>
   <species id="B" compartment="c2" initialConcentration="1" hasOnlySubstanceUnits="false"
    boundaryCondition="false" constant="false"/>
   <species id="C" compartment="c1" initialConcentration="0" hasOnlySubstanceUnits="false"
    boundaryCondition="false" constant="false"/>
  </listOfSpecies>
  <listOfParameters><parameter id="k" value="{K}" constant="true"/></listOfParameters>
  <listOfReactions>
   <reaction id="R1" reversible="false" fast="false">
    <listOfReactants>
     <speciesReference species="A" stoichiometry="1" constant="true"/>
     <speciesReference species="B" stoichiometry="1" constant="true"/>
    </listOfReactants>
    <listOfProducts><speciesReference species="C" stoichiometry="1" constant="true"/>
    </listOfProducts>
    <kineticLaw><math {MATH}>{TIMES.format("<ci>k</ci><ci>A</ci><ci>B</ci><ci>c1</ci>")}</math>
    </kineticLaw>
   </reaction>
  </listOfReactions>
 </model>
</sbml>
"""


@needs_sbml
@pytest.mark.parametrize(("writer", "ext"), WRITERS)
def test_sizes_one_scalar_divides_by_are_left_out(tmp_path, writer, ext):
    # A + B -> C across c1 and c2, both of size 1, by one mass-action scalar:
    # the SBML model refuses both sizes, which the file folds into numbers.
    # A' = B' = -k A B with A(0) = B(0) = 1, so A(t) = B(t) = 1/(1 + k t).
    source = tmp_path / "shared.xml"
    source.write_text(SHARED, encoding="utf-8")
    model = bngsim.Model.from_sbml(str(source))
    assert model.unwritable_compartment_size_params == ["c1", "c2"]
    out = tmp_path / f"shared{ext}"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = writer(str(source), str(out))
    assert (sorted(report.folded_left_out), report.folded_marked) == (["c1", "c2"], [])
    assert report.ok
    loaded = _load(out)
    for size in ("c1", "c2"):
        assert size not in loaded.param_names
        with pytest.raises(ParameterError, match=f"'{size}' not found"):
            loaded.set_param(size, 2.0)
    at = _at(loaded, 2.0)
    assert at["A"] == pytest.approx(1 / (1 + K * 2.0), rel=REL)
    assert at["B"] == pytest.approx(1 / (1 + K * 2.0), rel=REL)
    assert at["C"] == pytest.approx(1 - 1 / (1 + K * 2.0), rel=REL)


# --- the module's reading of a model --------------------------------------------


def test_a_model_without_the_size_list_is_read_by_its_frozen_parameters():
    stand_in = SimpleNamespace(_frozen_params={"f": "a stoichiometry"})
    assert _frozen.handled(stand_in) == {"f"}
    assert _frozen.has_folded(stand_in)


def test_a_unit_conversion_parameter_that_is_also_a_size_is_written_as_before():
    class Stand:
        _frozen_params = {"c1": "unit_conversion=1/c1", "f": "a stoichiometry"}
        unwritable_compartment_size_params = ["c1"]

    assert _frozen.handled(Stand()) == {"f"}


def test_the_note_on_a_frozen_parameter_left_out_is_unchanged():
    stand_in = SimpleNamespace(_frozen_params={"f": "a stoichiometry"})
    (note,), _ = _frozen.notes(["f"], [], stand_in)
    assert note.endswith("(Model.frozen_params of the model written)")
    (note,), _ = _frozen.notes(["f"], [])
    assert note.endswith("(Model.frozen_params of the model written)")
