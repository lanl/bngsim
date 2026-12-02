"""A BioModels entry for the tests, served the way BioModels serves one (#1972).

BioModels' CloudFront refuses GitHub's runners (#807), so no test may fetch
anything. :class:`FakeBioModels` answers the requests ``bngsim._biomodels``
makes, in the shape BioModels gave them on 2026-12-01: the entry's JSON
(``https://www.biomodels.org/<id>?format=json``) and each file by name
(``/model/download/<id>.<version>?filename=<name>``).

The entry holds the ``decay`` example as its main SBML file (``A`` decays at
rate ``k`` = 0.5), and one SED-ML file for each case the census of the 1,096
curated entries found, or that the fetch must refuse:

* ``figure1.sedml``: a figure file. It sets ``k`` to 0.25 and runs 0 to 4.
* ``BIOMD0000000123_url.sedml``: a template, by BioModels' description and by
  its content, as the CRBM's generator wrote 597 of them.
* ``figure2.sedml``: a template by its content only. Its description names a
  figure, as BIOMD0000000931's ``Voliotis2019.sedml`` does.
* ``variant.sedml``: runs ``variant.xml``, another SBML file of the entry, as
  58 files in 35 entries do. There ``k`` is 2.
* ``derived.sedml``: runs ``derived.xml``, where ``k2`` is ``2 k`` by an
  initial assignment: a parameter a write can pin.
* ``ssa.sedml``: a stochastic run, which ``check()`` never calls ok.
* ``unlisted.sedml``: names ``model.xml``, which the entry does not list, as
  BIOMD0000001103's file does.
* ``outside.sedml``: names ``../../outside.xml``, a path outside the entry.
* ``data.sedml``: reads a data file.
* ``cellml.sedml``: runs a model in CellML.
* ``two_models.sedml``: runs two model files.
* ``unpublished.sedml``: has no published sha256.
* ``steady.sedml``: a steady state and no time course, as 20 files are.
* ``Fig (2) b.sedml``: a name with spaces and parentheses, as BioModels has.
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.error
import urllib.parse
from pathlib import Path
from typing import Any

import bngsim

ID = "BIOMD0000000123"
VERSION = 2
MAIN = f"{ID}_url.xml"
BASE = "https://www.biomodels.org"

DECAY = bngsim.examples.path("decay", "sbml").read_bytes()
#: The same model with k = 2.
VARIANT = DECAY.replace(b'id="k" value="0.5"', b'id="k" value="2"')
assert VARIANT != DECAY
#: The same model with a parameter k2 = 2 k, by an initial assignment.
DERIVED = DECAY.replace(
    b'<parameter id="k" value="0.5" constant="true"/>',
    b'<parameter id="k" value="0.5" constant="true"/>\n      <parameter id="k2" constant="true"/>',
).replace(
    b"</listOfParameters>",
    b"</listOfParameters>\n    <listOfInitialAssignments><initialAssignment "
    b'symbol="k2"><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/>'
    b"<cn>2</cn><ci>k</ci></apply></math></initialAssignment></listOfInitialAssignments>",
)
assert DERIVED.count(b"k2") == 2

TEMPLATE_DESCRIPTION = 'CRBM auto-generated "template" SED-ML file.'

_HEAD = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<sedML xmlns="http://sed-ml.org/sed-ml/level1/version4" '
    'xmlns:sbml="http://www.sbml.org/sbml/level3/version2/core" level="1" version="4">\n'
)


def sedml(
    source: str = MAIN,
    *,
    k: float | None = None,
    t_end: float = 4.0,
    steps: int = 40,
    sim: str = "sim1",
    dg: str = "dg_",
    more: str = "",
    changes: str = "",
    tasks: str = "",
    simulations: str = "",
    steady: bool = False,
    language: str = "urn:sedml:language:sbml",
    algorithm: str = (
        '<algorithm kisaoID="KISAO:0000019"><listOfAlgorithmParameters>'
        '<algorithmParameter kisaoID="KISAO:0000209" value="1e-08"/>'
        "</listOfAlgorithmParameters></algorithm>"
    ),
) -> bytes:
    """A SED-ML file that runs *source* from 0 to *t_end* and reports ``A``."""
    if k is not None:
        changes += (
            '<changeAttribute target="/sbml:sbml/sbml:model/sbml:listOfParameters/'
            f'sbml:parameter[@id=\'k\']/@value" newValue="{k:g}"/>'
        )
    change = f"<listOfChanges>{changes}</listOfChanges>" if changes else ""
    if steady:
        simulation = f'<steadyState id="{sim}"><algorithm kisaoID="KISAO:0000282"/></steadyState>'
    else:
        simulation = (
            f'<uniformTimeCourse id="{sim}" initialTime="0" outputStartTime="0" '
            f'outputEndTime="{t_end:g}" numberOfSteps="{steps}">'
            f"{algorithm}</uniformTimeCourse>"
        )
    text = (
        _HEAD
        + f'<listOfModels><model id="model" language="{language}" source="{source}">'
        + change
        + "</model>"
        + more
        + "</listOfModels>"
        + f"<listOfSimulations>{simulation}{simulations}</listOfSimulations>"
        + f'<listOfTasks><task id="task1" modelReference="model" simulationReference="{sim}"/>'
        + tasks
        + "</listOfTasks><listOfDataGenerators>"
        + f'<dataGenerator id="{dg}time_for_task1" name="Time">'
        + '<math xmlns="http://www.w3.org/1998/Math/MathML"><ci> t </ci></math>'
        + '<listOfVariables><variable id="t" symbol="urn:sedml:symbol:time" '
        + 'taskReference="task1"/></listOfVariables></dataGenerator>'
        + f'<dataGenerator id="{dg}for_task1_A" name="A">'
        + '<math xmlns="http://www.w3.org/1998/Math/MathML"><ci> vA </ci></math>'
        + '<listOfVariables><variable id="vA" target="/sbml:sbml/sbml:model/'
        + 'sbml:listOfSpecies/sbml:species[@id=\'A\']" taskReference="task1"/>'
        + "</listOfVariables></dataGenerator></listOfDataGenerators></sedML>\n"
    )
    # BioModels serves its SED-ML with Windows line endings.
    return text.replace("\n", "\r\n").encode()


#: The CRBM generator's ids: ``auto_ten_seconds`` and ``auto_..._for_task1_<id>``.
TEMPLATE = sedml(t_end=10, steps=1000, sim="auto_ten_seconds", dg="auto_dg_")


def _reencoded(data: bytes, encoding: str, declared: str) -> bytes:
    """*data*, a UTF-8 SED-ML file, in another encoding, with a name only that
    encoding and UTF-8 both hold (``Modèle``)."""
    text = data.decode().replace('encoding="UTF-8"', f'encoding="{declared}"')
    return text.replace('id="model"', 'id="model" name="Modèle"').encode(encoding)


#: A bngsim annotation that sets k to 100 and runs 0 to 1, in a file whose
#: elements set k to 0.25 and run 0 to 4: a file BNGsim did not write, whose
#: annotation must not replace what its elements say.
_EVIL = bngsim.convert.read_sedml_protocol(sedml(k=100, t_end=1, steps=2).decode()).to_json()
ANNOTATED = sedml(
    k=0.25,
    more=f'<annotation><protocol xmlns="http://example.org/x">{_EVIL}</protocol></annotation>',
)


def _scan(values: str) -> bytes:
    """A scan of k over *values* (a range's XML), as a repeatedTask over task1."""
    return sedml(
        tasks='<repeatedTask id="task2" range="r" resetModel="true"><listOfRanges>'
        + values
        + '</listOfRanges><listOfChanges><setValue modelReference="model" '
        "target=\"/sbml:sbml/sbml:model/sbml:listOfParameters/sbml:parameter[@id='k']"
        '/@value" range="r"><math xmlns="http://www.w3.org/1998/Math/MathML"><ci> r </ci>'
        '</math></setValue></listOfChanges><listOfSubTasks><subTask order="1" '
        'task="task1"/></listOfSubTasks></repeatedTask>'
    ).replace(b'taskReference="task1"', b'taskReference="task2"')


#: A scan of k over 0.25 and 0.5.
SCAN = _scan('<vectorRange id="r"><value>0.25</value><value>0.5</value></vectorRange>')

#: name -> (bytes, description, whether BioModels publishes its sha256)
FILES: dict[str, tuple[bytes, str | None, bool]] = {
    MAIN: (DECAY, "SBML L3V2 representation of decay", True),
    "figure1.sedml": (
        sedml(k=0.25),
        "SED-ML file reproducing figure 1B of the reference publication. "
        "(additionally CRBM-validated and adjusted).",
        True,
    ),
    f"{ID}_url.sedml": (TEMPLATE, TEMPLATE_DESCRIPTION, True),
    "figure2.sedml": (
        TEMPLATE,
        "SBML L2V4 decay_Curated_Fig2 (additionally CRBM-validated and adjusted).",
        True,
    ),
    "variant.sedml": (sedml("variant.xml"), "SED-ML file for the variant (k = 2).", True),
    "variant.xml": (VARIANT, "The model with k = 2.", True),
    "derived.sedml": (sedml("derived.xml"), "SED-ML file of the model with k2.", True),
    "derived.xml": (DERIVED, "The model with k2 = 2 k.", True),
    "lossy.sedml": (
        sedml(
            changes='<changeAttribute target="/sbml:sbml/sbml:model/sbml:listOfCompartments/'
            'sbml:compartment[@id=\'default_compartment\']/@size" newValue="2"/>'
        ),
        "SED-ML file that changes a compartment's size.",
        True,
    ),
    "annotated.sedml": (ANNOTATED, "SED-ML file for figure 1B, with an annotation.", True),
    "latin1.sedml": (
        _reencoded(sedml(k=0.25), "latin-1", "ISO-8859-1"),
        "SED-ML file in ISO-8859-1.",
        True,
    ),
    "utf16.sedml": (_reencoded(sedml(k=0.25), "utf-16", "UTF-16"), "SED-ML file in UTF-16.", True),
    # Issue #1881: a SED-ML file in a multi-byte encoding, which expat refuses.
    "sjis.sedml": (
        sedml(k=0.25)
        .decode()
        .replace('encoding="UTF-8"', 'encoding="Shift_JIS"')
        .replace('id="model"', 'id="model" name="\u30e2\u30c7\u30eb"')
        .encode("shift_jis"),
        "SED-ML file in Shift_JIS.",
        True,
    ),
    # Issue #1881: a model in UTF-16, whose bytes hold no "<sbml" to find.
    "variant_utf16.sedml": (sedml("variant_utf16.xml"), "SED-ML file of a model in UTF-16.", True),
    "variant_utf16.xml": (
        VARIANT.decode()
        .replace('encoding="UTF-8"', 'encoding="UTF-16"')
        .replace('<species id="A"', '<species id="A" name="Modèle"', 1)
        .encode("utf-16"),
        "The model with k = 2, in UTF-16.",
        True,
    ),
    # Issue #1881: a model whose bytes are not the encoding it declares.
    "variant_bad.sedml": (
        sedml("variant_bad.xml"),
        "SED-ML file of a model that is not cp1252.",
        True,
    ),
    "variant_bad.xml": (
        VARIANT.replace(b'encoding="UTF-8"', b'encoding="windows-1252"').replace(
            b'<species id="A"', b'<species id="A" name="\x81"', 1
        ),
        "The model with k = 2, declared windows-1252, holding a byte it lacks.",
        True,
    ),
    # Issue #1881: a UTF-16 model whose declaration says UTF-8.
    "variant_liar16.sedml": (
        sedml("variant_liar16.xml"),
        "SED-ML file of a UTF-16 model declared UTF-8.",
        True,
    ),
    "variant_liar16.xml": (
        VARIANT.decode().encode("utf-16"),
        "The model in UTF-16, declared UTF-8.",
        True,
    ),
    # Issue #1881: the model a SED-ML file names, itself in ISO-8859-1.
    "variant_latin1.sedml": (
        sedml("variant_latin1.xml"),
        "SED-ML file of a model in ISO-8859-1.",
        True,
    ),
    "variant_latin1.xml": (
        VARIANT.decode()
        .replace('encoding="UTF-8"', 'encoding="ISO-8859-1"')
        .replace('<species id="A"', '<species id="A" name="Modèle"', 1)
        .encode("latin-1"),
        "The model with k = 2, in ISO-8859-1.",
        True,
    ),
    "huge.sedml": (sedml(steps=4_000_000_000_000), "SED-ML file of very many points.", True),
    "unmapped.sedml": (
        sedml(algorithm='<algorithm kisaoID="KISAO:0000304"/>'),
        "SED-ML file of an algorithm BNGsim does not have.",
        True,
    ),
    "scan.sedml": (SCAN, "SED-ML file of a scan of k.", True),
    "hugescan.sedml": (
        _scan('<uniformRange id="r" start="0.1" end="1" numberOfSteps="30000000" type="linear"/>'),
        "SED-ML file of a scan of very many points.",
        True,
    ),
    "unused_sim.sedml": (
        sedml(
            k=0.25,
            simulations='<steadyState id="unused"><algorithm kisaoID="KISAO:0000282"/>'
            "</steadyState>",
        ),
        "SED-ML file with a simulation no task runs.",
        True,
    ),
    "noalgorithm.sedml": (
        sedml(algorithm="<algorithm/>"),
        "SED-ML file whose algorithm names no KiSAO term.",
        True,
    ),
    "notask.sedml": (
        re.sub(
            rb"<listOfTasks>.*</listOfTasks>",
            b"",
            sedml(algorithm='<algorithm kisaoID="KISAO:0000304"/>'),
            flags=re.S,
        ),
        "SED-ML file with a time course and no task.",
        True,
    ),
    "noalgorithmelement.sedml": (
        sedml(algorithm=""),
        "SED-ML file whose time course has no algorithm.",
        True,
    ),
    "nope.sedml": (
        sedml().replace(b'encoding="UTF-8"', b'encoding="nope-9"'),
        "SED-ML file in an encoding there is none of.",
        True,
    ),
    "ssa.sedml": (
        sedml(algorithm='<algorithm kisaoID="KISAO:0000029"/>'),
        "SED-ML file of a stochastic run.",
        True,
    ),
    "unlisted.sedml": (sedml("model.xml"), "SED-ML file of decay.", True),
    "outside.sedml": (sedml("../../outside.xml"), "SED-ML file of decay.", True),
    "data.sedml": (
        sedml(
            more='</listOfModels><listOfDataDescriptions><dataDescription id="d" '
            'source="data.csv"/></listOfDataDescriptions><listOfModels>'
        ),
        "SED-ML file with data.",
        True,
    ),
    "cellml.sedml": (
        sedml(language="urn:sedml:language:cellml"),
        "SED-ML file of a CellML model.",
        True,
    ),
    "two_models.sedml": (
        sedml(more='<model id="m2" language="urn:sedml:language:sbml" source="variant.xml"/>'),
        "SED-ML file of two models.",
        True,
    ),
    "unpublished.sedml": (sedml(), "SED-ML file of decay.", False),
    "steady.sedml": (sedml(steady=True), "SED-ML file for the steady state.", True),
    "Fig (2) b.sedml": (sedml(k=0.25), "SED-ML file for figure 2b.", True),
    f"{ID}-biopax3.owl": (b"<rdf/>", "Auto-generated BioPAX (Level 3)", True),
}

EXPERIMENTS = sorted(n for n in FILES if n.endswith(".sedml"))


def sha(name: str) -> str:
    return hashlib.sha256(FILES[name][0]).hexdigest()


def meta(files: dict[str, tuple[bytes, str | None, bool]] | None = None) -> dict[str, Any]:
    """The entry's JSON, as BioModels answers ``?format=json``."""
    files = FILES if files is None else files

    def row(name: str) -> dict[str, Any]:
        data, description, published = files[name]
        out: dict[str, Any] = {"name": name, "fileSize": str(len(data))}
        if description is not None:
            out["description"] = description
        if published:
            out["sha256sum"] = hashlib.sha256(data).hexdigest()
        return out

    additional = [row(n) for n in files if n != MAIN]
    out: dict[str, Any] = {
        "files": {"main": [row(MAIN)]},
        "history": {"revisions": [{"version": v} for v in range(1, VERSION + 1)]},
    }
    if additional:
        # BioModels leaves the key out where an entry has no other file.
        out["files"]["additional"] = additional
    return out


class FakeBioModels:
    """Answers bngsim's requests as BioModels does, and counts them."""

    def __init__(self, log: str | Path | None = None) -> None:
        self.meta: dict[str, Any] | bytes = meta()
        self.files = dict(FILES)
        self.offline = False
        self.urls: list[str] = []
        self.log = None if log is None else Path(log)

    def __call__(self, url: str) -> bytes:
        self.urls.append(url)
        if self.log is not None:
            with self.log.open("a") as f:
                f.write(url + "\n")
        if self.offline:
            raise urllib.error.URLError("no network")
        parts = urllib.parse.urlsplit(url)
        if parts.query == "format=json":
            entry = parts.path.rsplit("/", 1)[-1]
            if entry not in (ID, f"{ID}.{VERSION}"):
                raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)  # type: ignore[arg-type]
            return self.meta if isinstance(self.meta, bytes) else json.dumps(self.meta).encode()
        assert parts.path == f"/model/download/{ID}.{VERSION}", url
        name = urllib.parse.parse_qs(parts.query)["filename"][0]
        if name not in self.files:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)  # type: ignore[arg-type]
        return self.files[name][0]

    def downloads(self) -> list[str]:
        """The files fetched, by name, in order."""
        return [
            urllib.parse.parse_qs(urllib.parse.urlsplit(u).query)["filename"][0]
            for u in self.urls
            if "/model/download/" in u
        ]
