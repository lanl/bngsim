"""An Antimony model with layout statements loads at the speed of one without (issue #1951).

Any layout statement (``model.layout = on``, one ``S1.position = {70, 30}``, a
``species.color`` default) turns on libantimony's autolayout, whose cost grows
with the square of the model's size, and libantimony pays it twice: to read the
text and again to write the SBML (sys-bio/antimony#191). The Antimony that
libantimony writes from an SBML file with a layout carries such statements, so
``Model.from_antimony`` took 95 s on von Dassow 2000 (BIOMD0000001065), whose SBML
loads in 0.8 s. bngsim builds no layout, so the loaders now read the text with its
layout statements blanked out, and on that model the load takes 0.43 s, against
25.8 s, on an Apple M-series Mac, and builds the same model.

What is pinned here:

* which statements are layout, by form, and that the rest of the text, its
  comments and texts included, reaches libantimony as written, at the same line;
* that the model is the one the text built before, layout and all, from a file
  and from a string, and that the SBML bngsim reads carries no layout;
* that a dotted name with a layout word is kept where it can set a submodule's
  parameter (``A.x = 0.5``), and that a file that imports another is read by its
  path;
* that a text libantimony cannot read gives libantimony's error, at its line.
"""

from __future__ import annotations

import math

import bngsim
import numpy as np
import pytest
from bngsim._antimony_layout import _layout_names, is_layout, without_layout

# ── Which statements are layout ──────────────────────────────────────────────

# What libantimony 3.2.1 writes for an SBML file with a layout (the shape of
# BIOMD0000001065's), one statement of each kind.
WRITTEN = """\
  // General layout options
  model.layout = on
  model.layout.size = {1000, 1000}
  model.layout.background = "#FFFFFFFF"
  model.autolayout.maxNumConnectedEdges = 5

  // Species layout defaults
  species.color = "#a0e0a030"

  // Reaction layout defaults
  reaction.lineColor = "#000000A0"
  reaction.lineWidth = 3

  // Compartment layout defaults
  compartment.fontStyle = normal

  // Individual element layout information
  S1.position = {70, 30}
  S1.size = {30, 30}
  S1.font = verdana
  S1.fontColor = black
  S1.fontSize = 12
  S1.position2 = {-70.5, 3e1}
  S1.position.J1.J2 = {70, 30}
  J1.S1.b1 = {10, 20}
  J1.--.position = {5, 5}
  J1.S1.arc2.seg3.species_end = {1, 2}
  S1.position is "the first species"
"""


@pytest.mark.parametrize(
    "statement", [s.strip() for s in WRITTEN.splitlines() if s.strip() and "//" not in s]
)
def test_each_statement_libantimony_writes_for_a_layout_is_layout(statement):
    assert is_layout(statement)


@pytest.mark.parametrize(
    "statement",
    [
        "A.k = 5",  # a submodule's parameter
        "S1.sboTerm = 252",
        "x.sboTerm = 252",  # a species named like a layout word
        "k.mean = 3",  # an uncertainty
        "model.conversionFactor = cf",
        "model.sboTerm = 4",
        'model creator1.givenName "Pedro"',
        "x = 3",
        "S1.x = 2*k",  # a formula is no layout value
        "J1: S1 -> S2; k*S1",
        "at (time > 1): S1.x = 5",
        "species S1 in c = 1",
        "Model.layout = on",  # 'model' is lower case only
        "species.color",
    ],
)
def test_a_statement_that_is_not_layout_by_form_is_kept(statement):
    assert not is_layout(statement)


def test_the_layout_block_is_blanked_and_every_other_line_kept():
    text = (
        "model m()\n  J1: S1 -> S2; k*S1\n  J2: S2 -> ; k*S2\n  S1 = 10; S2 = 0; k = 0.5\n"
        f"{WRITTEN}end\n"
    )
    out = without_layout(text)
    assert out is not None and len(out) == len(text)
    kept = [line for line in out.splitlines() if line.strip()]
    assert kept == [
        "model m()",
        "  J1: S1 -> S2; k*S1",
        "  J2: S2 -> ; k*S2",
        "  S1 = 10; S2 = 0; k = 0.5",
        "  // General layout options",
        "  // Species layout defaults",
        "  // Reaction layout defaults",
        "  // Compartment layout defaults",
        "  // Individual element layout information",
        "end",
    ]
    assert out.count("\n") == text.count("\n")


def test_only_the_layout_statement_of_a_line_is_blanked():
    text = "S1 = 1\nS1.position = {1, 2}; k = 3; S1.size = {3, 4} // sized\n"
    assert without_layout(text) == "S1 = 1\n" + " " * 21 + " k = 3;" + " " * 26 + "\n"


def test_a_continued_line_is_one_statement():
    assert (
        without_layout("S1 = 1\nS1.position = \\\n  {1, 2}\nk = 3\n")
        == "S1 = 1\n" + " " * 15 + "\n" + " " * 8 + "\nk = 3\n"
    )


@pytest.mark.parametrize(
    "text",
    [
        "// S1.position = {1, 2}\n",
        "# S1.position = {1, 2}\n",
        "// old; S1.position = {1, 2}\n",
        "# old; S1.position = {1, 2}\n",
        "/* S1.position = {1, 2}\n S1.size = {3, 4} */\n",
        "/* old\nS1.position = {1, 2}\n*/\n",
        "model notes ```\nS1.position = {1, 2}\n```\n",
        'S1 is "S1.position = {1, 2}"\n',
    ],
)
def test_layout_in_a_comment_or_a_text_is_left_alone(text):
    # S1 is named first, so only the comment or text keeps the statement in.
    assert without_layout("S1 = 1\n" + text) is None


def test_a_quote_without_a_partner_on_its_line_ends_with_the_line():
    """libantimony's lexer reads such a quote as a character, so the next line
    is a statement of its own."""
    text = 'S1 = 1; k = 3 "\nS1.position = {1, 2}\n'
    assert without_layout(text) == 'S1 = 1; k = 3 "\n' + " " * 20 + "\n"


@pytest.mark.parametrize(
    ("statement", "names"),
    [
        ("model.layout.size = {1000, 1000}", set()),
        ('species.color = "#a0e0a030"', set()),
        ("S1.position = {70, 30}", {"S1"}),
        ("x.position = {70, 30}", {"x"}),  # a species named like a layout word
        ("S1.position.J1.J2 = {70, 30}", {"S1", "J1", "J2"}),
        ("J1.S1.b1 = {10, 20}", {"J1", "S1"}),
        ("J1.--.position = {5, 5}", {"J1"}),
    ],
)
def test_a_layout_statement_names_its_elements(statement, names):
    assert _layout_names(statement) == names


@pytest.mark.parametrize(
    "text",
    [
        "S2.x = 5\nS1 -> S2; k*S1\n",
        "S1 = 1; J1.S1.b1 = {1, 2}\nJ1: S1 -> ; k*S1\n",
        "// S2\nS2.x = 5\nS1 -> S2; k*S1\n",  # a comment names nothing
        'S1 is "S2"\nS2.x = 5\nS1 -> S2; k*S1\n',  # nor does quoted text
    ],
)
def test_a_text_where_layout_names_an_element_first_is_not_rewritten(text):
    """libantimony makes an element where the text first names it: without
    that layout statement, the element would come later in the model."""
    assert without_layout(text) is None


def test_a_file_that_imports_another_is_not_rewritten():
    text = 'import "sub.ant"\nS1 = 1\nS1.position = {1, 2}\n'
    assert without_layout(text, from_file=True) is None
    assert without_layout(text) is not None


def test_a_text_without_layout_is_not_rewritten():
    assert without_layout("model m()\n  S1 -> S2; k*S1\n  S1 = 1; k = 1\nend\n") is None


# ── The model a text with layout builds ──────────────────────────────────────

MODEL = """\
model m()
  compartment c = 1
  species S1 in c = 10, S2 in c = 0
  J1: S1 => S2; k*S1
  J2: S2 => ; kd*S2
  k = 0.5; kd = 0.25
{layout}end
"""
LAYOUT = (
    "  model.layout = on\n  species.color = red\n  S1.position = {70, 30}\n"
    "  S1.size = {30, 30}\n  S2.position = {130, 30}\n  J1.S1.b1 = {80, 30}\n"
)


def _run(model: bngsim.Model) -> np.ndarray:
    result = bngsim.Simulator(model, method="ode").run(
        t_span=(0.0, 4.0), n_points=5, rtol=1e-10, atol=1e-12
    )
    return np.asarray(result.species)


def _same_model(a: bngsim.Model, b: bngsim.Model) -> None:
    assert list(a.species_names) == list(b.species_names)
    assert list(a.param_names) == list(b.param_names)
    assert {n: a.get_param(n) for n in a.param_names} == {n: b.get_param(n) for n in b.param_names}
    assert np.array_equal(_run(a), _run(b))


def _as_written(text: str) -> bngsim.Model:
    """The model of the SBML libantimony writes from *text* as written, layout
    and all: what the loaders built before."""
    ant = pytest.importorskip("antimony")
    ant.clearPreviousLoads()
    assert ant.loadString(text) != -1, ant.getLastError()
    sbml = ant.getSBMLString(ant.getMainModuleName())
    assert "listOfLayouts" in sbml  # the text's layout was built
    return bngsim.Model.from_sbml_string(sbml)


def test_a_string_with_layout_builds_the_model_it_built_before():
    pytest.importorskip("antimony")
    text = MODEL.format(layout=LAYOUT)
    _same_model(bngsim.Model.from_antimony_string(text), _as_written(text))


def test_a_file_with_layout_builds_the_model_it_built_before(tmp_path):
    pytest.importorskip("antimony")
    text = MODEL.format(layout=LAYOUT)
    path = tmp_path / "layout.ant"
    path.write_text(text, encoding="utf-8")
    model = bngsim.Model.from_antimony(path)
    _same_model(model, _as_written(text))
    assert model.describe()["source"]["path"] == str(path)


def test_elements_laid_out_before_they_are_defined_keep_their_order():
    pytest.importorskip("antimony")
    text = MODEL.format(layout="").replace(
        "model m()\n", "model m()\n  S2.position = {130, 30}\n  J2.position = {100, 60}\n"
    )
    model = bngsim.Model.from_antimony_string(text)
    assert list(model.species_names) == ["S2", "S1"]
    _same_model(model, _as_written(text))


def test_a_file_that_is_not_utf8_is_read_as_written(tmp_path):
    pytest.importorskip("antimony")
    text = "// caf\u00e9\n" + MODEL.format(layout=LAYOUT)
    path = tmp_path / "latin1.ant"
    path.write_bytes(text.encode("latin-1"))
    _same_model(bngsim.Model.from_antimony(path), _as_written(text))


def test_a_text_given_as_bytes_builds_the_model_it_built_before():
    """libantimony takes bytes too: UTF-8 has its layout left out, and any
    other encoding is read as written."""
    pytest.importorskip("antimony")
    text = "// caf\u00e9\n" + MODEL.format(layout=LAYOUT)
    for data in (text.encode("utf-8"), text.encode("latin-1")):
        _same_model(bngsim.Model.from_antimony_string(data), _as_written(text))


def test_the_sbml_read_from_a_file_with_layout_carries_none(tmp_path):
    """The autolayout's work shows as a layout in the SBML libantimony writes."""
    pytest.importorskip("antimony")
    from bngsim._sbml_loader import antimony_file_sbml

    path = tmp_path / "layout.ant"
    path.write_text(MODEL.format(layout=LAYOUT), encoding="utf-8")
    assert "listOfLayouts" not in antimony_file_sbml(path)


def test_a_submodule_parameter_named_like_layout_is_still_set():
    """``A.x`` sets ``x`` of submodule ``A``: with a submodule in the text, it
    is read as written, layout and all."""
    pytest.importorskip("antimony")
    text = (
        "model sub()\n  J: S1 => S2; x*S1\n  S1 = 10; S2 = 0; x = 0.1\nend\n"
        "A: sub()\nA.x = 0.5\nmodel.layout = on\n"
    )
    model = bngsim.Model.from_antimony_string(text)
    s1 = _run(model)[-1, list(model.species_names).index("A_S1")]
    assert s1 == pytest.approx(10 * math.exp(-0.5 * 4.0), rel=1e-7)


def test_a_file_that_imports_another_finds_it_beside_itself(tmp_path, monkeypatch):
    """A file that imports another is read as written, so libantimony still
    finds the imported file in the importing file's folder (read from the text
    alone, it would look only where it is run from)."""
    pytest.importorskip("antimony")
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "sub.ant").write_text(
        "model sub()\n  J: S1 => S2; k*S1\n  S1 = 10; S2 = 0; k = 0.5\nend\n",
        encoding="utf-8",
    )
    (tmp_path / "model" / "main.ant").write_text(
        'import "sub.ant"\nmodel.layout = on\n', encoding="utf-8"
    )
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")
    model = bngsim.Model.from_antimony(tmp_path / "model" / "main.ant")
    assert model.get_param("k") == 0.5


def test_a_text_libantimony_cannot_read_gives_its_error_at_its_line():
    pytest.importorskip("antimony")
    with pytest.raises(bngsim.ModelError, match="line 4"):
        bngsim.Model.from_antimony_string(
            "model.layout = on\nS1.position = {1, 2}\nk = 1\nk = = 2\n"
        )


def test_a_layout_statement_libantimony_refuses_is_left_out_too():
    """bngsim neither builds nor checks a layout: libantimony refuses
    ``model.layout = off``, and the model loads without it."""
    pytest.importorskip("antimony")
    model = bngsim.Model.from_antimony_string(MODEL.format(layout="  model.layout = off\n"))
    _same_model(model, _as_written(MODEL.format(layout=LAYOUT)))
