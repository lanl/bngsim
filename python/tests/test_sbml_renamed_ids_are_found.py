"""An SBML id the loader renames is still found by the id, and the load says it renamed it (#2157).

An id that is a word of the expression evaluator (``null``, ``nan``, ``time``,
``sin``) is held under a name the load makes, ``_ant_<id>``, and that name is
what ``species_names``, ``param_names`` and a result's columns report. The
oracles here are the same value or column read by the model's name, the file's
ids read with libsbml apart from the loader, and the same model with the id
spelled ``B``, which the loader renames nothing in.
"""

from __future__ import annotations

import logging

import bngsim
import libsbml
import numpy as np
import pytest
from bngsim import ModelError, NotFoundError, ParameterError, UsageError

T = dict(t_span=(0, 1), n_points=4)


def _sbml(
    species: str = "null",
    param: str = "k2",
    *,
    rate_ruled: str | None = None,
    extra_species: tuple[tuple[str, str | None], ...] = (),
    reaction: str = "lose",
) -> str:
    """``A -> species`` at ``k * A`` and ``species -> Z`` at ``param * species``,
    with *rate_ruled*, a parameter a rate rule moves (held as a state), and
    *extra_species* as ``(id, display name)``."""
    doc = libsbml.SBMLDocument(3, 2)
    m = doc.createModel()
    m.setId("m")
    c = m.createCompartment()
    c.setId("c")
    c.setSize(1.0)
    c.setConstant(True)
    for sid, name, value in (
        ("A", None, 10.0),
        (species, None, 0.5),
        ("Z", None, 0.0),
        *((sid, name, 3.0) for sid, name in extra_species),
    ):
        sp = m.createSpecies()
        sp.setId(sid)
        if name is not None:
            sp.setName(name)
        sp.setCompartment("c")
        sp.setInitialConcentration(value)
        sp.setHasOnlySubstanceUnits(False)
        sp.setBoundaryCondition(False)
        sp.setConstant(False)
    for pid, value in (("k", 1.0), (param, 0.3)):
        p = m.createParameter()
        p.setId(pid)
        p.setValue(value)
        p.setConstant(True)
    if rate_ruled is not None:
        p = m.createParameter()
        p.setId(rate_ruled)
        p.setValue(2.0)
        p.setConstant(False)
        rule = m.createRateRule()
        rule.setVariable(rate_ruled)
        rule.setMath(libsbml.parseL3Formula("0.5"))
    for rid, reactant, product, law in (
        ("make", "A", species, ("k", "A")),
        (reaction, species, "Z", (param, species)),
    ):
        r = m.createReaction()
        r.setId(rid)
        r.setReversible(False)
        ref = r.createReactant()
        ref.setSpecies(reactant)
        ref.setStoichiometry(1.0)
        ref.setConstant(True)
        pr = r.createProduct()
        pr.setSpecies(product)
        pr.setStoichiometry(1.0)
        pr.setConstant(True)
        # Built as a tree: a formula's text would read `null` or `time` as the
        # parser's own word.
        times = libsbml.ASTNode(libsbml.AST_TIMES)
        for sym in law:
            node = libsbml.ASTNode(libsbml.AST_NAME)
            node.setName(sym)
            times.addChild(node)
        r.createKineticLaw().setMath(times)
    text = libsbml.writeSBMLToString(doc)
    assert libsbml.readSBMLFromString(text).getModel().getSpecies(species) is not None
    return text


def _load(*args, **kwargs) -> bngsim.Model:
    return bngsim.Model.from_sbml_string(_sbml(*args, **kwargs))


def _run(model: bngsim.Model, **kw):
    return bngsim.Simulator(model, **kw).run(**T)


def _said(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if "keeps for itself" in r.getMessage()]


WORDS = ["null", "nan", "NAn", "time", "sin", "and", "if", "true", "In", "t"]


# ── the model's name stays, and the file's id reads it ──────────────────────


@pytest.mark.parametrize("word", WORDS)
def test_a_renamed_species_is_read_by_its_id_in_the_file(word):
    model = _load(word)
    made = f"_ant_{word}"
    # The name the model reports is the one the load made, as before.
    assert model.species_names == ["A", made, "Z"]
    assert model.get_concentration(word) == model.get_concentration(made) == 0.5
    model.set_concentration(word, 2.0)
    assert model.get_concentration(made) == 2.0
    model.add_concentration(word, 0.25)
    assert model.get_concentration(made) == 2.25


@pytest.mark.parametrize("word", ["and", "null", "max", "time", "log"])
def test_a_renamed_parameter_is_read_and_written_by_its_id_in_the_file(word):
    model = _load("B", word)
    made = f"_ant_{word}"
    assert made in model.param_names and word not in model.param_names
    assert model.get_param(word) == model.get_param(made) == 0.3
    model.set_param(word, 0.4)
    assert model.get_param(made) == 0.4
    model.set_params({word: 0.6})
    assert model.get_param(made) == 0.6


def test_a_run_from_the_id_is_the_run_from_the_models_name():
    """Each list of names a run takes: the sensitivity parameters, the species
    whose initial values are differentiated, a scan's parameter."""
    by_id = _run(_load("null", "and"), sensitivity_params=["and"], sensitivity_ic=["null"])
    by_name = _run(
        _load("null", "and"), sensitivity_params=["_ant_and"], sensitivity_ic=["_ant_null"]
    )
    assert by_id.sensitivity_params == by_name.sensitivity_params == ["_ant_and"]
    np.testing.assert_array_equal(by_id.sensitivities_species, by_name.sensitivities_species)
    np.testing.assert_array_equal(by_id.sensitivities_ic, by_name.sensitivities_ic)
    assert np.any(by_id.sensitivities_species != 0) and np.any(by_id.sensitivities_ic != 0)
    scans = [
        bngsim.Simulator(_load("null", "and")).parameter_scan(p, [0.1, 0.9], **T)
        for p in ("and", "_ant_and")
    ]
    for a, b in zip(*scans, strict=True):
        np.testing.assert_array_equal(a.species, b.species)
    assert not np.array_equal(scans[0][0].species, scans[0][1].species)


def test_a_results_column_is_read_by_the_id_in_the_file():
    result = _run(_load("null"))
    assert list(result.species_names) == ["A", "_ant_null", "Z"]
    # The same model with the id spelled B, which nothing renames.
    plain = _run(_load("B"))
    np.testing.assert_array_equal(result.species["null"], plain.species["B"])
    np.testing.assert_array_equal(result.species["null"], result.species["_ant_null"])
    np.testing.assert_array_equal(result.observables["null"], result.observables["_ant_null"])
    assert result.species["null"][-1] > 0.5


def test_a_result_read_back_from_a_file_is_read_by_the_id(tmp_path):
    """A loaded result has no model: its record names the column."""
    pytest.importorskip("h5py")
    result = _run(_load("null"))
    path = tmp_path / "run.h5"
    result.save(path)
    loaded = bngsim.Result.load(path)
    np.testing.assert_array_equal(loaded.species["null"], result.species["_ant_null"])
    np.testing.assert_array_equal(loaded.observables["null"], result.observables["_ant_null"])


def test_a_parameter_a_rule_moves_is_read_by_its_id_as_a_state():
    """A parameter with a rate rule is held as a state, under the made name."""
    model = _load("B", rate_ruled="null")
    assert "_ant_null" in model.species_names
    assert model.get_concentration("null") == 2.0
    result = _run(model)
    np.testing.assert_allclose(result.species["null"], 2.0 + 0.5 * np.asarray(result.time))
    held = [s for s in model.describe()["other_states"] if s["name"] == "_ant_null"]
    assert [s["id"] for s in held] == ["null"]
    column = [c for c in result.record["columns"]["species"] if c["name"] == "_ant_null"]
    assert [c["id"] for c in column] == ["null"]


# ── what tells a caller of the rename ───────────────────────────────────────


def test_describe_gives_the_files_id_of_each_name_the_load_made():
    described = _load("null", "and").describe(limit=None)
    species = {s["name"]: s.get("id") for s in described["species"]}
    params = {p["name"]: p.get("id") for p in described["parameters"]}
    assert species == {"A": None, "_ant_null": "null", "Z": None}
    assert params["_ant_and"] == "and" and params["k"] is None
    # No entry of a model that renames nothing has an id.
    plain = _load("B").describe(limit=None)
    assert not any("id" in e for e in (*plain["species"], *plain["parameters"]))
    text = str(_load("null", "and").describe(limit=None))
    assert sum("(the file's null)" in line for line in text.splitlines()) == 1
    assert sum("(the file's and)" in line for line in text.splitlines()) == 1


def test_a_parameter_a_rule_sets_has_its_id_among_the_functions():
    """A parameter with an assignment rule (COPASI's ``log``) is held as a
    function of the made name, which describe() lists under ``functions``."""
    doc = libsbml.readSBMLFromString(_sbml("B"))
    m = doc.getModel()
    p = m.createParameter()
    p.setId("log")
    p.setConstant(False)
    rule = m.createAssignmentRule()
    rule.setVariable("log")
    rule.setMath(libsbml.parseL3Formula("2 * A"))
    model = bngsim.Model.from_sbml_string(libsbml.writeSBMLToString(doc))
    assert "_ant_log" in model.function_names
    functions = {f["name"]: f.get("id") for f in model.describe(limit=None)["functions"]}
    assert functions["_ant_log"] == "log"
    assert all(v is None for n, v in functions.items() if n != "_ant_log")
    assert "_ant_log (the file's log) = " in str(model.describe(limit=None))
    assert model.get_param("log") == model.get_param("_ant_log") == 20.0


def test_a_second_lookup_by_the_id_reads_what_the_first_did():
    """The ids are sorted by kind once per model; each kind keeps its own."""
    model = _load("null", "and")
    for _ in range(2):
        assert model.get_concentration("null") == 0.5
        assert model.get_param("and") == 0.3
        with pytest.raises(ParameterError):
            model.get_param("null")
        with pytest.raises(ModelError):
            model.get_concentration("and")
    assert model._file_id_names == {
        "parameters": {"and": "_ant_and"},
        "species": {"null": "_ant_null"},
    }


def test_a_results_record_gives_the_files_id_of_a_renamed_column():
    record = _run(_load("null")).record["columns"]
    for kind in ("species", "observables"):
        assert {c["name"]: c.get("id") for c in record[kind]} == {
            "A": None,
            "_ant_null": "null",
            "Z": None,
        }
    plain = _run(_load("B")).record["columns"]
    assert not any("id" in c for kind in ("species", "observables") for c in plain[kind])


def test_the_load_says_once_what_it_renamed(caplog):
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        _load("null", "and")
    said = _said(caplog)
    assert len(said) == 1
    assert "'_ant_null' (the file's 'null')" in said[0]
    assert "'_ant_and' (the file's 'and')" in said[0]
    assert said[0].startswith("Ids of the model's file are words")
    assert "Model.describe(limit=None)" in said[0]
    assert " more" not in said[0]


def test_one_renamed_id_is_said_in_the_singular(caplog):
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        _load("null")
    said = _said(caplog)
    assert len(said) == 1 and said[0].startswith("An id of the model's file is a word")
    assert "so the model holds it as '_ant_null' (the file's 'null')" in said[0]


def test_more_than_three_renamed_ids_are_counted_not_listed(caplog):
    extra = tuple((w, None) for w in ("nan", "sin", "if", "true"))
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        _load("null", extra_species=extra)
    said = _said(caplog)
    assert len(said) == 1
    assert said[0].count("(the file's") == 3 and "and 2 more" in said[0]


def test_three_renamed_ids_are_all_listed(caplog):
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        _load("null", "and", extra_species=(("sin", None),))
    said = _said(caplog)
    assert len(said) == 1
    assert said[0].count("(the file's") == 3 and " more" not in said[0]


def test_a_load_from_antimony_says_it_too(caplog):
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        model = bngsim.Model.from_antimony_string("A = 10; null = 0; k = 1\nJ0: A -> null; k*A\n")
    assert len(_said(caplog)) == 1
    assert model.get_concentration("null") == model.get_concentration("_ant_null") == 0.0


def test_a_load_that_renames_nothing_a_caller_reads_says_nothing(caplog):
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        # `pi` and `e` are kept as written; a reaction's id is no species or
        # parameter of the model, whatever the load calls it.
        _load("pi", "e", reaction="null")
        _load("B")
    assert _said(caplog) == []


# ── what the id does not reach, and what it wins over ───────────────────────


def test_an_id_of_another_kind_is_still_not_found():
    """The species ``null`` is no parameter, and the parameter ``and`` no
    species: each lookup still refuses the other kind's id."""
    model = _load("null", "and")
    with pytest.raises(ParameterError):
        model.get_param("null")
    with pytest.raises(ModelError):
        model.get_concentration("and")
    with pytest.raises(NotFoundError):
        _run(model).species["and"]


def test_a_word_no_id_of_the_file_is_still_not_found():
    model = _load("null")
    for word in ("nan", "time", "ant_null", "Null"):
        with pytest.raises(ModelError):
            model.get_concentration(word)
    with pytest.raises(NotFoundError):
        _run(model).species["nan"]


def test_a_file_with_the_made_name_as_an_id_keeps_the_two_apart():
    """The file has species ``null`` and ``_ant_null``. The load gives the first
    a name that is no id of the file; each id reads its own species."""
    model = _load("null", extra_species=(("_ant_null", None),))
    names = model.species_names
    assert "_ant_null" in names and "null" not in names
    made = next(n for n in names if n.startswith("_ant_null") and n != "_ant_null")
    assert model.get_concentration("_ant_null") == 3.0
    assert model.get_concentration("null") == model.get_concentration(made) == 0.5
    result = _run(model)
    np.testing.assert_array_equal(result.species["null"], result.species[made])
    assert not np.array_equal(result.species["null"], result.species["_ant_null"])
    ids = {s["name"]: s.get("id") for s in model.describe(limit=None)["species"]}
    assert ids[made] == "null" and ids["_ant_null"] is None


def test_the_id_wins_over_another_species_display_name():
    """``null`` is one species' id and another's display name: it reads the
    species it is the id of."""
    model = _load("null", extra_species=(("other", "null"),))
    assert model.get_concentration("other") == 3.0
    assert model.get_concentration("null") == 0.5
    result = _run(model)
    np.testing.assert_array_equal(result.species["null"], result.species["_ant_null"])


def test_a_parameter_given_by_its_id_and_its_name_is_refused():
    model = _load("B", "and")
    with pytest.raises(UsageError, match="one is its id in the model's file") as refused:
        model.set_params({"and": 0.1, "_ant_and": 0.2})
    assert refused.value.details == {"name": "_ant_and", "given": ["and", "_ant_and"]}
    assert model.get_param("_ant_and") == 0.3


def test_a_clone_reads_the_id_as_its_model_does():
    clone = _load("null", "and").clone()
    assert clone.get_concentration("null") == 0.5 and clone.get_param("and") == 0.3


def test_a_model_from_a_network_file_has_no_ids_to_read(tmp_path):
    """Only an SBML load renames: a ``.net`` species is read by its name alone."""
    path = tmp_path / "m.net"
    path.write_text(
        "begin parameters\n 1 k 1.0\nend parameters\n"
        "begin species\n 1 A() 1\n 2 B() 0\nend species\n"
        "begin reactions\n 1 1 2 k\nend reactions\n"
    )
    model = bngsim.Model.from_net(str(path))
    assert model._file_ids() == {}
    with pytest.raises(ModelError):
        model.get_concentration("null")
    assert not any("id" in s for s in model.describe(limit=None)["species"])
