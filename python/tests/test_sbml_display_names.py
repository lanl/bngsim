"""SBML display names: kept at load, shown by describe(), and read by lookups (#1970).

An SBML element's ``name`` is what the paper and every SBML tool call it; its
``id`` is what the model calls it. The oracles here are the file itself, read
with libsbml apart from bngsim's loader, the same column or value read by its
id, and, for the ``net_to_sbml`` round trip, the species names of the network
the file was written from.
"""

from __future__ import annotations

import importlib.util
import json

import bngsim
import libsbml
import numpy as np
import pytest
from bngsim import ModelError, NotFoundError, ParameterError, UsageError


def _document() -> libsbml.SBMLDocument:
    """A model whose elements have every kind of display name: one of its own
    (``ERK``, ``rate one``), one two species and a parameter share (``Mb``),
    one equal to its id (``y``), none (``z``), one that is another species' id
    (``s2``), a parameter a rate rule moves (held as a state), a compartment's
    and two reactions'."""
    doc = libsbml.SBMLDocument(3, 2)
    m = doc.createModel()
    m.setId("display")
    c = m.createCompartment()
    c.setId("c")
    c.setName("cell")
    c.setSize(2.0)
    c.setConstant(True)
    for sid, name, value in (
        ("s0", "Mb", 9.0),
        ("s1", "Mb", 1.0),
        ("s2", "ERK", 4.0),
        ("x", "s2", 3.0),
        ("y", "y", 5.0),
        ("z", None, 6.0),
    ):
        s = m.createSpecies()
        s.setId(sid)
        if name is not None:
            s.setName(name)
        s.setCompartment("c")
        s.setInitialConcentration(value)
        s.setHasOnlySubstanceUnits(False)
        s.setBoundaryCondition(False)
        s.setConstant(False)
    for pid, name, value, constant in (
        ("k1", "rate one", 0.5, True),
        ("k2", "k2", 0.25, True),
        ("p", "Mb", 7.0, True),
        ("q", "accumulator", 0.0, False),
    ):
        p = m.createParameter()
        p.setId(pid)
        p.setName(name)
        p.setValue(value)
        p.setConstant(constant)
    rule = m.createRateRule()
    rule.setVariable("q")
    rule.setMath(libsbml.parseL3Formula("1"))
    for rid, name, reactant, law in (
        ("R1", "Mb decays", "s0", "k1 * s0 * c"),
        ("R2", "ERK decays", "s2", "k2 * s2 * c"),
        ("R3", None, "x", "k2 * x * c"),
    ):
        r = m.createReaction()
        r.setId(rid)
        if name is not None:
            r.setName(name)
        r.setReversible(False)
        ref = r.createReactant()
        ref.setSpecies(reactant)
        ref.setStoichiometry(1.0)
        ref.setConstant(True)
        r.createKineticLaw().setMath(libsbml.parseL3Formula(law))
    return doc


def _names_in_file(doc: libsbml.SBMLDocument) -> dict[str, str]:
    """Each element's display name where it has one other than its id, read
    with libsbml: what describe() must give, and nothing else."""
    m = doc.getModel()
    out = {}
    for count, get in (
        (m.getNumSpecies(), m.getSpecies),
        (m.getNumParameters(), m.getParameter),
        (m.getNumCompartments(), m.getCompartment),
        (m.getNumReactions(), m.getReaction),
    ):
        for i in range(count):
            e = get(i)
            if e.isSetName() and e.getName() != e.getId():
                out[e.getId()] = e.getName()
    return out


@pytest.fixture
def model() -> bngsim.Model:
    return bngsim.Model.from_sbml_string(libsbml.writeSBMLToString(_document()))


def _run(model: bngsim.Model, **kw):
    return bngsim.Simulator(model, **kw).run(t_span=(0, 2), n_points=5, start="initial")


def test_describe_gives_the_files_display_names_and_no_others(model):
    d = model.describe(limit=None)
    entries = [
        *d["species"],
        *d["other_states"],
        *d["parameters"],
        *d["compartments"],
        *d["reactions"],
    ]
    shown = {e.get("name", e.get("id")): e["display_name"] for e in entries if "display_name" in e}
    assert shown == _names_in_file(_document())
    # The id stays the name: a display name sits beside it.
    by_name = {s["name"]: s for s in d["species"]}
    assert by_name["s0"]["display_name"] == "Mb"
    assert "display_name" not in by_name["y"]  # its name is its id
    assert "display_name" not in by_name["z"]  # it has none
    assert {s["name"]: s.get("display_name") for s in d["other_states"]} == {"q": "accumulator"}
    json.dumps(d)
    text = str(d)
    assert 's0 "Mb"  9' in text
    assert 'k1 "rate one" = 0.5' in text
    assert 'c "cell"  size 2' in text
    assert 'R1 "Mb decays": s0 -> 0' in text


def test_antimony_display_names_reach_describe():
    m = bngsim.Model.from_antimony_string(
        'species_0 is "Mb"; k1 is "rate one"\nspecies_0 = 9; k1 = 0.5\n'
        "J0: species_0 -> ; k1*species_0\n"
    )
    d = m.describe()
    assert d["species"][0]["display_name"] == "Mb"
    assert {p["name"]: p.get("display_name") for p in d["parameters"]}["k1"] == "rate one"


def test_a_model_from_a_network_has_no_display_names():
    m = bngsim.Model.load(bngsim.examples.path("binding"))
    d = m.describe(limit=None)
    assert not any("display_name" in e for k in ("species", "parameters") for e in d[k])
    with pytest.raises(ModelError, match="not found"):
        m.get_concentration("A")


def test_the_model_reads_and_writes_by_a_display_name_one_element_has(model):
    assert model.get_param("rate one") == model.get_param("k1") == 0.5
    assert model.get_concentration("ERK") == model.get_concentration("s2") == 4.0
    model.set_param("rate one", 0.75)
    assert model.get_param("k1") == 0.75
    model.set_concentration("ERK", 8.0)
    assert model.get_concentration("s2") == 8.0
    model.set_params({"rate one": 0.6, "k2": 0.3})
    assert (model.get_param("k1"), model.get_param("k2")) == (0.6, 0.3)
    # A compartment's size is a parameter, and its display name reads it.
    assert model.get_param("cell") == model.get_param("c") == 2.0
    # A species' display name is no parameter's, and the error says whose it is.
    with pytest.raises(ParameterError, match="SBML display name of the species 's2'"):
        model.get_param("ERK")


def test_an_id_wins_over_a_display_name(model):
    # x's display name is "s2", which is species s2's id.
    assert model.get_concentration("s2") == 4.0
    assert model.get_concentration("x") == 3.0
    r = _run(model)
    np.testing.assert_array_equal(r.species["s2"], r.species[:, model.species_names.index("s2")])


@pytest.mark.parametrize(
    ("call", "error", "code"),
    [
        (lambda m: m.get_concentration("Mb"), ModelError, "species.not_found"),
        (lambda m: m.set_concentration("Mb", 1.0), ModelError, "species.not_found"),
        (lambda m: bngsim.Simulator(m, sensitivity_ic=["Mb"]), ModelError, "species.not_found"),
        (lambda m: m.get_param("Mb"), ParameterError, "param.not_found"),
        (lambda m: m.set_param("Mb", 1.0), ParameterError, "param.not_found"),
        (lambda m: m.set_params({"Mb": 1.0}), ParameterError, "param.not_found"),
    ],
)
def test_a_display_name_the_file_gives_several_elements_reads_none(model, call, error, code):
    # Two species and a parameter are "Mb": whatever kind the lookup reads.
    before = (model.get_state().copy(), model.get_param("p"))
    with pytest.raises(error) as info:
        call(model)
    assert info.value.code == code
    assert info.value.details["close_matches"] == ["s0", "s1", "p"]
    assert "'s0', 's1' and 'p'" in str(info.value)
    np.testing.assert_array_equal(model.get_state(), before[0])
    assert model.get_param("p") == before[1]


def test_a_result_reads_a_display_name_and_refuses_a_shared_one(model):
    r = _run(model)
    np.testing.assert_array_equal(r.species["ERK"], r.species["s2"])
    np.testing.assert_array_equal(r.observables["ERK"], r.observables["s2"])
    np.testing.assert_array_equal(r.species[-1, "ERK"], r.species[-1, "s2"])
    for block in (r.species, r.observables):
        with pytest.raises(NotFoundError) as info:
            block["Mb"]
        # Every element of the file that has it: two species and a parameter.
        assert info.value.details["close_matches"] == ["s0", "s1", "p"]
        attr = "species" if block is r.species else "observables"
        assert f"result.{attr}['s0'] or result.{attr}['s1']" in str(info.value)
    with pytest.raises(NotFoundError):
        r.species["nothing"]


def test_the_record_gives_display_names_and_a_saved_result_reads_them(model, tmp_path):
    pytest.importorskip("h5py")
    r = _run(model)
    columns = r.record["columns"]
    assert {c["name"]: c.get("display_name") for c in columns["species"]} == {
        "s0": "Mb",
        "s1": "Mb",
        "s2": "ERK",
        "x": "s2",
        "y": None,
        "z": None,
        "q": "accumulator",
    }
    assert {c["name"]: c.get("display_name") for c in columns["observables"]}["s2"] == "ERK"
    shared = {c["name"]: c.get("display_name_shared") for c in columns["species"]}
    assert shared["s0"] == shared["s1"] == ["s0", "s1", "p"]
    assert {c["name"] for c in columns["species"] if c.get("display_name_is_an_id")} == {"x"}
    path = tmp_path / "r.h5"
    r.save(str(path))
    loaded = bngsim.Result.load(str(path))
    np.testing.assert_array_equal(loaded.species["ERK"], r.species["s2"])
    np.testing.assert_array_equal(loaded.observables["ERK"], r.observables["s2"])
    with pytest.raises(NotFoundError):
        loaded.species["Mb"]


def test_set_params_refuses_one_parameter_given_twice(model):
    with pytest.raises(UsageError, match="given twice") as info:
        model.set_params({"rate one": 1.0, "k1": 2.0})
    assert info.value.details["given"] == ["rate one", "k1"]
    assert model.get_param("k1") == 0.5


def test_a_parameter_a_rule_moves_is_read_by_its_display_name_as_a_state(model):
    # q is a parameter of the file that its rate rule makes a state of the
    # model, which set_concentration writes and Result.species reports.
    assert model.get_concentration("accumulator") == model.get_concentration("q")
    with pytest.raises(
        ParameterError, match="display name of 'q', which the model holds as a state"
    ):
        model.set_param("accumulator", 1.0)
    r = _run(model)
    np.testing.assert_array_equal(r.species["accumulator"], r.species["q"])


def test_a_display_name_where_it_does_not_apply_names_its_element(model):
    with pytest.raises(ParameterError) as info:
        model.set_param("Mb decays", 1.0)
    assert info.value.code == "param.not_found"
    assert "display name of the reaction 'R1', which has no value" in str(info.value)
    only = bngsim.Model.from_antimony_string(
        'species_0 is "Mb"\nspecies_0 = 9; k1 = 0.5\nJ0: species_0 -> ; k1*species_0\n'
    )
    with pytest.raises(ParameterError) as info:
        only.set_param("Mb", 1.0)
    assert "set_concentration('species_0', 1)" in str(info.value)
    assert info.value.details["is_a"] == "species"
    assert {"kind": "use_call", "call": "set_concentration", "name": "species_0"} in (
        info.value.remedies
    )


def test_sensitivities_by_display_name_are_the_ids(model):
    by_name = _run(model, sensitivity_params=["rate one"], sensitivity_ic=["ERK"])
    by_id = _run(model, sensitivity_params=["k1"], sensitivity_ic=["s2"])
    assert by_name.sensitivity_params == ["k1"]
    np.testing.assert_array_equal(by_name.sensitivities, by_id.sensitivities)


def test_parameter_scan_and_run_batch_read_display_names(model):
    sim = bngsim.Simulator(model)
    model.reset()
    by_name = sim.parameter_scan("rate one", [0.1, 0.9], t_span=(0, 2), n_points=3)
    model.reset()
    by_id = sim.parameter_scan("k1", [0.1, 0.9], t_span=(0, 2), n_points=3)
    for a, b in zip(by_name, by_id, strict=True):
        np.testing.assert_array_equal(a.species, b.species)
    assert model.get_param("k1") == 0.5
    rows = sim.run_batch(params=[{"rate one": 0.1}, {"cell": 4.0}], t_span=(0, 2), n_points=3)
    same = sim.run_batch(params=[{"k1": 0.1}, {"c": 4.0}], t_span=(0, 2), n_points=3)
    for a, b in zip(rows, same, strict=True):
        np.testing.assert_array_equal(a.species, b.species)
        assert a.record["run"]["parameters"] == b.record["run"]["parameters"]


def test_net_to_sbml_patterns_come_back_as_display_names(tmp_path):
    net = bngsim.examples.path("binding")
    patterns = bngsim.Model.load(net).species_names
    out = tmp_path / "binding.xml"
    bngsim.convert.net_to_sbml(net, str(out))
    m = bngsim.Model.from_sbml(str(out))
    assert [s["display_name"] for s in m.describe()["species"]] == patterns
    r = _run(m)
    for pattern, sid in zip(patterns, m.species_names, strict=True):
        np.testing.assert_array_equal(r.species[pattern], r.species[sid])


def test_the_text_form_shows_a_display_name_as_written():
    m = bngsim.Model.from_antimony_string(
        'species_0 is "Ca²⁺"\nspecies_0 = 1; k = 0.1\nJ0: species_0 -> ; k*species_0\n'
    )
    assert 'species_0 "Ca²⁺"' in str(m.describe())


def test_a_parameter_id_wins_over_a_species_display_name_on_a_result_too():
    m = bngsim.Model.from_antimony_string(
        'species_0 is "k"\nspecies_0 = 1; k = 0.1\nJ0: species_0 -> ; k*species_0\n'
    )
    with pytest.raises(ModelError, match="is a parameter"):
        m.get_concentration("k")
    r = _run(m)
    with pytest.raises(NotFoundError):
        r.species["k"]


@pytest.mark.parametrize(
    "src",
    [
        # A species an assignment rule sets: its observable reads the rule.
        'species A, z; z is "Zed"\nA = 5; k = 0.1\nJ0: A -> ; k*A\nz := 2*A\n',
        # A parameter its rate rule makes a state.
        'species A; z is "Zed"\nA = 5; k = 0.1; z = 1\nz\' = -z\nJ0: A -> ; k*A\n',
    ],
)
def test_the_observable_named_after_a_state_reads_its_display_name(src):
    m = bngsim.Model.from_antimony_string(src)
    r = _run(m)
    np.testing.assert_array_equal(r.species["Zed"], r.species["z"])
    np.testing.assert_array_equal(r.observables["Zed"], r.observables["z"])
    assert {c["name"]: c.get("display_name") for c in r.record["columns"]["observables"]}[
        "z"
    ] == "Zed"


def _shared(src: str):
    m = bngsim.Model.from_antimony_string(src)
    return m, _run(m)


@pytest.mark.parametrize(
    "src",
    [
        # A species and a parameter its rate rule makes a state.
        'species A, C; A is "X"; q is "X"\nA = 9; C = 1; k1 = 0.5; k2 = 0.1; q = 0\n'
        "q' = k2\nJ0: A -> C; k1*A\n",
        # Two species, one set by an assignment rule.
        'species A, T; A is "X"; T is "X"\nA = 9; k1 = 0.5\nJ0: A -> ; k1*A\nT := 2*A\n',
    ],
)
def test_a_shared_display_name_reads_no_column_live_or_loaded(src, tmp_path):
    m, r = _shared(src)
    with pytest.raises(ModelError, match="2 elements"):
        m.get_concentration("X")
    results = [r]
    if importlib.util.find_spec("h5py") is not None:
        r.save(str(tmp_path / "r.h5"))
        results.append(bngsim.Result.load(str(tmp_path / "r.h5")))
    for result in results:
        for block in (result.species, result.observables):
            with pytest.raises(NotFoundError, match="2 elements of the model's file"):
                block["X"]


def test_two_parameters_sharing_a_display_name_read_none_even_held_apart():
    # q is a state (its rate rule), k2 a parameter: the file names both "gain".
    m = bngsim.Model.from_antimony_string(
        'species A; k2 is "gain"; q is "gain"\nA = 1; k2 = 0.1; q = 0\nq\' = k2\nJ0: A -> ; k2*A\n'
    )
    with pytest.raises(ParameterError, match="2 elements"):
        m.set_param("gain", 4.0)
    with pytest.raises(ModelError, match="2 elements"):
        m.get_concentration("gain")
    assert m.get_param("k2") == 0.1


def test_a_display_name_that_is_a_reaction_id_reads_nothing():
    m, r = _shared('species_0 is "J0"\nspecies_0 = 1; k = 0.1\nJ0: species_0 -> ; k*species_0\n')
    assert m.describe()["species"][0]["display_name"] == "J0"
    with pytest.raises(ModelError, match="not found"):
        m.get_concentration("J0")
    with pytest.raises(NotFoundError):
        r.species["J0"]


_STEADY = (
    'species_0 is "Mb"; k1 is "rate one"\nspecies_0 = 1; ksyn = 2; k1 = 0.5\n'
    "J0: -> species_0; ksyn\nJ1: species_0 -> ; k1*species_0\n"
)


def test_the_steady_state_calls_read_display_names():
    m = bngsim.Model.from_antimony_string(_STEADY)
    sim = bngsim.Simulator(m)
    by_name = sim.steady_state(sensitivity_params=["rate one"])
    by_id = sim.steady_state(sensitivity_params=["k1"])
    assert by_name.converged and by_id.converged
    np.testing.assert_allclose(by_name["species_0"], 4.0, rtol=1e-6)  # ksyn/k1
    assert by_name.sensitivity_params == ["k1"]
    # d(ksyn/k1)/dk1 = -ksyn/k1**2 = -8.
    np.testing.assert_allclose(by_name.sensitivity, [[-8.0]], rtol=1e-6)
    np.testing.assert_array_equal(by_name.sensitivity, by_id.sensitivity)
    rows = sim.steady_state_batch(params=[{"rate one": 0.25}, {"rate one": 1.0}])
    np.testing.assert_allclose([r["species_0"] for r in rows], [8.0, 2.0], rtol=1e-6)
    all_by_name = sim.compute_all_sensitivities(t_span=(0, 2), n_points=3, params=["rate one"])
    all_by_id = sim.compute_all_sensitivities(t_span=(0, 2), n_points=3, params=["k1"])
    np.testing.assert_array_equal(all_by_name.sensitivities, all_by_id.sensitivities)


def _renamed_ids() -> str:
    """Species ``In`` and ``min`` and parameter ``max``, ids the model renames
    (``_ant_In``, ...), each also another element's display name."""
    doc = libsbml.SBMLDocument(3, 1)
    m = doc.createModel()
    c = m.createCompartment()
    c.setId("c")
    c.setSize(1.0)
    c.setConstant(True)
    for sid, name, value in (
        ("In", "Insulin", 1.0),
        ("s2", "In", 0.0),
        ("min", None, 2.0),
        ("s4", "min", 5.0),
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
    for pid, name, value in (("k1", "max", 0.5), ("max", "kcat", 7.0)):
        p = m.createParameter()
        p.setId(pid)
        p.setName(name)
        p.setValue(value)
        p.setConstant(True)
    r = m.createReaction()
    r.setId("J0")
    r.setReversible(False)
    ref = r.createReactant()
    ref.setSpecies("In")
    ref.setStoichiometry(1.0)
    ref.setConstant(True)
    pr = r.createProduct()
    pr.setSpecies("s2")
    pr.setStoichiometry(1.0)
    pr.setConstant(True)
    r.createKineticLaw().setMath(libsbml.parseL3Formula("k1 * In * c"))
    return libsbml.writeSBMLToString(doc)


def test_an_id_the_model_renamed_still_wins_over_a_display_name():
    """``In`` is the id of the species the model holds as ``_ant_In`` and the
    display name of ``s2``. It reads the species it is the id of (issue
    #2157), never the one it is the display name of."""
    m = bngsim.Model.from_sbml_string(_renamed_ids())
    assert {"_ant_In", "_ant_min"} <= set(m.species_names)
    assert m.get_concentration("In") == m.get_concentration("_ant_In") == 1.0
    assert m.get_concentration("min") == m.get_concentration("_ant_min") == 2.0
    assert (m.get_concentration("s2"), m.get_concentration("s4")) == (0.0, 5.0)
    m.set_param("max", 9.0)
    assert m.get_param("_ant_max") == m.get_param("max") == 9.0
    assert m.get_param("k1") == 0.5
    m.set_param("max", 7.0)
    # Their own display names still read them.
    assert m.get_concentration("Insulin") == m.get_concentration("_ant_In") == 1.0
    assert m.get_param("kcat") == 7.0
    r = _run(m)
    for name, other in (("In", "s2"), ("min", "s4")):
        np.testing.assert_array_equal(r.species[name], r.species[f"_ant_{name}"])
        assert not np.array_equal(r.species[name], r.species[other])


def test_a_numpy_array_of_display_names_is_read_as_a_list():
    m = bngsim.Model.from_antimony_string(_STEADY)
    sim = bngsim.Simulator(m)
    by_name = sim.compute_all_sensitivities(
        t_span=(0, 2), n_points=3, params=np.array(["rate one"])
    )
    by_id = sim.compute_all_sensitivities(t_span=(0, 2), n_points=3, params=["k1"])
    np.testing.assert_array_equal(by_name.sensitivities, by_id.sensitivities)


def test_a_reaction_with_the_same_display_name_competes_with_no_lookup():
    m = bngsim.Model.from_antimony_string(
        'species s2; s2 is "rx"; J0 is "rx"\ns2 = 3; k = 0.1\nJ0: s2 -> ; k*s2\n'
    )
    assert m.get_concentration("rx") == 3.0
    with pytest.raises(ParameterError) as info:
        m.get_param("rx")
    assert "display name of the species 's2': read it with" in str(info.value)
    assert info.value.details["is_a"] == "species"


def test_a_shared_display_names_remedies_are_of_the_kind_looked_up(model):
    with pytest.raises(ParameterError) as info:
        model.get_param("Mb")
    assert info.value.details["close_matches"] == ["s0", "s1", "p"]
    assert info.value.remedies == [{"kind": "use_name", "name": "p"}]


@pytest.mark.parametrize(
    "src",
    [
        'function f(x)\n  2*x\nend\nspecies s1; s1 is "f"\ns1 = 1; k = 0.1\nJ0: s1 -> ; f(k)*s1\n',
        'species s1; s1 is "E1"\ns1 = 1; k = 0.1\nJ0: s1 -> ; k*s1\nE1: at time > 5: k = 0.2\n',
    ],
)
def test_a_function_definition_or_event_id_is_an_id_too(src):
    m = bngsim.Model.from_antimony_string(src)
    name = m.describe()["species"][0]["display_name"]
    with pytest.raises(ModelError):
        m.get_concentration(name)
    with pytest.raises(NotFoundError):
        _run(m).species[name]


def _local_and_ids() -> str:
    """A reaction-local parameter with a display name, one with no value
    (no parameter of the model) named like a species, and species named like
    the model's id, the local parameter's, a rule's and an initial
    assignment's (Level 3 Version 2, where those have ids of their own)."""
    doc = libsbml.SBMLDocument(3, 2)
    m = doc.createModel()
    m.setId("mdl")
    c = m.createCompartment()
    c.setId("c")
    c.setSize(1.0)
    c.setConstant(True)
    for sid, name in (
        ("A", None),
        ("B", "mdl"),
        ("Q", "kl"),
        ("RU", "ruleid"),
        ("IA", "iaid"),
        ("G", "ghost"),
        ("S_trig", "trig"),
        ("S_eaid", "eaid"),
        ("S_klid", "klid"),
        ("S_los", "los"),
        ("S_unitid", "unitid"),
        ("S_sbmlid", "sbmlid"),
    ):
        s = m.createSpecies()
        s.setId(sid)
        if name is not None:
            s.setName(name)
        s.setCompartment("c")
        s.setInitialConcentration(1.0)
        s.setHasOnlySubstanceUnits(False)
        s.setBoundaryCondition(False)
        s.setConstant(False)
    r = m.createReaction()
    r.setId("R1")
    r.setReversible(False)
    ref = r.createReactant()
    ref.setSpecies("A")
    ref.setStoichiometry(1.0)
    ref.setConstant(True)
    kl = r.createKineticLaw()
    lp = kl.createLocalParameter()
    lp.setId("kl")
    lp.setName("local k")
    lp.setValue(2.0)
    unset = kl.createLocalParameter()
    unset.setId("unsetl")
    unset.setName("ghost")
    kl.setMath(libsbml.parseL3Formula("kl * A"))
    for pid in ("p", "q"):
        par = m.createParameter()
        par.setId(pid)
        par.setValue(1.0)
        par.setConstant(pid == "q")
    rule = m.createAssignmentRule()
    rule.setIdAttribute("ruleid")
    rule.setVariable("p")
    rule.setMath(libsbml.parseL3Formula("2 * q"))
    ia = m.createInitialAssignment()
    ia.setIdAttribute("iaid")
    ia.setSymbol("q")
    ia.setMath(libsbml.parseL3Formula("3"))
    # Ids Level 3 Version 2 lets an event's parts, a kinetic law, a list and
    # a unit have.
    kl.setIdAttribute("klid")
    m.getListOfSpecies().setIdAttribute("los")
    doc.setIdAttribute("sbmlid")
    ud = m.createUnitDefinition()
    ud.setId("per_time")
    unit = ud.createUnit()
    unit.setIdAttribute("unitid")
    unit.setKind(libsbml.UNIT_KIND_SECOND)
    unit.setExponent(-1)
    unit.setScale(0)
    unit.setMultiplier(1.0)
    ev = m.createEvent()
    ev.setUseValuesFromTriggerTime(True)
    trigger = ev.createTrigger()
    trigger.setIdAttribute("trig")
    trigger.setInitialValue(False)
    trigger.setPersistent(True)
    trigger.setMath(libsbml.parseL3Formula("time > 5"))
    assign = ev.createEventAssignment()
    assign.setIdAttribute("eaid")
    assign.setVariable("A")
    assign.setMath(libsbml.parseL3Formula("1"))
    return libsbml.writeSBMLToString(doc)


def test_a_local_parameter_has_its_display_name_and_local_and_model_ids_win():
    m = bngsim.Model.from_sbml_string(_local_and_ids())
    entry = {p["name"]: p for p in m.describe()["parameters"]}["_lp_R1_kl"]
    assert entry["display_name"] == "local k"
    assert m.get_param("local k") == m.get_param("_lp_R1_kl") == 2.0
    r = _run(m)
    # The model's id, a local parameter's, a rule's and an initial assignment's.
    for name in ("mdl", "kl", "ruleid", "iaid", "trig", "eaid", "klid", "los", "unitid", "sbmlid"):
        with pytest.raises(ModelError, match="also an id of the model's file"):
            m.get_concentration(name)
        with pytest.raises(NotFoundError, match="also an id of the model's file"):
            r.species[name]
    # A local parameter with no value is no parameter: "ghost" is G's alone.
    assert m.get_concentration("ghost") == m.get_concentration("G")
    # The hint gives the call that reads the element, and the error's fields.
    with pytest.raises(ParameterError) as info:
        m.get_param("kl")
    assert "the species 'Q', but also an id" in str(info.value)
    assert "model.get_concentration('Q')" in str(info.value)
    # No remedy points past the id to Q: "kl" names the local parameter.
    assert info.value.details["is_a"] is None


def test_a_sensitivity_list_says_why_a_display_name_reads_nothing(model):
    with pytest.raises(ParameterError, match="3 elements of the model's file"):
        bngsim.Simulator(model, sensitivity_params=["Mb"])
    m = bngsim.Model.from_sbml_string(_local_and_ids())
    with pytest.raises(ParameterError, match="also an id of the model's file"):
        bngsim.Simulator(m, sensitivity_params=["kl"])
    with pytest.raises(UsageError, match="also an id of the model's file"):
        bngsim.Simulator(m).compute_all_sensitivities(t_span=(0, 1), n_points=2, params=["kl"])


def test_a_result_names_the_other_blocks_column_of_a_display_name():
    # q is a parameter an event sets: a state with an observable, and no
    # species column.
    m = bngsim.Model.from_antimony_string(
        'species S; q is "switch"\nS = 1; q = 1; k = 0.1\nJ0: S -> ; k*q*S\n'
        "E1: at time > 1: q = 0\n"
    )
    r = _run(m)
    assert "q" not in r.species_names
    np.testing.assert_array_equal(r.observables["switch"], r.observables["q"])
    with pytest.raises(
        NotFoundError, match=r"display name of a column: result\.observables\['q'\]"
    ):
        r.species["switch"]


@pytest.mark.parametrize("how", ["squeeze", "run_batch", "run_replicates"])
def test_a_stack_keeps_display_names(model, how, tmp_path):
    sim = bngsim.Simulator(model, method="ssa" if how == "run_replicates" else "ode")
    if how == "squeeze":
        stack = bngsim.Result.squeeze([_run(model), _run(model)])
    elif how == "run_batch":
        stack = sim.run_batch(
            params=[{"k1": 0.5}, {"k1": 0.6}], t_span=(0, 2), n_points=3, squeeze=True
        )
    else:
        model.reset()
        stack = sim.run_replicates(3, t_span=(0, 2), n_points=3, seed=1, squeeze=True)
    stacks = [stack]
    if importlib.util.find_spec("h5py") is not None:
        stack.save(str(tmp_path / "s.h5"))
        stacks.append(bngsim.Result.load(str(tmp_path / "s.h5")))
    for s in stacks:
        columns = {c["name"]: c for c in s.record["columns"]["species"]}
        assert columns["s2"]["display_name"] == "ERK"
        assert columns["s0"]["display_name_shared"] == ["s0", "s1", "p"]
        assert columns["x"]["display_name_is_an_id"] is True
        np.testing.assert_array_equal(s.species["ERK"], s.species["s2"])
        with pytest.raises(NotFoundError):
            s.species["Mb"]


def _round6() -> str:
    """A species named like a function definition's id beside two parameters
    spelled like it, and a reaction named like another reaction's id. (A
    local parameter the model leaves out is ``_local_and_ids``' ``unsetl``;
    a law with no math, the other way to leave one out, is refused.)"""
    doc = libsbml.SBMLDocument(3, 1)
    m = doc.createModel()
    c = m.createCompartment()
    c.setId("c")
    c.setSize(1.0)
    c.setConstant(True)
    for sid, name in (("A", None), ("Q", "kk")):
        s = m.createSpecies()
        s.setId(sid)
        if name is not None:
            s.setName(name)
        s.setCompartment("c")
        s.setInitialConcentration(1.0)
        s.setHasOnlySubstanceUnits(False)
        s.setBoundaryCondition(False)
        s.setConstant(False)
    for pid in ("kk1", "kk2"):
        p = m.createParameter()
        p.setId(pid)
        p.setValue(0.1)
        p.setConstant(True)
    fd = m.createFunctionDefinition()
    fd.setId("kk")
    fd.setMath(libsbml.parseL3Formula("lambda(x, 2*x)"))
    for rid, name, math in (("R1", "R2", "kk(kk1) * A"), ("R2", None, "kk2 * A")):
        r = m.createReaction()
        r.setId(rid)
        if name is not None:
            r.setName(name)
        r.setReversible(False)
        ref = r.createReactant()
        ref.setSpecies("A")
        ref.setStoichiometry(1.0)
        ref.setConstant(True)
        r.createKineticLaw().setMath(libsbml.parseL3Formula(math))
    return libsbml.writeSBMLToString(doc)


def test_round_6_hints_and_owners():
    m = bngsim.Model.from_sbml_string(_round6())
    # "kk" is a function definition's id and Q's display name: the reason,
    # not names spelled like it, and no remedy past the id.
    with pytest.raises(ParameterError) as info:
        m.get_param("kk")
    assert "also an id of the model's file" in str(info.value)
    assert info.value.details["close_matches"] == []
    assert info.value.remedies == []
    with pytest.raises(ParameterError) as info:
        bngsim.Simulator(m, sensitivity_params=["kk"])
    said = str(info.value)
    assert "also an id of the model's file" in said
    assert "Close matches" not in said and "get_concentration" not in said
    # A reaction named like another reaction's id: no display-name hint.
    with pytest.raises(ParameterError) as info:
        m.get_param("R2")
    assert "display name" not in str(info.value)
