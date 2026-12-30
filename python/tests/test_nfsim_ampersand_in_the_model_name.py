"""A BNG XML whose model name holds a bare ``&``, which Python cannot parse.

BNG2.pl writes the model's file name into the XML as it is, so ``r&d.bngl``
gives ``<model id="r&d">``. NFsim reads that; Python's parser does not. The
checks for a model NFsim would run wrong read the XML in Python, and each used to
find nothing in such a file, so NFsim ran the model with no error.
"""

from __future__ import annotations

import inspect
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import _network_free_checks as checks
from bngsim import _network_free_params as params

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"

needs_nfsim = pytest.mark.skipif(not bngsim.HAS_NFSIM, reason="NFsim not compiled in")

_MODEL_NAME = re.compile(r'<model id="[^"]*"')


def _readers() -> dict[str, tuple]:
    """Every function of the two modules that takes the XML's path, by name,
    with the arguments to call it with after the path."""
    found: dict[str, tuple] = {}
    for module in (checks, params):
        for name, function in vars(module).items():
            if not inspect.isfunction(function) or function.__module__ != module.__name__:
                continue
            first, *rest = inspect.signature(function).parameters.values() or [None]
            if first is None or first.name != "xml_path":
                continue
            for backend in (
                ("nfsim", "rulemonkey") if "backend" in [p.name for p in rest] else ("",)
            ):
                found[f"{name}-{backend}" if backend else name] = (
                    function,
                    (backend,) if backend else (),
                )
    del found["_parse"]
    # RuleMonkey refuses the file itself, so its clock is not looked for.
    del found["rulemonkey_clock"], found["clock_readers"]
    del found["refuse_time_dependent_rate_laws-rulemonkey"]  # NFsim's alone
    function, _ = found["xml_names"]
    found["xml_names"] = (function, (("ListOfObservables", "Observable", "name"),))
    return found


READERS = _readers()

#: No file here has such a rule; test_nfsim_selectors.py makes them.
FOUND_IN_NO_FIXTURE = {"refuse_rulemonkey_filtered_rates"}


def _outcome(function, path: Path, args: tuple) -> object:
    try:
        found = function(path, *args)
    except bngsim.BngsimError as refused:
        return f"{type(refused).__name__}: {refused}"
    if isinstance(found, list) and found and isinstance(found[0], ET.Element):
        return [ET.tostring(el) for el in found]
    return found


@pytest.fixture(scope="module")
def named_twice(tmp_path_factory) -> list[tuple[Path, Path]]:
    """Each fixture BNG2.pl wrote, and a copy of it named ``r&d``."""
    plain, bare = tmp_path_factory.mktemp("plain"), tmp_path_factory.mktemp("bare")
    pairs = []
    for source in sorted(DATA.glob("*.xml")):
        text = source.read_text(encoding="utf-8")
        named, n = _MODEL_NAME.subn('<model id="r&d"', text)
        if n != 1 or "&" in text.replace("&lt;", "").replace("&gt;", ""):
            continue
        (plain / source.name).write_text(text, encoding="utf-8")
        (bare / source.name).write_text(named, encoding="utf-8")
        pairs.append((plain / source.name, bare / source.name))
    with pytest.raises(ET.ParseError):
        ET.parse(pairs[0][1])
    return pairs


@pytest.mark.parametrize("name", sorted(READERS))
def test_each_reader_finds_what_it_finds_in_a_plain_name(name, named_twice):
    """A reader added later is covered too: they are found by their argument."""
    function, args = READERS[name]
    found = [_outcome(function, plain, args) for plain, _ in named_twice]
    assert any(found) or name in FOUND_IN_NO_FIXTURE, "no fixture gives this one anything to find"
    for (_, bare), expected in zip(named_twice, found, strict=True):
        assert _outcome(function, bare, args) == expected, bare.name


def _named_r_and_d(tmp_path: Path, fixture: str) -> str:
    path = tmp_path / fixture
    text = (DATA / fixture).read_text(encoding="utf-8")
    path.write_text(_MODEL_NAME.sub('<model id="r&d"', text), encoding="utf-8")
    return str(path)


@needs_nfsim
@pytest.mark.parametrize(
    "fixture", ["mm_match_once_repeated_site.xml", "compartment_arrhenius_unwritten.xml"]
)
def test_a_session_refuses_what_it_refuses_in_a_plain_name(fixture, tmp_path):
    with pytest.raises(bngsim.ModelError) as plain:
        bngsim.NfsimSession(str(DATA / fixture))
    with pytest.raises(bngsim.ModelError) as bare:
        bngsim.NfsimSession(_named_r_and_d(tmp_path, fixture))
    assert str(bare.value) == str(plain.value)


@needs_nfsim
def test_a_session_keeps_the_compartment_guards(tmp_path):
    """Neither a parameter nor a species of a model with compartments is
    written: NFsim's volume factors would not follow."""
    with bngsim.NfsimSession(
        _named_r_and_d(tmp_path, "compartment_bimolecular_size2.xml")
    ) as session:
        session.initialize(seed=1)
        with pytest.raises(bngsim.ParameterError, match="compartment"):
            session.set_param("kf", 1.0)


@needs_nfsim
def test_a_changed_parameter_reaches_the_run(tmp_path):
    """The XML's parameters were unknown, so a changed model was refused."""
    model = bngsim.Model.from_net(str(DATA / "model_parameters.net"))
    model.set_param("kph", 0.0)
    fixture = "model_parameters.xml"
    plain, bare = (
        bngsim.Simulator(model, method="nf", xml_path=xml).run(t_span=(0, 20), n_points=3, seed=5)
        for xml in (str(DATA / fixture), _named_r_and_d(tmp_path, fixture))
    )
    rp = np.asarray(bare.observables)[:, list(bare.observable_names).index("RP")]
    assert np.all(rp == 0.0)  # nothing is phosphorylated at kph = 0
    assert np.array_equal(np.asarray(bare.observables), np.asarray(plain.observables))
