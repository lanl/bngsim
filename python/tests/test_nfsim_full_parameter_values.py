"""NFsim is loaded with the parameters' full values, not the XML's eight digits (#2516).

BNG2.pl writes each parameter's ``value=`` to eight digits, so ``third 1/3`` is
``0.33333333`` in the XML, beside ``expr="1/3"``. NFsim ran on that number where
nobody had changed a parameter: ``if(third*3==1, k, 0)`` was 0 and its rule
never fired, Au(10) = 1000 for the 367.9 of ``method="ode"``, with no message.
The wrapper now works every parameter out from its ``expr=`` for the copy of the
XML NFsim reads, as it already did for a run with any parameter changed.

``xml_digits*.{bngl,net,xml}`` (BNG2.pl 2.9.6): A(s~u) -> A(s~p) at
``if(third*3==1, rate, 0)``, 1000 molecules, so Au(10) is binomial with
p = exp(-10*rate).

Oracle: that binomial's mean and spread, which the generated network's SSA has
too.
"""

from __future__ import annotations

import math
import os
import tempfile
import warnings
from pathlib import Path

import bngsim
import numpy as np
import pytest

pytestmark = pytest.mark.skipif(
    not getattr(bngsim, "HAS_NFSIM", False), reason="NFsim not compiled in"
)

DATA = Path(__file__).resolve().parents[2] / "tests" / "data" / "nfsim"
N0, T_END, SEEDS = 1000, 10.0, range(1, 21)
Z_MAX = 4.5


def _z(counts: list[float], rate: float) -> float:
    """How far the mean of *counts* lies from the binomial's, in its standard errors."""
    p = math.exp(-rate * T_END)
    return (np.mean(counts) - N0 * p) / math.sqrt(N0 * p * (1.0 - p) / len(counts))


def _simulator(name: str, seed: int, *, xml: Path | None = None, write=None) -> float:
    model = bngsim.Model.from_net(str(DATA / f"{name}.net"))
    if write is not None:
        model.set_param(*write)
    sim = bngsim.Simulator(model, method="nf", xml_path=str(xml or DATA / f"{name}.xml"))
    result = sim.run(t_span=(0, T_END), n_points=2, seed=seed)
    return float(result.observables["Au"][-1])


def _session(name: str, seed: int, *, xml: Path | None = None, before=None, after=None) -> float:
    session = bngsim.NfsimSession(str(xml or DATA / f"{name}.xml"))
    try:
        if before is not None:
            before(session)
        session.initialize(seed=seed)
        if after is not None:
            after(session)
        session.step_to(T_END)
        values = dict(
            zip(session.get_observable_names(), session.get_observable_values(), strict=True)
        )
        return float(values["Au"])
    finally:
        session.destroy()


RUNNERS = {"simulator": _simulator, "session": _session}


def _refused_where_the_model_differs(runner: str, name: str, *, xml: Path | None = None) -> bool:
    """A Simulator holds a model beside the XML, and its run is refused where
    the two disagree on a parameter, before NFsim is loaded. A session holds the
    XML alone and reads it as written. True where *runner* is the Simulator, and
    the refusal was the one that names both numbers."""
    if runner != "simulator":
        return False
    with pytest.raises(bngsim.SimulationError, match="in the XML.*in the model"):
        _simulator(name, 1, xml=xml)
    return True


@pytest.mark.parametrize("runner", list(RUNNERS))
@pytest.mark.parametrize("name", ["xml_digits", "xml_digits_compartment"])
def test_a_rule_that_the_full_value_turns_on_fires(name, runner):
    """third*3 == 1 holds for 1/3 and not for 0.33333333: the rule ran at 0."""
    counts = [RUNNERS[runner](name, seed) for seed in SEEDS]
    assert max(counts) < N0, "the rule never fired in some run"
    assert abs(_z(counts, 0.1)) < Z_MAX, np.mean(counts)


@pytest.mark.parametrize("runner", list(RUNNERS))
def test_a_parameter_bng2_reads_another_way_leaves_the_file_as_written(runner):
    """``p if(x,c,7)`` with ``x 0.0`` is 5 to BNG2.pl, which counts a zero
    written 0.0 as true, and 7 to an evaluator: the XML's 5 is BNG2.pl's number
    and stays. What its full value is, where it has more digits than the file,
    is not known here, so no parameter of such a model is worked out: the
    file's ``third`` is 0.33333333 and the rule is off, as it was."""
    if _refused_where_the_model_differs(runner, "xml_digits_two_ways"):
        return
    assert RUNNERS[runner]("xml_digits_two_ways", 1) == N0


def test_a_model_left_as_written_holds_the_files_numbers():
    session = bngsim.NfsimSession(str(DATA / "xml_digits_two_ways.xml"))
    try:
        session.initialize(seed=1)
        assert session.get_parameter("p") == 5.0
        assert session.get_parameter("third") == 0.33333333
    finally:
        session.destroy()


def test_a_session_holds_the_full_value():
    session = bngsim.NfsimSession(str(DATA / "xml_digits.xml"))
    try:
        session.initialize(seed=1)
        assert session.get_parameter("third") == 1 / 3
        assert session.get_parameter("k") == 0.1
    finally:
        session.destroy()


def test_the_xmls_number_set_by_hand_is_run_on():
    """A caller who wants the eight digits sets them: the rule is off again,
    under NFsim as in the generated network."""
    assert _simulator("xml_digits", 1, write=("third", 0.33333333)) == N0
    assert _session("xml_digits", 1, before=lambda s: s.set_param("third", 0.33333333)) == N0


def test_another_parameters_change_leaves_the_full_values():
    """k = 0.2 and third as it was: the rule fires at 0.2."""
    counts = [_simulator("xml_digits", seed, write=("k", 0.2)) for seed in SEEDS]
    assert abs(_z(counts, 0.2)) < Z_MAX, np.mean(counts)
    counts = [
        _session("xml_digits", seed, before=lambda s: s.set_param("k", 0.2)) for seed in SEEDS
    ]
    assert abs(_z(counts, 0.2)) < Z_MAX, np.mean(counts)


def test_a_change_taken_back_is_the_run_with_none():
    """clear_param_overrides() puts a live session on the values it would have
    loaded with: seed for seed the run nobody touched. It loaded the eight
    digits and cleared to the full values."""

    def touch(session):
        session.set_param("k", 0.2)
        session.clear_param_overrides()

    for seed in (1, 2, 3):
        assert _session("xml_digits", seed, after=touch) == _session("xml_digits", seed)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ('value="0.1" expr="0.1"', 'value="0.1" expr="zz*2"'),
        ('value="0.1" expr="0.1"', 'value="0.1" expr="nosuchfn(3)"'),
    ],
    ids=["a name the file does not have", "a function bngsim does not have"],
)
@pytest.mark.parametrize("runner", list(RUNNERS))
def test_a_table_bngsim_cannot_work_out_runs_as_the_file_is_written(tmp_path, runner, old, new):
    """No reason to refuse a model nobody changed: NFsim reads ``value=`` alone,
    and is loaded with the file as written, eight digits and the rule off."""
    text = (DATA / "xml_digits.xml").read_text()
    assert text.count(old) == 1
    xml = tmp_path / "xml_digits.xml"
    xml.write_text(text.replace(old, new))
    assert RUNNERS[runner]("xml_digits", 1, xml=xml) == N0


@pytest.mark.parametrize("runner", list(RUNNERS))
def test_a_parameter_with_no_expression_keeps_its_value(tmp_path, runner):
    """An XML that gives ``third`` as a number alone says nothing of 1/3."""
    text = (DATA / "xml_digits.xml").read_text()
    assert text.count(' expr="1/3"') == 1
    xml = tmp_path / "xml_digits.xml"
    xml.write_text(text.replace(' expr="1/3"', ""))
    assert RUNNERS[runner]("xml_digits", 1, xml=xml) == N0


def test_only_the_parameter_with_no_expression_keeps_its_value(tmp_path):
    """``kv = 1/(NA*V)`` of model_parameters.xml is written to eight digits.
    With ``NA`` given as a number alone, kv is still worked out, from that NA."""
    text = (DATA / "model_parameters.xml").read_text()
    old = 'value="6.0221408e+23" expr="6.02214076e23"'
    assert text.count(old) == 1
    xml = tmp_path / "model_parameters.xml"
    xml.write_text(text.replace(old, 'value="6.0221408e+23"'))
    session = bngsim.NfsimSession(str(xml))
    try:
        session.initialize(seed=1)
        avogadro, volume = session.get_parameter("NA"), session.get_parameter("V")
        assert avogadro == 6.0221408e23
        assert session.get_parameter("kv") == 1 / (avogadro * volume)
    finally:
        session.destroy()


@pytest.mark.parametrize("runner", list(RUNNERS))
def test_a_kept_number_beside_full_ones_is_not_a_mix(runner):
    """``a 1/3`` beside ``b if(x,1/3,7)`` with ``x 0.0``: BNG2.pl writes both
    as 0.33333333, and ``a == b`` there. b's expression gives 7 here, so its
    full value is not known, and a full ``a`` beside the eight digits of ``b``
    would be the one pair that differs: the rule fired, and would not."""
    if _refused_where_the_model_differs(runner, "xml_digits_mix"):
        return
    counts = [RUNNERS[runner]("xml_digits_mix", seed) for seed in SEEDS]
    assert max(counts) < N0, "the rule never fired in some run"
    assert abs(_z(counts, 0.1)) < Z_MAX, np.mean(counts)


@pytest.mark.parametrize("runner", list(RUNNERS))
def test_a_short_kept_number_is_not_taken_for_exact(tmp_path, runner):
    """``0.1*3`` is written 0.3 and is 0.30000000000000004: a kept number of
    one digit can be a rounding too."""
    text = (DATA / "xml_digits_mix.xml").read_text()
    for old, new in (
        ('value="0.33333333" expr="1/3"', 'value="0.3" expr="0.1*3"'),
        ('value="0.33333333" expr="if(x,(1/3),7)"', 'value="0.3" expr="if(x,(0.1*3),7)"'),
    ):
        assert text.count(old) == 1
        text = text.replace(old, new)
    xml = tmp_path / "xml_digits_mix.xml"
    xml.write_text(text)
    if _refused_where_the_model_differs(runner, "xml_digits_mix", xml=xml):
        return
    assert RUNNERS[runner]("xml_digits_mix", 1, xml=xml) < N0


def _with_rate(tmp_path: Path, rate: str) -> Path:
    text = (DATA / "xml_digits.xml").read_text()
    old = 'value="0.1" expr="0.1"'
    assert text.count(old) == 1
    xml = tmp_path / "xml_digits.xml"
    xml.write_text(text.replace(old, f'value="{rate}" expr="{rate}"'))
    return xml


def test_an_xml_written_again_is_read_again_by_a_simulator(tmp_path):
    """The values are worked out once and kept with the copy NFsim reads; a
    file written again between two runs is another file. k = 0.1, then 5:
    exp(-50) of 1000 is none left."""
    xml = _with_rate(tmp_path, "0.1")
    model = bngsim.Model.from_net(str(DATA / "xml_digits.net"))
    sim = bngsim.Simulator(model, method="nf", xml_path=str(xml))
    first = sim.run(t_span=(0, T_END), n_points=2, seed=1, start="initial")
    assert 300 < first.observables["Au"][-1] < 450
    _with_rate(tmp_path, "5")
    second = sim.run(t_span=(0, T_END), n_points=2, seed=1, start="initial")
    assert second.observables["Au"][-1] == 0


def test_an_xml_written_again_at_the_same_size_and_time_is_read_again(tmp_path):
    """By its bytes: k = 0.1, then 0.9 in a file of the same length with its
    time put back."""
    xml = _with_rate(tmp_path, "0.1")
    stamp = xml.stat()
    session = bngsim.NfsimSession(str(xml))
    try:
        session.initialize(seed=1)
        assert session.get_parameter("k") == 0.1
        _with_rate(tmp_path, "0.9")
        os.utime(xml, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
        assert xml.stat().st_size == stamp.st_size
        session.initialize(seed=1)
        assert session.get_parameter("k") == 0.9
    finally:
        session.destroy()


def test_an_xml_written_again_after_an_evaluate_is_read_again(tmp_path):
    """evaluate() reads the parameters before any load; the load after it is
    of the file as it then is, parameters and seed amounts alike."""
    xml = _with_rate(tmp_path, "0.1")
    session = bngsim.NfsimSession(str(xml))
    try:
        assert session.evaluate("k") == 0.1
        _with_rate(tmp_path, "5")
        session.initialize(seed=1)
        assert session.get_parameter("k") == 5.0
        assert session.get_parameter("third") == 1 / 3
    finally:
        session.destroy()


def test_an_xml_written_again_is_read_again_by_a_session(tmp_path):
    xml = _with_rate(tmp_path, "0.1")
    session = bngsim.NfsimSession(str(xml))
    try:
        session.initialize(seed=1)
        assert session.get_parameter("k") == 0.1
        assert session.get_parameter("third") == 1 / 3
        _with_rate(tmp_path, "5")
        session.initialize(seed=1)
        assert session.get_parameter("k") == 5.0
        assert session.get_parameter("third") == 1 / 3
        session.step_to(T_END)
        assert session.get_observable_values()[0] == 0
    finally:
        session.destroy()


def test_the_kept_copy_is_written_again_where_it_is_gone():
    """The copy NFsim reads is kept between loads in the temporary directory,
    which a system sweeps: the next load writes it again."""
    session = bngsim.NfsimSession(str(DATA / "xml_digits.xml"))
    try:
        session.initialize(seed=1)
        # Where the C++ library and Python each look for the directory.
        folders = {tempfile.gettempdir(), *(os.environ.get(v) for v in ("TMP", "TEMP", "TMPDIR"))}
        copies = [
            copy
            for folder in folders
            if folder
            for copy in Path(folder).glob(f"bngsim_paramxml_{os.getpid()}_*.xml")
        ]
        assert copies, "no copy with the full values was kept"
        for copy in copies:
            copy.unlink(missing_ok=True)  # one folder can be named twice
        session.initialize(seed=1)
        assert session.get_parameter("third") == 1 / 3
        session.step_to(T_END)
        assert session.get_observable_values()[0] < N0
    finally:
        session.destroy()


def test_a_load_nfsim_refuses_names_the_file_it_was_given(tmp_path):
    """NFsim's log names the file it read, which is bngsim's copy with the full
    values in it: a path the caller never gave, and another one at each load.
    The fixture is one NFsim refuses, given a ``third 1/3`` so that there is a
    copy."""
    text = (DATA / "two_tag_function_product_split.xml").read_text()
    first = '<Parameter id="k" type="Constant" value="2e-5" expr="2e-5"/>'
    assert text.count(first) == 1
    third = '<Parameter id="third" type="Constant" value="0.33333333" expr="1/3"/>'
    xml = tmp_path / "refused.xml"
    xml.write_text(text.replace(first, third + first))
    session = bngsim.NfsimSession(str(xml))
    with pytest.raises(bngsim.BngsimError) as refused:
        session.initialize(seed=1)
    assert "bngsim_paramxml" not in str(refused.value)
    assert f"reading xml file ({xml})" in str(refused.value)


def _seeded_by_a_product(tmp_path: Path, value: str) -> Path:
    """``xml_digits`` seeded with ``A0 f*N``, f 0.57 and N 100, written *value*."""
    text = (DATA / "xml_digits.xml").read_text()
    rate = '<Parameter id="k" type="Constant" value="0.1" expr="0.1"/>'
    assert text.count(rate) == 1
    text = text.replace(
        rate,
        rate
        + '\n      <Parameter id="f" type="Constant" value="0.57" expr="0.57"/>'
        + '\n      <Parameter id="N" type="Constant" value="100" expr="100"/>'
        + f'\n      <Parameter id="A0" type="ConstantExpression" value="{value}" expr="f*N"/>',
    )
    assert text.count('concentration="1000"') == 1
    xml = tmp_path / "xml_digits.xml"
    xml.write_text(text.replace('concentration="1000"', 'concentration="A0"'))
    return xml


def _started(xml: Path, before=None) -> tuple[float, float, list[str]]:
    """A session's A0, its first count and what it said of rounded seeds."""
    session = bngsim.NfsimSession(str(xml))
    try:
        if before is not None:
            before(session)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            session.initialize(seed=1)
        counts = dict(
            zip(session.get_observable_names(), session.get_observable_values(), strict=True)
        )
        said = [
            str(w.message) for w in caught if issubclass(w.category, bngsim.SsaRoundingWarning)
        ]
        return session.get_parameter("A0"), float(counts["Au"]), said
    finally:
        session.destroy()


def test_a_seed_amount_that_is_a_whole_count_in_the_file_is_not_called_rounded(tmp_path):
    """``0.57*100`` is 56.99999999999999 and the file has 57: NFsim on its own
    reads 57, so nothing was rounded and nothing starts a molecule apart."""
    assert 0.57 * 100 != 57
    a0, count, said = _started(_seeded_by_a_product(tmp_path, "57"))
    assert a0 == 0.57 * 100
    assert count == 57.0
    assert said == []


def test_a_seed_amount_that_is_not_whole_in_the_file_is_still_called_rounded(tmp_path):
    """The file's own 56.5 is what NFsim alone would truncate to 56."""
    xml = _seeded_by_a_product(tmp_path, "57")
    text = xml.read_text()
    for old, new in (
        ('value="0.57" expr="0.57"', 'value="0.25" expr="0.25"'),
        ('value="100" expr="100"', 'value="226" expr="226"'),
        ('value="57" expr="f*N"', 'value="56.5" expr="f*N"'),
    ):
        assert text.count(old) == 1
        text = text.replace(old, new)
    xml.write_text(text)
    a0, count, said = _started(xml)
    assert a0 == 56.5
    assert count == 57.0
    assert len(said) == 1 and "one molecule lower" in said[0] and "at 56" in said[0]


def test_a_seed_amount_the_caller_moved_off_a_whole_count_is_still_called_rounded(tmp_path):
    """With a parameter set, the amount is the caller's and not the file's."""
    xml = _seeded_by_a_product(tmp_path, "57")
    a0, count, said = _started(xml, before=lambda s: s.set_param("N", 99))
    assert a0 == 0.57 * 99
    assert count == 56.0
    assert len(said) == 1 and f"{0.57 * 99!r} -> 56" in said[0]
