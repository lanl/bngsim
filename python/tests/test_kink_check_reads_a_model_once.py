"""Issue #2224: the #1332 kink check reads a model's laws once, not on each run.

Before a forward-sensitivity run the check asks whether a parameter sits on a
bend of a rate law (``abs``, ``min``, ``max``, ``clamp``, ``if()``). It wrote
every derived parameter and law out again, and walked each parsed law to
describe its bends with sympy, on every run: 15 of 46 ms a run on Giordano
2020, whose bends all read the clock and were dropped once described. None of
that moves with the parameters' values.

What a model is written as is now read once and kept by that text
(``_reading``), and each law's bends by the law (``_bends``); a call evaluates
the bends that read parameters alone. Kept by what was read, so two models that
differ anywhere the check looks do not share an answer, and a value set between
calls is seen.
"""

from __future__ import annotations

import warnings

import bngsim
import bngsim._parameter_kinks as pk
import numpy as np
import pytest
from bngsim._parameter_kinks import parameters_on_a_kink

K1 = 0.21
REFUSED = r"sits on a kink of a rate law"


def _net(params, functions=(), reactions=(), x0="0", species="X()") -> str:
    lines = ["s 1.3", f"k1 {K1}", *params]
    text = "begin parameters\n" + "".join(f"    {i} {t}\n" for i, t in enumerate(lines, 1))
    text += f"end parameters\nbegin species\n    1 {species} {x0}\n"
    text += "    2 E() 1\n    3 S() 0\nend species\n"
    text += "begin groups\n    1 Xo 1\nend groups\n"
    if functions:
        text += "begin functions\n"
        text += "".join(f"    {i} {t}\n" for i, t in enumerate(functions, 1))
        text += "end functions\n"
    rxns = list(reactions) or ["0 1 r", "1 0 k1"]
    text += "begin reactions\n" + "".join(f"    {i} {t}\n" for i, t in enumerate(rxns, 1))
    return text + "end reactions\n"


@pytest.fixture
def model(tmp_path):
    count = iter(range(10_000))

    def build(params, functions=(), reactions=(), x0="0", species="X()") -> bngsim.Model:
        path = tmp_path / f"kink_{next(count)}.net"
        path.write_text(_net(params, functions, reactions, x0, species))
        return bngsim.Model.from_net(str(path))

    return build


@pytest.fixture(autouse=True)
def nothing_kept():
    # By name, so the tests of what the check answers also run where nothing is kept.
    kept = [getattr(pk, n, None) for n in ("_reading", "_bends", "_law_symbols", "_parsed")]
    for cache in kept:
        if cache is not None:
            cache.cache_clear()
    yield
    for cache in kept:
        if cache is not None:
            cache.cache_clear()


@pytest.fixture
def counted(monkeypatch):
    """How often the work that does not read a value is done."""
    calls = {"bend_points": 0, "readings": 0, "written_out": 0}
    bend_points = pk._bend_points
    reading = getattr(pk, "_Reading", None)
    init = reading.__init__ if reading else None

    def counting_bend_points(expr, sp):
        calls["bend_points"] += 1
        return bend_points(expr, sp)

    def counting_init(self, shape):
        calls["readings"] += 1
        init(self, shape)

    import bngsim._codegen as cg

    inline = cg._inline_derived_param_refs

    def counting_inline(text, exprs, *a, **k):
        calls["written_out"] += 1
        return inline(text, exprs, *a, **k)

    monkeypatch.setattr(pk, "_bend_points", counting_bend_points)
    if reading:
        monkeypatch.setattr(reading, "__init__", counting_init)
    monkeypatch.setattr(cg, "_inline_derived_param_refs", counting_inline)
    return calls


def _run(m, params, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = bngsim.Simulator(m, method="ode", sensitivity_params=params)
        return sim, sim.run(t_span=(0, 100), n_points=2, **kw)


# --- the work is done once ---------------------------------------------------


def test_a_second_call_describes_no_bend_and_reads_no_law_again(model, counted):
    """On main each call walked every law with a bend: 3 here, each call."""
    m = model(
        ["q 0.5", "d 2*min(q, 1)"],
        functions=["r() 10*abs(q) + d + s", "g() max(q, 0.25)*Xo", "h() if(q > 2, 1, 0)"],
        reactions=["0 1 r", "1 0 g", "1 0 h"],
    )
    assert parameters_on_a_kink(m._core, ["q", "s"]) == []
    first = dict(counted)
    assert first["bend_points"] >= 3
    assert first["readings"] == 1
    assert first["written_out"] >= 3
    walked = pk._law_symbols.cache_info().misses
    for _ in range(4):
        assert parameters_on_a_kink(m._core, ["q", "s"]) == []
    assert counted == first
    assert pk._law_symbols.cache_info().misses == walked  # no law walked for its symbols again


def test_bends_that_read_the_state_or_the_clock_cost_nothing_again(model, counted):
    """The issue's case: every bend reads ``time()`` or the state, none is on a
    parameter's switch, and all were described and dropped on each run."""
    m = model(
        ["q 0.5", "t1 4", "t2 22"],
        functions=[
            "r() if(time() > t1, q, 2*q) + if(time() > t2, s, 0)",
            "g() max(Xo - q, 0)",
        ],
        reactions=["0 1 r", "1 0 g"],
    )
    sim, _ = _run(m, ["q", "t1"])
    first = dict(counted)
    assert first["bend_points"] == 2
    for _ in range(3):
        m.reset()
        sim.run(t_span=(0, 100), n_points=2)
    assert counted == first


def test_another_model_written_the_same_shares_the_reading(model, counted):
    """A batch asks each row's clone, and a refit builds the model again."""
    params, functions = ["q 0.5"], ["r() 10*abs(q) + s"]
    a, b = model(params, functions), model(params, functions)
    assert parameters_on_a_kink(a._core, ["q"]) == []
    first = dict(counted)
    assert parameters_on_a_kink(b._core, ["q"]) == []
    assert parameters_on_a_kink(a._core.clone(), ["q"]) == []
    assert counted == first


# --- a value set between calls is seen ---------------------------------------


def test_a_value_set_between_calls_is_read(model):
    m = model(["q 0.5"], functions=["r() 10*abs(q) + s"])
    on = ["'q' in reaction 1 (r): abs(q), on its switch at q = 0"]
    assert parameters_on_a_kink(m._core, ["q"]) == []
    m.set_param("q", 0.0)
    assert parameters_on_a_kink(m._core, ["q"]) == on
    m.set_param("q", -0.5)
    assert parameters_on_a_kink(m._core, ["q"]) == []
    m.set_param("q", 0.0)
    assert parameters_on_a_kink(m._core, ["q"]) == on


def test_a_run_after_a_clean_run_is_refused_once_the_value_is_on_the_kink(model):
    m = model(["q 0.5"], functions=["r() 10*min(q, 1) + s"])
    sim, res = _run(m, ["q"], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.asarray(res.sensitivities)[-1, 0, 0], 10 / K1, rtol=1e-6)
    m.reset()
    m.set_param("q", 1.0)
    with pytest.raises(bngsim.SensitivityUnsupportedError, match=REFUSED):
        sim.run(t_span=(0, 100), n_points=2)
    m.reset()
    m.set_param("q", 2.0)
    res = sim.run(t_span=(0, 100), n_points=2, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.asarray(res.sensitivities)[-1, 0, 0], 0.0, atol=1e-9)


def test_a_batch_row_on_the_kink_is_named_with_the_reading_kept(model):
    m = model(["q 0.5"], functions=["r() 10*abs(q) + s"])
    sim, _ = _run(m, ["q"])
    for rows, bad in (([{"q": 0.5}, {"q": 0.0}], 1), ([{"q": 0.0}, {"q": 0.5}], 0)):
        with (
            warnings.catch_warnings(),
            pytest.raises(
                bngsim.SensitivityUnsupportedError, match=f"run_batch row {bad}: .*" + REFUSED
            ),
        ):
            warnings.simplefilter("ignore")
            sim.run_batch(t_span=(0, 100), n_points=2, params=rows)


# --- two models that differ where the check looks do not share an answer -----

ON = "abs(q), on its switch at q = 0"

#: (what differs, the model on the kink, the model off it): the same parameter
#: names and values in both, so only what is written tells them apart.
PAIRS = [
    pytest.param(
        dict(params=["q 0"], functions=["r() 10*abs(q) + s"]),
        dict(params=["q 0"], functions=["r() 10*abs(q - 1) + s"]),
        id="a function's body",
    ),
    pytest.param(
        dict(params=["q 0", "d q"], functions=["r() 10*abs(d) + s"]),
        dict(params=["q 0", "d q - 1"], functions=["r() 10*abs(d) + s"]),
        id="a derived parameter's expression",
    ),
    pytest.param(
        dict(params=["q 0"], functions=["g() abs(q)", "r() 10*g() + s"]),
        dict(params=["q 0"], functions=["g() abs(q - 1)", "r() 10*g() + s"]),
        id="a function another calls",
    ),
    pytest.param(
        dict(params=["q 0", "kd 10*abs(q) + 1"], reactions=["0 1 s", "1 0 kd"]),
        dict(params=["q 0", "kd 10*abs(q) + 1"], reactions=["0 1 s", "1 0 k1"]),
        id="which parameter is a reaction's rate constant",
    ),
    pytest.param(
        dict(params=["q 0", "x0 10*abs(q)"], reactions=["0 1 s", "1 0 k1"], x0="x0"),
        dict(params=["q 0", "x0 10*abs(q)"], reactions=["0 1 s", "1 0 k1"], x0="s"),
        id="which parameter is an initial amount",
    ),
    pytest.param(
        dict(params=["q 0"], functions=["r() 10*abs(q) + s", "g() 1"], reactions=["0 1 r"]),
        dict(params=["q 0"], functions=["r() 10*abs(q) + s", "g() 1"], reactions=["0 1 g"]),
        id="which function a reaction reads",
    ),
]


@pytest.mark.parametrize("first", ["on", "off"])
@pytest.mark.parametrize(("on", "off"), PAIRS)
def test_models_that_differ_in_what_is_written_are_read_apart(model, on, off, first):
    """Asked in either order: neither model answers for the other."""
    m_on, m_off = model(**on), model(**off)
    order = [(m_on, True), (m_off, False)]
    for m, expected in (order if first == "on" else order[::-1]) * 2:
        lines = parameters_on_a_kink(m._core, ["q"])
        assert bool(lines) is expected, lines
        if expected:
            assert "abs(q)" in lines[0]


def test_models_that_differ_only_in_a_parameters_name_are_read_apart(model):
    """The same expressions, laws and reactions: the name is all that differs,
    and it is in the line."""
    a = model(["q 0", "kd 10*abs(q) + 1"], reactions=["0 1 s", "1 0 kd"])
    b = model(["q 0", "kx 10*abs(q) + 1"], reactions=["0 1 s", "1 0 kx"])
    for _ in range(2):
        assert parameters_on_a_kink(a._core, ["q"]) == [
            f"'q' in reaction 2 (rate constant kd): {ON}"
        ]
        assert parameters_on_a_kink(b._core, ["q"]) == [
            f"'q' in reaction 2 (rate constant kx): {ON}"
        ]


def test_models_that_differ_only_in_a_species_name_are_read_apart(model):
    made = dict(params=["q 0", "x0 10*abs(q)"], reactions=["0 1 s", "1 0 k1"], x0="x0")
    a, b = model(**made), model(**made, species="Y()")
    for _ in range(2):
        assert parameters_on_a_kink(a._core, ["q"]) == [
            f"'q' in the initial amount of X() (x0): {ON}"
        ]
        assert parameters_on_a_kink(b._core, ["q"]) == [
            f"'q' in the initial amount of Y() (x0): {ON}"
        ]


def test_a_derived_parameter_given_a_value_is_read_as_a_value(model):
    """``set_param`` on a derived parameter makes it a value of its own: its
    expression stays in the model as text, and only its flag says it is no
    longer read. The reading kept from before must not answer."""
    m = model(["q 0", "e 2*q"], functions=["r() 10*abs(e) + s"])
    assert parameters_on_a_kink(m._core, ["q", "e"]) == [
        f"'q' in reaction 1 (r): {ON}",
        "'e' in reaction 1 (r): abs(e), on its switch at e = 0",
    ]
    m.set_param("e", 7.0)
    assert parameters_on_a_kink(m._core, ["q", "e"]) == []
    m.set_param("q", 0.5)
    m.set_param("e", 0.0)
    assert parameters_on_a_kink(m._core, ["q", "e"]) == [
        "'e' in reaction 1 (r): abs(e), on its switch at e = 0"
    ]


# --- threads ------------------------------------------------------------------


def _too_long(model, n: int = 1500):
    """``r = 10*min(e0, 1) + s`` with ``e0 = q + a0 + ... `` too long to write
    out, read over the derived parameters it names (issue #1530)."""
    derived = [f"a{i} 0*w" for i in range(n)]
    e0 = "e0 q + " + " + ".join(f"a{i}" for i in range(n))
    return model(["q 1.0", "w 5", *derived, e0, "r 10*min(e0, 1) + s"])


def test_what_a_parameter_reaches_is_worked_out_for_each_call(model, monkeypatch):
    """Its memo holds a placeholder while it is filled. Kept with the reading,
    a second thread of a batch read the placeholder for the answer, found that
    ``q`` moved nothing, and the kink was not refused."""
    m = _too_long(model)
    used = []
    kinks = pk._kinks

    def recording(*a, reach=None, **k):
        if reach is not None:
            used.append(reach)
        return kinks(*a, reach=reach, **k)

    monkeypatch.setattr(pk, "_kinks", recording)
    for _ in range(3):
        assert len(parameters_on_a_kink(m._core, ["q"])) == 1
    assert len(used) == 3
    assert len({id(r) for r in used}) == 3


def test_threads_asking_about_one_model_all_find_the_kink(model):
    """A parallel batch's workers ask at once, each of its row's clone."""
    import sys
    import threading

    m = _too_long(model)
    expected = parameters_on_a_kink(m._core, ["q"])
    assert len(expected) == 1 and "the sides were not compared" in expected[0]
    n = 8
    cores = [m._core.clone() for _ in range(n)]
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        for _ in range(3):
            for kept in (pk._reading, pk._bends, pk._law_symbols):
                kept.cache_clear()
            start, got = threading.Barrier(n), [None] * n

            def work(i, start=start, got=got):
                start.wait()
                got[i] = parameters_on_a_kink(cores[i], ["q"])

            threads = [threading.Thread(target=work, args=(i,)) for i in range(n)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            assert got == [expected] * n
    finally:
        sys.setswitchinterval(interval)


# --- what is asked is not kept with what is read ------------------------------


def test_conditions_asked_or_not_read_the_same_kept_laws(model, counted):
    m = model(["q 0"], functions=["r() if(q > 0, 10*q, 0) + s"])
    on = ["'q' in reaction 1 (r): if(q > 0, ...), on its switch at q = 0"]
    for _ in range(2):
        assert parameters_on_a_kink(m._core, ["q"], conditions=False) == []
        assert parameters_on_a_kink(m._core, ["q"], conditions=True) == on
    assert counted["bend_points"] == 1


def test_the_parameters_asked_about_are_not_kept(model):
    m = model(["q 0", "w 1"], functions=["r() 10*abs(q) + 5*min(w, 1) + s"])
    q = f"'q' in reaction 1 (r): {ON}"
    w = "'w' in reaction 1 (r): min(1, w), whose arguments [1, w] tie at 1"
    for _ in range(2):
        assert parameters_on_a_kink(m._core, ["s"]) == []
        assert parameters_on_a_kink(m._core, ["q"]) == [q]
        assert parameters_on_a_kink(m._core, ["w"]) == [w]
        assert sorted(parameters_on_a_kink(m._core, ["w", "q", "s"])) == sorted([q, w])
        assert parameters_on_a_kink(m._core, []) == []


def test_a_derived_parameter_asked_about_keeps_its_name(model, counted):
    """Issue #475: asked about ``d``, a bend over ``d`` is ``d``'s; asked about
    ``q``, it is ``q``'s, with ``d`` written out. Each group's laws are written
    out once."""
    m = model(["q 0", "d 2*q"], functions=["r() 10*abs(d) + s"])
    for _ in range(3):
        assert parameters_on_a_kink(m._core, ["q"]) == [
            "'q' in reaction 1 (r): abs(q), on its switch at q = 0"  # sympy: |2q| = 2|q|
        ]
        assert parameters_on_a_kink(m._core, ["d"]) == [
            "'d' in reaction 1 (r): abs(d), on its switch at d = 0"
        ]
    assert counted["written_out"] == 2


def test_more_derived_parameters_asked_about_than_groups_are_kept(model, monkeypatch):
    monkeypatch.setattr(pk, "_GROUPS_KEPT", 2)
    derived = [f"d{i} {i + 1}*q" for i in range(6)]
    law = " + ".join(f"abs(d{i})" for i in range(6))
    m = model(["q 0", *derived], functions=[f"r() {law} + s"])
    names = [f"d{i}" for i in range(6)]
    expected = [
        f"'d{i}' in reaction 1 (r): abs(d{i}), on its switch at d{i} = 0" for i in range(6)
    ]
    for _ in range(2):
        assert parameters_on_a_kink(m._core, names) == expected
        assert len(pk._reading(pk._shape(m._core))._texts) <= 2


def test_a_derived_parameter_too_long_to_write_out_is_read_the_same_again(model):
    """Issue #1530's reading over the derived parameters, from the kept texts."""
    chain = ["e0 q"] + [f"e{i + 1} e{i}*(1 + e{i})/(1 + e{i})" for i in range(9)]
    m = model(["q 1.0", *chain, "r 10*min(e9, 1) + s"])
    first = parameters_on_a_kink(m._core, ["q"])
    assert len(first) == 1 and "the sides were not compared" in first[0]
    assert parameters_on_a_kink(m._core, ["q"]) == first
    m.set_param("q", 0.5)
    assert parameters_on_a_kink(m._core, ["q"]) == []


# --- what is kept is bounded, and a model the key cannot hold is still read --


def test_the_readings_kept_are_bounded(model):
    assert pk._reading.cache_info().maxsize == pk._READINGS_KEPT
    for i in range(pk._READINGS_KEPT + 4):
        m = model(["q 0"], functions=[f"r() 10*abs(q - {i}) + s"])
        assert bool(parameters_on_a_kink(m._core, ["q"])) is (i == 0)
    assert pk._reading.cache_info().currsize == pk._READINGS_KEPT
    assert pk._bends.cache_info().maxsize == pk._law_symbols.cache_info().maxsize


def test_a_shape_with_no_hash_is_read_without_being_kept(model, monkeypatch, counted):
    shape = pk._shape

    def unhashable(core):
        names, is_e, exprs, rxns, functions, species, ics = shape(core)
        return (names, is_e, exprs, rxns, tuple((n, [b]) for n, b in functions), species, ics)

    m = model(["q 0"], functions=["r() 10*abs(q) + s"])
    monkeypatch.setattr(pk, "_shape", unhashable)
    monkeypatch.setattr(
        pk,
        "_rate_law_texts",
        lambda n, r, f, s, i, _r=pk._rate_law_texts: _r(
            n, r, tuple((k, b[0]) for k, b in f), s, i
        ),
    )
    for _ in range(2):
        assert parameters_on_a_kink(m._core, ["q"]) == [f"'q' in reaction 1 (r): {ON}"]
    assert counted["readings"] == 2
    assert pk._reading.cache_info().currsize == 0


def test_a_model_with_no_bend_keeps_its_reading_and_parses_nothing(model, counted):
    m = model(["q 0"], functions=["r() 10*q + s"])
    for _ in range(3):
        assert parameters_on_a_kink(m._core, ["q"]) == []
    assert counted == {"bend_points": 0, "readings": 1, "written_out": 0}
    assert pk._parsed.cache_info().currsize == 0
