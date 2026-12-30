"""Which parameters a condition's text names, read in one pass (issue #2354).

The switch-condition scope compiled a whole-word pattern for every name in the
model's parameter table each time it was built, and a threshold or condition
was searched with each of them in turn. On BIOMD0000000235, with 2,886 names,
that was 105 ms of the first run. :func:`_params_named_in` now reads the text
once, splitting names out the way ExprTk's lexer does, and looks them up. That
reading also finds `thr` in `2thr`, which ExprTk reads as `2*thr` and the
whole-word patterns missed, so a crossing at `time()<2thr` was taken for one no
parameter moves. A name with a character outside ``[A-Za-z0-9_]``, which no
model's file writes, is still searched for with its pattern.
"""

from __future__ import annotations

import logging
import random
import re

import bngsim
import bngsim._switch_sensitivity as sw
import numpy as np
import pytest

_N_PARAMS = 300

MANY = (
    "begin parameters\n"
    + "".join(f"    {i + 1} p{i} {i + 1}.0\n" for i in range(_N_PARAMS))
    + f"    {_N_PARAMS + 1} k 1.0\n"
    + f"    {_N_PARAMS + 2} k2 2.0\n"
    + f"    {_N_PARAMS + 3} thr 5.0\n"
    + """end parameters
begin functions
    1 rate() if(time()<thr,k,0)
end functions
begin species
    1 A() 10
    2 B() 0
end species
begin reactions
    1 1 2 rate
end reactions
"""
)


def _scope(tmp_path):
    path = tmp_path / "many.net"
    path.write_text(MANY)
    return sw.switch_condition_scope(bngsim.Model.from_net(str(path))._core)


def _by_pattern(text: str, names) -> set[str]:
    return {n for n in names if sw._whole_word(n).search(text)}


_DIGITS = "0123456789"
_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_"


def _lexed_names(text: str) -> set[str]:
    """Every name in *text* as ExprTk's lexer reads it, written out by hand: a
    number is read first wherever one starts (digits, an optional `.` and
    digits, or `.` and digits, then an exponent if digits follow the `e`), so
    `2k` is the number 2 and the name `k`; a name starts with a letter or `_`
    and runs over letters, digits and `_`. ExprTk refuses an `e` after a number
    with no digit after it (`2e`, `2e+k`), and a `_` against a number (`2_k`),
    where this reads a name: no model holding either loads, so that reading
    reaches no run. A `.` ends a name here, where ExprTk
    reads `a.b` as one dotted symbol: no model's name holds a dot, so a dotted
    symbol is one ExprTk refuses, and reading `a` in it only names one more
    parameter than the text can."""
    names: set[str] = set()
    i, n = 0, len(text)

    def digits(j: int) -> int:
        while j < n and text[j] in _DIGITS:
            j += 1
        return j

    while i < n:
        c = text[i]
        if c in _LETTERS:
            j = i + 1
            while j < n and (text[j] in _LETTERS or text[j] in _DIGITS):
                j += 1
            names.add(text[i:j])
            i = j
        elif c in _DIGITS or (c == "." and i + 1 < n and text[i + 1] in _DIGITS):
            j = digits(i)
            if j < n and text[j] == ".":
                j = digits(j + 1)
            if j < n and text[j] in "eE":
                k = j + 1
                if k < n and text[k] in "+-":
                    k += 1
                if k < n and text[k] in _DIGITS:
                    j = digits(k)
            i = j
        else:
            i += 1
    return names


def _reference(text: str, names) -> set[str]:
    """The identifiers among *names* that ExprTk reads in *text*, and the other
    names where their whole-word pattern finds them."""
    lexed = _lexed_names(text)
    idents = {n for n in names if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", n)}
    return (idents & lexed) | _by_pattern(text, [n for n in names if n not in idents])


class _Scope:
    def __init__(self, names):
        self.param_names = tuple(names)


_ODD = ("a.b", "x-y", "é", "kα", "", " ", "a b", "2kd", "_", "__x", "x.", ".x", "k$")
_PIECES = (
    "+",
    "-",
    "*",
    "/",
    "^",
    "(",
    ")",
    ",",
    " ",
    ".",
    "<",
    ">=",
    "1e5",
    "e",
    "E-",
    "2",
    "3.5",
    "é",
    "$",
)


def _text(rng, names) -> str:
    """A text that writes the names alone, glued to digits, letters, dots and
    one another, and beside other characters."""
    words = [*names, *(n + s for n in names for s in ("2", "x", "_", ".y")), "time()"]
    words += [p + n for n in names for p in ("2", "x", "_", "y.")]
    return "".join(
        rng.choice(words) if rng.random() < 0.5 else rng.choice(_PIECES)
        for _ in range(rng.randint(0, 60))
    )


@pytest.mark.parametrize("seed", range(40))
def test_the_names_found_are_those_exprtk_reads(seed):
    """Random names, some with characters outside ``[A-Za-z0-9_]``, in random
    texts that glue them to numbers, exponents, letters, dots and each other:
    the one-pass lookup finds exactly the identifiers ExprTk's lexer reads, by
    a lexer written out by hand here, and the other names where their pattern
    finds them."""
    rng = random.Random(seed)
    plain = [
        rng.choice("abeEkKpx_") + "".join(rng.choices("abek_0129", k=rng.randint(0, 3)))
        for _ in range(rng.randint(1, 12))
    ]
    names = list(dict.fromkeys(plain + rng.sample(_ODD, rng.randint(0, 4))))
    scope = _Scope(names)
    for _ in range(25):
        text = _text(rng, names)
        assert sw._params_named_in(text, scope) == _reference(text, names), text


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("k", {"k"}),
        ("k2", {"k2"}),
        ("2k", {"k"}),  # ExprTk reads `2k` as 2*k
        ("1e5k", {"k"}),
        ("2.5thr", {"thr"}),
        ("1.5e-3*k2", {"k2"}),
        ("k_2+k", {"k"}),
        ("K+THR", set()),
        ("p1*p10-p100", {"p1", "p10", "p100"}),
        ("p10.5", {"p10"}),  # one dotted symbol to ExprTk, which no model names
        ("(thr)+thrx+xthr", {"thr"}),
        ("", set()),
    ],
)
def test_the_parameters_a_text_names(tmp_path, text, found):
    """On a model's own scope, the edges of a name: ExprTk reads a number
    before it as a separate token, and a letter, digit or `_` either side as
    part of a longer name."""
    scope = _scope(tmp_path)
    assert sw._params_named_in(text, scope) == found == _reference(text, scope.param_names)


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("e+E+e5+E5", {"e", "E", "e5", "E5"}),
        ("1e5", set()),
        ("1.e5", set()),
        ("1E5", set()),
        (".5e5", set()),
        ("2e-3", set()),
        ("2E+3", set()),
        ("1.e5k", {"k"}),
        ("1E-3k", {"k"}),
    ],
)
def test_an_exponent_is_part_of_its_number(text, found):
    """With parameters named `e`, `E`, `e5` and `E5`: the exponent of a number,
    in either case, signed or not, after `1.` or `.5`, is part of the number,
    as ExprTk reads it, and names no parameter."""
    names = ("e", "E", "e5", "E5", "k")
    assert sw._params_named_in(text, _Scope(names)) == found == _reference(text, names)


def test_building_the_scope_compiles_no_pattern_per_parameter(tmp_path, monkeypatch):
    """The scope of a 303-parameter model, and thresholds read against it,
    compile no pattern that holds a parameter's name: one was compiled for
    each parameter, on every model's first run."""
    path = tmp_path / "many.net"
    path.write_text(MANY)
    core = bngsim.Model.from_net(str(path))._core
    compiled: list[str] = []
    compile_one = re._compile

    def recording(pattern, *args, **kwargs):
        compiled.append(str(pattern))
        return compile_one(pattern, *args, **kwargs)

    sw._whole_word.cache_clear()
    monkeypatch.setattr(re, "_compile", recording)
    scope = sw.switch_condition_scope(core)
    assert not sw._threshold_has_no_parameter("thr*2", scope)
    assert sw._threshold_has_no_parameter("2.5", scope)
    monkeypatch.undo()
    assert not [p for p in compiled if "p150" in p or "p299" in p]
    assert sw._whole_word.cache_info().currsize == 0


DECLINED = """begin parameters
    1 k1 0.5
    2 k2 0.1
    3 thr 0.25
end parameters
begin species
    1 A() 10
end species
begin functions
    1 f() if(time()<{threshold}, k1, k2)*abs(Atot)
end functions
begin reactions
    1 1 0 f #_R1
end reactions
begin groups
    1 Atot 1
end groups
"""


@pytest.mark.previous_engine
@pytest.mark.parametrize("threshold", ["2thr", "2.5thr", "1e0thr"])
def test_a_number_written_against_a_parameter_names_it(tmp_path, threshold, caplog):
    """ExprTk reads `2thr` as `2*thr`, so the crossing at `time()<2thr` moves
    with `thr`. The whole-word patterns found no `thr` there, so the crossing
    was taken for one no parameter moves, and when `abs()` declined the
    analytic sensitivity RHS the warning called the difference-quotient
    fallback correct, where for `2*thr` it says the crossing moves."""
    path = tmp_path / "m.net"
    path.write_text(DECLINED.format(threshold=threshold))
    m = bngsim.Model.from_net(str(path))
    assert not sw._threshold_has_no_parameter(threshold, sw.switch_condition_scope(m._core))
    assert sw.model_moving_crossings(m._core) == (f"time()<{threshold}",)
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        bngsim.Simulator(m, method="ode", sensitivity_params=["thr"]).run(
            t_span=(0.0, 1.0), n_points=2
        )
    warned = " ".join(r.getMessage() for r in caplog.records)
    assert f"branches on 'time()<{threshold}', whose crossing time(s) move" in warned


def test_the_parameters_a_condition_names_are_listed_sorted(tmp_path):
    """Control: the reason given for a condition no stop or root handles names
    each parameter it reads once, sorted, and no parameter that is only part of
    a longer name."""
    scope = _scope(tmp_path)
    reason = sw._not_a_clock_threshold("A*k2>k+p10+p1x", "A*k2>k+p10+p1x", scope)
    assert "the parameters 'k', 'k2', 'p10' appear in the condition" in str(reason)


PLAIN = DECLINED.replace("*abs(Atot)", "*Atot")


@pytest.mark.previous_engine
@pytest.mark.parametrize(
    ("glued", "product"),
    [("floor(2thr)+0.5", "floor(2*thr)+0.5"), ("0thr+0.5", "0*thr+0.5")],
)
def test_a_glued_threshold_is_refused_as_its_product_is(tmp_path, glued, product):
    """A threshold that names `thr` but has no partial in it is refused for a
    sensitivity run: nothing places its crossing. Main refused `floor(2*thr)+0.5`
    and `0*thr+0.5`, but ran their glued spellings, having found no parameter
    in them and taken the crossing for one nothing moves. Both spellings now
    get the same refusal."""

    def refusal(threshold: str) -> str:
        path = tmp_path / "m.net"
        path.write_text(PLAIN.format(threshold=threshold))
        sim = bngsim.Simulator(
            bngsim.Model.from_net(str(path)), method="ode", sensitivity_params=["thr"]
        )
        with pytest.raises(bngsim.SensitivityUnsupportedError) as raised:
            sim.run(t_span=(0.0, 1.0), n_points=2)
        return str(raised.value)

    assert refusal(glued).replace(glued, product) == refusal(product)


@pytest.mark.parametrize("threshold", ["5.e-1", "5.E-1"])
def test_an_exponent_after_a_dot_names_no_parameter(tmp_path, threshold):
    """ExprTk reads `5.e-1` as the number 0.5. With parameters named `e` and
    `E`, main's whole-word patterns found one after the dot, took the crossing
    for one that parameter moves, and refused a sensitivity run that the `0.5`
    spelling runs. Now the two spellings give the same run, bit for bit."""
    net = PLAIN.replace("    3 thr 0.25\n", "    3 e 2.0\n    4 E 3.0\n")

    def run(text: str):
        path = tmp_path / "m.net"
        path.write_text(net.format(threshold=text))
        sim = bngsim.Simulator(
            bngsim.Model.from_net(str(path)), method="ode", sensitivity_params=["k1"]
        )
        return sim.run(t_span=(0.0, 1.0), n_points=5)

    written, number = run(threshold), run("0.5")
    assert np.array_equal(np.asarray(written.sensitivities), np.asarray(number.sensitivities))
    assert np.array_equal(np.asarray(written.species["A()"]), np.asarray(number.species["A()"]))
