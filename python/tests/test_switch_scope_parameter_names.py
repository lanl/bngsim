"""Which parameters a condition's text names, read in one pass (issue #2354).

The switch-condition scope compiled a whole-word pattern for every parameter of
the model each time it was built, and a threshold or condition was searched
with each of them in turn. On BIOMD0000000235, at 962 parameters, that was
105 ms of the first run. A name of ``[A-Za-z0-9_]`` alone is a whole word of a
text exactly where it is one of the longest runs of those characters there, so
:func:`_params_named_in` reads the text once and looks the runs up; a name with
any other character is still searched for with its pattern.
"""

from __future__ import annotations

import random

import bngsim
import bngsim._switch_sensitivity as sw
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
def test_the_names_found_are_those_the_whole_word_pattern_finds(seed):
    """Random names, some with characters outside ``[A-Za-z0-9_]``, in random
    texts that glue them to numbers, letters, dots and each other: the one-pass
    lookup finds exactly the names a search with each name's pattern finds."""
    rng = random.Random(seed)
    plain = [
        rng.choice("abkKpx_") + "".join(rng.choices("abk_0129", k=rng.randint(0, 3)))
        for _ in range(rng.randint(1, 12))
    ]
    names = list(dict.fromkeys(plain + rng.sample(_ODD, rng.randint(0, 4))))
    scope = _Scope(names)
    for _ in range(25):
        text = _text(rng, names)
        assert sw._params_named_in(text, scope) == _by_pattern(text, names), text


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("k", {"k"}),
        ("k2", {"k2"}),
        ("2k", set()),  # ExprTk reads `2k` as 2*k, but no whole word `k` is there
        ("k_2+k", {"k"}),
        ("p1*p10-p100", {"p1", "p10", "p100"}),
        ("p10.5", {"p10"}),  # the pattern stops a word at `.`, as before
        ("(thr)+thrx+xthr", {"thr"}),
        ("", set()),
    ],
)
def test_whole_words_of_a_models_parameters(tmp_path, text, found):
    """Control: on a model's own scope, the edges a whole word has."""
    scope = _scope(tmp_path)
    assert sw._params_named_in(text, scope) == found == _by_pattern(text, scope.param_names)


def test_building_the_scope_compiles_no_pattern_per_parameter(tmp_path):
    """The scope of a 303-parameter model, and a threshold read against it,
    compile no pattern: each parameter's was compiled while the scope was
    built, on every model's first run."""
    sw._whole_word.cache_clear()
    scope = _scope(tmp_path)
    assert not sw._threshold_has_no_parameter("thr*2", scope)
    assert sw._threshold_has_no_parameter("2.5", scope)
    assert sw._whole_word.cache_info().currsize == 0


def test_the_parameters_a_condition_names_are_listed_sorted(tmp_path):
    """Control: the reason given for a condition no stop or root handles names
    each parameter it reads once, sorted, and no parameter that is only part of
    a longer name."""
    scope = _scope(tmp_path)
    reason = sw._not_a_clock_threshold("A*k2>k+p10+p1x", "A*k2>k+p10+p1x", scope)
    assert "the parameters 'k', 'k2', 'p10' appear in the condition" in str(reason)
