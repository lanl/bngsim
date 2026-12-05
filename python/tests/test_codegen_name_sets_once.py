"""The ∂f/∂p build pays for a model's name sets once, not once per expression (issue #2099).

On Froehlich_CellSystems2018 (1,396 species, 8,350 parameter names) two pieces of
fixed work were redone per expression: the word/non-word split of the
differentiation name set, once per derived expression (1,100 times), and copies of
the scope's symbol tables (9,746 names), once per rate-law text (1,578 times).
Together more than a third of ``generate_sens_from_model``. The answers do not change;
these tests pin the cost.
"""

from __future__ import annotations

import bngsim._codegen as cg
import pytest


class _Counting(dict):
    """A dict that counts the walks over its keys, which a copy into a set makes."""

    walks = 0

    def __iter__(self):
        type(self).walks += 1
        return super().__iter__()

    def keys(self):
        type(self).walks += 1
        return super().keys()

    def items(self):
        type(self).walks += 1
        return super().items()


@pytest.fixture
def counting():
    _Counting.walks = 0
    return _Counting


def _scope(c_ref, param_of_alias, **over):
    fields = {
        "func_map": {},
        "c_ref": c_ref,
        "param_of_alias": param_of_alias,
        "param_idx_by_name": {"beta": 0, "kf": 1, "kd": 2},
        "primary_param_names": {"beta", "kf"},
        "derived_exprs": {"kd": "beta*kf"},
    }
    fields.update(over)
    return cg._FunctionalDfdpScope(**fields)


def _tables(kind):
    c_ref = kind({"Itot": "obs[0]", "Atot": "obs[1]", "beta": "p[0]", "kf": "p[1]", "kd": "p[2]"})
    param_of_alias = kind({"beta": "beta", "kf": "kf", "kd": "kd"})
    return c_ref, param_of_alias


# ─── the name set's split, once per set ────────────────────────────────────


def test_the_split_runs_once_for_every_expression_over_one_name_set(monkeypatch):
    calls = []
    real = cg._split_word_names

    def counted(names):
        calls.append(len(names))
        return real(names)

    monkeypatch.setattr(cg, "_split_word_names", counted)
    cg._split_word_names_of.cache_clear()
    primary = {f"k{i}" for i in range(200)}
    derived = [f"d{i}" for i in range(50)]
    for i in range(50):
        # A new set object each time, as the callers build one per call.
        prep, reason = cg._prepare_derived_expr(f"k{i}*k{i + 1}+d{i}", set(primary), list(derived))
        assert reason is None and prep is not None
    assert calls == [250]


def test_a_new_name_set_is_split_on_its_own(monkeypatch):
    calls = []
    real = cg._split_word_names
    monkeypatch.setattr(
        cg, "_split_word_names", lambda names: calls.append(len(names)) or real(names)
    )
    cg._split_word_names_of.cache_clear()
    cg._prepare_derived_expr("a*b", {"a", "b"}, [])
    cg._prepare_derived_expr("a*b", {"a", "b", "c"}, [])
    cg._prepare_derived_expr("a*b", {"a", "b"}, [])
    assert calls == [2, 3]


def test_the_names_found_are_the_ones_named():
    # A whole-word match: k1 is not found in k10, and a name that is not a word
    # (the split's other half) is still searched for.
    cg._split_word_names_of.cache_clear()
    prep, reason = cg._prepare_derived_expr("k10*2 + k2", {"k1", "k10", "k2", "k.x"}, [])
    assert reason is None
    assert sorted(str(s) for s in prep.sym_expr.free_symbols) == ["k10", "k2"]
    assert cg._names_referenced_in_split(
        "k.x + k1", *cg._split_word_names_of(frozenset({"k1", "k.x", "k10"}))
    ) == [
        "k.x",
        "k1",
    ]


# What main gave for each law before this change (issue #2099), over the scope
# _tables(dict) builds with bends_analytic=True: the terms, or the refusal. The
# zero-base laws (0^...) reach _prepare_zero_bases with a power whose base is exactly zero, so
# its narrowed `constants` decides them; zeta, and a bare pi, are no symbol of the
# model (ExprTk's constant is _pi). A constant integer power is written as ExprTk
# multiplies it out since #1802 (bngsim_ipow), where main wrote a product.
MAIN = {
    "beta*Itot": ([(0, "obs[0]")], None),
    "kd*Itot*Atot": (
        [(2, "obs[1]*obs[0]"), (0, "(obs[1]*obs[0]) * (p[1])"), (1, "(obs[1]*obs[0]) * (p[0])")],
        None,
    ),
    "max(beta*Itot - kf, 0)": (
        [
            (
                0,
                "obs[0]*((((obs[0]*p[0] - p[1] >= 0.0)) ? (1.0) : (0.0))/2.0"
                " + (((obs[0]*p[0] - p[1] > 0.0)) ? (1.0) : (0.0))/2.0)",
            ),
            (
                1,
                "-(((obs[0]*p[0] - p[1] >= 0.0)) ? (1.0) : (0.0))/2.0"
                " - (((obs[0]*p[0] - p[1] > 0.0)) ? (1.0) : (0.0))/2.0",
            ),
        ],
        None,
    ),
    "beta^kf*Itot": (
        [
            (0, "obs[0]*p[1]*1.0*pow(p[0], p[1] - 1.0)"),
            (
                1,
                "obs[0]*((((p[0] == 0.0) && (p[1] > 0.0))) ? (0.0) : (pow(p[0], p[1])*log(p[0])))",
            ),
        ],
        None,
    ),
    "max(Itot, beta)^2": (
        [
            (
                0,
                "2.0*((((obs[0] - p[0] <= 0.0)) ? (1.0) : (0.0))/2.0"
                " + (((obs[0] - p[0] < 0.0)) ? (1.0) : (0.0))/2.0)*fmax(obs[0], p[0])",
            )
        ],
        None,
    ),
    "Itot*_pi": ([], None),
    "Itot*pi": (None, "references unrecognized symbol(s): pi"),
    "zeta*Itot": (None, "references unrecognized symbol(s): zeta"),
    "0^kf*Itot": ([], None),
    "0^(kf*Itot)*Itot": (
        None,
        "the derivative w.r.t. kf carries a symbolic zoo / oo / nan (an unresolved singularity)",
    ),
    "0^(kf*kd)*Itot": ([], None),
    "(Itot-Itot)^kf*beta": ([(0, "pow(0.0, p[1])")], None),
    "max(beta, kd)/Itot": (
        None,
        "uses unsupported construct: Max(beta, kd) under a call, division or power",
    ),
    "max(Itot, beta)/kf": (
        [
            (
                0,
                "((((obs[0] - p[0] <= 0.0)) ? (1.0) : (0.0))/2.0 + (((obs[0] - p[0] < 0.0)) ?"
                " (1.0) : (0.0))/2.0)/p[1]",
            ),
            (1, "-fmax(obs[0], p[0])/bngsim_ipow(p[1], 2)"),
        ],
        None,
    ),
    "0^(kf*_pi)*Itot": ([], None),
}


# ─── a rate law reads the scope's tables, it does not copy them ─────────────


@pytest.mark.parametrize(
    "law",
    [law for law, (_terms, reason) in MAIN.items() if reason is None],
)
def test_a_rate_law_walks_no_table_of_the_scope(law, counting):
    c_ref, param_of_alias = _tables(counting)
    counting.walks = 0
    terms, reason = cg._functional_rate_law_partials(
        law, _scope(c_ref, param_of_alias, bends_analytic=True)
    )
    assert reason is None, reason
    assert counting.walks == 0


@pytest.mark.parametrize("law", sorted(MAIN))
def test_the_answer_is_main_s(law):
    assert (
        cg._functional_rate_law_partials(law, _scope(*_tables(dict), bends_analytic=True))
        == MAIN[law]
    )


# The same over a scope whose observable Itot carries a compartment-size column
# (obs_volume_weights): the bend's twin is made for Itot too, which a bend over
# Itot alone shows (abs(Itot)*kf: with beta inside, beta's twin would cover it).
WEIGHTS = {"Itot": {0: "1.0/p[3]"}}
MAIN_WITH_WEIGHTS = {
    "abs(Itot-beta)*kf": (
        [
            (0, "-p[1]*((double)((0.0 < (obs[0] - p[0])) - ((obs[0] - p[0]) < 0.0)))"),
            (1, "bngsim_abs(obs[0] - p[0])"),
            (
                0,
                "(p[1]*((double)((0.0 < (obs[0] - p[0])) - ((obs[0] - p[0]) < 0.0)))) *"
                " (1.0/p[3])",
            ),
        ],
        None,
    ),
    "max(Itot, 0)^2*kf": (
        [
            (1, "bngsim_ipow(fmax(0.0, obs[0]), 2)"),
            (
                0,
                "(2.0*p[1]*((((obs[0] >= 0.0)) ? (1.0) : (0.0))/2.0 + (((obs[0] > 0.0)) ?"
                " (1.0) : (0.0))/2.0)*fmax(0.0, obs[0])) * (1.0/p[3])",
            ),
        ],
        None,
    ),
    "beta*Itot": ([(0, "obs[0]"), (0, "(p[0]) * (1.0/p[3])")], None),
    "abs(Itot)*kf": (
        [
            (1, "bngsim_abs(obs[0])"),
            (0, "(p[1]*((double)((0.0 < (obs[0])) - ((obs[0]) < 0.0)))) * (1.0/p[3])"),
        ],
        None,
    ),
}


@pytest.mark.parametrize("law", sorted(MAIN_WITH_WEIGHTS))
def test_the_answer_with_a_volume_column_is_main_s(law, counting):
    # And the volume weights are read in place too, as c_ref and param_of_alias are.
    scope = _scope(*_tables(dict), bends_analytic=True, obs_volume_weights=counting(WEIGHTS))
    counting.walks = 0
    assert cg._functional_rate_law_partials(law, scope) == MAIN_WITH_WEIGHTS[law]
    assert counting.walks == 0


def test_an_unknown_symbol_is_still_named():
    terms, reason = cg._functional_rate_law_partials("zeta*Itot", _scope(*_tables(dict)))
    assert terms is None and reason == "references unrecognized symbol(s): zeta"
