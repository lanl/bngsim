"""Issue #2354: a later Model of the same model reads its analytical Jacobian
terms from a record in the codegen cache, and derives nothing.

With the codegen cache warm, a new process skipped the C compile and the source
generation but derived the analytical Jacobian again: on BIOMD0000000386 that
was 815 of the 822 ms ``Simulator()`` took, and over 150 BioModels it was 15.2
of their 16.9 s. The terms are a function of what the derivation reads, all of
it gathered at the top of ``attach_functional_jacobian``, and of the code that
does it; the record is named by a hash of exactly that.

What these tests hold to: a record hands ``set_functional_jacobian`` the terms a
derivation would have, for every shape of input the derivation reads (the
per-species and per-observable paths, a writable volume, ``rate_of__``, a
keyword name); an input that changes names another record; the C++
finite-difference self-check judges a record's terms as it judges a derivation's;
only outcomes that do not depend on the clock are kept; and a record that cannot
be read, or written, costs a derivation and nothing else.

The suite gives each test a record directory of its own (conftest), so the first
Model of a model in a test derives and the second reads.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import _codegen
from bngsim import _jacobian as J
from bngsim import cache as ch

# ── Fixtures ────────────────────────────────────────────────────────────────

# The per-observable path: a function drives reactions with a reactant, and one
# of its parameters is a Python keyword the derivation aliases on the way in.
_NET = """\
begin parameters
    1 k 0.7
    2 Km 3.0
    3 lambda 0.4
end parameters
begin species
    1 A() 2.0
    2 B() 1.5
    3 C() 0.5
end species
begin functions
    1 fA() k*A_tot*B_tot*exp(-C_tot)/(Km+A_tot)
    2 fB() lambda*C_tot/(1+B_tot^2)
end functions
begin reactions
    1 1 3 fA #A_to_C
    2 2 3 fA #B_to_C
    3 3 1 fB #C_to_A
end reactions
begin groups
    1 A_tot 1
    2 B_tot 2,2*3
    3 C_tot 3
end groups
"""

# The per-species path, natively (a saturable law) and through sympy.
_PER_SPECIES = """
compartment C = 2; k = 0.3; Km = 1.5; Vm = 0.8;
species A in C = 4; species B in C = 1; species D in C = 0;
J1: A -> B; Vm*A/(Km + A);
J2: B -> D; k*B*exp(-D/3)*sin(A + 1);
"""

# A species stored as an amount, in a compartment whose size is a parameter:
# the derivation carries the size as a symbol (#170) rather than folding it.
_WRITABLE_VOLUME = """
compartment C = 2.5; k = 0.3; Km = 1.5;
substanceOnly species A in C = 4; substanceOnly species B in C = 1;
J1: A -> B; k*A*B/(Km + A);
J2: B -> A; 0.1*B*exp(-A);
"""

# A law that reads another species' rate: rate_of__P joins the function map.
_RATEOF = """
compartment C0 = 1; k1 = 0.3; g = 0.7;
species P in C0 = 1; species S in C0 = 0; species W in C0 = 2;
J1: P -> ; k1*P*W; JW: W -> ; 0.05*W;
S' = g*rateOf(P)*W;
"""


def _net(tmp_path: Path, text: str = _NET) -> bngsim.Model:
    path = tmp_path / "m.net"
    path.write_text(text)
    return bngsim.Model.from_net(str(path))


FIXTURES = {
    "net per observable, keyword name": lambda tmp, **kw: _net(tmp, **kw),
    "sbml per species": lambda tmp: bngsim.Model.from_antimony_string(_PER_SPECIES),
    "sbml writable volume": lambda tmp: bngsim.Model.from_antimony_string(_WRITABLE_VOLUME),
    "sbml rateOf": lambda tmp: bngsim.Model.from_antimony_string(_RATEOF),
}


class _Watch:
    """What each attach in a test derived, and the terms it handed the C++ attach."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.derived = 0
        self.terms: list = []
        for name in ("build_per_species_terms", "build_per_observable_terms"):
            real = getattr(J, name)

            def counted(*a, _real=real, **k):
                self.derived += 1
                return _real(*a, **k)

            monkeypatch.setattr(J, name, counted)
        real_attach = J._attach_terms

        def attach(core, all_terms):
            self.terms.append(_normal(all_terms))
            return real_attach(core, all_terms)

        monkeypatch.setattr(J, "_attach_terms", attach)

    def attach(self, model: bngsim.Model) -> int:
        """Attach ``model``'s Jacobian; how many rate laws that derived."""
        before = self.derived
        model.prepare_analytical_jacobian()
        return self.derived - before


def _normal(all_terms) -> list:
    return [(int(r), bool(p), [(int(i), str(e)) for i, e in pairs]) for r, p, pairs in all_terms]


def _records(directory: Path | None = None) -> list[Path]:
    d = Path(directory or J._TERMS_CACHE_DIR)
    return sorted(d.glob("rhs_*_jac_*.json")) if d.is_dir() else []


def _jac(model: bngsim.Model) -> tuple[np.ndarray, list[str]]:
    """The model's Jacobian at its state and at another, and what built each."""
    y = np.asarray(model.get_state(), dtype=float)
    mats = [model.jacobian(y, 0.0), model.jacobian(y * 1.3 + 0.2, 0.7)]
    return np.stack([np.asarray(m) for m in mats]), [m.source for m in mats]


# ── A record hands the C++ attach what a derivation would ────────────────────


@pytest.mark.parametrize("name", list(FIXTURES))
def test_a_record_attaches_the_terms_a_derivation_does(name, tmp_path, monkeypatch):
    watch = _Watch(monkeypatch)
    cold = FIXTURES[name](tmp_path)
    assert watch.attach(cold) > 0
    assert cold._core.analytical_jacobian_complete, cold.analytical_jacobian_status
    assert len(_records()) == 1

    warm = FIXTURES[name](tmp_path)
    assert watch.attach(warm) == 0, "the second Model derived again"
    assert watch.terms[1] == watch.terms[0]
    assert warm._core.analytical_jacobian_complete
    assert warm.analytical_jacobian_decline == cold.analytical_jacobian_decline
    (a, a_from), (b, b_from) = _jac(cold), _jac(warm)
    assert b_from == a_from
    np.testing.assert_array_equal(b, a)


def test_the_writable_volume_fixture_carries_its_size_as_a_symbol():
    """Control: the fixture above reaches the #170 symbol path it is there for."""
    ctx = bngsim.Model.from_antimony_string(_WRITABLE_VOLUME)._core.functional_jacobian_context()
    assert any(ctx["species_volume_param"])


def test_a_run_from_a_record_is_the_run_from_a_derivation(tmp_path, monkeypatch):
    watch = _Watch(monkeypatch)

    def run():
        model = bngsim.Model.from_antimony_string(_PER_SPECIES)
        sim = bngsim.Simulator(model, method="ode", codegen=False)
        return np.asarray(sim.run(t_span=(0.0, 5.0), n_points=11, rtol=1e-9, atol=1e-12).species)

    cold = run()
    assert watch.derived > 0
    n = watch.derived
    warm = run()
    assert watch.derived == n
    np.testing.assert_array_equal(warm, cold)


# ── Every input names its own record ────────────────────────────────────────


def _material(**change):
    base = dict(
        rxns=[
            {"rxn_idx": 0, "rate_expr": "f1", "apply_species_factor": True, "reactant_idx0": [0]},
            {"rxn_idx": 1, "rate_expr": "f2", "apply_species_factor": False, "reactant_idx0": []},
        ],
        func_map={"f1": "k*A_tot", "f2": "lambda*B_tot"},
        observables=[("A_tot", [(0, 1.0)]), ("B_tot", [(1, 1.0), (2, 2.0)])],
        species_meta={0: (False, 1.0), 1: (True, 2.5), 2: (False, 1.0)},
        species_volume_sym={1: "C"},
        constants={"k", "lambda"},
        budget=20.0,
    )
    base.update(change)
    return J._terms_record_material(**base)


def _changed(key, value):
    """The base inputs with one changed."""
    return _material(**{key: value})


@pytest.mark.parametrize(
    "key,value",
    [
        (
            "rxns",
            [
                {
                    "rxn_idx": 2,
                    "rate_expr": "f1",
                    "apply_species_factor": True,
                    "reactant_idx0": [0],
                },
                {
                    "rxn_idx": 1,
                    "rate_expr": "f2",
                    "apply_species_factor": False,
                    "reactant_idx0": [],
                },
            ],
        ),
        (
            "rxns",
            [
                {
                    "rxn_idx": 0,
                    "rate_expr": "f2",
                    "apply_species_factor": True,
                    "reactant_idx0": [0],
                },
                {
                    "rxn_idx": 1,
                    "rate_expr": "f2",
                    "apply_species_factor": False,
                    "reactant_idx0": [],
                },
            ],
        ),
        (
            "rxns",
            [
                {
                    "rxn_idx": 0,
                    "rate_expr": "f1",
                    "apply_species_factor": False,
                    "reactant_idx0": [0],
                },
                {
                    "rxn_idx": 1,
                    "rate_expr": "f2",
                    "apply_species_factor": False,
                    "reactant_idx0": [],
                },
            ],
        ),
        (
            "rxns",
            [
                {
                    "rxn_idx": 0,
                    "rate_expr": "f1",
                    "apply_species_factor": True,
                    "reactant_idx0": [],
                },
                {
                    "rxn_idx": 1,
                    "rate_expr": "f2",
                    "apply_species_factor": False,
                    "reactant_idx0": [],
                },
            ],
        ),
        ("func_map", {"f1": "k*A_tot*A_tot", "f2": "lambda*B_tot"}),
        ("func_map", {"f1": "k*A_tot", "f2": "lambda*B_tot", "g": "1"}),
        ("observables", [("B_tot", [(1, 1.0), (2, 2.0)]), ("A_tot", [(0, 1.0)])]),
        ("observables", [("A_tot", [(0, 1.0)]), ("B_tot", [(1, 1.0), (2, 2.5)])]),
        ("observables", [("A_tot", [(0, 1.0)]), ("B_tot", [(1, 1.0), (0, 2.0)])]),
        ("species_meta", {0: (False, 1.0), 1: (False, 2.5), 2: (False, 1.0)}),
        ("species_meta", {0: (False, 1.0), 1: (True, 2.5000000000000004), 2: (False, 1.0)}),
        ("species_volume_sym", {}),
        ("species_volume_sym", {1: "D"}),
        ("constants", {"k"}),
        ("budget", None),
    ],
)
def test_each_input_the_derivation_reads_names_another_record(key, value):
    assert _changed(key, value) != _material()


def test_the_budget_names_a_record_only_by_being_finite():
    """A derivation that finished under one budget finishes the same under any,
    and none that a budget cut is kept; the written-out gate runs under any
    finite budget and under no unbounded one."""
    assert _material(budget=0.25) == _material(budget=20.0)
    assert _material(budget=None) != _material(budget=20.0)


def test_the_code_and_sympy_name_the_record(monkeypatch):
    base = _material()
    monkeypatch.setattr(_codegen, "_CODEGEN_CACHE_KEY", _codegen._CODEGEN_CACHE_KEY + "x")
    assert _material() != base
    monkeypatch.undo()
    monkeypatch.setattr(J, "_sympy_version", lambda: "0.0.0")
    assert _material() != base
    monkeypatch.undo()
    monkeypatch.setattr(J, "_TERMS_RECORD_VERSION", J._TERMS_RECORD_VERSION + 1)
    assert _material() != base
    monkeypatch.undo()
    # A cache directory can be shared by environments of two Pythons with the
    # same bngsim source, and SymPy's output is not promised across them.
    monkeypatch.setattr(J.sys, "version_info", (3, 99, 0, "final", 0))
    assert _material() != base


def test_sympy_version_is_read_without_importing_sympy():
    import importlib.metadata
    import sys

    assert J._sympy_version() == importlib.metadata.version("sympy")
    if "sympy" in sys.modules:
        assert J._sympy_version() == sys.modules["sympy"].__version__


@pytest.mark.parametrize(
    "variant",
    [
        _NET.replace("exp(-C_tot)", "exp(-2*C_tot)"),
        _NET.replace("2,2*3", "2,3*3"),
        _NET.replace("3 lambda 0.4", "3 lambda 0.5"),  # a value: the same terms
    ],
)
def test_a_record_read_for_a_changed_model_is_its_own_derivation(variant, tmp_path, monkeypatch):
    """After the base model has left its record, the variant's attach hands the
    C++ attach exactly what a derivation of the variant, with no record at all,
    does: whether it reads a record (a parameter's value is not an input) or
    derives (a law or a group weight is)."""
    watch = _Watch(monkeypatch)
    watch.attach(_net(tmp_path))
    watch.attach(_net(tmp_path, text=variant))
    monkeypatch.setenv(J._TERMS_CACHE_ENV, "0")
    watch.attach(_net(tmp_path, text=variant))
    assert watch.terms[1] == watch.terms[2]


@pytest.mark.parametrize(
    "base,variant",
    [
        (_PER_SPECIES, _PER_SPECIES.replace("C = 2;", "C = 3;")),
        (_PER_SPECIES, _PER_SPECIES.replace("sin(A + 1)", "sin(A + 2)")),
        (_WRITABLE_VOLUME, _WRITABLE_VOLUME.replace("C = 2.5;", "C = 4;")),
        (_WRITABLE_VOLUME, _WRITABLE_VOLUME.replace("substanceOnly species B", "species B")),
        (_RATEOF, _RATEOF.replace("k1*P*W", "k1*P*P*W")),
    ],
    ids=["size", "law", "writable size", "amount to concentration", "the rate read"],
)
def test_a_changed_sbml_model_attaches_its_own_derivation(base, variant, monkeypatch):
    """As above, for the SBML path's inputs: a compartment size, a law, how a
    species is stored, and the law behind a rate a function reads."""
    watch = _Watch(monkeypatch)
    watch.attach(bngsim.Model.from_antimony_string(base))
    watch.attach(bngsim.Model.from_antimony_string(variant))
    monkeypatch.setenv(J._TERMS_CACHE_ENV, "0")
    watch.attach(bngsim.Model.from_antimony_string(variant))
    assert watch.terms[1] == watch.terms[2]


# ── The self-check judges a record's terms ──────────────────────────────────


def test_the_self_check_judges_a_record(tmp_path, monkeypatch):
    """A record whose terms are wrong for the model is declined by the C++
    finite-difference self-check, as a wrong derivation is: the record is read
    as the derivation's output, not trusted past the gate."""
    watch = _Watch(monkeypatch)
    watch.attach(bngsim.Model.from_antimony_string(_PER_SPECIES))
    (path,) = _records()
    payload = json.loads(path.read_text())
    payload["exprs"] = [f"7*({e})" for e in payload["exprs"]]
    path.write_text(json.dumps(payload))

    warm = bngsim.Model.from_antimony_string(_PER_SPECIES)
    assert watch.attach(warm) == 0
    assert not warm._core.analytical_jacobian_complete
    assert warm.analytical_jacobian_decline["kind"] == "fd_mismatch", (
        warm.analytical_jacobian_decline
    )


# ── What is kept, and what is not ───────────────────────────────────────────


def _diamond(n: int) -> str:
    """The issue #1255 model: a size read through a diamond of rules, which
    writes out past the inlining limit and does not collect."""
    rules = ["r0 := piecewise(S, S > 3, 2*S)", "r1 := r0 + 1"]
    rules += [f"r{i} := sin(r{i - 1}) + cos(r{i - 2})" for i in range(2, n)]
    rules.append(f"cv := 1 + 1e-6*r{n - 1}")
    return (
        "compartment c = 1; compartment cv; k = 0.5;\n"
        "species S in c = 10; species Sn in cv = 5;\n"
        + "\n".join(rules)
        + "\ndegS: S -> ; k*S*c;\n"
    )


def test_the_written_out_decline_is_kept_and_replayed(monkeypatch, caplog):
    calls = []
    real = J._written_out_length

    def measured(*a, **k):
        calls.append(a[0])
        return real(*a, **k)

    monkeypatch.setattr(J, "_written_out_length", measured)
    text = _diamond(12)
    cold = bngsim.Model.from_antimony_string(text)
    with caplog.at_level(logging.INFO, logger=J.logger.name):
        cold.prepare_analytical_jacobian()
    assert cold.analytical_jacobian_decline["kind"] == "written_out"
    assert calls
    cold_lines = [r.getMessage() for r in caplog.records if "written out" in r.getMessage()]
    assert len(_records()) == 1

    caplog.clear()
    calls.clear()
    warm = bngsim.Model.from_antimony_string(text)
    with caplog.at_level(logging.INFO, logger=J.logger.name):
        warm.prepare_analytical_jacobian()
    assert not calls, "the replay measured the law again"
    assert warm.analytical_jacobian_decline == cold.analytical_jacobian_decline
    assert warm.analytical_jacobian_status == cold.analytical_jacobian_status
    assert [r.getMessage() for r in caplog.records if "written out" in r.getMessage()] == (
        cold_lines
    )


def test_the_written_out_record_is_not_read_under_an_unbounded_budget(monkeypatch):
    """Under an unbounded budget the gate does not run and the law is derived
    (here, cut short by a stand-in that declines): a decline recorded under a
    finite budget is another record's."""
    text = _diamond(12)
    bngsim.Model.from_antimony_string(text).prepare_analytical_jacobian()
    assert len(_records()) == 1
    monkeypatch.setenv("BNGSIM_JAC_DERIV_BUDGET_S", "inf")
    asked = []
    monkeypatch.setattr(J, "build_per_species_terms", lambda *a, **k: asked.append(a) and None)
    model = bngsim.Model.from_antimony_string(text)
    model.prepare_analytical_jacobian()
    assert asked, "the unbounded attach replayed the finite budget's decline"


def test_a_budget_cut_keeps_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(J, "_check_deadline", lambda deadline: deadline is not None)
    model = _net(tmp_path)
    model.prepare_analytical_jacobian()
    assert model.analytical_jacobian_decline["kind"] == "budget"
    assert _records() == []


def test_a_budget_cut_some_step_carried_on_from_keeps_nothing(tmp_path, monkeypatch):
    """A derivation that finished after a budget ran out somewhere inside it, and
    was caught there, made what it made on this machine under this load
    (issue #2101): it attaches, and is not kept."""
    real = J.build_per_observable_terms

    def cut_then_carry_on(*a, **k):
        J._DerivationBudgetExceeded()  # counted where it is made
        return real(*a, **k)

    monkeypatch.setattr(J, "build_per_observable_terms", cut_then_carry_on)
    model = _net(tmp_path)
    model.prepare_analytical_jacobian()
    assert model._core.analytical_jacobian_complete
    assert _records() == []


def test_a_declined_derivation_keeps_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(J, "build_per_observable_terms", lambda *a, **k: None)
    model = _net(tmp_path)
    model.prepare_analytical_jacobian()
    assert not model._core.analytical_jacobian_complete
    assert _records() == []


def test_a_record_holds_each_text_once(tmp_path, monkeypatch):
    """The texts recur across the reactions that carry one law; a record holds
    each once and the terms point at it, and reads back as they were."""
    model = _net(tmp_path)
    terms = []
    real = J._attach_terms
    monkeypatch.setattr(
        J, "_attach_terms", lambda core, t: terms.append(_normal(t)) or real(core, t)
    )
    model.prepare_analytical_jacobian()
    (path,) = _records()
    payload = json.loads(path.read_text())
    texts = [e for _r, _p, pairs in terms[0] for _i, e in pairs]
    assert len(texts) > len(set(texts)), "the fixture repeats no text"
    assert sorted(payload["exprs"]) == sorted(set(texts))
    assert _normal(J._terms_from_json(payload["terms"], payload["exprs"])) == terms[0]


def test_a_self_check_decline_keeps_its_terms(tmp_path, monkeypatch):
    """The gate judges the terms against values a later attach of the same
    model reads too, so terms it declined are kept, and declined again."""
    monkeypatch.setattr(J, "_attach_terms", lambda core, terms: False)
    _net(tmp_path).prepare_analytical_jacobian()
    assert len(_records()) == 1


# ── A record that cannot be read or written ─────────────────────────────────


def _corrupt_terms(payload):
    payload["terms"][0][2][0][0] = True


def _float_index(payload):
    payload["terms"][0][0] = 0.0


def _past_the_texts(payload):
    payload["terms"][0][2][0][1] = len(payload["exprs"])


def _negative_position(payload):
    payload["terms"][0][2][0][1] = -1


def _text_no_string(payload):
    payload["exprs"][0] = 1.5


def _spoiled(how):
    def spoil(path):
        payload = json.loads(path.read_text())
        how(payload)
        path.write_text(json.dumps(payload))

    return spoil


@pytest.mark.parametrize(
    "spoil",
    [
        lambda p: p.write_text(p.read_text()[:-20]),
        lambda p: p.write_text(""),
        lambda p: p.write_text(json.dumps(dict(json.loads(p.read_text()), digest="0" * 64))),
        lambda p: p.write_text(json.dumps(dict(json.loads(p.read_text()), version=0))),
        lambda p: p.write_text(json.dumps(dict(json.loads(p.read_text()), terms={"a": 1}))),
        lambda p: p.write_text(json.dumps([1, 2])),
        _spoiled(_corrupt_terms),
        _spoiled(_float_index),
        _spoiled(_past_the_texts),
        _spoiled(_negative_position),
        _spoiled(_text_no_string),
        _spoiled(lambda d: d.pop("exprs")),
        lambda p: p.write_text(
            json.dumps(dict(json.loads(p.read_text()), terms=None, written_out=["x", True]))
        ),
    ],
    ids=[
        "truncated",
        "empty",
        "another digest",
        "another version",
        "terms a dict",
        "a list",
        "a bool index",
        "a float reaction",
        "a position past the texts",
        "a negative position",
        "a text no string",
        "no texts",
        "a bool length",
    ],
)
def test_a_record_that_cannot_be_read_is_derived_again(spoil, tmp_path, monkeypatch):
    watch = _Watch(monkeypatch)
    cold = _net(tmp_path)
    watch.attach(cold)
    (path,) = _records()
    spoil(path)
    warm = _net(tmp_path)
    assert watch.attach(warm) > 0
    assert watch.terms[1] == watch.terms[0]
    assert warm._core.analytical_jacobian_complete
    # and the derivation put a good record back
    assert watch.attach(_net(tmp_path)) == 0


def test_the_switch_turns_records_off(tmp_path, monkeypatch):
    monkeypatch.setenv(J._TERMS_CACHE_ENV, "0")
    watch = _Watch(monkeypatch)
    watch.attach(_net(tmp_path))
    assert _records() == []
    assert watch.attach(_net(tmp_path)) > 0


def test_a_record_that_cannot_be_written_costs_nothing_else(tmp_path, monkeypatch):
    blocker = tmp_path / "a file"
    blocker.write_text("")
    monkeypatch.setattr(J, "_TERMS_CACHE_DIR", blocker / "records")
    model = _net(tmp_path)
    model.prepare_analytical_jacobian()
    assert model._core.analytical_jacobian_complete
    assert not list(tmp_path.glob("**/*.json"))


# ── Where records go, and what bngsim-cache makes of them ───────────────────


def test_a_record_goes_in_the_codegen_cache_under_its_key(tmp_path, monkeypatch):
    cache = tmp_path / "codegen"
    monkeypatch.setattr(J, "_TERMS_CACHE_DIR", None)
    monkeypatch.setattr(_codegen, "CACHE_DIR", cache)
    _net(tmp_path).prepare_analytical_jacobian()
    (path,) = _records(cache)
    assert ch.classify(path) == ch.KIND_JAC_TERMS
    assert ch.artifact_key(path) == _codegen._CODEGEN_CACHE_KEY
    info = ch.codegen_cache_info(cache)
    assert [e.path for e in info.live] == [path]
    assert not list(cache.glob("*.json.*")) and len(list(cache.iterdir())) == 1


def test_an_orphaned_record_is_pruned(tmp_path, monkeypatch):
    """``prune --orphaned`` selects a record under another key and leaves one
    under this install's. What is selected is judged, not what the age floor
    then lets go: Spotlight reads new files on macOS, which moves their access
    time, and a sweep holds what was used within its floor."""
    cache = tmp_path / "codegen"
    monkeypatch.setattr(J, "_TERMS_CACHE_DIR", None)
    monkeypatch.setattr(_codegen, "CACHE_DIR", cache)
    _net(tmp_path).prepare_analytical_jacobian()
    (live,) = _records(cache)
    stale = live.with_name(live.name.replace(_codegen._CODEGEN_CACHE_KEY, "1+0123456789abcdef+x"))
    stale.write_bytes(live.read_bytes())
    sweep = ch.prune_codegen_cache(cache, orphaned=True, min_age=0, dry_run=True)
    assert sorted(e.path for e in sweep.removed + sweep.held) == [stale], sweep


def test_a_read_marks_the_record_used(tmp_path, monkeypatch):
    """``prune`` evicts the least recently used first, by ``max(atime, mtime)``."""
    _net(tmp_path).prepare_analytical_jacobian()
    (path,) = _records()
    os.utime(path, (1_000_000, 1_000_000))
    _net(tmp_path).prepare_analytical_jacobian()
    st = path.stat()
    assert st.st_mtime == 1_000_000
    assert st.st_atime > 1_000_000_000
