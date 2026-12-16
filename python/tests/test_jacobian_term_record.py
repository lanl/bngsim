"""Issue #2354: a later Model of the same model reads its analytical Jacobian
terms from a record in the codegen cache, and derives nothing.

With the codegen cache warm, a new process skipped the C compile and the source
generation but derived the analytical Jacobian again: on BIOMD0000000386 that
was about 800 of the 1,000 ms ``Simulator()`` took. The terms are a function of
what the derivation reads, all of it gathered at the top of
``attach_functional_jacobian``, and of the code that does it; the record is
named by a hash of exactly that.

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

import collections
import hashlib
import json
import logging
import os
import subprocess
import sys
import textwrap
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

# A species stored as an amount, in a compartment an assignment rule sizes: the
# size is folded into the chain rule's coefficient, the one case it is.
_FOLDED_VOLUME = """
compartment C; C := 2.5; k = 0.3; Km = 1.5;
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


def _load(path: Path) -> tuple[dict, object]:
    """A record's header and content."""
    head, _, body = path.read_bytes().partition(b"\n")
    return json.loads(head), json.loads(body)


def _store(path: Path, content: object, **header: object) -> None:
    """Write *content* to the record at *path* as a reader would accept it: a
    header with the record's version and digest (or *header*'s) and the
    content's own checksum, so what is judged is the content."""
    old, _ = _load(path)
    body = json.dumps(content).encode()
    head = {**old, "sha256": hashlib.sha256(body).hexdigest(), **header}
    path.write_bytes(json.dumps(head).encode() + b"\n" + body)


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


def test_the_folded_volume_fixture_folds_its_size():
    """Control: the fixture above is an amount whose size is not a symbol."""
    ctx = bngsim.Model.from_antimony_string(_FOLDED_VOLUME)._core.functional_jacobian_context()
    assert not any(ctx["species_volume_param"])
    assert all(av for av, _vf in ctx["species_meta"])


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
        species_meta={0: (False, 1.0), 1: (True, 2.5), 2: (True, 1.0)},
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
        ("species_meta", {0: (False, 1.0), 1: (False, 2.5), 2: (True, 1.0)}),
        ("species_meta", {0: (True, 1.0), 1: (True, 2.5), 2: (True, 1.0)}),
        ("species_meta", {0: (False, 1.0), 1: (True, 2.5), 2: (True, 1.0000000000000002)}),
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


def test_a_folded_volume_names_a_record_only_where_the_chain_rule_reads_it():
    """The chain rule multiplies by a species' folded volume only where the
    species is an amount and its volume is not a symbol. Elsewhere the terms do
    not read it, so a scan that rebuilds a Model at each compartment size reads
    one record (a review finding: it wrote one per size)."""
    meta = {0: (False, 1.0), 1: (True, 2.5), 2: (True, 1.0)}
    base = _material(species_meta=meta)
    assert _material(species_meta={**meta, 0: (False, 7.0)}) == base, "a concentration's"
    assert _material(species_meta={**meta, 1: (True, 7.0)}) == base, "a symbol's"
    assert _material(species_meta={**meta, 2: (True, 7.0)}) != base, "a folded one's"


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
    version = collections.namedtuple("version_info", "major minor micro releaselevel serial")
    monkeypatch.setattr(J.sys, "version_info", version(3, 99, 0, "final", 0))
    assert _material() != base


def test_sympy_version_is_read_once_without_importing_sympy():
    """In a process that has not imported SymPy, its version is read from
    ``release.py``, once, and is the version SymPy reports once imported. (In
    the suite SymPy is imported long before, so this runs in a process of its
    own: a review finding.)"""
    script = textwrap.dedent(
        """
        import importlib.metadata, importlib.util, sys
        from bngsim import _jacobian as J
        before = "sympy" in sys.modules
        calls = []
        real = importlib.util.find_spec
        importlib.util.find_spec = lambda *a, **k: (calls.append(a), real(*a, **k))[1]
        first, second = J._sympy_version(), J._sympy_version()
        importlib.util.find_spec = real
        after = "sympy" in sys.modules
        import sympy
        same = first == second == sympy.__version__ == J._sympy_version()
        print(before, after, len(calls), same, first == importlib.metadata.version("sympy"))
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=300
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split() == ["False", "False", "1", "True", "True"]


def _sympy_at(monkeypatch, tmp_path, release: str | None, *, readable: bool = True) -> str:
    """What ``_read_sympy_version`` makes of a SymPy whose ``release.py`` holds
    *release* (``None``: there is none)."""
    import importlib.machinery
    import importlib.util

    pkg = tmp_path / "sympy"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    if release is not None:
        (pkg / "release.py").write_text(release)
        if not readable:
            (pkg / "release.py").chmod(0)
    spec = importlib.machinery.ModuleSpec("sympy", None, origin=str(pkg / "__init__.py"))
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: spec)
    try:
        return J._read_sympy_version()
    finally:
        if release is not None:
            (pkg / "release.py").chmod(0o644)


@pytest.mark.parametrize(
    ("release", "readable", "expected"),
    [
        ('__version__ = "1.99.0"\n', True, "1.99.0"),
        (None, True, "unknown"),
        ('__version__ = "1.99.0"\n', False, "unknown"),
        ("version = (1, 99)\n", True, "unknown"),
    ],
    ids=["control", "no release.py", "unreadable", "no version line"],
)
def test_a_sympy_version_that_cannot_be_read_is_unknown(
    monkeypatch, tmp_path, release, readable, expected
):
    """``"unknown"`` is what keeps a record off (a review finding: an unreadable
    ``release.py`` read as ``"none"``, a version like any other, would not have
    failed a test)."""
    if not readable and os.geteuid() == 0:
        pytest.skip("root reads a file of mode 000")
    assert _sympy_at(monkeypatch, tmp_path, release, readable=readable) == expected


def test_sympy_not_installed_is_none(monkeypatch):
    import importlib.util

    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None)
    assert J._read_sympy_version() == "none"


@pytest.mark.parametrize("version", [None, "", 1.14], ids=["missing", "empty", "not a string"])
def test_an_imported_sympy_without_a_version_string_is_unknown(monkeypatch, version):
    import types

    module = (
        types.SimpleNamespace() if version is None else types.SimpleNamespace(__version__=version)
    )
    monkeypatch.setitem(sys.modules, "sympy", module)
    assert J._sympy_version() == "unknown"


@pytest.mark.parametrize("same", [True, False], ids=["control", "changed"])
def test_a_record_is_not_written_under_a_sympy_that_changed_since_it_was_named(monkeypatch, same):
    """The version is read once a process until SymPy is imported, so a
    derivation that imports it, or a SymPy upgraded in a running process, can
    find another version than the record's name says. Such a record is not
    written (a review finding)."""
    monkeypatch.setattr(J, "_sympy_version", lambda: "1.13.0")
    record = J._TermsRecord(b"material of a test")
    if not same:
        monkeypatch.setattr(J, "_sympy_version", lambda: "1.14.0")
    record.write(**J._terms_to_json([(0, False, [(0, "1")])]))
    assert record.path.exists() is same


def test_an_install_without_its_sources_keeps_no_record(tmp_path, monkeypatch):
    """An install with no ``.py`` sources (a ``.pyc``-only or zipped one) has no
    source digest in its codegen key, so a record's name would not change with
    the code that derived it: a release that changed the derivation would read
    the last one's terms. Such an install keeps no records (a review finding)."""
    watch = _Watch(monkeypatch)
    monkeypatch.setattr(_codegen, "_CODEGEN_SOURCE_DIGEST", "")
    assert watch.attach(_net(tmp_path)) > 0
    assert watch.attach(_net(tmp_path)) > 0
    assert _records() == []


@pytest.mark.parametrize("version", ["unknown", "none"])
def test_a_sympy_whose_version_cannot_be_read_keeps_no_record(tmp_path, monkeypatch, version):
    """``"unknown"`` is the same string for every SymPy, so a record under it
    could hand one SymPy's text to another: none is kept (a review finding).
    ``"none"``, SymPy not installed, is a version like any other: a derivation
    there takes the native path or declines. Control for that case."""
    watch = _Watch(monkeypatch)
    monkeypatch.setattr(J, "_sympy_version", lambda: version)
    assert watch.attach(bngsim.Model.from_antimony_string(_PER_SPECIES)) > 0
    second = watch.attach(bngsim.Model.from_antimony_string(_PER_SPECIES))
    if version == "unknown":
        assert second > 0 and _records() == []
    else:
        assert second == 0 and len(_records()) == 1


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
        (_FOLDED_VOLUME, _FOLDED_VOLUME.replace("C := 2.5", "C := 4")),
    ],
    ids=[
        "size",
        "law",
        "writable size",
        "amount to concentration",
        "the rate read",
        "folded size",
    ],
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


@pytest.mark.parametrize(
    "text,size",
    [(_PER_SPECIES, "C = 2;"), (_WRITABLE_VOLUME, "C = 2.5;")],
    ids=["concentrations", "writable size"],
)
def test_a_size_scan_reads_one_record(text, size, monkeypatch):
    """Rebuilt at each compartment size, a model whose terms do not read the
    size derives once, and reads what a derivation at the last size gives."""
    watch = _Watch(monkeypatch)
    assert watch.attach(bngsim.Model.from_antimony_string(text)) > 0
    for value in ("3", "4.5", "0.25"):
        variant = text.replace(size, f"C = {value};")
        assert watch.attach(bngsim.Model.from_antimony_string(variant)) == 0
    assert len(_records()) == 1
    monkeypatch.setenv(J._TERMS_CACHE_ENV, "0")
    watch.attach(bngsim.Model.from_antimony_string(variant))
    assert watch.terms[-1] == watch.terms[-2]


# ── The self-check judges a record's terms ──────────────────────────────────


def test_the_self_check_judges_a_record(tmp_path, monkeypatch):
    """A record whose terms are wrong for the model is declined by the C++
    finite-difference self-check, as a wrong derivation is: the record is read
    as the derivation's output, not trusted past the gate."""
    watch = _Watch(monkeypatch)
    watch.attach(bngsim.Model.from_antimony_string(_PER_SPECIES))
    (path,) = _records()
    _, payload = _load(path)
    payload["exprs"] = [f"7*({e})" for e in payload["exprs"]]
    _store(path, payload)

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
    real = J._written_out_measure

    def measured(*a, **k):
        calls.append(a[0])
        return real(*a, **k)

    monkeypatch.setattr(J, "_written_out_measure", measured)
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


@pytest.mark.parametrize("failure", ["a recursion limit", "a parse that failed"])
def test_a_written_out_decline_the_measure_gave_up_on_is_not_kept(failure, monkeypatch):
    """Where the measure of a written-out law gave up rather than found it does
    not collect, the decline is made as before but not kept: a recursion limit
    depends on the call stack and the machine, and the next attach measures
    again (a review finding)."""

    def gives_up(*a, **k):
        if failure == "a recursion limit":
            raise RecursionError
        return None

    monkeypatch.setattr(J, "parse_to_sympy", gives_up)
    model = bngsim.Model.from_antimony_string(_diamond(12))
    model.prepare_analytical_jacobian()
    assert model.analytical_jacobian_decline["kind"] == "written_out"
    assert _records() == []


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
    _, payload = _load(path)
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
    """Spoil a record's content and keep its checksum right, so that the
    content is what the reader has to catch."""

    def spoil(path):
        _, payload = _load(path)
        how(payload)
        _store(path, payload)

    return spoil


def _damaged(path):
    """One character of one text changed, as a disk or a copy might: the
    content still parses, and only the checksum says it is not what was
    written."""
    head, _, body = path.read_bytes().partition(b"\n")
    at = body.index(b"*", body.index(b'"exprs"'))
    path.write_bytes(head + b"\n" + body[:at] + b"/" + body[at + 1 :])


def _raw(body: bytes):
    """Content that is not JSON a reader can take, under a right checksum."""

    def spoil(path):
        head, _ = _load(path)
        head["sha256"] = hashlib.sha256(body).hexdigest()
        path.write_bytes(json.dumps(head).encode() + b"\n" + body)

    return spoil


_DEEP = b"[" * 200_000 + b"]" * 200_000


def _with_header(**header):
    return lambda path: _store(path, _load(path)[1], **header)


@pytest.mark.parametrize(
    "spoil",
    [
        lambda p: p.write_bytes(p.read_bytes()[:-20]),
        lambda p: p.write_text(""),
        _damaged,
        lambda p: p.write_bytes(p.read_bytes().partition(b"\n")[2]),
        _with_header(digest="0" * 64),
        _with_header(version=0),
        lambda p: p.write_bytes(b"[1, 2]\n" + p.read_bytes().partition(b"\n")[2]),
        lambda p: p.write_bytes(_DEEP + b"\n" + p.read_bytes().partition(b"\n")[2]),
        _raw(_DEEP),
        _spoiled(lambda d: d.update(terms={"a": 1})),
        lambda p: _store(p, [1, 2]),
        _spoiled(_corrupt_terms),
        _spoiled(_float_index),
        _spoiled(_past_the_texts),
        _spoiled(_negative_position),
        _spoiled(_text_no_string),
        _spoiled(lambda d: d.pop("exprs")),
        _spoiled(lambda d: d.update(terms=None, written_out=["x", True])),
    ],
    ids=[
        "truncated",
        "empty",
        "a damaged digit",
        "no header",
        "another digest",
        "another version",
        "a header no dict",
        "a header nested past the recursion limit",
        "content nested past the recursion limit",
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


def _first_term(value):
    def how(payload):
        payload["terms"][0][2][0][0] = value

    return how


@pytest.mark.parametrize(
    "how",
    [
        _first_term(3),
        _first_term(100_000_000),
        _first_term(-1),
        lambda d: d["terms"][0].__setitem__(0, d["terms"][0][0] + 7),
        lambda d: d["terms"][0].__setitem__(1, True),
        lambda d: d["terms"].pop(),
        lambda d: d["terms"].append(d["terms"][0]),
        lambda d: d["terms"].reverse(),
    ],
    ids=[
        "the species count",
        "a species far past the model's",
        "a negative species",
        "another reaction",
        "the other path",
        "a reaction missing",
        "a reaction twice",
        "the reactions out of order",
    ],
)
def test_a_record_that_does_not_fit_the_model_is_derived_again(how, monkeypatch):
    """A record whose terms name a species, reaction or path the model's
    derivation would not, under a right checksum, is a miss. An index past the
    model's reached the C++ scatter and crashed the process (a review finding)."""
    watch = _Watch(monkeypatch)
    watch.attach(bngsim.Model.from_antimony_string(_PER_SPECIES))
    (path,) = _records()
    _spoiled(how)(path)
    warm = bngsim.Model.from_antimony_string(_PER_SPECIES)
    assert watch.attach(warm) > 0
    assert watch.terms[1] == watch.terms[0]
    assert warm._core.analytical_jacobian_complete
    assert watch.attach(bngsim.Model.from_antimony_string(_PER_SPECIES)) == 0


def test_a_record_naming_an_observable_the_model_lacks_is_derived_again(tmp_path, monkeypatch):
    """A per-observable term's index is bounded by the observables, not the
    species: here 4 species, 3 observables, and a term on observable 3."""
    text = _NET.replace("    3 C() 0.5\n", "    3 C() 0.5\n    4 D() 0.1\n")
    watch = _Watch(monkeypatch)
    cold = _net(tmp_path, text=text)
    watch.attach(cold)
    core = cold._core
    assert len(list(core.observable_names)) == 3 < len(list(core.species_names))
    (path,) = _records()
    _spoiled(_first_term(3))(path)
    warm = _net(tmp_path, text=text)
    assert watch.attach(warm) > 0
    assert watch.terms[1] == watch.terms[0]
    assert warm._core.analytical_jacobian_complete


def test_the_attach_declines_a_species_the_model_does_not_have():
    """``set_functional_jacobian`` declines a per-species term whose species the
    model does not have, as outside the sparsity pattern. It read past the end
    of the pattern's column array instead: on a 3-species model, index 3 was a
    segmentation fault and 100,000,000 a bus error (a review finding). In a
    subprocess, so that on a build without the check the crash fails this test
    and not the run."""
    script = textwrap.dedent(
        f"""
        import bngsim
        core = bngsim.Model.from_antimony_string({_PER_SPECIES!r})._core
        ctx = core.functional_jacobian_context()
        rxn = ctx["functional_reactions"][0]["rxn_idx"]
        n = len(ctx["species_meta"])
        for j in (n, n + 7, 100_000_000, -1, -100_000_000):
            attached = core.set_functional_jacobian([(rxn, False, [(j, "1")])])
            print(j == n, attached, core.last_functional_jacobian_decline()["kind"])
        """
    )
    out = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, J._TERMS_CACHE_ENV: "0"},
    )
    assert out.returncode == 0, (out.returncode, out.stderr[-2000:])
    lines = out.stdout.split("\n")[:5]
    assert lines[0] == "True False term_outside_pattern"
    assert lines[1:] == ["False False term_outside_pattern"] * 4


_COUNT_DERIVATIONS = """
import json, sys
import bngsim
from bngsim import _jacobian as J

derived = 0

def counting(real):
    def counted(*a, **k):
        global derived
        derived += 1
        return real(*a, **k)
    return counted

for name in ("build_per_species_terms", "build_per_observable_terms"):
    setattr(J, name, counting(getattr(J, name)))
kind, path = sys.argv[1:3]
if kind == "net":
    model = bngsim.Model.from_net(path)
else:
    model = bngsim.Model.from_antimony_string(open(path).read())
model.prepare_analytical_jacobian()
complete = bool(model._core.analytical_jacobian_complete)
print(json.dumps({"derived": derived, "complete": complete}))
"""


@pytest.mark.parametrize("kind", ["net", "sbml"])
def test_another_interpreter_reads_the_record(kind, tmp_path):
    """The record one process writes, the next reads, under another hash seed:
    what names a record does not hang on the order a set iterates in (a review
    finding: a mutant that hashed the constants in set order passed every test
    in one process)."""
    path = tmp_path / ("m.net" if kind == "net" else "m.txt")
    path.write_text(_NET if kind == "net" else _PER_SPECIES)
    env = {k: v for k, v in os.environ.items() if k != J._TERMS_CACHE_ENV}
    env["BNGSIM_CODEGEN_CACHE_DIR"] = str(tmp_path / "codegen")
    seen = []
    for seed in ("1", "2", "3"):
        out = subprocess.run(
            [sys.executable, "-c", _COUNT_DERIVATIONS, kind, str(path)],
            capture_output=True,
            text=True,
            timeout=300,
            env={**env, "PYTHONHASHSEED": seed},
        )
        assert out.returncode == 0, out.stderr[-2000:]
        seen.append(json.loads(out.stdout.strip().splitlines()[-1]))
    assert seen[0]["derived"] > 0
    assert [s["derived"] for s in seen[1:]] == [0, 0], seen
    assert all(s["complete"] for s in seen), seen
    assert len(list((tmp_path / "codegen").glob("rhs_*_jac_*.json"))) == 1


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


def _half_then_full_disk(self, data):
    with open(self, "wb") as fh:
        fh.write(data[: len(data) // 2])
    raise OSError(28, "No space left on device")


def _replace_refused(src, dst):
    raise PermissionError(13, "Permission denied")


@pytest.mark.parametrize("failure", ["disk full mid-write", "rename refused"])
def test_a_write_that_fails_leaves_the_record_it_would_replace_and_nothing_else(
    monkeypatch, failure
):
    """A record is written to a name of its own and renamed over the old one,
    so a write that fails part way leaves the old record whole, and its
    half-written file is removed (two mutants a review found no test caught)."""
    record = J._TermsRecord(b"material of a test")
    first = [(0, False, [(0, "1")])]
    record.write(**J._terms_to_json(first))
    assert record.read() == (first, None)
    if failure == "disk full mid-write":
        monkeypatch.setattr(Path, "write_bytes", _half_then_full_disk)
    else:
        monkeypatch.setattr(J.os, "replace", _replace_refused)
    record.write(**J._terms_to_json([(0, False, [(0, "2*x")])]))
    monkeypatch.undo()
    assert record.read() == (first, None)
    assert sorted(p.name for p in record.path.parent.iterdir()) == [record.path.name]


class _FoldedAt:
    """A core whose functional context reports every species' folded volume as
    *volume*, and is the core in everything else."""

    def __init__(self, core, volume: float) -> None:
        self._core, self._volume = core, volume

    def functional_jacobian_context(self):
        ctx = dict(self._core.functional_jacobian_context())
        ctx["species_meta"] = [(av, self._volume) for av, _vf in ctx["species_meta"]]
        return ctx

    def __getattr__(self, name):
        return getattr(self._core, name)


def test_a_folded_volume_alone_names_another_record(monkeypatch):
    """A compartment size changes the rate text too where the loader folds it in,
    so this changes the folded volume and nothing else (a review finding: only
    the material's unit test held it)."""
    watch = _Watch(monkeypatch)
    core = bngsim.Model.from_antimony_string(_FOLDED_VOLUME)._core
    volume = core.functional_jacobian_context()["species_meta"][0][1]
    J.attach_functional_jacobian(_FoldedAt(core, volume))
    derived = watch.derived
    assert derived > 0
    J.attach_functional_jacobian(_FoldedAt(core, volume))
    assert watch.derived == derived, "control: the same volume reads the record"
    J.attach_functional_jacobian(_FoldedAt(core, 2 * volume))
    assert watch.derived > derived


# ── Where records go, and what bngsim-cache makes of them ───────────────────


@pytest.fixture(scope="module")
def _module_records():
    return J._TERMS_CACHE_DIR


def test_monkeypatch_undo_keeps_the_tests_own_record_directory(monkeypatch):
    """The suite sets each test's directory itself, not through the test's
    monkeypatch, so a test that calls ``monkeypatch.undo()`` keeps its own
    directory rather than falling back to the session's (a review finding)."""
    own = J._TERMS_CACHE_DIR
    monkeypatch.setattr(J, "_TERMS_RECORD_VERSION", J._TERMS_RECORD_VERSION)
    monkeypatch.undo()
    assert own == J._TERMS_CACHE_DIR
    assert Path(own).name.startswith("t")


def test_a_module_fixture_keeps_its_records_out_of_the_codegen_cache(_module_records):
    """A module-scoped fixture is set up before any test's own directory exists.
    Its records go to one the session made, not the suite's codegen cache,
    which a local run keeps from one run to the next (a review finding)."""
    assert _module_records is not None
    assert Path(_module_records) != Path(_codegen.CACHE_DIR)
    assert _module_records != J._TERMS_CACHE_DIR


def test_import_bngsim_does_not_load_the_derivation():
    """``bngsim.cache``, which ``import bngsim`` loads, names records from
    ``_codegen``, not from ``_jacobian``: importing the derivation's module there
    put 1 ms on every ``import bngsim`` and 0.2 ms on the setup of a model with
    no functional rate law (a timing check of this change). Control: ``main``
    does not load it either."""
    script = "import sys, bngsim; print('bngsim._jacobian' in sys.modules)"
    out = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=300
    )
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split()[-1] == "False"
    assert (J._TERMS_RECORD_PREFIX, J._TERMS_RECORD_EXT) == (ch._JAC_TERMS_BODY, ch._JAC_TERMS_EXT)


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
    assert not list(cache.glob(f"*.{os.getpid()}_*{J._TERMS_RECORD_EXT}"))
    assert len(list(cache.iterdir())) == 1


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
