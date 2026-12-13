"""Tests for bngsim.convert.validate_conversion — the L0–L4 conversion-
validation framework (GH #217, converter epic #211).

Covers the five escalating gates (L0 syntactic validity, L1 structural
equivalence, L2 round-trip identity, L3 numerical equivalence, L4 best-effort
symbolic equivalence) over the tracked clean ``.net`` corpus in **both**
directions, the artifact surface (``ConversionValidationReport`` / ``to_dict`` /
``summary`` / ``ok``), the level-subset selection, direction inference, the
non-gating nature of L4, the strict-refusal verdict path, the lossy conversion
that only L2/L3 (not L0/L1) catch, and the CLI entry point.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim.convert import (
    ConversionValidationReport,
    LevelResult,
    validate_conversion,
    write_sbml,
)
from bngsim.convert._validate import _scale_aware_verdict

pytestmark = pytest.mark.skipif(
    not bngsim.HAS_LIBSBML, reason="conversion validation requires libsbml"
)

_BNGSIM = Path(__file__).resolve().parents[2]
_DATA = _BNGSIM / "tests" / "data"
_SMITH = _BNGSIM / "benchmarks" / "models" / "sbml" / "Smith2013_BIOMD0000000474_petab.xml"
# Mitra2019 JNK fit-iteration nets (66 species / 330 reactions, every reaction a
# functional rate law over ~30-species observable sums) — the GH #40 hang repro.
_JNK_NET_DIR = _BNGSIM / "benchmarks" / "suites" / "ode_fullnet" / "nets"
_JNK_NETS = sorted(_JNK_NET_DIR.glob("*24-jnk*.net"))

# Tracked, network-clean .net models that convert faithfully (unit volume).
_CLEAN_NETS = [
    "simple_decay.net",
    "case_sensitivity.net",
    "derived_rate_const.net",
    "derived_quotient.net",
    "two_species_reversible.net",
    "t_as_observable.net",
    "fixed_species.net",
    "preequil_prod_deg.net",
    "time_dependent_func.net",
    "mm_tqssa.net",
    "obs_zero_arg_call.net",
]

_GATES = ("L0", "L1", "L2", "L3")


@pytest.fixture
def data_dir() -> Path:
    assert _DATA.is_dir(), f"Test data directory not found: {_DATA}"
    return _DATA


def _require(name: str, data_dir: Path) -> Path:
    src = data_dir / name
    if not src.is_file():
        pytest.skip(f"tracked .net not present: {src}")
    return src


# ─── net→SBML direction: all hard gates pass over the clean corpus ──────────


@pytest.mark.parametrize("name", _CLEAN_NETS)
def test_net2sbml_gates_pass(name: str, data_dir: Path) -> None:
    src = _require(name, data_dir)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", bngsim.ConversionWarning)
        report = validate_conversion(src)

    assert isinstance(report, ConversionValidationReport)
    assert report.direction == "net2sbml"
    assert report.ok, report.summary()
    for lv in _GATES:
        level = report.level(lv)
        assert level is not None and level.status == "pass", report.summary()


# ─── SBML→.net direction over the same models (round-trip via clean SBML) ───


@pytest.mark.parametrize("name", _CLEAN_NETS)
def test_sbml2net_gates_pass(name: str, data_dir: Path, tmp_path: Path) -> None:
    src = _require(name, data_dir)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", bngsim.ConversionWarning)
        # Produce a clean SBML source from the .net, then grade the reverse.
        model = bngsim.Model.from_net(src)
        sbml = tmp_path / (src.stem + ".xml")
        write_sbml(model, sbml, strict=True)
        report = validate_conversion(sbml)

    assert report.direction == "sbml2net"
    assert report.ok, report.summary()
    for lv in _GATES:
        assert report.level(lv).status == "pass", report.summary()


# ─── L4 best-effort symbolic equivalence ────────────────────────────────────


def test_l4_reports_algebraic_equality(data_dir: Path) -> None:
    src = _require("two_species_reversible.net", data_dir)
    report = validate_conversion(src, levels=("L4",))
    l4 = report.level("L4")
    assert l4 is not None
    assert l4.gating is False  # never blocks a conversion
    assert l4.status == "equal", l4.detail


def test_l4_punts_inconclusive_on_mm(data_dir: Path) -> None:
    # The .net MM (tQSSA) closed form is re-emitted by SBML in a non-smooth
    # (Max-clamped) algebraic form; symbolic equality cannot crack it, so L4 is
    # allowed to punt to *inconclusive* — and it must not block the conversion.
    src = _require("mm_tqssa.net", data_dir)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", bngsim.ConversionWarning)
        report = validate_conversion(src)
    assert report.level("L4").status == "inconclusive"
    assert report.ok  # gates still pass; L4 is non-gating


def test_l4_does_not_affect_overall_ok(data_dir: Path) -> None:
    src = _require("mm_tqssa.net", data_dir)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", bngsim.ConversionWarning)
        report = validate_conversion(src)
    # Overall ok is the conjunction of the gating levels only.
    assert report.ok == all(lv.ok for lv in report.levels if lv.gating)


# ─── L4 floating-point round-off tolerance ──────────────────────────────────


def test_l4_max_numeric_coeff() -> None:
    import sympy as sp
    from bngsim.convert._validate import _max_numeric_coeff

    s0, s1 = sp.symbols("_s0 _s1")
    assert _max_numeric_coeff(sp.sympify("1.78e-15*_s0*_s1 + 6.9e-18")) == pytest.approx(1.78e-15)
    assert _max_numeric_coeff(0.5 * s0 - 2 * s1) == 2.0
    assert _max_numeric_coeff(s0 - s0) == 0.0  # expands to 0


class _FakeModel:
    """A stand-in carrying just the state the symbolic verdict samples."""

    def __init__(self, state: list[float]) -> None:
        self._state = state

    def get_state(self) -> list[float]:
        return self._state


def test_l4_forgives_fp_residual_reports_equal(monkeypatch) -> None:
    """A Δ that is pure machine-precision coefficient dust (what the BNGL-float →
    MathML → back round-trip leaves) is forgiven as ``equal`` up to round-off —
    not the misleading ``not-equal`` that ignores the gate's own L2 RHS identity."""
    import sympy as sp
    from bngsim.convert import _validate

    s0, s1 = sp.symbols("_s0 _s1")
    base = {0: 2 * s0 * s1 - 3 * s0, 1: -2 * s0 * s1 + 3 * s0}
    dusted = {
        0: base[0] + sp.Float("1.78e-15") * s0 * s1,
        1: base[1] - sp.Float("4.4e-16") * s0,
    }
    rhs = iter([(base, 2), (dusted, 2)])
    monkeypatch.setattr(_validate, "_symbolic_rhs", lambda _m: next(rhs))
    status, detail = _validate._symbolic_verdict(_FakeModel([1.0, 2.0]), _FakeModel([1.0, 2.0]))
    assert status == "equal"
    assert "round-off" in detail


def test_l4_genuine_difference_still_not_equal(monkeypatch) -> None:
    """A magnitude-carrying Δ (a whole extra term) evaluates nonzero → the
    numeric adjudication confirms a real difference, reported ``not-equal``."""
    import sympy as sp
    from bngsim.convert import _validate

    s0, s1 = sp.symbols("_s0 _s1")
    a = {0: 2 * s0 * s1, 1: -2 * s0 * s1}
    b = {0: 2 * s0 * s1 + sp.Rational(1, 2) * s0, 1: -2 * s0 * s1}
    rhs = iter([(a, 2), (b, 2)])
    monkeypatch.setattr(_validate, "_symbolic_rhs", lambda _m: next(rhs))
    status, detail = _validate._symbolic_verdict(_FakeModel([1.0, 2.0]), _FakeModel([1.0, 2.0]))
    assert status == "not-equal"
    assert "numerically confirmed" in detail


def test_l4_cancellation_residual_is_inconclusive_not_not_equal(monkeypatch) -> None:
    """A residual with huge coefficients that *cancel numerically* (the
    catastrophic-cancellation case the per-coefficient screen mis-reads, like the
    bng_parity ``rab_rab7_ox`` 5.79e77 residual that L2 confirms is ~1e-16) must
    not be ``not-equal``: the screen fails but numeric adjudication shows ~0 →
    honest ``inconclusive``, never a false alarm."""
    import sympy as sp
    from bngsim.convert import _validate

    s0, s1 = sp.symbols("_s0 _s1")
    big = sp.Float("5.79e77")
    # Symbolically distinct (big*s0 vs big*s1) so simplify won't reduce it, but
    # equal wherever s0 == s1 — which is the sampled state below.
    a = {0: big * s0}
    b = {0: big * s1}
    rhs = iter([(a, 2), (b, 2)])
    monkeypatch.setattr(_validate, "_symbolic_rhs", lambda _m: next(rhs))
    status, detail = _validate._symbolic_verdict(_FakeModel([1.0, 1.0]), _FakeModel([1.0, 1.0]))
    assert status == "inconclusive", detail
    assert "could not be symbolically reduced" in detail


# ─── L4 bounded-time guard: functional rate laws over observables (GH #40) ──


def test_l4_verdict_never_calls_simplify(monkeypatch) -> None:
    """GH #40: L4 must adjudicate a functional rate law over a large observable
    sum *without* ``sympy.simplify`` — combining a division by a many-term species
    sum over hundreds of reactions does not terminate in bounded time. The verdict
    comes from the expand-based coefficient screen plus a numeric probe; a
    round-off-only Δ is still ``equal``. Guard the contract directly: any call to
    ``sympy.simplify`` is the regression, so make it a hard failure."""
    import sympy as sp
    from bngsim.convert import _validate

    n = 24
    s = [sp.Symbol(f"_s{i}") for i in range(n)]
    obs = sum(s[1:], sp.Integer(0))  # a large observable sum (the pathological denom)

    def _rhs(dust: float) -> dict:
        acc = sp.Integer(0)
        for j in range(12):  # many rational fluxes accumulating into one species
            num = sp.Float(0.5 + 0.01 * j) * s[j % n] * s[(j + 3) % n]
            acc += num / (sp.Float(10.0 + j) + obs)
        return {0: acc + sp.Float(dust) * s[0] * s[1]}

    a, b = _rhs(0.0), _rhs(1.3e-15)  # identical up to machine-precision coefficient dust
    rhs_iter = iter([(a, n), (b, n)])
    monkeypatch.setattr(_validate, "_symbolic_rhs", lambda _m: next(rhs_iter))

    def _boom(*_a, **_k):
        raise AssertionError("L4 must not call sympy.simplify (GH #40)")

    monkeypatch.setattr(sp, "simplify", _boom)
    status, detail = _validate._symbolic_verdict(_FakeModel([1.0] * n), _FakeModel([1.0] * n))
    assert status == "equal", detail
    assert "round-off" in detail


def _run_bounded(fn, *, timeout: float):
    """Run ``fn`` on a daemon thread, failing fast if it outlives ``timeout``.

    A regression to the unbounded ``sympy.simplify`` would hang for many minutes;
    this surfaces it as a prompt test failure instead of stalling the suite (the
    abandoned daemon thread does not block interpreter exit)."""
    import threading

    box: dict = {}

    def _target() -> None:
        try:
            box["result"] = fn()
        except BaseException as exc:  # noqa: BLE001 — re-raised on the main thread
            box["error"] = exc

    th = threading.Thread(target=_target, daemon=True)
    th.start()
    th.join(timeout)
    if th.is_alive():
        pytest.fail(f"did not complete within {timeout}s (GH #40: L4 unbounded again?)")
    if "error" in box:
        raise box["error"]
    return box["result"]


@pytest.mark.skipif(not _JNK_NETS, reason="Mitra2019 JNK benchmark nets not present")
def test_full_gate_terminates_on_jnk_functional_rate_laws() -> None:
    """GH #40: ``net_to_omex(gate="full")`` on a Mitra2019 JNK fit-iteration net
    hung for >1200s — every one of its 330 reactions carries a functional rate law
    over ~30-species observable sums, and L4's ``sympy.simplify`` on the resulting
    rational RHS never returned. The full L0–L4 ladder must now complete in bounded
    time (seconds); L4 stays non-gating and reports a real verdict, not a hang."""
    src = _JNK_NETS[0]  # the "fast" fit_ss variant sorts first
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", bngsim.ConversionWarning)
        report = _run_bounded(lambda: validate_conversion(src), timeout=120)
    assert report.ok, report.summary()  # L0–L3 hard gates pass
    l4 = report.level("L4")
    assert l4 is not None and l4.gating is False
    assert l4.status in ("equal", "inconclusive"), l4.detail


# ─── Lossy conversion: L0/L1 pass but L2/L3 catch the semantic loss ─────────


@pytest.mark.skipif(not _SMITH.is_file(), reason="Smith2013 benchmark not present")
def test_lossy_conversion_caught_by_numeric_gates() -> None:
    # Smith2013 has amount-valued species in non-unit volumes; plain .net cannot
    # carry the volume, so a best-effort (lossy) conversion is structurally
    # valid yet numerically wrong — exactly what L2/L3 exist to catch.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", bngsim.ConversionWarning)
        report = validate_conversion(_SMITH, strict=False, levels=_GATES)
    assert report.level("L0").status == "pass"
    assert report.level("L1").status == "pass"
    assert report.level("L2").status == "fail"
    assert report.level("L3").status == "fail"
    assert not report.ok


# ─── L3 holds every moving species to its own movement (issue #873) ─────────


def _reservoir_trajectory() -> np.ndarray:
    """A clamped 6e8 reservoir beside a substrate decaying from 6e5 and its
    product: every moving species sits at or under the significance bar."""
    t = np.linspace(0.0, 3600.0, 121)
    s = 6.022e5 * np.exp(-t / 900.0)
    return np.column_stack([np.full_like(t, 6.022e8), s, 6.022e5 - s])


def test_l3_verdict_fails_a_conversion_that_froze_beside_a_reservoir() -> None:
    src = _reservoir_trajectory()
    frozen = np.tile(src[0], (src.shape[0], 1))
    assert not _scale_aware_verdict(src, frozen)["passed"]
    assert not _scale_aware_verdict(frozen, src)["passed"]  # whichever side froze
    assert _scale_aware_verdict(src, src * (1.0 + 1e-7))["passed"]


def test_l3_verdict_leaves_differences_inside_atol_to_the_solver() -> None:
    """A species at 4e-11 that the two runs place 2% apart under atol 1e-8 moves
    in the solver's noise; the movement gate leaves it alone when told the atol."""
    t = np.linspace(0.0, 100.0, 201)
    src = np.column_stack([3.1e-5 - 1e-8 * (1 - np.exp(-t / 10)), 4.3e-11 * (1 - np.exp(-t / 5))])
    tgt = src.copy()
    tgt[:, 1] *= 1.02
    assert not _scale_aware_verdict(src, tgt)["passed"]
    assert _scale_aware_verdict(src, tgt, atol=1e-8)["passed"]


def test_l3_verdict_fails_a_conversion_that_lets_the_reservoir_drift() -> None:
    src = _reservoir_trajectory()
    drift = src.copy()
    drift[:, 0] *= 1.0 - 0.009 * np.linspace(0.0, 1.0, src.shape[0])
    assert not _scale_aware_verdict(src, drift)["passed"]


# ─── L3 decides a non-finite cell before any tolerance (issue #2304) ────────
# The rule of the parity kernel's fingerprint comparison: the same blow-up on
# both sides (both NaN, or the same signed infinity) is agreement, and any other
# cell touching a non-finite value is a divergence.

_INF, _NAN = np.inf, np.nan
_TWO_SIDED = [
    (_INF, -_INF),
    (-_INF, _INF),
    (_NAN, _INF),
    (_INF, _NAN),
    (_NAN, -_INF),
    (-_INF, _NAN),
]


def _pool_and_riser(pool: float) -> np.ndarray:
    """A pool at ``pool`` beside a species rising to 99.3 over 11 points. Beside
    1e6 the species is under the significance floor (99.3 < 1e-3 x 1e6)."""
    t = np.linspace(0.0, 1.0, 11)[:, None]
    return np.hstack([np.full_like(t, pool), 1e2 * (1.0 - np.exp(-5.0 * t))])


@pytest.mark.parametrize("va, vb", _TWO_SIDED)
def test_l3_verdict_fails_two_different_nonfinite_values_below_the_dynamic_range(va, vb) -> None:
    """One cell of a sub-significant column, non-finite on both sides but
    differently: a fail of exactly that cell (every other cell is identical).
    Before #2304 only a cell finite on one side was held, and this one was
    forgiven as below the dynamic range."""
    a, b = _pool_and_riser(1e6), _pool_and_riser(1e6)
    a[-1, 1], b[-1, 1] = va, vb
    v = _scale_aware_verdict(a, b)
    assert not v["passed"]
    assert v["n_fail"] == 1 and v["max_abs"] == np.inf


@pytest.mark.parametrize("va, vb", [(_INF, -_INF), (_NAN, _INF)])
def test_l3_verdict_fails_a_column_of_different_nonfinite_values_throughout(va, vb) -> None:
    """A column non-finite on both sides at every point, differently: its peak
    over finite cells is 0, and each of its 11 cells fails on the non-finite rule
    alone. Before #2304 the verdict passed."""
    a, b = _pool_and_riser(1e3), _pool_and_riser(1e3)
    a[:, 1], b[:, 1] = va, vb
    v = _scale_aware_verdict(a, b)
    assert not v["passed"]
    assert v["n_fail"] == 11


@pytest.mark.parametrize("same", [_INF, -_INF])
def test_l3_verdict_reads_the_same_infinity_on_both_sides_as_both_nan(same) -> None:
    """Metamorphic: a cell the two runs report as the same blow-up carries no
    difference, so NaN/NaN swapped for the same signed infinity changes no key of
    the verdict, and with every other cell identical it passes with no failing
    cell. The column is significant (99.3 beside 1e3). Before #2304 inf against
    inf had a difference of NaN, read as inf, and failed.

    Nor does such a cell hide a divergence beside it: a species held at 20 that
    the other side has at 24 in every row, beside a pool at 1e3, is 1/6 of its
    peak apart (past the 0.05 ceiling) in a significant column, so its 10 finite
    cells fail with the 11th NaN/NaN or the same infinity alike."""
    a, b = _pool_and_riser(1e3), _pool_and_riser(1e3)
    a[-1, 1] = b[-1, 1] = np.nan
    v_nan = _scale_aware_verdict(a, b)
    assert v_nan["passed"] and v_nan["n_fail"] == 0
    a[-1, 1] = b[-1, 1] = same
    assert _scale_aware_verdict(a, b) == v_nan

    a = np.column_stack([np.full(11, 1e3), np.full(11, 20.0)])
    b = np.column_stack([np.full(11, 1e3), np.full(11, 24.0)])
    a[7, 1] = b[7, 1] = np.nan
    v_nan = _scale_aware_verdict(a, b)
    assert not v_nan["passed"] and v_nan["n_fail"] == 10
    a[7, 1] = b[7, 1] = same
    assert _scale_aware_verdict(a, b) == v_nan


@pytest.mark.skipif(not _SMITH.is_file(), reason="Smith2013 benchmark not present")
def test_strict_refusal_returns_failed_report_not_exception() -> None:
    # Under strict mode the converter refuses an unfaithful conversion; the
    # validator must surface that as a failed verdict, never crash.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", bngsim.ConversionWarning)
        report = validate_conversion(_SMITH, strict=True, levels=_GATES)
    assert not report.ok
    assert report.target_path is None
    for lv in _GATES:
        assert report.level(lv).status == "fail"
        assert "refused under strict mode" in report.level(lv).detail


# ─── Report artifact surface ────────────────────────────────────────────────


def test_to_dict_is_json_serializable(data_dir: Path) -> None:
    import json

    src = _require("simple_decay.net", data_dir)
    report = validate_conversion(src)
    blob = json.dumps(report.to_dict())  # must not raise
    parsed = json.loads(blob)
    assert parsed["direction"] == "net2sbml"
    assert parsed["ok"] is True
    assert {lv["level"] for lv in parsed["levels"]} == {"L0", "L1", "L2", "L3", "L4"}


def test_summary_lists_every_level(data_dir: Path) -> None:
    src = _require("simple_decay.net", data_dir)
    report = validate_conversion(src)
    text = report.summary()
    for lv in ("L0", "L1", "L2", "L3", "L4"):
        assert lv in text
    assert "PASS" in text


# ─── Level selection and direction inference ────────────────────────────────


def test_level_subset_runs_only_requested(data_dir: Path) -> None:
    src = _require("simple_decay.net", data_dir)
    report = validate_conversion(src, levels=("L0", "L3"))
    assert {lv.level for lv in report.levels} == {"L0", "L3"}


def test_unknown_level_rejected(data_dir: Path) -> None:
    src = _require("simple_decay.net", data_dir)
    with pytest.raises(ValueError, match="unknown level"):
        validate_conversion(src, levels=("L9",))


def test_direction_inference_and_override(data_dir: Path, tmp_path: Path) -> None:
    src = _require("simple_decay.net", data_dir)
    assert validate_conversion(src).direction == "net2sbml"
    # Explicit direction is honored.
    assert validate_conversion(src, direction="net2sbml").direction == "net2sbml"


def test_unknown_suffix_raises(tmp_path: Path) -> None:
    bogus = tmp_path / "model.bogus"
    bogus.write_text("nonsense")
    with pytest.raises(ValueError, match="cannot infer conversion direction"):
        validate_conversion(bogus)


def test_missing_source_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        validate_conversion(tmp_path / "does_not_exist.net")


# ─── LevelResult semantics ──────────────────────────────────────────────────


def test_levelresult_ok_semantics() -> None:
    # A failing gate is not ok; a failing non-gating level is still ok.
    assert LevelResult("L1", "x", True, "pass", "").ok
    assert not LevelResult("L1", "x", True, "fail", "").ok
    assert LevelResult("L4", "x", False, "not-equal", "").ok
    assert LevelResult("L4", "x", False, "inconclusive", "").ok


# ─── CLI ────────────────────────────────────────────────────────────────────


def test_cli_pass_exit_zero(data_dir: Path, capsys: pytest.CaptureFixture) -> None:
    from bngsim.convert._cli import validate_main

    src = _require("two_species_reversible.net", data_dir)
    rc = validate_main([str(src)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "PASS" in out


def test_cli_json_output(data_dir: Path, capsys: pytest.CaptureFixture) -> None:
    import json

    from bngsim.convert._cli import validate_main

    src = _require("simple_decay.net", data_dir)
    rc = validate_main([str(src), "--json", "--levels", "L0,L1"])
    out = capsys.readouterr().out
    assert rc == 0
    blob = json.loads(out)
    assert {lv["level"] for lv in blob["levels"]} == {"L0", "L1"}


def test_cli_missing_file_exit_two(capsys: pytest.CaptureFixture) -> None:
    from bngsim.convert._cli import validate_main

    rc = validate_main(["/no/such/model.net"])
    assert rc == 2
    assert "no such file" in capsys.readouterr().err


# Issue #2304, from the pre-merge review: validate_conversion end to end on a
# conversion whose source and reload blow up alike.
_MATHML_2304 = 'xmlns="http://www.w3.org/1998/Math/MathML"'
_TIME_2304 = (
    '<csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time">t</csymbol>'
)
_STEP_2304 = f"<apply><floor/><apply><divide/>{_TIME_2304}<cn>5</cn></apply></apply>"
_SBML_2304 = f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
 <model id="late_start">
  <listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>
  <listOfSpecies>
   <species id="X" compartment="c" initialAmount="5" hasOnlySubstanceUnits="true"
            boundaryCondition="false" constant="false"/>
   <species id="P" compartment="c" initialAmount="0" hasOnlySubstanceUnits="true"
            boundaryCondition="false" constant="false"/>
   <species id="Inv" compartment="c" initialAmount="0" hasOnlySubstanceUnits="true"
            boundaryCondition="false" constant="false"/>
   <species id="Lg" compartment="c" initialAmount="0" hasOnlySubstanceUnits="true"
            boundaryCondition="false" constant="false"/>
  </listOfSpecies>
  <listOfParameters><parameter id="k" value="0.3" constant="true"/></listOfParameters>
  <listOfRules>
   <assignmentRule variable="Inv"><math {_MATHML_2304}>
    <apply><divide/><cn>1</cn>{_STEP_2304}</apply>
   </math></assignmentRule>
   <assignmentRule variable="Lg"><math {_MATHML_2304}>
    <apply><ln/>{_STEP_2304}</apply>
   </math></assignmentRule>
  </listOfRules>
  <listOfReactions>
   <reaction id="deg" reversible="false" fast="false">
    <listOfReactants>
     <speciesReference species="X" stoichiometry="1" constant="true"/>
    </listOfReactants>
    <listOfProducts>
     <speciesReference species="P" stoichiometry="1" constant="true"/>
    </listOfProducts>
    <kineticLaw><math {_MATHML_2304}>
     <apply><times/><ci>k</ci><ci>X</ci></apply>
    </math></kineticLaw>
   </reaction>
  </listOfReactions>
 </model>
</sbml>
"""


def test_a_lossless_conversion_passes_l3_where_source_and_reload_blow_up_alike(tmp_path) -> None:
    """``validate_conversion`` end to end, SBML to .net, on real trajectories.

    X decays to P; Inv = 1 / floor(t / 5) and Lg = ln(floor(t / 5)) are species
    under assignment rules. floor(t / 5) is 0 for t < 5, 1 on [5, 10) and 2 at
    t = 10, so on the grid 0, 1, ..., 10 Inv is +inf in rows 0-4, 1 in rows 5-9
    and 0.5 in row 10, and Lg is -inf, 0 and ln 2: significant columns (peak 1
    and ln 2 beside a file peak of 5) with five infinite cells each.

    Oracle, independent of the verdict: (a) those analytic values, checked on
    the source run; (b) the conversion is lossless here, which the test
    establishes itself by simulating the source and the written .net and
    comparing them cell by cell: the same NaN / +inf / -inf pattern and every
    finite cell within 1e-9 relative. A validator must then report L3 as passed.

    Before #2304 L3 failed with "10 species·time cell(s) diverge ... max rel
    |Δ| = inf": the 10 cells that are the same infinity on both sides.
    """
    src = tmp_path / "late_start.xml"
    src.write_text(_SBML_2304)
    out_dir = tmp_path / "converted"

    with np.errstate(all="ignore"):
        report = validate_conversion(src, t_span=(0.0, 10.0), n_points=11, out_dir=out_dir)
    l3 = report.level("L3")
    assert l3 is not None and l3.ran

    def run(path):
        model = bngsim.Model.load(str(path))
        result = bngsim.Simulator(model, method="ode").run(t_span=(0.0, 10.0), n_points=11)
        names = list(result.species_names)
        return np.asarray(result.species, dtype=float), names

    a, names = run(src)
    inv, lg = names.index("Inv"), names.index("Lg")
    # (a) the analytic values of the two rule species
    assert np.all(np.isposinf(a[:5, inv])) and np.all(np.isneginf(a[:5, lg]))
    np.testing.assert_allclose(a[5:10, inv], 1.0, rtol=1e-12)
    np.testing.assert_allclose(a[10, inv], 0.5, rtol=1e-12)
    np.testing.assert_allclose(a[5:10, lg], 0.0, atol=1e-12)
    np.testing.assert_allclose(a[10, lg], np.log(2.0), rtol=1e-12)
    x = names.index("X")
    np.testing.assert_allclose(a[:, x], 5.0 * np.exp(-0.3 * np.arange(11.0)), rtol=1e-5)

    # (b) the conversion is lossless, established without the verdict
    nets = sorted(out_dir.glob("*.net"))
    assert len(nets) == 1, nets
    b, names_b = run(nets[0])
    assert b.shape == a.shape and names_b == names
    for test in (np.isnan, np.isposinf, np.isneginf):
        assert np.array_equal(test(a), test(b))
    fin = np.isfinite(a)
    np.testing.assert_allclose(b[fin], a[fin], rtol=1e-9, atol=1e-12)

    assert l3.status == "pass", l3.detail
    assert l3.metrics["n_fail"] == 0 and l3.metrics["n_cells"] == 44
