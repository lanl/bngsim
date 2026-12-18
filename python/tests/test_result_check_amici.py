"""``Result.check()``'s ``"sensitivity_second_engine"``: a run's forward
sensitivities against AMICI's, from the model file (issue #1923).

The oracle is a closed form: for ``A' = -kA``, ``dA/dk = -t·A0·e^{-kt}``. Most
tests here hand the check a stand-in for AMICI that returns the closed form
(:class:`_ClosedForm`), so they run wherever bngsim does, and AMICI is no
dependency of bngsim. The few marked by ``_amici`` build real AMICI models,
two small ones, cached in the suite's own directory, and skip where ``import
amici`` fails.

A wrong sensitivity is made to order three ways:

* in the run alone (a solve that is not converged), which the tolerance tier
  sees too;
* in every sensitivity solve, with the loader moving ``k`` twice as far as it
  is asked to (:func:`_loader_moves_k_twice`). The trajectory at the file's
  ``k`` is right, the forward sensitivities and every difference quotient of
  runs agree with each other, and both are twice the truth: the #144 shape, a
  defect the loader and the sensitivity code share, which only a second engine
  sees;
* in AMICI's answer, for the checks of the rule itself.
"""

from __future__ import annotations

import codecs
import copy
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from bngsim import Model, Result, Simulator, _check, _check_amici, _check_sensitivity, examples
from bngsim._exceptions import ConversionWarning

NAME = "sensitivity_second_engine"
K0, A0 = 0.5, 100.0
_ROOT = Path(__file__).resolve().parents[2]


# ─── Models ──────────────────────────────────────────────────────────────────


def _write_sbml(
    path: Path,
    *,
    species: list[tuple[str, float, bool]],
    params: dict[str, float],
    reactions: list[tuple[str, list[str], list[str], str, dict[str, float]]],
    size: float = 1.0,
    initial: dict[str, str] | None = None,
    rules: dict[str, str] | None = None,
    functions: dict[str, str] | None = None,
    events: list[tuple[str, dict[str, str]]] | None = None,
) -> Path:
    """An SBML L3V2 file: one compartment ``C``; *species* as ``(id, initial
    value, hasOnlySubstanceUnits)`` (an amount where that is true, else a
    concentration); *reactions* as ``(id, reactants, products, rate law, local
    parameters)``; formulas in libSBML's L3 syntax."""
    import libsbml

    doc = libsbml.SBMLDocument(3, 2)
    m = doc.createModel()
    m.setId("m")

    def math(formula: str):
        node = libsbml.parseL3Formula(formula)
        assert node is not None, libsbml.getLastParseL3Error()
        return node

    c = m.createCompartment()
    c.setId("C"), c.setSize(size), c.setConstant(True), c.setSpatialDimensions(3)
    for sid, value, hosu in species:
        s = m.createSpecies()
        s.setId(sid), s.setCompartment("C"), s.setHasOnlySubstanceUnits(hosu)
        s.setBoundaryCondition(False), s.setConstant(False)
        (s.setInitialAmount if hosu else s.setInitialConcentration)(value)
    for pid, value in params.items():
        p = m.createParameter()
        p.setId(pid), p.setValue(value), p.setConstant(pid not in (rules or {}))
    for fid, formula in (functions or {}).items():
        f = m.createFunctionDefinition()
        f.setId(fid), f.setMath(math(formula))
    for sym, formula in (initial or {}).items():
        ia = m.createInitialAssignment()
        ia.setSymbol(sym), ia.setMath(math(formula))
    for var, formula in (rules or {}).items():
        r = m.createAssignmentRule()
        r.setVariable(var), r.setMath(math(formula))
    for rid, reactants, products, law, local in reactions:
        r = m.createReaction()
        r.setId(rid), r.setReversible(False)
        for sid in reactants:
            ref = r.createReactant()
            ref.setSpecies(sid), ref.setStoichiometry(1.0), ref.setConstant(True)
        for sid in products:
            ref = r.createProduct()
            ref.setSpecies(sid), ref.setStoichiometry(1.0), ref.setConstant(True)
        kl = r.createKineticLaw()
        for lid, value in local.items():
            lp = kl.createLocalParameter()
            lp.setId(lid), lp.setValue(value)
        kl.setMath(math(law))
    for i, (trigger, assignments) in enumerate(events or []):
        e = m.createEvent()
        e.setId(f"e{i}"), e.setUseValuesFromTriggerTime(True)
        t = e.createTrigger()
        t.setMath(math(trigger)), t.setPersistent(True), t.setInitialValue(False)
        for var, formula in assignments.items():
            a = e.createEventAssignment()
            a.setVariable(var), a.setMath(math(formula))
    path.write_text(libsbml.writeSBMLToString(doc), encoding="utf-8")
    return path


def _decay(path: Path | None = None, **kw) -> Result:
    """``A' = -kA`` from ``A(0) = 100`` with ``k = 0.5`` (bngsim's bundled
    SBML), sensitivities to ``k``."""
    model = Model.load(str(path or examples.path("decay", format="sbml")))
    run = {k: kw.pop(k) for k in ("rtol",) if k in kw}
    sim = Simulator(model, method="ode", sensitivity_params=kw.pop("params", ["k"]), **kw)
    return sim.run(t_span=(0, 10), n_points=11, **run)


def _by_name(report: dict) -> dict[str, dict]:
    return {c["name"]: c for c in report["checks"]}


def _verdict(r: Result, *checks: str) -> dict:
    return _by_name(r.check([*checks, NAME]))[NAME]


def _scaled(r: Result, column: int, factor: float, row: int | None = None) -> Result:
    """*r* with one parameter column (or one series of it) scaled."""
    out = copy.copy(r)
    s = np.asarray(r._sensitivities, dtype=float).copy()
    if row is None:
        s[:, :, column] *= factor
    else:
        s[:, row, column] *= factor
    out._sensitivities = s
    return out


def _loader_moves_k_twice(monkeypatch) -> None:
    """A loader that moves ``k`` twice as far from the file's value as it is
    asked to: the run at the file's ``k`` is right, its forward sensitivities
    to ``k`` are doubled, and so is every difference quotient of runs that
    move ``k`` through ``set_param``. The two agree with each other, and the
    tolerance tier sees a doubled column at every tolerance alike."""
    real_set = Model.set_param

    def set_param(self, name, value, *a, **kw):
        if name == "k":
            value = K0 + 2.0 * (float(value) - K0)
        return real_set(self, name, value, *a, **kw)

    real_run = Simulator.run

    def run(self, *a, **kw):
        out = real_run(self, *a, **kw)
        if "k" in list(out._sensitivity_params):
            out = _scaled(out, list(out._sensitivity_params).index("k"), 2.0)
        return out

    monkeypatch.setattr(Model, "set_param", set_param)
    monkeypatch.setattr(Simulator, "run", run)


# ─── A stand-in for AMICI ────────────────────────────────────────────────────


class _ClosedForm:
    """What the check reads of a built AMICI model, answering with closed
    forms: each state ``s`` decays at ``k`` from ``x0[s]`` (an amount where
    *amounts* gives the compartment's size), with ``ds/dk = -t·s``. AMICI's
    names: ``k`` is ``amici_k``."""

    def __init__(
        self,
        x0: dict[str, float],
        *,
        k: float = K0,
        free: dict[str, float] | None = None,
        state_ids: list[str] | None = None,
        commit: str | None = None,
        fail: str = "",
        edit=None,
    ) -> None:
        self.x0, self.k = x0, k
        self.free_ids = list((free or {"amici_k": k}).keys())
        self.free_values = list((free or {"amici_k": k}).values())
        self.state_ids = state_ids or list(x0)
        self.version, self.commit = "0.0-test", commit
        self.build_seconds, self.cached = 0.0, True
        self.fail, self.edit = fail, edit
        self.calls: list[dict] = []
        #: Added to the sensitivities of the run at the run's own tolerance:
        #: AMICI's own error there, which its tighter run does not have.
        self.loose_error = 0.0
        self.loose_state_error = 0.0
        self.nan_in_reference = False
        #: Applied to the run at the run's own tolerance only.
        self.loose_edit = None
        #: Each (id, value) the check gave a free parameter.
        self.set_to: list[tuple[str, float]] = []
        #: Whether the run starts from x0 whatever start the check gave.
        self.ignore_start = False

    def set_parameter(self, k: int, value: float) -> None:
        self.set_to.append((self.free_ids[k], float(value)))
        self.free_values[k] = float(value)
        if self.free_ids[k] == "amici_k":
            self.k = float(value)

    @property
    def asked(self) -> dict:
        """The first run's settings: AMICI at the run's tolerance."""
        return self.calls[0]

    def simulate(self, ids, t0, times, *, rtol, atol, atol_sens, method, start=None):
        self.calls.append(
            dict(
                ids=list(ids),
                t0=t0,
                times=[float(x) for x in times],
                rtol=rtol,
                atol=atol,
                atol_sens=atol_sens,
                method=method,
                start=None if start is None else dict(start),
            )
        )
        if self.fail and (self.fail != "tight" or len(self.calls) > 1):
            failure = "status -1 (AMICI_TOO_MUCH_WORK)" if self.fail == "tight" else self.fail
            return failure, np.empty((0, 0)), np.empty((0, 0, 0))
        t = np.asarray(times, dtype=float)[:, None]
        x0 = np.asarray([self.x0[s.removeprefix("amici_")] for s in self.state_ids])[None, :]
        if start and not self.ignore_start:
            # A state given as a number starts there (issue #2014).
            x0 = x0.copy()
            for i, value in start.items():
                x0[0, i] = value
        x = x0 * np.exp(-self.k * t)
        sx = np.zeros((t.size, x.shape[1], len(ids)))
        for c, p in enumerate(ids):
            if p == "amici_k":
                sx[:, :, c] = -t * x
        if self.edit is not None:
            x, sx = self.edit(x, sx)
        if len(self.calls) == 1:
            sx = sx * (1 + self.loose_error)
            x = x * (1 + self.loose_state_error)
            if self.loose_edit is not None:
                x, sx = self.loose_edit(x, sx)
        elif self.nan_in_reference:
            sx = sx.copy()
            sx[2, 0, 0] = np.nan
        return "", x, sx


@pytest.fixture
def engine(monkeypatch):
    """Stand AMICI in with a :class:`_ClosedForm`; returns a setter."""
    held: dict = {}

    def use(fake: _ClosedForm) -> _ClosedForm:
        held["engine"] = fake
        return fake

    monkeypatch.setattr(_check_amici, "_import_amici", lambda: SimpleNamespace())
    monkeypatch.setattr(_check_amici, "build_engine", lambda amici, sbml: held["engine"])
    use(_ClosedForm({"A": A0}))
    return use


# ─── Where it runs ───────────────────────────────────────────────────────────


def test_all_adds_it_for_a_sensitivity_run_and_the_default_does_not():
    plain = Simulator(examples.load("decay", format="sbml"), method="ode").run(
        t_span=(0, 10), n_points=11
    )
    assert NAME not in _by_name(plain.check("all"))
    names = [c["name"] for c in _decay(params=["k"]).check()["checks"]]
    assert NAME not in names
    assert NAME in _check.SENSITIVITY
    (v,) = plain.check([NAME])["checks"]
    assert v["status"] == "unsupported" and "computed no sensitivities" in v["note"]


def test_without_amici_it_skips_and_says_why(monkeypatch):
    monkeypatch.setitem(sys.modules, "amici", None)

    def not_reached(*a, **kw):
        raise AssertionError("the model file was read again with no AMICI to read it")

    # Without AMICI the model file is not read again.
    monkeypatch.setattr(_check, "file_run", not_reached)
    monkeypatch.setattr(_check_amici, "_sbml_text", not_reached)
    rep = _decay().check(["sensitivity", NAME])
    v = _by_name(rep)[NAME]
    assert v["status"] == "skip"
    assert "AMICI is not installed" in v["note"] and "pip install amici" in v["note"]
    assert "not checked against a second engine" in v["note"]
    # A skip is no finding: the default tier passes, and so does the report.
    assert rep["ok"] is True
    assert json.loads(json.dumps(rep, allow_nan=False)) == rep


def test_a_net_model_and_a_steady_state_run_are_not_its_to_judge():
    r = Simulator(
        examples.load("decay", format="net"), method="ode", sensitivity_params=["k"]
    ).run(t_span=(0, 10), n_points=11)
    (v,) = r.check([NAME])["checks"]
    assert v["status"] == "unsupported" and "'net'" in v["note"]
    model = examples.load("decay", format="sbml")
    r = Simulator(model, method="ode", sensitivity_params=["k"]).run(
        t_span=(0, 200), n_points=11, steady_state=True
    )
    (v,) = r.check([NAME])["checks"]
    assert v["status"] == "unsupported" and "steady state" in v["note"]


def test_a_run_another_engine_cannot_make_again_from_the_file_is_skipped(tmp_path, engine):
    sbml = examples.path("decay", format="sbml")
    # Started from a state set_state wrote and then saved. A species set and
    # then saved is a set start, which AMICI is given (issue #2014).
    m = Model.load(str(sbml))
    m.set_state(m.get_state() * 0.5)
    m.save_concentrations()
    r = Simulator(m, method="ode", sensitivity_params=["k"]).run(t_span=(0, 5), n_points=6)
    (v,) = r.check([NAME])["checks"]
    assert v["status"] == "skip" and "file's initial state" in v["note"], v
    m = Model.load(str(sbml))
    m.set_concentration("A", 3.0)
    m.save_concentrations()
    r = Simulator(m, method="ode", sensitivity_params=["k"]).run(t_span=(0, 5), n_points=6)
    (v,) = r.check([NAME])["checks"]
    assert v["status"] == "pass" and v["applied"]["concentrations"] == {"A": 3.0}, v
    # A model loaded from text names no file.
    m = Model.from_sbml_string(sbml.read_text())
    r = Simulator(m, method="ode", sensitivity_params=["k"]).run(t_span=(0, 5), n_points=6)
    (v,) = r.check([NAME])["checks"]
    assert v["status"] == "skip" and "no model file" in v["note"]
    # The file changed after the load, though its parameters did not.
    path = tmp_path / "decay.xml"
    path.write_text(sbml.read_text(), encoding="utf-8")
    r = _decay(path)
    path.write_text(sbml.read_text().replace("<ci> k </ci>", "<ci> k </ci> "), encoding="utf-8")
    (v,) = r.check([NAME])["checks"]
    assert v["status"] == "skip" and "changed after" in v["note"], v
    # Initial-amount columns alone: AMICI gives sensitivities to parameters.
    r = _decay(params=[], sensitivity_ic=["A"])
    (v,) = r.check([NAME])["checks"]
    assert v["status"] == "skip" and "no column AMICI can give" in v["note"]
    assert "parameters only" in v["note"]


def test_a_pinned_derived_parameter_and_a_file_changed_mid_check_are_skipped(
    tmp_path, monkeypatch, engine
):
    path = _write_sbml(
        tmp_path / "derived.xml",
        species=[("A", A0, False)],
        params={"k": K0, "kb": 0.0},
        reactions=[("J1", ["A"], [], "kb*A", {})],
        initial={"kb": "k"},
    )
    m = Model.load(str(path))
    m.set_param("kb", K0, force_override=True)
    r = Simulator(m, method="ode", sensitivity_params=["k"]).run(t_span=(0, 5), n_points=6)
    (v,) = r.check([NAME])["checks"]
    assert v["status"] == "skip" and "pinned by set_param" in v["note"], v
    # The file is read once more for AMICI, and checked again then.
    r = _decay(path)
    monkeypatch.setattr(_check, "file_run", lambda ctx, name, engine: _check.FileRun({}, None))
    path.write_text(path.read_text() + "\n", encoding="utf-8")
    (v,) = r.check([NAME])["checks"]
    assert v["status"] == "skip" and v["note"] == _check.FILE_CHANGED, v


def test_the_shared_file_check_refuses_a_changed_file(tmp_path):
    # second_engine's and this check's, before either reads the file again.
    path = tmp_path / "decay.xml"
    path.write_bytes(Path(examples.path("decay", format="sbml")).read_bytes())
    r = _decay(path)
    ctx = _check._Context(r, r.record, None)
    assert isinstance(_check.file_run(ctx, "second_engine", "libRoadRunner"), _check.FileRun)
    path.write_text(path.read_text() + "\n", encoding="utf-8")
    v = _check.file_run(ctx, "second_engine", "libRoadRunner")
    assert v["status"] == "skip" and v["note"] == _check.FILE_CHANGED, v


def test_an_antimony_file_that_imports_another_is_read_from_its_own_directory(tmp_path):
    # In a fresh process, from another directory: Antimony remembers the
    # directories of the files a process has loaded, so in this one an import
    # would resolve however the file was read.
    pytest.importorskip("antimony")
    (tmp_path / "sub.ant").write_text(
        "model decay()\n  J1: A -> ; k*A\n  A = 100\n  k = 0.5\nend\n", encoding="utf-8"
    )
    main = tmp_path / "main.ant"
    main.write_text('import "sub.ant"\n', encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    script = (
        "import sys\n"
        "from bngsim import _check_amici\n"
        "sbml, why = _check_amici._sbml_text(sys.argv[1], 'antimony', None)\n"
        "print('read' if sbml and 'J1' in sbml else 'not read: ' + why)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", script, str(main)],
        cwd=elsewhere,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.stdout.strip().splitlines()[-1:] == ["read"], (out.stdout, out.stderr)


def _comma_locale() -> str | None:
    import locale

    saved = locale.setlocale(locale.LC_NUMERIC)
    try:
        for name in ("de_DE.UTF-8", "de_DE.utf8", "fr_FR.UTF-8", "fr_FR.utf8", "nl_NL.UTF-8"):
            try:
                locale.setlocale(locale.LC_NUMERIC, name)
            except locale.Error:
                continue
            if locale.localeconv()["decimal_point"] == ",":
                return name
        return None
    finally:
        locale.setlocale(locale.LC_NUMERIC, saved)


def _parameter(sbml: str, pid: str) -> float:
    import libsbml

    doc = libsbml.readSBMLFromString(sbml)  # held: the model is the document's
    return float(doc.getModel().getParameter(pid).getValue())


@pytest.mark.skipif(_comma_locale() is None, reason="no decimal-comma locale is installed")
def test_an_antimony_file_is_read_again_as_the_load_read_it_under_a_comma_locale(tmp_path):
    # libantimony writes numbers in the locale: under a decimal comma k2 = 0.5
    # reached the SBML as 0, which the load guards against (issue #1235).
    import locale

    pytest.importorskip("antimony")
    path = tmp_path / "plain.ant"
    path.write_text(
        "model m()\n  J1: A -> B; k*A\n  J2: B -> ; k2*B\n"
        "  A = 100; B = 0; k = 2; k2 = 0.5\nend\n",
        encoding="utf-8",
    )
    saved = locale.setlocale(locale.LC_NUMERIC)
    try:
        locale.setlocale(locale.LC_NUMERIC, _comma_locale())
        sbml, why = _check_amici._sbml_text(str(path), "antimony", None)
    finally:
        locale.setlocale(locale.LC_NUMERIC, saved)
    assert sbml is not None, why
    assert _parameter(sbml, "k2") == 0.5


def test_an_antimony_file_with_a_stray_top_level_line_is_read_as_the_load_read_it(tmp_path):
    # Antimony names the top level, `__main`, its main module; the load takes
    # module m, which is what moves (issue #1508), and so does the check.
    pytest.importorskip("antimony")
    path = tmp_path / "stray.ant"
    path.write_text("y = 2;\nmodel m()\n  J1: A -> ; k*A\n  A = 100; k = 0.5\nend\n")
    sbml, why = _check_amici._sbml_text(str(path), "antimony", None)
    assert sbml is not None, why
    assert _parameter(sbml, "k") == 0.5


def test_second_engine_reads_an_antimony_file_as_the_load_read_it(tmp_path):
    pytest.importorskip("roadrunner")
    pytest.importorskip("antimony")
    path = tmp_path / "stray.ant"
    path.write_text("y = 2;\nmodel m()\n  J1: A -> ; k*A\n  A = 100; k = 0.5\nend\n")
    with pytest.warns(ConversionWarning):
        model = Model.load(str(path))
    r = Simulator(model, method="ode").run(t_span=(0, 10), n_points=11)
    with warnings.catch_warnings():
        # Each rerun loads the file again, and warns again.
        warnings.simplefilter("ignore", ConversionWarning)
        (v,) = r.check(["second_engine"])["checks"]
    assert v["status"] == "pass", v


def _decay_bytes(tmp_path, data: bytes) -> Path:
    path = tmp_path / "decay.xml"
    path.write_bytes(data)
    return path


def test_an_sbml_file_is_read_in_the_encoding_it_declares(tmp_path, engine):
    text = Path(examples.path("decay", format="sbml")).read_text(encoding="utf-8")
    assert text.startswith('<?xml version="1.0" encoding="UTF-8"?>')
    body = text.split("?>", 1)[1]
    # A byte-order mark, and Latin-1 declared with a Latin-1 comment in it.
    for data in (
        codecs.BOM_UTF8 + text.encode("utf-8"),
        ('<?xml version="1.0" encoding="ISO-8859-1"?>\n<!-- caf\xe9 -->' + body).encode("latin-1"),
    ):
        path = _decay_bytes(tmp_path, data)
        v = _verdict(_decay(path))
        assert v["status"] == "pass", v
    # UTF-16, with its mark: libSBML is handed the text as UTF-8, and told so.
    declared = '<?xml version="1.0" encoding="UTF-16"?>' + body
    for data in (
        codecs.BOM_UTF16_LE + declared.encode("utf-16-le"),
        codecs.BOM_UTF16_BE + declared.encode("utf-16-be"),
        # And with no mark, as libSBML reads it too.
        declared.encode("utf-16-le"),
        declared.encode("utf-16-be"),
    ):
        path = _decay_bytes(tmp_path, data)
        sbml, why = _check_amici._sbml_text(str(path), "sbml", None)
        assert sbml is not None and _parameter(sbml, "k") == K0, why
    # Bytes that are not text in the encoding declared: a skip that says which
    # encoding and where (issue #1881: the decoder is shared, bngsim._xml_text).
    path = _decay_bytes(tmp_path, text.encode("utf-8").replace(b"<sbml", b"<!-- \xff -->\n<sbml"))
    sbml, why = _check_amici._sbml_text(str(path), "sbml", None)
    assert sbml is None and why.startswith("the model file is not valid UTF-8"), why
    from bngsim._xml_text import xml_text

    assert xml_text(b'<?xml version="1.0" encoding="no-such"?><a/>') is None


def test_a_model_with_an_event_or_a_switch_is_not_compared(tmp_path, engine):
    base = dict(species=[("A", A0, False)], params={"k": K0, "ton": 5.0})
    cases = {
        "event": dict(
            reactions=[("J1", ["A"], [], "k*A", {})],
            events=[("time >= ton", {"A": "A + 100"})],
        ),
        "a piecewise": dict(reactions=[("J1", ["A"], [], "piecewise(k*A, time < ton, 0)", {})]),
        "max": dict(reactions=[("J1", ["A"], [], "k*max(A, 0)", {})]),
        "names an argument twice": dict(
            reactions=[("J1", ["A"], [], "k*f(A, 1)", {})],
            functions={"f": "lambda(x, x, x)"},
        ),
    }
    for what, kw in cases.items():
        path = _write_sbml(tmp_path / f"{what.replace(' ', '_')}.xml", **base, **kw)
        (v,) = _decay(path).check([NAME])["checks"]
        assert v["status"] == "skip" and what in v["note"], (what, v)
    # The bundled bolus model: a dose event at t = 5.
    r = Simulator(
        examples.load("bolus", format="sbml"), method="ode", sensitivity_params=["k"]
    ).run(t_span=(0, 10), n_points=11)
    (v,) = r.check([NAME])["checks"]
    assert v["status"] == "skip" and "event" in v["note"]


def test_the_scan_reads_an_l2_stoichiometry():
    import libsbml

    doc = libsbml.SBMLDocument(2, 4)
    m = doc.createModel()
    c = m.createCompartment()
    c.setId("C"), c.setSize(1.0)
    for sid in ("A", "B"):
        s = m.createSpecies()
        s.setId(sid), s.setCompartment("C"), s.setInitialConcentration(1.0)
    r = m.createReaction()
    r.setId("J1")
    ref = r.createReactant()
    ref.setSpecies("A")
    sm = ref.createStoichiometryMath()
    sm.setMath(libsbml.parseL3Formula("piecewise(1, B > 0.5, 2)"))
    r.createKineticLaw().setMath(libsbml.parseL3Formula("A"))
    why = _check_amici.not_comparable(doc.getModel())
    assert why is not None and "reaction J1's stoichiometry has a piecewise" in why, why


@pytest.mark.parametrize(
    ("where", "formula", "what"),
    [
        ("rule", "k*(ton > 1)", "a comparison"),
        ("rule", "k*(ton >= 1)", "a comparison"),
        ("rule", "k*(ton < 1)", "a comparison"),
        ("rule", "k*(ton <= 1)", "a comparison"),
        ("rule", "k*(ton == 1)", "a comparison"),
        ("rule", "k*(ton != 1)", "a comparison"),
        ("rule", "k*((ton > 1) && (ton < 9))", "a logical operator"),
        ("rule", "k*((ton > 1) || (ton < 9))", "a logical operator"),
        ("rule", "k*!(ton > 1)", "a logical operator"),
        ("rule", "k*xor(ton > 1, ton < 9)", "a logical operator"),
        ("rule", "k*implies(ton > 1, ton < 9)", "a logical operator"),
        ("rule", "k*piecewise(1, (ton > 1) && (ton < 9), 0)", "a piecewise"),
        ("initial", "k*floor(ton)", "floor"),
        ("initial", "ceil(ton)", "ceiling"),
        ("law", "k*A*min(A, ton)", "min"),
        ("law", "k*rem(A, ton)", "a remainder"),
        ("law", "k*quotient(A, ton)", "a quotient"),
        ("law", "k*delay(A, 1)", "a delay"),
        ("function", "lambda(x, piecewise(x, x > 0, 0))", "a piecewise"),
        ("function", "lambda(x, x^2)", None),
        ("law", "k*A*exp(-time)/(1 + abs(sin(A)))^2", None),
    ],
)
def test_the_scan_names_what_switches(tmp_path, where, formula, what):
    import libsbml

    kw: dict = dict(species=[("A", A0, False)], params={"k": K0, "ton": 5.0, "kk": 0.0})
    law = "kk*A"
    if where == "rule":
        kw["rules"] = {"kk": formula}
    elif where == "initial":
        kw["initial"] = {"kk": formula}
    elif where == "law":
        law = formula
    else:
        kw["functions"] = {"f": formula}
        law = "k*f(A)"
    path = _write_sbml(tmp_path / "m.xml", reactions=[("J1", ["A"], [], law, {})], **kw)
    doc = libsbml.readSBMLFromString(path.read_text())
    assert doc.getNumErrors(libsbml.LIBSBML_SEV_ERROR) == 0
    why = _check_amici.not_comparable(doc.getModel())
    if what is None:
        assert why is None
    else:
        assert why is not None and f" has {what}: " in why, why
    assert "no model" in _check_amici.not_comparable(None)


# ─── At the run's parameters and times (issue #2014) ─────────────────────────


def _decay_at(k: float, **run) -> Result:
    m = Model.load(str(examples.path("decay", format="sbml")))
    m.set_param("k", k)
    sim = Simulator(m, method="ode", sensitivity_params=["k"])
    return sim.run(**({"t_span": (0, 10), "n_points": 11} | run))


def test_amici_is_given_the_runs_parameters_and_sample_times(engine):
    # The closed form AMICI stands in with answers at the k it is given: at
    # the file's 0.5 it would be another run's answer.
    fake = engine(_ClosedForm({"A": A0}))
    (v,) = _decay_at(0.7).check([NAME])["checks"]
    assert v["status"] == "pass", v
    assert fake.set_to == [("amici_k", 0.7)] and fake.k == 0.7
    assert v["applied"] == {"parameters": {"k": 0.7}, "concentrations": {}, "sample_times": None}
    assert v["note"].endswith("; AMICI was given the run's k = 0.7"), v["note"]
    # Sample times: AMICI runs from the run's start to its rows.
    fake = engine(_ClosedForm({"A": A0}))
    r = _decay_at(0.7, t_span=(0, 10), n_points=None, sample_times=[1, 4, 9])
    (v,) = r.check([NAME])["checks"]
    assert v["status"] == "pass", v
    assert (fake.asked["t0"], fake.asked["times"]) == (0.0, [1.0, 4.0, 9.0])
    assert v["applied"] == {
        "parameters": {"k": 0.7},
        "concentrations": {},
        "sample_times": [1.0, 4.0, 9.0],
    }
    # An AMICI the value never reached reads k as the file's, and the column
    # is not judged against it.
    fake = engine(_ClosedForm({"A": A0}))
    fake.set_parameter = lambda k, value: None
    (v,) = _decay_at(0.7).check([NAME])["checks"]
    assert v["status"] == "skip" and "AMICI reads it as 0.5, the run as 0.7" in v["note"], v
    # Nor is a run whose parameter AMICI holds no free parameter for.
    engine(_ClosedForm({"A": A0}, free={"amici_kk": 1.0}))
    (v,) = _decay_at(0.7).check([NAME])["checks"]
    assert v["status"] == "skip", v
    assert v["note"] == "AMICI has no free parameter for k, which the run sets to 0.7", v
    # AMICI ran at nothing, so the verdict says it was given nothing.
    assert "applied" not in v


def test_amici_is_given_the_start_the_caller_set(engine):
    # A start set by set_concentration was a skip (issue #2014). AMICI is
    # given it as the state it holds; a stand-in that starts from the file's
    # value whatever it is given is a diff.
    m = Model.load(str(examples.path("decay", format="sbml")))
    m.set_concentration("A", 40.0)
    r = Simulator(m, method="ode", sensitivity_params=["k"]).run(t_span=(0, 10), n_points=11)
    fake = engine(_ClosedForm({"A": A0}))
    (v,) = r.check([NAME])["checks"]
    assert v["status"] == "pass", v
    assert all(call["start"] == {0: 40.0} for call in fake.calls), fake.calls
    assert v["applied"] == {"parameters": {}, "concentrations": {"A": 40.0}, "sample_times": None}
    assert v["note"].endswith("; AMICI was given the run's start A = 40"), v["note"]
    fake = engine(_ClosedForm({"A": A0}))
    fake.ignore_start = True
    (v,) = r.check([NAME])["checks"]
    assert v["status"] == "diff", v
    # A species AMICI holds no state for is a skip, with its reason.
    engine(_ClosedForm({"B": A0}))
    (v,) = r.check([NAME])["checks"]
    assert v["status"] == "skip", v
    assert v["note"] == "AMICI has no state for A, whose start the run sets to 40", v
    assert "applied" not in v


# ─── The rule, against a closed form ─────────────────────────────────────────


def test_a_closed_form_passes(engine):
    r = _decay()
    t = np.asarray(r.time)
    exact = -t * A0 * np.exp(-K0 * t)
    assert np.allclose(np.asarray(r.sensitivities)[:, 0, 0], exact, rtol=1e-6, atol=1e-8)
    fake = engine(_ClosedForm({"A": A0}, commit=_check_amici.PINNED_COMMIT))
    rep = r.check([NAME])
    (v,) = rep["checks"]
    assert v["status"] == "pass", v
    assert v["margin"] < 0.1 and v["value"] < 1e-5
    assert v["columns"] == [
        {"name": "k", "kind": "parameter", "worst_species": "A", "value": v["margin"]}
    ]
    assert v["n_judged"] == 1 and v["not_judged"] == {} and v["species_not_compared"] == {}
    assert v["state_diff"] is False and v["state_margin"] < 0.1
    assert v["engine"]["pinned"] is True and "parity suite pins" not in v["note"]
    assert v["changed"] == {"engine": f"AMICI 0.0-test ({_check_amici.PINNED_COMMIT[:9]})"}
    # AMICI was asked for bngsim's k under its own name, at the run's rtol, and
    # held at least as tight as bngsim's floor on every series.
    cols = _check_sensitivity._Columns(_check._Context(r, r.record, None))
    assert fake.asked["ids"] == ["amici_k"] and fake.asked["rtol"] == r.record["run"]["rtol"]
    assert fake.asked["atol_sens"] == pytest.approx(float(cols.atol.min()))
    assert fake.asked["method"] == "staggered" == r.record["run"]["sensitivity_method"]
    fake = engine(_ClosedForm({"A": A0}))
    _verdict(_decay(sensitivity_method="simultaneous"))
    assert fake.asked["method"] == "simultaneous"
    # And again at a tenth of the run's tolerance, the reference.
    (_, tight) = fake.calls
    assert tight["rtol"] == pytest.approx(fake.asked["rtol"] / 10)
    assert tight["atol"] == pytest.approx(fake.asked["atol"] / 10)
    assert tight["atol_sens"] == pytest.approx(fake.asked["atol_sens"] / 10)
    assert rep["ok"] is True
    assert json.loads(json.dumps(rep, allow_nan=False)) == rep


def test_a_defect_the_loader_and_the_quotient_share_fails_here_only(monkeypatch, engine):
    _loader_moves_k_twice(monkeypatch)
    r = _decay()
    t = np.asarray(r.time)
    # The injection holds: the run is right, its sensitivity twice the truth.
    assert np.allclose(np.asarray(r.species)[:, 0], A0 * np.exp(-K0 * t), rtol=1e-6)
    assert np.allclose(
        np.asarray(r.sensitivities)[1:, 0, 0], -2.0 * t[1:] * A0 * np.exp(-K0 * t[1:]), rtol=1e-5
    )
    rep = r.check(["sensitivity", "sensitivity_fd", NAME])
    by = _by_name(rep)
    assert by["sensitivity"]["status"] == "pass", by["sensitivity"]
    assert by["sensitivity_fd"]["status"] == "pass", by["sensitivity_fd"]
    v = by[NAME]
    assert v["status"] == "diff" and v["worst_column"] == "dA/dk"
    assert v["state_diff"] is False and v["diff_not_converged"] is False
    assert v["value"] == pytest.approx(0.5, rel=1e-3)
    assert rep["ok"] is False
    assert "bngsim and AMICI disagree on this model's forward sensitivities" in rep["next"]


def test_a_column_wrong_in_the_run_alone_fails(engine):
    bad = _scaled(_decay(), 0, 1.01)
    v = _verdict(bad)
    assert v["status"] == "diff" and v["worst_column"] == "dA/dk"
    assert v["value"] == pytest.approx(0.01 / 1.01, rel=1e-2)
    # A thousandth of a percent is within the allowance.
    assert _verdict(_scaled(_decay(), 0, 1 + 1e-7))["status"] == "pass"


def test_a_small_error_in_every_solve_is_past_the_allowance(monkeypatch, engine):
    # Every solve off alike: the tighter run agrees with the run, so its drift
    # forgives nothing, and the allowance is the tolerance's alone.
    real = Simulator.run

    def off_by(factor):
        def run(self, *a, **kw):
            out = real(self, *a, **kw)
            return _scaled(out, 0, factor) if len(out._sensitivity_params) else out

        monkeypatch.setattr(Simulator, "run", run)

    off_by(1 + 1e-4)
    v = _verdict(_decay())
    assert v["status"] == "diff" and 1.0 < v["margin"] < 10.0, v
    off_by(1 + 1e-5)
    assert _verdict(_decay())["status"] == "pass"


def test_amicis_own_move_at_the_runs_tolerance_widens_the_allowance(monkeypatch, engine):
    # Every bngsim solve off by 1e-4 of dA/dk: past the allowance where AMICI
    # does not move with the tolerance; within it where AMICI itself moves by
    # as much between the run's tolerance and a tenth of it, as a correct
    # engine there may.
    real = Simulator.run

    def run(self, *a, **kw):
        out = real(self, *a, **kw)
        return _scaled(out, 0, 1 + 1e-4) if len(out._sensitivity_params) else out

    monkeypatch.setattr(Simulator, "run", run)
    assert _verdict(_decay())["status"] == "diff"
    fake = engine(_ClosedForm({"A": A0}))
    fake.loose_error = 1e-4
    v = _verdict(_decay())
    assert v["status"] == "pass", v
    # It widens: it does not forgive a reading off by far more.

    def run_far(self, *a, **kw):
        out = real(self, *a, **kw)
        return _scaled(out, 0, 1.01) if len(out._sensitivity_params) else out

    fake = engine(_ClosedForm({"A": A0}))
    fake.loose_error = 1e-4
    monkeypatch.setattr(Simulator, "run", run_far)
    assert _verdict(_decay())["status"] == "diff"


def test_a_disagreement_the_tighter_run_does_not_show_is_the_tolerances(engine):
    # Off in the run alone, by 1%: the tenfold tighter run agrees with AMICI.
    rep = _scaled(_decay(), 0, 1.01).check([NAME])
    (v,) = rep["checks"]
    assert v["status"] == "diff" and v["diff_not_converged"] is True, v
    assert "the tolerance's, not the reading's" in v["note"]
    assert "not converged at the run's tolerance" in rep["next"]


def test_the_reference_is_amicis_tighter_run(monkeypatch, engine):
    # AMICI at the run's tolerance off by 5e-4 of dA/dk (it converges the
    # series: under 1e-3); its run at a tenth of the tolerance is the one
    # judged against, and a correct run passes.
    fake = engine(_ClosedForm({"A": A0}))
    fake.loose_error = 5e-4
    fake.loose_state_error = 5e-4
    v = _verdict(_decay())
    assert v["status"] == "pass" and v["no_reference"] == [], v
    # bngsim's dA/dk off by 4.75e-3 in every solve, and AMICI's at the run's
    # tolerance by -5e-4: within ten times AMICI's move of its tighter run,
    # 10.5 times it of its run at the run's tolerance.
    real = Simulator.run

    def run(self, *a, **kw):
        out = real(self, *a, **kw)
        return _scaled(out, 0, 1 + 4.75e-3) if len(out._sensitivity_params) else out

    monkeypatch.setattr(Simulator, "run", run)
    fake = engine(_ClosedForm({"A": A0}))
    fake.loose_error = -5e-4
    v = _verdict(_decay())
    assert v["status"] == "pass" and 0.9 < v["margin"] < 1.0, v


def test_a_series_amici_moves_by_more_than_a_thousandth_of_has_no_reference(monkeypatch, engine):
    def amici_off(*offs):
        """AMICI's dA/dk off by *offs* at the run's tolerance, a tenth and a
        hundredth of it."""
        fake = _ClosedForm({"A": A0})

        def edit(x, sx):
            return x, sx * (1 + offs[min(len(fake.calls), 3) - 1])

        fake.edit = edit
        return engine(fake)

    # AMICI moves 10% between the run's tolerance and a tenth of it, and not
    # from a tenth to a hundredth: the series is judged against AMICI's run
    # at a hundredth, and a column twice the truth, or 8% off, is a finding
    # (ten times AMICI's 10% would have forgiven both).
    for factor, status in ((1.0, "pass"), (2.0, "diff"), (1.08, "diff"), (0.0, "diff")):
        amici_off(0.1, 0.0, 0.0)
        v = _verdict(_scaled(_decay(), 0, factor))
        assert v["status"] == status and v["n_judged_deeper"] == 1, (factor, v)
        assert v["no_reference"] == []
    real = Simulator.run

    def run(self, *a, **kw):
        out = real(self, *a, **kw)
        return _scaled(out, 0, 1.08) if len(out._sensitivity_params) else out

    with monkeypatch.context() as m:
        m.setattr(Simulator, "run", run)
        amici_off(9e-3, 0.0, 0.0)
        assert _verdict(_decay())["status"] == "diff"
    # AMICI moving 10% and then 5%: no reference at either, not judged, and
    # with nothing else to judge the check is a skip, not a pass, even where
    # bngsim's column is twice the truth.
    for factor in (1.0, 2.0, 0.0):
        amici_off(0.1, 0.05, 0.0)
        rep = _scaled(_decay(), 0, factor).check([NAME])
        (v,) = rep["checks"]
        assert v["status"] == "skip", (factor, v)
        assert v["no_reference"] == ["dA/dk"] and v["n_no_reference"] == 1
        assert "no reference, not judged" in v["note"]
        assert v["note"].startswith("no series of bngsim's forward sensitivities judged")
        assert "0.00e+00" not in v["note"] and "rerun at a tighter tolerance" in v["note"]
        assert v["columns"] == []
        assert rep["ok"] is False


def test_amici_failing_at_a_hundredth_is_named_as_that(engine):
    fake = engine(_ClosedForm({"A": A0}))
    fake.loose_error = 0.1
    real = fake.simulate

    def simulate(ids, t0, times, **kw):
        if len(fake.calls) == 2:
            fake.calls.append(dict(kw, ids=list(ids), t0=t0))
            return "status -1 (AMICI_TOO_MUCH_WORK)", np.empty((0, 0)), np.empty((0, 0, 0))
        return real(ids, t0, times, **kw)

    fake.simulate = simulate
    v = _verdict(_decay())
    assert v["status"] == "skip" and v["no_reference"] == ["dA/dk"], v
    assert "could not run at a hundredth (AMICI could not run it" in v["note"]
    assert "AMICI_TOO_MUCH_WORK" in v["note"]
    assert "at a tenth of the tolerance and at a hundredth" not in v["note"]


def test_a_diff_that_goes_at_a_tighter_tolerance_is_the_tolerances(engine):
    # AMICI's runs at the run's tolerance and at a tenth of it agree with each
    # other and are both 0.1% off; at a hundredth, it is exact. bngsim is
    # right: the diff the run's tolerance shows is the tolerance's.
    calls = []

    def both_off(x, sx):
        calls.append(1)
        return (x, sx) if len(calls) % 3 == 0 else (x, sx * (1 + 1e-3))

    engine(_ClosedForm({"A": A0}, edit=both_off))
    rep = _decay().check([NAME])
    (v,) = rep["checks"]
    assert v["status"] == "diff" and v["confirmed_tighter"] is False, v
    assert v["diff_not_converged"] is True
    assert "shrinks to half or less, between bngsim's run at a tenth" in v["note"]
    assert "the tolerance's, not the reading's" in v["note"]
    assert "not converged at the run's tolerance" in rep["next"]


def test_a_series_still_moving_a_decade_tighter_is_the_tolerances(monkeypatch, engine):
    # bngsim's dA/dk off by 5e-3 at the run's tolerance, 1e-3 at a tenth of it
    # and 5e-4 at a hundredth: not converged at the run's tolerance (and not
    # floor-held: its move shrinks), and nearer AMICI as it tightens. A decade
    # tighter the gap is within ten times what the series still moves, so the
    # diff is the tolerance's, not the reading's; a column twice the truth is
    # not (the shared-defect test).
    real = Simulator.run
    base = _decay().record["run"]["rtol"]

    def run(self, *a, **kw):
        out = real(self, *a, **kw)
        if not len(out._sensitivity_params):
            return out
        rtol = kw.get("rtol") or base
        off = 5e-3 if rtol > base / 5 else (1e-3 if rtol > base / 50 else 5e-4)
        return _scaled(out, 0, 1 + off)

    monkeypatch.setattr(Simulator, "run", run)
    rep = _decay().check([NAME])
    (v,) = rep["checks"]
    assert v["status"] == "diff" and v["confirmed_tighter"] is False, v
    assert v["diff_not_converged"] is True
    assert "not converged at the run's tolerance" in rep["next"]


def test_the_confirmation_compares_bngsim_at_a_tenth_with_amici_at_a_hundredth(
    monkeypatch, engine
):
    levels = []
    real_level = _check_amici._Level.__init__

    def level(self, **kw):
        real_level(self, **kw)
        levels.append((self, kw))

    monkeypatch.setattr(_check_amici._Level, "__init__", level)
    _loader_moves_k_twice(monkeypatch)
    fake = engine(_ClosedForm({"A": A0}))
    r = _decay()
    rep = r.check([NAME])
    assert rep["checks"][0]["confirmed_tighter"] is True
    base = r.record["run"]["rtol"]
    assert [c["rtol"] for c in fake.calls] == pytest.approx([base, base / 10, base / 100])
    (lv0, kw0), (lv1, kw1) = levels
    ctx = _check._Context(r, r.record, None)
    cols = _check_sensitivity._Columns(ctx)
    assert kw0["rtol"] == base and kw1["rtol"] == pytest.approx(base / 10)
    exact = dict(rtol=1e-12, atol=0.0)
    assert np.allclose(kw1["floors"], cols.atol / 10, **exact)
    assert np.allclose(kw0["floors"], cols.atol, **exact)
    assert np.allclose(kw1["atols"], np.asarray(ctx.atols) / 10, **exact)
    assert kw0.get("withhold", True) is True
    assert kw1["withhold"] is False and kw1["S_loose"] is None and kw1["x_loose"] is None
    assert (kw1["judged"] == lv0.use).all()
    # bngsim at a tenth (the level-0 drift's run), not the run itself.
    assert np.array_equal(kw1["S"], kw0["S_next"]) and not np.array_equal(kw1["S"], kw0["S"])
    assert np.array_equal(kw1["x"], kw0["x_next"])
    # Its drift is its own move a decade tighter still: the run at a hundredth.
    assert not np.array_equal(kw1["S_next"], kw0["S_next"])
    assert not np.array_equal(kw1["x_next"], kw0["x_next"])
    # AMICI at a hundredth as the reference, at a tenth as the move.
    assert kw1["am"] is kw0["ref"] and kw1["ref"] is not kw0["ref"]


def test_a_diff_is_confirmed_only_where_one_series_fails_at_both(tmp_path, monkeypatch, engine):
    # A is off in the run alone (its tighter runs right); B is right in the
    # run and off in its tighter runs. Each fails at one level only: no
    # series' disagreement holds, so the diff is the tolerance's.
    path = _write_sbml(
        tmp_path / "two.xml",
        species=[("A", A0, False), ("B", 0.1, False)],
        params={"k": K0},
        reactions=[("J1", ["A"], [], "k*A", {}), ("J2", ["B"], [], "k*B", {})],
    )
    engine(_ClosedForm({"A": A0, "B": 0.1}))
    real = Simulator.run

    def run(self, *a, **kw):
        out = real(self, *a, **kw)
        if not len(out._sensitivity_params):
            return out
        tighter = kw.get("rtol") is not None and kw["rtol"] < 1e-8
        out = _scaled(out, 0, 1.0 if tighter else 1 + 5e-3, row=0)
        return _scaled(out, 0, 1 + 1e-2 if tighter else 1.0, row=1)

    monkeypatch.setattr(Simulator, "run", run)
    rep = _decay(path).check([NAME])
    (v,) = rep["checks"]
    assert v["status"] == "diff" and v["confirmed_tighter"] is False, v


def test_a_budget_spent_before_the_tighter_run_says_so(monkeypatch, engine):
    real = _check._Context.rerun

    def rerun(self, **changes):
        if changes.get("rtol", 1.0) < self.rtol / 50:
            raise _check._Out
        return real(self, **changes)

    _loader_moves_k_twice(monkeypatch)
    monkeypatch.setattr(_check._Context, "rerun", rerun)
    v = _verdict(_decay())
    assert v["status"] == "diff" and v["confirmed_tighter"] is None, v
    assert "the budget ran out before bngsim's run at 1/100 of the tolerance" in v["note"]
    assert "_Out" not in v["note"]

    def rerun_raises(self, **changes):
        if changes.get("rtol", 1.0) < self.rtol / 50:
            raise RuntimeError("the solver gave up")
        return real(self, **changes)

    monkeypatch.setattr(_check._Context, "rerun", rerun_raises)
    v = _verdict(_decay())
    assert v["confirmed_tighter"] is None, v
    assert "raised RuntimeError: the solver gave up" in v["note"]


def test_a_run_at_a_hundredth_that_raised_is_not_tried_again(monkeypatch, engine):
    # The tolerance check tries it first and it raises; the diff here stands,
    # unconfirmed, with that reason, and the run is not made a second time.
    tried = []
    real = _check._Context.rerun

    def rerun(self, **changes):
        if changes.get("rtol", 1.0) < self.rtol / 50:
            tried.append(changes["rtol"])
            raise RuntimeError("the solver gave up")
        return real(self, **changes)

    _loader_moves_k_twice(monkeypatch)
    monkeypatch.setattr(_check._Context, "rerun", rerun)
    v = _verdict(_decay(), "tolerance")
    assert v["status"] == "diff" and v["confirmed_tighter"] is None, v
    assert "raised RuntimeError: the solver gave up" in v["note"]
    assert len(tried) == 1, tried


def _off_by_tolerance(monkeypatch, offsets, row=None, *, states=False):
    """Every bngsim solve's dA/dk (or one series of it; or with *states* one
    species' state) off by *offsets*: ``(at the run's rtol, at a tenth, at a
    hundredth)``, the looser run as the run. *offsets* may be a dict of a row
    to its offsets."""
    real = Simulator.run
    base = _decay().record["run"]["rtol"]
    by_row = offsets if isinstance(offsets, dict) else {row: offsets}

    def run(self, *a, **kw):
        out = real(self, *a, **kw)
        if not len(out._sensitivity_params):
            return out
        rtol = kw.get("rtol") or base
        level = 0 if rtol > base / 5 else (1 if rtol > base / 50 else 2)
        for i, offs in by_row.items():
            if states:
                out = copy.copy(out)
                x = np.asarray(out._species, dtype=float).copy()
                x[:, i] *= 1 + offs[level]
                out._species = x
            else:
                out = _scaled(out, 0, 1 + offs[level], row=i)
        return out

    monkeypatch.setattr(Simulator, "run", run)


def _two(tmp_path, a=A0, b=0.1):
    """Two species, A and B, each decaying at k."""
    return _write_sbml(
        tmp_path / "two.xml",
        species=[("A", a, False), ("B", b, False)],
        params={"k": K0},
        reactions=[("J1", ["A"], [], "k*A", {}), ("J2", ["B"], [], "k*B", {})],
    )


def test_a_gap_that_holds_where_bngsim_converges_is_the_readings(monkeypatch, engine):
    # dA/dk off by 2%, 1.8% and 1.79%: bngsim converges, to the wrong value.
    _off_by_tolerance(monkeypatch, (2e-2, 1.8e-2, 1.79e-2))
    v = _verdict(_decay())
    assert v["status"] == "diff" and v["confirmed_tighter"] is True, v


def test_a_gap_that_neither_goes_nor_holds_converged_is_not_settled(monkeypatch, engine):
    # dA/dk off by 4%, 3% and 2.8%: still moving a decade tighter, and the gap
    # there neither within its move nor halved.
    _off_by_tolerance(monkeypatch, (4e-2, 3e-2, 2.8e-2))
    rep = _decay().check([NAME])
    (v,) = rep["checks"]
    assert v["status"] == "diff" and v["confirmed_tighter"] is None, v
    assert v["diff_not_converged"] is False
    assert "a decade tighter does not settle it" in v["note"]
    assert "did not settle whose it is" in rep["next"]


def test_a_gap_that_shrinks_to_half_a_decade_tighter_is_the_tolerances(monkeypatch, engine):
    # dA/dk off by 4%, 1.5% and 1.45%: it fails a decade tighter too, where
    # bngsim converges, but its gap is under half what it was.
    _off_by_tolerance(monkeypatch, (4e-2, 1.5e-2, 1.45e-2))
    v = _verdict(_decay())
    assert v["status"] == "diff" and v["confirmed_tighter"] is False, v
    assert v["diff_not_converged"] is True


def test_one_series_the_tolerances_and_one_not_settled_is_not_settled(
    tmp_path, monkeypatch, engine
):
    # dA/dk off in the run alone (the tolerance's); dB/dk off by 4%, 3% and
    # 2.8% (not settled): the diff is not the tolerance's alone.
    engine(_ClosedForm({"A": A0, "B": 0.1}))
    _off_by_tolerance(monkeypatch, {0: (5e-3, 0.0, 0.0), 1: (4e-2, 3e-2, 2.8e-2)})
    v = _verdict(_decay(_two(tmp_path)))
    assert v["status"] == "diff" and v["confirmed_tighter"] is None, v
    assert v["diff_not_converged"] is False


def test_a_series_amici_does_not_converge_a_decade_tighter_is_not_settled(monkeypatch, engine):
    # bngsim's dA/dk twice the truth in every solve; AMICI exact at the run's
    # tolerance and at a tenth of it, and 0.5% off at a hundredth, so no
    # reference a decade tighter: the diff is not the tolerance's.
    fake = _ClosedForm({"A": A0})
    fake.edit = lambda x, sx: (x, sx * (1 + (5e-3 if len(fake.calls) == 3 else 0.0)))
    engine(fake)
    _loader_moves_k_twice(monkeypatch)
    rep = _decay().check([NAME])
    (v,) = rep["checks"]
    assert v["status"] == "diff" and v["confirmed_tighter"] is None, v
    assert v["diff_not_converged"] is False
    assert "still moves there, in bngsim or in AMICI" in v["note"]


def test_a_state_still_moving_a_decade_tighter_is_not_settled(tmp_path, monkeypatch, engine):
    # A's state off by 10%, 9.5% and 9.3%: past ten times its move at both
    # levels, its gap not halved, and bngsim still moving it a decade tighter.
    engine(_ClosedForm({"A": A0, "B": 0.1}))
    _off_by_tolerance(monkeypatch, (0.1, 0.095, 0.093), row=0, states=True)
    v = _verdict(_decay(_two(tmp_path)))
    assert v["status"] == "diff" and v["state_diff"] is True, v
    assert v["confirmed_tighter"] is None


def test_a_state_amici_still_moves_a_decade_tighter_is_not_settled(engine):
    # bngsim right; AMICI's A off by 5%, 5% and 5.4% at the run's tolerance, a
    # tenth and a hundredth: the gap holds, but AMICI moves 0.4% between its
    # two tighter runs, so it is not the reading's.
    def amici_off(*offs):
        fake = _ClosedForm({"A": A0})
        fake.edit = lambda x, sx: (x * (1 + offs[min(len(fake.calls), 3) - 1]), sx)
        engine(fake)

    amici_off(5e-2, 5e-2, 5.4e-2)
    rep = _decay().check([NAME])
    (v,) = rep["checks"]
    assert v["status"] == "diff" and v["state_diff"] is True, v
    assert v["confirmed_tighter"] is None
    assert "Report it" not in rep["next"]
    # AMICI's runs at a tenth and a hundredth agreeing, the gap is the reading's,
    # in the states alone.
    amici_off(5e-2, 5e-2, 5e-2)
    v = _verdict(_decay())
    assert v["status"] == "diff" and v["confirmed_tighter"] is True, v
    assert v["confirmed_in"] == ["states"]


def test_a_species_bngsim_moves_a_decade_tighter_keeps_that_move_as_drift(
    tmp_path, monkeypatch, engine
):
    # B, a thousand times A, off by 4e-3 of its peak at the run's tolerance and
    # by 1e-3 at a tenth and a hundredth: not converged at the run's tolerance,
    # and within ten times its own move of AMICI.
    engine(_ClosedForm({"A": 0.1, "B": 100.0}))
    _off_by_tolerance(monkeypatch, (4e-3, 1e-3, 1e-3), row=1, states=True)
    v = _verdict(_decay(_two(tmp_path, a=0.1, b=100.0)))
    assert v["status"] == "pass" and v["state_diff"] is False, v


def test_a_species_neither_engine_resolves_is_judged_on_the_runs_whole_scale(
    tmp_path, monkeypatch, engine
):
    # C within 100 of its atol of zero in both engines, 99 of it above zero in
    # bngsim and below in AMICI: noise beside A, not a finding.
    r = _decay(_two(tmp_path, b=1e-12))
    atol = float(_check._Context(r, r.record, None).atols[1])
    path = _two(tmp_path, b=99 * atol)
    engine(_ClosedForm({"A": A0, "B": -99 * atol}))
    v = _verdict(_decay(path))
    assert v["status"] == "pass" and v["state_diff"] is False, v


def test_a_series_amici_converges_keeps_its_reference_beside_one_that_goes_deeper(
    tmp_path, engine
):
    # AMICI moves 1% on dB/dk between the run's tolerance and a tenth, so that
    # series is judged against its run at a hundredth; dA/dk keeps AMICI at a
    # tenth, which is exact, where the run at a hundredth is 5e-4 off. bngsim's
    # dA/dk 2e-3 off in the run alone is then a diff (the tolerance's): against
    # the run at a hundredth, AMICI's move there would have forgiven it.
    fake = _ClosedForm({"A": A0, "B": 0.1})

    def edit(x, sx):
        sx = sx.copy()
        n = len(fake.calls)
        if n == 1:
            sx[:, 1, :] *= 1 + 1e-2
        elif n >= 3:
            sx[:, 0, :] *= 1 + 5e-4
        return x, sx

    fake.edit = edit
    engine(fake)
    v = _verdict(_scaled(_decay(_two(tmp_path)), 0, 1 + 2e-3, row=0))
    assert v["status"] == "diff" and v["n_judged_deeper"] == 1, v
    assert v["worst_column"] == "dA/dk" and v["diff_not_converged"] is True

    # dA/dk keeps AMICI's own move (9e-4, at the run's tolerance) as its drift,
    # which forgives a 5e-3 error in the run alone; the states keep AMICI at a
    # tenth as their reference, though its run at a hundredth is 2% off.
    fake = _ClosedForm({"A": A0, "B": 0.1})

    def edit2(x, sx):
        sx = sx.copy()
        n = len(fake.calls)
        if n == 1:
            sx[:, 0, :] *= 1 + 9e-4
            sx[:, 1, :] *= 1 + 1e-2
        elif n >= 3:
            x = x * (1 + 2e-2)
        return x, sx

    fake.edit = edit2
    engine(fake)
    v = _verdict(_scaled(_decay(_two(tmp_path)), 0, 1 + 5e-3, row=0))
    assert v["status"] == "pass" and v["n_judged_deeper"] == 1, v
    assert v["state_margin"] < 0.01


def test_a_series_a_floor_holds_is_judged_with_its_move(tmp_path, monkeypatch, engine):
    # dB/dk off by +2e-3 of its peak at the run's tolerance, -2e-3 a decade
    # tighter and +2e-3 two: an error that does not shrink, and at A = 1e12
    # 18 of dB/dk's floor (the column's roundoff), which the tolerance tier
    # takes for a floor's and passes, as the quotient does.
    path = _write_sbml(
        tmp_path / "two.xml",
        species=[("A", 1e12, False), ("B", 1.0, False)],
        params={"k": K0},
        reactions=[("J1", ["A"], [], "k*A", {}), ("J2", ["B"], [], "k*B", {})],
    )
    engine(_ClosedForm({"A": 1e12, "B": 1.0}))
    _off_by_tolerance(monkeypatch, (2e-3, -2e-3, 2e-3), row=1)
    by = _by_name(_decay(path).check(["sensitivity", NAME]))
    assert by["sensitivity"]["status"] == "pass" and by["sensitivity"]["n_floor_held"] == 1
    v = by[NAME]
    assert v["status"] == "pass" and v["floor_held"] == ["dB/dk"], v
    assert v["not_converged"] == [] and v["n_not_converged"] == 0
    assert "no drift of their own" not in v["note"]

    def amici_moves_b(*offs):
        """AMICI's dB/dk off by *offs* at the run's tolerance, a tenth and a
        hundredth of it."""
        fake = _ClosedForm({"A": 1e12, "B": 1.0})

        def edit(x, sx):
            sx = sx.copy()
            sx[:, 1, :] *= 1 + offs[min(len(fake.calls), 3) - 1]
            return x, sx

        fake.edit = edit
        return engine(fake)

    # Judged against AMICI at a hundredth, it keeps its move there too; with
    # no reference at either, it is not judged, and not named as judged.
    amici_moves_b(1e-2, 0.0, 0.0)
    v = _verdict(_decay(path))
    assert v["status"] == "pass" and v["floor_held"] == ["dB/dk"], v
    assert v["n_judged_deeper"] == 1 and v["no_reference"] == []
    amici_moves_b(1e-2, 5e-3, 0.0)
    v = _verdict(_decay(path))
    assert v["status"] == "pass" and v["floor_held"] == [], v
    assert v["n_judged_deeper"] == 0 and v["no_reference"] == ["dB/dk"]
    assert [c["name"] for c in v["columns"]] == ["k"]


def test_a_gap_not_finite_a_decade_tighter_is_not_the_readings(tmp_path, monkeypatch, engine):
    # dA/dk2 is 0 (k2 moves nothing). bngsim gives it as 1000 of its floors at
    # the run's tolerance, and as one floor with a value not finite at one
    # time a decade tighter, where neither engine resolves it: a finding, but
    # not one a decade tighter settles.
    path = _write_sbml(
        tmp_path / "idle.xml",
        species=[("A", A0, False)],
        params={"k": K0, "k2": 1.0},
        reactions=[("J1", ["A"], [], "k*A", {})],
    )
    engine(_ClosedForm({"A": A0}, free={"amici_k": K0, "k2": 1.0}))
    r = _decay(path, params=["k", "k2"])
    floor = float(_check_sensitivity._Columns(_check._Context(r, r.record, None)).atol[0, 1])
    real = Simulator.run
    base = r.record["run"]["rtol"]

    def run(self, *a, **kw):
        out = real(self, *a, **kw)
        if not len(out._sensitivity_params):
            return out
        out = copy.copy(out)
        sens = np.asarray(out._sensitivities, dtype=float).copy()
        if (kw.get("rtol") or base) > base / 5:
            sens[1:, 0, 1] = 1000 * floor
        else:
            sens[1:, 0, 1] = floor
            sens[5, 0, 1] = np.nan
        out._sensitivities = sens
        return out

    monkeypatch.setattr(Simulator, "run", run)
    v = _verdict(_decay(path, params=["k", "k2"]))
    assert v["status"] == "diff" and v["worst_column"] == "dA/dk2", v
    assert v["confirmed_tighter"] is None
    assert "the reading's, not the tolerance's" not in v["note"]


def test_a_diff_that_cannot_be_compared_tighter_says_so(engine):
    fake = engine(_ClosedForm({"A": A0}))
    real = fake.simulate

    def simulate(ids, t0, times, **kw):
        if len(fake.calls) == 2:
            fake.calls.append(dict(kw, ids=list(ids), t0=t0))
            return "status -1 (AMICI_TOO_MUCH_WORK)", np.empty((0, 0)), np.empty((0, 0, 0))
        return real(ids, t0, times, **kw)

    fake.simulate = simulate
    rep = _scaled(_decay(), 0, 1.5).check([NAME])
    (v,) = rep["checks"]
    assert v["status"] == "diff" and v["confirmed_tighter"] is None, v
    assert "a decade tighter does not settle it (AMICI could not run it" in v["note"]
    assert "a tighter comparison did not settle whose it is" in rep["next"]


def test_an_exception_from_amici_is_a_skip(engine):
    fake = engine(_ClosedForm({"A": A0}))

    def simulate(*a, **kw):
        raise RuntimeError("AMICI's solver setter failed")

    fake.simulate = simulate
    v = _verdict(_decay())
    assert v["status"] == "skip" and "RuntimeError: AMICI's solver setter failed" in v["note"]


def test_the_states_reference_is_amicis_tighter_run_too(monkeypatch, engine):
    # bngsim's A off by 1.05% in every solve; AMICI's A off by 0.1% at the
    # run's tolerance, the same way, and exact at a tenth of it. Against the
    # tighter run the gap is 1.05 times ten times AMICI's move: a diff.
    real = Simulator.run

    def run(self, *a, **kw):
        out = copy.copy(real(self, *a, **kw))
        out._species = np.asarray(out._species, dtype=float) * (1 + 1.05e-2)
        return out

    monkeypatch.setattr(Simulator, "run", run)
    fake = engine(_ClosedForm({"A": A0}))
    fake.loose_state_error = 1e-3
    v = _verdict(_decay())
    assert v["status"] == "diff" and v["state_diff"] is True, v
    assert 1.0 < v["state_margin"] < 1.1, v


def test_the_looser_runs_move_widens_a_species_drift(monkeypatch, engine):
    # AMICI's A off by 5e-4, past what the tighter run's move allows, and
    # within ten times half A's move at twice the tolerance.
    def off(x, sx):
        return x * (1 + 5e-4), sx

    engine(_ClosedForm({"A": A0}, edit=off))
    r = _decay()
    assert _verdict(r)["state_diff"] is True
    real = Result.rerun

    def rerun(self, **changes):
        out = real(self, **changes)
        if changes.get("rtol", 0) > self.record["run"]["rtol"]:
            out = copy.copy(out)
            out._species = np.asarray(out._species, dtype=float) * (1 + 2e-4)
        return out

    monkeypatch.setattr(Result, "rerun", rerun)
    v = _verdict(r)
    assert v["state_diff"] is False, v


def test_a_value_amicis_reference_run_gives_as_not_finite_is_a_skip(engine):
    fake = engine(_ClosedForm({"A": A0}))
    fake.nan_in_reference = True
    v = _verdict(_decay())
    assert v["status"] == "skip" and "not finite" in v["note"], v


def test_a_species_not_converged_is_judged_on_the_runs_whole_scale(tmp_path, monkeypatch, engine):
    # B is a thousandth of A. Its tighter run moves by 1% of it, so the run
    # does not converge B; AMICI's B, 0.5% off, is judged on the run's whole
    # scale, A's, as every path judges such a species, and is no finding.
    path = _write_sbml(
        tmp_path / "two.xml",
        species=[("A", A0, False), ("B", 0.1, False)],
        params={"k": K0},
        reactions=[("J1", ["A"], [], "k*A", {}), ("J2", ["B"], [], "k*B", {})],
    )
    real = Result.rerun

    def rerun(self, **changes):
        out = real(self, **changes)
        if changes.get("rtol", 1.0) < self.record["run"]["rtol"]:
            out = copy.copy(out)
            x = np.asarray(out._species, dtype=float).copy()
            x[:, 1] *= 1.01
            out._species = x
        return out

    monkeypatch.setattr(Result, "rerun", rerun)

    def off(x, sx):
        x = x.copy()
        x[:, 1] *= 1.005
        return x, sx

    engine(_ClosedForm({"A": A0, "B": 0.1}, edit=off))
    rep = _decay(path).check([NAME])
    (v,) = rep["checks"]
    assert v["status"] == "pass" and v["state_diff"] is False, v
    # At rtol 1e-4, AMICI's B 50% off: within the whole scale's allowance,
    # past B's own.

    def far(x, sx):
        x = x.copy()
        x[:, 1] *= 1.5
        return x, sx

    engine(_ClosedForm({"A": A0, "B": 0.1}, edit=far))
    v = _verdict(_decay(path, rtol=1e-4))
    assert v["state_diff"] is False, v


def test_a_species_wrong_in_every_solve_is_the_readings_though_not_converged(
    tmp_path, monkeypatch, engine
):
    # B is a thousandth of A, and the run does not converge it (its tighter
    # run moves by 1%). B 20% off in every solve, the tighter run's too, is
    # the reading's.
    path = _write_sbml(
        tmp_path / "two.xml",
        species=[("A", A0, False), ("B", 0.1, False)],
        params={"k": K0},
        reactions=[("J1", ["A"], [], "k*A", {}), ("J2", ["B"], [], "k*B", {})],
    )
    real_rerun = Result.rerun

    def rerun(self, **changes):
        out = real_rerun(self, **changes)
        if changes.get("rtol", 1.0) < self.record["run"]["rtol"]:
            out = copy.copy(out)
            x = np.asarray(out._species, dtype=float).copy()
            x[:, 1] *= 1.01
            out._species = x
        return out

    def b_off(r, factor):
        out = copy.copy(r)
        x = np.asarray(out._species, dtype=float).copy()
        x[:, 1] *= factor
        out._species = x
        return out

    monkeypatch.setattr(Result, "rerun", rerun)
    engine(_ClosedForm({"A": A0, "B": 0.1}))
    real_run = Simulator.run
    monkeypatch.setattr(
        Simulator, "run", lambda self, *a, **kw: b_off(real_run(self, *a, **kw), 1.2)
    )
    v = _verdict(_decay(path))
    assert v["status"] == "diff" and v["state_diff"] is True, v
    assert v["diff_not_converged"] is False


def test_a_series_wrong_in_every_solve_is_the_readings_though_not_converged(monkeypatch, engine):
    # dA/dk twice the truth in every solve, at a tolerance where the series
    # is not converged either: bngsim's tighter run is as far from AMICI, so
    # the diff is not the tolerance's.
    _loader_moves_k_twice(monkeypatch)
    rep = _decay(rtol=1e-3).check([NAME])
    (v,) = rep["checks"]
    assert v["status"] == "diff" and v["diff_not_converged"] is False, v
    assert "Report it" in rep["next"]


def test_amicis_own_move_widens_the_states_allowance_too(monkeypatch, engine):
    real = Simulator.run

    def run(self, *a, **kw):
        out = copy.copy(real(self, *a, **kw))
        out._species = np.asarray(out._species, dtype=float) * (1 + 1e-4)
        return out

    monkeypatch.setattr(Simulator, "run", run)
    v = _verdict(_decay())
    assert v["status"] == "diff" and v["state_diff"] is True, v
    fake = engine(_ClosedForm({"A": A0}))
    fake.loose_state_error = 1e-4
    v = _verdict(_decay())
    assert v["status"] == "pass", v


def test_amici_failing_at_the_tighter_tolerance_is_a_skip(engine):
    engine(_ClosedForm({"A": A0}, fail="tight"))
    v = _verdict(_decay())
    assert v["status"] == "skip" and "at 1/10 of the run's tolerance" in v["note"], v


def test_amici_starts_where_the_run_starts(engine):
    model = Model.load(str(examples.path("decay", format="sbml")))
    r = Simulator(model, method="ode", sensitivity_params=["k"]).run(t_span=(2, 7), n_points=6)
    fake = engine(_ClosedForm({"A": A0}))
    _verdict(r)
    assert fake.asked["t0"] == 2.0 and all(c["t0"] == 2.0 for c in fake.calls)


def test_an_antimony_model_is_read_as_its_sbml(engine):
    pytest.importorskip("antimony")
    model = Model.load(str(examples.path("decay", format="antimony")))
    r = Simulator(model, method="ode", sensitivity_params=["k"]).run(t_span=(0, 10), n_points=11)
    v = _verdict(r)
    assert v["status"] == "pass", v


def test_a_local_parameter_beside_a_global_of_its_amici_name_is_not_judged(tmp_path, engine):
    # J2's local kl is AMICI's J2_kl, unless the file has a global J2_kl: then
    # the global keeps the name, and the local is J2_kl_1.
    path = _write_sbml(
        tmp_path / "collide.xml",
        species=[("A", A0, False), ("B", 1.0, False)],
        params={"k": K0, "J2_kl": 0.7},
        reactions=[
            ("J1", ["A"], [], "k*A", {}),
            ("J2", ["B"], [], "kl*B", {"kl": 0.2}),
            ("J3", ["B"], [], "J2_kl*B", {}),
        ],
    )
    model = Model.load(str(path))
    r = Simulator(model, method="ode", sensitivity_params=["_lp_J2_kl"]).run(
        t_span=(0, 5), n_points=6
    )
    engine(_ClosedForm({"A": A0, "B": 1.0}, free={"k": K0, "J2_kl": 0.7, "J2_kl_1": 0.2}))
    v = _verdict(r)
    assert v["status"] == "skip" and "no column AMICI can give" in v["note"], v
    assert "global parameter J2_kl as well" in v["note"]
    r = Simulator(Model.load(str(path)), method="ode", sensitivity_params=["J2_kl", "k"]).run(
        t_span=(0, 5), n_points=6
    )
    engine(_ClosedForm({"A": A0, "B": 1.0}, free={"amici_k": K0, "J2_kl": 0.7, "J2_kl_1": 0.2}))
    v = _verdict(r)
    assert v["not_judged"] == {
        "J2_kl": "a reaction's local parameter has its name in AMICI's naming too"
    }, v
    # Two of the run's columns with one id in the file: neither is judged.
    r = Simulator(
        Model.load(str(path)), method="ode", sensitivity_params=["_lp_J2_kl", "J2_kl", "k"]
    ).run(t_span=(0, 5), n_points=6)
    v = _verdict(r)
    reason = "another of the run's parameters has its id in the file"
    assert v["not_judged"] == {"_lp_J2_kl": reason, "J2_kl": reason}, v


def test_a_local_parameter_the_loader_renamed_is_judged_under_amicis_name(tmp_path, engine):
    # The file's global _lp_J2_kl is spelled like the loader's name for J2's
    # local kl, so the local is held as _lp_J2_kl_1 (issue #1520). Each is
    # judged, and AMICI is asked for each by its own name: the local as
    # J2_kl, the global by its id.
    path = _write_sbml(
        tmp_path / "made.xml",
        species=[("A", A0, False), ("B", 1.0, False)],
        params={"k": K0, "_lp_J2_kl": 0.7},
        reactions=[
            ("J1", ["A"], [], "k*A", {}),
            ("J2", ["B"], [], "kl*B", {"kl": 0.2}),
            ("J3", ["B"], [], "_lp_J2_kl*B", {}),
        ],
    )
    model = Model.load(str(path))
    assert {"_lp_J2_kl", "_lp_J2_kl_1"} <= set(model.param_names)
    r = Simulator(model, method="ode", sensitivity_params=["k", "_lp_J2_kl_1", "_lp_J2_kl"]).run(
        t_span=(0, 5), n_points=6
    )
    fake = engine(
        _ClosedForm({"A": A0, "B": 1.0}, free={"amici_k": K0, "J2_kl": 0.2, "_lp_J2_kl": 0.7})
    )
    v = _verdict(r)
    assert v["not_judged"] == {}, v
    assert fake.asked["ids"] == ["amici_k", "J2_kl", "_lp_J2_kl"]
    # A global spelled like AMICI's name for a local (reaction _lp_J4's kl is
    # AMICI's _lp_J4_kl) is not judged, whatever its first letters: it is no
    # local of the loader's, which holds that one as _lp__lp_J4_kl.
    path = _write_sbml(
        tmp_path / "amici_name.xml",
        species=[("A", A0, False), ("B", 1.0, False)],
        params={"k": K0, "_lp_J4_kl": 0.7},
        reactions=[
            ("J1", ["A"], [], "k*A", {}),
            ("_lp_J4", ["B"], [], "kl*B", {"kl": 0.2}),
            ("J3", ["B"], [], "_lp_J4_kl*B", {}),
        ],
    )
    model = Model.load(str(path))
    assert "_lp__lp_J4_kl" in model.param_names
    r = Simulator(model, method="ode", sensitivity_params=["k", "_lp_J4_kl"]).run(
        t_span=(0, 5), n_points=6
    )
    engine(_ClosedForm({"A": A0, "B": 1.0}))
    v = _verdict(r)
    assert v["not_judged"] == {
        "_lp_J4_kl": "a reaction's local parameter has its name in AMICI's naming too"
    }, v


def test_a_column_the_run_gives_as_zero_is_judged_on_amicis_scale(engine):
    v = _verdict(_scaled(_decay(), 0, 0.0))
    assert v["status"] == "diff" and v["margin"] > 100, v
    # Off by the whole of AMICI's peak, not by nothing on bngsim's.
    assert v["value"] == pytest.approx(1.0, rel=1e-6)


def test_the_looser_runs_move_widens_a_series_drift(monkeypatch, engine):
    # AMICI off by 5e-4 of the series: past what the tighter run's move
    # allows, and within ten times half the move at twice the tolerance.
    def off(x, sx):
        return x, sx * (1 + 5e-4)

    engine(_ClosedForm({"A": A0}, edit=off))
    r = _decay()
    assert _verdict(r)["status"] == "diff"
    real = Result.rerun

    def rerun(self, **changes):
        out = real(self, **changes)
        if changes.get("rtol", 0) > self.record["run"]["rtol"]:
            out = _scaled(out, 0, 1 + 2e-4)
        return out

    monkeypatch.setattr(Result, "rerun", rerun)
    v = _verdict(r)
    assert v["status"] == "pass" and v["margin"] > 0.1, v
    # A looser run that is far off itself widens a series by no more than a
    # thousandth of its peak: AMICI off by 5% is still a finding.

    def far(x, sx):
        return x, sx * 1.05

    engine(_ClosedForm({"A": A0}, edit=far))

    def rerun_far(self, **changes):
        out = real(self, **changes)
        if changes.get("rtol", 0) > self.record["run"]["rtol"]:
            out = _scaled(out, 0, 1.1)
        return out

    monkeypatch.setattr(Result, "rerun", rerun_far)
    assert _verdict(r)["status"] == "diff"


def test_a_small_series_beside_a_large_one_is_judged_on_its_own_peak(tmp_path, engine):
    path = _write_sbml(
        tmp_path / "two.xml",
        species=[("A", A0, False), ("B", 0.1, False)],
        params={"k": K0},
        reactions=[("J1", ["A"], [], "k*A", {}), ("J2", ["B"], [], "k*B", {})],
    )
    engine(_ClosedForm({"A": A0, "B": 0.1}))
    r = _decay(path)
    assert _verdict(r)["status"] == "pass"
    # dB/dk is a thousandth of dA/dk: off by 1% there is far under the
    # largest series' scale, and still a finding.
    v = _verdict(_scaled(r, 0, 1.01, row=1))
    assert v["status"] == "diff" and v["worst_column"] == "dB/dk", v


def test_noise_near_zero_is_judged_on_its_columns_scale(tmp_path, monkeypatch, engine):
    # B is held at 0.1 and k moves nothing of it: the true dB/dk is 0.
    path = _write_sbml(
        tmp_path / "held.xml",
        species=[("A", A0, False), ("B", 0.1, False)],
        params={"k": K0},
        reactions=[("J1", ["A"], [], "k*A", {})],
    )
    r = _decay(path)
    assert np.abs(np.asarray(r.sensitivities)[:, 1, 0]).max() == 0.0
    cols = _check_sensitivity._Columns(_check._Context(r, r.record, None))
    floor = float(cols.atol[1, 0])

    def amici_says(value):
        def edit(x, sx):
            x, sx = x.copy(), sx.copy()
            x[:, 1], sx[:, 1, 0] = 0.1, value
            return x, sx

        return edit

    # Each engine's noise within 100 of the series' tolerances of zero, on
    # opposite sides: 160 tolerances apart, past what the series' own scale
    # allows, and no finding on its column's.
    real = Simulator.run

    def run(self, *a, **kw):
        out = real(self, *a, **kw)
        if len(out._sensitivity_params) and out._sensitivities.shape[1] == 2:
            out = copy.copy(out)
            s = np.asarray(out._sensitivities, dtype=float).copy()
            s[:, 1, 0] = -80.0 * floor
            out._sensitivities = s
        return out

    monkeypatch.setattr(Simulator, "run", run)
    noisy = _decay(path)
    engine(_ClosedForm({"A": A0, "B": 0.1}, edit=amici_says(80.0 * floor)))
    v = _verdict(noisy)
    assert v["status"] == "pass", v
    assert v["not_resolved"] == ["dB/dk"] and v["n_not_resolved"] == 1
    # A series neither engine resolves has no scale to read its move on: it
    # is not counted as one not converged, however it moves.

    def run_moving(self, *a, **kw):
        out = real(self, *a, **kw)
        if len(out._sensitivity_params) and out._sensitivities.shape[1] == 2:
            out = copy.copy(out)
            s = np.asarray(out._sensitivities, dtype=float).copy()
            s[:, 1, 0] = (-80.0 if kw.get("rtol") is None else -20.0) * floor
            out._sensitivities = s
        return out

    monkeypatch.setattr(Simulator, "run", run_moving)
    v = _verdict(_decay(path))
    assert v["status"] == "pass" and v["n_not_converged"] == 0, v
    monkeypatch.setattr(Simulator, "run", run)
    # Nor is AMICI's own move there named as wide: a series neither engine
    # resolves has no peak to read it on.
    fake = engine(_ClosedForm({"A": A0, "B": 0.1}, edit=amici_says(0.0)))
    fake.loose_edit = amici_says(50.0 * floor)
    v = _verdict(noisy)
    assert v["status"] == "pass" and v["no_reference"] == [], v
    monkeypatch.setattr(Simulator, "run", real)
    # A value AMICI resolves where the run gives 0 is a finding, however small
    # beside the column's largest series: a dependency the loader dropped.
    engine(_ClosedForm({"A": A0, "B": 0.1}, edit=amici_says(1e-4)))
    v = _verdict(r)
    assert v["status"] == "diff" and v["worst_column"] == "dB/dk", v
    assert v["not_resolved"] == []


def test_a_series_dropped_in_every_solve_is_judged_on_amicis_scale(tmp_path, monkeypatch, engine):
    # dB/dk is a thousandth of dA/dk, and every bngsim solve gives it as 0.
    path = _write_sbml(
        tmp_path / "two.xml",
        species=[("A", A0, False), ("B", 0.1, False)],
        params={"k": K0},
        reactions=[("J1", ["A"], [], "k*A", {}), ("J2", ["B"], [], "k*B", {})],
    )
    engine(_ClosedForm({"A": A0, "B": 0.1}))
    real = Simulator.run

    def run(self, *a, **kw):
        out = real(self, *a, **kw)
        return _scaled(out, 0, 0.0, row=1) if len(out._sensitivity_params) else out

    monkeypatch.setattr(Simulator, "run", run)
    for rtol in (1e-8, 1e-6, 1e-4):
        v = _verdict(_decay(path, rtol=rtol))
        assert v["status"] == "diff" and v["worst_column"] == "dB/dk", (rtol, v)
    # Dropped in the run alone, the tighter run's move is the whole series:
    # read on AMICI's peak, it is no drift to forgive the drop with.
    monkeypatch.setattr(Simulator, "run", real)
    for rtol in (1e-8, 1e-6, 1e-4):
        v = _verdict(_scaled(_decay(path, rtol=rtol), 0, 0.0, row=1))
        assert v["status"] == "diff" and v["worst_column"] == "dB/dk", (rtol, v)
        assert v["diff_not_converged"] is True


def test_a_state_amici_disagrees_on_is_a_finding_about_the_trajectory(engine):
    def off(x, sx):
        return x * 1.01, sx

    engine(_ClosedForm({"A": A0}, edit=off))
    rep = _decay().check([NAME])
    (v,) = rep["checks"]
    assert v["status"] == "diff" and v["state_diff"] is True and v["state_margin"] > 1
    assert v["worst_column"] == "A" and v["margin"] <= 1.0
    assert "the states disagree" in v["note"]
    assert "disagree on this model's trajectory" in rep["next"]


def test_a_value_the_run_gives_as_not_finite_is_a_finding_and_amicis_a_skip(engine):
    bad = _decay()
    s = np.asarray(bad._sensitivities, dtype=float).copy()
    s[3, 0, 0] = np.nan
    bad._sensitivities = s
    v = _verdict(bad)
    assert v["status"] == "diff" and v["margin"] > 1e300, v
    assert "1 series not finite in the run where AMICI's are" in v["note"]
    assert "1.8e+308" not in v["note"]

    def nan(x, sx):
        sx = sx.copy()
        sx[3, 0, 0] = np.nan
        return x, sx

    engine(_ClosedForm({"A": A0}, edit=nan))
    v = _verdict(_decay())
    assert v["status"] == "skip" and "not finite" in v["note"]


def test_a_series_not_converged_at_the_runs_tolerance_gets_no_drift(tmp_path, monkeypatch, engine):
    path = _write_sbml(
        tmp_path / "two.xml",
        species=[("A", A0, False), ("B", 0.1, False)],
        params={"k": K0},
        reactions=[("J1", ["A"], [], "k*A", {}), ("J2", ["B"], [], "k*B", {})],
    )
    engine(_ClosedForm({"A": A0, "B": 0.1}))
    r = _decay(path)
    assert _verdict(r)["status"] == "pass"
    # dB/dk 50% off in the run alone: its move at the tighter tolerance is its
    # whole error, a drift that, kept, would forgive the very error it is.
    rep = _scaled(r, 0, 1.5, row=1).check([NAME])
    (v,) = rep["checks"]
    assert v["status"] == "diff" and v["worst_column"] == "dB/dk", v
    assert v["n_not_converged"] == 1 and v["diff_not_converged"] is True
    assert "not converged at the run's tolerance" in rep["next"]
    # With the trajectory off as well, the diff is not the tolerance's alone.

    def off(x, sx):
        return x * 1.01, sx

    engine(_ClosedForm({"A": A0, "B": 0.1}, edit=off))
    rep = _scaled(r, 0, 1.5, row=1).check([NAME])
    (v,) = rep["checks"]
    assert v["state_diff"] is True and v["diff_not_converged"] is False
    assert "disagree on this model's trajectory" in rep["next"]


def test_a_budget_spent_on_bngsims_reruns_builds_nothing(tmp_path, monkeypatch, engine):
    real = _check._Context._ensure_spread

    def spread_then_spent(self):
        out = real(self)
        self.deadline = 0.0  # the reruns took the whole budget
        return out

    monkeypatch.setattr(_check._Context, "_ensure_spread", spread_then_spent)
    built = []
    monkeypatch.setattr(_check_amici, "build_engine", lambda amici, sbml: built.append(sbml))
    v = _verdict(_decay())
    assert v["status"] == "timeout" and built == [], v
    # The tolerance tier's run at a hundredth, for a series past its bound by
    # about a floor (as in the floor test), is one of them: the budget it
    # spends leaves no build either.
    monkeypatch.undo()
    monkeypatch.setattr(_check_amici, "_import_amici", lambda: SimpleNamespace())
    monkeypatch.setattr(_check_amici, "build_engine", lambda amici, sbml: built.append(sbml))
    path = _write_sbml(
        tmp_path / "two.xml",
        species=[("A", 1e12, False), ("B", 1.0, False)],
        params={"k": K0},
        reactions=[("J1", ["A"], [], "k*A", {}), ("J2", ["B"], [], "k*B", {})],
    )
    _off_by_tolerance(monkeypatch, (2e-3, -2e-3, 2e-3), row=1)
    real_rerun = _check._Context.rerun

    def rerun(self, **changes):
        if changes.get("rtol", 1.0) < self.rtol / 50:
            raise _check._Out
        return real_rerun(self, **changes)

    monkeypatch.setattr(_check._Context, "rerun", rerun)
    v = _verdict(_decay(path))
    assert v["status"] == "timeout" and built == [], v


def test_a_run_with_no_converged_species_judges_nothing_and_builds_nothing(monkeypatch, engine):
    r = _decay(rtol=0.1)
    assert r.check(["tolerance"])["converged"] is False
    built = []
    monkeypatch.setattr(_check_amici, "build_engine", lambda amici, sbml: built.append(sbml))
    v = _verdict(r)
    assert v["status"] == "no_base" and built == [], v


def test_a_load_with_compartment_sizes_is_skipped(tmp_path, engine):
    path = _write_sbml(
        tmp_path / "sized.xml",
        species=[("A", A0, False)],
        params={"k": K0},
        reactions=[("J1", ["A"], [], "k*A", {})],
    )
    m = Model.load(str(path), compartment_sizes={"C": 1.0})
    r = Simulator(m, method="ode", sensitivity_params=["k"]).run(t_span=(0, 10), n_points=11)
    v = _verdict(r)
    assert v["status"] == "skip" and "compartment_sizes=" in v["note"], v


def test_a_row_the_run_refuses_by_design_is_not_judged(tmp_path, engine):
    path = _write_sbml(
        tmp_path / "two.xml",
        species=[("A", A0, False), ("B", 0.1, False)],
        params={"k": K0},
        reactions=[("J1", ["A"], [], "k*A", {}), ("J2", ["B"], [], "k*B", {})],
    )
    r = copy.copy(_decay(path))
    s = np.asarray(r._sensitivities, dtype=float).copy()
    s[:, 1, :] = np.nan
    r._sensitivities = s
    r._ar_sens_refused = frozenset({"B"})
    # AMICI gives B's sensitivity, far from anything: it is not judged.

    def far(x, sx):
        sx = sx.copy()
        sx[:, 1, 0] = 1e6
        return x, sx

    engine(_ClosedForm({"A": A0, "B": 0.1}, edit=far))
    v = _verdict(r)
    assert v["status"] == "pass" and v["n_refused"] == 1, v
    assert "1 series not finite in the run by design, not judged" in v["note"]


def test_amicis_failures_are_skips_not_findings(engine):
    engine(_ClosedForm({"A": A0}, fail="status -1 (AMICI_TOO_MUCH_WORK)"))
    v = _verdict(_decay())
    assert v["status"] == "skip" and "AMICI could not run it" in v["note"]
    assert "TOO_MUCH_WORK" in v["note"]

    def short(x, sx):
        return x[:-1], sx[:-1]

    engine(_ClosedForm({"A": A0}, edit=short))
    v = _verdict(_decay())
    assert v["status"] == "skip" and "AMICI returned" in v["note"], v


# ─── What AMICI names, and what it holds ─────────────────────────────────────


def test_a_compartment_column_is_named_as_one(tmp_path, engine):
    path = _write_sbml(
        tmp_path / "sized.xml",
        species=[("A", A0, False)],
        params={"k": K0},
        reactions=[("J1", ["A"], [], "k*A*C", {})],
        size=2.0,
    )
    r = Simulator(Model.load(str(path)), method="ode", sensitivity_params=["k", "C"]).run(
        t_span=(0, 5), n_points=6
    )
    v = _verdict(r)
    assert v["not_judged"] == {"C": "a compartment's size, which AMICI holds as no free parameter"}
    # A name of bngsim's own (here a rate law in amount per time it names) is
    # no parameter of the file.
    path = _write_sbml(
        tmp_path / "law.xml",
        species=[("A", A0, False)],
        params={"k": K0},
        reactions=[("J1", ["A"], [], "k*A", {})],
        size=2.0,
    )
    assert "_rateLaw_J1" in Model.load(str(path)).param_names
    r = Simulator(
        Model.load(str(path)), method="ode", sensitivity_params=["k", "_rateLaw_J1"]
    ).run(t_span=(0, 5), n_points=6)
    v = _verdict(r)
    own = "not a parameter of the file (a name of bngsim's own)"
    assert v["not_judged"] == {"_rateLaw_J1": own}


def test_ids_are_matched_without_guessing():
    file_ids = {"k", "x", "J2_kl", "amici_y"}
    assert _check_amici.amici_ids(["amici_k", "J2_kl", "amici_x", "amici_y"], file_ids) == [
        "k",
        "J2_kl",
        "x",
        "amici_y",  # the file's own id
    ]
    # Two of AMICI's ids that would be one of the file's: neither is matched.
    assert _check_amici.amici_ids(["amici_x", "x"], {"x"}) == [None, None]
    assert _check_amici.bngsim_ids(["_lp_J2_kl", "k1", "J2_kl"]) == [None, "k1", None]
    assert _check_amici.bngsim_ids(["_lp_J2_kl", "k1"]) == ["J2_kl", "k1"]


def test_a_column_amici_has_no_free_parameter_for_is_named(engine):
    engine(_ClosedForm({"A": A0}, free={"other": 1.0}))
    v = _verdict(_decay())
    assert v["status"] == "skip" and "no column AMICI can give" in v["note"]
    assert "AMICI has no free parameter for it" in v["note"]
    engine(_ClosedForm({"A": A0}, free={"amici_k": 0.25}))
    v = _verdict(_decay())
    assert v["status"] == "skip" and "AMICI reads it as 0.25" in v["note"]


@pytest.mark.parametrize("size", [2.0, 1e-6])
def test_an_amount_amici_holds_is_compared_as_a_concentration(tmp_path, engine, size):
    # A held as an amount (hasOnlySubstanceUnits) in a compartment of *size*:
    # AMICI integrates the amount, A0·size·e^{-kt}; bngsim reports A0·e^{-kt}.
    path = _write_sbml(
        tmp_path / "amount.xml",
        species=[("A", A0 * size, True)],
        params={"k": K0},
        reactions=[("J1", ["A"], [], "k*A", {})],
        size=size,
    )
    r = _decay(path)
    assert np.allclose(np.asarray(r.species)[:, 0], A0 * np.exp(-K0 * np.asarray(r.time)))
    fake = engine(_ClosedForm({"A": A0 * size}))
    v = _verdict(r)
    assert v["status"] == "pass" and v["species_not_compared"] == {}, v
    # AMICI is held on its own scale as tight as bngsim holds the
    # concentration: an amount's tolerance is the concentration's times the
    # size, or a small compartment would hold AMICI that many times looser;
    # and in a large one, no looser than the run's own.
    ctx = _check._Context(r, r.record, None)
    cols = _check_sensitivity._Columns(ctx)
    assert fake.asked["atol"] == pytest.approx(float(ctx.atols[0]) * min(size, 1.0))
    assert fake.asked["atol_sens"] == pytest.approx(float(cols.atol[0, 0]) * min(size, 1.0))


def test_an_amount_in_a_compartment_an_initial_assignment_sizes_is_not_compared(tmp_path, engine):
    # The file declares C's size as 1 and sets it to 2 at the start: the
    # declared size is not the size, and no guess is divided by.
    path = _write_sbml(
        tmp_path / "sized.xml",
        species=[("A", A0, True)],
        params={"k": K0, "s": 1.0},
        reactions=[("J1", ["A"], [], "k*A", {})],
        size=1.0,
        initial={"C": "2*s"},
    )
    r = _decay(path)
    assert np.allclose(np.asarray(r.species)[:, 0], 0.5 * A0 * np.exp(-K0 * np.asarray(r.time)))
    engine(_ClosedForm({"A": A0}))
    v = _verdict(r)
    assert v["status"] == "skip" and "no species AMICI integrates is bngsim's" in v["note"], v
    assert "whose size the file does not give as a constant" in v["note"]
    # And one a rule sets.
    path = _write_sbml(
        tmp_path / "ruled.xml",
        species=[("A", A0, True)],
        params={"k": K0, "s": 1.0},
        reactions=[("J1", ["A"], [], "k*A", {})],
        size=1.0,
        rules={"C": "2*s"},
    )
    v = _verdict(_decay(path))
    assert v["status"] == "skip" and "whose size the file does not give" in v["note"], v


def test_a_species_amici_holds_no_state_for_is_named(tmp_path, engine):
    path = _write_sbml(
        tmp_path / "two.xml",
        species=[("A", A0, False), ("B", 0.1, False)],
        params={"k": K0},
        reactions=[("J1", ["A"], [], "k*A", {}), ("J2", ["B"], [], "k*B", {})],
    )
    fake = engine(_ClosedForm({"A": A0}))
    r = _decay(path)
    v = _verdict(r)
    assert v["status"] == "pass"
    assert v["species_not_compared"] == {"B": "no state of AMICI's has its name"}
    assert "1 species not compared" in v["note"]
    # AMICI's tolerances are scalars over every state, compared or not: no
    # looser than the run's smallest, B's here.
    ctx = _check._Context(r, r.record, None)
    cols = _check_sensitivity._Columns(ctx)
    assert cols.atol[1, 0] < cols.atol[0, 0]
    assert fake.asked["atol_sens"] == pytest.approx(float(cols.atol[:, 0].min()))
    assert fake.asked["atol"] == pytest.approx(float(np.min(ctx.atols)))


def test_next_names_what_holds_a_decade_tighter(monkeypatch, engine):
    # dA/dk doubled in every solve, and AMICI's states 1e-3 off at the run's
    # tolerance and a tenth of it but exact at a hundredth: both disagree at
    # the run's tolerance, and only the sensitivities a decade tighter.
    fake = _ClosedForm({"A": A0})
    fake.edit = lambda x, sx: (x * (1 + (1e-3 if len(fake.calls) < 3 else 0.0)), sx)
    engine(fake)
    _loader_moves_k_twice(monkeypatch)
    rep = _decay().check([NAME])
    (v,) = rep["checks"]
    assert v["confirmed_tighter"] is True and v["state_diff"] is True, v
    assert v["confirmed_in"] == ["sensitivities"]
    assert "this model's forward sensitivities, and still do" in rep["next"], rep["next"]


def test_next_names_what_disagrees_where_a_decade_tighter_does_not_settle_it():
    def said(**verdict):
        check = dict(name=NAME, status="diff", confirmed_tighter=None, **verdict)
        return _check._next({"checks": [check]})

    assert "this model's forward sensitivities at the run's" in said(margin=3.0, state_diff=False)
    assert "this model's trajectory at the run's" in said(margin=0.5, state_diff=True)
    both = said(margin=3.0, state_diff=True)
    assert "this model's trajectory and forward sensitivities at the run's" in both
    # A series not finite in the run has no finite margin: a sensitivity diff.
    assert "this model's forward sensitivities at" in said(margin=None, state_diff=False)
    both = said(margin=None, state_diff=True)
    assert "this model's trajectory and forward sensitivities at the run's" in both


def test_the_files_second_reading_shows_no_warning_the_load_gave(tmp_path, monkeypatch):
    pytest.importorskip("antimony")
    from bngsim import _sbml_loader

    path = tmp_path / "stray.ant"
    path.write_text("y = 2;\nmodel m()\n  J1: A -> ; k*A\n  A = 100; k = 0.5\nend\n")
    with pytest.warns(ConversionWarning):
        _sbml_loader.antimony_file_sbml(path)
        model = Model.load(str(path))
    r = Simulator(model, method="ode", sensitivity_params=["k"]).run(t_span=(0, 5), n_points=6)
    ctx = _check._Context(r, r.record, None)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConversionWarning)
        assert _sbml_loader.antimony_file_sbml(path, warn=False)
        assert _check_amici._sbml_text(str(path), "antimony", None)[0]
        run = _check.file_run(ctx, "second_engine", "libRoadRunner")
        assert isinstance(run, _check.FileRun)
    # second_engine asks the same of its reading.
    asked = []
    real = _sbml_loader.antimony_file_sbml

    def spy(p, **kw):
        asked.append(kw)
        return real(p, **kw)

    monkeypatch.setattr(_sbml_loader, "antimony_file_sbml", spy)
    pytest.importorskip("roadrunner")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConversionWarning)  # the reruns' own loads
        r.check(["second_engine"])
    # (The reruns' loads read it through the same helper, and warn.)
    assert [kw for kw in asked if kw] == [{"warn": False}]


def test_loading_an_antimony_file_leaves_the_warning_registry_alone(tmp_path):
    # A warning shown once from a line is not shown again there after a load:
    # the load's reading enters no catch_warnings() (the re-read's does).
    pytest.importorskip("antimony")
    path = tmp_path / "stray.ant"
    path.write_text("y = 2;\nmodel m()\n  J1: A -> ; k*A\n  A = 100; k = 0.5\nend\n")

    def once():
        warnings.warn("unrelated", UserWarning, stacklevel=1)

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("default")
        for _ in range(3):
            once()
            Model.load(str(path))
    assert [type(w.message) for w in seen].count(UserWarning) == 1, seen
    assert [type(w.message) for w in seen].count(ConversionWarning) == 1, seen
    # A re-read silences the warning for itself alone.
    from bngsim import _sbml_loader

    before = list(warnings.filters)
    _sbml_loader.antimony_file_sbml(path, warn=False)
    assert warnings.filters == before


def test_the_sbml_texts_failures_are_named(tmp_path, monkeypatch):
    path = tmp_path / "none.xml"
    path.write_text('<?xml version="1.0" encoding="UTF-8"?>\n<a/>\n')
    assert _check_amici._sbml_text(str(path), "sbml", None) == (
        None,
        "libSBML read no model from the file",
    )
    bad = tmp_path / "bad.ant"
    bad.write_text("model m()\n  J1: A -> ; k*\nend\n")
    sbml, why = _check_amici._sbml_text(str(bad), "antimony", None)
    assert sbml is None and why.startswith("Antimony could not read the model again: "), why
    from bngsim import _sbml_loader

    def missing():
        raise ImportError("No module named 'antimony'")

    monkeypatch.setattr(_sbml_loader, "_import_antimony", missing)
    assert _check_amici._sbml_text(str(bad), "antimony", None) == (
        None,
        "Antimony is not installed, so the model cannot be read again as SBML",
    )


def test_a_state_diff_with_no_series_judged_is_a_diff(engine):
    # AMICI moves 10% and then 5% on dA/dk (no reference at either), and its
    # state is 5% off at every tolerance: no series is judged, the states are.
    fake = _ClosedForm({"A": A0})
    offs = (0.1, 0.05, 0.0)
    fake.edit = lambda x, sx: (x * 1.05, sx * (1 + offs[min(len(fake.calls), 3) - 1]))
    engine(fake)
    v = _verdict(_decay())
    assert v["status"] == "diff" and v["state_diff"] is True, v
    assert v["no_reference"] == ["dA/dk"]
    assert v["note"].startswith("no series of bngsim's forward sensitivities judged")


def test_a_tighter_run_that_raises_is_no_base(monkeypatch, engine):
    monkeypatch.setattr(_check._Context, "_ensure_drift", lambda self: "RuntimeError: gave up")
    v = _verdict(_decay())
    assert v["status"] == "no_base", v
    assert v["note"] == "the run at a tenfold tighter tolerance raised (RuntimeError: gave up)"


def test_a_column_the_run_records_no_value_for_is_not_judged(engine):
    r = _decay()
    record = copy.deepcopy(r.record)
    del record["run"]["parameters"]["k"]
    ctx = _check._Context(r, record, None)
    v = _check_amici.check(ctx)
    assert v["status"] == "skip", v
    assert "k: the run records no value for it" in v["note"]


def test_an_amount_in_a_compartment_of_no_size_is_not_compared(tmp_path, monkeypatch, engine):
    path = _write_sbml(
        tmp_path / "amount.xml",
        species=[("A", A0 * 2.0, True), ("B", 1.0, False)],
        params={"k": K0},
        reactions=[("J1", ["A"], [], "k*A", {}), ("J2", ["B"], [], "k*B", {})],
        size=2.0,
    )
    engine(_ClosedForm({"A": A0 * 2.0, "B": 1.0}))
    for size in (0.0, float("nan"), float("inf")):
        monkeypatch.setattr(
            _check_amici, "compartment_sizes", lambda model, size=size: {"C": size}
        )
        v = _verdict(_decay(path))
        assert list(v["species_not_compared"]) == ["A"], (size, v)
        assert "does not give as a constant" in v["species_not_compared"]["A"]


def test_the_note_says_whether_the_build_was_cached(engine):
    v = _verdict(_decay())
    assert "AMICI's build of the model was cached; budget= bounds neither" in v["note"]
    fake = engine(_ClosedForm({"A": A0}))
    fake.cached, fake.build_seconds = False, 12.4
    v = _verdict(_decay())
    assert "AMICI built the model in 12 s; budget= bounds neither" in v["note"]
    assert v["engine"]["cached"] is False and v["engine"]["build_seconds"] == 12.4


def test_the_report_names_an_install_the_parity_suite_does_not_pin(monkeypatch, engine):
    engine(_ClosedForm({"A": A0}, commit="0123456789abcdef"))
    v = _verdict(_decay())
    assert v["engine"]["pinned"] is False and v["engine"]["commit"] == "0123456789abcdef"
    assert (
        f"not the commit bngsim's AMICI parity suite pins ({_check_amici.PINNED_COMMIT[:9]})"
        in (v["note"])
    )
    # An install that records no commit (from PyPI, or an editable one) is not
    # said to be another commit: whether it is the pin cannot be told.
    engine(_ClosedForm({"A": A0}, commit=None))
    v = _verdict(_decay())
    assert v["engine"] == {
        "name": "AMICI",
        "version": "0.0-test",
        "commit": None,
        "pinned": None,
        "cached": True,
        "build_seconds": 0.0,
        "atol": v["engine"]["atol"],
        "atol_sensitivities": v["engine"]["atol_sensitivities"],
    }
    assert "records no commit, so whether it is the one" in v["note"]
    assert "is not the commit" not in v["note"]
    with monkeypatch.context() as m:
        _loader_moves_k_twice(m)
        rep = _decay().check([NAME])
    assert "cannot be told (its install records no commit)" in rep["next"]
    assert "is not the commit" not in rep["next"]
    # A confirmed diff (one every solve has) against an unpinned AMICI says to
    # check with the pin first.
    _loader_moves_k_twice(monkeypatch)
    rep = _decay().check([NAME])
    assert rep["checks"][0]["confirmed_tighter"] is True
    assert "check with that commit before reporting" in rep["next"]
    engine(_ClosedForm({"A": A0}, commit="0123456789abcdef"))
    rep = _decay().check([NAME])
    assert "This AMICI is not the commit bngsim's AMICI parity suite pins" in rep["next"]
    engine(_ClosedForm({"A": A0}, commit=_check_amici.PINNED_COMMIT))
    rep = _decay().check([NAME])
    assert "check with that commit" not in rep["next"] and "Report it" in rep["next"]


def test_the_pin_is_the_parity_suites():
    pin = json.loads((_ROOT / "parity_checks" / "amici_parity" / "AMICI_PIN.json").read_text())
    assert pin["commit"] == _check_amici.PINNED_COMMIT


def _install_record(monkeypatch, where: Path):
    """AMICI's distribution as one whose PEP 610 record is *where*'s text,
    or that has none where *where* does not exist."""
    import importlib.metadata as md
    from pathlib import PurePosixPath

    def files():
        return [PurePosixPath("amici-1.0.dist-info/direct_url.json")] if where.exists() else []

    dist = SimpleNamespace(locate_file=lambda f: where)
    monkeypatch.setattr(
        md, "distribution", lambda name: SimpleNamespace(**vars(dist), files=files())
    )


def test_the_version_and_commit_come_from_the_install_record(monkeypatch, tmp_path):
    where = tmp_path / "direct_url.json"
    _install_record(monkeypatch, where)
    where.write_text(
        json.dumps({"url": "x", "vcs_info": {"vcs": "git", "commit_id": "abc123"}}),
        encoding="utf-8",
    )
    assert _check_amici.amici_version(SimpleNamespace(__version__="9.9")) == ("9.9", "abc123")
    where.unlink()
    assert _check_amici.amici_version(SimpleNamespace(__version__="9.9")) == ("9.9", None)


def test_an_editable_installs_commit_comes_from_its_checkout(monkeypatch, tmp_path):
    # AMICI_PIN.json's route installs AMICI editable from a checkout, whose
    # record names the source directory and no commit.
    sha, other = "a" * 40, "b" * 40
    repo = tmp_path / "AMICI"
    src = repo / "python" / "sdist"
    src.mkdir(parents=True)
    git = repo / ".git"
    (git / "refs" / "heads").mkdir(parents=True)
    (git / "HEAD").write_text("ref: refs/heads/main\n")
    (git / "refs" / "heads" / "main").write_text(sha + "\n")
    where = tmp_path / "direct_url.json"
    _install_record(monkeypatch, where)
    where.write_text(
        json.dumps({"url": src.as_uri(), "dir_info": {"editable": True}}), encoding="utf-8"
    )
    amici = SimpleNamespace(__version__="1.0.1")
    assert _check_amici.amici_version(amici) == ("1.0.1", sha)
    # A ref packed, a detached HEAD, a worktree's .git file.
    (git / "refs" / "heads" / "main").unlink()
    (git / "packed-refs").write_text(f"# pack-refs\n{other} refs/heads/main\n")
    assert _check_amici.amici_version(amici) == ("1.0.1", other)
    (git / "HEAD").write_text(sha + "\n")
    assert _check_amici.amici_version(amici) == ("1.0.1", sha)
    wt = tmp_path / "wt"
    (wt / "python" / "sdist").mkdir(parents=True)
    meta = git / "worktrees" / "wt"
    meta.mkdir(parents=True)
    (meta / "HEAD").write_text("ref: refs/heads/main\n")
    (meta / "commondir").write_text("../..\n")
    (wt / ".git").write_text(f"gitdir: {meta}\n")
    url = (wt / "python" / "sdist").as_uri()
    where.write_text(json.dumps({"url": url, "dir_info": {"editable": True}}), encoding="utf-8")
    assert _check_amici.amici_version(amici) == ("1.0.1", other)
    # No checkout: no commit.
    where.write_text(
        json.dumps({"url": (tmp_path / "nowhere").as_uri(), "dir_info": {"editable": True}}),
        encoding="utf-8",
    )
    assert _check_amici.amici_version(amici) == ("1.0.1", None)
    # A source tree inside another repository is not AMICI's checkout.
    inner = repo / "vendor" / "amici" / "python" / "sdist"
    inner.mkdir(parents=True)
    where.write_text(
        json.dumps({"url": inner.as_uri(), "dir_info": {"editable": True}}), encoding="utf-8"
    )
    assert _check_amici.amici_version(amici) == ("1.0.1", None)
    # An install from a local directory, not editable, was built from what the
    # directory held then, which its HEAD now need not be.
    where.write_text(json.dumps({"url": src.as_uri(), "dir_info": {}}), encoding="utf-8")
    assert _check_amici.amici_version(amici) == ("1.0.1", None)
    # A .git file that names no gitdir.
    (wt / ".git").write_text("something else\n")
    where.write_text(json.dumps({"url": url, "dir_info": {"editable": True}}), encoding="utf-8")
    assert _check_amici.amici_version(amici) == ("1.0.1", None)


# ─── The build ───────────────────────────────────────────────────────────────


class _FakeAmici:
    """An ``amici`` module whose build writes a directory, and whose model is
    a :class:`_ClosedForm`'s ids."""

    def __init__(self, fail: Exception | None = None) -> None:
        self.fail = fail
        self.log = ""
        #: Written to file descriptor 1, as AMICI's CMake and compiler do;
        #: with stdout_in_staging, "{staging}" names the build's directory.
        self.stdout = ""
        self.stdout_in_staging = False
        self.tried = 0
        self.builds: list[Path] = []
        self.paths: list[str] = []
        self.__version__ = "0.0-fake"
        outer = self

        class SbmlImporter:
            def __init__(self, sbml, from_file):
                assert from_file is False

            def sbml2amici(self, name, out, **kw):
                import logging

                assert kw["generate_sensitivity_code"] is True
                assert kw["compute_conservation_laws"] is False
                outer.paths.append(os.environ["PATH"])
                outer.tried += 1
                if outer.stdout:
                    text = outer.stdout
                    if outer.stdout_in_staging:
                        text = text.replace("{staging}", Path(out).name)
                    os.write(1, text.encode())
                if outer.log:
                    logging.getLogger("amici.importers.sbml").error(outer.log)
                if outer.fail is not None:
                    raise outer.fail
                Path(out, name).mkdir(parents=True)
                outer.builds.append(Path(out))

        self.SbmlImporter = SbmlImporter

    def import_model_module(self, name, where):
        assert Path(where, name).is_dir()
        model = SimpleNamespace(
            get_free_parameter_ids=lambda: ["amici_k"],
            get_unscaled_parameters=lambda: [K0],
            get_state_ids=lambda: ["A"],
        )
        return SimpleNamespace(get_model=lambda: model)


def test_a_build_is_cached_whole_and_the_tools_are_found(monkeypatch, tmp_path):
    import sysconfig

    monkeypatch.setattr(_check_amici, "CACHE_DIR", tmp_path / "amici")
    monkeypatch.setenv("PATH", "/usr/bin")
    fake = _FakeAmici()
    first = _check_amici.build_engine(fake, "<sbml/>")
    assert isinstance(first, _check_amici.Engine) and first.cached is False
    assert first.free_ids == ["amici_k"] and first.state_ids == ["A"]
    # Built in a staging directory and renamed into place; none is left over.
    (entry,) = list((tmp_path / "amici").iterdir())
    assert entry.name.startswith("bngsim_amici_") and fake.builds[0].name.startswith(".building_")
    # SWIG and CMake are found in this environment, and PATH is put back.
    assert fake.paths[0].split(os.pathsep)[0] == sysconfig.get_path("scripts")
    assert os.environ["PATH"] == "/usr/bin"
    again = _check_amici.build_engine(fake, "<sbml/>")
    assert again.cached is True and len(fake.builds) == 1
    other = _check_amici.build_engine(fake, "<sbml other/>")
    assert other.cached is False and len(list((tmp_path / "amici").iterdir())) == 2
    # The key is the text and the install, so an AMICI upgrade builds anew.
    fake.__version__ = "0.1-fake"
    assert _check_amici.build_engine(fake, "<sbml/>").cached is False


def test_a_build_that_fails_is_a_skip_and_leaves_nothing(monkeypatch, tmp_path, capfd):
    import logging

    monkeypatch.setattr(_check_amici, "CACHE_DIR", tmp_path / "amici")
    why = _check_amici.build_engine(_FakeAmici(RuntimeError("swig not found")), "<sbml/>")
    assert why == "AMICI could not build it: RuntimeError: swig not found"
    # Nothing is left: a failure no compiler diagnostic shows to be the
    # model's is not kept, and the next check tries again.
    assert list((tmp_path / "amici").iterdir()) == []
    # AMICI's own log of a failure is kept off the terminal, and its first
    # error goes in the note instead of "see the messages above".
    log = logging.getLogger("amici")
    handler = logging.StreamHandler()
    monkeypatch.setattr(log, "handlers", [handler])
    fake = _FakeAmici(RuntimeError("SBML Document failed to load (see error messages above)"))
    general = "libSBML SBML component consistency (Error): " + "the rule's general text " * 20
    fake.log = general + "\n\nThe species 'S' is not a modifier of 'J1'\n"
    why = _check_amici.build_engine(fake, "<sbml other/>")
    assert why.endswith("... The species 'S' is not a modifier of 'J1')"), why
    assert "(AMICI's first error: libSBML SBML component consistency (Error): the rule" in why
    assert len(why) < 500
    assert log.handlers == [handler]
    out, err = capfd.readouterr()
    assert "not a modifier" not in out + err


def test_a_failed_builds_output_stays_off_the_terminal_and_is_not_tried_again(
    monkeypatch, tmp_path, capfd
):
    import subprocess

    monkeypatch.setattr(_check_amici, "CACHE_DIR", tmp_path / "amici")
    fake = _FakeAmici(subprocess.CalledProcessError(1, ["python", "setup.py", "build_ext"]))
    fake.stdout_in_staging = True
    fake.stdout = (
        "-- Configuring done\n" * 50
        + "CMake Warning: a tools line first\n"
        + "make: *** error: a tools line that is not the model's\n"
        + "/tmp/x/{staging}/w.cpp:22:11: error: no member named 'w' in namespace 'std'\n"
        + "1 error generated.\n" * 20
    )
    capfd.readouterr()
    why = _check_amici.build_engine(fake, "<sbml/>")
    out, err = capfd.readouterr()
    assert "Configuring done" not in out + err and "no member named" not in out + err
    assert why == (
        "AMICI could not build it: its generated C++ did not compile "
        "(w.cpp:22:11: error: no member named 'w' in namespace 'std')"
    ), why
    # The failure is kept, so the next check does not pay the build again.
    again = _check_amici.build_engine(fake, "<sbml/>")
    assert fake.tried == 1 and again.startswith(why) and "remove" in again
    (marker,) = (tmp_path / "amici").glob("*.failed")
    marker.unlink()
    _check_amici.build_engine(fake, "<sbml/>")
    assert fake.tried == 2
    assert not [p for p in (tmp_path / "amici").iterdir() if p.name.startswith(".building_")]


def test_a_failure_of_the_build_tools_is_not_kept(monkeypatch, tmp_path):
    import subprocess

    monkeypatch.setattr(_check_amici, "CACHE_DIR", tmp_path / "amici")
    fake = _FakeAmici(subprocess.CalledProcessError(1, ["cmake"]))
    fake.stdout = (
        "-- The CXX compiler identification is unknown\n"
        "CMake Error at /x/CMakeDetermineCXXCompiler.cmake:48 (message):\n"
        "\n"
        "  No CMAKE_CXX_COMPILER could be found.\n"
    )
    why = _check_amici.build_engine(fake, "<sbml/>")
    assert why.startswith("AMICI could not build it: its build tools failed"), why
    assert "No CMAKE_CXX_COMPILER could be found." in why
    assert not list((tmp_path / "amici").glob("*.failed"))
    _check_amici.build_engine(fake, "<sbml/>")
    assert fake.tried == 2
    # A compiler's error in AMICI's own headers (a system header not found)
    # is the environment's too: the model builds once the header is there.
    fake.stdout = "/site/amici/include/amici/defines.h:8:10: fatal error: 'cmath' file not found\n"
    why = _check_amici.build_engine(fake, "<sbml/>")
    assert "its build tools failed" in why and "'cmath' file not found" in why, why
    assert not list((tmp_path / "amici").glob("*.failed"))


def test_a_rename_that_fails_with_no_build_in_place_is_a_build_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(_check_amici, "CACHE_DIR", tmp_path / "amici")
    fake = _FakeAmici()
    real_importer = fake.SbmlImporter

    class NoStaging(real_importer):
        def sbml2amici(self, name, out, **kw):
            fake.paths.append(os.environ["PATH"])  # builds nothing

    fake.SbmlImporter = NoStaging
    why = _check_amici.build_engine(fake, "<sbml/>")
    assert isinstance(why, str) and why.startswith("AMICI could not build it:"), why


def test_the_build_key_holds_the_flags_and_the_python(monkeypatch, tmp_path):
    monkeypatch.setattr(_check_amici, "CACHE_DIR", tmp_path / "amici")
    fake = _FakeAmici()
    assert _check_amici.build_engine(fake, "<sbml/>").cached is False
    assert _check_amici.build_engine(fake, "<sbml/>").cached is True
    monkeypatch.setattr(_check_amici, "_BUILD_FLAGS", _check_amici._BUILD_FLAGS + ";other")
    assert _check_amici.build_engine(fake, "<sbml/>").cached is False
    monkeypatch.setenv("CXX", "another-c++")
    assert _check_amici.build_engine(fake, "<sbml/>").cached is False
    monkeypatch.setattr(_check_amici, "amici_version", lambda amici: ("0.0-fake", "abc"))
    assert _check_amici.build_engine(fake, "<sbml/>").cached is False
    monkeypatch.setattr(
        _check_amici,
        "sys",
        SimpleNamespace(version_info=(3, 99, 0), stdout=sys.stdout, stderr=sys.stderr),
    )
    assert _check_amici.build_engine(fake, "<sbml/>").cached is False


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-specific: os.kill(pid, 0) probes a pid")
def test_a_killed_builds_staging_directory_is_removed(monkeypatch, tmp_path):
    monkeypatch.setattr(_check_amici, "CACHE_DIR", tmp_path / "amici")
    old = os.path.getmtime(tmp_path) - 2 * _check_amici._STALE_STAGING_SECONDS
    dead = tmp_path / "amici" / ".building_bngsim_amici_0123_999999999"
    alive = tmp_path / "amici" / f".building_bngsim_amici_4567_{os.getppid()}"
    young = tmp_path / "amici" / ".building_bngsim_amici_89ab_999999998"
    for d in (dead, alive, young):
        d.mkdir(parents=True)
    dead_log = tmp_path / "amici" / ".building_bngsim_amici_0123_999999999.log"
    dead_log.write_text("cmake output\n")
    for d in (dead, alive, dead_log):
        os.utime(d, (old, old))
    assert isinstance(_check_amici.build_engine(_FakeAmici(), "<sbml/>"), _check_amici.Engine)
    # Gone and old: removed. Alive, or touched lately (a build in another
    # container, whose pid this host does not know): left alone.
    assert not dead.exists() and not dead_log.exists() and alive.exists() and young.exists()
    # A pid that is another user's process: alive, so left alone.
    other = tmp_path / "amici" / ".building_bngsim_amici_cdef_999999997"
    other.mkdir()
    os.utime(other, (old, old))

    def kill(pid, sig):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(os, "kill", kill)
    _check_amici._remove_dead_staging(tmp_path / "amici")
    assert other.exists()


def test_the_build_cache_is_the_suites_own():
    cache = Path(_check_amici.CACHE_DIR)
    assert not cache.is_relative_to(Path.home() / ".cache" / "bngsim")
    assert os.environ["BNGSIM_AMICI_CACHE_DIR"] == str(cache)


# ─── Against AMICI itself ────────────────────────────────────────────────────


@pytest.fixture(scope="module")
def _amici():
    # Any ImportError, not only a missing package: an install that does not
    # import is no install. (importorskip's exc_type= needs pytest 8.2.)
    try:
        import amici.sim.sundials as ss
    except ImportError as e:
        pytest.skip(f"could not import 'amici.sim.sundials': {e}")
    return ss


def test_amici_runs_at_the_runs_parameter_and_sample_times(_amici):
    # issue #2014: before, any set_param or sample_times= was a skip.
    r = _decay_at(0.8, t_span=(0, 5), n_points=None, sample_times=[1, 2.5, 5])
    t = np.asarray(r.time)
    exact = -t * A0 * np.exp(-0.8 * t)
    assert np.allclose(np.asarray(r.sensitivities)[:, 0, 0], exact, rtol=1e-6, atol=1e-8)
    (v,) = r.check([NAME])["checks"]
    assert v["status"] == "pass", v
    assert v["applied"] == {
        "parameters": {"k": 0.8},
        "concentrations": {},
        "sample_times": [1.0, 2.5, 5.0],
    }


def test_amici_starts_where_the_caller_set_it(_amici, tmp_path):
    # A in amounts in a compartment of size 2; D starts at 2*k0 by an initial
    # assignment (issue #2014). set_concentration's A = 7 is a concentration,
    # which AMICI holds as the amount 14; D set to 5 is a number, whose
    # derivative to k0 is 0 where the file's start's is 2.
    path = _write_sbml(
        tmp_path / "m.xml",
        species=[("A", 10.0, True), ("B", 3.0, False), ("D", 0.0, False)],
        params={"k0": 1.5, "kf": 0.1, "kr": 0.05},
        initial={"D": "2*k0"},
        reactions=[("J1", ["A", "B"], [], "kf*A*B", {}), ("J2", ["D"], [], "kr*D", {})],
        size=2.0,
    )
    m = Model.load(str(path))
    m.set_concentration("A", 7.0)
    m.set_concentration("D", 5.0)
    sim = Simulator(m, method="ode", sensitivity_params=["k0", "kf"])
    r = sim.run(t_span=(0, 5), n_points=11)
    d = r.species_names.index("D")
    t = np.asarray(r.time)
    assert np.asarray(r.sensitivities)[0, d, 0] == 0.0
    # A law is an amount per time: D, a concentration in size 2, decays at kr/2.
    assert np.allclose(r.species["D"], 5.0 * np.exp(-0.025 * t), rtol=1e-6)
    (v,) = r.check([NAME])["checks"]
    assert v["status"] == "pass", v
    assert v["applied"]["concentrations"] == {"A": 7.0, "D": 5.0}
    # Unset, or set to the start the file gives it, D's start follows k0 in
    # bngsim, and AMICI is not given it.
    for d_set in (None, 3.0):
        m = Model.load(str(path))
        m.set_concentration("A", 7.0)
        if d_set is not None:
            m.set_concentration("D", d_set)
        sim = Simulator(m, method="ode", sensitivity_params=["k0", "kf"])
        r = sim.run(t_span=(0, 5), n_points=11)
        sens = np.asarray(r.sensitivities)[:, d, 0]
        assert np.allclose(sens, 2.0 * np.exp(-0.025 * t), rtol=1e-6)
        (v,) = r.check([NAME])["checks"]
        assert v["status"] == "pass" and v["applied"]["concentrations"] == {"A": 7.0}, v


@pytest.mark.parametrize("order", [["k1", "k0"], ["k0", "k1"]])
def test_amici_starts_from_its_own_derivative_of_each_parameter(_amici, tmp_path, order):
    # B starts at 2*k0 and D at k1; A is set. AMICI 1.0.1's
    # get_initial_state_sensitivities() puts every listed parameter's start
    # derivative into the first's row when it lists more than one, so with
    # k1 first AMICI started D's derivative on k1 at 0 and B's at 2 on k1,
    # a false diff (issue #2014). Each is read one parameter at a time.
    path = _write_sbml(
        tmp_path / "m.xml",
        species=[("A", 10.0, False), ("B", 0.0, False), ("D", 0.0, False)],
        params={"k0": 1.5, "k1": 0.4, "kr": 0.05},
        initial={"B": "2*k0", "D": "k1"},
        reactions=[("J1", ["A"], ["B"], "kr*A", {}), ("J2", ["B"], ["D"], "kr*B", {})],
    )
    m = Model.load(str(path))
    m.set_concentration("A", 7.0)
    r = Simulator(m, method="ode", sensitivity_params=order).run(t_span=(0, 5), n_points=11)
    s0 = np.asarray(r.sensitivities)[0]
    names = list(r.species_names)
    k0, k1 = order.index("k0"), order.index("k1")
    assert (s0[names.index("B"), k0], s0[names.index("D"), k1]) == (2.0, 1.0)
    assert (s0[names.index("B"), k1], s0[names.index("D"), k0]) == (0.0, 0.0)
    (v,) = r.check([NAME])["checks"]
    assert v["status"] == "pass", v
    assert v["applied"]["concentrations"] == {"A": 7.0}


def test_an_engine_run_again_starts_from_its_own_start_or_the_one_given(_amici, tmp_path):
    # AMICI's getters return a start an earlier call set: an Engine run with
    # one start, then another, or none, or at another parameter value, starts
    # as a fresh Engine does.
    path = _write_sbml(
        tmp_path / "m.xml",
        species=[("A", 4.0, False), ("B", 0.0, False)],
        params={"k0": 1.5, "kr": 0.05},
        initial={"B": "2*k0"},
        reactions=[("J1", ["A"], ["B"], "kr*A", {})],
    )
    sbml = path.read_text()
    amici = _check_amici._import_amici()

    def start_of(engine, start=None):
        failure, x, sx = engine.simulate(
            ["k0"], 0.0, np.array([0.0, 1.0]), rtol=1e-8, atol=1e-10, atol_sens=1e-10,
            method="staggered", start=start,
        )  # fmt: skip
        assert not failure, failure
        return list(x[0]), list(sx[0, :, 0])

    reused = _check_amici.build_engine(amici, sbml)
    a, b = reused.state_ids.index("A"), reused.state_ids.index("B")
    assert start_of(reused, {a: 7.0}) == ([7.0, 3.0], [0.0, 2.0])
    assert start_of(reused, {b: 5.0}) == ([4.0, 5.0], [0.0, 0.0])
    assert start_of(reused) == ([4.0, 3.0], [0.0, 2.0])
    reused.set_parameter(reused.free_ids.index("k0"), 2.5)
    assert start_of(reused, {a: 7.0}) == ([7.0, 5.0], [0.0, 2.0])


def test_amici_agrees_with_the_closed_form_and_a_shared_defect_fails(_amici, monkeypatch, capfd):
    import amici

    r = _decay()
    rep = r.check(["sensitivity", "sensitivity_fd", NAME])
    v = _by_name(rep)[NAME]
    assert v["status"] == "pass", v
    assert v["margin"] < 0.1 and v["state_margin"] < 0.1
    assert v["engine"]["version"] == amici.__version__
    assert v["changed"]["engine"].startswith(f"AMICI {amici.__version__}")
    pinned = v["engine"]["commit"] == _check_amici.PINNED_COMMIT
    assert v["engine"]["pinned"] is pinned
    assert ("parity suite pins" in v["note"]) is not pinned
    assert rep["ok"] is True
    # The solver is set as the run was: forward sensitivities, the run's
    # corrector method and rtol, at least as tight as bngsim on every series.
    sbml, _ = _check_amici._sbml_text(str(examples.path("decay", format="sbml")), "sbml", None)
    engine = _check_amici.build_engine(amici, sbml)
    # AMICI's id for k, read back as the file's: 1.0.1 called it amici_k, the
    # pinned commit keeps k.
    import libsbml

    file_ids = _check_amici._element_ids(libsbml.readSBMLFromString(sbml))
    assert engine.cached is True and len(engine.free_ids) == 1
    assert _check_amici.amici_ids(engine.free_ids, file_ids) == ["k"]
    s = engine.solver(rtol=1e-7, atol=1e-11, atol_sens=1e-13, method="simultaneous")
    assert (s.get_relative_tolerance(), s.get_absolute_tolerance()) == (1e-7, 1e-11)
    assert (s.get_relative_tolerance_fsa(), s.get_absolute_tolerance_fsa()) == (1e-7, 1e-13)
    assert s.get_max_steps() == _check_amici.MAX_STEPS
    assert s.get_internal_sensitivity_method() == _amici.InternalSensitivityMethod_simultaneous
    assert s.get_sensitivity_method() == _amici.SensitivityMethod_forward
    s = engine.solver(rtol=1e-7, atol=1e-11, atol_sens=1e-13, method="staggered")
    assert s.get_internal_sensitivity_method() == _amici.InternalSensitivityMethod_staggered
    # The parameter scale is set to none whatever the model held: dx/dp, not
    # dx/d ln p.
    engine.model.set_parameter_scale([_amici.ParameterScaling_ln])
    failure, x_am, sx_am = engine.simulate(
        list(engine.free_ids),
        0.0,
        np.linspace(0, 10, 11),
        rtol=1e-8,
        atol=1e-10,
        atol_sens=1e-8,
        method="staggered",
    )
    assert failure == "" and list(engine.model.get_parameter_scale()) == [
        _amici.ParameterScaling_none
    ]
    t = np.linspace(0, 10, 11)
    assert np.allclose(sx_am[:, 0, 0], -t * A0 * np.exp(-K0 * t), rtol=1e-5, atol=1e-6)
    # The build is kept whole, and the next check reads it. Under pytest -n
    # another worker can be building in the same cache, so only a staging
    # entry of this process is a build this test left half-done.
    assert _verdict(r)["engine"]["cached"] is True
    entries = [p.name for p in Path(_check_amici.CACHE_DIR).iterdir()]
    own = [
        e
        for e in entries
        if e.startswith(".building_") and e.removesuffix(".log").endswith(f"_{os.getpid()}")
    ]
    assert any(e.startswith("bngsim_amici_") for e in entries) and not own, entries
    kinds = ("bngsim_amici_", ".building_bngsim_amici_")
    assert all(e.startswith(kinds) for e in entries), entries
    # A column the run alone has wrong.
    assert _verdict(_scaled(r, 0, 1.01))["status"] == "diff"
    # AMICI's own failure is a skip, and its log stays off the terminal: what
    # AMICI's console handler would have printed is in the note instead.
    import logging

    printed: list[logging.LogRecord] = []
    console = logging.Handler()
    console.emit = printed.append  # type: ignore[method-assign]
    monkeypatch.setattr(logging.getLogger("amici"), "handlers", [console])
    monkeypatch.setattr(_check_amici, "MAX_STEPS", 3)
    capfd.readouterr()
    v = _verdict(r)
    assert v["status"] == "skip" and "AMICI could not run it" in v["note"], v
    assert "TOO_MUCH_WORK" in v["note"] and "AMICI's first error:" in v["note"]
    assert not [rec for rec in printed if rec.levelno >= logging.ERROR], printed
    out, err = capfd.readouterr()
    assert "FORWARD_FAILURE" not in out + err
    monkeypatch.undo()
    # From a later start, AMICI starts where the run does.
    late = Simulator(
        Model.load(str(examples.path("decay", format="sbml"))),
        method="ode",
        sensitivity_params=["k"],
    ).run(t_span=(2, 7), n_points=6)
    v = _verdict(late)
    assert v["status"] == "pass" and v["state_margin"] < 0.1, v
    # A defect the loader and the sensitivity code share: only AMICI sees it.
    _loader_moves_k_twice(monkeypatch)
    by = _by_name(_decay().check(["sensitivity", "sensitivity_fd", NAME]))
    assert by["sensitivity"]["status"] == "pass" and by["sensitivity_fd"]["status"] == "pass"
    assert by[NAME]["status"] == "diff" and by[NAME]["worst_column"] == "dA/dk"
    assert by[NAME]["value"] == pytest.approx(0.5, rel=1e-3)


def test_amici_lines_up_locals_amounts_renamed_ids_and_initial_assignments(_amici, tmp_path):
    # J1 moves A (a concentration) to B (an amount in a compartment of size
    # 1e-6, which AMICI integrates on that scale); J2 moves B to x (AMICI's
    # amici_x) at a local kl; J3 drains x at kb, which an initial assignment
    # sets to 2·k1; A starts at A0 by another.
    path = _write_sbml(
        tmp_path / "lineup.xml",
        species=[("A", 10.0, False), ("B", 4e-6, True), ("x", 1.0, False)],
        params={"k1": 0.3, "kb": 0.0, "A0": 10.0},
        reactions=[
            ("J1", ["A"], ["B"], "k1*A*C", {}),
            ("J2", ["B"], ["x"], "kl*B", {"kl": 0.2}),
            ("J3", ["x"], [], "kb*x*C", {}),
        ],
        size=1e-6,
        initial={"kb": "2*k1", "A": "A0"},
    )
    model = Model.load(str(path))
    r = Simulator(
        model,
        method="ode",
        sensitivity_params=["k1", "_lp_J2_kl", "A0", "kb"],
        sensitivity_ic=["B"],
    ).run(t_span=(0, 5), n_points=11)
    v = _verdict(r)
    assert v["status"] == "pass", v
    assert v["n_judged"] == 3 and set(v["not_judged"]) == {"B", "kb"}
    assert "AMICI has no free parameter" in v["not_judged"]["kb"]
    assert v["species_not_compared"] == {} and v["state_margin"] < 0.1
    # Each judged column is one bngsim and AMICI both move, A0's through the
    # initial assignment it sets.
    cols = {c["name"] for c in v["columns"]}
    assert cols == {"k1", "_lp_J2_kl", "A0"}
    assert np.abs(np.asarray(r.sensitivities)[:, :, 2]).max() > 0.1
    # A wrong A0 column, the #144 shape, fails.
    bad = _verdict(_scaled(r, 2, 1.01))
    assert bad["status"] == "diff" and bad["worst_column"].endswith("/dA0"), bad
