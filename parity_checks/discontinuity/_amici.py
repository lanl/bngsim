"""The AMICI arm of the discontinuity suite (issue #2036, phase 0 of #1781).

AMICI already integrates a rate-law switch the way #1781 proposes bngsim
should: each switch has a branch variable, flipped only at a located root, and
the run restarts at the crossing. Both engines run on CVODES. So a point bngsim
gets wrong and AMICI right is a bug of bngsim's switch design (phase 3's
target), and one both get wrong in the same way is a limit of CVODES that the
contract (#1916) should state as owed. ``_attribute.py`` reads the two engines'
draw records that way.

This module turns a case and a point into the ``_sweep.Ran`` a bngsim run
returns, so ``_sweep.run_point`` judges AMICI's run against the same reference
by the same rule. ``_sweep.Options(engine="amici")`` routes a point here; with
no engine, nothing here is imported. AMICI is no dependency of bngsim or of the
suite, and runs in no CI leg: a record is made on demand, and its results are
committed as data (``amici-verdicts/``).

**The model.** A ``.net`` case reaches AMICI as the SBML
``bngsim.convert.net_to_sbml`` writes for it; one the converter cannot write
whole (a table function, which SBML has no form for) cannot be expressed. An
Antimony case is converted by Antimony as ``Model.from_antimony_string`` does,
with bngsim's own helpers. Every SId is then given the prefix ``PREFIX``, in
its element and in every reference to it: AMICI renames only the few ids it
reserves (``x``, ``k``, ``p``, ...), and an id that meets the name of a
function it generates (``x0``) breaks its build. A species keeps its name, by
which a ``.net`` case observes it.

**Parameters.** Each row's values are set on AMICI's model with no parameter
scaling, so each is the double the suite gives. A log scale would hold each
column to its own tolerance, but AMICI recomputes a log-scaled parameter as
``exp(log(v))`` when it runs, which is not ``v`` for 45% of the swept values,
25.0 among them, and moves a crossing by an ulp. The values AMICI holds are
read back before the run and after it, to the bit; one that differs is a
fault of the harness, not a run.

**Tolerances.** The state's ``atol`` is the suite's, as ``run_point`` computes
it at the draw. AMICI takes one absolute tolerance for all the columns of a
run, and the judge holds each column to its own, ``atol/|p|`` (``atol`` at
p = 0, ``_judge._col_atol``'s rule). So each parameter a case takes a column of
is written as ``q__s * q__u + q__z`` wherever a formula reads it
(``unit_columns``): the run sets
``q__s`` to the value, ``q__u`` to 1 and ``q__z`` to 0, so ``q`` is the value to
the bit, and takes the column of ``q__u``, ``v·dx/dq``, which ``atol`` holds to
exactly ``atol/|v|`` (at v = 0 the column of ``q__z``, ``dx/dq``, at ``atol``).
One run carries every column, as bngsim's does: one run per column puts a
row on a crossing on two sides at once, its species from one run and a column
from another. bngsim holds a column to ``atol·max(1, |x0|)/|p|``, CVODES's own
rule apart from the state's size. The relative tolerance is the run's, for the
columns too; the corrector is staggered, as bngsim's default is; both engines
hold the columns in the error test.

**Output times.** A ``Uniform(n)`` grid becomes ``n`` uniform times over the
window; the others pass their sample times as asked, the window's start first.
AMICI reports at exactly the times asked.

**Failures.** A run that stops is classified here (``AmiciFailure``, a
``_sweep.EngineFailure``), with the CVODES flag named in its note as bngsim's
notes name it, so that ``_draws_stats.signature`` reads one kind of failure for
both engines: a run past the case's budget is a TIMEOUT, a CVODES failure an
EXCEPTION of subclass ``solver``, and AMICI's own check that a restart could
not take its first step an EXCEPTION of subclass ``amici:restart``. A case
AMICI cannot express is UNSUPPORTED (``CannotExpress``); the record leaves such
cases out, and ``point_out`` names the points that are out by their kind.

**Builds** are made by ``bngsim._check_amici.build_engine`` and cached under
``CACHE`` (``$DISCONTINUITY_AMICI_CACHE`` or
``~/.cache/bngsim/amici-discontinuity``), apart from the cache bngsim's own
check keeps; remove the directory to clear it.
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
import time
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import _sweep as S
import numpy as np

HERE = Path(__file__).resolve().parent
#: The engine name ``_sweep.Options`` takes.
ENGINE = "amici"
#: The prefix every SId takes in the SBML AMICI reads.
PREFIX = "bs_"
#: Where AMICI's builds of the suite's cases are kept.
CACHE = Path(
    os.environ.get("DISCONTINUITY_AMICI_CACHE")
    or Path.home() / ".cache" / "bngsim" / "amici-discontinuity"
).expanduser()
#: AMICI's step limit (CVODES's ``mxstep``, per output interval), as
#: ``bngsim._check_amici`` sets it. The case's ``timeout`` bounds a run.
MAX_STEPS = 1_000_000

#: CVODES's failure flags, by number (``cvodes.h``), as AMICI's log gives them.
CV_FLAGS = {
    -1: "CV_TOO_MUCH_WORK",
    -2: "CV_TOO_MUCH_ACC",
    -3: "CV_ERR_FAILURE",
    -4: "CV_CONV_FAILURE",
    -5: "CV_LINIT_FAIL",
    -6: "CV_LSETUP_FAIL",
    -7: "CV_LSOLVE_FAIL",
    -8: "CV_RHSFUNC_FAIL",
    -9: "CV_FIRST_RHSFUNC_ERR",
    -10: "CV_REPTD_RHSFUNC_ERR",
    -11: "CV_UNREC_RHSFUNC_ERR",
    -12: "CV_RTFUNC_FAIL",
    -22: "CV_ILL_INPUT",
    -25: "CV_BAD_T",
    -27: "CV_TOO_CLOSE",
    -41: "CV_SRHSFUNC_FAIL",
    -42: "CV_FIRST_SRHSFUNC_ERR",
    -43: "CV_REPTD_SRHSFUNC_ERR",
    -44: "CV_UNREC_SRHSFUNC_ERR",
}
#: AMICI's status names whose CVODES flag is the same number.
STATUS_TIMEOUT = "AMICI_MAX_TIME_EXCEEDED"
#: AMICI's message when a restart cannot take its first step (its check after
#: an event or a Heaviside flip), the counterpart of #1995 in bngsim.
_RESTART = "root after reinitialization"
_ERROR_CODE = re.compile(r"error code (-\d+)")


# ── Failures ────────────────────────────────────────────────────────────────


class AmiciFailure(S.EngineFailure):
    """A run AMICI could not finish, classified for the record."""


class CannotExpress(S.EngineFailure):
    """A case AMICI cannot be given: the converter cannot write it, AMICI
    cannot build it, or it does not hold what the suite sets or observes."""

    def __init__(self, why: str):
        super().__init__("UNSUPPORTED", "amici:cannot_express", why)


def failure(status: int, name: str, errors: Sequence[str], t_last: float | None, budget: float):
    """The ``AmiciFailure`` for a run that stopped with AMICI ``status``
    (``name`` its text) and AMICI's logged ``errors``."""
    first = errors[0] if errors else ""
    at = "" if t_last is None or not np.isfinite(t_last) else f" at t={float(t_last)!r}"
    if name == STATUS_TIMEOUT:
        return AmiciFailure(
            "TIMEOUT", None, f"AMICI's run passed the case's budget of {budget:g} s{at}"
        )
    if _RESTART in first:
        return AmiciFailure(
            "EXCEPTION",
            "amici:restart",
            f"AMICI status {status} ({name}){at}: a restart could not take its first step "
            f"({first[:200]})",
        )
    flag = CV_FLAGS.get(status)
    m = _ERROR_CODE.search(first)
    if m:
        flag = CV_FLAGS.get(int(m.group(1)), f"CVODES flag {m.group(1)}")
    if flag is not None:
        return AmiciFailure(
            "EXCEPTION",
            "solver",
            f"AMICI status {status} ({name}){at}: CVODES failed with {flag}"
            + (f" ({first[:200]})" if first else ""),
        )
    return AmiciFailure(
        "EXCEPTION",
        f"amici:{name}",
        f"AMICI status {status} ({name}){at}" + (f": {first[:200]}" if first else ""),
    )


# ── The model, as AMICI reads it ────────────────────────────────────────────


def sbml_of(case) -> str:
    """The case's model as SBML, unprefixed: a ``.net`` through
    ``net_to_sbml``, Antimony as ``Model.from_antimony_string`` converts it."""
    if case.fmt == "net":
        import bngsim.convert as cv

        with tempfile.TemporaryDirectory(prefix="discontinuity-amici-") as d:
            path = Path(d) / f"{case.name}.net"
            path.write_text(case.model)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    out = cv.net_to_sbml(str(path), None, strict=False)
            except Exception as e:  # noqa: BLE001 - the converter's refusal is the reason
                raise CannotExpress(f"net_to_sbml cannot write it: {_line(e)}") from e
        if out.dropped or out.lossy:
            raise CannotExpress(
                f"net_to_sbml writes it only in part (dropped {list(out.dropped)}, lossy {list(out.lossy)})"
            )
        return str(out.output_text)
    if case.fmt == "antimony":
        from bngsim._sbml_loader import (
            _antimony_main_module_sbml,
            _antimony_numbers_in_c_locale,
            _import_antimony,
        )

        ant = _import_antimony()
        ant.clearPreviousLoads()
        with _antimony_numbers_in_c_locale():
            if ant.loadString(case.model) == -1:
                raise CannotExpress(f"Antimony cannot read it: {ant.getLastError()}")
            return str(_antimony_main_module_sbml(ant, f"case {case.name}"))
    return case.model


def _line(e: BaseException) -> str:
    text = str(e).strip().splitlines()
    return f"{type(e).__name__}: {text[0] if text else ''}"[:300]


def prefixed(sbml: str, fmt: str) -> tuple[str, dict[str, str]]:
    """``sbml`` with every SId prefixed (``PREFIX``), in its element and in
    every reference to it; and each species' name as the suite observes it
    (its name in a ``.net``, its id otherwise) to its prefixed id."""
    import libsbml

    doc = libsbml.readSBMLFromString(sbml)
    model = doc.getModel()
    if model is None:
        raise CannotExpress("libSBML reads no model from its SBML")
    skip = {libsbml.SBML_MODEL, libsbml.SBML_UNIT_DEFINITION, libsbml.SBML_UNIT}
    els = doc.getListOfAllElements()
    elements = [els.get(i) for i in range(els.getSize())]
    ids = {
        e.getId(): PREFIX + e.getId()
        for e in elements
        if e.getTypeCode() not in skip and e.isSetId() and e.getId()
    }
    clash = sorted(set(ids.values()) & set(ids))
    if clash:
        raise CannotExpress(f"its ids already hold the prefixed names {clash}")
    for e in elements:
        for old, new in ids.items():
            e.renameSIdRefs(old, new)
    for e in elements:
        if e.getTypeCode() not in skip and e.isSetId() and e.getId() in ids:
            e.setId(ids[e.getId()])
    names: dict[str, str] = {}
    for s in model.getListOfSpecies():
        bare = s.getId()[len(PREFIX) :]
        key = s.getName() if fmt == "net" and s.isSetName() else bare
        names[key] = s.getId()
    return str(libsbml.writeSBMLToString(doc)), names


#: The three parameters each column's parameter ``q`` is written in, as
#: ``q = q__s * q__u + q__z`` (``unit_columns``).
SCALE, UNIT, SHIFT = "__s", "__u", "__z"


def unit_columns(sbml: str, columns: Sequence[str]) -> str:
    """``sbml`` (prefixed) with each of ``columns``' parameters ``q`` written,
    wherever a formula reads it, as ``q__s * q__u + q__z``, three new constant
    parameters, and ``q`` itself removed. The run sets ``q__s`` to the row's
    value, ``q__u`` to 1 and ``q__z`` to 0, so the formula is that value to the
    bit (``v·1 + 0`` is ``v`` in floating point). AMICI takes one absolute
    tolerance for all the columns of a run, and the judge holds each column to
    its own, ``atol/|p|``: the column of ``q__u`` is ``v·dx/dq``, which an
    absolute tolerance ``atol`` holds to exactly that, and at v = 0 the column
    of ``q__z`` is ``dx/dq``, held to ``atol`` as the judge holds it. The
    formula is written in place, not through an assignment rule: AMICI 1.0.1's
    code for an event assignment cannot read a rule's expression."""
    import libsbml

    doc = libsbml.readSBMLFromString(sbml)
    model = doc.getModel()
    ruled = {r.getVariable() for r in model.getListOfRules() if r.isSetVariable()}
    ruled |= {ia.getSymbol() for ia in model.getListOfInitialAssignments()}
    for ev in model.getListOfEvents():
        ruled |= {ea.getVariable() for ea in ev.getListOfEventAssignments()}
    els = doc.getListOfAllElements()
    elements = [els.get(i) for i in range(els.getSize())]
    taken = {e.getId() for e in elements if e.isSetId()}
    for q in columns:
        pid = PREFIX + q
        par = model.getParameter(pid)
        if par is None or pid in ruled:
            raise CannotExpress(
                f"the column {q} is no constant parameter of the model AMICI reads"
            )
        names = [pid + SCALE, pid + UNIT, pid + SHIFT]
        clash = [n for n in names if n in taken]
        if clash:
            raise CannotExpress(f"its ids already hold the names {clash}")
        for n, v in zip(names, (par.getValue(), 1.0, 0.0), strict=True):
            new = model.createParameter()
            new.setId(n)
            new.setValue(float(v))
            new.setConstant(True)
        formula = libsbml.parseL3Formula(f"{names[0]} * {names[1]} + {names[2]}")
        for e in elements:
            if not (hasattr(e, "isSetMath") and e.isSetMath()):
                continue
            math = e.getMath().deepCopy()
            math.replaceArgument(pid, formula)  # the root too, where it is the name
            e.setMath(math)
        model.removeParameter(pid)
    left = sorted(
        q
        for q in columns
        for e in elements
        if hasattr(e, "isSetMath") and e.isSetMath() and PREFIX + q in _names(e.getMath())
    )
    if left:
        raise CannotExpress(f"a formula still reads {left} after it was written in place")
    return str(libsbml.writeSBMLToString(doc))


def _names(node) -> set[str]:
    """Every name a math node reads, a function it calls among them."""
    import libsbml

    out, stack = set(), [node]
    while stack:
        n = stack.pop()
        if n.isName() or n.getType() == libsbml.AST_FUNCTION:
            out.add(n.getName())
        stack.extend(n.getChild(i) for i in range(n.getNumChildren()))
    return out


def columns_of(case) -> list[str]:
    """Every parameter a case takes a column of, on any point."""
    return sorted({q for sens in case.axes.sens for q in sens})


@dataclass
class Built:
    """AMICI's model of one case, and how its states map to the suite's
    species."""

    engine: object  # bngsim._check_amici.Engine
    names: dict[str, str]  # observed name -> AMICI state id
    seconds: float
    cached: bool
    free_ids: list[str] = field(default_factory=list)
    columns: frozenset[str] = frozenset()  # written as q__s * q__u + q__z

    @property
    def model(self):
        return self.engine.model


_BUILT: dict[tuple[str, str, str], Built] = {}
_FAILED: dict[tuple[str, str, str], str] = {}


def engine(case) -> Built:
    """The case's AMICI model, built once and cached (``CACHE``), loaded once
    per process. Raises ``CannotExpress`` where AMICI cannot be given it."""
    key = (case.name, case.fmt, case.model)
    if key in _BUILT:
        return _BUILT[key]
    if key in _FAILED:
        raise CannotExpress(_FAILED[key])
    try:
        built = _build(case)
    except Exception as e:
        if isinstance(e, CannotExpress):
            _FAILED[key] = str(e)
        raise
    _BUILT[key] = built
    return built


def _build(case) -> Built:
    # The SBML first: a case the converter cannot write is out with no AMICI.
    text, names = prefixed(sbml_of(case), case.fmt)
    columns = columns_of(case)
    text = unit_columns(text, columns)
    from bngsim import _check_amici as CA

    amici = CA._import_amici()
    # The suite's builds are kept apart from those of bngsim's own check, which
    # gets its own cache back once this one is built.
    held_dir, CA.CACHE_DIR = CA.CACHE_DIR, CACHE
    t0 = time.perf_counter()
    try:
        eng = CA.build_engine(amici, text)
    finally:
        CA.CACHE_DIR = held_dir
    if isinstance(eng, str):
        raise CannotExpress(eng)
    missing = [o for o in case.observe if o not in names]
    if missing:
        raise CannotExpress(f"AMICI's model has no species {missing} to observe")
    free = set(eng.free_ids)
    not_free = sorted(
        k
        for k in case.params
        if not (
            {PREFIX + k + x for x in (SCALE, UNIT, SHIFT)} <= free
            if k in columns
            else PREFIX + k in free
        )
    )
    if not_free:
        raise CannotExpress(
            f"AMICI holds {not_free} as expressions, not parameters the suite can set"
        )
    return Built(
        eng,
        names,
        time.perf_counter() - t0,
        bool(eng.cached),
        list(eng.free_ids),
        frozenset(columns),
    )


# ── What is out ─────────────────────────────────────────────────────────────


def point_out(case, p) -> str | None:
    """Why point ``p`` of ``case`` is not run in AMICI, or None."""
    from _case import SteadyState

    if isinstance(p.grid, SteadyState):
        return "a steady state: AMICI's steady-state solver is another method"
    if p.engine == "diffrax":
        return "bngsim's diffrax engine, which no AMICI run stands for"
    if p.engine in case.axes.plain_engines:
        return "a twin of an ode point on another of bngsim's backends: AMICI runs the ode point"
    owed = getattr(case.reference, "owed", None)
    if owed is not None:
        o = owed(case.values(p.row), p.sens)
        if o is not None:
            return f"owes a refusal ({o.refusal}): AMICI has none to give"
    permitted = getattr(case.reference, "permitted", None)
    if permitted is not None:
        o = permitted(case.values(p.row), p.sens)
        if o is not None and o.one_sided:
            return "one-sided columns: AMICI does not say which side it gives"
    return None


# ── One run ─────────────────────────────────────────────────────────────────


def timepoints(request: Mapping, window: tuple[float, float]) -> list[float]:
    """AMICI's output times for a grid's request over ``window``."""
    from _case import _linspace

    if "sample_times" in request:
        times = [float(t) for t in request["sample_times"]]
    else:
        times = _linspace(float(window[0]), float(window[1]), int(request["n_points"]))
    if not times or times[0] != float(window[0]):
        raise ValueError(
            f"the output times {times[:3]} do not start at the window's {window[0]!r}"
        )
    return times


def held(built, values: Mapping[str, float]) -> dict[str, float]:
    """What AMICI's free parameters must hold for the row ``values``: each
    value as itself, or as a column's ``q__s``, with ``q__u`` = 1, ``q__z`` = 0."""
    out: dict[str, float] = {}
    for name, v in values.items():
        if name in built.columns:
            pid = PREFIX + name
            out.update({pid + SCALE: float(v), pid + UNIT: 1.0, pid + SHIFT: 0.0})
        else:
            out[PREFIX + name] = float(v)
    return out


def column_ids(built, sens: Sequence[str], values: Mapping[str, float]) -> list[str]:
    """The parameter AMICI takes each column of: ``q__u``, or ``q__z`` where
    the row's value is 0."""
    return [PREFIX + q + (UNIT if float(values[q]) != 0 else SHIFT) for q in sens]


def unscale(sx: np.ndarray, sens: Sequence[str], values: Mapping[str, float]) -> np.ndarray:
    """AMICI's ``sx`` (time, column, state) as bngsim's ``dx/dp`` (time, state,
    column): a ``q__u`` column is ``v·dx/dq``, and is divided by v."""
    out = np.transpose(np.asarray(sx, dtype=float), (0, 2, 1)).copy()
    for j, q in enumerate(sens):
        v = float(values[q])
        if v != 0:
            out[:, :, j] /= v
    return out


def held_values(model, free_ids: Sequence[str], want: Mapping[str, float]) -> None:
    """Raise where AMICI holds another value than ``want`` (``held``), to the bit."""
    got = dict(zip(free_ids, (float(v) for v in model.get_unscaled_parameters()), strict=True))
    moved = {n: (v, got[n]) for n, v in want.items() if got[n] != v}
    if moved:
        raise RuntimeError(f"AMICI holds other values than the suite set: {moved}")


def set_parameters(model, built, values: Mapping[str, float]) -> None:
    """Each value exactly, with no parameter scaling; the values AMICI holds
    are read back."""
    import amici.sim.sundials as ss

    want = held(built, values)
    model.set_parameter_scale([ss.ParameterScaling_none] * len(built.free_ids))
    for pid, v in want.items():
        model.set_free_parameter_by_id(pid, v)
    held_values(model, built.free_ids, want)


def execute(case, p, request: Mapping, atol: float):
    """Run point ``p`` in AMICI: the ``_sweep.Ran`` it reports, or an
    ``AmiciFailure`` raised. One run, with every column the point asks for,
    each held to the judge's tolerance for it (``unit_columns``)."""
    import amici.sim.sundials as ss
    from bngsim._check_amici import _amici_log_to

    built = engine(case)
    model = built.model
    values = case.values(p.row)
    window = case.window(values)
    times = timepoints(request, window)
    budget = float(case.timeout)
    set_parameters(model, built, values)
    model.set_t0(float(window[0]))
    model.set_timepoints(times)
    solver = model.create_solver()
    solver.set_relative_tolerance(float(p.rtol))
    solver.set_absolute_tolerance(float(atol))
    solver.set_max_steps(MAX_STEPS)
    solver.set_max_time(budget)
    if p.sens:
        model.set_parameter_list(
            [built.free_ids.index(c) for c in column_ids(built, p.sens, values)]
        )
        solver.set_sensitivity_order(ss.SensitivityOrder_first)
        solver.set_sensitivity_method(ss.SensitivityMethod_forward)
        solver.set_internal_sensitivity_method(ss.InternalSensitivityMethod_staggered)
        solver.set_relative_tolerance_fsa(float(p.rtol))
        solver.set_absolute_tolerance_fsa(float(atol))
    else:
        solver.set_sensitivity_order(ss.SensitivityOrder_none)
    errors: list[str] = []
    with _amici_log_to(errors), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rd = model.simulate(solver=solver)
    held_values(model, built.free_ids, held(built, values))  # AMICI may recompute them
    status = int(rd.status)
    if status != 0:
        raise failure(status, status_name(status), errors, _t_last(rd), budget)
    back = {sid: name for name, sid in built.names.items()}
    states = [back.get(sid, f"~{sid}") for sid in built.engine.state_ids]
    sens = unscale(np.asarray(rd.sx, dtype=float), p.sens, values) if p.sens else None
    return S.Ran(
        times=np.asarray(rd.ts, dtype=float),
        species=np.asarray(rd.x, dtype=float),
        names=states,
        sens=sens,
        sens_params=list(p.sens),
        converged=True,
        work=_work(rd),
        backend=ENGINE,
    )


#: AMICI's simulation statuses (``amici/defines.h``), by name: AMICI's module
#: holds other constants with the same values (``AMICI_PREEQUILIBRATE`` is -1,
#: as ``AMICI_TOO_MUCH_WORK`` is), so a status is named from this list only.
STATUSES = (
    "AMICI_RECOVERABLE_ERROR",
    "AMICI_UNRECOVERABLE_ERROR",
    "AMICI_TOO_MUCH_WORK",
    "AMICI_TOO_MUCH_ACC",
    "AMICI_ERR_FAILURE",
    "AMICI_CONV_FAILURE",
    "AMICI_LSETUP_FAIL",
    "AMICI_RHSFUNC_FAIL",
    "AMICI_FIRST_RHSFUNC_ERR",
    "AMICI_RTFUNC_FAIL",
    "AMICI_LINESEARCH_FAIL",
    "AMICI_CONSTR_FAIL",
    "AMICI_ILL_INPUT",
    "AMICI_BAD_T",
    "AMICI_BAD_DKY",
    "AMICI_FIRST_QRHSFUNC_ERR",
    "AMICI_SRHSFUNC_FAIL",
    "AMICI_FIRST_SRHSFUNC_ERR",
    "AMICI_REPTD_SRHSFUNC_ERR",
    "AMICI_UNREC_SRHSFUNC_ERR",
    "AMICI_ERROR",
    "AMICI_NO_STEADY_STATE",
    "AMICI_DAMPING_FACTOR_ERROR",
    "AMICI_SINGULAR_JACOBIAN",
    "AMICI_NOT_IMPLEMENTED",
    "AMICI_MAX_TIME_EXCEEDED",
    "AMICI_NOT_RUN",
    "AMICI_T_OVERFLOW",
)


def status_name(status: int) -> str:
    """AMICI's name for a simulation status (``STATUSES``, valued from AMICI's
    module); a raw CVODES flag AMICI passes on is named by ``CV_FLAGS``. (AMICI's
    ``simulation_status_to_str`` prints to stdout for a status it cannot name.)"""
    import amici.sim.sundials as ss

    for n in STATUSES:
        if getattr(ss, n, None) == status:
            return n
    return CV_FLAGS.get(status, str(status))


def _t_last(rd) -> float | None:
    """Where a failed run stopped: its last output time that holds a finite
    state, as far as AMICI reports one."""
    try:
        x = np.asarray(rd.x, dtype=float)
        ts = np.asarray(rd.ts, dtype=float)
        ok = np.flatnonzero(np.isfinite(x).all(axis=1))
        return float(ts[ok[-1]]) if len(ok) else None
    except Exception:  # noqa: BLE001
        return None


def _work(rd) -> dict:
    """AMICI's counters at its last output time (they accumulate)."""
    out = {}
    for name, attr in (
        ("n_steps", "numsteps"),
        ("n_rhs_evals", "num_rhs_evals"),
        ("n_err_test_fails", "num_err_test_fails"),
        ("n_nonlin_conv_fails", "num_non_lin_solv_conv_fails"),
    ):
        v = np.asarray(getattr(rd, attr, []), dtype=float)
        if v.size:
            out[name] = int(v[-1])
    return out


# ── Identity ────────────────────────────────────────────────────────────────


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def sundials_version() -> str:
    """The SUNDIALS AMICI ships, from its installed configuration header."""
    import amici

    for header in (
        Path(amici.__file__)
        .resolve()
        .parent.glob("_installation/include/sundials/sundials_config.h")
    ):
        m = re.search(r'#define SUNDIALS_VERSION "([^"]+)"', header.read_text())
        if m:
            return m.group(1)
    return "?"


def identity() -> dict:
    """What an AMICI record's runs depend on: AMICI (version, commit, the
    SUNDIALS it ships), this module, and the bngsim whose converter writes the
    SBML and whose judge reads the runs."""
    import _draws as D
    import amici
    from bngsim._check_amici import amici_version

    version, commit = amici_version(amici)
    bn = D.build_identity()
    arm = _sha(Path(__file__).read_bytes())
    sundials = sundials_version()
    out = {
        "engine": ENGINE,
        "amici": version,
        "amici_commit": commit,
        "sundials": sundials,
        "arm_digest": arm,
        "bngsim": bn,
        "cache": str(CACHE),
        # What _draws_stats and the CLI read of a bngsim build, for the same fields.
        "git_rev": bn.get("git_rev"),
        "git_dirty": bn.get("git_dirty"),
    }
    out["id"] = _sha(f"{ENGINE}|{version}|{commit}|{sundials}|{arm}|{bn['id']}".encode())
    return out


# ── A record's selection ────────────────────────────────────────────────────

#: The file in a record that says which cases and points AMICI was not given.
COVERAGE = "amici_coverage.json"


def coverage(cases, log=print) -> dict[str, dict]:
    """Each case: whether AMICI can be given it (building it where it is not
    cached), and why not."""
    out: dict[str, dict] = {}
    for case in cases:
        try:
            b = engine(case)
        except CannotExpress as e:
            out[case.name] = {"in": False, "why": str(e)}
            log(f"  {case.name}: out: {e}")
            continue
        out[case.name] = {"in": True, "build_seconds": round(b.seconds, 1), "cached": b.cached}
    return out


def restrict(rows: dict, log=print) -> tuple[dict, dict]:
    """A record's selection (``_draws.select``'s rows) without what AMICI does
    not run: the rows kept, and the coverage, ``{"cases": ..., "points_out":
    {key: why}}``. A point is out by its kind (``point_out``); a case is out
    when AMICI cannot be given it (``coverage``), which is built only for the
    cases that keep a point."""
    points_out: dict[str, str] = {}
    keep: dict[str, tuple] = {}
    for row_id, (case, row, pts) in rows.items():
        left = []
        for p in pts:
            why = point_out(case, p)
            if why is None:
                left.append(p)
            else:
                points_out[case.key(p)] = why
        if left:
            keep[row_id] = (case, row, left)
    cases = {case.name: case for case, _, _ in keep.values()}
    cover = coverage(cases.values(), log=log)
    out: dict[str, tuple] = {}
    for row_id, (case, row, pts) in keep.items():
        if cover[case.name]["in"]:
            out[row_id] = (case, row, pts)
        else:
            for p in pts:
                points_out[case.key(p)] = f"case out: {cover[case.name]['why']}"
    return out, {"cases": cover, "points_out": points_out}


def write_coverage(root: Path, cover: dict) -> None:
    """Merge ``cover`` into the record's coverage file."""
    import json

    path = Path(root) / COVERAGE
    have = json.loads(path.read_text()) if path.exists() else {"cases": {}, "points_out": {}}
    for k in ("cases", "points_out"):
        have[k].update(cover[k])
    for c in have["cases"].values():  # whether a build was cached is not the record's
        c.pop("cached", None)
    path.write_text(json.dumps(have, indent=1, sort_keys=True) + "\n")
