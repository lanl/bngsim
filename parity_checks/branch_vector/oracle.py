"""The held copy against the discontinuity suite's specs (issue #2051).

``python oracle.py`` runs every case with a spec; ``--case NAME`` runs one.
The README says what each check reads and what it does not.
"""

from __future__ import annotations

import argparse
import bisect
import ctypes
import hashlib
import json
import math
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]
_SUITE = _REPO / "parity_checks" / "discontinuity"
if str(_SUITE) not in sys.path:
    sys.path.insert(0, str(_SUITE))

import _sweep  # noqa: E402
import bngsim  # noqa: E402
from _cases import CASES  # noqa: E402
from bngsim import _codegen as cg  # noqa: E402
from bngsim._held import HeldModel, held_model  # noqa: E402

EPS = float(np.finfo(float).eps)
#: A central difference agrees at one of four steps or not at all: noise
#: falls as 1/h and truncation grows as h^2. The smallest is for a value that
#: moves by orders of magnitude over a small step, a Gaussian's tail.
_STEPS = (1e-9, 1e-7, 1e-5, 1e-3)
#: The derivatives' agreement with the central differences, relative.
FD_RTOL = 1e-6
#: The derivatives are read where every residual is at least this far from 0,
#: relative to the largest state, so no difference straddles a surface.
FD_MARGIN = 1e-4


# ─── Generated C ──────────────────────────────────────────────────────────────


class _CodegenUserData(ctypes.Structure):
    _fields_ = [
        ("param_values", ctypes.POINTER(ctypes.c_double)),
        ("tfun_ctx", ctypes.c_void_p),
        ("tfun_eval", ctypes.c_void_p),
    ]


class _SensUserData(ctypes.Structure):
    _fields_ = [
        ("param_values", ctypes.POINTER(ctypes.c_double)),
        ("plist", ctypes.POINTER(ctypes.c_int)),
        ("n_sens", ctypes.c_int),
    ]


_TFUN = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_int, ctypes.c_double, ctypes.c_void_p)


def _table_value(table: dict, x: float) -> float:
    """A table's value at ``x``, as ``TableFunction::evaluate_at`` reads it,
    operation for operation, for a held copy that keeps a table its texts
    still read (one over a constant, which no branch holds)."""
    xs, ys = table["xs"], table["ys"]
    if math.isnan(x):
        return math.nan
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    i = min(max(bisect.bisect_right(xs, x) - 1, 0), len(xs) - 2)
    if table["method"] == "step":
        return ys[i]
    frac = (x - xs[i]) / (xs[i + 1] - xs[i])
    return ys[i] + frac * (ys[i + 1] - ys[i])


class Compiled:
    """A held copy's generated C, built with ``-ffp-contract=off`` as every
    codegen build is, through ctypes: its right-hand side, its dense Jacobian
    where the model has one, and its sensitivity right-hand side where it
    has one. The parameters, the branch slots among them, are passed at each
    call."""

    def __init__(self, held: HeldModel, cache: Path):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # A Simulator attaches the functional Jacobian the C is built from: one that runs
            # the model it is given, where the default's runs its own held copy of it.
            bngsim.Simulator(held.model, method="ode", switches="live")
            src, self.has_sens = cg.generate_combined_from_model(held.model)
        old = cg.CACHE_DIR
        cg.CACHE_DIR = cache
        try:
            so = cg.compile_rhs(src, hashlib.sha256(src.encode()).hexdigest()[:16])
        finally:
            cg.CACHE_DIR = old
        self.source = src
        data = held.model._core.codegen_data()
        self.n_sp = len(data["species"])
        self.n_par = len(data["parameters"])
        self.lib = ctypes.CDLL(str(so))
        tables = list(held.model._core.table_function_tables)
        self._tfun = _TFUN(lambda k, x, _ctx: _table_value(tables[k], x))
        dp = ctypes.POINTER(ctypes.c_double)
        self.lib.bngsim_codegen_rhs.restype = ctypes.c_int
        self.lib.bngsim_codegen_rhs.argtypes = [ctypes.c_double, dp, dp, ctypes.c_void_p]
        self.has_jac = hasattr(self.lib, "bngsim_codegen_jac")
        if self.has_jac:
            self.lib.bngsim_codegen_jac.restype = ctypes.c_int
            self.lib.bngsim_codegen_jac.argtypes = [ctypes.c_double, dp, dp, ctypes.c_void_p]
        if self.has_sens:
            self.lib.bngsim_codegen_sens_rhs.restype = ctypes.c_int
            self.lib.bngsim_codegen_sens_rhs.argtypes = [
                ctypes.c_int,
                ctypes.c_double,
                dp,
                dp,
                ctypes.c_int,
                dp,
                dp,
                ctypes.c_void_p,
                dp,
                dp,
            ]

    def f(self, t: float, y, p) -> np.ndarray:
        pbuf = (ctypes.c_double * self.n_par)(*p)
        ud = _CodegenUserData(
            ctypes.cast(pbuf, ctypes.POINTER(ctypes.c_double)),
            None,
            ctypes.cast(self._tfun, ctypes.c_void_p),
        )
        out = (ctypes.c_double * self.n_sp)()
        rc = self.lib.bngsim_codegen_rhs(
            float(t), (ctypes.c_double * self.n_sp)(*y), out, ctypes.byref(ud)
        )
        if rc != 0:
            raise RuntimeError(f"the generated right-hand side returned {rc}")
        return np.array(list(out))

    def jac(self, t: float, y, p) -> np.ndarray | None:
        if not self.has_jac:
            return None
        pbuf = (ctypes.c_double * self.n_par)(*p)
        ud = _CodegenUserData(
            ctypes.cast(pbuf, ctypes.POINTER(ctypes.c_double)),
            None,
            ctypes.cast(self._tfun, ctypes.c_void_p),
        )
        buf = (ctypes.c_double * (self.n_sp * self.n_sp))()
        rc = self.lib.bngsim_codegen_jac(
            float(t), (ctypes.c_double * self.n_sp)(*y), buf, ctypes.byref(ud)
        )
        if rc != 0:
            raise RuntimeError(f"the generated Jacobian returned {rc}")
        return np.array(list(buf)).reshape(self.n_sp, self.n_sp).T

    def sens_rhs(self, t: float, y, p, ip: int, ys) -> np.ndarray:
        pbuf = (ctypes.c_double * self.n_par)(*p)
        ud = _SensUserData(pbuf, (ctypes.c_int * 1)(int(ip)), 1)
        out = (ctypes.c_double * self.n_sp)()
        scratch = [(ctypes.c_double * self.n_sp)() for _ in range(3)]
        rc = self.lib.bngsim_codegen_sens_rhs(
            1,
            float(t),
            (ctypes.c_double * self.n_sp)(*y),
            scratch[0],
            0,
            (ctypes.c_double * self.n_sp)(*ys),
            out,
            ctypes.byref(ud),
            scratch[1],
            scratch[2],
        )
        if rc != 0:
            raise RuntimeError(f"the generated sensitivity right-hand side returned {rc}")
        return np.array(list(out))


# ─── The checks ───────────────────────────────────────────────────────────────


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    """Bit for bit, a NaN matching a NaN."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    both_nan = np.isnan(a) & np.isnan(b)
    return bool(np.all(both_nan | ((a == b) & (np.signbit(a) == np.signbit(b)))))


def _fd_ratio(analytic, plus, minus, step: float, noise) -> np.ndarray:
    fd = (np.asarray(plus) - np.asarray(minus)) / step
    return np.abs(fd - analytic) / (
        FD_RTOL * np.maximum(np.abs(analytic), np.abs(fd)) + 8.0 * noise / abs(step) + 1e-300
    )


def _noise(analytic: np.ndarray, rhs, x: list[float], j: int, f0: np.ndarray) -> np.ndarray:
    """The rounding noise of each entry of ``rhs`` near ``x``, measured: what is
    left of its change over steps of 16 to 65,536 ulps in ``x[j]`` once the
    derivative's share is taken off. A value that cancels (``kf - kf/6*A`` at
    ``A = 6``) carries the rounding of the terms it cancels, which its own
    size does not show. The steps stay below 1e-11 of ``x[j]``, where a
    curvature's share is far below the noise of the differences read."""
    out = EPS * np.abs(f0)
    unit = abs(x[j]) if x[j] != 0.0 else 1.0
    for k in (16, -16, 128, -128, 1024, -1024, 8192, -8192, 65536, -65536):
        xk = list(x)
        xk[j] = x[j] + k * EPS * unit
        fk = np.asarray(rhs(xk))
        if np.all(np.isfinite(fk)):
            out = np.maximum(out, np.abs(fk - f0 - (xk[j] - x[j]) * analytic))
    return out


def _fd_worst(analytic: np.ndarray, rhs, x: list[float], j: int) -> float:
    """The smallest, over the steps, of the worst ratio of the error in a
    column of derivatives to what a central difference resolves in
    ``x[j]``."""
    f0 = np.asarray(rhs(list(x)))
    if not np.all(np.isfinite(f0)):
        return 0.0
    noise = _noise(analytic, rhs, x, j, f0)
    best = None
    for rel in _STEPS:
        h = rel * abs(x[j]) if x[j] != 0.0 else rel
        xp, xm = list(x), list(x)
        xp[j], xm[j] = x[j] + h, x[j] - h
        step = xp[j] - xm[j]
        if step == 0.0:
            continue
        fp, fm = rhs(xp), rhs(xm)
        if not (np.all(np.isfinite(fp)) and np.all(np.isfinite(fm))):
            continue
        r = _fd_ratio(analytic, fp, fm, step, noise)
        best = r if best is None else np.minimum(best, r)
    return 0.0 if best is None else float(np.max(best))


def _project(spec, t: float, y: np.ndarray, at: dict, i: int) -> np.ndarray | None:
    """``y`` put on spec surface ``i`` by moving the one state its residual
    reads, or ``None`` where it reads more than one or none."""
    g0 = spec.g_values(t, y, at)[i]
    reads = []
    for j in range(len(y)):
        yp = y.copy()
        yp[j] += 1.0
        if spec.g_values(t, yp, at)[i] != g0:
            reads.append(j)
    if len(reads) != 1:
        return None
    (j,) = reads
    out = y.copy()
    for _ in range(4):
        g = spec.g_values(t, out, at)[i]
        if g == 0:
            return out
        yp = out.copy()
        yp[j] += 1.0
        slope = spec.g_values(t, yp, at)[i] - g
        out[j] -= g / slope
    return out if spec.g_values(t, out, at)[i] == 0 else None


def _mirrors(spec, states, order, at, away, sides, per_surface: int = 8):
    """States reflected across each spec surface that one spec state reads:
    ``(n, i, y)`` with ``y`` state ``n`` moved past surface ``i`` as far as
    it was before it. The states nearest the surface and a spread of the
    rest."""
    out = []
    if not states:
        return out
    n_g = len(sides[0])
    for i in range(n_g):
        near = sorted((n for n in range(len(states)) if away[n]), key=lambda n: abs(sides[n][i]))
        if not near:
            continue
        step = max(1, len(near) // max(1, per_surface - 3))
        picked = list(dict.fromkeys(near[:3] + near[3::step]))[:per_surface]
        for n in picked:
            t, y = states[n]
            ys = y[order].astype(float)
            on = _project(spec, t, ys, at, i)
            if on is None:
                break
            moved = 2.0 * on - ys
            full = np.array(y, dtype=float)
            full[order] = moved
            out.append((n, i, full))
    return out


class _Plain:
    """A model with no branch slots, for :class:`Compiled`."""

    def __init__(self, model):
        self.model = model


class _Case:
    """One case's checks, its problems and its counts."""

    def __init__(self, case):
        self.case = case
        self.problems: list[str] = []
        self.counts = {
            "states": 0,
            "today": 0,
            "spec": 0,
            "mirrored": 0,
            "past": 0,
            "clamped": 0,
            "refused": 0,
            "c": 0,
            "jacobian": 0,
            "sensitivity": 0,
            "interpreter_jacobian": 0,
            "c_as_today": 0,
        }
        #: The model as the previous engine has it, this row and its C, for a state
        #: where the held copy's C and interpreter differ (``_c``).
        self._plain = None
        self._plain_c: Compiled | None = None
        self._cache: Path | None = None

    def add(self, text: str) -> None:
        if len(self.problems) < 40:
            self.problems.append(text)

    def run(self, cache: Path) -> dict:
        case = self.case
        spec = case.spec
        names = list(_sweep.load(case).species_names)
        order = [names.index(s) for s in spec.states]
        comp: Compiled | None = None
        self._cache = cache
        for row in case.spec_check_rows():
            values = case.values(row)
            where = case.row_id(row)
            model = _sweep.prepare(case, values)
            states = _sweep.spec_states(case, values, model, where, self.problems)
            if states is None:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                held = held_model(model)
            if comp is None:
                comp = Compiled(held, cache)
            self._plain = model.clone()
            for k, at in enumerate(_sweep.spec_settings(spec, values)):
                for q, v in at.items():
                    held.set_param(q, v)
                    self._plain.set_param(q, v)
                label = f"{where} at {'its values' if k == 0 else 'moved values'}"
                self._setting(held, comp, spec, order, states, at, label)
            _sweep.prepare(case, values)
        return {"case": case.name, "problems": self.problems, **self.counts}

    def _setting(self, held, comp, spec, order, states, at, label) -> None:
        sides = [spec.g_values(t, y[order], at) for t, y in states]
        away = [all(abs(v) > _sweep.SPEC_MARGIN for v in g) for g in sides]
        n_run = len(states)
        # A run that stops at a surface (a drain) never puts a state past
        # it, so each surface one spec state reads is also read from states
        # reflected across it.
        pairs = []
        states = list(states)
        for n, _i, y in _mirrors(spec, states, order, at, away, sides):
            g = spec.g_values(states[n][0], y[order], at)
            if not all(abs(v) > _sweep.SPEC_MARGIN for v in g):
                continue
            pairs.append((n, len(states)))
            states.append((states[n][0], y))
            sides.append(g)
            away.append(True)
        signs = [[int(v > 0) for v in g] for g in sides]
        bs = []
        for (t, y), ok in zip(states, away, strict=True):
            bs.append(held.live_branches(t, y) if ok else None)
        # Each two-state slot's spec surface: the one whose sides its b
        # agrees with (or is the other of) at every state away from them.
        match = self._match(held, bs, signs)
        for n, ((t, y), ok) in enumerate(zip(states, away, strict=True)):
            if ok:
                self._state(held, comp, spec, order, t, y, at, bs[n], signs[n], label, n >= n_run)
        # Past a surface with the branch held: each pair of states either side
        # of a crossing, the branch of each read at the other.
        pairs += [(a, a + 1) for a in range(n_run - 1)]
        for a, b_ in pairs:
            if not (away[a] and away[b_]) or signs[a] == signs[b_]:
                continue
            for src, dst in ((a, b_), (b_, a)):
                self._past(held, comp, spec, order, states, bs, signs, match, at, src, dst, label)

    def _state(self, held, comp, spec, order, t, y, at, b, signs, label, mirrored) -> None:
        """One state on its own side of every surface, its branches set."""
        self.counts["mirrored" if mirrored else "states"] += 1
        label = f"{label}, t={t:.10g}{', reflected' if mirrored else ''}"
        yl = list(map(float, y))
        held.set_branches(b)
        live = np.array(held._live._eval_rhs(float(t), yl))
        try:
            f = np.array(held.rhs(t, yl))
        except bngsim.SimulationError as e:
            if mirrored and e.code == "solver.branch_not_finite":
                self.counts["refused"] += 1
                return
            self.add(f"{label}: refused on its own side: {e}")
            return
        if _same(f, live):
            self.counts["today"] += 1
        else:
            self.add(
                f"{label}: the held copy's flows {f.tolist()} are not "
                f"the previous engine's {live.tolist()}"
            )
        try:
            want = np.asarray(spec.flows(t, y[order], at, signs), dtype=float)
        except (ZeroDivisionError, OverflowError, ValueError):
            want = None
        if want is None or not np.all(np.isfinite(want)):
            # Only a reflected state may land where the spec has no value.
            if not mirrored:
                self.add(f"{label}: the spec has no finite value here")
            return
        self._spec(f[order], want, f"{label}, branches {signs}")
        self._c(comp, held, t, yl, f, label)
        self._derivatives(comp, held, spec, order, t, y, at, label)

    def _match(self, held, bs, signs) -> dict[int, tuple[int, bool]]:
        """Each slot's spec surface and whether b runs with its side (True)
        or against it."""
        out: dict[int, tuple[int, bool]] = {}
        rows = [(b, s) for b, s in zip(bs, signs, strict=True) if b is not None]
        for k, slot in enumerate(held.slots):
            if slot.construct not in ("compare", "abs", "max", "min", "clamp"):
                continue
            for i in range(len(rows[0][1]) if rows else 0):
                with_ = all((b[k] != 0) == bool(s[i]) for b, s in rows)
                against = all((b[k] != 0) != bool(s[i]) for b, s in rows)
                if with_ or against:
                    out[k] = (i, with_)
                    break
        return out

    def _past(self, held, comp, spec, order, states, bs, signs, match, at, src, dst, label):
        t, y = states[dst]
        yl = list(map(float, y))
        held.set_branches(bs[src])
        where = f"{label}, t={t:.10g}, branches {signs[src]} held from t={states[src][0]:.10g}"
        # The surfaces whose held branch is read at the surface here (D8).
        ys = y[order].copy()
        clamped = 0
        for k, slot in enumerate(held.slots):
            marks = held_marks(held, slot.switch)
            if not marks or k not in match:
                continue
            side_held = 0 if bs[src][k] != 0 else 1
            side_now = 0 if bs[dst][k] != 0 else 1
            if side_held == side_now or side_held not in marks:
                continue
            i, _ = match[k]
            moved = _project(spec, t, ys, at, i)
            if moved is None:
                self.add(f"{where}: spec surface {i} cannot be put on for switch {slot.switch}")
                return
            ys = moved
            clamped += 1
        # The spec's flows there; a branch not finite even on its surface
        # (z^(a - 1) with a below 1) has none, and is refused by name.
        try:
            want = np.asarray(spec.flows(t, ys, at, signs[src]), dtype=float)
            finite = bool(np.all(np.isfinite(want)))
        except (ZeroDivisionError, OverflowError, ValueError):
            want, finite = None, False
        try:
            f = np.array(held.rhs(t, yl))
        except bngsim.SimulationError as e:
            if e.code != "solver.branch_not_finite":
                self.add(f"{where}: {e}")
                return
            self.counts["refused"] += 1
            if not any(r.switch == e.details["switch"] for r in held.refusals):
                self.add(f"{where}: refused for a switch the table does not mark: {e}")
            elif not e.details["on_surface"] and finite:
                self.add(f"{where}: refused, but the spec is finite on the surface here: {e}")
            return
        self.counts["past"] += 1
        self.counts["clamped"] += clamped
        if not finite:
            if clamped:
                self.add(
                    f"{where}: the spec is not finite on the surface here, "
                    f"and the held copy gives {f.tolist()} rather than a refusal"
                )
            return
        if not np.all(np.isfinite(f)):
            self.add(f"{where}: the held copy's flows are not finite: {f.tolist()}")
        self._spec(f[order], want, where)
        self._c(comp, held, t, yl, f, where)
        g = spec.g_values(t, y[order], at)
        if all(abs(v) > FD_MARGIN * max(1.0, float(np.max(np.abs(y)))) for v in g):
            self._derivatives(comp, held, spec, order, t, y, at, where)

    def _spec(self, f: np.ndarray, want: np.ndarray, where: str) -> None:
        scale = max(1.0, float(np.max(np.abs(want))))
        if np.allclose(f, want, rtol=_sweep.SPEC_RTOL_MATCH, atol=1e-12 * scale):
            self.counts["spec"] += 1
        else:
            self.add(f"{where}: the held copy's flows {f.tolist()}, the spec's {want.tolist()}")

    def _c(self, comp: Compiled, held, t, yl, f, where) -> None:
        p = list(map(float, held.model._core.get_param_values()))
        fc = comp.f(t, yl, p)
        if _same(fc, f):
            self.counts["c"] += 1
            return
        # The previous engine, at the same state: a difference its own C and
        # interpreter show too, value for value, is in arithmetic no branch
        # reads (ExprTk and C divide 0.5*kx/(w*sqrt(pi)) an ulp apart).
        plain = self._plain
        if self._plain_c is None:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                self._plain_c = Compiled(_Plain(plain.clone()), self._cache)
        pc = self._plain_c.f(t, yl, list(map(float, plain._core.get_param_values())))
        pi = np.array(plain._core._eval_rhs(float(t), list(yl)))
        if _same(pc, fc) and _same(pi, f):
            self.counts["c_as_today"] += 1
        else:
            self.add(f"{where}: generated C gives {fc.tolist()}, the interpreter {f.tolist()}")

    def _derivatives(self, comp, held, spec, order, t, y, at, where) -> None:
        g = spec.g_values(t, y[order], at)
        if not all(abs(v) > FD_MARGIN * max(1.0, float(np.max(np.abs(y)))) for v in g):
            return
        core = held.model._core
        p = list(map(float, core.get_param_values()))
        yl = list(map(float, y))
        n = len(yl)

        def rhs_y(x):
            return comp.f(t, x, p)

        jac = comp.jac(t, yl, p)
        if jac is not None:
            worst = max(_fd_worst(jac[:, j], rhs_y, yl, j) for j in range(n))
            if worst <= 1.0:
                self.counts["jacobian"] += 1
            else:
                self.add(
                    f"{where}: the generated Jacobian is off its central difference ({worst:.3g})"
                )
        if core.analytical_jacobian_complete:
            flat = np.array(core._dense_analytical_jacobian(float(t), yl))
            ij = flat.reshape(n, n).T

            def rhs_i(x):
                return np.array(core._eval_rhs(float(t), list(x)))

            worst = max(_fd_worst(ij[:, j], rhs_i, yl, j) for j in range(n))
            if worst <= 1.0:
                self.counts["interpreter_jacobian"] += 1
            else:
                self.add(
                    f"{where}: the interpreter's Jacobian is off its central difference ({worst:.3g})"
                )
        if comp.has_sens:
            names = [q["name"] for q in core.codegen_data()["parameters"]]
            worst = 0.0
            zero = [0.0] * n
            for j in range(n):
                e = [0.0] * n
                e[j] = 1.0
                jv = comp.sens_rhs(t, yl, p, 0, e) - comp.sens_rhs(t, yl, p, 0, zero)
                worst = max(worst, _fd_worst(jv, rhs_y, yl, j))
            for q in spec.params:
                dfdp = comp.sens_rhs(t, yl, p, names.index(q), zero)
                v0 = float(at[q])

                # Set through the model, so a derived parameter that reads q
                # moves with it.
                def rhs_p(x, q=q, v0=v0):
                    held.model.set_param(q, x[0])
                    try:
                        return comp.f(t, yl, list(map(float, core.get_param_values())))
                    finally:
                        held.model.set_param(q, v0)

                worst = max(worst, _fd_worst(dfdp, rhs_p, [v0], 0))
            if worst <= 1.0:
                self.counts["sensitivity"] += 1
            else:
                self.add(
                    f"{where}: the generated sensitivity right-hand side is off its central "
                    f"difference ({worst:.3g})"
                )


def held_marks(held: HeldModel, switch: int) -> set[int]:
    """The sides of a switch the table marks not finite past its surface, and
    not refused on it: the sides the held copy reads at the surface. One whose
    marks on the surface are all in parts read by their limit is so read too."""
    quiet = set(held.table.quiet)
    refused = {(m.switch, m.side) for m in held.table.marks if m.on_surface} - quiet
    past = {(m.switch, m.side) for m in held.table.marks if not m.on_surface} - refused
    return {side for k, side in past | quiet if k == switch}


def check_case(case, cache: Path) -> dict:
    """One case's checks: see the README."""
    return _Case(case).run(cache)


def spec_cases(names: list[str] | None = None) -> list:
    out = [c for c in CASES if c.spec is not None]
    if names:
        out = [c for c in out if c.name in names]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--case", action="append", help="a case to run (default: every case with a spec)"
    )
    ap.add_argument("--json", help="write each case's row to this file, one per line")
    args = ap.parse_args(argv)
    total = 0
    rows = []
    with tempfile.TemporaryDirectory(prefix="branch-vector-") as d:
        for case in spec_cases(args.case):
            row = check_case(case, Path(d))
            rows.append(row)
            total += len(row["problems"])
            counts = ", ".join(f"{k} {v}" for k, v in row.items() if k not in ("case", "problems"))
            print(f"{case.name}: {len(row['problems'])} problems; {counts}", flush=True)
            for p in row["problems"][:5]:
                print(f"    {p}", flush=True)
    if args.json:
        Path(args.json).write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(rows)} cases, {total} problems")
    return 1 if total else 0


if __name__ == "__main__":
    raise SystemExit(main())
