"""Issue #2047: a comoving case over a law cut into many cells with one value.

Where a parameter moves the onset of a singular power, the comoving plan writes
every clock-reading law's derivative along the shift, cell by cell, over the
cells its clock guards cut it into, and joins the cells back into one
``Piecewise``. Sympy's ``Piecewise`` joins neighbouring pieces with one value by
putting the ``Or`` of their conditions into conjunctive normal form, and each
condition is an ``And`` over all of the law's guards, so that form grows
exponentially with the number of cells joined. BioModels' MODEL1112110002 reads
an insulin law that 93 time guards cut into 94 cells, every one of them 0 under
the case its glucose law's onset makes; since #2275 let that model's laws parse,
its build with sensitivities never returned, and the derivation budget could not
stop it, because it is read between steps and this was one sympy call.

The models here have the same shape, made small: a window whose onset ``on``
moves (``X' = k(t)·X``, as in ``test_sens_comoving_onset``) and a second law over
46 narrow time windows (``Y' = kp(t)·Y``). On main the second law's cells take
more than a minute past four windows.

Every column is checked against the closed form: ``ln X = k0·t + k1·D·B(U)``
with ``U = clip((t-on)/D, 0, 1)`` and ``B(U) = U^a/a − U^(a+1)/(a+1)``, and
``ln Y = kd·P(t) + on·G(t)``, with ``P`` the integral of the pulse train and ``G``
the time spent in the gate that ``on`` is read under.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import bngsim
import numpy as np
import pytest

sp = pytest.importorskip("sympy")

K0, K1, A, ON, D, KD = 0.1, 1.0, 1.5, 1.0, 2.0, 0.5
PARAMS = ("on", "kd")
HEIGHT, WIDTH = 10.0, 0.02
GATE = (1.23, 3.33)

NET = """\
begin parameters
    1 k0  {k0}
    2 k1  {k1}
    3 a   {a}
    4 on  {on}
    5 D   {D}
    6 kd  {kd}
end parameters
begin functions
    1 s() if(((time()>=on)&&(time()<=(on+D))),((time()-on)/D),0)
    2 k() k0+((k1*(s()^(a-1)))*(1-s()))
    3 pulse() {pulse}
    4 kp() {kp}
end functions
begin species
    1 X() 1
    2 Y() 1
end species
begin reactions
    1 1 1,1 k #_R1
    2 2 2,2 kp #_R2
end reactions
"""

# The law the case reads ``on`` through: not at all, so every cell is 0 under
# the case (MODEL1112110002's shape), or inside a gate, so the cells are a run of
# 0, a run of 1 and a run of 0 again, one run of each kind.
KP = {
    "every cell zero": "kd*pulse()",
    "a run on each side": f"(kd*pulse())+if(((time()>{GATE[0]})&&(time()<{GATE[1]})),on,0)",
}


def _windows(n: int) -> list[tuple[float, float]]:
    return [(round(0.1 * i + 0.05, 2), round(0.1 * i + 0.05 + WIDTH, 2)) for i in range(n)]


def _net(n: int, kp: str) -> str:
    chain = "0"
    for lo, hi in reversed(_windows(n)):
        chain = f"if(((time()>={lo:.2f})&&(time()<={hi:.2f})),{HEIGHT:g},{chain})"
    return NET.format(k0=K0, k1=K1, a=A, on=ON, D=D, kd=KD, pulse=chain, kp=KP[kp])


def closed_form(n: int, kp: str, t: np.ndarray) -> dict[tuple[str, str], np.ndarray]:
    """``∂X/∂p`` and ``∂Y/∂p`` for each parameter, keyed ``(species, p)``."""
    U = np.clip((t - ON) / D, 0.0, 1.0)
    pulse_x = np.where((t >= ON) & (t <= ON + D), U ** (A - 1) * (1.0 - U), 0.0)
    B = U**A / A - U ** (A + 1) / (A + 1)
    X = np.exp(K0 * t + K1 * D * B)
    P = sum(HEIGHT * np.clip(t - lo, 0.0, hi - lo) for lo, hi in _windows(n))
    G = np.clip(t, *GATE) - GATE[0] if kp == "a run on each side" else np.zeros_like(t)
    Y = np.exp(KD * P + ON * G)
    return {
        ("X()", "on"): X * (-K1 * pulse_x),
        ("X()", "kd"): np.zeros_like(t),
        ("Y()", "on"): Y * G,
        ("Y()", "kd"): Y * P,
    }


def _worst(model, result, exact) -> dict[str, float]:
    """Each column's largest error, relative to the largest of its species' columns."""
    S = np.asarray(result.sensitivities)
    names = list(model.species_names)
    scale = {
        sp_name: max(float(np.max(np.abs(exact[sp_name, p]))) for p in PARAMS)
        for sp_name in ("X()", "Y()")
    }
    return {
        f"{sp_name} {p}": float(
            np.max(np.abs(S[:, names.index(sp_name), j] - exact[sp_name, p])) / scale[sp_name]
        )
        for sp_name in ("X()", "Y()")
        for j, p in enumerate(PARAMS)
    }


@pytest.mark.previous_engine
def test_the_cells_handed_to_sympy_never_have_one_value_twice_in_a_row(tmp_path, monkeypatch):
    """The cheap guard, and the one that fails on main at once: neighbouring
    cells with one value are joined before ``Piecewise`` sees them. On main the
    gated law hands it a run of 0 at every window, and this fails at the first."""
    from bngsim import _codegen as cg
    from sympy.functions.elementary.piecewise import Piecewise

    # A cache of its own: the suite's persists across runs, and a library built
    # by an earlier run is loaded without the plan ever reaching the join.
    monkeypatch.setattr(cg, "CACHE_DIR", tmp_path / "cache")
    handed: list[list] = []
    new = Piecewise.__new__

    def watched(cls, *args, **options):
        caller = sys._getframe(1).f_code.co_name
        if caller in ("removes_a_power", "_piecewise_over_cells"):
            values = [value for value, _cond in args]
            handed.append(values)
            twice = [i for i in range(1, len(values)) if values[i] == values[i - 1]]
            if twice:
                # A BaseException, so the plan's own handler does not take it.
                pytest.fail(f"cells {twice} repeat the value before them: {values}")
        return new(cls, *args, **options)

    monkeypatch.setattr(Piecewise, "__new__", watched)
    path = tmp_path / "windows.net"
    path.write_text(_net(2, "a run on each side"))
    model = bngsim.Model.from_net(str(path))
    sim = bngsim.Simulator(model, method="ode", sensitivity_params=list(PARAMS))
    assert sim.has_analytic_sens_rhs, sim.sens_rhs_decline_reason
    # Not vacuous: the gated law reached the join, as a run of 0 under one
    # condition and the run of 1 and the run of 0 after it.
    assert [0, 1, 0] in handed, handed


# The build and the run in a process of their own: on main the build never
# returns, and a test in this process would hold its worker with it.
_SCRIPT = """\
import json, sys
import bngsim
import numpy as np
model = bngsim.Model.from_{reader}(sys.argv[1])
sim = bngsim.Simulator(model, method="ode", sensitivity_params=sys.argv[2].split(","))
report = {{"analytic": sim.has_analytic_sens_rhs, "decline": sim.sens_rhs_decline_reason}}
if {run}:
    result = sim.run(t_span=(0.0, 6.0), n_points=61, rtol=1e-10, atol=1e-12)
    report["time"] = list(result.time)
    report["species"] = list(model.species_names)
    report["sens"] = np.asarray(result.sensitivities).tolist()
print(json.dumps(report))
"""

# Each build below takes about 1.5 s on an M-series Mac and the whole process
# about 3 s; CI's Macs run about four times slower, and a build under the
# sanitizers more (sanitizers.yml sets the scale).
_BOUND_S = 60.0 * float(os.environ.get("BNGSIM_TEST_TIMEOUT_SCALE", "").strip() or 1)


def _build_apart(tmp_path, path: Path, reader: str, params, run: bool) -> dict:
    # No derivation budget: past its 20 s the build declines the analytic columns,
    # and a busy sanitizer runner took that long (#2531). The bound above is what
    # holds a build that does not return.
    env = {
        **os.environ,
        "BNGSIM_CODEGEN_CACHE_DIR": str(tmp_path / "cache"),
        "BNGSIM_SENS_DERIV_BUDGET_S": "inf",
    }
    try:
        out = subprocess.run(
            [
                sys.executable,
                "-c",
                _SCRIPT.format(reader=reader, run=run),
                str(path),
                ",".join(params),
            ],
            capture_output=True,
            text=True,
            timeout=_BOUND_S,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"the build did not return within {_BOUND_S:g} s")
    assert out.returncode == 0, out.stderr[-4000:]
    return json.loads(out.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("kp", list(KP))
def test_forty_six_windows_build_and_every_column_matches_the_closed_form(tmp_path, kp):
    path = tmp_path / "windows.net"
    path.write_text(_net(46, kp))
    report = _build_apart(tmp_path, path, "net", PARAMS, run=True)
    assert report["analytic"], report["decline"]
    t = np.asarray(report["time"])
    S = np.asarray(report["sens"])
    exact = closed_form(46, kp, t)
    errors = {}
    for species in ("X()", "Y()"):
        i = report["species"].index(species)
        scale = max(float(np.max(np.abs(exact[species, p]))) for p in PARAMS)
        for j, p in enumerate(PARAMS):
            errors[species, p] = float(np.max(np.abs(S[:, i, j] - exact[species, p]))) / scale
    # The run's own accuracy: at this tolerance every column lands within 1e-7
    # of the closed form, and the plain run of Y within 7e-8. At rtol 1e-8 the
    # columns of kd, which the case does not touch, were already 5e-6 out.
    assert max(errors.values()) < 1e-6, errors


_MODEL = (
    Path(__file__).resolve().parents[2]
    / "parity_checks"
    / "rr_parity"
    / "models"
    / "MODEL1112110002"
    / "MODEL1112110002.xml"
)


@pytest.mark.skipif(not _MODEL.exists(), reason=f"BioModels model not present: {_MODEL}")
def test_the_issues_own_model_builds_with_its_sensitivities(tmp_path):
    """The reproducer of #2047. The corpus is gitignored, so this runs where it
    is fetched; the windows above are the same shape in every checkout."""
    report = _build_apart(tmp_path, _MODEL, "sbml", ("kGl", "kINS", "rGl"), run=False)
    assert report["analytic"], report["decline"]


# ``_piecewise_over_cells`` against sympy's own ``Piecewise``, on the cells two
# windows cut a law into, where sympy's join is quick.
T, P = sp.Symbol("t"), sp.Symbol("p")
VALUES = {"A": sp.Integer(0), "B": sp.Integer(1), "C": P, "D": P**2, "E": sp.Integer(2)}
PROBES = (-1.0, 0.05, 0.06, 0.07, 0.11, 0.15, 0.16, 0.17, 0.5)


def _pieces(pattern: str) -> list[tuple]:
    from bngsim._codegen import _clock_guard_cells

    law = sp.Piecewise((1, (T >= 0.05) & (T <= 0.07)), (2, (T >= 0.15) & (T <= 0.17)), (0, True))
    cells = _clock_guard_cells(law, {"t"}, sp)
    assert len(cells) == len(pattern) == 5
    return [(VALUES[key], cond) for key, (_on_cell, cond) in zip(pattern, cells, strict=True)]


def _sympy_join(pieces):
    return sp.Piecewise(*pieces[:-1], (pieces[-1][0], True))


@pytest.mark.parametrize("pattern", ["ABCDE", "ABCDD", "ABBBB", "AAAAA"])
def test_with_no_run_before_the_last_cell_the_join_is_sympys_own(pattern):
    from bngsim._codegen import _piecewise_over_cells

    pieces = _pieces(pattern)
    assert _piecewise_over_cells(pieces, sp) == _sympy_join(pieces)


@pytest.mark.parametrize("pattern", ["AABCD", "ABBBC", "AABBA", "ABBAA", "AAAAB"])
def test_a_run_before_the_last_cell_is_one_piece_with_sympys_values(pattern):
    from bngsim._codegen import _piecewise_over_cells

    pieces = _pieces(pattern)
    ours, theirs = _piecewise_over_cells(pieces, sp), _sympy_join(pieces)
    runs = [key for i, key in enumerate(pattern) if i == 0 or key != pattern[i - 1]]
    assert [value for value, _cond in ours.args] == [VALUES[key] for key in runs]
    for x in PROBES:
        at = {T: x, P: 3}
        assert ours.subs(at) == theirs.subs(at), x
