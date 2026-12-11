"""A rate law whose slope is infinite at a zero state, from that state (issue #1939).

``k*sqrt(Aobs)`` has slope ``k/(2*sqrt(A))`` in A, infinite at A = 0. A
sensitivity run starts with every sensitivity at 0, so the J*yS half of the
compiled sensitivity right-hand side multiplied that infinite slope by A's
sensitivity, 0, and inf*0 is NaN: every such run ended at its first call with
``CV_FIRST_SRHSFUNC_ERR``, while the plain run of the same model ran. A term of
J*yS along a direction with no component in A is 0, and that is how the
generated code now reads it, in a group whose derivative can be infinite.

Oracles, named at each test: the closed form of each model below, and the same
run with the guard taken out of the generated code, which must give the same
numbers to the bit wherever it gave numbers.

The model: S makes A at q, so A = q*t from A(0) = 0, and X turns into Y at
``law(A) * X``. With I(t) the integral of law(A) over [0, t],
Y(t) = X0*(1 - exp(-I)), so dY/dk = X0*exp(-I)*dI/dk and dY/dq = X0*exp(-I)*dI/dq.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import textwrap

import bngsim
import numpy as np
import pytest
from bngsim import _codegen

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _codegen_backend import under_jit_no_cc_artifact  # noqa: E402


def _has_cc() -> bool:
    """The compiler the codegen itself would use, MSVC included, and on PATH:
    off Windows ``_find_c_compiler`` names ``cc`` without looking for it."""
    try:
        return shutil.which(_codegen._find_c_compiler()[0]) is not None
    except Exception:
        return False


# The sensitivity right-hand side is compiled C, the code that failed.
needs_cc = pytest.mark.skipif(not _has_cc(), reason="no C compiler for the codegen")

K, Q, X0, T = 1.0, 0.3, 10.0, 2.0

NET = """begin parameters
    1 k 1.0
    2 q 0.3
    3 A0 {a0}
end parameters
begin functions
    1 f() {law}
end functions
begin species
    1 S() 1
    2 A() A0
    3 X() 10
    4 Y() 0
end species
begin reactions
    1 1 1,2 q
    2 3 4 f
end reactions
begin groups
    1 Aobs 2
end groups
"""


def _closed_form(power: float) -> tuple[float, float]:
    """(dY/dk, dY/dq) at T for law k*A^power with A = q*t: I = k*q^a*T^(a+1)/(a+1)."""
    i = K * Q**power * T ** (power + 1) / (power + 1)
    e = X0 * math.exp(-i)
    return e * i / K, e * power * i / Q


def _run(tmp_path, law: str, params: list[str], a0: float = 0.0, **kwargs):
    path = tmp_path / "m.net"
    path.write_text(NET.format(law=law, a0=a0))
    sim = bngsim.Simulator(
        bngsim.Model.from_net(str(path)), method="ode", sensitivity_params=params, **kwargs
    )
    return sim.run(t_span=(0, T), n_points=3, rtol=1e-10, atol=1e-12)


@needs_cc
@pytest.mark.parametrize(
    ("law", "power"), [("k*sqrt(Aobs)", 0.5), ("k*Aobs^0.7", 0.7), ("k*Aobs^0.25", 0.25)]
)
@pytest.mark.parametrize("jacobian", [None, "fd"])
def test_the_run_from_the_zero_state_gives_the_closed_form(tmp_path, law, power, jacobian):
    """The issue's two laws and a steeper one, on the default Jacobian and on
    the difference quotient, which left the sensitivity right-hand side analytic
    and failed the same way."""
    kwargs = {} if jacobian is None else {"jacobian": jacobian}
    r = _run(tmp_path, law, ["k", "q"], **kwargs)
    # The compiled sensitivity RHS ran: CVODES' own difference quotient would
    # meet the closed form too.
    assert r.record["backend"]["sensitivity_rhs"] == "analytic"
    got = np.asarray(r.sensitivities)[-1, 3, :]
    np.testing.assert_allclose(got, _closed_form(power), rtol=1e-6, atol=0)


@needs_cc
@pytest.mark.parametrize("chunk", ["off", "on"])
def test_the_split_build_gives_the_closed_form_too(tmp_path, monkeypatch, chunk):
    """A large model's J*v is split into out-of-line blocks; the guarded copy
    is split the same way. Forced on here for a small model, with a cache of
    its own so a library built unsplit cannot stand in for it."""
    monkeypatch.setenv("BNGSIM_CODEGEN_CHUNK", chunk)
    monkeypatch.setattr(_codegen, "CACHE_DIR", tmp_path / "cache")
    path = tmp_path / "m.net"
    path.write_text(NET.format(law="k*sqrt(Aobs)", a0=0.0))
    src, _ = _codegen.generate_combined_from_model(bngsim.Model.from_net(str(path)))
    split = re.search(r"jacv_blk_\d+_at_infinite_slopes\(", src) is not None
    assert split == (chunk == "on")
    r = _run(tmp_path, "k*sqrt(Aobs)", ["k", "q"])
    assert r.record["backend"]["sensitivity_rhs"] == "analytic"
    got = np.asarray(r.sensitivities)[-1, 3, :]
    np.testing.assert_allclose(got, _closed_form(0.5), rtol=1e-6, atol=0)


class _SensUserData(ctypes.Structure):
    _fields_ = [
        ("param_values", ctypes.POINTER(ctypes.c_double)),
        ("plist", ctypes.POINTER(ctypes.c_int)),
        ("n_sens", ctypes.c_int),
    ]


@needs_cc
@under_jit_no_cc_artifact  # it opens the library it builds with cc
@pytest.mark.parametrize("chunk", ["off", "on"])
def test_the_compiled_rhs_at_the_start_is_df_dp(tmp_path, monkeypatch, chunk):
    """The call that failed, made directly: at A = 0 with every sensitivity 0,
    ySdot is df/dp alone. For q that is dA/dq = S = 1 in A's row and 0 elsewhere;
    for k it is sqrt(A)*X = 0. Along S's direction, J*v adds dA/dS = q in A's
    row, and the infinite slope in A, whose entry is 0, adds nothing. A run
    cannot show a wrong first call: the solver's next steps absorb it."""
    monkeypatch.setenv("BNGSIM_CODEGEN_CHUNK", chunk)
    monkeypatch.setattr(_codegen, "CACHE_DIR", tmp_path)
    path = tmp_path / "m.net"
    path.write_text(NET.format(law="k*sqrt(Aobs)", a0=0.0))
    model = bngsim.Model.from_net(str(path))
    src, has_sens = _codegen.generate_combined_from_model(model)
    assert has_sens and "bngsim_jac_vec_at_infinite_slopes" in src
    so = _codegen.compile_rhs(src, hashlib.sha256(src.encode()).hexdigest()[:16])
    lib = ctypes.CDLL(str(so))
    dp = ctypes.POINTER(ctypes.c_double)
    sens = lib.bngsim_codegen_sens_rhs
    sens.restype = ctypes.c_int
    sens.argtypes = [ctypes.c_int, ctypes.c_double, dp, dp, ctypes.c_int, dp, dp]
    sens.argtypes += [ctypes.c_void_p, dp, dp]
    params = [p["value"] for p in model._core.codegen_data()["parameters"]]
    names = [p["name"] for p in model._core.codegen_data()["parameters"]]
    pbuf = (ctypes.c_double * len(params))(*params)
    y0 = [1.0, 0.0, X0, 0.0]

    def sens_rhs(param, ys):
        plist = (ctypes.c_int * 1)(names.index(param))
        ud = _SensUserData(param_values=pbuf, plist=plist, n_sens=1)
        out = (ctypes.c_double * 4)()
        tmp = [(ctypes.c_double * 4)() for _ in range(3)]
        args = (ctypes.c_double * 4)(*y0), tmp[0], 0, (ctypes.c_double * 4)(*ys), out
        assert sens(1, 0.0, *args, ctypes.byref(ud), tmp[1], tmp[2]) == 0
        return list(out)

    assert sens_rhs("q", [0.0, 0.0, 0.0, 0.0]) == [0.0, 1.0, 0.0, 0.0]
    assert sens_rhs("k", [0.0, 0.0, 0.0, 0.0]) == [0.0, 0.0, 0.0, 0.0]
    assert sens_rhs("q", [1.0, 0.0, 0.0, 0.0]) == [0.0, 1.0 + Q, 0.0, 0.0]


@needs_cc
@pytest.mark.parametrize(
    ("law", "a0"),
    [("k*sqrt(Aobs - 1)", 0.0), ("k*sqrt(Aobs^2 + Bobs^2)", 0.0)],
    ids=["outside-the-domain", "norm-at-the-origin"],
)
def test_a_slope_that_is_not_a_number_is_still_refused(tmp_path, law, a0):
    """Only an infinite slope times a 0 sensitivity is read as 0. A slope that
    is NaN is kept, and the run refused: sqrt(A - 1) at A = 0 is outside the
    law's domain. So is the norm at the origin, A/sqrt(A^2 + B^2) = 0/0, though
    its true term along a direction with no component in A or B is 0: the
    code cannot tell that 0/0 from the first."""
    net = (
        NET.replace("    4 Y() 0\n", "    4 Y() 0\n    5 B() 0\n")
        .replace("    2 3 4 f\n", "    2 3 4 f\n    3 1 1,5 q\n")
        .replace("    1 Aobs 2\n", "    1 Aobs 2\n    2 Bobs 5\n")
    )
    path = tmp_path / "m.net"
    path.write_text(net.format(law=law, a0=a0))
    sim = bngsim.Simulator(
        bngsim.Model.from_net(str(path)), method="ode", sensitivity_params=["k", "q"]
    )
    with pytest.raises(bngsim.SimulationError):
        sim.run(t_span=(0, T), n_points=3, rtol=1e-10, atol=1e-12)


@needs_cc
def test_the_sbml_route_runs_too(tmp_path):
    """An SBML model takes the per-species derivative, ``double dj``, where the
    .net model takes the per-observable one: the same law, the same closed form."""
    pytest.importorskip("antimony")
    model = bngsim.Model.from_antimony_string(
        textwrap.dedent(
            """
            model m
              species S = 1, A = 0, X = 10, Y = 0
              k = 1; q = 0.3
              J0: S -> S + A; q*S
              J1: X -> Y; k*sqrt(A)*X
            end
            """
        )
    )
    sim = bngsim.Simulator(model, method="ode", sensitivity_params=["k", "q"])
    r = sim.run(t_span=(0, T), n_points=3, rtol=1e-10, atol=1e-12)
    iy = list(r.species_names).index("Y")
    got = np.asarray(r.sensitivities)[-1, iy, :]
    np.testing.assert_allclose(got, _closed_form(0.5), rtol=1e-6, atol=0)


@needs_cc
def test_a_nonzero_sensitivity_at_the_infinite_slope_is_still_refused(tmp_path):
    """The guard reads only a 0 sensitivity as 0. A(0) = A0 = 0 with A0 among
    the parameters gives A's column a 1 at t = 0, where the slope is infinite:
    J*yS is infinite, and the run is refused as it was, not run with a 0."""
    with pytest.raises(bngsim.SimulationError, match="SRHSFUNC"):
        _run(tmp_path, "k*sqrt(Aobs)", ["k", "A0"])


_ONE_RUN = """
import json, sys, warnings
import numpy as np
import bngsim
from bngsim import _codegen
warnings.simplefilter("ignore")
if sys.argv[2] == "off":
    _codegen._slope_can_be_infinite = lambda text: False
path = sys.argv[1]
load = (lambda: bngsim.Model.from_net(path)) if path.endswith(".net") else (
    lambda: bngsim.Model.from_antimony_string(open(path).read()))
sim = bngsim.Simulator(load(), method="ode", sensitivity_params=["k", "q", "A0"])
r = sim.run(t_span=(0, 2), n_points=5, rtol=1e-8, atol=1e-10)
src, _ = _codegen.generate_combined_from_model(load())
print(json.dumps({"sens": np.asarray(r.sensitivities).ravel().tolist(),
                  "expr": np.asarray(r._expression_sensitivities).ravel().tolist(),
                  "guards": src.count("bngsim_jac_vec_at_infinite_slopes(")}))
"""

ANTIMONY_A0 = """
model m
  species S = 1, A = 0.5, X = 10, Y = 0
  k = 1; q = 0.3; A0 = 0.5
  A = A0
  J0: S -> S + A; q*S
  J1: X -> Y; k*sqrt(A)*X
end
"""


@needs_cc
@pytest.mark.parametrize("route", ["net", "sbml"])
def test_finite_values_are_unchanged_to_the_bit(tmp_path, route):
    """From A0 = 0.5 the slope is finite everywhere, so the guard may only skip
    products that were 0: the k and q columns start at 0, and their terms are
    skipped at t = 0 instead of multiplied. The species sensitivities are the
    same to the bit with the guard and without it, on the .net route (per
    observable) and the SBML one (per species); the expression sensitivities
    the same as numbers, a zero's sign aside. Each side builds in a subprocess
    with a cache of its own, since the cache key does not see a patched
    emitter."""
    if route == "sbml":
        pytest.importorskip("antimony")
        path = tmp_path / "m.ant"
        path.write_text(ANTIMONY_A0)
    else:
        path = tmp_path / "m.net"
        path.write_text(NET.format(law="k*sqrt(Aobs)", a0=0.5))
    script = tmp_path / "one_run.py"
    script.write_text(_ONE_RUN)
    out = {}
    for side in ("on", "off"):
        env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")}
        env["BNGSIM_CODEGEN_CACHE_DIR"] = str(tmp_path / f"cache_{side}")
        done = subprocess.run(
            [sys.executable, str(script), str(path), side],
            capture_output=True,
            text=True,
            env=env,
            check=True,
            timeout=600,
        )
        out[side] = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["on"]["guards"] > 0 and out["off"]["guards"] == 0
    on = np.array(out["on"]["sens"])
    off = np.array(out["off"]["sens"])
    assert on.tobytes() == off.tobytes()
    assert out["on"]["expr"] == out["off"]["expr"]


@needs_cc
def test_the_rate_law_sensitivity_is_0_where_it_starts(tmp_path):
    """The expression output sensitivities multiply the same infinite partial by
    the same 0: f = k*sqrt(Aobs) read NaN in every column at t = 0. With
    A = q*t, df/dk = sqrt(q*t) and df/dq = k*t/(2*sqrt(q*t))."""
    r = _run(tmp_path, "k*sqrt(Aobs)", ["k", "q"])
    got = np.asarray(r.sensitivities_expressions)[:, 0, :]
    t = np.asarray(r.time)
    want = np.array([[math.sqrt(Q * x), K * x / (2 * math.sqrt(Q * x)) if x else 0.0] for x in t])
    np.testing.assert_allclose(got, want, rtol=1e-8, atol=0)


@pytest.mark.parametrize(
    ("text", "unbounded"),
    [
        ("p[0]*(1.0/(2.0*sqrt(obs[0])))", True),
        ("p[0]*0.7*pow(obs[0], -0.3)", True),
        ("p[0]*bngsim_root(obs[0], 3)", True),
        ("cbrt(obs[0])", True),
        ("pow(obs[0], obs[1])*log(obs[0])", True),
        ("p[0]*p[1]/bngsim_ipow(p[1] + obs[0], 2)", False),
        ("p[0]*1.0 / bngsim_ipow(obs[0], 2)", False),
        ("exp(obs[0])", False),
        ("p[0]*2.0*bngsim_ipow(obs[0], 3)", False),
        ("p[0]*obs[1] + p[1]", False),
        ("bngsim_max(obs[0], p[0])*fabs(obs[1])", False),
        ("(obs[0] > p[0] ? p[1] : 0.0)", False),
    ],
)
def test_which_slopes_can_be_infinite(text, unbounded):
    """Read off the printed derivative: a call to a root, pow or log. A
    division does not count, Michaelis-Menten's included: where its
    denominator reaches 0 the law is infinite or 0/0 itself."""
    assert _codegen._slope_can_be_infinite(text) is unbounded


def test_a_group_of_bounded_slopes_keeps_its_text():
    """A group whose derivative calls no root, pow or log is returned as it is;
    one whose derivative does gets the flagged select on each scatter and
    nothing else."""
    group = [
        "    { /* per-observable rxn 1 func f */",
        "        double f = func[0];",
        "        double P = y[2];",
        "        double d0 = p[0]*2.0*obs[0];",
        "        {",
        "            double val = P != 0.0 ? (1.0*d0) * P : 0.0;",
        "            Jv_out[2] += (-1.0 * val) * v[1];",
        "        }",
        "    }",
    ]
    assert _codegen._guard_unbounded_slopes(group) is group
    unbounded = [line.replace("p[0]*2.0*obs[0]", "p[0]/sqrt(obs[0])") for line in group]
    guarded = _codegen._guard_unbounded_slopes(unbounded)
    assert guarded[6] == (
        "            Jv_out[2] += ((at_infinite_slopes && v[1] == 0.0 && "
        "bngsim_is_inf(-1.0 * val)) ? 0.0 : (-1.0 * val)) * v[1];"
    )
    assert [g for i, g in enumerate(guarded) if i != 6] == [
        u for i, u in enumerate(unbounded) if i != 6
    ]


@needs_cc
@pytest.mark.parametrize("chunk", ["off", "on"])
def test_a_model_with_no_guarded_group_keeps_its_source(tmp_path, monkeypatch, chunk):
    """The guard is written only where a derivative can be infinite: a model
    whose laws call no root, pow or log compiles the source it did, byte for
    byte, J*v and output sensitivities alike."""
    monkeypatch.setenv("BNGSIM_CODEGEN_CHUNK", chunk)
    path = tmp_path / "m.net"
    path.write_text(NET.format(law="k*Aobs^2/(1 + Aobs)", a0=0.0))

    def generate():
        model = bngsim.Model.from_net(str(path))
        return _codegen.generate_combined_from_model(model, emit_output_sens=True)[0]

    src = generate()
    keep = _codegen._slope_can_be_infinite
    try:
        _codegen._slope_can_be_infinite = lambda text: False
        plain = generate()
    finally:
        _codegen._slope_can_be_infinite = keep
    assert src == plain
    # The law calls no root, pow or log, so both sides take the plain path, and
    # the comparison above only shows the generation is stable. What would leak
    # is the guard's own text, emitted where nothing reads it.
    for name in (
        "at_infinite_slopes",
        "bngsim_finite_law_term",
        "bngsim_is_inf",
        "BNGSIM_IS_INF_DEFINED",
        "BNGSIM_ALWAYS_INLINE",
        "_body(",
    ):
        assert name not in src, name


@needs_cc
@pytest.mark.parametrize("chunk", ["off", "on"])
def test_the_body_is_written_once(tmp_path, monkeypatch, chunk):
    """Both J*v run one body, so a guarded model's source does not carry its
    J*v twice: the guarded source is the plain one plus the flag, the infinity
    test and two short wrappers."""
    monkeypatch.setenv("BNGSIM_CODEGEN_CHUNK", chunk)
    path = tmp_path / "m.net"
    path.write_text(NET.format(law="k*sqrt(Aobs)", a0=0.0))
    src, _ = _codegen.generate_combined_from_model(bngsim.Model.from_net(str(path)))
    keep = _codegen._slope_can_be_infinite
    try:
        _codegen._slope_can_be_infinite = lambda text: False
        plain, _ = _codegen.generate_combined_from_model(bngsim.Model.from_net(str(path)))
    finally:
        _codegen._slope_can_be_infinite = keep
    assert src.count("(1.0*d0) * P") == plain.count("(1.0*d0) * P") > 0
    assert src.count("bngsim_jac_vec_at_infinite_slopes(") == 2  # definition, call
