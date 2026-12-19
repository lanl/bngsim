"""A derivative that is 0/0 or 0*inf at a zero state where its value is finite
(issue #2337).

``k/(1 + Km/Aobs)`` is ``k*Aobs/(Aobs + Km)`` written as a reciprocal. Its slope
in A prints as ``k/(1+Km/A)*(Km/A/A)/(1+Km/A)``, which at A = 0 is 0*(inf/inf) =
NaN, where the slope is k/Km; its ∂f/∂Km prints as ``-k/(A*(1+Km/A)^2)``, 0*inf,
where it is 0. ``sqrt(k*Aobs)``'s ∂f/∂k prints as ``A/(2*sqrt(A*k))``, 0/0, where
it is 0. A sensitivity run from A = 0 ended at its first call with
``CV_FIRST_SRHSFUNC_ERR``, while the plain run ran and the same laws spelled the
other way gave the closed form. Such a derivative now also has its form with
the quotients joined (sympy's ``together``), read where the first is NaN.

Oracles, named at each test: the closed form of each model, by quadrature; the
same law spelled so that it ran before; and the same run with the joined forms
taken out of the generated code, which must fail from A = 0 and give the same
numbers to the bit from A = 0.5.

The model: S makes A at q, so A = q*t from A(0) = A0, and X turns into Y at
``law(A) * X``. With I(t) the integral of law(A) over [0, t], Y = X0*(1 - exp(-I)),
so dY/dθ = X0*exp(-I)*dI/dθ.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap

import bngsim
import numpy as np
import pytest
from bngsim import _codegen


def _mp():
    """mpmath, which comes with sympy, which the sensitivity RHS's derivation
    needs: imported where the oracle runs, so no leg skips the file for it."""
    import mpmath

    return mpmath


def _has_cc() -> bool:
    """The compiler the codegen itself would use, MSVC included, and on PATH."""
    try:
        return shutil.which(_codegen._find_c_compiler()[0]) is not None
    except Exception:
        return False


# The sensitivity right-hand side is compiled C, the code that failed.
needs_cc = pytest.mark.skipif(not _has_cc(), reason="no C compiler for the codegen")

K, Q, KM, X0, T = 1.0, 0.3, 0.5, 10.0, 2.0

NET = """begin parameters
    1 k 1.0
    2 q 0.3
    3 Km 0.5
    4 A0 {a0}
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

# law(A), and its partials in A, k and Km, of the two laws in closed form.
_LAWS = {
    "reciprocal": (
        lambda a: K * a / (a + KM),
        lambda a: K * KM / (a + KM) ** 2,
        lambda a: a / (a + KM),
        lambda a: -K * a / (a + KM) ** 2,
    ),
    "root": (
        lambda a: _mp().sqrt(K * a),
        lambda a: _mp().sqrt(K) / (2 * _mp().sqrt(a)),
        lambda a: _mp().sqrt(a) / (2 * _mp().sqrt(K)),
        lambda a: 0,
    ),
}


def _closed_form(which: str, params: list[str]) -> list[float]:
    """dY/dθ at T for each θ in *params*, A = q*t: dI/dq is the integral of
    law_A(q*t)*t, the others of the law's own partial."""
    mpmath = _mp()
    law, d_a, d_k, d_km = _LAWS[which]
    # Scoped: mpmath's precision is the process's, and sympy reads it too.
    with mpmath.workdps(30):
        i = mpmath.quad(lambda t: law(Q * t), [0, T])
        di = {
            "k": mpmath.quad(lambda t: d_k(Q * t), [0, T]),
            "q": mpmath.quad(lambda t: d_a(Q * t) * t, [0, T]),
            "Km": mpmath.quad(lambda t: d_km(Q * t), [0, T]),
        }
        return [float(X0 * mpmath.exp(-i) * di[p]) for p in params]


def _run(tmp_path, law: str, params: list[str], a0: float = 0.0, **kwargs):
    path = tmp_path / "m.net"
    path.write_text(NET.format(law=law, a0=a0))
    sim = bngsim.Simulator(
        bngsim.Model.from_net(str(path)), method="ode", sensitivity_params=params, **kwargs
    )
    return sim.run(t_span=(0, T), n_points=3, rtol=1e-10, atol=1e-12)


def test_the_closed_forms_are_the_issues_numbers():
    """The oracle itself, against the numbers the issue reports for the
    spellings that ran."""
    np.testing.assert_allclose(
        _closed_form("reciprocal", ["k", "q", "Km"]),
        [3.4544514, 6.7991450, -4.0794870],
        rtol=0,
        atol=1e-7,
    )
    np.testing.assert_allclose(
        _closed_form("root", ["k", "q"]), [1.8384294, 6.1280980], rtol=0, atol=1e-7
    )


@needs_cc
@pytest.mark.parametrize(
    ("law", "which", "params"),
    [
        ("k/(1 + Km/Aobs)", "reciprocal", ["k", "q"]),
        ("k/(1 + Km/Aobs)", "reciprocal", ["Km"]),
        ("k/(1 + Km/Aobs)", "reciprocal", ["k", "q", "Km"]),
        ("sqrt(k*Aobs)", "root", ["k", "q"]),
    ],
)
@pytest.mark.parametrize("jacobian", [None, "fd"])
def test_the_run_from_the_zero_state_gives_the_closed_form(tmp_path, law, which, params, jacobian):
    """The issue's table: the J*yS half (the reciprocal's slope in A), the ∂f/∂p
    half (its ∂f/∂Km, the root's ∂f/∂k), and both, on the default Jacobian and
    on the difference quotient, which leaves the sensitivity RHS analytic."""
    kwargs = {} if jacobian is None else {"jacobian": jacobian}
    r = _run(tmp_path, law, params, **kwargs)
    assert r.record["backend"]["sensitivity_rhs"] == "analytic"
    got = np.asarray(r.sensitivities)[-1, 3, :]
    np.testing.assert_allclose(got, _closed_form(which, params), rtol=1e-6, atol=0)


@needs_cc
@pytest.mark.parametrize(
    ("law", "spelled"),
    [
        ("k/(1 + Km/Aobs)", "k*Aobs/(Aobs + Km)"),
        ("k/(1 + (Km/Aobs)^2)", "k*Aobs^2/(Aobs^2 + Km^2)"),
        ("k/(1 + Km/Aobs)^3", "k*Aobs^3/(Aobs + Km)^3"),
        ("sqrt(k*Aobs)", "sqrt(k)*sqrt(Aobs)"),
        ("k*Km/(Km + Km*Km/Aobs)", "k*Aobs/(Aobs + Km)"),
    ],
)
def test_the_run_matches_the_law_spelled_to_run(tmp_path, law, spelled):
    """Laws with no closed form here, against the same function spelled with
    no singular factor, which ran before: every column, k, q and Km."""
    params = ["k", "q", "Km"]
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    got = np.asarray(_run(tmp_path / "a", law, params).sensitivities)[-1]
    want = np.asarray(_run(tmp_path / "b", spelled, params).sensitivities)[-1]
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-12)


@needs_cc
@pytest.mark.parametrize("chunk", ["off", "on"])
def test_the_split_build_gives_the_closed_form_too(tmp_path, monkeypatch, chunk):
    """A large model's ∂f/∂p and J*v are split into blocks that are compiled
    as units of their own; a block's term reads its joined form there, by a
    statement of its own. Forced on here for a small model, with a cache of its
    own so a library built unsplit cannot stand in for it."""
    monkeypatch.setenv("BNGSIM_CODEGEN_CHUNK", chunk)
    monkeypatch.setattr(_codegen, "CACHE_DIR", tmp_path / "cache")
    path = tmp_path / "m.net"
    path.write_text(NET.format(law="k/(1 + Km/Aobs)", a0=0.0))
    src, _ = _codegen.generate_combined_from_model(bngsim.Model.from_net(str(path)))
    blocks = [
        b
        for b in src.split(_codegen._SHARD_BLOCK_OPEN)[1:]
        if "bngsim_t != bngsim_t" in b.split(_codegen._SHARD_BLOCK_CLOSE)[0]
    ]
    assert bool(blocks) == (chunk == "on")
    assert "bngsim_nan_to" not in src
    params = ["k", "q", "Km"]
    r = _run(tmp_path, "k/(1 + Km/Aobs)", params)
    assert r.record["backend"]["sensitivity_rhs"] == "analytic"
    got = np.asarray(r.sensitivities)[-1, 3, :]
    np.testing.assert_allclose(got, _closed_form("reciprocal", params), rtol=1e-6, atol=0)


@needs_cc
@pytest.mark.parametrize(("law", "which"), [("k/(1 + Km/A)", "reciprocal"), ("sqrt(k*A)", "root")])
def test_the_sbml_route_runs_too(tmp_path, law, which):
    """An SBML model takes the per-species derivative, ``double dj``, where the
    .net model takes the per-observable one: the same law, the same closed form."""
    pytest.importorskip("antimony")
    model = bngsim.Model.from_antimony_string(
        textwrap.dedent(
            f"""
            model m
              species S = 1, A = 0, X = 10, Y = 0
              k = 1; q = 0.3; Km = 0.5
              J0: S -> S + A; q*S
              J1: X -> Y; {law}*X
            end
            """
        )
    )
    params = ["k", "q", "Km"] if which == "reciprocal" else ["k", "q"]
    sim = bngsim.Simulator(model, method="ode", sensitivity_params=params)
    r = sim.run(t_span=(0, T), n_points=3, rtol=1e-10, atol=1e-12)
    iy = list(r.species_names).index("Y")
    got = np.asarray(r.sensitivities)[-1, iy, :]
    np.testing.assert_allclose(got, _closed_form(which, params), rtol=1e-6, atol=0)


@needs_cc
def test_a_law_with_no_joined_form_is_refused_by_name(tmp_path):
    """``k*exp(-1/Aobs)`` has slope k*exp(-1/A)/A^2, 0*inf at A = 0 where it is
    0, and no spelling the rewrite reaches: it is still refused, and the message
    names the case and the species at 0, where it spoke only of a power at a
    threshold and of exp overflowing."""
    with pytest.raises(bngsim.SimulationError) as err:
        _run(tmp_path, "k*exp(-1/Aobs)", ["k", "q"])
    text = str(err.value)
    assert "CV_FIRST_SRHSFUNC_ERR" in text
    assert "0/0 or 0*inf" in text
    assert "Species at 0 here: A()" in text


@needs_cc
@pytest.mark.parametrize("law", ["k*Aobs^-0.5", "log(Aobs)*k + 1"])
def test_a_value_outside_the_domain_is_still_refused(tmp_path, law):
    """A law that is not finite at A = 0 itself is no case of this: its plain
    run fails there too, and the joined form does not make a number of it."""
    with pytest.raises(bngsim.SimulationError):
        _run(tmp_path, law, ["k", "q"])


@needs_cc
def test_without_the_joined_forms_the_run_is_refused(tmp_path, monkeypatch):
    """Negative control: the same build with no derivative read as one that can
    be NaN at 0 fails as on main, so the tests above are the rewrite's."""
    monkeypatch.setattr(_codegen, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(_codegen, "_can_be_indeterminate_at_zero", lambda text: False)
    for law, params in (("k/(1 + Km/Aobs)", ["k", "q"]), ("sqrt(k*Aobs)", ["k"])):
        with pytest.raises(bngsim.SimulationError, match="CV_FIRST_SRHSFUNC_ERR"):
            _run(tmp_path, law, params)


_ONE_RUN = """
import json, sys, warnings
import numpy as np
import bngsim
from bngsim import _codegen
warnings.simplefilter("ignore")
if sys.argv[2] == "off":
    _codegen._can_be_indeterminate_at_zero = lambda text: False
path = sys.argv[1]
load = (lambda: bngsim.Model.from_net(path)) if path.endswith(".net") else (
    lambda: bngsim.Model.from_antimony_string(open(path).read()))
sim = bngsim.Simulator(load(), method="ode", sensitivity_params=["k", "q", "Km", "A0"])
r = sim.run(t_span=(0, 2), n_points=5, rtol=1e-8, atol=1e-10)
src, _ = _codegen.generate_combined_from_model(load())
print(json.dumps({"sens": np.asarray(r.sensitivities).ravel().tolist(),
                  "joined": src.count("bngsim_t != bngsim_t") + src.count(" != d")}))
"""

ANTIMONY_A0 = """
model m
  species S = 1, A = 0.5, X = 10, Y = 0
  k = 1; q = 0.3; Km = 0.5; A0 = 0.5
  A = A0
  J0: S -> S + A; q*S
  J1: X -> Y; k/(1 + Km/A)*X
end
"""


@needs_cc
@pytest.mark.parametrize("route", ["net", "sbml"])
def test_values_that_were_numbers_are_unchanged_to_the_bit(tmp_path, route):
    """From A0 = 0.5 no derivative is NaN, so the joined forms are never read:
    the species sensitivities are the same to the bit with them and without
    them, on the .net route (per observable) and the SBML one (per species).
    Each side builds in a subprocess with a cache of its own, since the cache
    key does not see a patched emitter."""
    if route == "sbml":
        pytest.importorskip("antimony")
        path = tmp_path / "m.ant"
        path.write_text(ANTIMONY_A0)
    else:
        path = tmp_path / "m.net"
        path.write_text(NET.format(law="k/(1 + Km/Aobs)", a0=0.5))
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
    assert out["on"]["joined"] > 0 and out["off"]["joined"] == 0
    on = np.array(out["on"]["sens"])
    off = np.array(out["off"]["sens"])
    assert on.tobytes() == off.tobytes()


@pytest.mark.parametrize(
    ("text", "can"),
    [
        # The issue's three derivatives, as main printed them.
        ("-(p[0]/(1.0+p[2]/obs[0])*(-(p[2]/obs[0]*(1.0/obs[0]))/(1.0+p[2]/obs[0])))", True),
        ("-p[0]/(obs[0]*bngsim_ipow(1.0+p[2]/obs[0], 2))", True),
        ("obs[0]/(2.0*sqrt(obs[0]*p[0]))", True),
        ("y[1]/(2.0*pow(y[1]*p[0], 0.5))", True),
        ("p[0]/(func[2]*(1.0+p[1]/func[2]))", True),
        # A reciprocal in a divisor that is 0 at 0 and so not NaN: p/(1 + p/F),
        # and the Hill law as the saturating-ratio rewrite prints it.
        ("p[0]/(1.0+p[1]/func[2])", False),
        (
            "p[0]*(3.0*bngsim_ipow(obs[0], 2))/(bngsim_ipow(p[2], 3)+bngsim_ipow(obs[0], 3))"
            "-p[0]/(bngsim_ipow(p[2], 3)*(1.0 / bngsim_ipow(obs[0], 3))+1.0)"
            "*(3.0*bngsim_ipow(obs[0], 2)/(bngsim_ipow(p[2], 3)+bngsim_ipow(obs[0], 3)))",
            False,
        ),
        # NaN only where one of two states is 0 alone.
        ("obs[1]*p[0]/(obs[0]*(1.0+p[1]/obs[0]))", True),
        # Michaelis-Menten, an inhibition by a parameter, a Hill law to a
        # symbol, a root of a parameter alone, and exp(-1/A), which divides by
        # the state but holds no quotient in a divisor.
        ("p[0]*p[1]/bngsim_ipow(p[1]+obs[0], 2)", False),
        ("p[0]/(1.0+obs[1]/p[2])", False),
        (
            "p[3]*pow(obs[0],p[3]-1)*pow(p[2],p[3])/"
            "bngsim_ipow(pow(p[2],p[3])+pow(obs[0],p[3]), 2)",
            False,
        ),
        ("p[0]/(2.0*sqrt(p[0]))", False),
        ("p[0]/bngsim_ipow(1.0+pow(obs[0], 2.0), 2)", False),
        ("p[0]*(exp(-1.0/obs[0])*-(-1.0/obs[0]*(1.0/obs[0])))", False),
    ],
)
def test_which_derivatives_can_be_nan_at_zero(text, can):
    assert _codegen._can_be_indeterminate_at_zero(text) is can


@needs_cc
@pytest.mark.parametrize("chunk", ["off", "on"])
@pytest.mark.parametrize(
    "law", ["k*Aobs/(Aobs + Km)", "k*Aobs^2/(1 + Aobs/Km)", "k*Aobs^3/(Km^3 + Aobs^3)"]
)
def test_a_model_with_no_such_derivative_keeps_its_source(tmp_path, monkeypatch, chunk, law):
    """The joined form is looked for only where a derivative can be NaN at 0:
    a model with none compiles the source it did, byte for byte, and carries
    none of the helper's text."""
    monkeypatch.setenv("BNGSIM_CODEGEN_CHUNK", chunk)
    path = tmp_path / "m.net"
    path.write_text(NET.format(law=law, a0=0.0))

    def generate():
        return _codegen.generate_combined_from_model(bngsim.Model.from_net(str(path)))[0]

    src = generate()
    monkeypatch.setattr(_codegen, "_can_be_indeterminate_at_zero", lambda text: False)
    assert generate() == src
    for name in ("bngsim_nan_to", "bngsim_t", "at_infinite_slopes"):
        assert name not in src, name


def test_the_joined_form_is_the_limit():
    """The rewrite on the issue's derivatives: the same function where both are
    finite, finite at A = 0, and no expansion of a power of a sum."""
    import sympy as sp
    from bngsim._expr_sympy import emit_sympy_c, parse_to_sympy

    a, k, km = sp.symbols("Aobs k Km")
    refs = {"Aobs": "obs[0]", "k": "p[0]", "Km": "p[2]"}.get
    for law, var, at0 in (
        ("k/(1 + Km/Aobs)", a, K / KM),
        ("k/(1 + Km/Aobs)", km, 0.0),
        ("k/(1 + Km/Aobs)^20", a, 0.0),
        ("sqrt(k*Aobs)", k, 0.0),
    ):
        d = sp.diff(parse_to_sympy(law), var)
        primary = emit_sympy_c(d, refs)
        assert _codegen._can_be_indeterminate_at_zero(primary), primary
        c = _codegen._limit_form_c(d, refs, primary)
        assert c is not None, (law, var)
        assert len(c) < 80, c
        fn = sp.lambdify((a, k, km), sp.together(d))
        assert fn(0.0, K, KM) == pytest.approx(at0, abs=1e-300)
        for x in (1e-3, 0.7, 4.0):
            assert fn(x, K, KM) == pytest.approx(float(d.subs({a: x, k: K, km: KM})), rel=1e-12)
    # No different text, no form; nor one that is not finite where the
    # derivative is NaN.
    d = sp.diff(parse_to_sympy("k*Aobs/(Aobs + Km)"), k)
    same = emit_sympy_c(sp.together(d), refs, rewrites=False)
    assert _codegen._limit_form_c(sp.together(d), refs, same) is None
    d = sp.diff(parse_to_sympy("k*exp(-1/Aobs)"), a)
    assert _codegen._limit_form_c(d, refs, emit_sympy_c(d, refs)) is None


@needs_cc
@pytest.mark.parametrize(
    ("law", "spelled"),
    [("k/(1 + Km/Aobs)", "k*Aobs/(Aobs + Km)"), ("sqrt(k*Aobs)", "sqrt(k)*sqrt(Aobs)")],
)
def test_the_expression_sensitivities_are_numbers_at_the_start(tmp_path, law, spelled):
    """The function's own output sensitivity reads its partials by the same
    printer: at t = 0 they were NaN in the k and Km columns, where the law
    spelled to run gives 0. Every row now matches that spelling."""
    params = ["k", "q", "Km"]
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    got = np.asarray(_run(tmp_path / "a", law, params)._expression_sensitivities)
    want = np.asarray(_run(tmp_path / "b", spelled, params)._expression_sensitivities)
    assert np.isfinite(got).all()
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-12)


@needs_cc
@pytest.mark.parametrize("scale", ["2", "5", "3600"])
def test_a_root_law_with_a_factor_runs_too(tmp_path, scale):
    """A root's derivative closes on its limit as sqrt(A), whatever factor the
    law carries: 2*sqrt(k*Aobs) is taken as having a limit as sqrt(k*Aobs) is,
    and gives the closed form. At 3600, X is used up within the run and the
    closed form is 0 to every digit, so that one is only asked to run."""
    c = float(scale)
    r = _run(tmp_path, f"{scale}*sqrt(k*Aobs)", ["k"])
    assert np.isfinite(np.asarray(r.sensitivities)).all()
    if c > 100:
        return
    import mpmath

    with mpmath.workdps(30):
        i = mpmath.quad(lambda t: c * mpmath.sqrt(K * Q * t), [0, T])
        di = mpmath.quad(lambda t: c * mpmath.sqrt(Q * t) / (2 * mpmath.sqrt(K)), [0, T])
        want = float(X0 * mpmath.exp(-i) * di)
    np.testing.assert_allclose(np.asarray(r.sensitivities)[-1, 3, 0], want, rtol=1e-6)


@pytest.mark.parametrize(
    ("text", "can"),
    [
        # A root before another pow in the same divisor; the second's exponent
        # is not the one that counts.
        ("obs[0]/(pow(obs[0]*p[0], 0.3)*pow(p[1], 2))", True),
        # A constant macro the emitter writes, which the probe must know.
        ("M_LN10*obs[0]/(2.0*sqrt(obs[0]*p[0]))", True),
        # A state read past the sixteenth, by its index as text.
        ("obs[9]*(" + "+".join(f"obs[{i}]" for i in range(10, 26)) + ")/sqrt(obs[9]*p[0])", True),
        # log(A)/(A + p), which steps by the same amount at each scale: no
        # limit, where A*log(A)/(A + p) has one.
        ("obs[0]*log(obs[0])/(obs[0]*obs[0]*(1.0+p[1]/obs[0]))", False),
        ("obs[0]*obs[0]*log(obs[0])/(obs[0]*obs[0]*(1.0+p[1]/obs[0]))", True),
    ],
)
def test_which_derivatives_can_be_nan_at_zero_by_review(text, can):
    assert _codegen._can_be_indeterminate_at_zero(text) is can


def test_a_joined_term_is_read_only_where_its_term_is_nan():
    """The statement for a marked term evaluates the joined form only after
    the primary is NaN; the mark itself never reaches the compiler."""
    lines = _codegen._lazy_joined(
        "        fs[0] = bngsim_nan_to(a/b, c) * ss[1] + bngsim_nan_to(d, e);  /* f */"
    )
    assert lines == [
        "        { double bngsim_t = (a/b) * ss[1] + (d);  /* f */",
        "          if (bngsim_t != bngsim_t) bngsim_t = (c) * ss[1] + (e);",
        "          fs[0] = bngsim_t; }",
    ]
    assert _codegen._lazy_joined("        v = x;") == ["        v = x;"]


@needs_cc
def test_the_search_past_the_budget_leaves_the_build_as_it_was(tmp_path, monkeypatch):
    """The second derivation is optional: where it runs past the build's
    budget, the J*v has no joined forms, and the build is the one it would be
    without them, not refused."""
    from bngsim import _jacobian

    def over(*args, **kwargs):
        raise _jacobian._DerivationBudgetExceeded

    path = tmp_path / "m.net"
    path.write_text(NET.format(law="k/(1 + Km/Aobs)", a0=0.0))
    model = bngsim.Model.from_net(str(path))
    monkeypatch.setattr(_jacobian, "differentiate_rate_law", over)
    monkeypatch.setattr(_jacobian, "build_per_species_sympy", over)
    src = _codegen.generate_sens_from_model(model._core, functional=True)
    assert src is not None
    assert " != d0" not in src
    assert "bngsim_t != bngsim_t" in src


@needs_cc
def test_a_rational_root_runs_too(tmp_path):
    """sympy prints a rational exponent as a quotient: d/dk of (k*Aobs)^(3/4)
    is 3*A/(4*pow(A*k, 1.0/4.0)), 0/0 at A = 0, where it is 0. The pow is read
    as a root, and the run gives the closed form."""
    assert _codegen._can_be_indeterminate_at_zero("3.0*obs[0]/(4.0*pow(obs[0]*p[0], 1.0/4.0))")
    r = _run(tmp_path, "(k*Aobs)^(3/4)", ["k", "q"])
    import mpmath

    with mpmath.workdps(30):
        i = mpmath.quad(lambda t: (K * Q * t) ** 0.75, [0, T])
        dk = mpmath.quad(lambda t: 0.75 * (Q * t) ** 0.75 * K**-0.25, [0, T])
        dq = mpmath.quad(lambda t: 0.75 * K**0.75 * (Q * t) ** -0.25 * t, [0, T])
        want = [float(X0 * mpmath.exp(-i) * d) for d in (dk, dq)]
    np.testing.assert_allclose(np.asarray(r.sensitivities)[-1, 3, :], want, rtol=1e-6)


def test_a_derivative_at_its_limit_to_rounding_has_one():
    """A derivative already at its limit at 1e-6, whose next values differ by
    an ulp, is taken as having that limit: its steps do not close, rounding
    does not."""
    text = "p[1]*obs[0]/(obs[0]*(1.0+p[2]/obs[0]))*(1.0+p[2]/obs[0])"
    assert _codegen._can_be_indeterminate_at_zero(text)


def test_a_marked_line_that_is_no_statement_keeps_its_primaries():
    assert _codegen._lazy_joined("    x *= bngsim_nan_to(a, b);") == ["    x *= (a);"]


@needs_cc
def test_the_searches_run_after_every_derivation_the_build_needs(tmp_path, monkeypatch):
    """The second derivation is optional, so it runs last: every derivation of
    J*v the build needs, and the comoving plan, come before the first search,
    and spend the budget first."""
    from bngsim import _jacobian

    calls: list[str] = []
    needed = _jacobian.differentiate_rate_law_c
    optional = _jacobian.differentiate_rate_law

    def needed_spy(*args, **kwargs):
        calls.append("needed")
        return needed(*args, **kwargs)

    def optional_spy(*args, **kwargs):
        calls.append("search")
        return optional(*args, **kwargs)

    monkeypatch.setattr(_jacobian, "differentiate_rate_law_c", needed_spy)
    monkeypatch.setattr(_jacobian, "differentiate_rate_law", optional_spy)
    net = NET.replace(
        "begin functions\n    1 f() {law}\nend functions",
        "begin functions\n    1 f() {law}\n    2 g() k/(1 + Km/Aobs)^2\nend functions",
    ).replace("    2 3 4 f\n", "    2 3 4 f\n    3 3 4 g\n")
    path = tmp_path / "m.net"
    path.write_text(net.format(law="k/(1 + Km/Aobs)", a0=0.0))
    src = _codegen.generate_sens_from_model(
        bngsim.Model.from_net(str(path))._core, functional=True
    )
    assert src is not None and " != d0" in src
    assert calls.count("needed") == 2 and calls.count("search") == 2
    assert calls.index("search") > max(i for i, c in enumerate(calls) if c == "needed")


def test_past_the_deadline_no_joined_form_is_looked_for():
    """The joined form is optional: with the build's deadline passed it is not
    looked for, and with time left it is."""
    import sympy as sp
    from bngsim import _jacobian
    from bngsim._expr_sympy import emit_sympy_c, parse_to_sympy

    refs = {"Aobs": "obs[0]", "k": "p[0]", "Km": "p[2]"}.get
    d = sp.diff(parse_to_sympy("k/(1 + Km/Aobs)"), sp.Symbol("Aobs"))
    primary = emit_sympy_c(d, refs)
    now = _jacobian._derivation_clock()
    assert _codegen._limit_form_c(d, refs, primary, now - 1.0) is None
    assert _codegen._limit_form_c(d, refs, primary, now + 600.0) is not None


def test_a_joined_form_that_gives_no_number_is_not_kept():
    """k/A + Km/A^2 joins to (A*k + Km)/A^2, different text and infinite at
    A = 0 as it was: a form that gives no number where the derivative gives
    none is a line of the build for nothing."""
    import sympy as sp
    from bngsim._expr_sympy import emit_sympy_c

    a, k, km = sp.symbols("Aobs k Km")
    refs = {"Aobs": "obs[0]", "k": "p[0]", "Km": "p[2]"}.get
    d = k / a + km / a**2
    primary = emit_sympy_c(d, refs)
    assert emit_sympy_c(sp.together(d), refs, rewrites=False) != primary
    assert _codegen._limit_form_c(d, refs, primary) is None


def test_each_state_is_set_to_zero_alone():
    """d/dA of k/(1 + B/A) is NaN at A = 0 with the limit k/B while B is not 0.
    With both at 0 it has none, so the states are tried one at a time."""
    ratio = "(1.0+obs[1]/obs[0])"
    text = f"p[0]*(obs[1]/obs[0]/obs[0])/({ratio}*{ratio})"
    assert _codegen._can_be_indeterminate_at_zero(text)


def test_a_derivative_past_the_length_cap_is_not_looked_at():
    """The cap bounds what the search costs a build: the same derivative, made
    longer than the cap by terms that change nothing, is left alone."""
    text = "p[1]*obs[0]/(obs[0]*(1.0+p[2]/obs[0]))"
    assert _codegen._can_be_indeterminate_at_zero(text)
    long = text + "+0.0*p[3]" * 60
    assert len(long) > _codegen._LIMIT_FORM_MAX_CHARS
    assert not _codegen._can_be_indeterminate_at_zero(long)
