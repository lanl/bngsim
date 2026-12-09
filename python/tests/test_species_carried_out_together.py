"""Species that carry each other out through minus infinity are refused.

Where the right-hand side comes back non-finite, GH #135 reads it again with
the species below 0 at 0. #1751 (issue #1679) leaves a species alone where the
run carried it to an overflow of its own law: X' = -(1 + X^2) from X = 1 is
tan(pi/4 - t), which has no value from 3 pi/4 on, and the run is refused there.
Its test reads one far slot at its value, every other at 0, and keeps the slot
where its own row is infinite and its own law drives it on down.

Species that carry each other out were still returned (issue #1827). In
X' = -(1 + Y^2), Y' = -(1 + X^2) each law overflows through the other species,
so no slot's own row is infinite on that reading, none was kept, and the clamp
read both at 0, where each law is -1: from 1, 1 (X = Y = tan(pi/4 - t)) the
run returned X(3) = -3.5e+286 with no error. Where no slot is kept on its own
and two or more started the step far below 0, they are now read once all at
their values, and those whose own row is infinite there and whose own law
drives them down are left alone together, with every other one whose own
law drives it down there: where the laws grow at different rates only one row
overflows, through the other species, and read at 0 that species made the
reading finite again. The run is refused at the blow-up, as the difference
quotient already refused the symmetric pair.

An undershoot the clamp is for is read at 0 as before: two species that
overflow each other's laws but whose own laws push them back up toward 0.

Oracles: the closed forms (the blow-up time; tan(pi/4 - t) up to it; the
abs() pair's exponentials, which have no blow-up), and the difference quotient.
"""

from __future__ import annotations

import math
import re
import shutil

import bngsim
import bngsim._codegen as cg
import numpy as np
import pytest

_CC = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
_HAS_KLU = getattr(bngsim, "HAS_KLU", False)

_ROUTES = [
    pytest.param({}, id="default"),
    pytest.param({"jacobian": "analytical"}, id="analytical"),
    pytest.param({"jacobian": "fd"}, id="fd"),
    pytest.param({"codegen": False}, id="interpreted"),
    pytest.param(
        {"codegen": True},
        id="compiled",
        marks=pytest.mark.skipif(_CC is None, reason="no C compiler on PATH"),
    ),
    pytest.param(
        {"jacobian": "analytical", "force_sparse_linear_solver": True},
        id="analytical-klu",
        marks=pytest.mark.skipif(not _HAS_KLU, reason="KLU not compiled"),
    ),
]

PAIR = "species X = 1, Y = 1;\n  J1: X -> ; 1 + Y*Y;\n  J2: Y -> ; 1 + X*X;"
PAIR_12 = "species X = 1, Y = 2;\n  J1: X -> ; 1 + Y*Y;\n  J2: Y -> ; 1 + X*X;"
RING = (
    "species X = 1, Y = 1, Z = 1;\n  J1: X -> ; 1 + Y*Y;\n  J2: Y -> ; 1 + Z*Z;\n"
    "  J3: Z -> ; 1 + X*X;"
)
EXP_PAIR = "species X = 1, Y = 1;\n  J1: X -> ; 1 + exp(-Y);\n  J2: Y -> ; 1 + exp(-X);"
# Laws that grow at different rates: only Y's overflows, through X.
UNEVEN = "species X = 1, Y = 1;\n  J1: X -> ; 1 + Y*Y;\n  J2: Y -> ; 1 + X*X*X*X;"
# The pair, and Z carried out by X; Z's law overflows first, through X.
PASSENGER = PAIR + "\n  species Z = 1;\n  J3: Z -> ; 1 + X*X*X*X;"
# Each pair from 1, 1 stays symmetric, X = Y: the quadratic is X' = -(1 + X^2),
# tan(pi/4 - t), and the exponential X' = -(1 + exp(-X)), which reaches -inf at
# ln(e + 1).
T_TAN = 3.0 * math.pi / 4.0
T_EXP = math.log(math.e + 1.0)
# No closed form: where DOP853 at rtol 1e-10 to 1e-13 stalls, to 1e-12.
T_UNEVEN = 2.0315275818


@pytest.fixture(autouse=True)
def _cold_codegen_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(cg, "CACHE_DIR", tmp_path / "cg")


def _sim(body, **kw):
    return bngsim.Simulator(
        bngsim.Model.from_antimony_string(f"model m\n  {body}\nend"), "ode", **kw
    )


def _assert_refused_at(info, t_star, grid):
    # CVODE's own failure after cutting the step until none was left, as for
    # #1679's one species: not the refusal at a pole. Where the message keeps
    # the non-finite reading's time, that is the blow-up; where it names only
    # the output CVODE was integrating to, that is the first one past it.
    msg = str(info.value)
    assert "has carried" not in msg, msg
    found = re.search(r"non-finite value at t=([0-9.eE+-]+?)\.? ", msg)
    if found:
        assert abs(float(found.group(1)) - t_star) < 1e-3, msg
        return
    found = re.search(r"failed at t=([0-9.eE+-]+) ", msg)
    assert found, msg
    assert float(found.group(1)) == min(t for t in grid if t > t_star), msg


@pytest.mark.parametrize(
    ("body", "t_star"),
    [
        (PAIR, T_TAN),
        (RING, T_TAN),
        (EXP_PAIR, T_EXP),
        (UNEVEN, T_UNEVEN),
        (PASSENGER, T_TAN),
    ],
    ids=["pair", "ring of three", "exp pair", "uneven pair", "pair with a passenger"],
)
@pytest.mark.parametrize("kw", _ROUTES)
def test_species_carried_out_together_are_refused_at_their_blowup(body, t_star, kw):
    # Main returned X(3) = -3.5e+286 (pair), -1.0e+290 (ring) and X(2) = -711.2
    # (exp pair) on every route but the difference quotient, and X(3) =
    # -5.2e+256 (uneven pair; the quotient refused it) and -8.6e+153 (pair with a
    # passenger, on every route). The first fix of #1827 still returned the last
    # two: it kept only the slots whose own rows overflow.
    sim = _sim(body, **kw)
    with pytest.raises(bngsim.SimulationError) as info:
        sim.run((0.0, 3.0), 4)
    _assert_refused_at(info, t_star, [0.0, 1.0, 2.0, 3.0])


@pytest.mark.parametrize("kw", _ROUTES)
def test_an_asymmetric_pair_is_refused_before_it_is_returned(kw):
    # From 1, 2 the pair leaves before t = 2; main returned X(2) = -2.2e+283.
    with pytest.raises(bngsim.SimulationError):
        _sim(PAIR_12, **kw).run((0.0, 3.0), 4)


@pytest.mark.parametrize("t_end", [1.0, 2.0, 2.3])
def test_up_to_its_blowup_the_pair_is_the_closed_form(t_end):
    # Below 0 from pi/4 on, and finite: nothing is retried.
    result = _sim(PAIR).run((0.0, t_end), 11)
    t = np.asarray(result.time)
    exact = np.tan(np.pi / 4 - t)
    for col in np.asarray(result.species, dtype=float).T:
        assert np.abs(col - exact).max() < 1e-4 * np.abs(exact).max()


@pytest.mark.parametrize("kw", _ROUTES)
def test_a_pair_that_only_grows_is_returned(kw):
    # X' = -(1 + |Y|), Y' = -(1 + |X|) has no blow-up: from 1, 1, X = Y =
    # 2 exp(-t) - 1 to ln 2, then 1 - exp(t)/2.
    result = _sim(
        "species X = 1, Y = 1;\n  J1: X -> ; 1 + abs(Y);\n  J2: Y -> ; 1 + abs(X);", **kw
    ).run((0.0, 3.0), 7)
    t = np.asarray(result.time)
    exact = np.where(t < math.log(2.0), 2.0 * np.exp(-t) - 1.0, 1.0 - np.exp(t) / 2.0)
    x = np.asarray(result.species, dtype=float)[:, 0]
    assert np.abs(x - exact).max() < 1e-5 * np.abs(exact).max()


@pytest.mark.parametrize("kw", _ROUTES)
def test_undershoots_that_overflow_each_others_laws_are_clamped_as_before(kw):
    # U and W at -8e-5 are 8e7 atols below 0 at atol 1e-12, inside the
    # tolerance of a species emptied from 1 at rtol 1e-5. Each is consumed at
    # its own amount times exp(-other/1e-7), which is exp(800) = inf at -8e-5 and
    # finite one atol below 0. Read together at their values both rows are
    # infinite, but +inf: each law pushes its species back up toward 0, so these
    # are the undershoots the clamp is for. Read at 0 nothing moves them, and the
    # run returns them where they were put, as on main.
    model = bngsim.Model.from_antimony_string(
        "model m\n  species U = 1, W = 1, Z = 0;\n"
        "  J1: U -> Z; U*exp(-W/1e-7);\n  J2: W -> Z; W*exp(-U/1e-7);\nend"
    )
    model.set_concentration("U", -8e-5)
    model.set_concentration("W", -8e-5)
    result = bngsim.Simulator(model, "ode", **kw).run((0.0, 1.0), 3, rtol=1e-6, atol=1e-12)
    species = dict(
        zip(result.species_names, np.asarray(result.species, dtype=float).T, strict=True)
    )
    assert np.all(species["U"] == -8e-5)
    assert np.all(species["W"] == -8e-5)
    assert np.all(species["Z"] == 0.0)
