"""A branch that divides by its guard's own quantity, run past the guard (issue #2060).

``if(N > 0, b*S*I/N, 0)`` is how a rate is written where a population can die
out: its division has no value on the guard's surface, but S and I are parts of
N, so the rate goes to 0 with it. The held engine reads such a branch at 0 from
the surface on. A part that only stays bounded there (``I/N``) is read as
written. A pole (``1/N``, ``ln(N)``) is still refused.
"""

from __future__ import annotations

import math

import bngsim
import numpy as np
import pytest
from bngsim._held import held_model
from bngsim._switch_table import switch_table

ZERO, BOUNDED, REFUSED = "goes to 0", "stays bounded", "refused"
TIGHT = {"rtol": 1e-9, "atol": 1e-11}


def _ant(text: str) -> bngsim.Model:
    return bngsim.Model.from_antimony_string(text)


def _last(result, name: str) -> float:
    return float(np.asarray(result.species)[-1, list(result.species_names).index(name)])


def _reads(law: str, guard: str = "N > 0", rest: str = "") -> str:
    """What the table makes of ``law`` where ``guard`` reaches its surface."""
    model = _ant(
        f"S = 1; I = 2; X = 1; K = 5; n = 2; c = 1; {rest or 'N := S + I;'}"
        f"J: -> Y; piecewise({law}, {guard}, 0); D: S -> ; S; E: I -> ; I; F: X -> ; X; Y = 0;"
    )
    table = switch_table(model)
    if not any(m.on_surface for m in table.marks):
        return "not marked"
    if not table.quiet:
        return REFUSED
    (parts,) = table.quiet.values()
    return BOUNDED if parts.bounded else ZERO


@pytest.mark.parametrize(
    ("law", "expected"),
    [
        ("c*S*I/N", ZERO),
        ("c/N*S*I", ZERO),
        ("(1/N)*S*I", ZERO),
        ("S*I/(S + I)", ZERO),
        ("S*I/N^2", BOUNDED),
        ("S*I/(N*N)", BOUNDED),
        ("S*S*I/N^2", ZERO),
        ("S*I/N^3", REFUSED),
        ("S*I/(S^2 + S*I)", REFUSED),
        ("S*I/(S + I + X)", "not marked"),
        ("c*S/N", BOUNDED),
        ("X*S/N", BOUNDED),
        ("c + S/N", BOUNDED),
        ("c + S*I/N", ZERO),
        ("N*ln(K/N)", ZERO),
        ("S*ln(N)^2", ZERO),
        ("N*ln((K - N)/N)", ZERO),
        ("N*log10(N) + X", ZERO),
        ("S*N^(-0.5)", ZERO),
        ("S^n*ln(N)", ZERO),
        ("sqrt(S)*ln(N)", ZERO),
        ("S/N^2", REFUSED),
        ("1/N", REFUSED),
        ("X/N", REFUSED),
        ("ln(N)", REFUSED),
        ("S*I/N^3", REFUSED),
        ("S*I/N + ln(N)", REFUSED),
        ("S*I/N + X/N", REFUSED),
    ],
)
def test_what_a_guarded_law_comes_to_on_its_surface(law, expected):
    assert _reads(law) == expected


@pytest.mark.parametrize(
    ("law", "guard", "expected"),
    [
        ("X*ln(X)", "X > 0", ZERO),
        ("X*ln(X)", "X >= 0", ZERO),
        ("X*ln(X)", "0 < X", ZERO),
        ("X^2/X", "X > 0", ZERO),
        ("X/X", "X > 0", BOUNDED),
        ("S/X", "X > 0", REFUSED),
        ("X*S/(X + S)", "X > 0", "not marked"),
        # A part of what the guard reads, over another part of it.
        ("S/I", "S + I > 0", "not marked"),
        # A guard whose quantity is a difference may reach 0 with S and I far
        # from it.
        ("S*I/(S - I)", "S - I > 0", REFUSED),
        ("(S - I)*ln(S - I)", "S - I > 0", REFUSED),
        # Both conditions decide the `if`.
        ("S*I/N", "N > 0 && time > 1", ZERO),
    ],
)
def test_what_other_guards_make_of_one(law, guard, expected):
    assert _reads(law, guard) == expected


@pytest.mark.parametrize("codegen", [False, True], ids=["interpreted", "compiled"])
@pytest.mark.parametrize("guard", ["N > 0", "N >= 0", "0 < N"])
def test_two_pools_that_die_out_leave_what_they_made(guard, codegen):
    """A = e^(-2t) and B = 2e^(-2t), so A*B/(A + B) is 2/3*e^(-2t), whose
    integral is 1/3. At t = 300 both are far under the tolerance, where the
    solver's error has left them with either sign."""
    model = _ant(
        "A = 1; B = 2; C = 0; N := A + B; D1: A -> ; 2*A; D2: B -> ; 2*B;"
        f"J: -> C; piecewise(A*B/N, {guard}, 0);"
    )
    for n_points in (2, 31, 301):
        model.reset()
        r = bngsim.Simulator(model, codegen=codegen).run((0, 300), n_points=n_points, **TIGHT)
        assert _last(r, "C") == pytest.approx(1 / 3, rel=1e-7)


@pytest.mark.parametrize(
    "law",
    [
        "piecewise(k*S*ln(K/S), S > 0, 0)",
        "piecewise(k*S*ln(K/S), S >= 0, 0)",
        "piecewise(0, S <= 0, k*S*ln(K/S))",
        # A switch inside the guarded part.
        "piecewise(piecewise(k, time > 1000, k)*S*ln(K/S), S > 0, 0)",
    ],
)
def test_a_guarded_logarithm_keeps_its_value_and_its_columns(law):
    """S = e^(-3t): the integral of k*S*ln(K/S) is k/3*(ln(K) + 1)."""
    model = _ant(f"S = 1; C = 0; k = 0.7; K = 5; D: S -> ; 3*S; J: -> C; {law};")
    r = bngsim.Simulator(model, sensitivity_params=["k", "K"]).run((0, 60), n_points=4, **TIGHT)
    assert _last(r, "C") == pytest.approx(0.7 / 3 * (math.log(5) + 1), rel=1e-6)
    columns = np.asarray(r.sensitivities)[-1, list(r.species_names).index("C")]
    assert columns[0] == pytest.approx((math.log(5) + 1) / 3, rel=1e-5)
    assert columns[1] == pytest.approx(0.7 / 3 / 5, rel=1e-5)


@pytest.mark.parametrize("guard", ["N > 0", "N >= 0"])
def test_a_removal_that_two_pools_share_stops_where_they_run_out(guard):
    """N = A + B falls at 1.5 whatever A and B are, and each keeps its share
    of it: both reach 0 at t = 2, where the shares have no value."""
    model = _ant(
        "A = 1; B = 2; T = 0; N := A + B;"
        f"J: A -> ; piecewise(1.5*A/N, {guard}, 0); K: B -> ; piecewise(1.5*B/N, {guard}, 0);"
        f"L: -> T; piecewise(1, {guard}, 0);"
    )
    r = bngsim.Simulator(model).run((0, 6), n_points=7, **TIGHT)
    t = np.asarray(r.time)
    left = np.maximum(0.0, 1 - t / 2)
    names = list(r.species_names)
    np.testing.assert_allclose(np.asarray(r.species)[:, names.index("A")], left, atol=1e-7)
    np.testing.assert_allclose(np.asarray(r.species)[:, names.index("B")], 2 * left, atol=1e-7)
    if guard == "N > 0":
        assert _last(r, "T") == pytest.approx(2.0, rel=1e-6)


FORCES = {
    "in the rate": "J: S -> I; piecewise(b*S*I/N, N > 0, 0);",
    "a rule of its own": "lam := piecewise(b*I/N, N > 0, 0); J: S -> I; lam*S;",
    "through a rule": "share := I/N; J: S -> I; piecewise(b*S*share, N > 0, 0);",
    "with a lockdown": "J: S -> I; piecewise(piecewise(0.5, time > 1, 1)*b*S*I/N, N > 0, 0);",
}


@pytest.mark.parametrize("force", list(FORCES))
def test_an_epidemic_whose_population_dies_out_runs_to_the_end(force):
    """N = 1000*e^(-2t), whatever the infection does. Until it dies out the
    rows are those of the law with no guard."""
    head = "S = 990; I = 10; R = 0; b = 5; N := S + I + R;"
    tail = "G: I -> R; I; DS: S -> ; 2*S; DI: I -> ; 2*I; DR: R -> ; 2*R;"
    r = bngsim.Simulator(_ant(head + FORCES[force] + tail)).run((0, 100), n_points=101, **TIGHT)
    assert np.all(np.abs(np.asarray(r.species)[-1]) < 1e-9)
    total = np.asarray(r.species).sum(axis=1)
    np.testing.assert_allclose(total, 1000 * np.exp(-2 * np.asarray(r.time)), atol=1e-6)
    bare = FORCES[force].replace(", N > 0, 0)", ", time >= -1, 0)")
    assert bare != FORCES[force]
    free = bngsim.Simulator(_ant(head + bare + tail)).run((0, 3), n_points=4, **TIGHT)
    np.testing.assert_allclose(np.asarray(r.species)[:4], np.asarray(free.species), rtol=1e-6)


SIR_NET = """begin parameters
    1 b 5
    2 m 2
end parameters
begin functions
    1 share() Iobs/Ntot
    2 lam() if(Ntot>0,b*share(),0)
end functions
begin species
    1 S() 990
    2 I() 10
end species
begin reactions
    1 1 2 lam
    2 1 0 m
    3 2 0 m
end reactions
begin groups
    1 Sobs 1
    2 Iobs 2
    3 Ntot 1,2
end groups
"""


def test_observables_of_a_network_are_read_as_parts_of_their_total(tmp_path):
    """In a network the guard reads an observable, Ntot, and the rate another,
    Iobs, whose species are among Ntot's."""
    path = tmp_path / "sir.net"
    path.write_text(SIR_NET)
    model = bngsim.Model.from_net(str(path))
    (parts,) = switch_table(model).quiet.values()
    assert parts.bounded and not parts.zero
    r = bngsim.Simulator(model).run((0, 100), n_points=11, **TIGHT)
    assert np.all(np.abs(np.asarray(r.species)[-1]) < 1e-9)


@pytest.mark.parametrize("law", ["0.1/N", "-0.01*ln(N)"])
def test_a_pole_on_the_guards_surface_is_still_refused(law):
    """1/N stops the solver just before the surface, ln(N) at it."""
    model = _ant(f"A = 1; C = 0; N := A; D: A -> ; 0.5; J: -> C; piecewise({law}, N > 0, 0);")
    with pytest.raises(bngsim.SimulationError) as info:
        bngsim.Simulator(model).run((0, 5), n_points=3)
    assert info.value.code in ("solver.branch_not_finite", "solver.convergence_failure")


def test_two_pools_emptied_as_a_square_root_stay_empty():
    """N = S + I with N' = -k*sqrt(N), so sqrt(N) = sqrt(5) - t/2 is 0 from 2*sqrt(5) on. A
    millionth of what is left has a thousandth of the rate, which was read as a jump there."""
    model = _ant(
        "S = 4; I = 1; N := S + I; Y = 0; k = 1;"
        "J: S -> Y; piecewise(k*S/sqrt(N), N > 0, 0); R: I -> Y; piecewise(k*I/sqrt(N), N > 0, 0);"
    )
    result = bngsim.Simulator(model).run((0, 200), n_points=401, **TIGHT)
    left = np.maximum(math.sqrt(5) - np.asarray(result.time) / 2, 0) ** 2
    y = np.asarray(result.species)[:, list(result.species_names).index("Y")]
    np.testing.assert_allclose(y, 5 - left, atol=1e-7)


def test_a_jump_at_rest_on_the_surface_is_still_refused():
    """C' goes to 1/3 as A and B die out and is 0 past the guard: which of the
    two holds from there on is the solver's rounding."""
    model = _ant(
        "A = 1; B = 2; C = 0; D1: A -> ; 2*A; D2: B -> ; 2*B;"
        "J: -> C; piecewise(A/(A + B), A + B > 0, 0);"
    )
    with pytest.raises(bngsim.SimulationError, match="come to rest on the surface"):
        bngsim.Simulator(model).run((0, 300), n_points=6)


def test_the_copy_reads_the_branch_as_written_on_its_own_side():
    model = _ant("S = 1; I = 2; N := S + I; J: S -> I; piecewise(S*I/N, N > 0, 0);")
    held = held_model(model)
    held.fill(0.0, [1.0, 2.0])
    assert held.rhs(0.0, [1.0, 2.0]) == model._core._eval_rhs(0.0, [1.0, 2.0])
    # On the surface and past it, with the branch still held.
    for y in ([0.0, 0.0], [-1e-9, 0.0], [1e-9, -1e-9], [-2e-9, 1e-9]):
        assert held.rhs(0.0, y) == [0.0, 0.0]


@pytest.mark.parametrize("kill", [0.5, 2.0, 5.0])
def test_a_tumour_under_a_drug_shrinks_to_nothing(kill):
    """Gompertz growth, ln(N/K)' = -r*ln(N/K) - kill from t = 5 on."""
    model = _ant(
        f"r = 0.1; K = 1e9; kill = {kill}; N = 1e6; J: -> N; piecewise(r*N*ln(K/N), N > 0, 0);"
        "D: N -> ; kill*N*piecewise(1, time > 5, 0);"
    )
    r = bngsim.Simulator(model).run((0, 100), n_points=21)
    x5 = math.log(1e6 / 1e9) * math.exp(-0.5)
    t = np.asarray(r.time)[1:]
    x = (x5 + kill / 0.1) * np.exp(-0.1 * (t - 5)) - kill / 0.1
    exact = 1e9 * np.exp(x)
    np.testing.assert_allclose(np.asarray(r.species)[1:, 0], exact, rtol=1e-4, atol=1e-5)


def test_a_steady_state_with_nothing_left_is_found():
    model = _ant(
        "S = 9; I = 1; N := S + I; J: S -> I; piecewise(S*I/N, N > 0, 0);D: S -> ; S; E: I -> ; I;"
    )
    r = bngsim.Simulator(model).steady_state()
    assert r.converged
    assert np.all(np.abs(np.asarray(r.concentrations)) < 1e-6)
