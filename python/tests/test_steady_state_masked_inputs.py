"""``steady_state(mask=...)`` where a kept species reads a masked one (issue #1526).

A mask says which species are measured, not which move. A masked species that
a kept one reads, directly or through other masked species, is an input of the
kept equations: while it moves, the kept species are at rest only for now. The
kept residual alone, and a Newton root solved with the masked species held,
were taken there: ``0 -> M``, ``M -> 0``, ``M -> M + X``, ``X -> 0`` with only
``X`` kept came back ``X = 0``, converged and ``'stable'``, for a steady state
of 2.

A state the dynamics have not vouched for is now taken only where the masked
inputs are at rest in the criterion's own measure: a Newton root, the start,
and a stop by the residual test. Under ``"scaled"`` a state the run test
passes keeps its verdict. These tests cover:

- the issue's model by each call, the batch, and BIOMD0000000341 with G out;
- a cascade, where the kept residual is under ``tol`` for many steps;
- which species are inputs: a counter made at a constant rate is one, masked
  species no kept one reads are not, and neither is a ``$``-fixed species nor
  what only it reads, kept or not;
- the measure the inputs are asked in: under ``"scaled"`` the Newton step and
  not ``tol``, in units where every rate is under ``tol``, and a root whose
  input is within the step though its rate is over ``tol``; under
  ``"residual"`` inputs whose rates are rounding are at rest, and inputs
  under ``tol`` pass;
- a kept species at rest while its masked input grows: converged under
  ``"scaled"``, as before, and not under ``"residual"``;
- a march that waits for inputs that ring down slowly is not "stalled",
  one whose kept species do not settle is, as with no mask (two models of
  ``tests/data``), and so is one whose kept species are at rest beside
  inputs that never are;
- an input read through an SBML assignment rule;
- Newton is still taken where the inputs are at rest, and with no mask
  nothing changes.

Each expected value is a closed form, derived beside it, or the solve with no
mask where the test says so.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import bngsim
import numpy as np
import pytest

# Tolerance of a returned state against its closed form. A solve stops at
# ||f||_2/n < tol = 1e-9 over the species it tests, and the slowest mode of
# these networks decays at 0.5, so the state is within about 1e-9/0.5 of the
# root in each species, times a few for the stages it passes through. A
# masked input is taken within rtol = 1e-8 of its value, and a kept species
# that follows it is as far from its own. 1e-6 leaves two orders over that
# and is six below the errors tested for (0 for 2, 4.9e-32 for 1).
REL = 1e-6

# 0 -> M (k0), M -> 0 (k1), M -> M + X (ks), X -> 0 (kd).
# M* = k0/k1 = 1 and X* = ks M*/kd = 2 (eigenvalues -1 and -0.5).
READOUT = """begin parameters
    1 k0 1.0
    2 k1 1.0
    3 ks 1.0
    4 kd 0.5
end parameters
begin species
    1 M() {m0}
    2 X() 0
end species
begin reactions
    1 0 1 k0
    2 1 0 k1
    3 1 1,2 ks
    4 2 0 kd
end reactions
"""

# 0 -> A at 1; A makes B, B makes C, C makes D; each decays at 1. All are 1 at
# rest. From 0, D' = C - D ~ t^3/6, under tol = 1e-9 until t = 1.8e-3.
CASCADE = """begin parameters
    1 k 1.0
end parameters
begin species
    1 A() 0
    2 B() 0
    3 C() 0
    4 D() 0
end species
begin reactions
    1 0 1 k
    2 1 0 k
    3 1 1,2 k
    4 2 0 k
    5 2 2,3 k
    6 3 0 k
    7 3 3,4 k
    8 4 0 k
end reactions
"""

# T' = 1 (a counter: its rate reads nothing) and X' = ks T - kd X.
# X(t) = (ks/kd) t - (ks/kd^2) (1 - exp(-kd t)): no steady state.
COUNTER = """begin parameters
    1 k0 1.0
    2 ks 1.0
    3 kd 0.5
end parameters
begin species
    1 T() 0
    2 X() 0
end species
begin reactions
    1 0 1 k0
    2 1 1,2 ks
    3 2 0 kd
end reactions
"""

# T' = 1 and X' = ks T^4/(K + T^4) - kd X: X is at ks/kd = 2 to 1e-8 by
# T = 100 and stays there while T counts on.
COUNTER_SATURATING = """begin parameters
    1 k0 1.0
    2 ks 1.0
    3 kd 0.5
    4 K  1.0
end parameters
begin functions
    1 sat() ks*Ttot^4/(K+Ttot^4)
end functions
begin species
    1 T() 0
    2 X() 0
end species
begin reactions
    1 0 1 k0
    2 0 2 sat
    3 2 0 kd
end reactions
begin groups
    1 Ttot 1
end groups
"""

# M' = g M from 1 (M = exp(g t), never at rest) and X' = ks M/(K + M) - kd X:
# X goes to ks/kd = 2 as K/M goes to 0, within 1e-12 of it by t = 600.
GROWING_INPUT = """begin parameters
    1 g  0.05
    2 ks 1.0
    3 kd 0.5
    4 K  1.0
end parameters
begin functions
    1 sat() ks*Mtot/(K+Mtot)
end functions
begin species
    1 M() 1
    2 X() 0
end species
begin reactions
    1 1 1,1 g
    2 0 2 sat
    3 2 0 kd
end reactions
begin groups
    1 Mtot 1
end groups
"""

# U' = g U from 1 and V' = U - V read each other and are read by nothing
# else; X' = k - kd X is on its own, X* = k/kd = 2, within 1e-9 of it by
# t = 45 (exp(-0.5 t) < 5e-10).
UNREAD_PAIR = """begin parameters
    1 g  0.05
    2 k  1.0
    3 kd 0.5
end parameters
begin species
    1 U() 1
    2 V() 0
    3 X() 0
end species
begin reactions
    1 1 1,1 g
    2 1 1,2 k
    3 2 0 k
    4 0 3 k
    5 3 0 kd
end reactions
"""

# 0 -> M at 1 (M counts on), M -> M + E with E $-fixed at 2, so E does not
# change, and X' = ks E - kd X: X* = ks E/kd = 4, where X starts.
BEHIND_A_FIXED_SPECIES = """begin parameters
    1 k0 1.0
    2 ks 1.0
    3 kd 0.5
end parameters
begin species
    1 M() 0
    2 $E() 2
    3 X() 4
end species
begin reactions
    1 0 1 k0
    2 1 1,2 k0
    3 2 2,3 ks
    4 3 0 kd
end reactions
"""

# U and V ring down around (1, 1): U' = -a (U - 1) - w (V - 1) and
# V' = w (U - 1) - a (V - 1), amplitude 0.5 exp(-a t), under 1e-9 by t = 401
# at a = 0.05. X' = ks U^8/(K + U^8) - kd X reads U through a law saturated
# for every U the ring passes (K = 1e-12): X stays at ks/kd = 2, where it
# starts, to 1e-12.
RING_DOWN = """begin parameters
    1 a  0.05
    2 w  1.0
    3 ks 1.0
    4 kd 0.5
    5 K  1e-12
end parameters
begin functions
    1 fu() -a*(Utot-1)-w*(Vtot-1)
    2 fv() w*(Utot-1)-a*(Vtot-1)
    3 sat() ks*Utot^8/(K+Utot^8)
end functions
begin species
    1 U() 1.5
    2 V() 1
    3 X() 2
end species
begin reactions
    1 0 1 fu
    2 0 2 fv
    3 0 3 sat
    4 3 0 kd
end reactions
begin groups
    1 Utot 1
    2 Vtot 2
end groups
"""

# The issue's model in SBML, with X made at ks p and p = 2 M by an assignment
# rule: X reads M through the rule alone. M* = 1 and X* = ks 2 M*/kd = 4.
_MATH = 'xmlns="http://www.w3.org/1998/Math/MathML"'
THROUGH_A_RULE = f"""<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level2/version4" level="2" version="4">
 <model id="readout_through_a_rule">
  <listOfCompartments><compartment id="c" size="1"/></listOfCompartments>
  <listOfSpecies>
   <species id="M" compartment="c" initialConcentration="0"/>
   <species id="X" compartment="c" initialConcentration="0"/>
  </listOfSpecies>
  <listOfParameters>
   <parameter id="k0" value="1"/><parameter id="k1" value="1"/>
   <parameter id="ks" value="1"/><parameter id="kd" value="0.5"/>
   <parameter id="p" value="0" constant="false"/>
  </listOfParameters>
  <listOfRules>
   <assignmentRule variable="p"><math {_MATH}>
    <apply><times/><cn>2</cn><ci>M</ci></apply></math></assignmentRule>
  </listOfRules>
  <listOfReactions>
   <reaction id="R1" reversible="false">
    <listOfProducts><speciesReference species="M"/></listOfProducts>
    <kineticLaw><math {_MATH}><ci>k0</ci></math></kineticLaw>
   </reaction>
   <reaction id="R2" reversible="false">
    <listOfReactants><speciesReference species="M"/></listOfReactants>
    <kineticLaw><math {_MATH}><apply><times/><ci>k1</ci><ci>M</ci></apply></math></kineticLaw>
   </reaction>
   <reaction id="R3" reversible="false">
    <listOfProducts><speciesReference species="X"/></listOfProducts>
    <kineticLaw><math {_MATH}><apply><times/><ci>ks</ci><ci>p</ci></apply></math></kineticLaw>
   </reaction>
   <reaction id="R4" reversible="false">
    <listOfReactants><speciesReference species="X"/></listOfReactants>
    <kineticLaw><math {_MATH}><apply><times/><ci>kd</ci><ci>X</ci></apply></math></kineticLaw>
   </reaction>
  </listOfReactions>
 </model>
</sbml>
"""

CALLS = [
    pytest.param(dict(method="newton", criterion="residual"), id="newton-residual"),
    pytest.param(dict(method="newton"), id="newton-scaled"),
    pytest.param(dict(method="integration", criterion="residual"), id="integration-residual"),
    pytest.param(
        dict(method="integration", criterion="residual", atol=1e-12),
        id="integration-residual-atol-1e-12",
    ),
    pytest.param(dict(method="integration"), id="integration-scaled"),
]


def _sim(tmp_path: Path, text: str) -> bngsim.Simulator:
    path = tmp_path / "m.net"
    path.write_text(text, encoding="utf-8")
    return bngsim.Simulator(bngsim.Model.from_net(str(path)), method="ode")


@pytest.mark.parametrize("call", CALLS)
def test_a_kept_species_waits_for_the_masked_species_it_reads(tmp_path, call):
    # The issue's model. At the start X' = 0 with M' = 1.
    ss = _sim(tmp_path, READOUT.format(m0=0)).steady_state(mask=["X()"], **call)
    assert ss.converged
    assert ss.concentrations[0] == pytest.approx(1.0, rel=REL)
    assert ss.concentrations[1] == pytest.approx(2.0, rel=REL)


def test_the_batch_dose_response_follows_the_dose(tmp_path):
    # X* = ks (k0/k1)/kd = 2 k0 for each dose k0.
    doses = [0.5, 1.0, 2.0, 4.0]
    results = _sim(tmp_path, READOUT.format(m0=0)).steady_state_batch(
        [{"k0": dose} for dose in doses],
        method="newton",
        criterion="residual",
        mask=["X()"],
    )
    for dose, ss in zip(doses, results, strict=True):
        assert ss.converged
        assert ss.concentrations[1] == pytest.approx(2.0 * dose, rel=REL)


@pytest.mark.parametrize("call", CALLS)
def test_a_cascade_is_not_at_rest_for_as_long_as_its_input_is_on_the_way(tmp_path, call):
    # Three masked stages before the kept one: the kept residual is under tol
    # for the first steps of a run at default tolerances, not for one.
    ss = _sim(tmp_path, CASCADE).steady_state(mask=["D()"], **call)
    assert ss.converged
    assert np.asarray(ss.concentrations) == pytest.approx(np.ones(4), rel=REL)


@pytest.mark.parametrize("call", CALLS)
def test_a_counter_a_kept_species_reads_is_an_input(tmp_path, call):
    # The counter's rate reads nothing, and X reads it all the same. X has no
    # steady state: every call runs out its time, at the closed form.
    t = 50.0
    ss = _sim(tmp_path, COUNTER).steady_state(mask=["X()"], max_time=t, **call)
    assert not ss.converged
    assert ss.concentrations[0] == pytest.approx(t, rel=REL)
    # X(t) = 2 t - 4 (1 - exp(-t/2)) with ks = 1, kd = 0.5.
    assert ss.concentrations[1] == pytest.approx(
        2.0 * t - 4.0 * (1.0 - math.exp(-0.5 * t)), rel=REL
    )


@pytest.mark.parametrize("method", ["integration", "newton"])
def test_a_stop_under_scaled_waits_for_a_counter_its_step_holds(tmp_path, method):
    # The Newton step of "scaled" holds the counter, so at the first step it
    # put X at its root for T = 1e-9, and the solve ended there, unconverged,
    # at X = 2.8e-36. X is at 2 from T = 100 on; the run test passes it there.
    ss = _sim(tmp_path, COUNTER_SATURATING).steady_state(
        mask=["X()"], method=method, max_time=1000.0
    )
    assert ss.converged
    assert ss.concentrations[1] == pytest.approx(2.0, rel=REL)


# The counter again, read through a law that saturates late and sharply:
# with K = 1e24, T^8/(K + T^8) is 1.7e-10 at T = 60, rising at 2.2e-11, and
# is 1 to 1e-24 at T = 1e6. X starts at 1, off its root.
COUNTER_SATURATING_LATE = (
    COUNTER_SATURATING.replace("4 K  1.0", "4 K  1e24")
    .replace("Ttot^4", "Ttot^8")
    .replace("2 X() 0", "2 X() 1")
)


def test_a_burst_under_scaled_is_not_the_answer_while_a_held_input_moves(tmp_path):
    # X decays to nothing by t = 60 (exp(-30)), where X' is under tol and the
    # step, which holds T, has X at its root: a burst that ends there passes
    # the criterion's test. Taken as the answer, the run test refused it, and
    # the solve came back unconverged with X near 0. X is at ks/kd = 2 once T
    # has counted past 1e4, and the ladder goes on to there.
    ss = _sim(tmp_path, COUNTER_SATURATING_LATE).steady_state(mask=["X()"], method="newton")
    assert ss.converged
    assert ss.concentrations[1] == pytest.approx(2.0, rel=REL)


# The issue's model with X fast (kd = 1e6) and off its root at the start:
# X follows M at ks M/kd, with X' = (ks/kd) M' a millionth of the input's rate.
FAST_READOUT = READOUT.replace("4 kd 0.5", "4 kd 1e6").replace("2 X() 0", "2 X() 1e-3")


def test_a_burst_under_residual_is_not_the_answer_while_an_input_moves(tmp_path):
    # The ladder's bursts stop at tolerances of the ladder's own, one at 1e-4. There
    # M' = exp(-t) is just under 1e-4 and the kept residual is 1e-10, under
    # tol: the burst passes the residual test with M, and X behind it, 1e-4
    # short. The answer waits for M within its tolerance of 1 (2e-8), where
    # X is as near to ks M*/kd = 1e-6: both 6e-9 short as run.
    ss = _sim(tmp_path, FAST_READOUT.format(m0=0)).steady_state(
        mask=["X()"], method="newton", criterion="residual"
    )
    assert ss.converged
    assert ss.concentrations[0] == pytest.approx(1.0, rel=REL)
    assert ss.concentrations[1] == pytest.approx(1e-6, rel=REL)


@pytest.mark.parametrize("method", ["integration", "newton"])
def test_a_kept_species_at_rest_beside_a_growing_input(tmp_path, method):
    # Under "scaled" the run test integrates the input too and passes the
    # state, as it did. Under "residual" no run vouches for it, and the solve
    # is not converged; the state it returns is the same.
    sim = _sim(tmp_path, GROWING_INPUT)
    scaled = sim.steady_state(mask=["X()"], method=method, max_time=600.0)
    assert scaled.converged
    assert scaled.concentrations[1] == pytest.approx(2.0, rel=REL)
    if method == "newton":
        # A stop under "scaled" does not wait for an input its step moves:
        # the ladder ends where its burst passes, at M = 2.3e8 (t = 385), and
        # not at max_time, where M = exp(30) = 1.07e13.
        assert scaled.concentrations[0] < 1e12
    by_residual = _sim(tmp_path, GROWING_INPUT).steady_state(
        mask=["X()"], method=method, criterion="residual", max_time=600.0
    )
    assert not by_residual.converged
    assert by_residual.concentrations[1] == pytest.approx(2.0, rel=REL)
    # M = exp(g t) at t = 600: the run went to its end, in about 800 steps,
    # under the 2,000 a march whose residuals have ceased to fall is ended
    # after. The integrator holds each step to rtol = 1e-8 of M, and the
    # errors of a growing solution add up over the steps: 7e-7 here. 1e-4
    # leaves two orders, and M at the step before the last is 6% short.
    assert by_residual.concentrations[0] == pytest.approx(math.exp(0.05 * 600.0), rel=1e-4)


@pytest.mark.parametrize("call", CALLS)
def test_masked_species_no_kept_one_reads_are_not_waited_for(tmp_path, call):
    # U grows without end, and X does not read it: the solve stops when X is
    # at rest (by t = 45, U = exp(0.05 t) < 10), not at max_time (U = 1e13).
    ss = _sim(tmp_path, UNREAD_PAIR).steady_state(mask=["X()"], max_time=600.0, **call)
    assert ss.converged
    assert ss.concentrations[2] == pytest.approx(2.0, rel=REL)
    if call.get("criterion") == "residual":
        assert ss.concentrations[0] < 100.0


@pytest.mark.parametrize("criterion", ["residual", "scaled"])
def test_nothing_behind_a_fixed_species_is_an_input(tmp_path, criterion):
    # E is $-fixed, so it does not change, and neither does anything that
    # reaches X only through it: M counts on, and X is at rest where it
    # starts. Newton takes the start, as it does with no mask.
    ss = _sim(tmp_path, BEHIND_A_FIXED_SPECIES).steady_state(
        mask=["X()"], method="newton", criterion=criterion, max_time=50.0
    )
    assert ss.converged
    assert ss.method_used == "newton"
    assert ss.concentrations[2] == pytest.approx(4.0, rel=REL)
    assert ss.concentrations[0] == 0.0


# T' = 1 (a counter), T -> T + F with F $-fixed at 3, and Y' = k0 - kd Y,
# which reads neither: Y* = k0/kd = 2. The Jacobian's pattern has the read of
# T in F's row (the reaction makes F), and F's value does not change.
BESIDE_A_KEPT_FIXED_SPECIES = """begin parameters
    1 k0 1.0
    2 kd 0.5
end parameters
begin species
    1 T() 0
    2 $F() 3
    3 Y() 0
end species
begin reactions
    1 0 1 k0
    2 1 1,2 k0
    3 0 3 k0
    4 3 0 kd
end reactions
"""


@pytest.mark.parametrize("method", ["integration", "newton"])
def test_a_kept_fixed_species_starts_no_chain_of_reads(tmp_path, method):
    # F is kept and $-fixed: it is at rest whatever T does, so the counter is
    # no input, and the solve stops when Y is at rest (t = 44 for
    # 2 exp(-t/2) under 1e-9). Were T an input through F, no stop under
    # "residual" would pass (T' = 1), and the solve would run out its time.
    ss = _sim(tmp_path, BESIDE_A_KEPT_FIXED_SPECIES).steady_state(
        mask=["F()", "Y()"], method=method, criterion="residual", max_time=1000.0
    )
    assert ss.converged
    assert ss.concentrations[1] == 3.0
    assert ss.concentrations[2] == pytest.approx(2.0, rel=REL)
    # T(t) = t: the solve stopped far short of max_time.
    assert ss.concentrations[0] < 100.0


# The saturating counter in units s times smaller: T' = s and
# X' = s T^4/(s^4 + T^4) - kd X, the same model with T and X written as s T
# and s X. X goes to 2 s.
def _counter_saturating_in_units(s: float) -> str:
    return (
        COUNTER_SATURATING.replace("1 k0 1.0", f"1 k0 {s!r}")
        .replace("2 ks 1.0", f"2 ks {s!r}")
        .replace("4 K  1.0", f"4 K  {s**4!r}")
    )


@pytest.mark.parametrize("method", ["integration", "newton"])
def test_a_held_input_is_not_at_rest_by_tol_in_small_units(tmp_path, method):
    # At s = 1e-12 the counter's rate, 1e-12, is under tol = 1e-9, a number in
    # the model's units. Asked by tol, the counter was at rest at the start:
    # Newton took the start, X = 0, and the run test refused it (unconverged,
    # method_used 'newton'). A held input is at rest where its rate is 0.
    s = 1e-12
    ss = _sim(tmp_path, _counter_saturating_in_units(s)).steady_state(
        mask=["X()"], method=method, max_time=1000.0
    )
    assert ss.converged
    assert ss.concentrations[1] == pytest.approx(2.0 * s, rel=REL)


def test_under_residual_inputs_under_tol_are_at_rest_as_the_kept_species_are(tmp_path):
    # The issue's model with k0 = 1e-12, so M* = 1e-12 and X* = 2e-12. tol is
    # a number in the model's units, and every rate at the start is under it:
    # with no mask "residual" takes the start by Newton, as BNG2.pl's test
    # would, which is that criterion's own dependence on units. With M masked
    # the same state comes back with the same verdict: an input whose
    # residual is under tol is at rest by the test the kept species are held
    # to. The reference is the unmasked solve. "scaled" returns the steady
    # state with the mask.
    text = READOUT.format(m0=0).replace("1 k0 1.0", "1 k0 1e-12")
    assert text != READOUT.format(m0=0)
    unmasked = _sim(tmp_path, text).steady_state(method="newton", criterion="residual")
    masked = _sim(tmp_path, text).steady_state(mask=["X()"], method="newton", criterion="residual")
    assert masked.converged == unmasked.converged
    assert masked.method_used == unmasked.method_used == "newton"
    assert list(masked.concentrations) == list(unmasked.concentrations) == [0.0, 0.0]
    scaled = _sim(tmp_path, text).steady_state(mask=["X()"], method="newton")
    assert scaled.converged
    assert np.asarray(scaled.concentrations) == pytest.approx([1e-12, 2e-12], rel=REL)


# A + B <-> C at 1e9 beside X' = ks C/(K + C) - kd X. The flux kf A B is 7e11
# at the steady state, so f(A), f(B) and f(C) are whole multiples of 1.2e-4
# (one unit in the last place of the flux) at every state near it, and are
# not 0 at most. C* is the smaller root of kf (A0 - C)(B0 - C) = kr C, and
# X* = ks C*/((K + C*) kd).
ROUNDING_INPUTS = """begin parameters
    1 kf 1.0e-3
    2 kr 0.7e3
    3 ks 1.0
    4 kd 0.5
    5 K  1.0e8
end parameters
begin functions
    1 sat() ks*Ctot/(K+Ctot)
end functions
begin species
    1 A() 1.0e9
    2 B() 1.7e9
    3 C() 0
    4 X() 0.5
end species
begin reactions
    1 1,2 3 kf
    2 3 1,2 kr
    3 0 4 sat
    4 4 0 kd
end reactions
begin groups
    1 Ctot 3
end groups
"""


def _rounding_inputs_root(kr: float = 0.7e3, b0: float = 1.7e9) -> tuple[float, float]:
    kf, ks, kd, big_k, a0 = 1e-3, 1.0, 0.5, 1e8, 1e9
    b = a0 + b0 + kr / kf
    c = (b - math.sqrt(b * b - 4.0 * a0 * b0)) / 2.0
    return c, ks * c / ((big_k + c) * kd)


@pytest.mark.parametrize("call", CALLS)
def test_inputs_whose_rates_are_rounding_are_at_rest(tmp_path, call):
    # A rate that is rounding does not come under tol by waiting: a march
    # that waited for ||f||_2/n < 1e-9 over A, B and C ended unconverged at
    # the steady state, its kept residual 0, wherever the step it stopped on
    # did not happen to leave all three rates at exactly 0. The inputs are at
    # rest where the Newton step moves none by more than its tolerance: C by
    # 1e-8 here, of 1e9.
    c_root, x_root = _rounding_inputs_root()
    ss = _sim(tmp_path, ROUNDING_INPUTS).steady_state(mask=["X()"], max_time=1e4, **call)
    assert ss.converged
    assert ss.concentrations[2] == pytest.approx(c_root, rel=REL)
    assert ss.concentrations[3] == pytest.approx(x_root, rel=REL)


def _beside_fillers(text: str, fillers: int, made_at: float = 1.0) -> str:
    # `text` beside `fillers` species Z' = made_at - kz Z from 0 (kz = 1),
    # which nothing else reads: unknowns of the Newton step, each at made_at
    # by t = 21.
    def lines(block: str) -> int:
        return text[text.index(f"begin {block}") : text.index(f"end {block}")].count("\n") - 1

    first, n_reactions = lines("species") + 1, lines("reactions")
    species = [f"    {first + k} Z{k}() 0" for k in range(fillers)]
    reactions = []
    for k in range(fillers):
        reactions += [
            f"    {n_reactions + 1 + 2 * k} 0 {first + k} kzs",
            f"    {n_reactions + 2 + 2 * k} {first + k} 0 kz",
        ]
    return (
        text.replace("end parameters", f"    8 kz 1.0\n    9 kzs {made_at!r}\nend parameters")
        .replace("end species", "\n".join([*species, "end species"]))
        .replace("end reactions", "\n".join([*reactions, "end reactions"]))
    )


@pytest.mark.parametrize(
    ("x0", "kr", "b0"), [(0.5, 2.1e3, 1.7e9), (0.5, 2.1e3, 1.1e9), (5.0, 2.1e3, 1.7e9)]
)
def test_above_512_unknowns_inputs_whose_rates_are_rounding_are_at_rest(tmp_path, x0, kr, b0):
    # With 524 unknowns no Newton step is taken, and the inputs are at rest
    # where each rate is what rounding left of its terms: a few times 1.2e-4
    # here, one unit in the last place of the flux, where 2.2e-14 of the terms
    # is over 0.01. Held to tol alone, these three were unconverged at the
    # steady state: the march passes only where a step leaves all three rates
    # at exactly 0.
    fillers = 520
    c_root, x_root = _rounding_inputs_root(kr, b0)
    text = (
        ROUNDING_INPUTS.replace("2 kr 0.7e3", f"2 kr {kr!r}")
        .replace("2 B() 1.7e9", f"2 B() {b0!r}")
        .replace("4 X() 0.5", f"4 X() {x0!r}")
    )
    path = tmp_path / "wide.net"
    path.write_text(_beside_fillers(text, fillers), encoding="utf-8")
    model = bngsim.Model.from_net(str(path))
    names = list(model.species_names)
    ss = bngsim.Simulator(model, method="ode").steady_state(
        mask=[name not in ("A()", "B()", "C()") for name in names],
        method="integration",
        criterion="residual",
        max_time=1e4,
    )
    assert ss.converged
    assert ss.concentrations[2] == pytest.approx(c_root, rel=REL)
    assert ss.concentrations[3] == pytest.approx(x_root, rel=REL)
    assert np.asarray(ss.concentrations[4:]) == pytest.approx(np.ones(fillers), rel=REL)


def test_above_512_unknowns_a_held_input_is_not_at_rest_by_tol(tmp_path):
    # The saturating counter in units of 1e-12 beside 520 other unknowns.
    # "scaled" takes no Newton step there and stops by the residual test, and
    # the counter's rate, 1e-12, is under tol: taken as at rest, Newton
    # returned the start, X = 0, unconverged. A held input is at rest at a
    # rate of 0 here too.
    s = 1e-12
    path = tmp_path / "wide.net"
    path.write_text(
        _beside_fillers(_counter_saturating_in_units(s), 520, made_at=s), encoding="utf-8"
    )
    model = bngsim.Model.from_net(str(path))
    names = list(model.species_names)
    ss = bngsim.Simulator(model, method="ode").steady_state(
        mask=[name != "T()" for name in names], method="newton", max_time=1000.0
    )
    assert ss.converged
    # With no step, "scaled" holds a state by tol and by the run test, in
    # which a species may move by its tolerance: X is 6e-7 short of 2 s as
    # run. 1e-4 leaves two orders, and is four below the error tested for (0
    # for 2 s).
    assert ss.concentrations[1] == pytest.approx(2.0 * s, rel=1e-4)


def test_a_held_input_whose_rate_is_0_is_at_rest(tmp_path):
    # The counter with k0 = 0 stays at T = 5, and X starts at its root for
    # that, ks T^4/((K + T^4) kd) = 2 625/626. The counter's rate reads
    # nothing and is 0: Newton takes the start, as it does with no mask.
    x_root = 2.0 * 625.0 / 626.0
    text = (
        COUNTER_SATURATING.replace("1 k0 1.0", "1 k0 0.0")
        .replace("1 T() 0", "1 T() 5")
        .replace("2 X() 0", f"2 X() {x_root!r}")
    )
    ss = _sim(tmp_path, text).steady_state(mask=["X()"], method="newton")
    assert ss.converged
    assert ss.method_used == "newton"
    assert ss.concentrations[0] == 5.0
    assert ss.concentrations[1] == pytest.approx(x_root, rel=REL)


# The issue's model in large units and slow at the input: M' = k0 - k1 M from
# 0, to m = k0/k1 = 1e12 at k1 = 0.01, and X' = ks M - kd X from 4e9, to
# ks m/kd = 2e12. 1e-8 of m is 1e4, and there M' = k1 1e4 = 100.
LARGE_INPUT = """begin parameters
    1 k0 1.0e10
    2 k1 1.0e-2
    3 ks 1.0
    4 kd 0.5
end parameters
begin species
    1 M() 0
    2 X() 4e9
end species
begin reactions
    1 0 1 k0
    2 1 0 k1
    3 1 1,2 ks
    4 2 0 kd
end reactions
"""


def test_newton_under_scaled_takes_a_root_whose_input_is_within_the_step(tmp_path):
    # Under "scaled" a species is at rest within rtol of its value, whatever
    # its rate is in the model's units. The ladder's root here has M 41 over
    # 1e12, 0.004 of its tolerance, with M' = -0.41: over tol = 1e-9 in size,
    # and 1.9e5 times the rounding of its terms (2.2e-16 of k1 M = 1e10). Asked
    # by tol, every Newton root was turned down and the solve came back from
    # integration. The input is asked as the kept species are under
    # "scaled", by the Newton step.
    ss = _sim(tmp_path, LARGE_INPUT).steady_state(mask=["X()"], method="newton")
    assert ss.converged
    assert ss.method_used == "newton"
    # Each within rtol = 1e-8 of its value, by the criterion; 4e-11 as run.
    assert ss.concentrations[0] == pytest.approx(1e12, rel=REL)
    assert ss.concentrations[1] == pytest.approx(2e12, rel=REL)


_POOL_B0 = (1.7e9, 1.1e9, 2.3e9)


def _ring_beside_pools(pools: int) -> str:
    # `pools` copies of A + B <-> C at 1e9 (kf = 1e-3, kr = 700, B from
    # _POOL_B0), and U, V ringing down around (g, 1) as in RING_DOWN, where g
    # is the mean of C/(K + C) over the pools: U' = -a (U - g) - w (V - 1) and
    # V' = w (U - g) - a (V - 1).
    g = "(" + "+".join(f"C{i}tot/(K+C{i}tot)" for i in range(pools)) + f")/{pools}"
    species, reactions, groups = [], [], []
    for i in range(pools):
        a, b, c = 3 * i + 1, 3 * i + 2, 3 * i + 3
        species += [f"{a} A{i}() 1.0e9", f"{b} B{i}() {_POOL_B0[i]!r}", f"{c} C{i}() 0"]
        reactions += [f"{a},{b} {c} kf", f"{c} {a},{b} kr"]
        groups.append(f"C{i}tot {c}")
    u, v = 3 * pools + 1, 3 * pools + 2
    species += [f"{u} U() 1.5", f"{v} V() 1"]
    reactions += [f"0 {u} fu", f"0 {v} fv"]
    groups += [f"Utot {u}", f"Vtot {v}"]
    blocks = {
        "parameters": ["1 kf 1.0e-3", "2 kr 0.7e3", "3 K 1.0e8", "4 a 0.05", "5 w 1.0"],
        "functions": [f"1 fu() -a*(Utot-{g})-w*(Vtot-1)", f"2 fv() w*(Utot-{g})-a*(Vtot-1)"],
        "species": species,
        "reactions": [f"{n} {line}" for n, line in enumerate(reactions, 1)],
        "groups": [f"{n} {line}" for n, line in enumerate(groups, 1)],
    }
    return "".join(
        f"begin {name}\n" + "".join(f"    {line}\n" for line in lines) + f"end {name}\n"
        for name, lines in blocks.items()
    )


def _ring_beside_pools_root(pools: int) -> float:
    # C* of each pool as in _rounding_inputs_root, and U* = g.
    total = 0.0
    for b0 in _POOL_B0[:pools]:
        b = 1e9 + b0 + 0.7e3 / 1e-3
        c = (b - math.sqrt(b * b - 4.0 * 1e9 * b0)) / 2.0
        total += c / (1e8 + c)
    return total / pools


def test_a_march_is_not_stalled_by_inputs_whose_residual_does_not_fall(tmp_path):
    # The pool is at its steady state within 1e-5 time units, its rates at
    # what the integrator's corrector leaves, 1e-2, and not falling; U and V
    # ring down for 400. Progress read off the larger of the two residuals,
    # the march was "not settling" once the kept residual was under the
    # pool's, and came back unconverged, 2e-7 from the steady state. The
    # kept residual falling is progress, as with no mask. The stop is at
    # ||(U', V')||_2/2 < tol, where the amplitude is under 2e-9.
    ss = _sim(tmp_path, _ring_beside_pools(1)).steady_state(
        mask=["U()", "V()"], method="integration", criterion="residual", max_time=1e4
    )
    assert ss.converged
    assert ss.concentrations[3] == pytest.approx(_ring_beside_pools_root(1), rel=REL)
    assert ss.concentrations[4] == pytest.approx(1.0, rel=REL)


def test_inputs_the_integrator_left_within_tolerance_are_at_rest(tmp_path):
    # Three pools. The rates of a pool at a state the integrator left are its
    # corrector's tolerance times the pool's rate constant: over tol by seven
    # orders, and over the rounding of its terms as well. Asked for either,
    # every Newton root was turned down and the solve came back from
    # integration, unconverged at the kept residual's own floor (2e-7). The
    # Newton step moves each C by under 1e-6, of 1e9: within tolerance, and
    # the root is taken.
    ss = _sim(tmp_path, _ring_beside_pools(3)).steady_state(
        mask=["U()", "V()"], method="newton", criterion="residual", max_time=1e4
    )
    assert ss.converged
    assert ss.method_used == "newton"
    assert ss.concentrations[9] == pytest.approx(_ring_beside_pools_root(3), rel=REL)
    assert ss.concentrations[10] == pytest.approx(1.0, rel=REL)


@pytest.mark.parametrize("method", ["integration", "newton"])
def test_a_march_that_waits_for_slow_inputs_is_not_stalled(tmp_path, method):
    # X is at rest from the start, so the kept residual does not fall while
    # the march waits for U and V, about 3,000 steps. Read off the kept
    # residual alone, the march was "not settling" after 2,000 and came back
    # unconverged, 2.8e-7 from the steady state. The stop is at
    # ||(U', V')||_2/2 < tol, where the amplitude is under 2e-9.
    ss = _sim(tmp_path, RING_DOWN).steady_state(mask=["X()"], method=method, criterion="residual")
    assert ss.converged
    assert np.asarray(ss.concentrations) == pytest.approx([1.0, 1.0, 2.0], rel=REL)


@pytest.mark.skipif(not bngsim.HAS_LIBSBML, reason="SBML loading requires libsbml")
@pytest.mark.parametrize("call", CALLS)
def test_an_input_read_through_an_assignment_rule(tmp_path, call):
    # The Jacobian's pattern has the read of M by X through p, so M is an
    # input. Newton under "residual" returned (0, 0), converged.
    path = tmp_path / "m.xml"
    path.write_text(THROUGH_A_RULE, encoding="utf-8")
    model = bngsim.Model.from_sbml(str(path))
    names = list(model.species_names)
    ss = bngsim.Simulator(model, method="ode").steady_state(
        mask=[name == "X" for name in names], **call
    )
    assert ss.converged
    assert dict(zip(names, ss.concentrations, strict=True)) == pytest.approx(
        {"M": 1.0, "X": 4.0}, rel=REL
    )


def test_with_no_mask_the_solve_is_the_unmasked_one(tmp_path):
    # No species is left out, so none is an input: Newton, from two bursts
    # that agree, at the model's root.
    ss = _sim(tmp_path, READOUT.format(m0=0)).steady_state(method="newton", criterion="residual")
    assert ss.converged
    assert ss.method_used == "newton"
    assert np.asarray(ss.concentrations) == pytest.approx([1.0, 2.0], rel=REL)


def test_newton_is_taken_where_the_inputs_are_at_rest(tmp_path):
    # M starts at its steady state, so the root KINSOL finds with M held is
    # the model's: X = ks M/kd = 2, by Newton.
    ss = _sim(tmp_path, READOUT.format(m0=1)).steady_state(
        mask=["X()"], method="newton", criterion="residual"
    )
    assert ss.converged
    assert ss.method_used == "newton"
    assert ss.concentrations[1] == pytest.approx(2.0, rel=REL)


_B341 = Path(__file__).resolve().parents[2] / "tests/data/BIOMD0000000341.xml"


@pytest.mark.skipif(not bngsim.HAS_LIBSBML, reason="SBML loading requires libsbml")
@pytest.mark.parametrize("criterion", ["residual", "scaled"])
def test_biomd341_with_g_masked_ends_where_its_dynamics_do(criterion):
    # With G held, I = B = 0 is a root of the kept equations for every G, and
    # (249.994, 0, 0) came back converged with dG/dt = 504. The model's steady
    # state from its start (250, 2.8, 37) is (100, 10, 300): B' = 0 gives
    # G = 100 (the root of -d0 + r1 G - r2 G^2 the run goes to), and the other
    # two follow. The reference is the solve with no mask.
    names = list(bngsim.Model.from_sbml(str(_B341)).species_names)
    full = bngsim.Simulator(bngsim.Model.from_sbml(str(_B341)), method="ode").steady_state(
        method="integration", criterion=criterion
    )
    ss = bngsim.Simulator(bngsim.Model.from_sbml(str(_B341)), method="ode").steady_state(
        method="newton", criterion=criterion, mask=[name != "G" for name in names]
    )
    assert full.converged and ss.converged
    # The two solves stop at different steps of a march toward one state, each
    # within tol = 1e-9 in f. The Jacobian's eigenvalues at (100, 10, 300) are
    # -422, -18.7 and -0.0142 (numpy on Model.jacobian), so a state under tol
    # is within 3e-9/0.0142 = 2e-7 of the root, 2e-8 of the smallest value.
    # 1e-5 leaves two orders over that.
    assert np.asarray(ss.concentrations) == pytest.approx(
        np.asarray(full.concentrations), rel=1e-5
    )
    assert dict(zip(names, ss.concentrations, strict=True)) == pytest.approx(
        {"G": 100.0, "I": 10.0, "B": 300.0}, rel=1e-5
    )


@pytest.mark.skipif(not bngsim.HAS_LIBSBML, reason="SBML loading requires libsbml")
@pytest.mark.parametrize("kept", [("G", "B"), ("B",)])
def test_biomd341_with_i_masked_is_not_taken_at_its_start(kept):
    # The start, (250, 2.8, 37), has G' and B' at 0 to rounding and I' = 1.31.
    # The Newton step of the whole system from it moves I by 1.5e-15 and B by
    # 0.04, 1e5 tolerances: it cancels I's rate through B (dI'/dB = 32.7).
    # Measured over the inputs alone, I was within tolerance, and Newton
    # under "residual", which asks B by its residual only, returned the
    # start, converged. The step is measured over the kept species too.
    names = list(bngsim.Model.from_sbml(str(_B341)).species_names)
    ss = bngsim.Simulator(bngsim.Model.from_sbml(str(_B341)), method="ode").steady_state(
        method="newton", criterion="residual", mask=[name in kept for name in names]
    )
    assert ss.converged
    # (100, 10, 300), with the tolerance and its reason as for G masked above.
    assert dict(zip(names, ss.concentrations, strict=True)) == pytest.approx(
        {"G": 100.0, "I": 10.0, "B": 300.0}, rel=1e-5
    )


# L aside, the issue's model with M fast and far over its rest value, read at
# a gain of 1e9: M' = k1 (1e-12 - M) from 1e-9 and X' = ks M - kd X from 1,
# its root for that M. M* = k0/k1 = 1e-12 and X* = ks M*/kd = 1e-3.
INPUT_WITHIN_ATOL_READ_WITH_GAIN = """begin parameters
    1 k0 1.0e-10
    2 k1 100.0
    3 ks 1.0e9
    4 kd 1.0
end parameters
begin species
    1 M() 1.0e-9
    2 X() 1.0
end species
begin reactions
    1 0 1 k0
    2 1 0 k1
    3 1 1,2 ks
    4 2 0 kd
end reactions
"""


def test_an_input_within_its_tolerance_whose_step_moves_a_kept_species(tmp_path):
    # At the start X' is 0 and M' = -1e-7. The Newton step takes M down by
    # 1e-9, a tenth of its tolerance (the default atol of 1e-8), and X down
    # by 0.999: measured over M alone the start passed, and Newton under
    # "residual" returned X = 1 for 1e-3. X is in the measure.
    ss = _sim(tmp_path, INPUT_WITHIN_ATOL_READ_WITH_GAIN).steady_state(
        mask=["X()"], method="newton", criterion="residual"
    )
    assert ss.converged
    # A "residual" stop has |X'| under tol = 1e-9, X within 1e-9 of 1e-3 and
    # as far again for M's own 1e-9 ks/kd: 2e-6 of X*. 1e-4 leaves 50 times
    # that, and the error tested for is 1 for 1e-3.
    assert ss.concentrations[1] == pytest.approx(1e-3, rel=1e-4)


@pytest.mark.parametrize(("short", "taken"), [(5e3, True), (5e4, False)])
def test_under_residual_an_input_is_at_rest_within_one_tolerance_by_the_step(
    tmp_path, short, taken
):
    # LARGE_INPUT started with M `short` of 1e12 and X at 2 M (X' exactly 0).
    # M' = k1 short is 50 or 500, far over tol, so the step is what asks: it
    # moves M by `short` and X by twice that, each against rtol = 1e-8 of
    # its value, 1e4 and 2e4. Half a tolerance out the start is the answer
    # as it stands; five out it is not, and the solve goes on by
    # integration (M within 2.5e-4 of 1e12 as run).
    m = 1e12 - short
    text = LARGE_INPUT.replace("1 M() 0", f"1 M() {m!r}").replace(
        "2 X() 4e9", f"2 X() {2.0 * m!r}"
    )
    assert f"1 M() {m!r}\n" in text and f"2 X() {2.0 * m!r}\n" in text
    ss = _sim(tmp_path, text).steady_state(mask=["X()"], method="newton", criterion="residual")
    assert ss.converged
    assert (ss.concentrations[0] == m) == taken
    assert ss.method_used == ("newton" if taken else "integration")
    assert ss.concentrations[0] == pytest.approx(1e12, rel=REL)
    assert ss.concentrations[1] == pytest.approx(2e12, rel=REL)


# ── The march's stall rule, and states it would be wrong to take ────────────

_DATA = Path(__file__).resolve().parents[2] / "tests/data"


@pytest.mark.parametrize("left_out", [0, 3])
@pytest.mark.parametrize("method", ["integration", "newton"])
def test_a_march_past_a_switch_is_still_called_stalled(left_out, method):
    # ltype_calcium_discontinuous_jacobian has a rate law that switches where
    # the state settles. Its march on the closed-form Jacobian stops making
    # progress there, is called stalled after 2,000 steps, and the solve is
    # run again on difference quotients, which reach the steady state in 603
    # steps. With the progress of a masked input counted at every step, the
    # creep of one masked species kept the march from being called stalled:
    # it went 1,105,643 steps along the switch and came back converged at
    # 0.0027 for 0.0131 in the first species and 188 for 958 in the second.
    # An input's progress counts only once the kept species pass. The
    # reference is the solve with no mask.
    path = str(_DATA / "ltype_calcium_discontinuous_jacobian.net")
    n = len(bngsim.Model.from_net(path).species_names)
    full = bngsim.Simulator(bngsim.Model.from_net(path), method="ode").steady_state(
        method="integration", criterion="residual"
    )
    ss = bngsim.Simulator(bngsim.Model.from_net(path), method="ode").steady_state(
        mask=[i != left_out for i in range(n)], method=method, criterion="residual"
    )
    assert full.converged and ss.converged
    # Both stop at ||f||_2/n < tol on a march to one state, and agree to
    # 1e-9 as run. 1e-6 is the file's tolerance, and the wrong state is 80%
    # off.
    assert np.asarray(ss.concentrations[:2]) == pytest.approx(
        np.asarray(full.concentrations[:2]), rel=REL
    )
    assert ss.n_steps < 10_000


def test_a_network_that_does_not_settle_is_given_up_on_as_with_no_mask():
    # hawse_reduced_boolean does not come to rest. A march is ended once its
    # residual has not fallen for 400 steps five times over: 2,458 steps
    # here, with a mask or without. Its first species, masked, has a rate
    # that passes through 0 again and again, each time a new least: counted
    # as progress at every step, that took the march through 12,182,035
    # steps of the same max_time. The bound is four times the steps as run.
    path = str(_DATA / "hawse_reduced_boolean.net")
    n = len(bngsim.Model.from_net(path).species_names)
    ss = bngsim.Simulator(bngsim.Model.from_net(path), method="ode").steady_state(
        mask=[i != 0 for i in range(n)],
        method="integration",
        criterion="residual",
        max_time=100.0,
    )
    assert not ss.converged
    assert ss.n_steps < 10_000


# I creeps to c = 1e12 at lam = 1e-10 from 1e-10 (relative) above it: its rate, 1e-8, is
# over tol and stays there, so its residual does not fall. X' = ks I/c - kd X
# reads I, X* = ks/kd = 2 from 2e-6 (1e-6 relative) above it, its rate (1e-10) under tol from
# the start. U and V ring on at w and nothing reads them; they set the steps.
STALL_BETWEEN_ASKS = """begin parameters
    1 lam 1.0e-10
    2 ks  1.0e-4
    3 kd  5.0e-5
    4 w   1.0e-3
    5 c   1.0e12
end parameters
begin functions
    1 fi() -lam*(Itot-c)
    2 fx() ks*Itot/c
    3 fu() -w*(Vtot-1)
    4 fv() w*(Utot-1)
end functions
begin species
    1 I() 1.0000000001e12
    2 X() 2.000002
    3 U() 2
    4 V() 1
end species
begin reactions
    1 0 1 fi
    2 0 2 fx
    3 2 0 kd
    4 0 3 fu
    5 0 4 fv
end reactions
begin groups
    1 Itot 1
    2 Utot 3
    3 Vtot 4
end groups
"""


def test_a_march_that_waits_for_inputs_is_asked_where_it_stalls(tmp_path):
    # Issue #2074. X passes from the first step and the inputs are asked at
    # the 1st, 2nd, 4th, ... step at which it passes and I does not: the
    # Newton step moves X by more than its tolerance up to the 1,385th (X
    # 1e-8 relative above X*), and by less from there. I's residual does not
    # fall, so the march is called stalled at the 2,005th, between the asks
    # at the 1,024th and the 2,048th, and came back unconverged at X 2e-9
    # relative above X*. Asked where it stalled, as the default criterion's
    # march is, it is converged there.
    ss = _sim(tmp_path, STALL_BETWEEN_ASKS).steady_state(
        mask=["X()"], method="integration", criterion="residual", max_time=1e12
    )
    assert ss.converged
    assert 1_024 < ss.n_steps < 2_048
    assert ss.concentrations[0] == pytest.approx(1e12, rel=REL)
    assert ss.concentrations[1] == pytest.approx(2.0, rel=REL)


# Three pools as in _ring_beside_pools (kr = 7e4), X' = ks g S/(S + 1) - kd X
# with g the mean of C/(K + C) over the pools, and E + S -> E with E at 0 and
# only decaying: S stays at 3, and the rows of E and S in the Jacobian are
# parallel, so the system's matrix is singular at every state.
SINGULAR_BESIDE_POOLS = """begin parameters
    1 kf 1.0e-3
    2 kr 7.0e4
    3 ks 1.0
    4 kd 0.5
    5 K  1.0e8
    6 one 1.0
end parameters
begin functions
    1 sat() ks*((C0tot/(K+C0tot)+C1tot/(K+C1tot)+C2tot/(K+C2tot))/3)*Stot/(Stot+1)
end functions
begin species
    1 A0() 1.0e9
    2 B0() 1.7e9
    3 C0() 0
    4 A1() 1.0e9
    5 B1() 1.1e9
    6 C1() 0
    7 A2() 1.0e9
    8 B2() 2.3e9
    9 C2() 0
   10 X() 0.5
   11 E() 0
   12 S() 3
end species
begin reactions
    1 1,2 3 kf
    2 3 1,2 kr
    3 4,5 6 kf
    4 6 4,5 kr
    5 7,8 9 kf
    6 9 7,8 kr
    7 11 0 one
    8 11,12 11 one
    9 0 10 sat
   10 10 0 kd
end reactions
begin groups
    1 C0tot 3
    2 C1tot 6
    3 C2tot 9
    4 Stot 12
end groups
"""


@pytest.mark.parametrize("method", ["integration", "newton"])
def test_rounding_inputs_beside_a_singular_matrix_are_at_rest(tmp_path, method):
    # The Newton step through a singular matrix reads +inf, and the pools'
    # rates (7.8e-3) are never under tol: asked by the step alone, the solve
    # was unconverged at the steady state. Where the step cannot be had the
    # rates are asked for rounding, as above 512 unknowns.
    # X* = ks g (3/4)/kd with C* of each pool the smaller root of
    # kf (A0 - C)(B0 - C) = kr C.
    g = 0.0
    for b0 in _POOL_B0:
        b = 1e9 + b0 + 7.0e4 / 1e-3
        c = (b - math.sqrt(b * b - 4.0 * 1e9 * b0)) / 2.0
        g += c / (1e8 + c) / 3.0
    ss = _sim(tmp_path, SINGULAR_BESIDE_POOLS).steady_state(
        mask=["X()"], method=method, criterion="residual", max_time=1e4
    )
    assert ss.converged
    assert ss.concentrations[9] == pytest.approx(g * 0.75 / 0.5, rel=REL)
    assert ss.concentrations[11] == 3.0


# M1 <-> M2 at kf = 1e7 each way, M2 drained at kd = 1e-3 and M1 fed at
# k0 = 1e-3: M2* = k0/kd = 1 and M1* = 1 + k0/kf. X' = ks M2/(K + M2) - kx X
# with K = 1e-6, so X is within its tolerance of rest wherever M2 is near 1.
# On the slow line, M1 - M2 = (k0 - r)/kf, both rates are r = kd d/2 for M2 a
# distance d short of 1.
STIFF_EXCHANGE = """begin parameters
    1 k0 1.0e-3
    2 kf 1.0e7
    3 kd 1.0e-3
    4 ks 1.0
    5 kx 0.5
    6 K  1.0e-6
end parameters
begin functions
    1 sat() ks*M2tot/(K+M2tot)
end functions
begin species
    1 M1() {m1!r}
    2 M2() {m2!r}
    3 X() {x!r}
end species
begin reactions
    1 0 1 k0
    2 1 2 kf
    3 2 1 kf
    4 2 0 kd
    5 0 3 sat
    6 3 0 kx
end reactions
begin groups
    1 M2tot 2
end groups
"""


@pytest.mark.parametrize("criterion", ["residual", "scaled"])
def test_rates_under_the_rounding_of_the_terms_are_not_at_rest_where_the_step_is_had(
    tmp_path, criterion
):
    # The start is on the slow line with M2 2e-4 short of 1, and X at rest
    # for that M2. Both inputs' rates are 1e-7 there: over tol, and under 100
    # times the rounding of the terms (4.4e-7 for terms of 2e7), while the
    # Newton step puts the root 1e4 tolerances away. Rounding is asked only
    # where the step cannot be had; asked wherever the step did not pass, the
    # start was taken as the root.
    m2 = 1.0 - 2e-4
    m1 = m2 + (1e-3 - 1e-3 * 2e-4 / 2.0) / 1e7
    x = m2 / (1e-6 + m2) / 0.5
    ss = _sim(tmp_path, STIFF_EXCHANGE.format(m1=m1, m2=m2, x=x)).steady_state(
        mask=["X()"], method="newton", criterion=criterion, max_time=1e5
    )
    assert ss.converged
    assert ss.method_used == "integration"
    assert ss.concentrations[2] == pytest.approx(2.0 / (1.0 + 1e-6), rel=REL)
    if criterion == "residual":
        # A stop waits for the inputs. In doubles the root is
        # M2 = kf (M1 - M2)/kd, and M1 - M2 is resolved to 2.2e-16 near 1:
        # 2.2e-6 in M2. The march stops where ||f||_2/2 < tol,
        # kd d sqrt(2)/4 < 1e-9, d under 2.8e-6. 1e-5 is over three times
        # either and a twentieth of the start's 2e-4; 2.1e-6 as run.
        assert ss.concentrations[1] == pytest.approx(1.0, rel=1e-5)
    # Under "scaled" the start, turned down as a Newton root, goes to the
    # march method="integration" runs, where the run test vouches for X and
    # M2 is not asked: it is reported where it stood.


# A + B <-> C at 1e15 that takes 7,000 time units to settle (kf (A + B) is
# 2.7e-3), beside X' = ks C/(K + C) - kd X with K = 1e3: X is at ks/kd = 2 to
# 1e-9 from t = 1 on, where C has passed 1e12. The flux is 1e12, so the
# pool's rates are multiples of 1.2e-4 and never under tol.
SLOW_POOL = """begin parameters
    1 kf 1.0e-18
    2 kr 1.0e-3
    3 ks 1.0
    4 kd 0.5
    5 K  1.0e3
end parameters
begin functions
    1 sat() ks*Ctot/(K+Ctot)
end functions
begin species
    1 A() 1.0e15
    2 B() 1.7e15
    3 C() 0
    4 X() 0
end species
begin reactions
    1 1,2 3 kf
    2 3 1,2 kr
    3 0 4 sat
    4 4 0 kd
end reactions
begin groups
    1 Ctot 3
end groups
"""


@pytest.mark.parametrize("method", ["integration", "newton"])
def test_a_march_goes_on_asking_inputs_that_are_not_yet_at_rest(tmp_path, method):
    # X passes from the first time unit and the pool is 7,000 from rest: the
    # inputs are asked at the first step the kept species pass, are not
    # within tolerance, and are asked again as the march goes on, until the
    # Newton step moves C by under 1e-8 of itself. Main stopped where X
    # passed, with C at 9.8e13 for 5.4e14 (integration), or took the start
    # (Newton). C* is the smaller root of kf (A0 - C)(B0 - C) = kr C.
    b = 1e15 + 1.7e15 + 1e-3 / 1e-18
    c_root = (b - math.sqrt(b * b - 4.0 * 1e15 * 1.7e15)) / 2.0
    ss = _sim(tmp_path, SLOW_POOL).steady_state(
        mask=["X()"], method=method, criterion="residual", max_time=1e5
    )
    assert ss.converged
    assert ss.concentrations[2] == pytest.approx(c_root, rel=REL)
    assert ss.concentrations[3] == pytest.approx(2.0 * c_root / (1e3 + c_root), rel=REL)


def test_an_input_far_from_rest_where_the_kept_species_pass_is_not_at_rest(tmp_path):
    # FAST_READOUT by integration: X follows M at a millionth of its rate, so
    # the kept residual is under tol from M 1e-3 short of 1 on, 5e4
    # tolerances from rest. The march stops where M is within one (2e-8):
    # 5e-10 short as run. Main stopped where X passed, M 9.6e-4 short.
    ss = _sim(tmp_path, FAST_READOUT.format(m0=0)).steady_state(
        mask=["X()"], method="integration", criterion="residual"
    )
    assert ss.converged
    assert ss.concentrations[0] == pytest.approx(1.0, rel=REL)
    assert ss.concentrations[1] == pytest.approx(1e-6, rel=REL)


def _fillers_at_rest(text: str) -> str:
    return "\n".join(
        line.replace("() 0", "() 1") if line.split()[1:2] and line.split()[1][0] == "Z" else line
        for line in text.split("\n")
    )


@pytest.mark.parametrize("method", ["integration", "newton"])
def test_above_512_unknowns_scaled_takes_the_dynamics_on_while_an_input_moves(tmp_path, method):
    # The issue's model with M slow (k0 = k1 = 1e-3) beside 520 species at
    # rest. "scaled" takes no Newton step there, and the state the solve
    # stops at, two steps from the start, is polished with M held: X moves
    # by less than a tolerance to its root for M = 1e-9, and the run test
    # refused that state, unconverged at X = 2e-9 (main by integration; by
    # Newton it took the start's root, which the polish would have moved
    # further, and went on). With an input not at rest the dynamics are
    # taken on before the polish.
    text = READOUT.format(m0=0).replace("1 k0 1.0", "1 k0 1e-3").replace("2 k1 1.0", "2 k1 1e-3")
    path = tmp_path / "wide.net"
    path.write_text(_fillers_at_rest(_beside_fillers(text, 520)), encoding="utf-8")
    model = bngsim.Model.from_net(str(path))
    names = list(model.species_names)
    ss = bngsim.Simulator(model, method="ode").steady_state(
        mask=[name != "M()" for name in names], method=method
    )
    assert ss.converged
    assert ss.concentrations[0] == pytest.approx(1.0, rel=REL)
    assert ss.concentrations[1] == pytest.approx(2.0, rel=REL)


# S' = -S from 1 and R' = S - R from 0, a pulse R = t exp(-t); U, V an undamped
# ring around (1, 1) at w = 10, which never comes to rest and holds the
# integrator to some 70 steps a time unit; X' = ka R U/(1 + U) - kd X from 0.
# X' is exactly 0 at the start, X rises behind the pulse and returns to 0,
# its rate falling with exp(-t) for as long as a double holds it (t = 745).
PULSE_BESIDE_A_RING = """begin parameters
    1 ka 1.0
    2 kd 1.0
    3 w  10.0
    4 kq 1.0
end parameters
begin functions
    1 fx() ka*Rtot*Utot/(1+Utot)
    2 fu() -w*(Vtot-1)
    3 fv() w*(Utot-1)
end functions
begin species
    1 S() 1
    2 R() 0
    3 U() 1.5
    4 V() 1
    5 X() 0
end species
begin reactions
    1 1 0 kq
    2 1 1,2 kq
    3 2 0 kq
    4 0 3 fu
    5 0 4 fv
    6 0 5 fx
    7 5 0 kd
end reactions
begin groups
    1 Rtot 2
    2 Utot 3
    3 Vtot 4
end groups
"""


@pytest.mark.parametrize("method", ["integration", "newton"])
def test_a_kept_species_at_rest_beside_inputs_that_never_are_is_given_up_on(tmp_path, method):
    # Under "residual" a stop waits for the ring, which never rests: there
    # is no steady state to return. Once X' is under tol the march's
    # progress is its inputs' alone, whose residual does not fall, and the
    # march is called stalled 2,000 steps on: 4,832 steps as run. With the
    # kept residual's own fall under tol counted, the march went on for as
    # long as that rate was a number: 48,967 steps. 15,000 is three times
    # the one and a third of the other.
    ss = _sim(tmp_path, PULSE_BESIDE_A_RING).steady_state(
        mask=["X()"], method=method, criterion="residual", max_time=1e3
    )
    assert not ss.converged
    assert ss.n_steps < 15_000
    # X is back at 0 behind the pulse: 1.4e-14 as run, exp(-t) at the stop.
    assert abs(ss.concentrations[4]) < 1e-9


def test_a_start_turned_down_for_its_inputs_is_handed_to_the_march(tmp_path):
    # By Newton under the default criterion. The start is a root of the kept
    # equation (X' = 0 exactly) and is turned down for its inputs. With no
    # residual at the start the ladder's burst had a target of 0, and ran
    # for as long as X' went on falling: 48,968 steps. It goes to the march
    # method="integration" runs, which ends in 1 step here (the verdict is
    # the run test's there, and is not asserted). The bound is the one above.
    ss = _sim(tmp_path, PULSE_BESIDE_A_RING).steady_state(
        mask=["X()"], method="newton", max_time=1e3
    )
    by_integration = _sim(tmp_path, PULSE_BESIDE_A_RING).steady_state(
        mask=["X()"], method="integration", max_time=1e3
    )
    assert ss.method_used == "integration"
    assert ss.n_steps < 15_000
    assert ss.converged == by_integration.converged
    assert list(ss.concentrations) == list(by_integration.concentrations)


def test_a_start_the_ladder_takes_up_keeps_its_bursts():
    # ltype_calcium_discontinuous_jacobian with only its 7th species kept,
    # by Newton under the default criterion. That species' rate is exactly
    # 0 at the start too, but the start is no root the Newton step vouches
    # for, and is not turned down for its inputs: the ladder's burst runs as
    # it did, 596 steps, where the march method="integration" runs takes
    # 5,706 to the same state. 2,000 is over three times the one and under
    # a third of the other. The reference is the solve with no mask.
    path = str(_DATA / "ltype_calcium_discontinuous_jacobian.net")
    n = len(bngsim.Model.from_net(path).species_names)
    full = bngsim.Simulator(bngsim.Model.from_net(path), method="ode").steady_state(
        method="integration"
    )
    ss = bngsim.Simulator(bngsim.Model.from_net(path), method="ode").steady_state(
        mask=[i == 6 for i in range(n)], method="newton"
    )
    assert full.converged and ss.converged
    # Each within rtol = 1e-8 of the steady value by the criterion: 3e-11
    # apart as run.
    assert ss.concentrations[6] == pytest.approx(full.concentrations[6], rel=REL)
    assert ss.n_steps < 2_000


@pytest.mark.skipif(not bngsim.HAS_LIBSBML, reason="SBML loading requires libsbml")
def test_a_start_at_rest_to_rounding_turned_down_for_its_inputs_is_handed_to_the_march():
    # MODEL1712050008 with only S4_c kept, by Newton under the default
    # criterion. The start is a root of the kept equation, turned down for
    # its inputs, with a kept residual of 8.9e-16, not 0: the ladder's burst
    # then had a tenth of that for a target, and came back unconverged after
    # 2,735 steps. Where the criterion is the step's, such a start goes to
    # the march method="integration" runs whatever its kept residual: 1 step
    # as run. 100 steps is far from both. The reference is the solve with no
    # mask. Both are on the interpreter and the dense LU, the route this was
    # written on: on the compiled right-hand side (cc or MIR, with either linear
    # solver) the reference march on this model stops unconverged at a residual
    # of 2e-12, and so it does on the interpreter on KLU on arm64 macOS, which
    # this model's LU fill of 0.248 takes by default since #2167. Either way it
    # would not be a reference.
    path = str(_DATA / "MODEL1712050008.xml")
    names = list(bngsim.Model.from_sbml(path).species_names)
    k = names.index("S4_c")
    kw = {"codegen": False, "force_dense_linear_solver": True}
    full = bngsim.Simulator(bngsim.Model.from_sbml(path), method="ode", **kw).steady_state(
        method="integration"
    )
    ss = bngsim.Simulator(bngsim.Model.from_sbml(path), method="ode", **kw).steady_state(
        mask=[name == "S4_c" for name in names], method="newton"
    )
    assert full.converged and ss.converged
    assert ss.method_used == "integration"
    assert ss.n_steps < 100
    # Each within rtol = 1e-8 of the steady value by the criterion.
    assert ss.concentrations[k] == pytest.approx(full.concentrations[k], rel=REL)


# The issue's model with M slow (k1 = 1e-3) beside P, Q and R at rest at 1,
# all four read by X: X' = ks M P Q R - kd X. At the start M' = k0 and every
# other rate is 0.
ONE_OF_FOUR_INPUTS_MOVING = """begin parameters
    1 k0 {k0!r}
    2 k1 1.0e-3
    3 ks 1.0
    4 kd 0.5
end parameters
begin species
    1 M() 0
    2 P() 1
    3 Q() 1
    4 R() 1
    5 X() 0
end species
begin reactions
    1 0 1 k0
    2 1 0 k1
    3 0 2 ks
    4 2 0 ks
    5 0 3 ks
    6 3 0 ks
    7 0 4 ks
    8 4 0 ks
    9 1,2,3,4 1,2,3,4,5 ks
   10 5 0 kd
end reactions
"""


@pytest.mark.parametrize(("k0", "taken"), [(3e-9, True), (5e-9, False)])
def test_under_residual_the_inputs_norm_is_over_the_count_of_inputs(tmp_path, k0, taken):
    # "residual" holds the inputs to its own test, ||f||_2/n < tol over the
    # four inputs, as it holds the kept species to it over the kept: with
    # one moving at k0, k0/4 < 1e-9. At 3e-9 the start passes and is the
    # answer, as it is with no mask (that criterion's dependence on units);
    # at 5e-9 it does not, and the march goes on until k0 - k1 M < 4e-9,
    # M over 1e-6 of its 5e-6 (4.6e-6 as run).
    ss = _sim(tmp_path, ONE_OF_FOUR_INPUTS_MOVING.format(k0=k0)).steady_state(
        mask=["X()"], method="newton", criterion="residual", max_time=1e6
    )
    assert ss.converged
    assert (ss.concentrations[0] == 0.0) == taken
    if not taken:
        assert ss.concentrations[0] > 1e-6


def test_under_residual_a_held_input_under_tol_is_at_rest_as_with_no_mask(tmp_path):
    # The saturating counter in units of 1e-12: T' = 1e-12 is under tol, and
    # "residual" takes the start with no mask (X = 0 for 2e-12, that
    # criterion's dependence on units). With T masked the same state comes
    # back with the same verdict; a rate of 0 is asked of a held input under
    # "scaled", whose measure is the step that holds it. The reference is
    # the solve with no mask.
    text = _counter_saturating_in_units(1e-12)
    unmasked = _sim(tmp_path, text).steady_state(method="newton", criterion="residual")
    masked = _sim(tmp_path, text).steady_state(mask=["X()"], method="newton", criterion="residual")
    assert masked.converged == unmasked.converged
    assert masked.method_used == unmasked.method_used == "newton"
    assert list(masked.concentrations) == list(unmasked.concentrations) == [0.0, 0.0]


def test_above_512_unknowns_scaled_takes_a_root_whose_input_is_under_tol(tmp_path):
    # The issue's model beside 520 species at rest, started with M 5e-10
    # short of 1 and X at 2 M (X' exactly 0). With 522 unknowns "scaled"
    # takes no Newton step and stops by the residual test, to which an input
    # under tol is at rest: M' = 5e-10. It is over the rounding of its terms
    # (2.2e-14), so asked for rounding alone the root was turned down and
    # the solve came back from integration. M* = 1 and X* = 2.
    m = 1.0 - 5e-10
    text = READOUT.format(m0=m).replace("2 X() 0", f"2 X() {2.0 * m!r}")
    assert f"1 M() {m!r}\n" in text and f"2 X() {2.0 * m!r}\n" in text
    path = tmp_path / "wide.net"
    path.write_text(_fillers_at_rest(_beside_fillers(text, 520)), encoding="utf-8")
    model = bngsim.Model.from_net(str(path))
    names = list(model.species_names)
    ss = bngsim.Simulator(model, method="ode").steady_state(
        mask=[name != "M()" for name in names], method="newton"
    )
    assert ss.converged
    assert ss.method_used == "newton"
    assert ss.concentrations[0] == pytest.approx(1.0, rel=REL)
    assert ss.concentrations[1] == pytest.approx(2.0, rel=REL)


@pytest.mark.parametrize(("short", "taken"), [(5e-3, True), (0.05, False), (100.0, False)])
def test_above_512_unknowns_an_input_within_100_roundings_of_its_terms_is_at_rest(
    tmp_path, short, taken
):
    # LARGE_INPUT beside 520 species at rest, started with M `short` of 1e12
    # and X at 2 M, where X' = M - 0.5 (2 M) is exactly 0. With 523 unknowns
    # no Newton step is taken. M' = k0 - k1 M has terms of k1 M = 1e10, whose
    # rounding is 2.2e-6, so M is at rest where |M'| <= 2.2e-4: within 0.022
    # of 1e12. 5e-3 short, M' = 5e-5 is over tol and within that: the start
    # is the answer as it stands. 0.05 short, M' = 5e-4 is over it (230
    # roundings), and so is M' = 1 at 100 short: the solve goes on to a state
    # within the 0.022 (1.2e-4 and 6.1e-4 as run; 0.025 leaves a tenth).
    m = 1e12 - short
    text = LARGE_INPUT.replace("1 M() 0", f"1 M() {m!r}").replace(
        "2 X() 4e9", f"2 X() {2.0 * m!r}"
    )
    assert "M() 0" not in text and "4e9" not in text
    path = tmp_path / "wide.net"
    path.write_text(_fillers_at_rest(_beside_fillers(text, 520)), encoding="utf-8")
    model = bngsim.Model.from_net(str(path))
    names = list(model.species_names)
    ss = bngsim.Simulator(model, method="ode").steady_state(
        mask=[name != "M()" for name in names], method="newton", criterion="residual"
    )
    assert ss.converged
    assert (ss.concentrations[0] == m) == taken
    assert ss.concentrations[0] == pytest.approx(1e12, abs=0.025)
    assert ss.concentrations[1] == pytest.approx(2e12, abs=0.05)


@pytest.mark.parametrize(("short", "taken"), [(5e-3, True), (0.05, False)])
def test_above_512_unknowns_the_rounding_of_a_rate_on_a_differenced_jacobian(
    tmp_path, short, taken
):
    # The two nearer cases of the test above with jacobian="fd": the terms a
    # rate is held against are then summed from difference quotients, taken
    # for the columns the inputs' rows read, where the closed form gives
    # the terms through its sparse values. The same bar, 2.2e-4, and the same
    # verdicts: 5e-3 short is the answer as it stands, 0.05 short is not.
    m = 1e12 - short
    text = LARGE_INPUT.replace("1 M() 0", f"1 M() {m!r}").replace(
        "2 X() 4e9", f"2 X() {2.0 * m!r}"
    )
    assert "M() 0" not in text and "4e9" not in text
    path = tmp_path / "wide.net"
    path.write_text(_fillers_at_rest(_beside_fillers(text, 520)), encoding="utf-8")
    model = bngsim.Model.from_net(str(path))
    names = list(model.species_names)
    ss = bngsim.Simulator(model, method="ode", jacobian="fd").steady_state(
        mask=[name != "M()" for name in names], method="newton", criterion="residual"
    )
    assert ss.converged
    assert (ss.concentrations[0] == m) == taken
    assert ss.concentrations[0] == pytest.approx(1e12, abs=0.025)


# M at its rest value, 1e12 (M' = k0 - k1 M is 0 there); N' = ka M - kb N,
# to N* = M; X' = ks N - kd X, to 2 N. N's row reads two columns, and its
# terms are ka M + kb N = 2e10.
INPUT_READING_AN_INPUT = """begin parameters
    1 k0 1.0e10
    2 k1 1.0e-2
    3 ka 1.0e-2
    4 kb 1.0e-2
    5 ks 1.0
    6 kd 0.5
end parameters
begin species
    1 M() 1.0e12
    2 N() {n!r}
    3 X() {x!r}
end species
begin reactions
    1 0 1 k0
    2 1 0 k1
    3 1 1,2 ka
    4 2 0 kb
    5 2 2,3 ks
    6 3 0 kd
end reactions
"""


@pytest.mark.parametrize("jacobian", ["auto", "fd"])
@pytest.mark.parametrize(("short", "taken"), [(0.033, True), (0.06, False)])
def test_above_512_unknowns_the_rounding_of_a_rate_is_of_every_term_its_row_reads(
    tmp_path, jacobian, short, taken
):
    # Beside 520 species at rest, started with N `short` of 1e12 and X at
    # 2 N (X' exactly 0); M and N are left out. N' = kb short. The rounding
    # of N's terms, 2e10, is 4.4e-6, so N is at rest where |N'| <= 4.4e-4:
    # 3.3e-4 at 0.033 short, where the start is the answer as it stands, and
    # 6e-4 at 0.06, where it is not. Summed over one of the two columns the
    # row reads, the terms are 1e10 and the bar 2.2e-4, under both rates. On
    # differences each column is taken from the state itself: a quotient
    # for N's column that still carried M's step read ka - kb = 0 there.
    n = 1e12 - short
    path = tmp_path / "wide.net"
    text = INPUT_READING_AN_INPUT.format(n=n, x=2.0 * n)
    path.write_text(_fillers_at_rest(_beside_fillers(text, 520)), encoding="utf-8")
    model = bngsim.Model.from_net(str(path))
    names = list(model.species_names)
    ss = bngsim.Simulator(model, method="ode", jacobian=jacobian).steady_state(
        mask=[name not in ("M()", "N()") for name in names],
        method="newton",
        criterion="residual",
    )
    assert ss.converged
    assert (ss.concentrations[1] == n) == taken
    # Within the 0.044 the bar allows (4.4e-4 over kb), with a tenth over.
    assert ss.concentrations[1] == pytest.approx(1e12, abs=0.05)
    assert ss.concentrations[2] == pytest.approx(2e12, abs=0.1)


def _b341_in_units(scale: float) -> str:
    # G, I and B written as scale times themselves, which is the same model:
    # R0 -> scale R0, si -> si/scale, alpha -> scale^2 alpha, r1 -> r1/scale,
    # r2 -> r2/scale^2, and the start (250, 2.8, 37) -> scale (250, 2.8, 37).
    text = _B341.read_text(encoding="utf-8")

    def put(text: str, pattern: str, value: float) -> str:
        found = re.compile(pattern)
        assert len(found.findall(text)) == 1, pattern
        return found.sub(lambda m: m.group(1) + repr(value) + m.group(2), text)

    for pid, value in (
        ("R0", 864.0 * scale),
        ("si", 0.72 / scale),
        ("alpha", 20000.0 * scale * scale),
        ("r1", 0.00084 / scale),
        ("r2", 2.4e-6 / scale / scale),
    ):
        text = put(text, rf'(<parameter id="{pid}"[^>]*value=")[^"]*(")', value)
    for sid, value in (("G", 250.0), ("I", 2.8), ("B", 37.0)):
        text = put(
            text, rf'(<species [^>]*id="{sid}" initialConcentration=")[^"]*(")', value * scale
        )
    return text


@pytest.mark.skipif(not bngsim.HAS_LIBSBML, reason="SBML loading requires libsbml")
@pytest.mark.parametrize("scale", [1.0, 1e-12])
def test_biomd341_with_g_masked_in_small_units(tmp_path, scale):
    # tol is a number in the model's units. In units 1e-12 times smaller, the
    # root of the kept equations I = B = 0 has dG/dt = 5.04e-10, under tol:
    # asked whether G was at rest by tol, Newton under "scaled" returned
    # (249.994, 0, 0) scale, converged and 'stable'. The Newton step from
    # there takes G 350 scale, in any units. The steady state is that of the
    # test above, in the units: (100, 10, 300) scale.
    path = tmp_path / "b341.xml"
    path.write_text(_b341_in_units(scale), encoding="utf-8")
    names = list(bngsim.Model.from_sbml(str(path)).species_names)
    ss = bngsim.Simulator(bngsim.Model.from_sbml(str(path)), method="ode").steady_state(
        method="newton", mask=[name != "G" for name in names]
    )
    assert ss.converged
    # rel 1e-5 as above: "scaled" holds the state to rtol of each value.
    assert dict(zip(names, ss.concentrations, strict=True)) == pytest.approx(
        {"G": 100.0 * scale, "I": 10.0 * scale, "B": 300.0 * scale}, rel=1e-5
    )
