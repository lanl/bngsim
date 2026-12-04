"""What a draw record cannot give ``_cases/_flips.py`` (issue #2002): its
prose, the texts of its failure kinds, and the entries no record of its draw
sets reproduces. ``_flipgen.py`` writes ``_flips.py`` from these and the
records (``discontinuity_draws.py flips``); edit this, not ``_flips.py``.

* ``SECTIONS``: the table's parts, each with its cases, the draw set its
  counts are over, the comment written before it and its kinds' texts.
* ``CARRIED``: what a review's own draws found, which the sets do not hold
  (each kept one outcome on all of this set's runs), and the carriers, left out
  so their group's convergence row holds. The generator checks each against
  the record.
* ``NEAR_TEXT``: near misses the records measure, whose reasons were written by
  hand when they were found.
* ``KIND_OVERRIDES``: a flip whose kind no rule in ``_flipgen.KIND_RULES``
  tells from its runs' signatures: the kind it was given when its runs were
  read, and what they showed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

DOC = """The coin flips of the discontinuity suite: points whose outcome changes
as the step sequence moves by an ulp or so, left out of the sweep and the slice
with their counts (issues #1914, #1915 and #2037, phase 0 of #1781). #1914's
family cases come first, #1915's below them with their own count of runs, then
#1912's and #1913's cases on #1915's runs, then #2046's parts 1, 2 and 3, on
#1915's runs too (part 3's section also holds the compiled code's twins of
every earlier state-switch case's plain points, the near ties' rows, and
``ode``'s plain points of every earlier case that sweeps columns, on the
interpreter), and #2071's band cases last, on #1915's runs, their own twins
and plain points included.

Every point of the 14 family cases was run 545 times (#2037): at the committed
atol, and at ``atol_ratio*(1 + d)`` for values of d up to 2.5e-11 in size. The
first 263 are #1914's own (24 spread over |d| <= 1e-12, 23 from 1e-12 to
2.3e-11, 192 at +-(m*0.2603e-12 + 0.0137e-12) for m = 1..96, and the review's
23); the other 282 are the runs of #1915's 480 (below) at an atol those do not run. Each
such change moves the step sequence and nothing else. A point here changed outcome
over those runs, or passed all of them but on one rose to within 2 times its
allowance from a median at most two thirds of that: an excursion of #1997 or
#1999 that another step sequence may carry past it. Every other point kept its
outcome on every run, every mark failing and every other point passing. Most
are #1799's short row, which shows on some step sequences only; the count is how
many of the 545 passed.

The list is what those runs found, not a bound: a point outside it can still
change outcome on another step sequence, at about 1 run in 250 or rarer for the
kinds here. A single new row of these kinds in the nightly's diff, after a
change that moves the step sequence, is that and not a regression.

This table is written by ``discontinuity_draws.py flips`` from draw records of
these runs (``runs1914_1915`` and ``runs1915``, #2002): edit ``_flips_input.py`` and
regenerate it, rather than editing it here.
"""

#: The runs each count is over, by the name the table gives it.
RUNS = {"RUNS": 545, "RUNS_1915": 480}
RUNS_DOC = {
    "RUNS": "How many runs each #1914 point was read over.",
    "RUNS_1915": "How many runs each #1915 point, and each of #1912's and #1913's, was read over.",
}


@dataclass(frozen=True)
class Section:
    """One part of the table: its cases, the draw set and run count its
    counts are over, its dict, whether #1915's 1.5x band applies, the comment
    before it, and the texts of its kinds."""

    name: str
    set: str
    runs_name: str
    flips_name: str
    cases: tuple[str, ...]
    band: bool
    comment: str
    why: dict = field(default_factory=dict)
    flips_doc: str = ""
    #: Keys of other sections' cases this section measures, on its own set:
    #: #2046 part 3's compiled twins, near ties and interpreter's plain points,
    #: run on #1915's set whatever their case's section's set.
    claims: Callable[[str], bool] | None = None


def _part3(key: str) -> bool:
    """#2046 part 3's points of earlier parts' cases, measured on #1915's runs:
    each state-switch case's plain points twinned on the compiled code
    (``Axes.plain_engines``); the near ties' rows of part 2's tie cases; and
    ``ode``'s plain points of every case that sweeps columns, which ran on the
    code the columns compiled until each run type had a model of its own, and
    run on the interpreter since."""
    from _case import num

    from _cases import BY_NAME
    from _cases.gap2 import NEAR

    row, method = key.split("|", 1)
    case = BY_NAME.get(row.split("[", 1)[0])
    if case is not None and _after_part3(case.name):
        return False
    if case is not None and any(method.endswith(f",engine={e}") for e in case.axes.plain_engines):
        return True
    if (
        case is not None
        and ",engine=" not in method
        and ",sens=none" in method
        and any(case.axes.sens)
    ):
        return True
    return any(f"[{off}={num(d)}]" in row for off in ("dtau", "dthr") for d in (NEAR, -NEAR))


def _after_part3(name: str) -> bool:
    """Whether ``name`` is a case of a section after #2046 part 3's (#2071's
    on), whose own section measures its twins and plain points."""
    names = [sec.name for sec in SECTIONS]
    return any(name in sec.cases for sec in SECTIONS[names.index("2046-3") + 1 :])


SECTIONS = (
    Section(
        name="1914",
        set="runs1914_1915",
        runs_name="RUNS",
        flips_name="FLIPS",
        cases=(
            "pulse_time",
            "pulse_clock",
            "gauss_time",
            "gauss_clock",
            "step_time",
            "step_clock",
            "step_state",
            "sawtooth_time",
            "sawtooth_clock",
            "sawtooth_coupled",
            "triangle_time",
            "triangle_clock",
            "min_state",
            "abs_state",
        ),
        band=False,
        comment="",
        why={
            "short": "on the runs that failed, its row on a stop came back short of its time (#1799)",
            "plain1996": "on the runs that failed, it failed as #1996 does",
            "sens_cverr": "on the run that failed, CVODE gave out with CV_ERR_FAILURE just past the step",
            "abs": "on the runs that failed, the kd column at the corner came back off, by up to about 2e-7 of itself (#1999)",
            "moved": "on the runs that failed, #1998's moved state sat on or beside a crossing",
            "lost": "on the runs that failed, the w column's jump at the trailing edge was lost, -1010.9 for 0 from there to t = 30 (#2000, which may be #1984's kind)",
            "short_past": "on the runs that failed, its row on the step came back short of its time (#1799), holding the column past the step: dX/dk_clock = -9.23 for 0",
            "roundoff1837": "on the run that failed, CVODE took steps too small to move its clock at the pulse's leading edge, t = 24.9985, where the doubles are 3.55e-15 apart (t + h == t; bngsim warns of it with RoundoffStepWarning, #1837), and the c column came back off from there: dX/dc = 2595.990 for 2596.003 at t = 25, and -0.0102 for 0 past the pulse",
            "carrier_located": "passed all 545 runs, but on one (d = -7.09e-12) Y at the crossing came back 1.05e-7 short of its threshold of 7, 129 times its tolerance against a median of 3.9 (a crossing on the state located off in time, #2005's kind), enough that its group's convergence row failed: left out so the row holds",
            "carrier_low": "passed all 545 runs, but on one (d = -3.26e-13) its dX/dk2 came back at 9.8 times its tolerance against a median of 37, low enough that the rtol 1e-10 point's usual 102 counts as a rise of more than 10 times and its group's convergence row failed: left out so the row holds",
        },
        flips_doc="key: (runs passed, a kind of ``WHY`` or the reason itself).",
    ),
    Section(
        name="1915-1",
        set="runs1915",
        runs_name="RUNS_1915",
        flips_name="FLIPS_1915",
        cases=(
            "coincident_sum",
            "coincident_and",
            "coincident_state",
            "switch_event",
            "event_state_reset",
            "event_cross_switch",
            "event_clock_reset",
        ),
        band=False,
        comment="# ── #1915: coincident surfaces and events ───────────────────────────────────\n#\n# Every point of #1915's seven cases, exclusions included, was run 480 times: at\n# the committed atol and at ``atol_ratio*(1 + d)`` for 239 values of d on a grid\n# up to 2.5e-11 in size (24 spread over |d| <= 1e-12, 192 at\n# +-(m*0.2603e-12 + 0.0137e-12) for m = 1..96, and 23 from 1e-12 to 2.5e-11\n# alternating in sign), and for 240 drawn at random (seed 4242): half uniform in\n# +-2.5e-11, half log-uniform in size from 1e-14 to 2.5e-11. The rule is #1914's,\n# and so is the caveat: the list is what those runs found, not a bound. The\n# random set found 13 points the grid had not; a review's 100 further draws\n# found 5 more, and its next 440 found 5 more, each failing or coming close once\n# there (counted below as passing all 480 of these runs). Across a whole sweep\n# of these cases, between 1 run in 25 and 1 in 440 shows one such point.",
        why={
            "residue": "on the runs that failed, a column past the clock pulse came back off where it is 0 by more than the allowance (#1997's residue, which these rows carry at rtol 1e-12 on every run)",
            "located": "on the runs that failed, a crossing on the state was located off in time, about 1e-8 at rtol 1e-12 and up to 1.7e-7 in a sensitivity run at rtol 1e-10, and the species near it, or their columns, came back off by more than the allowance (#2005)",
            "review_located": "passed all 480 runs here, but failed on one of the review's: a crossing on the state located off in time, and the species near it off by more than the allowance (#2005)",
            "review_short": "passed all 480 runs here, but failed on one of the review's: its row on the crossing came back short of its time (#1799)",
            "short_edge": "on the runs that failed, its row on one of the pulse's edges came back short of its time (#1799), holding the columns past the edge: dX/dkc = -18.75 or dX/dc = 1.25 for 0 at the leading edge, t = 25, or dX/dw = 0 for 0.758 at the trailing edge, t = 27",
            "near816": "passed all 480 runs here, but on one of the review's at 816 times its tolerance, 0.82 of the allowance, against a median of 52",
            "near801": "passed all 480 runs here, but on one of the review's at 801 times its tolerance, 0.80 of the allowance, against a median of 23",
        },
        flips_doc="",
    ),
    Section(
        name="1915-2",
        set="runs1915",
        runs_name="RUNS_1915",
        flips_name="FLIPS_1915",
        cases=(
            "coupling_window",
            "coupling_triangle",
            "coupling_sawtooth",
            "coupling_gauss",
            "coupling_step",
            "residual_diff",
            "residual_product",
            "residual_sum",
            "residual_feedback",
        ),
        band=True,
        comment="# ── #1915, part 2: the clock couplings and multi-species residuals ──────────\n#\n# Each point of the nine cases was run 480 times, as part 1's: at the committed\n# atol, at 239 values of d on #1914's grid and at 240 drawn at random. Most of\n# these flips are #1799's short row on the pulses' trailing edges and #1779's\n# weakly coupled runs, which stall on some step sequences and not others. Two\n# more kinds are left out with them: a point that failed every run, but as a\n# stall on some and a time-out on others, which no one strict mark can hold;\n# and a point whose runs came within 1.5 times of the allowance from either\n# side, passing or failing, as #1998's moved state carries the triangle's rows\n# across k with the share. Such a point would keep its outcome here and could\n# change it on another platform's last digits.",
        why={
            "weak": "on the runs that failed, the weakly coupled crossing stalled, ran out of time or came back with wrong columns (#1779)",
            "weak_type": "failed every run at a weak share (#1779), but in two ways, as two of a stall, a time-out and its row on a stop come back short (#1799): no one strict mark holds it",
            "k_clock": "on the runs that failed, #1985's k_clock column at rtol 1e-12 came back past the allowance",
            "review_pass_weak": "failed all 480 runs here as #1779's weak coupling (a stall, or wrong columns), but passed on one of the review's",
            "review_group_weak": "failed all 480 runs here as #1779's weakly coupled stall, but the triangle's stalls at a share of -0.03 passed on 3 of the review's draws across their grids and tolerances (at rtol 1e-10 twice and 1e-8 once): left out as a group",
            "review_2027": "passed all 480 runs here, but failed on one of the review's: the plain run's Y came back 1.7e-6 short past the pulse (#2027)",
            "review_pass_moved": "failed all 480 runs here with #1998's moved state on the step, but passed on one of the review's",
        },
        flips_doc="",
    ),
    Section(
        name="1915-3",
        set="runs1915",
        runs_name="RUNS_1915",
        flips_name="FLIPS_1915",
        cases=(
            "slide_constant",
            "slide_species",
            "slide_species_sbml",
            "slide_time",
            "slide_exit",
            "slide_curved",
            "slide_pair",
            "slide_pair_joint",
            "parked_on_surface",
            "parked_event_onto",
            "parked_asymptote",
        ),
        band=True,
        comment="# ── #1915, part 3: the slides and parked states ─────────────────────────────\n#\n# Each point of the eleven cases was run 480 times, as parts 1 and 2's were.\n# These flips are three bugs that show on some step sequences only (#2022,\n# #2025, #2028), #2020's short Y, #2026's slide end, and the curved slide's\n# plain runs at rtol 1e-12, which fail every run but as a time-out on some and\n# CV_CONV_FAILURE on others. slide_time's plain runs at rtol 1e-12 are left out\n# as a class: a review's 2,000 draws of the six that passed all 480 here failed\n# each of them 2 to 6 times.",
        why={
            "time_slide": "on the runs that failed, the slide along a line in time gave out with CV_CONV_FAILURE (#2022)",
            "exit_offset": "on the runs that failed, X came off the slide's surface about 1e-8 high and kept it (#2025)",
            "refusal_conv": "on the runs that failed, the sensitivity run gave out with CV_CONV_FAILURE instead of refusing the slide's columns by name (#2028)",
            "review_conv": "passed all 480 runs here, but gave out with CV_CONV_FAILURE at t = 10, the slide's exit, on 2 of a review's 5,000 (#2022's and #2026's kind)",
            "time_slide_class": "passed all 480 runs here, but its sibling plain runs at rtol 1e-12 give out with #2022's CV_CONV_FAILURE on some step sequences, and a review's 2,000 draws of each failed it 2 to 6 times: left out with them as one class",
            "slide_end_conv": "on the runs that failed, the run gave out with CV_CONV_FAILURE near the slide's end (#2026)",
            "exit_conv": (
                "on the run that failed, it gave out with CV_CONV_FAILURE at t = 10, the slide's exit "
                "(#2022's and #2026's kind)"
            ),
            "time_slide_exit": (
                "on the runs that failed, the slide along a line in time gave out with CV_CONV_FAILURE "
                "(#2022) on half or more; on the rest the analytical Jacobian gave out, the finite-difference "
                "retry ran to the end, and X came off the slide at its end, t = 25, up to 1.4e-7 low "
                "and kept it, with no error (an offset of #2025's kind)"
            ),
            "onto_short": "on the runs that failed, Y came back short in the plain run (#2020)",
            "onto_type": "failed every run, with Y short (#2020) on all but one, where it gave out with CV_ERR_FAILURE: no one strict mark holds it",
            "carrier_2020": "passed all 480 runs, but on 14 its error rose to 89.5 times its tolerance, enough that its group's convergence row failed (#2020's short Y): left out so the row holds",
            "carrier_2025": "passed all 480 runs, but on 4 its error rose to 463 times its tolerance (932 on a review's draw), enough that its group's convergence row failed (#2025's exit offset): left out so the row holds",
            "chatter_type": "failed every run, as a time-out past the 1 s budget on some and CV_CONV_FAILURE on others (#2021): no one strict mark holds it",
        },
        flips_doc="",
    ),
    Section(
        name="1912",
        set="runs1915",
        runs_name="RUNS_1915",
        flips_name="FLIPS_1912",
        cases=(
            "time_window",
            "table_index_function",
            "periodic_window",
            "diffrax_gaussian",
            "clock_step",
            "table_step_switch_time",
            "table_kink_switch_time",
            "cube_switch",
            "late_switch",
            "decay_bend",
            "event_touch_tie",
            "event_unlisted_value",
            "event_double_apart",
            "event_row_short",
            "event_trigger_step",
            "clock_triangle_weak",
            "clock_step_weak",
            "clock_sawtooth_weak",
            "clock_sawtooth_literal",
            "steady_counter_window",
            "counter_onset_sbml",
            "steady_slow_threshold",
            "slow_threshold_run",
            "parked_zero_window",
        ),
        band=True,
        comment="# ── #1912's and #1913's cases (#2037) ─────────────────────────────────────\n#\n# Each point of the 24 cases, exclusions included, was run 480 times, as #1915's\n# were: at the committed atol, at 239 values of d on #1914's grid and at 240\n# drawn at random. The rule is #1915's part 2's, band included.",
        why={
            "lost1984": "on the runs that failed, the c column's jump at the crossing was lost, with no error (#1984): dX/dc came back exactly 0 at every row from there on, for 2.45 at t = 26 on the [a=2.5,b=0.5] row",
            "lost1984_or_short": "on the runs that failed, the c column's jump at the crossing was lost, with no error (#1984), dX/dc coming back exactly 0 at every row from there on (for 2.45 at t = 26 on the [a=2.5,b=0.5] row); or its row on the crossing came back a few ulps short, too few for the uniform grid's check, holding a column past the crossing (#1799), dX/dc = 6.67 for 0",
            "k_clock_or_short": "on the runs that failed, #1985's k_clock column at rtol 1e-12 came back past the allowance, about 105 times its tolerance at the row past the crossing; or its row on the crossing came back a few ulps short, too few for the uniform grid's check, holding the column past the crossing (#1799), dX/dk_clock = 250 for 0 at t = 25, 2.7e12 times",
            "held1799": "on the runs that failed, its row on the crossing came back a few ulps short, too few for the uniform grid's check, holding the column past the crossing (#1799): dX/dk_clock = 250 for 0 at t = 25",
            "c_floor": "on the runs that failed, the c column at or just past the crossing came back 69 to 191 times its tolerance at rtol 1e-12, past k_sens = 50, by its error alone and not a lost jump: #1985's floor on the crossing's other column (dX/dc = 6.666666665 for 6.666666667 at t = 25)",
            "weak_twice": "on the runs that failed, the k_clock columns came back at twice their value at t = 30, with no error (#1779's weakly coupled crossing): dX/dk_clock = 0.0344 for 0.0172 at b = 0.03, 0.0581 for 0.0290 at b = 0.05 and 0.0949 for 0.0475 at b = 0.08, on every run that failed",
            "weak_cols": "on the runs that failed, the k_clock columns came back wrong with no error, of the other sign and about 5e4 times their size at t = 30 (#1779's weakly coupled crossing): dX/dk_clock = 2035 for -0.042 at b = 0.05, 400 for -0.0081 at b = 0.01 and 3301 for -0.070 at b = 0.08",
            "weak_stall": "on the runs that failed, the weakly coupled crossing stalled (#1779): CVODE made no progress, or the run was cut off by the case's 10 s limit, where the runs that passed took a second or less",
            "weak_plain": "on the runs that failed, the plain run's Y came back about 3.1e-6 high at t = 30, 1.0e3 to 1.1e3 times its tolerance, where its other runs hold a median of 6: a step sequence on which the weakly coupled crossing goes wrong without its columns (the case marks its plain runs at rtol 1e-11 against #1779)",
        },
        flips_doc="key: (runs passed, a kind of ``WHY`` or the reason itself), over ``RUNS_1915``.",
    ),
    Section(
        name="2046-1",
        set="runs1915",
        runs_name="RUNS_1915",
        flips_name="FLIPS_2046",
        cases=(
            "graze_near",
            "graze_close",
            "graze_exact",
            "zeno_time",
            "many_crossings",
            "guard_sqrt",
            "clamp_sqrt",
            "abs_sqrt",
            "guard_pow",
            "clamp_pow",
            "abs_pow",
            "log_surface",
        ),
        band=True,
        comment="# ── #2046, part 1: the contract's gaps (grazing, Zeno, many crossings, D8) ──\n#\n# Each point of the twelve cases was run 480 times, as #1915's were. The rule\n# is #1915's part 2's, band included.",
        why={
            "dq_column": (
                "on the run that failed, X's own column, dX/dkd = -t, came back past its "
                "allowance (1.04e3 times its tolerance at t = 30 on #2046's record), on the "
                "difference quotient (#2081)"
            ),
            "short_or_dq": (
                "on the runs that failed, its row on a stop came back short of its time (#1799); "
                "on one, X's own column, dX/dkd = -t, came back past its allowance (1.04e3 "
                "times its tolerance at t = 30 on #2046's record), on the difference quotient "
                "(#2081)"
            ),
            "d8_type": (
                "failed every run, refused as run.failed on some (CVODES returned an output time "
                "from a step that does not span it) and with a solver code on the others "
                "(CV_CONV_FAILURE, or no progress with h near 1e-147 at t* = 10 and 6.5e-138 at "
                "t* = 25), where D8 owes "
                "solver.branch_not_finite (#2055): two (outcome, subclass) types, which no one "
                "mark of the table's rule holds, though both are SimulationErrors"
            ),
            "carrier_floor_k": (
                "passed all 480 runs at 30.1 times its tolerance, a hair over the convergence "
                "rule's floor of 30, so its group's row failed on every draw (1.47 at rtol "
                "1e-6 to 2.35 at 1e-10): the rtol 1e-12 floor every case meets (G11), on Y's "
                "column over the offset grid's 600 rows beside crossings: left out so the row "
                "holds"
            ),
            "carrier_floor": (
                "passed all 480 runs, at most 40.4 times its tolerance, but X never reaches 0 on this "
                "row (t* = 50): the columns' error at rtol 1e-12 is the floor every case meets "
                "there (G11), 13 to 19 times their tolerance at the median, and past its "
                "convergence row's allowance at rtol 1e-12 (33.8, ten times the 3.4 that 1e-10 "
                "reads) on 14 to 98 of a point's runs, each a run on which that row failed: left "
                "out so the row holds"
            ),
        },
        flips_doc="key: (runs passed, a kind of ``WHY`` or the reason itself), over ``RUNS_1915``.",
    ),
    Section(
        name="2046-2",
        set="runs1915",
        runs_name="RUNS_1915",
        flips_name="FLIPS_2046_2",
        cases=(
            "surface_start",
            "surface_event",
            "joint_pair",
            "kepler_time",
            "quasi_time",
            "state_event_tie",
            "state_time_sum",
            "state_time_and",
            "periodic_clock",
            "floor_state",
            "mod_state",
        ),
        band=True,
        comment="# ── #2046, part 2: the contract's gaps (states on a surface, switches classified\n# together, time conditions with no closed form, ties, periodic and integer\n# conditions) ──\n#\n# Each point of the eleven cases was run 480 times, as #1915's were. The rule\n# is #1915's part 2's, band included.",
        why={
            "pq_refused": (
                "on the runs that failed, p's and q's columns, which move neither crossing, were "
                "refused at the tie: their crossing times' derivatives, both 0 to rounding, read "
                "as differing, or the two roots read as two instants (#2092)"
            ),
            "tie_returned": (
                "on the runs that failed, c1's and c2's columns came back at the tie, where "
                "their refusal is owed and the runs that passed gave it (#2055)"
            ),
            "tie_during": (
                "on the runs that failed, c1's and c2's columns were refused as during the run, "
                "the two roots read as two instants about 4e-14 apart (#2092), where the "
                "instant's refusal by parameters is owed (D12)"
            ),
            "tie_missed": (
                "on the runs that failed, the tie went unseen and the columns of one order came "
                "back with no warning (dW/dtau or dV/dthr 0), where their refusal is owed "
                "(#2093; #2056)"
            ),
            "window": (
                "on the runs that failed, X came back off: some of the clock's windows lost "
                "whole, the source off from a window's opening edge to its closing edge, or their "
                "edges located off in time (#2091)"
            ),
            "carrier_tie_floor": (
                "passed all 480 runs, at 30 to 70 times its tolerance at rtol 1e-12 (a median "
                "of 70), where rtol 1e-10 reads 2.7 to 45 (a median of 12): X's own column of "
                "k on its smooth decay, dX/dk = -t*X, at the floor every case meets at rtol "
                "1e-12 (G11), and W's at 30, past its convergence row's allowance of ten times "
                "1e-10's on 189 draws: left out so the row holds"
            ),
            "carrier_tie_excursion": (
                "passed all 480 runs, at 3.2 to 41 times its tolerance at rtol 1e-10 (a median "
                "of 7.6), between rtol 1e-8's 3.9 to 9.4 and 1e-12's 28 to 70, the floor every "
                "case meets there (G11): with it kept, the convergence row fails on 34 draws, "
                "1e-12 past ten times a low 1e-10 or 1e-10 past ten times 1e-8; left out so the "
                "row holds"
            ),
            "carrier_landing_floor": (
                "passed all 480 runs at 43.7 times its tolerance at rtol 1e-12, every run alike: "
                "xr's column comes back 4.4e-11 off at every rtol (dX/dxr = 1.0000000000437586 "
                "for 1 just after the event, 2.000000000087517 for 2 once X has crossed th), "
                "the event assignment's column taken by a central difference (#2096), "
                "which reads 0.0005 to 0.44 times its tolerance at rtol 1e-6 to 1e-10; past its "
                "convergence row's floor of 30 on every draw: left out so the row holds"
            ),
            "carrier_floor_steps": (
                "passed all 480 runs, at 13 to 34 times its tolerance at rtol 1e-10, where 1e-8 "
                "reads 2.5 to 3.9 and 1e-12 2.7 to 23: the plain run steps through floor's jumps "
                "with no root today, under the error control alone (#2055 owes a surface per "
                "integer), and at rtol 1e-10 even X, a smooth decay, comes back 50 times rtol "
                "off; past its convergence row's floor of 30 on 72 draws: left out so the row "
                "holds"
            ),
        },
        flips_doc="key: (runs passed, a kind of ``WHY`` or the reason itself), over ``RUNS_1915``.",
    ),
    Section(
        name="2046-3",
        set="runs1915",
        runs_name="RUNS_1915",
        flips_name="FLIPS_2046_3",
        cases=(
            "diffrax_window",
            "diffrax_state",
            "steady_switch",
            "steady_slide",
            "steady_slide_newton",
            "steady_clock_window",
            "many_switches_30",
            "many_switches_300",
            "many_switches_3000",
            "zeno_state",
            "joint_corner",
        ),
        band=True,
        comment=(
            "# ── #2046, part 3: the contract's last gaps (the compiled code's plain runs\n"
            "# beside the interpreter's, the JAX path and the steady-state solver, many\n"
            "# switches, Zeno on a state switch, a joint corner) and the near ties ──\n"
            "#\n"
            "# Each point of the eleven cases, of every state-switch case's plain points\n"
            "# twinned on the compiled code, of the near ties' rows, and of ode's plain\n"
            "# points of every case that sweeps columns (on the interpreter since each run\n"
            "# type has a model of its own) was run 480 times, as #1915's were, but for\n"
            "# the 126 plain points that timed out on their first run on the interpreter,\n"
            "# run 24 times. The rule is #1915's part 2's, band included."
        ),
        why={
            "corner_stall": (
                "on the runs that failed, the run chattered at the joint corner until the case's "
                "1 s ran out, where D16 owes solver.branch_not_unique (#2055)"
            ),
            "corner_returned": (
                "on the runs that failed, the run returned one of the corner's two answers (Z on "
                "and X back) with no warning, where D16 owes solver.branch_not_unique (#2055)"
            ),
            "corner_refused": (
                "on the runs that failed, the columns were refused by parameters, the two "
                "switches read as crossing at one instant (sens.refused_for_parameters), where "
                "D16 owes the run's own refusal, solver.branch_not_unique (#2055)"
            ),
            "many_cols": (
                "on the runs that failed, a copy's dY/dk came back past the judge's 1,000 times "
                "its tolerance (at most 1,446, against a median of 360 to 660): the error a "
                "copy's crossing carries grows with the crossings before its own, a measure "
                "of main that #2059's comparison of the new engine reads"
            ),
            "carrier_many_low": (
                "passed all 480 runs, at 21 times its tolerance (15 with k's and th's columns), "
                "where rtol 1e-8 reads 446 (595) and 1e-10 605 (659): the error a copy's "
                "crossing carries grows with the crossings before its own (at rtol 1e-8, Y of "
                "the first tenth of the 300 copies at a median of 6 times its tolerance, the "
                "last tenth's at 369; the worst of 30 copies at 38), least at rtol 1e-6, low "
                "enough that 1e-8's counts as a rise of more than ten times on every draw: left "
                "out so the row holds"
            ),
            "carrier_near_floor": (
                "passed all 480 runs, at 11 to 55 times its tolerance at rtol 1e-12 (a median "
                "of 19), the floor every case meets there (G11), where rtol 1e-8 reads 0.28 on "
                "the aligned grid's two rows and so allows no more than the convergence rule's "
                "floor of 30: past it on 231 draws; left out so the row holds (the row a "
                "millionth before the tie needs no carrier: its rtol 1e-6 refusal is marked, "
                "so its group has no convergence row)"
            ),
            "carrier_located_480": (
                "passed all 480 runs, but on one (d = -7.09e-12) Y at the crossing came back "
                "1.05e-7 short of its threshold of 7, 129 times its tolerance against a median "
                "of 3.9 (a crossing on the state located off in time, #2005's kind), as on "
                "#1914's 545 runs, enough that its group's convergence row failed: left out so "
                "the row holds"
            ),
            "carrier_located_twin": (
                "passed all 480 runs, but on one (d = -7.09e-12) its error rose to 129 times "
                "its tolerance against a median of 3.9, the draw on which the interpreter's "
                "point carries its row (a crossing on the state located off in time, #2005's "
                "kind), enough that its group's convergence row failed: left out so the row "
                "holds"
            ),
            "carrier_2025_twin": (
                "passed all 480 runs, but on 4 its error rose to 463 times its tolerance, as "
                "the interpreter's point's does (#2025's exit offset), enough that its group's "
                "convergence row failed: left out so the row holds"
            ),
        },
        flips_doc="key: (runs passed, a kind of ``WHY`` or the reason itself), over ``RUNS_1915``.",
        claims=_part3,
    ),
    Section(
        name="2071",
        set="runs1915",
        runs_name="RUNS_1915",
        flips_name="FLIPS_2071",
        cases=("band_window", "band_window_sbml", "band_window_event"),
        band=True,
        comment=(
            "# ── #2071 (D14): a pair of crossings inside one step ─────────────────────────\n"
            "#\n"
            "# Each point of the three band cases, their compiled twins and their plain\n"
            "# points on the interpreter included, was run 480 times, as #1915's were. The\n"
            "# rule is #1915's part 2's, band included."
        ),
        why={
            "pair": (
                "on the runs that failed, Y came back short by whole windows: X ran through the "
                "band and out of it again inside one step, and the band's switch read one side at "
                "both of the step's ends, where D14 owes each window found and its crossings "
                "located (#2055)"
            ),
        },
        flips_doc="key: (runs passed, a kind of ``WHY`` or the reason itself), over ``RUNS_1915``.",
    ),
)

#: key: (runs passed, kind), for entries a record of these sets cannot measure.
CARRIED = {
    # #2046 part 2's carriers.
    "state_event_tie[dtau=-1.0]|rtol=1e-12,grid=u4,sens=tau+k+th": (480, "carrier_tie_floor"),
    "state_time_sum[dthr=-1.0]|rtol=1e-10,grid=u4,sens=thr+k+th": (480, "carrier_tie_excursion"),
    "state_time_and[dthr=-1.0]|rtol=1e-10,grid=u4,sens=thr+k+th": (480, "carrier_tie_excursion"),
    **{
        f"surface_event[xr=3.7]|rtol=1e-12,grid={g},sens=xr+th": (480, "carrier_landing_floor")
        for g in ("u4", "u31", "offset31")
    },
    "floor_state[k=0.2]|rtol=1e-10,grid=u4,sens=none": (480, "carrier_floor_steps"),
    "step_state[k2=5.0]|rtol=1e-08,grid=offset31,sens=k1+k2+th": (545, "carrier_low"),
    "coincident_state[th2=1.0]|rtol=1e-12,grid=aligned2,sens=k0+d1+d2": (480, "review_short"),
    "coincident_state[th2=1.0]|rtol=1e-12,grid=aligned2,sens=k0+d1+d2+th1+th2": (
        480,
        "review_short",
    ),
    "coincident_state[th2=3.0000000000000004]|rtol=1e-12,grid=aligned2,sens=k0+d1+d2": (
        480,
        "review_located",
    ),
    "coupling_sawtooth[a=0.99,b=-0.005]|rtol=1e-10,grid=u4,sens=kx+k_clock+c+w": (
        0,
        "review_pass_weak",
    ),
    "coupling_sawtooth[a=1.3,b=0.15]|rtol=1e-06,grid=aligned2,sens=kx+k_clock+c+w": (
        480,
        "review_short",
    ),
    "coupling_sawtooth[a=1.3,b=0.15]|rtol=1e-06,grid=aligned31,sens=kx+k_clock+c+w": (
        480,
        "review_short",
    ),
    "coupling_step[a=0.99,b=-0.005,k1=30.0]|rtol=1e-12,grid=u31,sens=k0+k1+k_clock+c": (
        0,
        "review_pass_moved",
    ),
    "coupling_step[a=1.1,b=0.0125,k_clock=8.0]|rtol=1e-10,grid=aligned2,sens=k0+k1+k_clock+c": (
        480,
        "review_short",
    ),
    "coupling_triangle[a=-1.0,b=-1.0,w=0.1]|rtol=1e-10,grid=aligned31,sens=none": (
        480,
        "review_2027",
    ),
    "coupling_triangle[a=-1.0,b=-1.0,w=0.1]|rtol=1e-10,grid=u31,sens=none": (480, "review_2027"),
    "coupling_triangle[a=0.9,b=-0.05,w=0.1]|rtol=1e-08,grid=aligned2,sens=kx+k_clock+c+w": (
        480,
        "review_short",
    ),
    "coupling_triangle[a=0.9,b=-0.2,k_clock=0.5]|rtol=1e-08,grid=offset31,sens=kx+k_clock+c+w": (
        480,
        "review_short",
    ),
    "coupling_triangle[a=1.03,b=0.015]|rtol=1e-08,grid=aligned31,sens=kx+k_clock+c+w": (
        0,
        "review_group_weak",
    ),
    "coupling_triangle[a=1.03,b=0.015]|rtol=1e-08,grid=offset31,sens=kx+k_clock+c+w": (
        0,
        "review_group_weak",
    ),
    "coupling_triangle[a=1.03,b=0.015]|rtol=1e-08,grid=u31,sens=kx+k_clock+c+w": (
        0,
        "review_group_weak",
    ),
    "coupling_triangle[a=1.03,b=0.015]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (
        0,
        "review_pass_weak",
    ),
    "coupling_triangle[a=1.03,b=0.015]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
        0,
        "review_pass_weak",
    ),
    "coupling_triangle[a=1.03,b=0.015]|rtol=1e-10,grid=offset31,sens=kx+k_clock+c+w": (
        0,
        "review_group_weak",
    ),
    "coupling_triangle[a=1.03,b=0.015]|rtol=1e-10,grid=u4,sens=kx+k_clock+c+w": (
        0,
        "review_group_weak",
    ),
    "coupling_window[a=1.03,b=0.015]|rtol=1e-06,grid=u4,sens=kx+k_clock+c+w": (
        0,
        "review_pass_weak",
    ),
    "coupling_window[a=1.3,b=0.15]|rtol=1e-08,grid=aligned2,sens=kx+k_clock+c+w": (
        480,
        "review_short",
    ),
    "coupling_window[a=1.3,b=0.15]|rtol=1e-08,grid=aligned31,sens=kx+k_clock+c+w": (
        480,
        "review_short",
    ),
    "event_clock_reset[c=120.0,kc=8.0]|rtol=1e-10,grid=offset31,sens=kx+kc+c+w+tau": (
        480,
        "passed all 480 runs here, but on one of the review's at 908 times its tolerance, 0.91 of the allowance, against a median of 114 here",
    ),
    "event_clock_reset[c=120.0,kc=8.0]|rtol=1e-12,grid=aligned2,sens=none": (
        480,
        "passed all 480 runs here, but on one of the review's at 589 times its tolerance, 0.59 of the allowance, against a median of 57 here",
    ),
    "event_clock_reset[c=120.0,kc=8.0]|rtol=1e-12,grid=aligned31,sens=none": (
        480,
        "passed all 480 runs here, but on one of the review's at 589 times its tolerance, 0.59 of the allowance, against a median of 44 here",
    ),
    "event_clock_reset[tau=10.37]|rtol=1e-10,grid=u4,sens=kx+kc+c+w+tau": (480, "near816"),
    "event_clock_reset[tau=10.37]|rtol=1e-12,grid=offset31,sens=none": (480, "near801"),
    "event_clock_reset[tau=20.0]|rtol=1e-10,grid=u31,sens=kx+kc+c+w+tau": (480, "review_located"),
    "event_clock_reset|rtol=1e-10,grid=offset31,sens=kx+kc+c+w+tau": (
        480,
        "passed all 480 runs here, but on one of the review's at 578 times its tolerance, 0.58 of the allowance, against a median of 50 here",
    ),
    "parked_event_onto[te=2.5]|rtol=1e-10,grid=offset31,sens=none": (480, "carrier_2020"),
    "residual_sum[th=3.5]|rtol=1e-12,grid=aligned2,sens=th+k1+k2+kd1+kd5": (480, "review_short"),
    "residual_sum[th=3.5]|rtol=1e-12,grid=aligned31,sens=th+k1+k2+kd1+kd5": (480, "review_short"),
    "slide_exit[cY=0.2]|rtol=1e-12,grid=aligned31,sens=none": (480, "carrier_2025"),
    "slide_exit[cY=0.2]|rtol=1e-12,grid=u31,sens=none": (480, "carrier_2025"),
    "slide_exit[cY=0.2]|rtol=1e-12,grid=u4,sens=none": (480, "review_conv"),
    "slide_time[x0=4.9]|rtol=1e-12,grid=aligned2,sens=none": (480, "time_slide_class"),
    "slide_time[x0=4.9]|rtol=1e-12,grid=u4,sens=none": (480, "time_slide_class"),
    "slide_time|rtol=1e-12,grid=aligned31,sens=none": (480, "time_slide_class"),
    "slide_time|rtol=1e-12,grid=offset31,sens=none": (480, "time_slide_class"),
    "slide_time|rtol=1e-12,grid=u31,sens=none": (480, "time_slide_class"),
    "slide_time|rtol=1e-12,grid=u4,sens=none": (480, "time_slide_class"),
    **{
        f"guard_pow[kd=0.2]|rtol=1e-12,grid={g},sens=kd+x0": (480, "carrier_floor")
        for g in ("u4", "u31", "aligned2", "aligned31", "offset31")
    },
    "many_crossings[c=0.5]|rtol=1e-12,grid=offset31,sens=k": (480, "carrier_floor_k"),
    # #2046 part 3's: the compiled code's twins carried as the interpreter's
    # points are, the near ties' rows, and the many switches' loosest point.
    "floor_state[k=0.2]|rtol=1e-10,grid=u4,sens=none,engine=ode-compiled": (
        480,
        "carrier_floor_steps",
    ),
    "parked_event_onto[te=2.5]|rtol=1e-10,grid=offset31,sens=none,engine=ode-compiled": (
        480,
        "carrier_2020",
    ),
    **{
        f"slide_exit[cY=0.2]|rtol=1e-12,grid={g},sens=none,engine=ode-compiled": (
            480,
            "carrier_2025_twin",
        )
        for g in ("aligned31", "u31")
    },
    "step_state[k2=0.02]|rtol=1e-10,grid=aligned31,sens=none": (480, "carrier_located_480"),
    "step_state[k2=0.02]|rtol=1e-10,grid=aligned31,sens=none,engine=ode-compiled": (
        480,
        "carrier_located_twin",
    ),
    "state_time_sum[dthr=1e-06]|rtol=1e-12,grid=aligned2,sens=thr+k+th": (
        480,
        "carrier_near_floor",
    ),
    **{
        f"many_switches_300|rtol=1e-06,grid=u4,sens={s}": (480, "carrier_many_low")
        for s in ("none", "k+th")
    },
    "slide_curved[q=8.0]|rtol=1e-12,grid=u31,sens=none": (
        0,
        "as a time-out past the 1 s budget, where its neighbours on the interpreter, and it "
        "on #1915's 480 runs on the compiled code, failed every run as a time-out on some "
        "and CV_CONV_FAILURE on others (#2021): no one strict mark holds it",
    ),
}

#: The compiled twins of the plain points earlier reviews' own draws found
#: flipping carry the same entries: those draws ran ode's plain points on the
#: compiled code (one model per case, compiled first for its columns), which the
#: twin is, and a twin and its interpreter point agree run for run.
CARRIED.update(
    {
        f"{k},engine=ode-compiled": CARRIED[k]
        for k in (
            "coupling_triangle[a=-1.0,b=-1.0,w=0.1]|rtol=1e-10,grid=aligned31,sens=none",
            "coupling_triangle[a=-1.0,b=-1.0,w=0.1]|rtol=1e-10,grid=u31,sens=none",
            "event_clock_reset[c=120.0,kc=8.0]|rtol=1e-12,grid=aligned2,sens=none",
            "event_clock_reset[c=120.0,kc=8.0]|rtol=1e-12,grid=aligned31,sens=none",
            "event_clock_reset[tau=10.37]|rtol=1e-12,grid=offset31,sens=none",
            "slide_exit[cY=0.2]|rtol=1e-12,grid=u4,sens=none",
            "slide_time[x0=4.9]|rtol=1e-12,grid=aligned2,sens=none",
            "slide_time[x0=4.9]|rtol=1e-12,grid=u4,sens=none",
            "slide_time|rtol=1e-12,grid=aligned31,sens=none",
            "slide_time|rtol=1e-12,grid=offset31,sens=none",
            "slide_time|rtol=1e-12,grid=u31,sens=none",
            "slide_time|rtol=1e-12,grid=u4,sens=none",
        )
    }
)

#: Part 3's runs of a point that times out: ode's plain points that timed out
#: on their first run on the interpreter were run 24 times (one job's draws),
#: not 480, each run waiting out its case's time limit. Each must fail every
#: run (a mark, or an entry that passed none): so few runs can say no more.
SHORT_RUNS = 24
SHORT = frozenset(
    {
        "clock_sawtooth_literal|rtol=1e-09,grid=u4,sens=none",
        "clock_sawtooth_weak[a=1.0,b=-1e-10]|rtol=1e-09,grid=u4,sens=none",
        "clock_sawtooth_weak[a=3.0,b=0.0]|rtol=1e-09,grid=u4,sens=none",
        "joint_corner|rtol=1e-06,grid=u31,sens=none",
        "joint_corner|rtol=1e-06,grid=u4,sens=none",
        "joint_corner|rtol=1e-08,grid=u31,sens=none",
        "joint_corner|rtol=1e-08,grid=u4,sens=none",
        "joint_corner|rtol=1e-10,grid=u31,sens=none",
        "joint_corner|rtol=1e-10,grid=u4,sens=none",
        "joint_corner|rtol=1e-12,grid=u31,sens=none",
        "joint_corner|rtol=1e-12,grid=u4,sens=none",
        "slide_curved[b=3.0]|rtol=1e-06,grid=u31,sens=none",
        "slide_curved[b=3.0]|rtol=1e-06,grid=u4,sens=none",
        "slide_curved[b=3.0]|rtol=1e-08,grid=u31,sens=none",
        "slide_curved[b=3.0]|rtol=1e-08,grid=u4,sens=none",
        "slide_curved[b=3.0]|rtol=1e-10,grid=u31,sens=none",
        "slide_curved[b=3.0]|rtol=1e-10,grid=u4,sens=none",
        "slide_curved[b=3.0]|rtol=1e-12,grid=u4,sens=none",
        "slide_curved[cY=0.4]|rtol=1e-06,grid=u31,sens=none",
        "slide_curved[cY=0.4]|rtol=1e-06,grid=u4,sens=none",
        "slide_curved[cY=0.4]|rtol=1e-08,grid=u31,sens=none",
        "slide_curved[cY=0.4]|rtol=1e-08,grid=u4,sens=none",
        "slide_curved[cY=0.4]|rtol=1e-10,grid=u31,sens=none",
        "slide_curved[cY=0.4]|rtol=1e-10,grid=u4,sens=none",
        "slide_curved[cY=0.4]|rtol=1e-12,grid=u31,sens=none",
        "slide_curved[cY=0.4]|rtol=1e-12,grid=u4,sens=none",
        "slide_curved[q=8.0]|rtol=1e-06,grid=u31,sens=none",
        "slide_curved[q=8.0]|rtol=1e-06,grid=u4,sens=none",
        "slide_curved[q=8.0]|rtol=1e-08,grid=u31,sens=none",
        "slide_curved[q=8.0]|rtol=1e-08,grid=u4,sens=none",
        "slide_curved[q=8.0]|rtol=1e-10,grid=u31,sens=none",
        "slide_curved[q=8.0]|rtol=1e-10,grid=u4,sens=none",
        "slide_curved[q=8.0]|rtol=1e-12,grid=u31,sens=none",
        "slide_curved[q=8.0]|rtol=1e-12,grid=u4,sens=none",
        "slide_curved|rtol=1e-06,grid=u31,sens=none",
        "slide_curved|rtol=1e-06,grid=u4,sens=none",
        "slide_curved|rtol=1e-08,grid=u31,sens=none",
        "slide_curved|rtol=1e-08,grid=u4,sens=none",
        "slide_curved|rtol=1e-10,grid=u31,sens=none",
        "slide_curved|rtol=1e-10,grid=u4,sens=none",
        "slide_curved|rtol=1e-12,grid=u31,sens=none",
        "slide_curved|rtol=1e-12,grid=u4,sens=none",
        "slide_pair_joint[dn1=2.0]|rtol=1e-06,grid=u31,sens=none",
        "slide_pair_joint[dn1=2.0]|rtol=1e-06,grid=u4,sens=none",
        "slide_pair_joint[dn1=2.0]|rtol=1e-08,grid=u31,sens=none",
        "slide_pair_joint[dn1=2.0]|rtol=1e-08,grid=u4,sens=none",
        "slide_pair_joint[dn1=2.0]|rtol=1e-10,grid=u31,sens=none",
        "slide_pair_joint[dn1=2.0]|rtol=1e-10,grid=u4,sens=none",
        "slide_pair_joint[dn1=2.0]|rtol=1e-12,grid=u31,sens=none",
        "slide_pair_joint[dn1=2.0]|rtol=1e-12,grid=u4,sens=none",
        "slide_pair_joint[dn2=1.5,up2=2.0]|rtol=1e-06,grid=u31,sens=none",
        "slide_pair_joint[dn2=1.5,up2=2.0]|rtol=1e-06,grid=u4,sens=none",
        "slide_pair_joint[dn2=1.5,up2=2.0]|rtol=1e-08,grid=u31,sens=none",
        "slide_pair_joint[dn2=1.5,up2=2.0]|rtol=1e-08,grid=u4,sens=none",
        "slide_pair_joint[dn2=1.5,up2=2.0]|rtol=1e-10,grid=u31,sens=none",
        "slide_pair_joint[dn2=1.5,up2=2.0]|rtol=1e-10,grid=u4,sens=none",
        "slide_pair_joint[dn2=1.5,up2=2.0]|rtol=1e-12,grid=u31,sens=none",
        "slide_pair_joint[dn2=1.5,up2=2.0]|rtol=1e-12,grid=u4,sens=none",
        "slide_pair_joint[k12=0.25]|rtol=1e-06,grid=u31,sens=none",
        "slide_pair_joint[k12=0.25]|rtol=1e-06,grid=u4,sens=none",
        "slide_pair_joint[k12=0.25]|rtol=1e-08,grid=u31,sens=none",
        "slide_pair_joint[k12=0.25]|rtol=1e-08,grid=u4,sens=none",
        "slide_pair_joint[k12=0.25]|rtol=1e-10,grid=u31,sens=none",
        "slide_pair_joint[k12=0.25]|rtol=1e-10,grid=u4,sens=none",
        "slide_pair_joint[k12=0.25]|rtol=1e-12,grid=u31,sens=none",
        "slide_pair_joint[k12=0.25]|rtol=1e-12,grid=u4,sens=none",
        "slide_pair_joint|rtol=1e-06,grid=u31,sens=none",
        "slide_pair_joint|rtol=1e-06,grid=u4,sens=none",
        "slide_pair_joint|rtol=1e-08,grid=u31,sens=none",
        "slide_pair_joint|rtol=1e-08,grid=u4,sens=none",
        "slide_pair_joint|rtol=1e-10,grid=u31,sens=none",
        "slide_pair_joint|rtol=1e-10,grid=u4,sens=none",
        "slide_pair_joint|rtol=1e-12,grid=u31,sens=none",
        "slide_pair_joint|rtol=1e-12,grid=u4,sens=none",
        "slide_species_sbml[b=8.0]|rtol=1e-06,grid=u31,sens=none",
        "slide_species_sbml[b=8.0]|rtol=1e-06,grid=u4,sens=none",
        "slide_species_sbml[b=8.0]|rtol=1e-08,grid=u31,sens=none",
        "slide_species_sbml[b=8.0]|rtol=1e-08,grid=u4,sens=none",
        "slide_species_sbml[b=8.0]|rtol=1e-10,grid=u31,sens=none",
        "slide_species_sbml[b=8.0]|rtol=1e-10,grid=u4,sens=none",
        "slide_species_sbml[b=8.0]|rtol=1e-12,grid=u31,sens=none",
        "slide_species_sbml[b=8.0]|rtol=1e-12,grid=u4,sens=none",
        "slide_species_sbml[c=-0.05,k=0.02]|rtol=1e-06,grid=u31,sens=none",
        "slide_species_sbml[c=-0.05,k=0.02]|rtol=1e-06,grid=u4,sens=none",
        "slide_species_sbml[c=-0.05,k=0.02]|rtol=1e-08,grid=u31,sens=none",
        "slide_species_sbml[c=-0.05,k=0.02]|rtol=1e-08,grid=u4,sens=none",
        "slide_species_sbml[c=-0.05,k=0.02]|rtol=1e-10,grid=u31,sens=none",
        "slide_species_sbml[c=-0.05,k=0.02]|rtol=1e-10,grid=u4,sens=none",
        "slide_species_sbml[c=-0.05,k=0.02]|rtol=1e-12,grid=u31,sens=none",
        "slide_species_sbml[c=-0.05,k=0.02]|rtol=1e-12,grid=u4,sens=none",
        "slide_species_sbml[c=-0.1,k=0.04]|rtol=1e-06,grid=u31,sens=none",
        "slide_species_sbml[c=-0.1,k=0.04]|rtol=1e-06,grid=u4,sens=none",
        "slide_species_sbml[c=-0.1,k=0.04]|rtol=1e-08,grid=u31,sens=none",
        "slide_species_sbml[c=-0.1,k=0.04]|rtol=1e-08,grid=u4,sens=none",
        "slide_species_sbml[c=-0.1,k=0.04]|rtol=1e-10,grid=u31,sens=none",
        "slide_species_sbml[c=-0.1,k=0.04]|rtol=1e-10,grid=u4,sens=none",
        "slide_species_sbml[c=-0.1,k=0.04]|rtol=1e-12,grid=u31,sens=none",
        "slide_species_sbml[c=-0.1,k=0.04]|rtol=1e-12,grid=u4,sens=none",
        "slide_species_sbml[x0=4.9]|rtol=1e-06,grid=u31,sens=none",
        "slide_species_sbml[x0=4.9]|rtol=1e-06,grid=u4,sens=none",
        "slide_species_sbml[x0=4.9]|rtol=1e-08,grid=u31,sens=none",
        "slide_species_sbml[x0=4.9]|rtol=1e-08,grid=u4,sens=none",
        "slide_species_sbml[x0=4.9]|rtol=1e-10,grid=u31,sens=none",
        "slide_species_sbml[x0=4.9]|rtol=1e-10,grid=u4,sens=none",
        "slide_species_sbml[x0=4.9]|rtol=1e-12,grid=u31,sens=none",
        "slide_species_sbml[x0=4.9]|rtol=1e-12,grid=u4,sens=none",
        "slide_species_sbml|rtol=1e-06,grid=u31,sens=none",
        "slide_species_sbml|rtol=1e-06,grid=u4,sens=none",
        "slide_species_sbml|rtol=1e-08,grid=u31,sens=none",
        "slide_species_sbml|rtol=1e-08,grid=u4,sens=none",
        "slide_species_sbml|rtol=1e-10,grid=u31,sens=none",
        "slide_species_sbml|rtol=1e-10,grid=u4,sens=none",
        "slide_species_sbml|rtol=1e-12,grid=u31,sens=none",
        "slide_species_sbml|rtol=1e-12,grid=u4,sens=none",
        "surface_event[a=-3.0]|rtol=1e-06,grid=offset31,sens=none",
        "surface_event[a=-3.0]|rtol=1e-06,grid=u31,sens=none",
        "surface_event[a=-3.0]|rtol=1e-06,grid=u4,sens=none",
        "surface_event[a=-3.0]|rtol=1e-08,grid=offset31,sens=none",
        "surface_event[a=-3.0]|rtol=1e-08,grid=u31,sens=none",
        "surface_event[a=-3.0]|rtol=1e-08,grid=u4,sens=none",
        "surface_event[a=-3.0]|rtol=1e-10,grid=offset31,sens=none",
        "surface_event[a=-3.0]|rtol=1e-10,grid=u31,sens=none",
        "surface_event[a=-3.0]|rtol=1e-10,grid=u4,sens=none",
        "surface_event[a=-3.0]|rtol=1e-12,grid=offset31,sens=none",
        "surface_event[a=-3.0]|rtol=1e-12,grid=u31,sens=none",
        "surface_event[a=-3.0]|rtol=1e-12,grid=u4,sens=none",
    }
)

#: key: the hand-written reason of a near miss the records measure.
NEAR_TEXT = {
    "abs_state[kd=2.0,kx=0.7]|rtol=1e-12,grid=offset31,sens=kx+th+kd": "on one run the kd column beside the corner came back 854 times its tolerance (#1999), 0.85 of the allowance, against a median of 20",
    "coincident_state[th2=3.0000000000000004]|rtol=1e-12,grid=aligned2,sens=none": "on one run it rose to 773 times its tolerance, 0.77 of the allowance, against a median of 3",
    "event_clock_reset[tau=20.0]|rtol=1e-10,grid=offset31,sens=kx+kc+c+w+tau": "on one run the w column past the pulse came back 1.6e-6 off where it is 0 (#1997's residue), 539 times its tolerance, 0.54 of the allowance, against a median of 55",
    "event_clock_reset[tau=20.0]|rtol=1e-12,grid=u4,sens=none": "on one run its species rose to 527 times their tolerance, 0.53 of the allowance, against a median of 20",
    "event_clock_reset[w=4.0]|rtol=1e-12,grid=aligned2,sens=none": "on one run its species rose to 818 times their tolerance, 0.82 of the allowance, against a median of 20",
    "event_clock_reset|rtol=1e-10,grid=u4,sens=kx+kc+c+w+tau": "on one run it rose to 695 times its tolerance, 0.70 of the allowance, against a median of 49",
    "pulse_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-12,grid=aligned2,sens=kx+k_clock+c+w": "on one run the w column on the trailing edge came back 2.7e-6 off where it is 0 (#1997), 0.54 of the allowance, against a median of 0.31",
    "pulse_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-10,grid=u4,sens=kx+k_clock+c+w": "on one run of #2037's (d = -1.55e-12) the w column at t = 30 came back 3.9e-4 off where it is 0 (#1997), 3.8e3 times its tolerance, 0.76 of the allowance, against a median of 8.9, its species at 2.9e3",
    "pulse_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-12,grid=u31,sens=kx+k_clock+c+w": "on one run the w column past the trailing edge came back 4.1e-6 off where it is 0 (#1997), 0.80 of the allowance, against a median of 0.31",
}

#: key: (kind, what its runs showed), for a flip whose kind no rule tells from
#: its runs' signatures: the kind it was given when its runs were read by hand
#: (#2002 read each against fresh draws; a probe is named where it decided).
KIND_OVERRIDES: dict[str, tuple[str, str]] = {
    "clock_step|rtol=1e-10,grid=u31,sens=kx+k_clock+c": (
        "held1799",
        "all 11 failing runs read dX/dk_clock = 250 for 0 at t = 25, the row a few ulps short "
        "holding the column past the crossing; none lost the jump, which the uniform grid's "
        "rule would also name",
    ),
    "clock_step[a=1.0,b=-1.0]|rtol=1e-10,grid=u31,sens=kx+k_clock+c": (
        "lost1984",
        "all 51 failing runs read dX/dc = 0 for 1.226 at t = 26, the jump lost; none held a "
        "column past the crossing, which the uniform grid's rule would also name",
    ),
    "triangle_time|rtol=1e-10,grid=offset31,sens=kx+c+w": (
        "roundoff1837",
        "its one failing run (#2037's d = 4.57e-12) warned RoundoffStepWarning at t = 24.9985 "
        "and came back with dX/dc 0.013 low at t = 25; #1914's rule would read its column as "
        "#1998's moved state",
    ),
    "coincident_state[th2=2.9997]|rtol=1e-12,grid=u4,sens=k0+d1+d2": (
        "located",
        "its failing draw's species come back 6.1e-9 off past the crossings at t = 2.0066, 619 "
        "times their tolerance, and dX/dk0 past the allowance",
    ),
    "coincident_state[th2=2.9997]|rtol=1e-12,grid=u4,sens=k0+d1+d2+th1+th2": (
        "located",
        "the same draw: species 619 times their tolerance, dX/dth2 past the allowance",
    ),
    "event_clock_reset[tau=10.37]|rtol=1e-10,grid=offset31,sens=kx+kc+c+w+tau": (
        "located",
        "its failing run's species at 1.66e3 times their tolerance",
    ),
    "event_clock_reset[tau=20.0]|rtol=1e-10,grid=u4,sens=kx+kc+c+w+tau": (
        "located",
        "its failing run's species at 1.18e3 times their tolerance",
    ),
    "event_clock_reset[w=4.0]|rtol=1e-08,grid=u31,sens=kx+kc+c+w+tau": (
        "short_edge",
        "the row at the trailing edge, t = 27, came back short on all 25 failing draws",
    ),
    "event_clock_reset[w=4.0]|rtol=1e-10,grid=u31,sens=kx+kc+c+w+tau": (
        "short_edge",
        "the row at the trailing edge, t = 27, came back short on all 33 failing draws",
    ),
    "event_clock_reset[w=4.0]|rtol=1e-12,grid=u31,sens=kx+kc+c+w+tau": (
        "short_edge",
        "160 of its 166 failing runs hold dX/dc = 1.25 or dX/dkc = -18.75 for 0 at t = 25",
    ),
    "event_clock_reset[w=4.0]|rtol=1e-12,grid=u4,sens=kx+kc+c+w+tau": (
        "located",
        "its failing draw's X and Y come back 4.6e-9 off past the pulse, the columns inside; "
        "#1915 named it residue",
    ),
}

#: How a near mark's text names its failure, by the kind its runs show.
NEAR_MARK_PHRASE = {"moved": "with #1998's moved state"}

#: The table's last lines, as written.
TAIL = '#: Part 3\'s points that time out were run SHORT_RUNS times, not RUNS_1915.\nfrom _cases._flips_input import SHORT, SHORT_RUNS  # noqa: E402\n\n#: Every case\'s flips, by key.\nALL = {\n    **{k: (p, w, RUNS) for k, (p, w) in FLIPS.items()},\n    **{k: (p, w, RUNS_1915) for k, (p, w) in FLIPS_1915.items()},\n    **{k: (p, w, RUNS_1915) for k, (p, w) in FLIPS_1912.items()},\n    **{k: (p, w, RUNS_1915) for k, (p, w) in FLIPS_2046.items()},\n    **{k: (p, w, RUNS_1915) for k, (p, w) in FLIPS_2046_2.items()},\n    **{k: (p, w, SHORT_RUNS if k in SHORT else RUNS_1915) for k, (p, w) in FLIPS_2046_3.items()},\n    **{k: (p, w, RUNS_1915) for k, (p, w) in FLIPS_2071.items()},\n}\n\n\ndef for_case(name: str) -> dict[str, str]:\n    """The case\'s flips as ``Case.exclude``."""\n    out = {}\n    for k, (passed, kind, runs) in ALL.items():\n        if k.split("|", 1)[0].split("[", 1)[0] != name:\n            continue\n        if passed == 0:\n            head = f"failed all {runs} runs"\n        elif passed < runs:\n            head = f"a coin flip on the step sequence: passed {passed} of {runs} runs"\n        else:\n            head = f"rides on the step sequence: passed all {runs} runs"\n        spread = "1 part in 1e12" if runs == SHORT_RUNS else "2.5 parts in 1e11"\n        out[k] = f"{head} whose atol differed by up to {spread}; {WHY.get(kind, kind)}"\n    return out\n'
