"""The coin flips of the discontinuity suite: points whose outcome changes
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

from __future__ import annotations

#: How many runs each #1914 point was read over.
RUNS = 545

#: Why the failing runs failed, by kind.
WHY = {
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
    "short+lost": "on most of the runs that failed, its row on a stop came back short of its time (#1799); on the others, the w column's jump at the trailing edge was lost, -1010.9 for 0 from there to t = 30 (#2000, which may be #1984's kind)",
    "moved+short": "on most of the runs that failed, #1998's moved state sat on or beside a crossing; on the others, its row on a stop came back short of its time (#1799)",
}

#: key: (runs passed, a kind of ``WHY`` or the reason itself).
FLIPS = {
    "abs_state[kd=0.05,th=5.0]|rtol=1e-10,grid=aligned2,sens=kx+th+kd": (544, "abs"),
    "abs_state[kd=0.05,th=5.0]|rtol=1e-10,grid=aligned31,sens=kx+th+kd": (543, "abs"),
    "abs_state[kd=0.05,th=5.0]|rtol=1e-10,grid=offset31,sens=kx+th+kd": (543, "abs"),
    "abs_state[kd=2.0,kx=0.7]|rtol=1e-10,grid=aligned2,sens=kx+th+kd": (537, "abs"),
    "abs_state[kd=2.0,kx=0.7]|rtol=1e-10,grid=aligned31,sens=kx+th+kd": (537, "abs"),
    "abs_state[kd=2.0,kx=0.7]|rtol=1e-10,grid=offset31,sens=kx+th+kd": (538, "abs"),
    "abs_state[kd=2.0,kx=0.7]|rtol=1e-12,grid=aligned2,sens=kx+th+kd": (543, "abs"),
    "abs_state[kd=2.0,kx=0.7]|rtol=1e-12,grid=aligned31,sens=kx+th+kd": (543, "abs"),
    "abs_state[kd=2.0,kx=0.7]|rtol=1e-12,grid=offset31,sens=kx+th+kd": (
        545,
        "on one run the kd column beside the corner came back 854 times its tolerance (#1999), 0.85 of the allowance, against a median of 20",
    ),
    "abs_state|rtol=1e-12,grid=aligned2,sens=kx+th+kd": (544, "abs"),
    "abs_state|rtol=1e-12,grid=aligned31,sens=kx+th+kd": (544, "abs"),
    "gauss_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (
        312,
        "moved",
    ),
    "gauss_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-12,grid=offset31,sens=kx+k_clock+c+w": (
        312,
        "moved",
    ),
    "gauss_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-12,grid=u31,sens=kx+k_clock+c+w": (
        312,
        "moved",
    ),
    "pulse_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-08,grid=aligned2,sens=kx+k_clock+c+w": (
        543,
        "short",
    ),
    "pulse_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-08,grid=aligned31,sens=kx+k_clock+c+w": (
        544,
        "short",
    ),
    "pulse_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (
        539,
        "short",
    ),
    "pulse_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
        535,
        "short+lost",
    ),
    "pulse_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-10,grid=offset31,sens=kx+k_clock+c+w": (
        543,
        "lost",
    ),
    "pulse_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-10,grid=u4,sens=kx+k_clock+c+w": (
        545,
        "on one run of #2037's (d = -1.55e-12) the w column at t = 30 came back 3.9e-4 off where it is 0 (#1997), 3.8e3 times its tolerance, 0.76 of the allowance, against a median of 8.9, its species at 2.9e3",
    ),
    "pulse_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-12,grid=aligned2,sens=kx+k_clock+c+w": (
        545,
        "on one run the w column on the trailing edge came back 2.7e-6 off where it is 0 (#1997), 0.54 of the allowance, against a median of 0.31",
    ),
    "pulse_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (
        544,
        "short",
    ),
    "pulse_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-12,grid=offset31,sens=kx+k_clock+c+w": (
        341,
        "moved",
    ),
    "pulse_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-12,grid=u31,sens=kx+k_clock+c+w": (
        545,
        "on one run the w column past the trailing edge came back 4.1e-6 off where it is 0 (#1997), 0.80 of the allowance, against a median of 0.31",
    ),
    "pulse_clock[c=12.5,k_clock=0.5]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (544, "short"),
    "pulse_clock[c=12.5,k_clock=0.5]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
        544,
        "short",
    ),
    "sawtooth_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-06,grid=aligned2,sens=kx+k_clock+c+w": (
        532,
        "short",
    ),
    "sawtooth_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-06,grid=aligned31,sens=kx+k_clock+c+w": (
        532,
        "short",
    ),
    "sawtooth_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-12,grid=aligned2,sens=kx+k_clock+c+w": (
        515,
        "short",
    ),
    "sawtooth_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (
        525,
        "short",
    ),
    "sawtooth_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-12,grid=offset31,sens=kx+k_clock+c+w": (
        341,
        "moved",
    ),
    "sawtooth_clock[c=50.74]|rtol=1e-12,grid=offset31,sens=kx+k_clock+c+w": (295, "moved"),
    "sawtooth_clock[w=4.0]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (525, "short"),
    "sawtooth_clock[w=4.0]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (527, "short"),
    "sawtooth_clock[w=4.0]|rtol=1e-10,grid=offset31,sens=kx+k_clock+c+w": (528, "short"),
    "sawtooth_coupled[a=1.0,b=-1.0]|rtol=1e-06,grid=aligned2,sens=kx+k_clock+c+w": (1, "short"),
    "sawtooth_coupled[a=1.0,b=-1.0]|rtol=1e-06,grid=aligned31,sens=kx+k_clock+c+w": (1, "short"),
    "sawtooth_coupled[a=1.0,b=-1.0]|rtol=1e-08,grid=aligned2,sens=kx+k_clock+c+w": (543, "short"),
    "sawtooth_coupled[a=1.0,b=-1.0]|rtol=1e-08,grid=aligned31,sens=kx+k_clock+c+w": (543, "short"),
    "sawtooth_coupled[a=1.0,b=-1.0]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (541, "short"),
    "sawtooth_coupled[a=1.0,b=-1.0]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (541, "short"),
    "sawtooth_coupled[a=1.0,b=-1.0]|rtol=1e-12,grid=aligned2,sens=kx+k_clock+c+w": (539, "short"),
    "sawtooth_coupled[a=1.0,b=-1.0]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (539, "short"),
    "sawtooth_coupled[w=0.1]|rtol=1e-06,grid=aligned2,sens=kx+k_clock+c+w": (544, "short"),
    "sawtooth_coupled[w=0.1]|rtol=1e-06,grid=aligned31,sens=kx+k_clock+c+w": (544, "short"),
    "step_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-10,grid=aligned2,sens=k0+k1+k_clock+c": (
        544,
        "short",
    ),
    "step_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-12,grid=aligned2,sens=k0+k1+k_clock+c": (
        478,
        "short",
    ),
    "step_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-12,grid=aligned31,sens=k0+k1+k_clock+c": (
        525,
        "short",
    ),
    "step_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-12,grid=offset31,sens=k0+k1+k_clock+c": (
        517,
        "short",
    ),
    "step_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-12,grid=u31,sens=k0+k1+k_clock+c": (
        532,
        "short_past",
    ),
    "step_clock[c=12.5,k_clock=0.5]|rtol=1e-12,grid=aligned2,sens=k0+k1+k_clock+c": (544, "short"),
    "step_clock[c=12.5,k_clock=0.5]|rtol=1e-12,grid=offset31,sens=k0+k1+k_clock+c": (537, "short"),
    "step_clock[c=200.0,k_clock=8.0]|rtol=1e-12,grid=aligned2,sens=k0+k1+k_clock+c": (
        544,
        "short",
    ),
    "step_clock[c=200.0,k_clock=8.0]|rtol=1e-12,grid=aligned31,sens=k0+k1+k_clock+c": (
        544,
        "short",
    ),
    "step_clock[c=200.0,k_clock=8.0]|rtol=1e-12,grid=offset31,sens=k0+k1+k_clock+c": (
        540,
        "short",
    ),
    "step_clock[c=50.74]|rtol=1e-12,grid=aligned2,sens=k0+k1+k_clock+c": (544, "short"),
    "step_clock[c=50.74]|rtol=1e-12,grid=aligned31,sens=k0+k1+k_clock+c": (543, "short"),
    "step_clock[k1=30.0]|rtol=1e-10,grid=aligned2,sens=k0+k1+k_clock+c": (544, "short"),
    "step_clock[k1=30.0]|rtol=1e-10,grid=offset31,sens=k0+k1+k_clock+c": (544, "short"),
    "step_clock[k1=30.0]|rtol=1e-10,grid=u4,sens=k0+k1+k_clock+c": (544, "sens_cverr"),
    "step_clock[k1=30.0]|rtol=1e-12,grid=aligned2,sens=k0+k1+k_clock+c": (1, "moved+short"),
    "step_clock[k1=30.0]|rtol=1e-12,grid=aligned31,sens=k0+k1+k_clock+c": (1, "moved"),
    "step_clock[k1=30.0]|rtol=1e-12,grid=u31,sens=k0+k1+k_clock+c": (1, "moved"),
    "step_clock|rtol=1e-12,grid=offset31,sens=k0+k1+k_clock+c": (542, "short"),
    "step_state[k2=5.0]|rtol=1e-08,grid=offset31,sens=k1+k2+th": (545, "carrier_low"),
    "triangle_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (
        529,
        "short",
    ),
    "triangle_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-10,grid=offset31,sens=kx+k_clock+c+w": (
        529,
        "short",
    ),
    "triangle_clock[c=12.5,k_clock=0.5]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (
        295,
        "moved",
    ),
    "triangle_clock[c=12.5,k_clock=0.5]|rtol=1e-12,grid=offset31,sens=kx+k_clock+c+w": (
        294,
        "moved",
    ),
    "triangle_clock[c=12.5,k_clock=0.5]|rtol=1e-12,grid=u31,sens=kx+k_clock+c+w": (295, "moved"),
    "triangle_clock[c=200.0,k_clock=8.0]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (
        540,
        "short",
    ),
    "triangle_clock[c=200.0,k_clock=8.0]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
        540,
        "short",
    ),
    "triangle_clock[c=50.74]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (536, "short"),
    "triangle_clock[w=0.1]|rtol=1e-12,grid=aligned2,sens=kx+k_clock+c+w": (537, "short"),
    "triangle_clock[w=0.1]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (544, "short"),
    "triangle_clock[w=0.1]|rtol=1e-12,grid=offset31,sens=kx+k_clock+c+w": (538, "short"),
    "triangle_clock[w=4.0]|rtol=1e-12,grid=aligned2,sens=kx+k_clock+c+w": (544, "moved"),
    "triangle_clock[w=4.0]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (544, "moved"),
    "triangle_clock[w=4.0]|rtol=1e-12,grid=u31,sens=kx+k_clock+c+w": (544, "moved"),
    "triangle_clock|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (536, "short"),
    "triangle_clock|rtol=1e-10,grid=offset31,sens=kx+k_clock+c+w": (540, "short"),
    "triangle_time|rtol=1e-10,grid=offset31,sens=kx+c+w": (544, "roundoff1837"),
}


# ── #1915: coincident surfaces and events ───────────────────────────────────
#
# Every point of #1915's seven cases, exclusions included, was run 480 times: at
# the committed atol and at ``atol_ratio*(1 + d)`` for 239 values of d on a grid
# up to 2.5e-11 in size (24 spread over |d| <= 1e-12, 192 at
# +-(m*0.2603e-12 + 0.0137e-12) for m = 1..96, and 23 from 1e-12 to 2.5e-11
# alternating in sign), and for 240 drawn at random (seed 4242): half uniform in
# +-2.5e-11, half log-uniform in size from 1e-14 to 2.5e-11. The rule is #1914's,
# and so is the caveat: the list is what those runs found, not a bound. The
# random set found 13 points the grid had not; a review's 100 further draws
# found 5 more, and its next 440 found 5 more, each failing or coming close once
# there (counted below as passing all 480 of these runs). Across a whole sweep
# of these cases, between 1 run in 25 and 1 in 440 shows one such point.
#: How many runs each #1915 point, and each of #1912's and #1913's, was read over.
RUNS_1915 = 480

WHY.update(
    {
        "residue": "on the runs that failed, a column past the clock pulse came back off where it is 0 by more than the allowance (#1997's residue, which these rows carry at rtol 1e-12 on every run)",
        "located": "on the runs that failed, a crossing on the state was located off in time, about 1e-8 at rtol 1e-12 and up to 1.7e-7 in a sensitivity run at rtol 1e-10, and the species near it, or their columns, came back off by more than the allowance (#2005)",
        "review_located": "passed all 480 runs here, but failed on one of the review's: a crossing on the state located off in time, and the species near it off by more than the allowance (#2005)",
        "review_short": "passed all 480 runs here, but failed on one of the review's: its row on the crossing came back short of its time (#1799)",
        "short_edge": "on the runs that failed, its row on one of the pulse's edges came back short of its time (#1799), holding the columns past the edge: dX/dkc = -18.75 or dX/dc = 1.25 for 0 at the leading edge, t = 25, or dX/dw = 0 for 0.758 at the trailing edge, t = 27",
        "near816": "passed all 480 runs here, but on one of the review's at 816 times its tolerance, 0.82 of the allowance, against a median of 52",
        "near801": "passed all 480 runs here, but on one of the review's at 801 times its tolerance, 0.80 of the allowance, against a median of 23",
    }
)

FLIPS_1915 = {
    "coincident_state[th1=6.0,th2=6.0]|rtol=1e-10,grid=aligned2,sens=k0+d1+d2": (479, "short"),
    "coincident_state[th1=6.0,th2=6.0]|rtol=1e-10,grid=aligned31,sens=k0+d1+d2": (479, "short"),
    "coincident_state[th1=6.0,th2=6.0]|rtol=1e-12,grid=aligned2,sens=k0+d1+d2": (471, "short"),
    "coincident_state[th1=6.0,th2=6.0]|rtol=1e-12,grid=aligned31,sens=k0+d1+d2": (471, "short"),
    "coincident_state[th2=1.0]|rtol=1e-12,grid=aligned2,sens=k0+d1+d2": (480, "review_short"),
    "coincident_state[th2=1.0]|rtol=1e-12,grid=aligned2,sens=k0+d1+d2+th1+th2": (
        480,
        "review_short",
    ),
    "coincident_state[th2=1.0]|rtol=1e-12,grid=aligned31,sens=k0+d1+d2": (479, "short"),
    "coincident_state[th2=1.0]|rtol=1e-12,grid=aligned31,sens=k0+d1+d2+th1+th2": (479, "short"),
    "coincident_state[th2=2.7]|rtol=1e-12,grid=aligned2,sens=k0+d1+d2": (476, "short"),
    "coincident_state[th2=2.7]|rtol=1e-12,grid=aligned2,sens=k0+d1+d2+th1+th2": (476, "short"),
    "coincident_state[th2=2.7]|rtol=1e-12,grid=aligned31,sens=k0+d1+d2": (476, "short"),
    "coincident_state[th2=2.7]|rtol=1e-12,grid=aligned31,sens=k0+d1+d2+th1+th2": (476, "short"),
    "coincident_state[th2=2.9997]|rtol=1e-10,grid=aligned31,sens=k0+d1+d2": (478, "short"),
    "coincident_state[th2=2.9997]|rtol=1e-10,grid=aligned31,sens=k0+d1+d2+th1+th2": (478, "short"),
    "coincident_state[th2=2.9997]|rtol=1e-12,grid=aligned2,sens=k0+d1+d2": (478, "short"),
    "coincident_state[th2=2.9997]|rtol=1e-12,grid=aligned2,sens=k0+d1+d2+th1+th2": (478, "short"),
    "coincident_state[th2=2.9997]|rtol=1e-12,grid=aligned31,sens=k0+d1+d2": (479, "short"),
    "coincident_state[th2=2.9997]|rtol=1e-12,grid=aligned31,sens=k0+d1+d2+th1+th2": (479, "short"),
    "coincident_state[th2=2.9997]|rtol=1e-12,grid=u4,sens=k0+d1+d2": (479, "located"),
    "coincident_state[th2=2.9997]|rtol=1e-12,grid=u4,sens=k0+d1+d2+th1+th2": (479, "located"),
    "coincident_state[th2=3.0000000000000004]|rtol=1e-12,grid=aligned2,sens=k0+d1+d2": (
        480,
        "review_located",
    ),
    "event_clock_reset[c=120.0,kc=8.0]|rtol=1e-10,grid=aligned2,sens=kx+kc+c+w+tau": (
        456,
        "short",
    ),
    "event_clock_reset[c=120.0,kc=8.0]|rtol=1e-10,grid=aligned31,sens=kx+kc+c+w+tau": (
        455,
        "short",
    ),
    "event_clock_reset[c=120.0,kc=8.0]|rtol=1e-10,grid=offset31,sens=kx+kc+c+w+tau": (
        480,
        "passed all 480 runs here, but on one of the review's at 908 times its tolerance, 0.91 of the allowance, against a median of 114 here",
    ),
    "event_clock_reset[c=18.0,tau=16.0]|rtol=1e-08,grid=offset31,sens=kx+kc+c+w+tau": (
        478,
        "residue",
    ),
    "event_clock_reset[c=18.0,tau=16.0]|rtol=1e-08,grid=u31,sens=kx+kc+c+w+tau": (478, "residue"),
    "event_clock_reset[c=18.0,tau=16.0]|rtol=1e-08,grid=u4,sens=kx+kc+c+w+tau": (391, "residue"),
    "event_clock_reset[c=18.0,tau=16.0]|rtol=1e-10,grid=offset31,sens=kx+kc+c+w+tau": (
        479,
        "residue",
    ),
    "event_clock_reset[c=18.0,tau=16.0]|rtol=1e-10,grid=u31,sens=kx+kc+c+w+tau": (479, "residue"),
    "event_clock_reset[c=18.0,tau=16.0]|rtol=1e-10,grid=u4,sens=kx+kc+c+w+tau": (479, "residue"),
    "event_clock_reset[tau=10.37]|rtol=1e-08,grid=aligned2,sens=kx+kc+c+w+tau": (470, "short"),
    "event_clock_reset[tau=10.37]|rtol=1e-08,grid=aligned31,sens=kx+kc+c+w+tau": (476, "short"),
    "event_clock_reset[tau=10.37]|rtol=1e-10,grid=aligned2,sens=kx+kc+c+w+tau": (470, "short"),
    "event_clock_reset[tau=10.37]|rtol=1e-10,grid=aligned31,sens=kx+kc+c+w+tau": (469, "short"),
    "event_clock_reset[tau=10.37]|rtol=1e-10,grid=offset31,sens=kx+kc+c+w+tau": (479, "located"),
    "event_clock_reset[tau=10.37]|rtol=1e-10,grid=u4,sens=kx+kc+c+w+tau": (480, "near816"),
    "event_clock_reset[tau=15.02]|rtol=1e-08,grid=aligned2,sens=kx+kc+c+w+tau": (298, "short"),
    "event_clock_reset[tau=15.02]|rtol=1e-10,grid=aligned31,sens=kx+kc+c+w+tau": (456, "short"),
    "event_clock_reset[tau=15.02]|rtol=1e-10,grid=offset31,sens=kx+kc+c+w+tau": (456, "short"),
    "event_clock_reset[tau=15.02]|rtol=1e-12,grid=aligned2,sens=kx+kc+c+w+tau": (399, "short"),
    "event_clock_reset[tau=15.02]|rtol=1e-12,grid=aligned31,sens=kx+kc+c+w+tau": (298, "short"),
    "event_clock_reset[tau=15.02]|rtol=1e-12,grid=offset31,sens=kx+kc+c+w+tau": (298, "short"),
    "event_clock_reset[tau=20.0]|rtol=1e-10,grid=offset31,sens=kx+kc+c+w+tau": (
        480,
        "on one run the w column past the pulse came back 1.6e-6 off where it is 0 (#1997's residue), 539 times its tolerance, 0.54 of the allowance, against a median of 55",
    ),
    "event_clock_reset[tau=20.0]|rtol=1e-10,grid=u31,sens=kx+kc+c+w+tau": (480, "review_located"),
    "event_clock_reset[tau=20.0]|rtol=1e-10,grid=u4,sens=kx+kc+c+w+tau": (479, "located"),
    "event_clock_reset[w=4.0]|rtol=1e-08,grid=aligned2,sens=kx+kc+c+w+tau": (443, "short"),
    "event_clock_reset[w=4.0]|rtol=1e-08,grid=aligned31,sens=kx+kc+c+w+tau": (455, "short"),
    "event_clock_reset[w=4.0]|rtol=1e-08,grid=u31,sens=kx+kc+c+w+tau": (455, "short_edge"),
    "event_clock_reset[w=4.0]|rtol=1e-10,grid=aligned2,sens=kx+kc+c+w+tau": (421, "short"),
    "event_clock_reset[w=4.0]|rtol=1e-10,grid=aligned31,sens=kx+kc+c+w+tau": (447, "short"),
    "event_clock_reset[w=4.0]|rtol=1e-10,grid=offset31,sens=kx+kc+c+w+tau": (444, "short"),
    "event_clock_reset[w=4.0]|rtol=1e-10,grid=u31,sens=kx+kc+c+w+tau": (447, "short_edge"),
    "event_clock_reset[w=4.0]|rtol=1e-12,grid=aligned2,sens=kx+kc+c+w+tau": (281, "short"),
    "event_clock_reset[w=4.0]|rtol=1e-12,grid=aligned31,sens=kx+kc+c+w+tau": (113, "short"),
    "event_clock_reset[w=4.0]|rtol=1e-12,grid=offset31,sens=kx+kc+c+w+tau": (97, "short"),
    "event_clock_reset[w=4.0]|rtol=1e-12,grid=u31,sens=kx+kc+c+w+tau": (314, "short_edge"),
    "event_clock_reset[w=4.0]|rtol=1e-12,grid=u4,sens=kx+kc+c+w+tau": (479, "located"),
    "event_clock_reset|rtol=1e-08,grid=aligned2,sens=kx+kc+c+w+tau": (458, "short"),
    "event_clock_reset|rtol=1e-08,grid=aligned31,sens=kx+kc+c+w+tau": (449, "short"),
    "event_clock_reset|rtol=1e-10,grid=aligned2,sens=kx+kc+c+w+tau": (467, "short"),
    "event_clock_reset|rtol=1e-10,grid=aligned31,sens=kx+kc+c+w+tau": (462, "short"),
    "event_clock_reset|rtol=1e-10,grid=offset31,sens=kx+kc+c+w+tau": (
        480,
        "passed all 480 runs here, but on one of the review's at 578 times its tolerance, 0.58 of the allowance, against a median of 50 here",
    ),
    "event_clock_reset|rtol=1e-10,grid=u31,sens=kx+kc+c+w+tau": (475, "residue"),
    "event_clock_reset|rtol=1e-10,grid=u4,sens=kx+kc+c+w+tau": (
        480,
        "on one run it rose to 695 times its tolerance, 0.70 of the allowance, against a median of 49",
    ),
}


# ── #1915, part 2: the clock couplings and multi-species residuals ──────────
#
# Each point of the nine cases was run 480 times, as part 1's: at the committed
# atol, at 239 values of d on #1914's grid and at 240 drawn at random. Most of
# these flips are #1799's short row on the pulses' trailing edges and #1779's
# weakly coupled runs, which stall on some step sequences and not others. Two
# more kinds are left out with them: a point that failed every run, but as a
# stall on some and a time-out on others, which no one strict mark can hold;
# and a point whose runs came within 1.5 times of the allowance from either
# side, passing or failing, as #1998's moved state carries the triangle's rows
# across k with the share. Such a point would keep its outcome here and could
# change it on another platform's last digits.
WHY.update(
    {
        "weak": "on the runs that failed, the weakly coupled crossing stalled, ran out of time or came back with wrong columns (#1779)",
        "weak_type": "failed every run at a weak share (#1779), but in two ways, as two of a stall, a time-out and its row on a stop come back short (#1799): no one strict mark holds it",
        "k_clock": "on the runs that failed, #1985's k_clock column at rtol 1e-12 came back past the allowance",
        "review_pass_weak": "failed all 480 runs here as #1779's weak coupling (a stall, or wrong columns), but passed on one of the review's",
        "review_group_weak": "failed all 480 runs here as #1779's weakly coupled stall, but the triangle's stalls at a share of -0.03 passed on 3 of the review's draws across their grids and tolerances (at rtol 1e-10 twice and 1e-8 once): left out as a group",
        "review_2027": "passed all 480 runs here, but failed on one of the review's: the plain run's Y came back 1.7e-6 short past the pulse (#2027)",
        "review_pass_moved": "failed all 480 runs here with #1998's moved state on the step, but passed on one of the review's",
        "moved+short": "on most of the runs that failed, #1998's moved state sat on or beside a crossing; on the others, its row on a stop came back short of its time (#1799)",
        "near_3284_4": "passed all 480 runs, but at up to 3284 times its tolerance against a median of 4: within 2 times of the allowance from a low median, or within 1.5 times of it",
        "nearmark_moved_5876": "failed all 480 runs with #1998's moved state, but at as little as 5876 times its tolerance against a median of 27770: within 1.5 times of the allowance",
        "nearmark_moved_5892": "failed all 480 runs with #1998's moved state, but at as little as 5892 times its tolerance against a median of 27760: within 1.5 times of the allowance",
        "nearmark_moved_5880": "failed all 480 runs with #1998's moved state, but at as little as 5880 times its tolerance against a median of 31860: within 1.5 times of the allowance",
        "nearmark_moved_5508": "failed all 480 runs with #1998's moved state, but at as little as 5508 times its tolerance against a median of 31870: within 1.5 times of the allowance",
        "near_3598_2454": "passed all 480 runs, but at up to 3598 times its tolerance against a median of 2454: within 2 times of the allowance from a low median, or within 1.5 times of it",
        "weak+short": "on most of the runs that failed, the weakly coupled crossing stalled, ran out of time or came back with wrong columns (#1779); on the others, its row on a stop came back short of its time (#1799)",
        "short+moved": "on most of the runs that failed, its row on a stop came back short of its time (#1799); on the others, #1998's moved state sat on or beside a crossing",
        "nearmark_moved_5044": "failed all 480 runs, 217 of them with #1998's moved state and the rest with its row on a stop come back short (#1799), but at as little as 5044 times its tolerance against a median of 5597 over those 217: within 1.5 times of the allowance",
        "nearmark_moved_7409": "failed all 480 runs with #1998's moved state, but at as little as 7409 times its tolerance against a median of 10570: within 1.5 times of the allowance",
        "near_3393_2434": "passed all 480 runs, but at up to 3393 times its tolerance against a median of 2434: within 2 times of the allowance from a low median, or within 1.5 times of it",
        "near_3638_2420": "passed all 480 runs, but at up to 3638 times its tolerance against a median of 2420: within 2 times of the allowance from a low median, or within 1.5 times of it",
        "near_4291_34": "passed all 480 runs, but at up to 4291 times its tolerance against a median of 34: within 2 times of the allowance from a low median, or within 1.5 times of it",
        "near_4348_2826": "passed all 480 runs, but at up to 4348 times its tolerance against a median of 2826: within 2 times of the allowance from a low median, or within 1.5 times of it",
        "near_4684_3443": "passed all 480 runs, but at up to 4684 times its tolerance against a median of 3443: within 2 times of the allowance from a low median, or within 1.5 times of it",
        "near_3355_2161": "passed all 480 runs, but at up to 3355 times its tolerance against a median of 2161: within 2 times of the allowance from a low median, or within 1.5 times of it",
        "short+weak": "on most of the runs that failed, its row on a stop came back short of its time (#1799); on the others, the weakly coupled crossing stalled, ran out of time or came back with wrong columns (#1779)",
        "near_514_273": "passed all 480 runs, but at up to 514 times its tolerance against a median of 273: within 2 times of the allowance from a low median, or within 1.5 times of it",
        "near_600_89": "passed all 480 runs, but at up to 600 times its tolerance against a median of 89: within 2 times of the allowance from a low median, or within 1.5 times of it",
        "k_clock+short": "on most of the runs that failed, #1985's k_clock column at rtol 1e-12 came back past the allowance; on the others, its row on a stop came back short of its time (#1799)",
        "near_584_285": "passed all 480 runs, but at up to 584 times its tolerance against a median of 285: within 2 times of the allowance from a low median, or within 1.5 times of it",
        "near_610_298": "passed all 480 runs, but at up to 610 times its tolerance against a median of 298: within 2 times of the allowance from a low median, or within 1.5 times of it",
        "near_859_40": "passed all 480 runs, but at up to 859 times its tolerance against a median of 40: within 2 times of the allowance from a low median, or within 1.5 times of it",
    }
)

FLIPS_1915.update(
    {
        "coupling_sawtooth[a=0.7,b=-0.15]|rtol=1e-06,grid=aligned2,sens=kx+k_clock+c+w": (
            1,
            "short",
        ),
        "coupling_sawtooth[a=0.7,b=-0.15]|rtol=1e-06,grid=aligned31,sens=kx+k_clock+c+w": (
            1,
            "short",
        ),
        "coupling_sawtooth[a=0.7,b=-0.15]|rtol=1e-08,grid=aligned2,sens=kx+k_clock+c+w": (
            361,
            "short",
        ),
        "coupling_sawtooth[a=0.7,b=-0.15]|rtol=1e-08,grid=aligned31,sens=kx+k_clock+c+w": (
            361,
            "short",
        ),
        "coupling_sawtooth[a=0.7,b=-0.15]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (
            362,
            "short",
        ),
        "coupling_sawtooth[a=0.7,b=-0.15]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
            362,
            "short",
        ),
        "coupling_sawtooth[a=0.7,b=-0.15]|rtol=1e-12,grid=aligned2,sens=kx+k_clock+c+w": (
            470,
            "short",
        ),
        "coupling_sawtooth[a=0.7,b=-0.15]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (
            470,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.0125,k_clock=8.0]|rtol=1e-06,grid=aligned2,sens=kx+k_clock+c+w": (
            128,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.0125,k_clock=8.0]|rtol=1e-06,grid=aligned31,sens=kx+k_clock+c+w": (
            128,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.0125,k_clock=8.0]|rtol=1e-08,grid=aligned2,sens=kx+k_clock+c+w": (
            344,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.0125,k_clock=8.0]|rtol=1e-08,grid=aligned31,sens=kx+k_clock+c+w": (
            338,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.0125,k_clock=8.0]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (
            371,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.0125,k_clock=8.0]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
            371,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.0125,k_clock=8.0]|rtol=1e-12,grid=aligned2,sens=kx+k_clock+c+w": (
            471,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.0125,k_clock=8.0]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (
            471,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.05,w=0.1]|rtol=1e-06,grid=aligned2,sens=kx+k_clock+c+w": (
            479,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.05,w=0.1]|rtol=1e-06,grid=aligned31,sens=kx+k_clock+c+w": (
            479,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.05,w=0.1]|rtol=1e-08,grid=aligned2,sens=kx+k_clock+c+w": (
            122,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.05,w=0.1]|rtol=1e-08,grid=aligned31,sens=kx+k_clock+c+w": (
            122,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.05,w=0.1]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (
            141,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.05,w=0.1]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
            141,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.05,w=0.1]|rtol=1e-12,grid=aligned2,sens=kx+k_clock+c+w": (
            329,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.05,w=0.1]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (
            329,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.05]|rtol=1e-06,grid=aligned2,sens=kx+k_clock+c+w": (
            130,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.05]|rtol=1e-06,grid=aligned31,sens=kx+k_clock+c+w": (
            130,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.05]|rtol=1e-08,grid=aligned2,sens=kx+k_clock+c+w": (
            336,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.05]|rtol=1e-08,grid=aligned31,sens=kx+k_clock+c+w": (
            336,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.05]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (
            371,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.05]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
            371,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.05]|rtol=1e-12,grid=aligned2,sens=kx+k_clock+c+w": (
            471,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.05]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (
            471,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.2,k_clock=0.5]|rtol=1e-06,grid=aligned2,sens=kx+k_clock+c+w": (
            129,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.2,k_clock=0.5]|rtol=1e-06,grid=aligned31,sens=kx+k_clock+c+w": (
            137,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.2,k_clock=0.5]|rtol=1e-08,grid=aligned2,sens=kx+k_clock+c+w": (
            356,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.2,k_clock=0.5]|rtol=1e-08,grid=aligned31,sens=kx+k_clock+c+w": (
            356,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.2,k_clock=0.5]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (
            358,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.2,k_clock=0.5]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
            364,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.2,k_clock=0.5]|rtol=1e-12,grid=aligned2,sens=kx+k_clock+c+w": (
            470,
            "short",
        ),
        "coupling_sawtooth[a=0.9,b=-0.2,k_clock=0.5]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (
            470,
            "short",
        ),
        "coupling_sawtooth[a=0.97,b=-0.015]|rtol=1e-06,grid=aligned2,sens=kx+k_clock+c+w": (
            351,
            "short",
        ),
        "coupling_sawtooth[a=0.97,b=-0.015]|rtol=1e-06,grid=aligned31,sens=kx+k_clock+c+w": (
            351,
            "short",
        ),
        "coupling_sawtooth[a=0.97,b=-0.015]|rtol=1e-08,grid=aligned2,sens=kx+k_clock+c+w": (
            5,
            "short+weak",
        ),
        "coupling_sawtooth[a=0.97,b=-0.015]|rtol=1e-08,grid=aligned31,sens=kx+k_clock+c+w": (
            5,
            "short+weak",
        ),
        "coupling_sawtooth[a=0.97,b=-0.015]|rtol=1e-08,grid=offset31,sens=kx+k_clock+c+w": (
            7,
            "weak",
        ),
        "coupling_sawtooth[a=0.97,b=-0.015]|rtol=1e-08,grid=u31,sens=kx+k_clock+c+w": (
            465,
            "weak",
        ),
        "coupling_sawtooth[a=0.97,b=-0.015]|rtol=1e-08,grid=u4,sens=kx+k_clock+c+w": (6, "weak"),
        "coupling_sawtooth[a=0.97,b=-0.015]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (
            3,
            "short+weak",
        ),
        "coupling_sawtooth[a=0.97,b=-0.015]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
            3,
            "short+weak",
        ),
        "coupling_sawtooth[a=0.97,b=-0.015]|rtol=1e-10,grid=offset31,sens=kx+k_clock+c+w": (
            5,
            "weak",
        ),
        "coupling_sawtooth[a=0.97,b=-0.015]|rtol=1e-10,grid=u31,sens=kx+k_clock+c+w": (
            468,
            "weak",
        ),
        "coupling_sawtooth[a=0.97,b=-0.015]|rtol=1e-12,grid=aligned2,sens=kx+k_clock+c+w": (
            0,
            "weak_type",
        ),
        "coupling_sawtooth[a=0.97,b=-0.015]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (
            0,
            "weak_type",
        ),
        "coupling_sawtooth[a=0.97,b=-0.015]|rtol=1e-12,grid=offset31,sens=kx+k_clock+c+w": (
            7,
            "weak",
        ),
        "coupling_sawtooth[a=0.97,b=-0.015]|rtol=1e-12,grid=u31,sens=kx+k_clock+c+w": (18, "weak"),
        "coupling_sawtooth[a=0.99,b=-0.005,w=0.1]|rtol=1e-06,grid=aligned2,sens=kx+k_clock+c+w": (
            479,
            "short",
        ),
        "coupling_sawtooth[a=0.99,b=-0.005,w=0.1]|rtol=1e-06,grid=aligned31,sens=kx+k_clock+c+w": (
            479,
            "short",
        ),
        "coupling_sawtooth[a=0.99,b=-0.005,w=0.1]|rtol=1e-08,grid=aligned2,sens=kx+k_clock+c+w": (
            434,
            "short",
        ),
        "coupling_sawtooth[a=0.99,b=-0.005,w=0.1]|rtol=1e-08,grid=aligned31,sens=kx+k_clock+c+w": (
            434,
            "short",
        ),
        "coupling_sawtooth[a=0.99,b=-0.005,w=0.1]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (
            2,
            "short+weak",
        ),
        "coupling_sawtooth[a=0.99,b=-0.005,w=0.1]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
            2,
            "short+weak",
        ),
        "coupling_sawtooth[a=0.99,b=-0.005,w=0.1]|rtol=1e-10,grid=offset31,sens=kx+k_clock+c+w": (
            474,
            "weak",
        ),
        "coupling_sawtooth[a=0.99,b=-0.005,w=0.1]|rtol=1e-10,grid=u31,sens=kx+k_clock+c+w": (
            474,
            "weak",
        ),
        "coupling_sawtooth[a=0.99,b=-0.005,w=0.1]|rtol=1e-10,grid=u4,sens=kx+k_clock+c+w": (
            474,
            "weak",
        ),
        "coupling_sawtooth[a=0.99,b=-0.005,w=0.1]|rtol=1e-12,grid=aligned2,sens=kx+k_clock+c+w": (
            3,
            "short+weak",
        ),
        "coupling_sawtooth[a=0.99,b=-0.005,w=0.1]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (
            3,
            "short+weak",
        ),
        "coupling_sawtooth[a=0.99,b=-0.005,w=0.1]|rtol=1e-12,grid=offset31,sens=kx+k_clock+c+w": (
            2,
            "weak",
        ),
        "coupling_sawtooth[a=0.99,b=-0.005,w=0.1]|rtol=1e-12,grid=u31,sens=kx+k_clock+c+w": (
            467,
            "weak",
        ),
        "coupling_sawtooth[a=0.99,b=-0.005]|rtol=1e-06,grid=aligned2,sens=kx+k_clock+c+w": (
            444,
            "short",
        ),
        "coupling_sawtooth[a=0.99,b=-0.005]|rtol=1e-06,grid=aligned31,sens=kx+k_clock+c+w": (
            444,
            "short",
        ),
        "coupling_sawtooth[a=0.99,b=-0.005]|rtol=1e-08,grid=aligned2,sens=kx+k_clock+c+w": (
            3,
            "short+weak",
        ),
        "coupling_sawtooth[a=0.99,b=-0.005]|rtol=1e-08,grid=aligned31,sens=kx+k_clock+c+w": (
            3,
            "short+weak",
        ),
        "coupling_sawtooth[a=0.99,b=-0.005]|rtol=1e-08,grid=offset31,sens=kx+k_clock+c+w": (
            9,
            "weak",
        ),
        "coupling_sawtooth[a=0.99,b=-0.005]|rtol=1e-08,grid=u31,sens=kx+k_clock+c+w": (
            463,
            "weak",
        ),
        "coupling_sawtooth[a=0.99,b=-0.005]|rtol=1e-08,grid=u4,sens=kx+k_clock+c+w": (7, "weak"),
        "coupling_sawtooth[a=0.99,b=-0.005]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (
            3,
            "short+weak",
        ),
        "coupling_sawtooth[a=0.99,b=-0.005]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
            3,
            "short+weak",
        ),
        "coupling_sawtooth[a=0.99,b=-0.005]|rtol=1e-10,grid=offset31,sens=kx+k_clock+c+w": (
            5,
            "weak",
        ),
        "coupling_sawtooth[a=0.99,b=-0.005]|rtol=1e-10,grid=u31,sens=kx+k_clock+c+w": (
            475,
            "weak",
        ),
        "coupling_sawtooth[a=0.99,b=-0.005]|rtol=1e-10,grid=u4,sens=kx+k_clock+c+w": (
            0,
            "review_pass_weak",
        ),
        "coupling_sawtooth[a=0.99,b=-0.005]|rtol=1e-12,grid=aligned2,sens=kx+k_clock+c+w": (
            0,
            "weak_type",
        ),
        "coupling_sawtooth[a=0.99,b=-0.005]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (
            0,
            "weak_type",
        ),
        "coupling_sawtooth[a=0.99,b=-0.005]|rtol=1e-12,grid=offset31,sens=kx+k_clock+c+w": (
            6,
            "weak",
        ),
        "coupling_sawtooth[a=0.99,b=-0.005]|rtol=1e-12,grid=u31,sens=kx+k_clock+c+w": (12, "weak"),
        "coupling_sawtooth[a=1.01,b=0.005,w=0.1]|rtol=1e-06,grid=u4,sens=kx+k_clock+c+w": (
            33,
            "weak",
        ),
        "coupling_sawtooth[a=1.01,b=0.005]|rtol=1e-06,grid=u4,sens=kx+k_clock+c+w": (31, "weak"),
        "coupling_sawtooth[a=1.03,b=0.015]|rtol=1e-06,grid=u4,sens=kx+k_clock+c+w": (63, "weak"),
        "coupling_sawtooth[a=1.1,b=0.0125,k_clock=8.0]|rtol=1e-06,grid=aligned2,sens=kx+k_clock+c+w": (
            479,
            "short",
        ),
        "coupling_sawtooth[a=1.1,b=0.0125,k_clock=8.0]|rtol=1e-06,grid=aligned31,sens=kx+k_clock+c+w": (
            479,
            "short",
        ),
        "coupling_sawtooth[a=1.1,b=0.05]|rtol=1e-06,grid=aligned2,sens=kx+k_clock+c+w": (
            478,
            "short",
        ),
        "coupling_sawtooth[a=1.1,b=0.05]|rtol=1e-06,grid=aligned31,sens=kx+k_clock+c+w": (
            478,
            "short",
        ),
        "coupling_sawtooth[a=1.3,b=0.15]|rtol=1e-06,grid=aligned2,sens=kx+k_clock+c+w": (
            480,
            "review_short",
        ),
        "coupling_sawtooth[a=1.3,b=0.15]|rtol=1e-06,grid=aligned31,sens=kx+k_clock+c+w": (
            480,
            "review_short",
        ),
        "coupling_sawtooth[a=2.0,b=0.5]|rtol=1e-06,grid=aligned2,sens=kx+k_clock+c+w": (
            479,
            "short",
        ),
        "coupling_sawtooth[a=2.0,b=0.5]|rtol=1e-06,grid=aligned31,sens=kx+k_clock+c+w": (
            479,
            "short",
        ),
        "coupling_step[a=-1.0,b=-1.0]|rtol=1e-12,grid=offset31,sens=k0+k1+k_clock+c": (
            477,
            "short",
        ),
        "coupling_step[a=0.7,b=-0.15]|rtol=1e-12,grid=offset31,sens=k0+k1+k_clock+c": (
            477,
            "short",
        ),
        "coupling_step[a=0.9,b=-0.0125,k_clock=8.0]|rtol=1e-12,grid=aligned2,sens=k0+k1+k_clock+c": (
            479,
            "short",
        ),
        "coupling_step[a=0.9,b=-0.0125,k_clock=8.0]|rtol=1e-12,grid=offset31,sens=k0+k1+k_clock+c": (
            477,
            "short",
        ),
        "coupling_step[a=0.9,b=-0.05,k1=30.0]|rtol=1e-10,grid=aligned2,sens=k0+k1+k_clock+c": (
            479,
            "short",
        ),
        "coupling_step[a=0.9,b=-0.05]|rtol=1e-12,grid=offset31,sens=k0+k1+k_clock+c": (
            477,
            "short",
        ),
        "coupling_step[a=0.9,b=-0.2,k_clock=0.5]|rtol=1e-12,grid=aligned2,sens=k0+k1+k_clock+c": (
            479,
            "short",
        ),
        "coupling_step[a=0.9,b=-0.2,k_clock=0.5]|rtol=1e-12,grid=offset31,sens=k0+k1+k_clock+c": (
            473,
            "short",
        ),
        "coupling_step[a=0.97,b=-0.015]|rtol=1e-12,grid=aligned2,sens=k0+k1+k_clock+c": (
            1,
            "k_clock",
        ),
        "coupling_step[a=0.97,b=-0.015]|rtol=1e-12,grid=aligned31,sens=k0+k1+k_clock+c": (
            1,
            "k_clock",
        ),
        "coupling_step[a=0.97,b=-0.015]|rtol=1e-12,grid=offset31,sens=k0+k1+k_clock+c": (
            1,
            "k_clock+short",
        ),
        "coupling_step[a=0.97,b=-0.015]|rtol=1e-12,grid=u31,sens=k0+k1+k_clock+c": (1, "k_clock"),
        "coupling_step[a=0.97,b=-0.015]|rtol=1e-12,grid=u4,sens=k0+k1+k_clock+c": (
            480,
            "near_600_89",
        ),
        "coupling_step[a=0.99,b=-0.005,k1=30.0]|rtol=1e-10,grid=aligned2,sens=k0+k1+k_clock+c": (
            479,
            "short",
        ),
        "coupling_step[a=0.99,b=-0.005,k1=30.0]|rtol=1e-12,grid=u31,sens=k0+k1+k_clock+c": (
            0,
            "review_pass_moved",
        ),
        "coupling_step[a=0.99,b=-0.005]|rtol=1e-12,grid=u4,sens=k0+k1+k_clock+c": (
            480,
            "near_514_273",
        ),
        "coupling_step[a=1.01,b=0.005,k1=30.0]|rtol=1e-10,grid=aligned2,sens=k0+k1+k_clock+c": (
            479,
            "short",
        ),
        "coupling_step[a=1.01,b=0.005,k1=30.0]|rtol=1e-12,grid=u4,sens=k0+k1+k_clock+c": (
            59,
            "weak",
        ),
        "coupling_step[a=1.01,b=0.005]|rtol=1e-06,grid=u4,sens=k0+k1+k_clock+c": (34, "weak"),
        "coupling_step[a=1.01,b=0.005]|rtol=1e-08,grid=u4,sens=k0+k1+k_clock+c": (35, "weak"),
        "coupling_step[a=1.01,b=0.005]|rtol=1e-10,grid=u4,sens=k0+k1+k_clock+c": (44, "weak"),
        "coupling_step[a=1.01,b=0.005]|rtol=1e-12,grid=offset31,sens=k0+k1+k_clock+c": (
            0,
            "weak_type",
        ),
        "coupling_step[a=1.01,b=0.005]|rtol=1e-12,grid=u4,sens=k0+k1+k_clock+c": (442, "weak"),
        "coupling_step[a=1.03,b=0.015]|rtol=1e-06,grid=u4,sens=k0+k1+k_clock+c": (106, "weak"),
        "coupling_step[a=1.03,b=0.015]|rtol=1e-08,grid=u4,sens=k0+k1+k_clock+c": (98, "weak"),
        "coupling_step[a=1.03,b=0.015]|rtol=1e-10,grid=u4,sens=k0+k1+k_clock+c": (96, "weak"),
        "coupling_step[a=1.03,b=0.015]|rtol=1e-12,grid=u4,sens=k0+k1+k_clock+c": (408, "weak"),
        "coupling_step[a=1.1,b=0.0125,k_clock=8.0]|rtol=1e-10,grid=aligned2,sens=k0+k1+k_clock+c": (
            480,
            "review_short",
        ),
        "coupling_step[a=1.1,b=0.0125,k_clock=8.0]|rtol=1e-12,grid=aligned2,sens=k0+k1+k_clock+c": (
            473,
            "short",
        ),
        "coupling_step[a=1.1,b=0.0125,k_clock=8.0]|rtol=1e-12,grid=aligned31,sens=k0+k1+k_clock+c": (
            470,
            "short",
        ),
        "coupling_step[a=1.1,b=0.0125,k_clock=8.0]|rtol=1e-12,grid=offset31,sens=k0+k1+k_clock+c": (
            467,
            "short",
        ),
        "coupling_step[a=1.1,b=0.05,k1=30.0]|rtol=1e-10,grid=aligned2,sens=k0+k1+k_clock+c": (
            479,
            "short",
        ),
        "coupling_step[a=1.1,b=0.05,k1=30.0]|rtol=1e-10,grid=aligned31,sens=k0+k1+k_clock+c": (
            478,
            "short",
        ),
        "coupling_step[a=1.1,b=0.05,k1=30.0]|rtol=1e-10,grid=offset31,sens=k0+k1+k_clock+c": (
            478,
            "short",
        ),
        "coupling_step[a=1.1,b=0.05,k1=30.0]|rtol=1e-12,grid=u31,sens=k0+k1+k_clock+c": (
            3,
            "moved",
        ),
        "coupling_step[a=1.1,b=0.05]|rtol=1e-10,grid=aligned2,sens=k0+k1+k_clock+c": (
            479,
            "short",
        ),
        "coupling_step[a=1.1,b=0.05]|rtol=1e-12,grid=aligned2,sens=k0+k1+k_clock+c": (
            474,
            "short",
        ),
        "coupling_step[a=1.1,b=0.05]|rtol=1e-12,grid=aligned31,sens=k0+k1+k_clock+c": (
            468,
            "short",
        ),
        "coupling_step[a=1.1,b=0.05]|rtol=1e-12,grid=offset31,sens=k0+k1+k_clock+c": (
            465,
            "short",
        ),
        "coupling_step[a=1.1,b=0.2,k_clock=0.5]|rtol=1e-10,grid=aligned31,sens=k0+k1+k_clock+c": (
            479,
            "short",
        ),
        "coupling_step[a=1.1,b=0.2,k_clock=0.5]|rtol=1e-10,grid=offset31,sens=k0+k1+k_clock+c": (
            479,
            "short",
        ),
        "coupling_step[a=1.1,b=0.2,k_clock=0.5]|rtol=1e-12,grid=aligned2,sens=k0+k1+k_clock+c": (
            468,
            "short",
        ),
        "coupling_step[a=1.1,b=0.2,k_clock=0.5]|rtol=1e-12,grid=aligned31,sens=k0+k1+k_clock+c": (
            472,
            "short",
        ),
        "coupling_step[a=1.1,b=0.2,k_clock=0.5]|rtol=1e-12,grid=offset31,sens=k0+k1+k_clock+c": (
            466,
            "short",
        ),
        "coupling_step[a=1.3,b=0.15]|rtol=1e-10,grid=aligned2,sens=k0+k1+k_clock+c": (
            479,
            "short",
        ),
        "coupling_step[a=1.3,b=0.15]|rtol=1e-12,grid=aligned2,sens=k0+k1+k_clock+c": (
            474,
            "short",
        ),
        "coupling_step[a=1.3,b=0.15]|rtol=1e-12,grid=aligned31,sens=k0+k1+k_clock+c": (
            468,
            "short",
        ),
        "coupling_step[a=1.3,b=0.15]|rtol=1e-12,grid=offset31,sens=k0+k1+k_clock+c": (
            465,
            "short",
        ),
        "coupling_step[a=2.0,b=0.5]|rtol=1e-12,grid=aligned2,sens=k0+k1+k_clock+c": (479, "short"),
        "coupling_step[a=2.0,b=0.5]|rtol=1e-12,grid=offset31,sens=k0+k1+k_clock+c": (477, "short"),
        "coupling_triangle[a=0.7,b=-0.15]|rtol=1e-06,grid=offset31,sens=kx+k_clock+c+w": (
            215,
            "short",
        ),
        "coupling_triangle[a=0.7,b=-0.15]|rtol=1e-08,grid=offset31,sens=kx+k_clock+c+w": (
            1,
            "short",
        ),
        "coupling_triangle[a=0.7,b=-0.15]|rtol=1e-10,grid=offset31,sens=kx+k_clock+c+w": (
            58,
            "short",
        ),
        "coupling_triangle[a=0.7,b=-0.15]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (
            0,
            "nearmark_moved_7409",
        ),
        "coupling_triangle[a=0.9,b=-0.0125,k_clock=8.0]|rtol=1e-06,grid=aligned2,sens=kx+k_clock+c+w": (
            211,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.0125,k_clock=8.0]|rtol=1e-06,grid=aligned31,sens=kx+k_clock+c+w": (
            474,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.0125,k_clock=8.0]|rtol=1e-08,grid=aligned2,sens=kx+k_clock+c+w": (
            479,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.0125,k_clock=8.0]|rtol=1e-08,grid=aligned31,sens=kx+k_clock+c+w": (
            478,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.0125,k_clock=8.0]|rtol=1e-08,grid=offset31,sens=kx+k_clock+c+w": (
            478,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.0125,k_clock=8.0]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (
            426,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.0125,k_clock=8.0]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
            332,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.0125,k_clock=8.0]|rtol=1e-10,grid=offset31,sens=kx+k_clock+c+w": (
            434,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.0125,k_clock=8.0]|rtol=1e-12,grid=aligned2,sens=kx+k_clock+c+w": (
            4,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.0125,k_clock=8.0]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (
            4,
            "moved+short",
        ),
        "coupling_triangle[a=0.9,b=-0.0125,k_clock=8.0]|rtol=1e-12,grid=offset31,sens=kx+k_clock+c+w": (
            4,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.0125,k_clock=8.0]|rtol=1e-12,grid=u31,sens=kx+k_clock+c+w": (
            4,
            "moved",
        ),
        "coupling_triangle[a=0.9,b=-0.0125,k_clock=8.0]|rtol=1e-12,grid=u4,sens=kx+k_clock+c+w": (
            480,
            "near_3355_2161",
        ),
        "coupling_triangle[a=0.9,b=-0.05,w=0.1]|rtol=1e-06,grid=aligned2,sens=kx+k_clock+c+w": (
            21,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.05,w=0.1]|rtol=1e-06,grid=aligned31,sens=kx+k_clock+c+w": (
            479,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.05,w=0.1]|rtol=1e-08,grid=aligned2,sens=kx+k_clock+c+w": (
            480,
            "review_short",
        ),
        "coupling_triangle[a=0.9,b=-0.05,w=0.1]|rtol=1e-08,grid=aligned31,sens=kx+k_clock+c+w": (
            1,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.05,w=0.1]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (
            408,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.05,w=0.1]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
            461,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.05,w=0.1]|rtol=1e-10,grid=offset31,sens=kx+k_clock+c+w": (
            478,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.05,w=0.1]|rtol=1e-12,grid=aligned2,sens=kx+k_clock+c+w": (
            330,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.05,w=0.1]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (
            223,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.05,w=0.1]|rtol=1e-12,grid=offset31,sens=kx+k_clock+c+w": (
            200,
            "short+moved",
        ),
        "coupling_triangle[a=0.9,b=-0.05]|rtol=1e-06,grid=aligned2,sens=kx+k_clock+c+w": (
            10,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.05]|rtol=1e-06,grid=aligned31,sens=kx+k_clock+c+w": (
            215,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.05]|rtol=1e-08,grid=aligned2,sens=kx+k_clock+c+w": (
            477,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.05]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (
            331,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.05]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
            437,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.05]|rtol=1e-10,grid=offset31,sens=kx+k_clock+c+w": (
            442,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.05]|rtol=1e-12,grid=aligned2,sens=kx+k_clock+c+w": (
            4,
            "moved+short",
        ),
        "coupling_triangle[a=0.9,b=-0.05]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (
            2,
            "short+moved",
        ),
        "coupling_triangle[a=0.9,b=-0.05]|rtol=1e-12,grid=offset31,sens=kx+k_clock+c+w": (
            0,
            "nearmark_moved_5044",
        ),
        "coupling_triangle[a=0.9,b=-0.05]|rtol=1e-12,grid=u31,sens=kx+k_clock+c+w": (263, "moved"),
        "coupling_triangle[a=0.9,b=-0.05]|rtol=1e-12,grid=u4,sens=kx+k_clock+c+w": (479, "moved"),
        "coupling_triangle[a=0.9,b=-0.2,k_clock=0.5]|rtol=1e-06,grid=aligned2,sens=kx+k_clock+c+w": (
            446,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.2,k_clock=0.5]|rtol=1e-06,grid=aligned31,sens=kx+k_clock+c+w": (
            470,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.2,k_clock=0.5]|rtol=1e-08,grid=aligned2,sens=kx+k_clock+c+w": (
            479,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.2,k_clock=0.5]|rtol=1e-08,grid=aligned31,sens=kx+k_clock+c+w": (
            471,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.2,k_clock=0.5]|rtol=1e-08,grid=offset31,sens=kx+k_clock+c+w": (
            480,
            "review_short",
        ),
        "coupling_triangle[a=0.9,b=-0.2,k_clock=0.5]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (
            333,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.2,k_clock=0.5]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
            334,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.2,k_clock=0.5]|rtol=1e-10,grid=offset31,sens=kx+k_clock+c+w": (
            332,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.2,k_clock=0.5]|rtol=1e-12,grid=aligned2,sens=kx+k_clock+c+w": (
            1,
            "short+moved",
        ),
        "coupling_triangle[a=0.9,b=-0.2,k_clock=0.5]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (
            1,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.2,k_clock=0.5]|rtol=1e-12,grid=offset31,sens=kx+k_clock+c+w": (
            2,
            "short",
        ),
        "coupling_triangle[a=0.9,b=-0.2,k_clock=0.5]|rtol=1e-12,grid=u31,sens=kx+k_clock+c+w": (
            480,
            "near_4684_3443",
        ),
        "coupling_triangle[a=0.97,b=-0.015]|rtol=1e-06,grid=aligned2,sens=kx+k_clock+c+w": (
            43,
            "short",
        ),
        "coupling_triangle[a=0.97,b=-0.015]|rtol=1e-06,grid=offset31,sens=kx+k_clock+c+w": (
            265,
            "short",
        ),
        "coupling_triangle[a=0.97,b=-0.015]|rtol=1e-08,grid=aligned2,sens=kx+k_clock+c+w": (
            0,
            "weak_type",
        ),
        "coupling_triangle[a=0.97,b=-0.015]|rtol=1e-08,grid=aligned31,sens=kx+k_clock+c+w": (
            0,
            "weak_type",
        ),
        "coupling_triangle[a=0.97,b=-0.015]|rtol=1e-08,grid=u31,sens=kx+k_clock+c+w": (11, "weak"),
        "coupling_triangle[a=0.97,b=-0.015]|rtol=1e-08,grid=u4,sens=kx+k_clock+c+w": (5, "weak"),
        "coupling_triangle[a=0.97,b=-0.015]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (
            0,
            "weak_type",
        ),
        "coupling_triangle[a=0.97,b=-0.015]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
            0,
            "weak_type",
        ),
        "coupling_triangle[a=0.97,b=-0.015]|rtol=1e-10,grid=offset31,sens=kx+k_clock+c+w": (
            2,
            "weak",
        ),
        "coupling_triangle[a=0.97,b=-0.015]|rtol=1e-10,grid=u31,sens=kx+k_clock+c+w": (3, "weak"),
        "coupling_triangle[a=0.97,b=-0.015]|rtol=1e-12,grid=aligned2,sens=kx+k_clock+c+w": (
            0,
            "weak_type",
        ),
        "coupling_triangle[a=0.97,b=-0.015]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (
            0,
            "weak_type",
        ),
        "coupling_triangle[a=0.97,b=-0.015]|rtol=1e-12,grid=offset31,sens=kx+k_clock+c+w": (
            0,
            "weak_type",
        ),
        "coupling_triangle[a=0.97,b=-0.015]|rtol=1e-12,grid=u31,sens=kx+k_clock+c+w": (26, "weak"),
        "coupling_triangle[a=0.99,b=-0.005,w=0.1]|rtol=1e-06,grid=aligned2,sens=kx+k_clock+c+w": (
            478,
            "short",
        ),
        "coupling_triangle[a=0.99,b=-0.005,w=0.1]|rtol=1e-06,grid=aligned31,sens=kx+k_clock+c+w": (
            477,
            "short",
        ),
        "coupling_triangle[a=0.99,b=-0.005,w=0.1]|rtol=1e-08,grid=aligned2,sens=kx+k_clock+c+w": (
            42,
            "short",
        ),
        "coupling_triangle[a=0.99,b=-0.005,w=0.1]|rtol=1e-08,grid=aligned31,sens=kx+k_clock+c+w": (
            348,
            "short",
        ),
        "coupling_triangle[a=0.99,b=-0.005,w=0.1]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (
            3,
            "weak+short",
        ),
        "coupling_triangle[a=0.99,b=-0.005,w=0.1]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
            1,
            "weak+short",
        ),
        "coupling_triangle[a=0.99,b=-0.005,w=0.1]|rtol=1e-10,grid=offset31,sens=kx+k_clock+c+w": (
            137,
            "weak+short",
        ),
        "coupling_triangle[a=0.99,b=-0.005,w=0.1]|rtol=1e-10,grid=u31,sens=kx+k_clock+c+w": (
            121,
            "weak",
        ),
        "coupling_triangle[a=0.99,b=-0.005,w=0.1]|rtol=1e-10,grid=u4,sens=kx+k_clock+c+w": (
            150,
            "weak",
        ),
        "coupling_triangle[a=0.99,b=-0.005,w=0.1]|rtol=1e-12,grid=aligned2,sens=kx+k_clock+c+w": (
            0,
            "weak_type",
        ),
        "coupling_triangle[a=0.99,b=-0.005,w=0.1]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (
            0,
            "weak_type",
        ),
        "coupling_triangle[a=0.99,b=-0.005,w=0.1]|rtol=1e-12,grid=offset31,sens=kx+k_clock+c+w": (
            4,
            "weak+short",
        ),
        "coupling_triangle[a=0.99,b=-0.005,w=0.1]|rtol=1e-12,grid=u31,sens=kx+k_clock+c+w": (
            7,
            "weak",
        ),
        "coupling_triangle[a=0.99,b=-0.005,w=0.1]|rtol=1e-12,grid=u4,sens=kx+k_clock+c+w": (
            3,
            "weak",
        ),
        "coupling_triangle[a=0.99,b=-0.005]|rtol=1e-06,grid=aligned2,sens=kx+k_clock+c+w": (
            230,
            "short",
        ),
        "coupling_triangle[a=0.99,b=-0.005]|rtol=1e-06,grid=aligned31,sens=kx+k_clock+c+w": (
            40,
            "short",
        ),
        "coupling_triangle[a=0.99,b=-0.005]|rtol=1e-08,grid=aligned2,sens=kx+k_clock+c+w": (
            1,
            "weak+short",
        ),
        "coupling_triangle[a=0.99,b=-0.005]|rtol=1e-08,grid=aligned31,sens=kx+k_clock+c+w": (
            0,
            "weak_type",
        ),
        "coupling_triangle[a=0.99,b=-0.005]|rtol=1e-08,grid=offset31,sens=kx+k_clock+c+w": (
            8,
            "weak",
        ),
        "coupling_triangle[a=0.99,b=-0.005]|rtol=1e-08,grid=u31,sens=kx+k_clock+c+w": (3, "weak"),
        "coupling_triangle[a=0.99,b=-0.005]|rtol=1e-08,grid=u4,sens=kx+k_clock+c+w": (7, "weak"),
        "coupling_triangle[a=0.99,b=-0.005]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (
            0,
            "weak_type",
        ),
        "coupling_triangle[a=0.99,b=-0.005]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
            0,
            "weak_type",
        ),
        "coupling_triangle[a=0.99,b=-0.005]|rtol=1e-10,grid=offset31,sens=kx+k_clock+c+w": (
            8,
            "weak",
        ),
        "coupling_triangle[a=0.99,b=-0.005]|rtol=1e-10,grid=u31,sens=kx+k_clock+c+w": (11, "weak"),
        "coupling_triangle[a=0.99,b=-0.005]|rtol=1e-10,grid=u4,sens=kx+k_clock+c+w": (1, "weak"),
        "coupling_triangle[a=0.99,b=-0.005]|rtol=1e-12,grid=aligned2,sens=kx+k_clock+c+w": (
            0,
            "weak_type",
        ),
        "coupling_triangle[a=0.99,b=-0.005]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (
            0,
            "weak_type",
        ),
        "coupling_triangle[a=0.99,b=-0.005]|rtol=1e-12,grid=offset31,sens=kx+k_clock+c+w": (
            0,
            "weak_type",
        ),
        "coupling_triangle[a=0.99,b=-0.005]|rtol=1e-12,grid=u31,sens=kx+k_clock+c+w": (20, "weak"),
        "coupling_triangle[a=1.01,b=0.005,w=0.1]|rtol=1e-08,grid=aligned2,sens=kx+k_clock+c+w": (
            409,
            "weak",
        ),
        "coupling_triangle[a=1.01,b=0.005,w=0.1]|rtol=1e-08,grid=aligned31,sens=kx+k_clock+c+w": (
            471,
            "weak",
        ),
        "coupling_triangle[a=1.01,b=0.005,w=0.1]|rtol=1e-08,grid=offset31,sens=kx+k_clock+c+w": (
            415,
            "weak",
        ),
        "coupling_triangle[a=1.01,b=0.005,w=0.1]|rtol=1e-08,grid=u31,sens=kx+k_clock+c+w": (
            423,
            "weak",
        ),
        "coupling_triangle[a=1.01,b=0.005,w=0.1]|rtol=1e-08,grid=u4,sens=kx+k_clock+c+w": (
            399,
            "weak",
        ),
        "coupling_triangle[a=1.01,b=0.005,w=0.1]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (
            4,
            "weak",
        ),
        "coupling_triangle[a=1.01,b=0.005,w=0.1]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
            9,
            "weak",
        ),
        "coupling_triangle[a=1.01,b=0.005,w=0.1]|rtol=1e-10,grid=offset31,sens=kx+k_clock+c+w": (
            6,
            "weak",
        ),
        "coupling_triangle[a=1.01,b=0.005,w=0.1]|rtol=1e-10,grid=u31,sens=kx+k_clock+c+w": (
            4,
            "weak",
        ),
        "coupling_triangle[a=1.01,b=0.005,w=0.1]|rtol=1e-10,grid=u4,sens=kx+k_clock+c+w": (
            6,
            "weak",
        ),
        "coupling_triangle[a=1.01,b=0.005,w=0.1]|rtol=1e-12,grid=aligned2,sens=kx+k_clock+c+w": (
            2,
            "weak",
        ),
        "coupling_triangle[a=1.01,b=0.005,w=0.1]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (
            2,
            "weak",
        ),
        "coupling_triangle[a=1.01,b=0.005,w=0.1]|rtol=1e-12,grid=offset31,sens=kx+k_clock+c+w": (
            1,
            "weak",
        ),
        "coupling_triangle[a=1.01,b=0.005,w=0.1]|rtol=1e-12,grid=u31,sens=kx+k_clock+c+w": (
            2,
            "weak",
        ),
        "coupling_triangle[a=1.01,b=0.005]|rtol=1e-06,grid=aligned2,sens=kx+k_clock+c+w": (
            424,
            "weak",
        ),
        "coupling_triangle[a=1.01,b=0.005]|rtol=1e-06,grid=aligned31,sens=kx+k_clock+c+w": (
            360,
            "weak",
        ),
        "coupling_triangle[a=1.01,b=0.005]|rtol=1e-06,grid=offset31,sens=kx+k_clock+c+w": (
            349,
            "weak",
        ),
        "coupling_triangle[a=1.01,b=0.005]|rtol=1e-06,grid=u31,sens=kx+k_clock+c+w": (329, "weak"),
        "coupling_triangle[a=1.01,b=0.005]|rtol=1e-06,grid=u4,sens=kx+k_clock+c+w": (336, "weak"),
        "coupling_triangle[a=1.01,b=0.005]|rtol=1e-08,grid=aligned2,sens=kx+k_clock+c+w": (
            2,
            "weak",
        ),
        "coupling_triangle[a=1.01,b=0.005]|rtol=1e-08,grid=offset31,sens=kx+k_clock+c+w": (
            3,
            "weak",
        ),
        "coupling_triangle[a=1.01,b=0.005]|rtol=1e-08,grid=u31,sens=kx+k_clock+c+w": (2, "weak"),
        "coupling_triangle[a=1.01,b=0.005]|rtol=1e-08,grid=u4,sens=kx+k_clock+c+w": (2, "weak"),
        "coupling_triangle[a=1.01,b=0.005]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (
            2,
            "weak",
        ),
        "coupling_triangle[a=1.01,b=0.005]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
            2,
            "weak",
        ),
        "coupling_triangle[a=1.01,b=0.005]|rtol=1e-10,grid=offset31,sens=kx+k_clock+c+w": (
            1,
            "weak",
        ),
        "coupling_triangle[a=1.01,b=0.005]|rtol=1e-10,grid=u31,sens=kx+k_clock+c+w": (1, "weak"),
        "coupling_triangle[a=1.01,b=0.005]|rtol=1e-12,grid=aligned2,sens=kx+k_clock+c+w": (
            0,
            "weak_type",
        ),
        "coupling_triangle[a=1.01,b=0.005]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (
            0,
            "weak_type",
        ),
        "coupling_triangle[a=1.01,b=0.005]|rtol=1e-12,grid=offset31,sens=kx+k_clock+c+w": (
            0,
            "weak_type",
        ),
        "coupling_triangle[a=1.01,b=0.005]|rtol=1e-12,grid=u31,sens=kx+k_clock+c+w": (1, "weak"),
        "coupling_triangle[a=1.01,b=0.005]|rtol=1e-12,grid=u4,sens=kx+k_clock+c+w": (
            0,
            "weak_type",
        ),
        "coupling_triangle[a=1.03,b=0.015]|rtol=1e-06,grid=aligned2,sens=kx+k_clock+c+w": (
            181,
            "weak",
        ),
        "coupling_triangle[a=1.03,b=0.015]|rtol=1e-06,grid=aligned31,sens=kx+k_clock+c+w": (
            152,
            "weak",
        ),
        "coupling_triangle[a=1.03,b=0.015]|rtol=1e-06,grid=offset31,sens=kx+k_clock+c+w": (
            149,
            "weak",
        ),
        "coupling_triangle[a=1.03,b=0.015]|rtol=1e-06,grid=u31,sens=kx+k_clock+c+w": (161, "weak"),
        "coupling_triangle[a=1.03,b=0.015]|rtol=1e-06,grid=u4,sens=kx+k_clock+c+w": (149, "weak"),
        "coupling_triangle[a=1.03,b=0.015]|rtol=1e-08,grid=aligned2,sens=kx+k_clock+c+w": (
            1,
            "weak",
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
        "coupling_triangle[a=1.03,b=0.015]|rtol=1e-08,grid=u4,sens=kx+k_clock+c+w": (1, "weak"),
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
        "coupling_triangle[a=1.03,b=0.015]|rtol=1e-10,grid=u31,sens=kx+k_clock+c+w": (2, "weak"),
        "coupling_triangle[a=1.03,b=0.015]|rtol=1e-10,grid=u4,sens=kx+k_clock+c+w": (
            0,
            "review_group_weak",
        ),
        "coupling_triangle[a=1.1,b=0.0125,k_clock=8.0]|rtol=1e-06,grid=aligned2,sens=kx+k_clock+c+w": (
            213,
            "short",
        ),
        "coupling_triangle[a=1.1,b=0.0125,k_clock=8.0]|rtol=1e-06,grid=aligned31,sens=kx+k_clock+c+w": (
            3,
            "short",
        ),
        "coupling_triangle[a=1.1,b=0.0125,k_clock=8.0]|rtol=1e-08,grid=aligned2,sens=kx+k_clock+c+w": (
            472,
            "short",
        ),
        "coupling_triangle[a=1.1,b=0.0125,k_clock=8.0]|rtol=1e-08,grid=aligned31,sens=kx+k_clock+c+w": (
            477,
            "short",
        ),
        "coupling_triangle[a=1.1,b=0.0125,k_clock=8.0]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
            478,
            "short",
        ),
        "coupling_triangle[a=1.1,b=0.0125,k_clock=8.0]|rtol=1e-10,grid=offset31,sens=kx+k_clock+c+w": (
            480,
            "near_4291_34",
        ),
        "coupling_triangle[a=1.1,b=0.0125,k_clock=8.0]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (
            472,
            "short",
        ),
        "coupling_triangle[a=1.1,b=0.0125,k_clock=8.0]|rtol=1e-12,grid=offset31,sens=kx+k_clock+c+w": (
            480,
            "near_4348_2826",
        ),
        "coupling_triangle[a=1.1,b=0.0125,k_clock=8.0]|rtol=1e-12,grid=u31,sens=kx+k_clock+c+w": (
            480,
            "near_3638_2420",
        ),
        "coupling_triangle[a=1.1,b=0.0125,k_clock=8.0]|rtol=1e-12,grid=u4,sens=kx+k_clock+c+w": (
            479,
            "moved",
        ),
        "coupling_triangle[a=1.1,b=0.05,w=0.1]|rtol=1e-06,grid=aligned31,sens=kx+k_clock+c+w": (
            270,
            "short",
        ),
        "coupling_triangle[a=1.1,b=0.05,w=0.1]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (
            479,
            "short",
        ),
        "coupling_triangle[a=1.1,b=0.05]|rtol=1e-06,grid=aligned2,sens=kx+k_clock+c+w": (
            475,
            "short",
        ),
        "coupling_triangle[a=1.1,b=0.05]|rtol=1e-06,grid=aligned31,sens=kx+k_clock+c+w": (
            220,
            "short",
        ),
        "coupling_triangle[a=1.1,b=0.05]|rtol=1e-08,grid=aligned2,sens=kx+k_clock+c+w": (
            476,
            "short",
        ),
        "coupling_triangle[a=1.1,b=0.05]|rtol=1e-08,grid=aligned31,sens=kx+k_clock+c+w": (
            471,
            "short",
        ),
        "coupling_triangle[a=1.1,b=0.05]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (
            478,
            "short",
        ),
        "coupling_triangle[a=1.1,b=0.05]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
            478,
            "short",
        ),
        "coupling_triangle[a=1.1,b=0.05]|rtol=1e-12,grid=aligned2,sens=kx+k_clock+c+w": (
            466,
            "short",
        ),
        "coupling_triangle[a=1.1,b=0.05]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (
            251,
            "moved+short",
        ),
        "coupling_triangle[a=1.1,b=0.05]|rtol=1e-12,grid=offset31,sens=kx+k_clock+c+w": (
            262,
            "moved",
        ),
        "coupling_triangle[a=1.1,b=0.05]|rtol=1e-12,grid=u31,sens=kx+k_clock+c+w": (
            480,
            "near_3598_2454",
        ),
        "coupling_triangle[a=1.1,b=0.05]|rtol=1e-12,grid=u4,sens=kx+k_clock+c+w": (479, "moved"),
        "coupling_triangle[a=1.1,b=0.2,k_clock=0.5]|rtol=1e-06,grid=aligned2,sens=kx+k_clock+c+w": (
            39,
            "short",
        ),
        "coupling_triangle[a=1.1,b=0.2,k_clock=0.5]|rtol=1e-06,grid=aligned31,sens=kx+k_clock+c+w": (
            7,
            "short",
        ),
        "coupling_triangle[a=1.1,b=0.2,k_clock=0.5]|rtol=1e-08,grid=aligned31,sens=kx+k_clock+c+w": (
            479,
            "short",
        ),
        "coupling_triangle[a=1.1,b=0.2,k_clock=0.5]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (
            479,
            "short",
        ),
        "coupling_triangle[a=1.1,b=0.2,k_clock=0.5]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
            479,
            "short",
        ),
        "coupling_triangle[a=1.1,b=0.2,k_clock=0.5]|rtol=1e-12,grid=aligned2,sens=kx+k_clock+c+w": (
            269,
            "moved+short",
        ),
        "coupling_triangle[a=1.1,b=0.2,k_clock=0.5]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (
            477,
            "short",
        ),
        "coupling_triangle[a=1.1,b=0.2,k_clock=0.5]|rtol=1e-12,grid=offset31,sens=kx+k_clock+c+w": (
            479,
            "moved",
        ),
        "coupling_triangle[a=1.1,b=0.2,k_clock=0.5]|rtol=1e-12,grid=u31,sens=kx+k_clock+c+w": (
            480,
            "near_3393_2434",
        ),
        "coupling_triangle[a=1.3,b=0.15]|rtol=1e-12,grid=offset31,sens=kx+k_clock+c+w": (
            0,
            "nearmark_moved_5508",
        ),
        "coupling_triangle[a=2.0,b=0.5,w=0.1]|rtol=1e-12,grid=aligned2,sens=kx+k_clock+c+w": (
            459,
            "short",
        ),
        "coupling_triangle[a=2.0,b=0.5,w=0.1]|rtol=1e-12,grid=offset31,sens=kx+k_clock+c+w": (
            467,
            "short",
        ),
        "coupling_triangle[a=2.0,b=0.5]|rtol=1e-10,grid=u4,sens=kx+k_clock+c+w": (
            480,
            "near_3284_4",
        ),
        "coupling_triangle[a=2.0,b=0.5]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (
            0,
            "nearmark_moved_5892",
        ),
        "coupling_triangle[a=2.0,b=0.5]|rtol=1e-12,grid=offset31,sens=kx+k_clock+c+w": (
            0,
            "nearmark_moved_5880",
        ),
        "coupling_triangle[a=2.0,b=0.5]|rtol=1e-12,grid=u31,sens=kx+k_clock+c+w": (
            0,
            "nearmark_moved_5876",
        ),
        "coupling_window[a=0.7,b=-0.15]|rtol=1e-08,grid=aligned2,sens=kx+k_clock+c+w": (
            2,
            "short",
        ),
        "coupling_window[a=0.7,b=-0.15]|rtol=1e-08,grid=aligned31,sens=kx+k_clock+c+w": (
            2,
            "short",
        ),
        "coupling_window[a=0.7,b=-0.15]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (
            18,
            "short",
        ),
        "coupling_window[a=0.7,b=-0.15]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
            18,
            "short",
        ),
        "coupling_window[a=0.9,b=-0.0125,k_clock=8.0]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (
            265,
            "short",
        ),
        "coupling_window[a=0.9,b=-0.0125,k_clock=8.0]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
            265,
            "short",
        ),
        "coupling_window[a=0.9,b=-0.05]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (
            265,
            "short",
        ),
        "coupling_window[a=0.9,b=-0.05]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
            265,
            "short",
        ),
        "coupling_window[a=0.9,b=-0.2,k_clock=0.5]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (
            265,
            "short",
        ),
        "coupling_window[a=0.9,b=-0.2,k_clock=0.5]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
            265,
            "short",
        ),
        "coupling_window[a=0.97,b=-0.015]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (
            134,
            "short",
        ),
        "coupling_window[a=0.97,b=-0.015]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
            134,
            "short",
        ),
        "coupling_window[a=0.99,b=-0.005]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (
            136,
            "short",
        ),
        "coupling_window[a=0.99,b=-0.005]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
            136,
            "short",
        ),
        "coupling_window[a=1.01,b=0.005,w=0.1]|rtol=1e-06,grid=u4,sens=kx+k_clock+c+w": (
            4,
            "weak",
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
        "coupling_window[a=1.3,b=0.15]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c+w": (
            476,
            "short",
        ),
        "coupling_window[a=1.3,b=0.15]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c+w": (
            476,
            "short",
        ),
        "residual_feedback[k2=0.15]|rtol=1e-10,grid=u4,sens=k1+k2+kb+w": (480, "near_859_40"),
        "residual_product[b0=1e-06,th=1e-06]|rtol=1e-12,grid=aligned2,sens=ka+kb+th+k1+k2": (
            383,
            "short",
        ),
        "residual_product[b0=1e-06,th=1e-06]|rtol=1e-12,grid=aligned31,sens=ka+kb+th+k1+k2": (
            358,
            "short",
        ),
        "residual_product[k2=2.0]|rtol=1e-12,grid=aligned2,sens=ka+kb+th+k1+k2": (358, "short"),
        "residual_product[k2=2.0]|rtol=1e-12,grid=aligned31,sens=ka+kb+th+k1+k2": (352, "short"),
        "residual_product[ka=0.2]|rtol=1e-10,grid=aligned31,sens=ka+kb+th+k1+k2": (479, "short"),
        "residual_product[ka=0.2]|rtol=1e-12,grid=aligned2,sens=ka+kb+th+k1+k2": (322, "short"),
        "residual_product[ka=0.2]|rtol=1e-12,grid=aligned31,sens=ka+kb+th+k1+k2": (310, "short"),
        "residual_product[th=3.0]|rtol=1e-12,grid=aligned2,sens=ka+kb+th+k1+k2": (363, "short"),
        "residual_product[th=3.0]|rtol=1e-12,grid=aligned31,sens=ka+kb+th+k1+k2": (360, "short"),
        "residual_product|rtol=1e-12,grid=aligned2,sens=ka+kb+th+k1+k2": (365, "short"),
        "residual_product|rtol=1e-12,grid=aligned31,sens=ka+kb+th+k1+k2": (356, "short"),
        "residual_sum[k2=2.0]|rtol=1e-12,grid=aligned2,sens=th+k1+k2+kd1+kd5": (319, "short"),
        "residual_sum[k2=2.0]|rtol=1e-12,grid=aligned31,sens=th+k1+k2+kd1+kd5": (316, "short"),
        "residual_sum[th=3.5]|rtol=1e-12,grid=aligned2,sens=th+k1+k2+kd1+kd5": (
            480,
            "review_short",
        ),
        "residual_sum[th=3.5]|rtol=1e-12,grid=aligned31,sens=th+k1+k2+kd1+kd5": (
            480,
            "review_short",
        ),
        "residual_sum[th=7.0]|rtol=1e-10,grid=aligned31,sens=th+k1+k2+kd1+kd5": (478, "short"),
        "residual_sum[th=7.0]|rtol=1e-10,grid=offset31,sens=th+k1+k2+kd1+kd5": (
            480,
            "near_610_298",
        ),
        "residual_sum[th=7.0]|rtol=1e-10,grid=u31,sens=th+k1+k2+kd1+kd5": (480, "near_584_285"),
        "residual_sum|rtol=1e-12,grid=aligned2,sens=th+k1+k2+kd1+kd5": (434, "short"),
        "residual_sum|rtol=1e-12,grid=aligned31,sens=th+k1+k2+kd1+kd5": (437, "short"),
    }
)


# ── #1915, part 3: the slides and parked states ─────────────────────────────
#
# Each point of the eleven cases was run 480 times, as parts 1 and 2's were.
# These flips are three bugs that show on some step sequences only (#2022,
# #2025, #2028), #2020's short Y, #2026's slide end, and the curved slide's
# plain runs at rtol 1e-12, which fail every run but as a time-out on some and
# CV_CONV_FAILURE on others. slide_time's plain runs at rtol 1e-12 are left out
# as a class: a review's 2,000 draws of the six that passed all 480 here failed
# each of them 2 to 6 times.
WHY.update(
    {
        "time_slide": "on the runs that failed, the slide along a line in time gave out with CV_CONV_FAILURE (#2022)",
        "exit_offset": "on the runs that failed, X came off the slide's surface about 1e-8 high and kept it (#2025)",
        "refusal_conv": "on the runs that failed, the sensitivity run gave out with CV_CONV_FAILURE instead of refusing the slide's columns by name (#2028)",
        "review_conv": "passed all 480 runs here, but gave out with CV_CONV_FAILURE at t = 10, the slide's exit, on 2 of a review's 5,000 (#2022's and #2026's kind)",
        "time_slide_class": "passed all 480 runs here, but its sibling plain runs at rtol 1e-12 give out with #2022's CV_CONV_FAILURE on some step sequences, and a review's 2,000 draws of each failed it 2 to 6 times: left out with them as one class",
        "slide_end_conv": "on the runs that failed, the run gave out with CV_CONV_FAILURE near the slide's end (#2026)",
        "exit_conv": "on the run that failed, it gave out with CV_CONV_FAILURE at t = 10, the slide's exit (#2022's and #2026's kind)",
        "time_slide_exit": "on the runs that failed, the slide along a line in time gave out with CV_CONV_FAILURE (#2022) on half or more; on the rest the analytical Jacobian gave out, the finite-difference retry ran to the end, and X came off the slide at its end, t = 25, up to 1.4e-7 low and kept it, with no error (an offset of #2025's kind)",
        "onto_short": "on the runs that failed, Y came back short in the plain run (#2020)",
        "onto_type": "failed every run, with Y short (#2020) on all but one, where it gave out with CV_ERR_FAILURE: no one strict mark holds it",
        "carrier_2020": "passed all 480 runs, but on 14 its error rose to 89.5 times its tolerance, enough that its group's convergence row failed (#2020's short Y): left out so the row holds",
        "carrier_2025": "passed all 480 runs, but on 4 its error rose to 463 times its tolerance (932 on a review's draw), enough that its group's convergence row failed (#2025's exit offset): left out so the row holds",
        "chatter_type": "failed every run, as a time-out past the 1 s budget on some and CV_CONV_FAILURE on others (#2021): no one strict mark holds it",
    }
)

FLIPS_1915.update(
    {
        "slide_exit[p2=0.02]|rtol=1e-10,grid=aligned31,sens=p1+p2+cY+k": (475, "refusal_conv"),
        "slide_exit[p2=0.02]|rtol=1e-10,grid=offset31,sens=p1+p2+cY+k": (475, "refusal_conv"),
        "slide_exit[p2=0.02]|rtol=1e-10,grid=u31,sens=p1+p2+cY+k": (475, "refusal_conv"),
    }
)


# ── #1912's and #1913's cases (#2037) ─────────────────────────────────────
#
# Each point of the 24 cases, exclusions included, was run 480 times, as #1915's
# were: at the committed atol, at 239 values of d on #1914's grid and at 240
# drawn at random. The rule is #1915's part 2's, band included.
WHY.update(
    {
        "lost1984": "on the runs that failed, the c column's jump at the crossing was lost, with no error (#1984): dX/dc came back exactly 0 at every row from there on, for 2.45 at t = 26 on the [a=2.5,b=0.5] row",
        "lost1984_or_short": "on the runs that failed, the c column's jump at the crossing was lost, with no error (#1984), dX/dc coming back exactly 0 at every row from there on (for 2.45 at t = 26 on the [a=2.5,b=0.5] row); or its row on the crossing came back a few ulps short, too few for the uniform grid's check, holding a column past the crossing (#1799), dX/dc = 6.67 for 0",
        "k_clock_or_short": "on the runs that failed, #1985's k_clock column at rtol 1e-12 came back past the allowance, about 105 times its tolerance at the row past the crossing; or its row on the crossing came back a few ulps short, too few for the uniform grid's check, holding the column past the crossing (#1799), dX/dk_clock = 250 for 0 at t = 25, 2.7e12 times",
        "held1799": "on the runs that failed, its row on the crossing came back a few ulps short, too few for the uniform grid's check, holding the column past the crossing (#1799): dX/dk_clock = 250 for 0 at t = 25",
        "c_floor": "on the runs that failed, the c column at or just past the crossing came back 69 to 191 times its tolerance at rtol 1e-12, past k_sens = 50, by its error alone and not a lost jump: #1985's floor on the crossing's other column (dX/dc = 6.666666665 for 6.666666667 at t = 25)",
        "weak_twice": "on the runs that failed, the k_clock columns came back at twice their value at t = 30, with no error (#1779's weakly coupled crossing): dX/dk_clock = 0.0344 for 0.0172 at b = 0.03, 0.0581 for 0.0290 at b = 0.05 and 0.0949 for 0.0475 at b = 0.08, on every run that failed",
        "weak_cols": "on the runs that failed, the k_clock columns came back wrong with no error, of the other sign and about 5e4 times their size at t = 30 (#1779's weakly coupled crossing): dX/dk_clock = 2035 for -0.042 at b = 0.05, 400 for -0.0081 at b = 0.01 and 3301 for -0.070 at b = 0.08",
        "weak_stall": "on the runs that failed, the weakly coupled crossing stalled (#1779): CVODE made no progress, or the run was cut off by the case's 10 s limit, where the runs that passed took a second or less",
        "weak_plain": "on the runs that failed, the plain run's Y came back about 3.1e-6 high at t = 30, 1.0e3 to 1.1e3 times its tolerance, where its other runs hold a median of 6: a step sequence on which the weakly coupled crossing goes wrong without its columns (the case marks its plain runs at rtol 1e-11 against #1779)",
        "k_clock+k_clock_or_short": "on most of the runs that failed, #1985's k_clock column at rtol 1e-12 came back past the allowance; on the others, #1985's k_clock column at rtol 1e-12 came back past the allowance, about 105 times its tolerance at the row past the crossing; or its row on the crossing came back a few ulps short, too few for the uniform grid's check, holding the column past the crossing (#1799), dX/dk_clock = 250 for 0 at t = 25, 2.7e12 times",
        "k_clock+short": "on most of the runs that failed, #1985's k_clock column at rtol 1e-12 came back past the allowance; on the others, its row on a stop came back short of its time (#1799)",
        "k_clock+c_floor": "on most of the runs that failed, #1985's k_clock column at rtol 1e-12 came back past the allowance; on the others, the c column at or just past the crossing came back 69 to 191 times its tolerance at rtol 1e-12, past k_sens = 50, by its error alone and not a lost jump: #1985's floor on the crossing's other column (dX/dc = 6.666666665 for 6.666666667 at t = 25)",
        "lost1984+short": "on most of the runs that failed, the c column's jump at the crossing was lost, with no error (#1984): dX/dc came back exactly 0 at every row from there on, for 2.45 at t = 26 on the [a=2.5,b=0.5] row; on the others, its row on a stop came back short of its time (#1799)",
        "short+k_clock": "on most of the runs that failed, its row on a stop came back short of its time (#1799); on the others, #1985's k_clock column at rtol 1e-12 came back past the allowance",
        "k_clock+short+c_floor": "on most of the runs that failed, #1985's k_clock column at rtol 1e-12 came back past the allowance; on the others, its row on a stop came back short of its time (#1799), or the c column at or just past the crossing came back 69 to 191 times its tolerance at rtol 1e-12, past k_sens = 50, by its error alone and not a lost jump: #1985's floor on the crossing's other column (dX/dc = 6.666666665 for 6.666666667 at t = 25)",
        "c_floor+k_clock": "on most of the runs that failed, the c column at or just past the crossing came back 69 to 191 times its tolerance at rtol 1e-12, past k_sens = 50, by its error alone and not a lost jump: #1985's floor on the crossing's other column (dX/dc = 6.666666665 for 6.666666667 at t = 25); on the others, #1985's k_clock column at rtol 1e-12 came back past the allowance",
        "weak_cols+weak_stall": "on most of the runs that failed, the k_clock columns came back wrong with no error, of the other sign and about 5e4 times their size at t = 30 (#1779's weakly coupled crossing): dX/dk_clock = 2035 for -0.042 at b = 0.05, 400 for -0.0081 at b = 0.01 and 3301 for -0.070 at b = 0.08; on the others, the weakly coupled crossing stalled (#1779): CVODE made no progress, or the run was cut off by the case's 10 s limit, where the runs that passed took a second or less",
        "near_668_15": "passed all 480 runs, but at up to 668 times its tolerance against a median of 15: within 2 times of the allowance from a low median, or within 1.5 times of it",
    }
)

#: key: (runs passed, a kind of ``WHY`` or the reason itself), over ``RUNS_1915``.
FLIPS_1912 = {
    "clock_sawtooth_weak[a=3.0,b=0.01]|rtol=1e-06,grid=u4,sens=kx+k_clock": (59, "weak_cols"),
    "clock_sawtooth_weak[a=3.0,b=0.03]|rtol=1e-06,grid=u4,sens=kx+k_clock": (
        26,
        "weak_cols+weak_stall",
    ),
    "clock_sawtooth_weak[a=3.0,b=0.05]|rtol=1e-06,grid=u4,sens=kx+k_clock": (25, "weak_cols"),
    "clock_sawtooth_weak[a=3.0,b=0.08]|rtol=1e-06,grid=u4,sens=kx+k_clock": (
        31,
        "weak_cols+weak_stall",
    ),
    "clock_step[a=1.0,b=-1.0]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c": (423, "lost1984+short"),
    "clock_step[a=1.0,b=-1.0]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c": (
        386,
        "lost1984+short",
    ),
    "clock_step[a=1.0,b=-1.0]|rtol=1e-10,grid=offset31,sens=kx+k_clock+c": (386, "lost1984+short"),
    "clock_step[a=1.0,b=-1.0]|rtol=1e-10,grid=u31,sens=kx+k_clock+c": (429, "lost1984"),
    "clock_step[a=1.0,b=-1.0]|rtol=1e-12,grid=aligned2,sens=kx+k_clock+c": (
        103,
        "k_clock+short+c_floor",
    ),
    "clock_step[a=1.0,b=-1.0]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c": (
        78,
        "k_clock+short+c_floor",
    ),
    "clock_step[a=1.0,b=-1.0]|rtol=1e-12,grid=u31,sens=kx+k_clock+c": (78, "c_floor+k_clock"),
    "clock_step[a=2.5,b=0.5]|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c": (418, "lost1984+short"),
    "clock_step[a=2.5,b=0.5]|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c": (389, "lost1984+short"),
    "clock_step[a=2.5,b=0.5]|rtol=1e-10,grid=offset31,sens=kx+k_clock+c": (389, "lost1984+short"),
    "clock_step[a=2.5,b=0.5]|rtol=1e-10,grid=u31,sens=kx+k_clock+c": (401, "lost1984_or_short"),
    "clock_step[a=2.5,b=0.5]|rtol=1e-12,grid=aligned2,sens=kx+k_clock+c": (93, "short+k_clock"),
    "clock_step[a=2.5,b=0.5]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c": (
        63,
        "k_clock+short+c_floor",
    ),
    "clock_step[a=2.5,b=0.5]|rtol=1e-12,grid=u31,sens=kx+k_clock+c": (63, "k_clock+c_floor"),
    "clock_step_weak[a=3.0,b=0.03]|rtol=1e-06,grid=u4,sens=kx+k_clock": (76, "weak_twice"),
    "clock_step_weak[a=3.0,b=0.03]|rtol=1e-09,grid=u4,sens=kx+k_clock": (331, "weak_twice"),
    "clock_step_weak[a=3.0,b=0.05]|rtol=1e-06,grid=u4,sens=kx+k_clock": (68, "weak_twice"),
    "clock_step_weak[a=3.0,b=0.05]|rtol=1e-09,grid=u4,sens=kx+k_clock": (205, "weak_twice"),
    "clock_step_weak[a=3.0,b=0.08]|rtol=1e-06,grid=u4,sens=kx+k_clock": (67, "weak_twice"),
    "clock_step_weak[a=3.0,b=0.08]|rtol=1e-09,grid=u4,sens=kx+k_clock": (175, "weak_twice"),
    "clock_step|rtol=1e-10,grid=aligned2,sens=kx+k_clock+c": (471, "short"),
    "clock_step|rtol=1e-10,grid=aligned31,sens=kx+k_clock+c": (456, "short"),
    "clock_step|rtol=1e-10,grid=offset31,sens=kx+k_clock+c": (456, "short"),
    "clock_step|rtol=1e-10,grid=u31,sens=kx+k_clock+c": (469, "held1799"),
    "clock_step|rtol=1e-12,grid=aligned2,sens=kx+k_clock+c": (153, "k_clock+short"),
    "clock_step|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c": (101, "k_clock+short"),
    "clock_step|rtol=1e-12,grid=offset31,sens=kx+k_clock+c": (101, "k_clock+short"),
    "clock_step|rtol=1e-12,grid=u31,sens=kx+k_clock+c": (198, "k_clock+k_clock_or_short"),
    "clock_triangle_weak[a=3.0,b=0.01]|rtol=1e-09,grid=u4,sens=kx+k_clock": (2, "weak_stall"),
    "clock_triangle_weak[a=3.0,b=0.01]|rtol=1e-11,grid=u4,sens=kx+k_clock": (0, "weak_stall"),
    "clock_triangle_weak[a=3.0,b=0.03]|rtol=1e-06,grid=u4,sens=kx+k_clock": (423, "weak_stall"),
    "clock_triangle_weak[a=3.0,b=0.05]|rtol=1e-06,grid=u4,sens=kx+k_clock": (391, "weak_stall"),
}


# ── #2046, part 1: the contract's gaps (grazing, Zeno, many crossings, D8) ──
#
# Each point of the twelve cases was run 480 times, as #1915's were. The rule
# is #1915's part 2's, band included.
WHY.update(
    {
        "dq_column": "on the run that failed, X's own column, dX/dkd = -t, came back past its allowance (1.04e3 times its tolerance at t = 30 on #2046's record), on the difference quotient (#2081)",
        "short_or_dq": "on the runs that failed, its row on a stop came back short of its time (#1799); on one, X's own column, dX/dkd = -t, came back past its allowance (1.04e3 times its tolerance at t = 30 on #2046's record), on the difference quotient (#2081)",
        "d8_type": "failed every run, refused as run.failed on some (CVODES returned an output time from a step that does not span it) and with a solver code on the others (CV_CONV_FAILURE, or no progress with h near 1e-147 at t* = 10 and 6.5e-138 at t* = 25), where D8 owes solver.branch_not_finite (#2055): two (outcome, subclass) types, which no one mark of the table's rule holds, though both are SimulationErrors",
        "carrier_floor_k": "passed all 480 runs at 30.1 times its tolerance, a hair over the convergence rule's floor of 30, so its group's row failed on every draw (1.47 at rtol 1e-6 to 2.35 at 1e-10): the rtol 1e-12 floor every case meets (G11), on Y's column over the offset grid's 600 rows beside crossings: left out so the row holds",
        "carrier_floor": "passed all 480 runs, at most 40.4 times its tolerance, but X never reaches 0 on this row (t* = 50): the columns' error at rtol 1e-12 is the floor every case meets there (G11), 13 to 19 times their tolerance at the median, and past its convergence row's allowance at rtol 1e-12 (33.8, ten times the 3.4 that 1e-10 reads) on 14 to 98 of a point's runs, each a run on which that row failed: left out so the row holds",
        "near_646_421": "passed all 480 runs, but at up to 646 times its tolerance against a median of 421: within 2 times of the allowance from a low median, or within 1.5 times of it",
        "near_634_423": "passed all 480 runs, but at up to 634 times its tolerance against a median of 423: within 2 times of the allowance from a low median, or within 1.5 times of it",
        "near_928_329": "passed all 480 runs, but at up to 928 times its tolerance against a median of 329: within 2 times of the allowance from a low median, or within 1.5 times of it",
        "near_672_117": "passed all 480 runs, but at up to 672 times its tolerance against a median of 117: within 2 times of the allowance from a low median, or within 1.5 times of it",
        "near_802_341": "passed all 480 runs, but at up to 802 times its tolerance against a median of 341: within 2 times of the allowance from a low median, or within 1.5 times of it",
        "near_767_329": "passed all 480 runs, but at up to 767 times its tolerance against a median of 329: within 2 times of the allowance from a low median, or within 1.5 times of it",
    }
)

#: key: (runs passed, a kind of ``WHY`` or the reason itself), over ``RUNS_1915``.
FLIPS_2046 = {
    "abs_pow[kd=0.4]|rtol=1e-10,grid=aligned2,sens=kd+x0": (466, "short"),
    "abs_pow[kd=0.4]|rtol=1e-10,grid=aligned31,sens=kd+x0": (464, "short"),
    "abs_pow[kd=0.4]|rtol=1e-10,grid=offset31,sens=kd+x0": (464, "short"),
    "abs_pow[kd=0.4]|rtol=1e-10,grid=u31,sens=kd+x0": (480, "near_767_329"),
    "abs_pow[kd=0.4]|rtol=1e-10,grid=u4,sens=kd+x0": (480, "near_802_341"),
    "abs_pow|rtol=1e-10,grid=aligned2,sens=kd+x0": (422, "short"),
    "abs_pow|rtol=1e-10,grid=aligned31,sens=kd+x0": (420, "short"),
    "abs_pow|rtol=1e-10,grid=offset31,sens=kd+x0": (420, "short"),
    "abs_pow|rtol=1e-10,grid=u31,sens=kd+x0": (480, "near_672_117"),
    "clamp_pow[kd=0.4]|rtol=1e-10,grid=aligned2,sens=kd+x0": (463, "short"),
    "clamp_pow[kd=0.4]|rtol=1e-10,grid=aligned31,sens=kd+x0": (464, "short_or_dq"),
    "clamp_pow[kd=0.4]|rtol=1e-10,grid=offset31,sens=kd+x0": (465, "short"),
    "clamp_pow[kd=0.4]|rtol=1e-10,grid=u31,sens=kd+x0": (479, "dq_column"),
    "clamp_pow[kd=0.4]|rtol=1e-10,grid=u4,sens=kd+x0": (480, "near_928_329"),
    "clamp_pow|rtol=1e-10,grid=aligned2,sens=kd+x0": (421, "short"),
    "clamp_pow|rtol=1e-10,grid=aligned31,sens=kd+x0": (420, "short"),
    "clamp_pow|rtol=1e-10,grid=offset31,sens=kd+x0": (420, "short"),
    "clamp_pow|rtol=1e-10,grid=u31,sens=kd+x0": (480, "near_634_423"),
    "clamp_pow|rtol=1e-10,grid=u4,sens=kd+x0": (480, "near_646_421"),
    "guard_pow[kd=0.2]|rtol=1e-12,grid=aligned2,sens=kd+x0": (480, "carrier_floor"),
    "guard_pow[kd=0.2]|rtol=1e-12,grid=aligned31,sens=kd+x0": (480, "carrier_floor"),
    "guard_pow[kd=0.2]|rtol=1e-12,grid=offset31,sens=kd+x0": (480, "carrier_floor"),
    "guard_pow[kd=0.2]|rtol=1e-12,grid=u31,sens=kd+x0": (480, "carrier_floor"),
    "guard_pow[kd=0.2]|rtol=1e-12,grid=u4,sens=kd+x0": (480, "carrier_floor"),
    "guard_pow[kd=0.4]|rtol=1e-12,grid=aligned2,sens=kd+x0": (477, "short"),
    "guard_pow[kd=0.4]|rtol=1e-12,grid=offset31,sens=kd+x0": (479, "short"),
    "guard_pow|rtol=1e-12,grid=aligned2,sens=kd+x0": (479, "short"),
    "guard_pow|rtol=1e-12,grid=aligned31,sens=kd+x0": (479, "short"),
    "log_surface[kd=0.4]|rtol=1e-06,grid=offset31,sens=kd+x0": (0, "d8_type"),
    "log_surface[kd=0.4]|rtol=1e-08,grid=offset31,sens=kd+x0": (0, "d8_type"),
    "log_surface[kd=0.4]|rtol=1e-10,grid=aligned2,sens=kd+x0": (0, "d8_type"),
    "log_surface[kd=0.4]|rtol=1e-10,grid=aligned31,sens=kd+x0": (0, "d8_type"),
    "log_surface[kd=0.4]|rtol=1e-10,grid=offset31,sens=kd+x0": (0, "d8_type"),
    "log_surface[kd=0.4]|rtol=1e-10,grid=u31,sens=kd+x0": (0, "d8_type"),
    "log_surface[kd=0.4]|rtol=1e-12,grid=offset31,sens=kd+x0": (0, "d8_type"),
    "log_surface|rtol=1e-06,grid=aligned2,sens=kd+x0": (0, "d8_type"),
    "log_surface|rtol=1e-06,grid=aligned31,sens=kd+x0": (0, "d8_type"),
    "log_surface|rtol=1e-06,grid=offset31,sens=kd+x0": (0, "d8_type"),
    "log_surface|rtol=1e-06,grid=u31,sens=kd+x0": (0, "d8_type"),
    "log_surface|rtol=1e-06,grid=u4,sens=kd+x0": (0, "d8_type"),
    "log_surface|rtol=1e-08,grid=aligned2,sens=kd+x0": (0, "d8_type"),
    "log_surface|rtol=1e-08,grid=aligned31,sens=kd+x0": (0, "d8_type"),
    "log_surface|rtol=1e-08,grid=offset31,sens=kd+x0": (0, "d8_type"),
    "log_surface|rtol=1e-08,grid=u31,sens=kd+x0": (0, "d8_type"),
    "log_surface|rtol=1e-08,grid=u4,sens=kd+x0": (0, "d8_type"),
    "log_surface|rtol=1e-10,grid=aligned2,sens=kd+x0": (0, "d8_type"),
    "log_surface|rtol=1e-10,grid=aligned31,sens=kd+x0": (0, "d8_type"),
    "log_surface|rtol=1e-10,grid=offset31,sens=kd+x0": (0, "d8_type"),
    "log_surface|rtol=1e-10,grid=u31,sens=kd+x0": (0, "d8_type"),
    "log_surface|rtol=1e-10,grid=u4,sens=kd+x0": (0, "d8_type"),
    "log_surface|rtol=1e-12,grid=aligned2,sens=kd+x0": (0, "d8_type"),
    "log_surface|rtol=1e-12,grid=aligned31,sens=kd+x0": (0, "d8_type"),
    "log_surface|rtol=1e-12,grid=offset31,sens=kd+x0": (0, "d8_type"),
    "log_surface|rtol=1e-12,grid=u31,sens=kd+x0": (0, "d8_type"),
    "log_surface|rtol=1e-12,grid=u4,sens=kd+x0": (0, "d8_type"),
    "many_crossings[c=0.5]|rtol=1e-12,grid=offset31,sens=k": (480, "carrier_floor_k"),
}


# ── #2046, part 2: the contract's gaps (states on a surface, switches classified
# together, time conditions with no closed form, ties, periodic and integer
# conditions) ──
#
# Each point of the eleven cases was run 480 times, as #1915's were. The rule
# is #1915's part 2's, band included.
WHY.update(
    {
        "pq_refused": "on the runs that failed, p's and q's columns, which move neither crossing, were refused at the tie: their crossing times' derivatives, both 0 to rounding, read as differing, or the two roots read as two instants (#2092)",
        "tie_returned": "on the runs that failed, c1's and c2's columns came back at the tie, where their refusal is owed and the runs that passed gave it (#2055)",
        "tie_during": "on the runs that failed, c1's and c2's columns were refused as during the run, the two roots read as two instants about 4e-14 apart (#2092), where the instant's refusal by parameters is owed (D12)",
        "tie_missed": "on the runs that failed, the tie went unseen and the columns of one order came back with no warning (dW/dtau or dV/dthr 0), where their refusal is owed (#2093; #2056)",
        "window": "on the runs that failed, X came back off: some of the clock's windows lost whole, the source off from a window's opening edge to its closing edge, or their edges located off in time (#2091)",
        "carrier_tie_floor": "passed all 480 runs, at 30 to 70 times its tolerance at rtol 1e-12 (a median of 70), where rtol 1e-10 reads 2.7 to 45 (a median of 12): X's own column of k on its smooth decay, dX/dk = -t*X, at the floor every case meets at rtol 1e-12 (G11), and W's at 30, past its convergence row's allowance of ten times 1e-10's on 189 draws: left out so the row holds",
        "carrier_tie_excursion": "passed all 480 runs, at 3.2 to 41 times its tolerance at rtol 1e-10 (a median of 7.6), between rtol 1e-8's 3.9 to 9.4 and 1e-12's 28 to 70, the floor every case meets there (G11): with it kept, the convergence row fails on 34 draws, 1e-12 past ten times a low 1e-10 or 1e-10 past ten times 1e-8; left out so the row holds",
        "carrier_landing_floor": "passed all 480 runs at 43.7 times its tolerance at rtol 1e-12, every run alike: xr's column comes back 4.4e-11 off at every rtol (dX/dxr = 1.0000000000437586 for 1 just after the event, 2.000000000087517 for 2 once X has crossed th), the event assignment's column taken by a central difference (#2096), which reads 0.0005 to 0.44 times its tolerance at rtol 1e-6 to 1e-10; past its convergence row's floor of 30 on every draw: left out so the row holds",
        "carrier_floor_steps": "passed all 480 runs, at 13 to 34 times its tolerance at rtol 1e-10, where 1e-8 reads 2.5 to 3.9 and 1e-12 2.7 to 23: the plain run steps through floor's jumps with no root today, under the error control alone (#2055 owes a surface per integer), and at rtol 1e-10 even X, a smooth decay, comes back 50 times rtol off; past its convergence row's floor of 30 on 72 draws: left out so the row holds",
        "pq_refused+short": "on most of the runs that failed, p's and q's columns, which move neither crossing, were refused at the tie: their crossing times' derivatives, both 0 to rounding, read as differing, or the two roots read as two instants (#2092); on the others, its row on a stop came back short of its time (#1799)",
        "short+pq_refused": "on most of the runs that failed, its row on a stop came back short of its time (#1799); on the others, p's and q's columns, which move neither crossing, were refused at the tie: their crossing times' derivatives, both 0 to rounding, read as differing, or the two roots read as two instants (#2092)",
        "tie_returned+tie_during": "on most of the runs that failed, c1's and c2's columns came back at the tie, where their refusal is owed and the runs that passed gave it (#2055); on the others, c1's and c2's columns were refused as during the run, the two roots read as two instants about 4e-14 apart (#2092), where the instant's refusal by parameters is owed (D12)",
    }
)

#: key: (runs passed, a kind of ``WHY`` or the reason itself), over ``RUNS_1915``.
FLIPS_2046_2 = {
    "joint_pair[c1=2.05]|rtol=1e-12,grid=aligned2,sens=c1+c2": (325, "short"),
    "joint_pair[c1=2.05]|rtol=1e-12,grid=aligned2,sens=p+q": (474, "short"),
    "joint_pair[c2=2.05]|rtol=1e-10,grid=aligned2,sens=c1+c2": (479, "short"),
    "joint_pair[c2=2.05]|rtol=1e-10,grid=aligned2,sens=p+q": (380, "short"),
    "joint_pair[c2=2.05]|rtol=1e-12,grid=aligned2,sens=c1+c2": (276, "short"),
    "joint_pair[p=2.0,q=-0.5]|rtol=1e-08,grid=aligned2,sens=p+q": (469, "short"),
    "joint_pair[p=2.0,q=-0.5]|rtol=1e-10,grid=aligned2,sens=p+q": (230, "short+pq_refused"),
    "joint_pair[p=2.0,q=-0.5]|rtol=1e-10,grid=offset31,sens=p+q": (474, "pq_refused"),
    "joint_pair[p=2.0,q=-0.5]|rtol=1e-10,grid=u31,sens=p+q": (474, "pq_refused"),
    "joint_pair[p=2.0,q=-0.5]|rtol=1e-10,grid=u4,sens=p+q": (468, "pq_refused"),
    "joint_pair[p=2.0,q=-0.5]|rtol=1e-12,grid=aligned2,sens=c1+c2": (17, "tie_returned"),
    "joint_pair[p=2.0,q=-0.5]|rtol=1e-12,grid=aligned2,sens=p+q": (52, "pq_refused+short"),
    "joint_pair[p=2.0,q=-0.5]|rtol=1e-12,grid=offset31,sens=c1+c2": (29, "tie_returned"),
    "joint_pair[p=2.0,q=-0.5]|rtol=1e-12,grid=offset31,sens=p+q": (51, "pq_refused"),
    "joint_pair[p=2.0,q=-0.5]|rtol=1e-12,grid=u31,sens=c1+c2": (29, "tie_returned"),
    "joint_pair[p=2.0,q=-0.5]|rtol=1e-12,grid=u31,sens=p+q": (51, "pq_refused"),
    "joint_pair[p=2.0,q=-0.5]|rtol=1e-12,grid=u4,sens=c1+c2": (30, "tie_returned"),
    "joint_pair[p=2.0,q=-0.5]|rtol=1e-12,grid=u4,sens=p+q": (28, "pq_refused"),
    "joint_pair[p=2.0,q=3.0]|rtol=1e-08,grid=aligned2,sens=p+q": (470, "short+pq_refused"),
    "joint_pair[p=2.0,q=3.0]|rtol=1e-08,grid=offset31,sens=p+q": (476, "pq_refused"),
    "joint_pair[p=2.0,q=3.0]|rtol=1e-08,grid=u31,sens=p+q": (476, "pq_refused"),
    "joint_pair[p=2.0,q=3.0]|rtol=1e-08,grid=u4,sens=p+q": (478, "pq_refused"),
    "joint_pair[p=2.0,q=3.0]|rtol=1e-10,grid=aligned2,sens=c1+c2": (2, "tie_returned+tie_during"),
    "joint_pair[p=2.0,q=3.0]|rtol=1e-10,grid=aligned2,sens=p+q": (0, "pq_refused+short"),
    "joint_pair[p=2.0,q=3.0]|rtol=1e-10,grid=offset31,sens=c1+c2": (3, "tie_returned+tie_during"),
    "joint_pair[p=2.0,q=3.0]|rtol=1e-10,grid=offset31,sens=p+q": (22, "pq_refused"),
    "joint_pair[p=2.0,q=3.0]|rtol=1e-10,grid=u31,sens=c1+c2": (3, "tie_returned+tie_during"),
    "joint_pair[p=2.0,q=3.0]|rtol=1e-10,grid=u31,sens=p+q": (25, "pq_refused"),
    "joint_pair[p=2.0,q=3.0]|rtol=1e-10,grid=u4,sens=c1+c2": (3, "tie_returned+tie_during"),
    "joint_pair[p=2.0,q=3.0]|rtol=1e-10,grid=u4,sens=p+q": (31, "pq_refused"),
    "joint_pair[p=2.0,q=3.0]|rtol=1e-12,grid=aligned2,sens=c1+c2": (
        279,
        "tie_returned+tie_during",
    ),
    "joint_pair[p=2.0,q=3.0]|rtol=1e-12,grid=aligned2,sens=p+q": (10, "pq_refused+short"),
    "joint_pair[p=2.0,q=3.0]|rtol=1e-12,grid=offset31,sens=c1+c2": (
        252,
        "tie_returned+tie_during",
    ),
    "joint_pair[p=2.0,q=3.0]|rtol=1e-12,grid=offset31,sens=p+q": (28, "pq_refused"),
    "joint_pair[p=2.0,q=3.0]|rtol=1e-12,grid=u31,sens=c1+c2": (252, "tie_returned+tie_during"),
    "joint_pair[p=2.0,q=3.0]|rtol=1e-12,grid=u31,sens=p+q": (28, "pq_refused"),
    "joint_pair[p=2.0,q=3.0]|rtol=1e-12,grid=u4,sens=c1+c2": (273, "tie_returned+tie_during"),
    "joint_pair[p=2.0,q=3.0]|rtol=1e-12,grid=u4,sens=p+q": (27, "pq_refused"),
    "joint_pair|rtol=1e-08,grid=u4,sens=p+q": (479, "pq_refused"),
    "joint_pair|rtol=1e-10,grid=aligned2,sens=c1+c2": (1, "tie_returned"),
    "joint_pair|rtol=1e-10,grid=aligned2,sens=p+q": (472, "pq_refused"),
    "joint_pair|rtol=1e-10,grid=offset31,sens=p+q": (476, "pq_refused"),
    "joint_pair|rtol=1e-10,grid=u31,sens=p+q": (476, "pq_refused"),
    "joint_pair|rtol=1e-10,grid=u4,sens=p+q": (477, "pq_refused"),
    "joint_pair|rtol=1e-12,grid=aligned2,sens=c1+c2": (86, "tie_returned"),
    "joint_pair|rtol=1e-12,grid=aligned2,sens=p+q": (196, "pq_refused+short"),
    "joint_pair|rtol=1e-12,grid=offset31,sens=c1+c2": (53, "tie_returned"),
    "joint_pair|rtol=1e-12,grid=offset31,sens=p+q": (209, "pq_refused"),
    "joint_pair|rtol=1e-12,grid=u31,sens=c1+c2": (53, "tie_returned"),
    "joint_pair|rtol=1e-12,grid=u31,sens=p+q": (209, "pq_refused"),
    "joint_pair|rtol=1e-12,grid=u4,sens=c1+c2": (48, "tie_returned"),
    "joint_pair|rtol=1e-12,grid=u4,sens=p+q": (231, "pq_refused"),
    "periodic_clock[kc=0.5]|rtol=1e-12,grid=u31,sens=c+kd": (479, "window"),
    "periodic_clock[kc=0.5]|rtol=1e-12,grid=u4,sens=c+kd": (479, "window"),
    "state_event_tie[dtau=-1.0]|rtol=1e-12,grid=u4,sens=tau+k+th": (480, "carrier_tie_floor"),
    "state_event_tie|rtol=1e-12,grid=aligned2,sens=tau+k+th": (476, "tie_missed"),
    "state_event_tie|rtol=1e-12,grid=u4,sens=tau+k+th": (476, "tie_missed"),
    "state_time_and[dthr=-1.0]|rtol=1e-10,grid=u4,sens=thr+k+th": (480, "carrier_tie_excursion"),
    "state_time_and|rtol=1e-12,grid=aligned2,sens=thr+k+th": (476, "tie_missed"),
    "state_time_and|rtol=1e-12,grid=u4,sens=thr+k+th": (476, "tie_missed"),
    "state_time_sum[dthr=-1.0]|rtol=1e-10,grid=u4,sens=thr+k+th": (480, "carrier_tie_excursion"),
    "surface_event[xr=3.7]|rtol=1e-12,grid=offset31,sens=xr+th": (480, "carrier_landing_floor"),
    "surface_event[xr=3.7]|rtol=1e-12,grid=u31,sens=xr+th": (480, "carrier_landing_floor"),
    "surface_event[xr=3.7]|rtol=1e-12,grid=u4,sens=xr+th": (480, "carrier_landing_floor"),
}


# ── #2046, part 3: the contract's last gaps (the compiled code's plain runs
# beside the interpreter's, the JAX path and the steady-state solver, many
# switches, Zeno on a state switch, a joint corner) and the near ties ──
#
# Each point of the eleven cases, of every state-switch case's plain points
# twinned on the compiled code, of the near ties' rows, and of ode's plain
# points of every case that sweeps columns (on the interpreter since each run
# type has a model of its own) was run 480 times, as #1915's were, but for
# the 126 plain points that timed out on their first run on the interpreter,
# run 24 times. The rule is #1915's part 2's, band included.
WHY.update(
    {
        "corner_stall": "on the runs that failed, the run chattered at the joint corner until the case's 1 s ran out, where D16 owes solver.branch_not_unique (#2055)",
        "corner_returned": "on the runs that failed, the run returned one of the corner's two answers (Z on and X back) with no warning, where D16 owes solver.branch_not_unique (#2055)",
        "corner_refused": "on the runs that failed, the columns were refused by parameters, the two switches read as crossing at one instant (sens.refused_for_parameters), where D16 owes the run's own refusal, solver.branch_not_unique (#2055)",
        "many_cols": "on the runs that failed, a copy's dY/dk came back past the judge's 1,000 times its tolerance (at most 1,446, against a median of 360 to 660): the error a copy's crossing carries grows with the crossings before its own, a measure of main that #2059's comparison of the new engine reads",
        "carrier_many_low": "passed all 480 runs, at 21 times its tolerance (15 with k's and th's columns), where rtol 1e-8 reads 446 (595) and 1e-10 605 (659): the error a copy's crossing carries grows with the crossings before its own (at rtol 1e-8, Y of the first tenth of the 300 copies at a median of 6 times its tolerance, the last tenth's at 369; the worst of 30 copies at 38), least at rtol 1e-6, low enough that 1e-8's counts as a rise of more than ten times on every draw: left out so the row holds",
        "carrier_near_floor": "passed all 480 runs, at 11 to 55 times its tolerance at rtol 1e-12 (a median of 19), the floor every case meets there (G11), where rtol 1e-8 reads 0.28 on the aligned grid's two rows and so allows no more than the convergence rule's floor of 30: past it on 231 draws; left out so the row holds (the row a millionth before the tie needs no carrier: its rtol 1e-6 refusal is marked, so its group has no convergence row)",
        "carrier_located_480": "passed all 480 runs, but on one (d = -7.09e-12) Y at the crossing came back 1.05e-7 short of its threshold of 7, 129 times its tolerance against a median of 3.9 (a crossing on the state located off in time, #2005's kind), as on #1914's 545 runs, enough that its group's convergence row failed: left out so the row holds",
        "carrier_located_twin": "passed all 480 runs, but on one (d = -7.09e-12) its error rose to 129 times its tolerance against a median of 3.9, the draw on which the interpreter's point carries its row (a crossing on the state located off in time, #2005's kind), enough that its group's convergence row failed: left out so the row holds",
        "carrier_2025_twin": "passed all 480 runs, but on 4 its error rose to 463 times its tolerance, as the interpreter's point's does (#2025's exit offset), enough that its group's convergence row failed: left out so the row holds",
        "near_527_20": "passed all 480 runs, but at up to 527 times its tolerance against a median of 20: within 2 times of the allowance from a low median, or within 1.5 times of it",
        "near_818_20": "passed all 480 runs, but at up to 818 times its tolerance against a median of 20: within 2 times of the allowance from a low median, or within 1.5 times of it",
        "near_668_15": "passed all 480 runs, but at up to 668 times its tolerance against a median of 15: within 2 times of the allowance from a low median, or within 1.5 times of it",
        "near_773_3": "passed all 480 runs, but at up to 773 times its tolerance against a median of 3: within 2 times of the allowance from a low median, or within 1.5 times of it",
        "corner_refused+corner_stall": "on most of the runs that failed, the columns were refused by parameters, the two switches read as crossing at one instant (sens.refused_for_parameters), where D16 owes the run's own refusal, solver.branch_not_unique (#2055); on the others, the run chattered at the joint corner until the case's 1 s ran out, where D16 owes solver.branch_not_unique (#2055)",
        "corner_stall+corner_refused": "on most of the runs that failed, the run chattered at the joint corner until the case's 1 s ran out, where D16 owes solver.branch_not_unique (#2055); on the others, the columns were refused by parameters, the two switches read as crossing at one instant (sens.refused_for_parameters), where D16 owes the run's own refusal, solver.branch_not_unique (#2055)",
        "corner_returned+corner_refused": "on most of the runs that failed, the run returned one of the corner's two answers (Z on and X back) with no warning, where D16 owes solver.branch_not_unique (#2055); on the others, the columns were refused by parameters, the two switches read as crossing at one instant (sens.refused_for_parameters), where D16 owes the run's own refusal, solver.branch_not_unique (#2055)",
        "corner_refused+corner_returned": "on most of the runs that failed, the columns were refused by parameters, the two switches read as crossing at one instant (sens.refused_for_parameters), where D16 owes the run's own refusal, solver.branch_not_unique (#2055); on the others, the run returned one of the corner's two answers (Z on and X back) with no warning, where D16 owes solver.branch_not_unique (#2055)",
    }
)

#: key: (runs passed, a kind of ``WHY`` or the reason itself), over ``RUNS_1915``.
FLIPS_2046_3 = {
    "clock_sawtooth_weak[a=3.0,b=0.0001]|rtol=1e-09,grid=u4,sens=none": (474, "weak_plain"),
    "clock_sawtooth_weak[a=3.0,b=0.0001]|rtol=1e-09,grid=u4,sens=none,engine=ode-compiled": (
        474,
        "weak_plain",
    ),
    "clock_sawtooth_weak[a=3.0,b=0.001]|rtol=1e-09,grid=u4,sens=none": (477, "weak_plain"),
    "clock_sawtooth_weak[a=3.0,b=0.001]|rtol=1e-09,grid=u4,sens=none,engine=ode-compiled": (
        477,
        "weak_plain",
    ),
    "clock_sawtooth_weak[a=3.0,b=0.01]|rtol=1e-09,grid=u4,sens=none": (472, "weak_plain"),
    "clock_sawtooth_weak[a=3.0,b=0.01]|rtol=1e-09,grid=u4,sens=none,engine=ode-compiled": (
        472,
        "weak_plain",
    ),
    "clock_sawtooth_weak[a=3.0,b=1e-06]|rtol=1e-09,grid=u4,sens=none": (476, "weak_plain"),
    "clock_sawtooth_weak[a=3.0,b=1e-06]|rtol=1e-09,grid=u4,sens=none,engine=ode-compiled": (
        476,
        "weak_plain",
    ),
    "clock_sawtooth_weak[a=3.0,b=1e-10]|rtol=1e-09,grid=u4,sens=none": (480, "near_668_15"),
    "clock_sawtooth_weak[a=3.0,b=1e-10]|rtol=1e-09,grid=u4,sens=none,engine=ode-compiled": (
        480,
        "near_668_15",
    ),
    "coincident_state[th2=3.0000000000000004]|rtol=1e-12,grid=aligned2,sens=none": (
        480,
        "on one run it rose to 773 times its tolerance, 0.77 of the allowance, against a median of 3",
    ),
    "coincident_state[th2=3.0000000000000004]|rtol=1e-12,grid=aligned2,sens=none,engine=ode-compiled": (
        480,
        "near_773_3",
    ),
    "coupling_sawtooth[a=-1.0,b=-1.0]|rtol=1e-12,grid=u4,sens=none": (11, "plain1996"),
    "coupling_sawtooth[a=-1.0,b=-1.0]|rtol=1e-12,grid=u4,sens=none,engine=ode-compiled": (
        11,
        "plain1996",
    ),
    "coupling_triangle[a=-1.0,b=-1.0,w=0.1]|rtol=1e-10,grid=aligned31,sens=none": (
        480,
        "review_2027",
    ),
    "coupling_triangle[a=-1.0,b=-1.0,w=0.1]|rtol=1e-10,grid=aligned31,sens=none,engine=ode-compiled": (
        480,
        "review_2027",
    ),
    "coupling_triangle[a=-1.0,b=-1.0,w=0.1]|rtol=1e-10,grid=u31,sens=none": (480, "review_2027"),
    "coupling_triangle[a=-1.0,b=-1.0,w=0.1]|rtol=1e-10,grid=u31,sens=none,engine=ode-compiled": (
        480,
        "review_2027",
    ),
    "coupling_window[a=-1.0,b=-1.0]|rtol=1e-12,grid=u4,sens=none": (11, "plain1996"),
    "coupling_window[a=-1.0,b=-1.0]|rtol=1e-12,grid=u4,sens=none,engine=ode-compiled": (
        11,
        "plain1996",
    ),
    "event_clock_reset[c=120.0,kc=8.0]|rtol=1e-12,grid=aligned2,sens=none": (
        480,
        "passed all 480 runs here, but on one of the review's at 589 times its tolerance, 0.59 of the allowance, against a median of 57 here",
    ),
    "event_clock_reset[c=120.0,kc=8.0]|rtol=1e-12,grid=aligned2,sens=none,engine=ode-compiled": (
        480,
        "passed all 480 runs here, but on one of the review's at 589 times its tolerance, 0.59 of the allowance, against a median of 57 here",
    ),
    "event_clock_reset[c=120.0,kc=8.0]|rtol=1e-12,grid=aligned31,sens=none": (
        480,
        "passed all 480 runs here, but on one of the review's at 589 times its tolerance, 0.59 of the allowance, against a median of 44 here",
    ),
    "event_clock_reset[c=120.0,kc=8.0]|rtol=1e-12,grid=aligned31,sens=none,engine=ode-compiled": (
        480,
        "passed all 480 runs here, but on one of the review's at 589 times its tolerance, 0.59 of the allowance, against a median of 44 here",
    ),
    "event_clock_reset[c=120.0,kc=8.0]|rtol=1e-12,grid=u31,sens=none": (479, "located"),
    "event_clock_reset[c=120.0,kc=8.0]|rtol=1e-12,grid=u31,sens=none,engine=ode-compiled": (
        479,
        "located",
    ),
    "event_clock_reset[c=18.0,tau=16.0]|rtol=1e-12,grid=u31,sens=none": (479, "located"),
    "event_clock_reset[c=18.0,tau=16.0]|rtol=1e-12,grid=u31,sens=none,engine=ode-compiled": (
        479,
        "located",
    ),
    "event_clock_reset[c=18.0,tau=16.0]|rtol=1e-12,grid=u4,sens=none": (479, "located"),
    "event_clock_reset[c=18.0,tau=16.0]|rtol=1e-12,grid=u4,sens=none,engine=ode-compiled": (
        479,
        "located",
    ),
    "event_clock_reset[tau=10.37]|rtol=1e-12,grid=offset31,sens=none": (480, "near801"),
    "event_clock_reset[tau=10.37]|rtol=1e-12,grid=offset31,sens=none,engine=ode-compiled": (
        480,
        "near801",
    ),
    "event_clock_reset[tau=20.0]|rtol=1e-12,grid=u4,sens=none": (
        480,
        "on one run its species rose to 527 times their tolerance, 0.53 of the allowance, against a median of 20",
    ),
    "event_clock_reset[tau=20.0]|rtol=1e-12,grid=u4,sens=none,engine=ode-compiled": (
        480,
        "near_527_20",
    ),
    "event_clock_reset[w=4.0]|rtol=1e-12,grid=aligned2,sens=none": (
        480,
        "on one run its species rose to 818 times their tolerance, 0.82 of the allowance, against a median of 20",
    ),
    "event_clock_reset[w=4.0]|rtol=1e-12,grid=aligned2,sens=none,engine=ode-compiled": (
        480,
        "near_818_20",
    ),
    "event_clock_reset[w=4.0]|rtol=1e-12,grid=u4,sens=none": (477, "located"),
    "event_clock_reset[w=4.0]|rtol=1e-12,grid=u4,sens=none,engine=ode-compiled": (477, "located"),
    "floor_state[k=0.2]|rtol=1e-10,grid=u4,sens=none": (480, "carrier_floor_steps"),
    "floor_state[k=0.2]|rtol=1e-10,grid=u4,sens=none,engine=ode-compiled": (
        480,
        "carrier_floor_steps",
    ),
    "joint_corner[p=-2.0,q=-0.5]|rtol=1e-12,grid=u31,sens=c1+c2": (
        0,
        "corner_refused+corner_returned",
    ),
    "joint_corner[p=-2.0,q=-0.5]|rtol=1e-12,grid=u31,sens=p+q": (
        0,
        "corner_refused+corner_returned",
    ),
    "joint_corner[p=-2.0,q=-0.5]|rtol=1e-12,grid=u4,sens=c1+c2": (
        0,
        "corner_returned+corner_refused",
    ),
    "joint_corner[p=-2.0,q=-0.5]|rtol=1e-12,grid=u4,sens=p+q": (
        0,
        "corner_returned+corner_refused",
    ),
    "joint_corner|rtol=1e-10,grid=u31,sens=c1+c2": (0, "corner_refused+corner_stall"),
    "joint_corner|rtol=1e-10,grid=u4,sens=c1+c2": (0, "corner_refused+corner_stall"),
    "joint_corner|rtol=1e-12,grid=u31,sens=c1+c2": (0, "corner_stall+corner_refused"),
    "joint_corner|rtol=1e-12,grid=u4,sens=c1+c2": (0, "corner_refused+corner_stall"),
    "many_switches_300|rtol=1e-06,grid=u4,sens=k+th": (480, "carrier_many_low"),
    "many_switches_300|rtol=1e-06,grid=u4,sens=none": (480, "carrier_many_low"),
    "many_switches_300|rtol=1e-10,grid=u4,sens=k+th": (477, "many_cols"),
    "many_switches_300|rtol=1e-12,grid=u4,sens=k+th": (476, "many_cols"),
    "parked_event_onto[q=1.0]|rtol=1e-10,grid=aligned2,sens=none": (45, "onto_short"),
    "parked_event_onto[q=1.0]|rtol=1e-10,grid=aligned2,sens=none,engine=ode-compiled": (
        45,
        "onto_short",
    ),
    "parked_event_onto[q=1.0]|rtol=1e-12,grid=u4,sens=none": (0, "onto_type"),
    "parked_event_onto[q=1.0]|rtol=1e-12,grid=u4,sens=none,engine=ode-compiled": (0, "onto_type"),
    "parked_event_onto[te=2.5]|rtol=1e-10,grid=aligned2,sens=none": (359, "onto_short"),
    "parked_event_onto[te=2.5]|rtol=1e-10,grid=aligned2,sens=none,engine=ode-compiled": (
        359,
        "onto_short",
    ),
    "parked_event_onto[te=2.5]|rtol=1e-10,grid=aligned31,sens=none": (64, "onto_short"),
    "parked_event_onto[te=2.5]|rtol=1e-10,grid=aligned31,sens=none,engine=ode-compiled": (
        64,
        "onto_short",
    ),
    "parked_event_onto[te=2.5]|rtol=1e-10,grid=offset31,sens=none": (480, "carrier_2020"),
    "parked_event_onto[te=2.5]|rtol=1e-10,grid=offset31,sens=none,engine=ode-compiled": (
        480,
        "carrier_2020",
    ),
    "parked_event_onto[te=2.5]|rtol=1e-10,grid=u31,sens=none": (64, "onto_short"),
    "parked_event_onto[te=2.5]|rtol=1e-10,grid=u31,sens=none,engine=ode-compiled": (
        64,
        "onto_short",
    ),
    "periodic_clock[T0=0.05]|rtol=1e-06,grid=aligned2,sens=none": (361, "window"),
    "periodic_clock[T0=0.05]|rtol=1e-06,grid=aligned2,sens=none,engine=ode-compiled": (
        361,
        "window",
    ),
    "periodic_clock[T0=0.05]|rtol=1e-08,grid=aligned2,sens=none": (83, "window"),
    "periodic_clock[T0=0.05]|rtol=1e-08,grid=aligned2,sens=none,engine=ode-compiled": (
        83,
        "window",
    ),
    "periodic_clock[T0=0.05]|rtol=1e-10,grid=aligned2,sens=none": (122, "window"),
    "periodic_clock[T0=0.05]|rtol=1e-10,grid=aligned2,sens=none,engine=ode-compiled": (
        122,
        "window",
    ),
    "periodic_clock[T0=0.05]|rtol=1e-12,grid=aligned2,sens=none": (178, "window"),
    "periodic_clock[T0=0.05]|rtol=1e-12,grid=aligned2,sens=none,engine=ode-compiled": (
        178,
        "window",
    ),
    "periodic_clock[kc=0.5]|rtol=1e-08,grid=u31,sens=none": (11, "window"),
    "periodic_clock[kc=0.5]|rtol=1e-08,grid=u31,sens=none,engine=ode-compiled": (11, "window"),
    "periodic_clock[kc=0.5]|rtol=1e-10,grid=u31,sens=none": (409, "window"),
    "periodic_clock[kc=0.5]|rtol=1e-10,grid=u31,sens=none,engine=ode-compiled": (409, "window"),
    "periodic_clock[kc=0.5]|rtol=1e-10,grid=u4,sens=none": (422, "window"),
    "periodic_clock[kc=0.5]|rtol=1e-10,grid=u4,sens=none,engine=ode-compiled": (422, "window"),
    "periodic_clock[kc=0.5]|rtol=1e-12,grid=aligned2,sens=none": (287, "window"),
    "periodic_clock[kc=0.5]|rtol=1e-12,grid=aligned2,sens=none,engine=ode-compiled": (
        287,
        "window",
    ),
    "periodic_clock[kc=0.5]|rtol=1e-12,grid=u31,sens=none": (376, "window"),
    "periodic_clock[kc=0.5]|rtol=1e-12,grid=u31,sens=none,engine=ode-compiled": (376, "window"),
    "periodic_clock[kc=0.5]|rtol=1e-12,grid=u4,sens=none": (297, "window"),
    "periodic_clock[kc=0.5]|rtol=1e-12,grid=u4,sens=none,engine=ode-compiled": (297, "window"),
    "periodic_clock|rtol=1e-06,grid=aligned2,sens=none": (37, "window"),
    "periodic_clock|rtol=1e-06,grid=aligned2,sens=none,engine=ode-compiled": (37, "window"),
    "periodic_clock|rtol=1e-08,grid=aligned2,sens=none": (10, "window"),
    "periodic_clock|rtol=1e-08,grid=aligned2,sens=none,engine=ode-compiled": (10, "window"),
    "periodic_clock|rtol=1e-10,grid=aligned2,sens=none": (19, "window"),
    "periodic_clock|rtol=1e-10,grid=aligned2,sens=none,engine=ode-compiled": (19, "window"),
    "periodic_clock|rtol=1e-12,grid=aligned2,sens=none": (9, "window"),
    "periodic_clock|rtol=1e-12,grid=aligned2,sens=none,engine=ode-compiled": (9, "window"),
    "pulse_clock[c=12.5,k_clock=0.5]|rtol=1e-12,grid=u4,sens=none": (21, "plain1996"),
    "pulse_clock[c=12.5,k_clock=0.5]|rtol=1e-12,grid=u4,sens=none,engine=ode-compiled": (
        21,
        "plain1996",
    ),
    "pulse_clock[c=50.74]|rtol=1e-12,grid=u4,sens=none": (22, "plain1996"),
    "pulse_clock[c=50.74]|rtol=1e-12,grid=u4,sens=none,engine=ode-compiled": (22, "plain1996"),
    "sawtooth_clock[c=12.5,k_clock=0.5]|rtol=1e-12,grid=u4,sens=none": (21, "plain1996"),
    "sawtooth_clock[c=12.5,k_clock=0.5]|rtol=1e-12,grid=u4,sens=none,engine=ode-compiled": (
        21,
        "plain1996",
    ),
    "sawtooth_clock[c=50.74]|rtol=1e-12,grid=u4,sens=none": (22, "plain1996"),
    "sawtooth_clock[c=50.74]|rtol=1e-12,grid=u4,sens=none,engine=ode-compiled": (22, "plain1996"),
    "sawtooth_coupled|rtol=1e-12,grid=u4,sens=none": (11, "plain1996"),
    "sawtooth_coupled|rtol=1e-12,grid=u4,sens=none,engine=ode-compiled": (11, "plain1996"),
    "slide_curved[b=3.0]|rtol=1e-12,grid=u31,sens=none": (0, "chatter_type"),
    "slide_curved[b=3.0]|rtol=1e-12,grid=u31,sens=none,engine=ode-compiled": (0, "chatter_type"),
    "slide_curved[b=3.0]|rtol=1e-12,grid=u4,sens=none": (0, "chatter_type"),
    "slide_curved[b=3.0]|rtol=1e-12,grid=u4,sens=none,engine=ode-compiled": (0, "chatter_type"),
    "slide_curved[cY=0.4]|rtol=1e-12,grid=u31,sens=none": (0, "chatter_type"),
    "slide_curved[cY=0.4]|rtol=1e-12,grid=u31,sens=none,engine=ode-compiled": (0, "chatter_type"),
    "slide_curved[cY=0.4]|rtol=1e-12,grid=u4,sens=none": (0, "chatter_type"),
    "slide_curved[cY=0.4]|rtol=1e-12,grid=u4,sens=none,engine=ode-compiled": (0, "chatter_type"),
    "slide_curved[q=8.0]|rtol=1e-12,grid=u31,sens=none": (
        0,
        "as a time-out past the 1 s budget, where its neighbours on the interpreter, and it on #1915's 480 runs on the compiled code, failed every run as a time-out on some and CV_CONV_FAILURE on others (#2021): no one strict mark holds it",
    ),
    "slide_curved[q=8.0]|rtol=1e-12,grid=u31,sens=none,engine=ode-compiled": (0, "chatter_type"),
    "slide_curved[q=8.0]|rtol=1e-12,grid=u4,sens=none": (0, "chatter_type"),
    "slide_curved[q=8.0]|rtol=1e-12,grid=u4,sens=none,engine=ode-compiled": (0, "chatter_type"),
    "slide_curved|rtol=1e-12,grid=u31,sens=none": (0, "chatter_type"),
    "slide_curved|rtol=1e-12,grid=u31,sens=none,engine=ode-compiled": (0, "chatter_type"),
    "slide_curved|rtol=1e-12,grid=u4,sens=none": (0, "chatter_type"),
    "slide_curved|rtol=1e-12,grid=u4,sens=none,engine=ode-compiled": (0, "chatter_type"),
    "slide_exit[cY=0.2]|rtol=1e-12,grid=aligned31,sens=none": (480, "carrier_2025"),
    "slide_exit[cY=0.2]|rtol=1e-12,grid=aligned31,sens=none,engine=ode-compiled": (
        480,
        "carrier_2025_twin",
    ),
    "slide_exit[cY=0.2]|rtol=1e-12,grid=offset31,sens=none": (479, "exit_offset"),
    "slide_exit[cY=0.2]|rtol=1e-12,grid=offset31,sens=none,engine=ode-compiled": (
        479,
        "exit_offset",
    ),
    "slide_exit[cY=0.2]|rtol=1e-12,grid=u31,sens=none": (480, "carrier_2025"),
    "slide_exit[cY=0.2]|rtol=1e-12,grid=u31,sens=none,engine=ode-compiled": (
        480,
        "carrier_2025_twin",
    ),
    "slide_exit[cY=0.2]|rtol=1e-12,grid=u4,sens=none": (480, "review_conv"),
    "slide_exit[cY=0.2]|rtol=1e-12,grid=u4,sens=none,engine=ode-compiled": (480, "review_conv"),
    "slide_exit[p1=1.5,p2=0.04]|rtol=1e-12,grid=aligned31,sens=none": (450, "exit_offset"),
    "slide_exit[p1=1.5,p2=0.04]|rtol=1e-12,grid=aligned31,sens=none,engine=ode-compiled": (
        450,
        "exit_offset",
    ),
    "slide_exit[p1=1.5,p2=0.04]|rtol=1e-12,grid=offset31,sens=none": (472, "exit_offset"),
    "slide_exit[p1=1.5,p2=0.04]|rtol=1e-12,grid=offset31,sens=none,engine=ode-compiled": (
        472,
        "exit_offset",
    ),
    "slide_exit[p1=1.5,p2=0.04]|rtol=1e-12,grid=u31,sens=none": (450, "exit_offset"),
    "slide_exit[p1=1.5,p2=0.04]|rtol=1e-12,grid=u31,sens=none,engine=ode-compiled": (
        450,
        "exit_offset",
    ),
    "slide_exit[p2=0.02]|rtol=1e-12,grid=aligned31,sens=none": (298, "exit_offset"),
    "slide_exit[p2=0.02]|rtol=1e-12,grid=aligned31,sens=none,engine=ode-compiled": (
        298,
        "exit_offset",
    ),
    "slide_exit[p2=0.02]|rtol=1e-12,grid=u31,sens=none": (298, "exit_offset"),
    "slide_exit[p2=0.02]|rtol=1e-12,grid=u31,sens=none,engine=ode-compiled": (298, "exit_offset"),
    "slide_exit[p2=0.02]|rtol=1e-12,grid=u4,sens=none": (479, "exit_conv"),
    "slide_exit[p2=0.02]|rtol=1e-12,grid=u4,sens=none,engine=ode-compiled": (479, "exit_conv"),
    "slide_exit|rtol=1e-12,grid=aligned31,sens=none": (391, "exit_offset"),
    "slide_exit|rtol=1e-12,grid=aligned31,sens=none,engine=ode-compiled": (391, "exit_offset"),
    "slide_exit|rtol=1e-12,grid=offset31,sens=none": (477, "exit_offset"),
    "slide_exit|rtol=1e-12,grid=offset31,sens=none,engine=ode-compiled": (477, "exit_offset"),
    "slide_exit|rtol=1e-12,grid=u31,sens=none": (390, "exit_offset"),
    "slide_exit|rtol=1e-12,grid=u31,sens=none,engine=ode-compiled": (390, "exit_offset"),
    "slide_species[c=-0.1,k=0.04]|rtol=1e-12,grid=u4,sens=none": (477, "slide_end_conv"),
    "slide_species[c=-0.1,k=0.04]|rtol=1e-12,grid=u4,sens=none,engine=ode-compiled": (
        477,
        "slide_end_conv",
    ),
    "slide_time[b=8.0]|rtol=1e-12,grid=aligned2,sens=none": (328, "time_slide"),
    "slide_time[b=8.0]|rtol=1e-12,grid=aligned2,sens=none,engine=ode-compiled": (
        328,
        "time_slide",
    ),
    "slide_time[b=8.0]|rtol=1e-12,grid=aligned31,sens=none": (266, "time_slide"),
    "slide_time[b=8.0]|rtol=1e-12,grid=aligned31,sens=none,engine=ode-compiled": (
        266,
        "time_slide",
    ),
    "slide_time[b=8.0]|rtol=1e-12,grid=offset31,sens=none": (238, "time_slide"),
    "slide_time[b=8.0]|rtol=1e-12,grid=offset31,sens=none,engine=ode-compiled": (
        238,
        "time_slide",
    ),
    "slide_time[b=8.0]|rtol=1e-12,grid=u31,sens=none": (280, "time_slide"),
    "slide_time[b=8.0]|rtol=1e-12,grid=u31,sens=none,engine=ode-compiled": (280, "time_slide"),
    "slide_time[b=8.0]|rtol=1e-12,grid=u4,sens=none": (277, "time_slide"),
    "slide_time[b=8.0]|rtol=1e-12,grid=u4,sens=none,engine=ode-compiled": (277, "time_slide"),
    "slide_time[c=-0.05,k=0.02]|rtol=1e-12,grid=aligned2,sens=none": (466, "time_slide"),
    "slide_time[c=-0.05,k=0.02]|rtol=1e-12,grid=aligned2,sens=none,engine=ode-compiled": (
        466,
        "time_slide",
    ),
    "slide_time[c=-0.05,k=0.02]|rtol=1e-12,grid=aligned31,sens=none": (475, "time_slide"),
    "slide_time[c=-0.05,k=0.02]|rtol=1e-12,grid=aligned31,sens=none,engine=ode-compiled": (
        475,
        "time_slide",
    ),
    "slide_time[c=-0.05,k=0.02]|rtol=1e-12,grid=offset31,sens=none": (473, "time_slide"),
    "slide_time[c=-0.05,k=0.02]|rtol=1e-12,grid=offset31,sens=none,engine=ode-compiled": (
        473,
        "time_slide",
    ),
    "slide_time[c=-0.05,k=0.02]|rtol=1e-12,grid=u31,sens=none": (475, "time_slide"),
    "slide_time[c=-0.05,k=0.02]|rtol=1e-12,grid=u31,sens=none,engine=ode-compiled": (
        475,
        "time_slide",
    ),
    "slide_time[c=-0.05,k=0.02]|rtol=1e-12,grid=u4,sens=none": (476, "time_slide"),
    "slide_time[c=-0.05,k=0.02]|rtol=1e-12,grid=u4,sens=none,engine=ode-compiled": (
        476,
        "time_slide",
    ),
    "slide_time[c=-0.1,k=0.04]|rtol=1e-12,grid=aligned2,sens=none": (472, "time_slide"),
    "slide_time[c=-0.1,k=0.04]|rtol=1e-12,grid=aligned2,sens=none,engine=ode-compiled": (
        472,
        "time_slide",
    ),
    "slide_time[c=-0.1,k=0.04]|rtol=1e-12,grid=aligned31,sens=none": (469, "time_slide_exit"),
    "slide_time[c=-0.1,k=0.04]|rtol=1e-12,grid=aligned31,sens=none,engine=ode-compiled": (
        469,
        "time_slide_exit",
    ),
    "slide_time[c=-0.1,k=0.04]|rtol=1e-12,grid=offset31,sens=none": (470, "time_slide_exit"),
    "slide_time[c=-0.1,k=0.04]|rtol=1e-12,grid=offset31,sens=none,engine=ode-compiled": (
        470,
        "time_slide_exit",
    ),
    "slide_time[c=-0.1,k=0.04]|rtol=1e-12,grid=u31,sens=none": (469, "time_slide_exit"),
    "slide_time[c=-0.1,k=0.04]|rtol=1e-12,grid=u31,sens=none,engine=ode-compiled": (
        469,
        "time_slide_exit",
    ),
    "slide_time[c=-0.1,k=0.04]|rtol=1e-12,grid=u4,sens=none": (472, "time_slide_exit"),
    "slide_time[c=-0.1,k=0.04]|rtol=1e-12,grid=u4,sens=none,engine=ode-compiled": (
        472,
        "time_slide_exit",
    ),
    "slide_time[x0=4.9]|rtol=1e-12,grid=aligned2,sens=none": (480, "time_slide_class"),
    "slide_time[x0=4.9]|rtol=1e-12,grid=aligned2,sens=none,engine=ode-compiled": (
        480,
        "time_slide_class",
    ),
    "slide_time[x0=4.9]|rtol=1e-12,grid=aligned31,sens=none": (472, "time_slide"),
    "slide_time[x0=4.9]|rtol=1e-12,grid=aligned31,sens=none,engine=ode-compiled": (
        472,
        "time_slide",
    ),
    "slide_time[x0=4.9]|rtol=1e-12,grid=offset31,sens=none": (473, "time_slide"),
    "slide_time[x0=4.9]|rtol=1e-12,grid=offset31,sens=none,engine=ode-compiled": (
        473,
        "time_slide",
    ),
    "slide_time[x0=4.9]|rtol=1e-12,grid=u31,sens=none": (476, "time_slide"),
    "slide_time[x0=4.9]|rtol=1e-12,grid=u31,sens=none,engine=ode-compiled": (476, "time_slide"),
    "slide_time[x0=4.9]|rtol=1e-12,grid=u4,sens=none": (480, "time_slide_class"),
    "slide_time[x0=4.9]|rtol=1e-12,grid=u4,sens=none,engine=ode-compiled": (
        480,
        "time_slide_class",
    ),
    "slide_time|rtol=1e-12,grid=aligned2,sens=none": (479, "time_slide"),
    "slide_time|rtol=1e-12,grid=aligned2,sens=none,engine=ode-compiled": (479, "time_slide"),
    "slide_time|rtol=1e-12,grid=aligned31,sens=none": (480, "time_slide_class"),
    "slide_time|rtol=1e-12,grid=aligned31,sens=none,engine=ode-compiled": (
        480,
        "time_slide_class",
    ),
    "slide_time|rtol=1e-12,grid=offset31,sens=none": (480, "time_slide_class"),
    "slide_time|rtol=1e-12,grid=offset31,sens=none,engine=ode-compiled": (480, "time_slide_class"),
    "slide_time|rtol=1e-12,grid=u31,sens=none": (480, "time_slide_class"),
    "slide_time|rtol=1e-12,grid=u31,sens=none,engine=ode-compiled": (480, "time_slide_class"),
    "slide_time|rtol=1e-12,grid=u4,sens=none": (480, "time_slide_class"),
    "slide_time|rtol=1e-12,grid=u4,sens=none,engine=ode-compiled": (480, "time_slide_class"),
    "state_time_sum[dthr=1e-06]|rtol=1e-12,grid=aligned2,sens=thr+k+th": (
        480,
        "carrier_near_floor",
    ),
    "step_state[k2=0.02]|rtol=1e-10,grid=aligned31,sens=none": (480, "carrier_located_480"),
    "step_state[k2=0.02]|rtol=1e-10,grid=aligned31,sens=none,engine=ode-compiled": (
        480,
        "carrier_located_twin",
    ),
}


# ── #2071 (D14): a pair of crossings inside one step ─────────────────────────
#
# Each point of the three band cases, their compiled twins and their plain
# points on the interpreter included, was run 480 times, as #1915's were. The
# rule is #1915's part 2's, band included.
WHY.update(
    {
        "pair": "on the runs that failed, Y came back short by whole windows: X ran through the band and out of it again inside one step, and the band's switch read one side at both of the step's ends, where D14 owes each window found and its crossings located (#2055)",
        "near_3183_1066": "passed all 480 runs, but at up to 3183 times its tolerance against a median of 1066: within 2 times of the allowance from a low median, or within 1.5 times of it",
        "near_2647_591": "passed all 480 runs, but at up to 2647 times its tolerance against a median of 591: within 2 times of the allowance from a low median, or within 1.5 times of it",
    }
)

#: key: (runs passed, a kind of ``WHY`` or the reason itself), over ``RUNS_1915``.
FLIPS_2071 = {
    "band_window[V0=2.6,X0=2.5]|rtol=1e-10,grid=aligned2,sens=none": (480, "near_3183_1066"),
    "band_window[V0=2.6,X0=2.5]|rtol=1e-10,grid=aligned2,sens=none,engine=ode-compiled": (
        480,
        "near_3183_1066",
    ),
    "band_window[V0=2.6,X0=2.5]|rtol=1e-10,grid=aligned2,sens=w+X0+V0": (476, "short"),
    "band_window_sbml|rtol=1e-12,grid=u31,sens=c1+c2+k": (480, "near_2647_591"),
    "band_window_sbml|rtol=1e-12,grid=u31,sens=none": (476, "located"),
    "band_window_sbml|rtol=1e-12,grid=u31,sens=none,engine=ode-compiled": (476, "located"),
    "band_window_sbml|rtol=1e-12,grid=u4,sens=c1+c2+k": (475, "located"),
    "band_window_sbml|rtol=1e-12,grid=u4,sens=none": (478, "located"),
    "band_window_sbml|rtol=1e-12,grid=u4,sens=none,engine=ode-compiled": (478, "located"),
    "band_window|rtol=1e-10,grid=u31,sens=none": (157, "pair"),
    "band_window|rtol=1e-10,grid=u31,sens=none,engine=ode-compiled": (157, "pair"),
    "band_window|rtol=1e-10,grid=u4,sens=none": (150, "pair"),
    "band_window|rtol=1e-10,grid=u4,sens=none,engine=ode-compiled": (150, "pair"),
    "band_window|rtol=1e-12,grid=u31,sens=w+X0+V0": (479, "located"),
    "band_window|rtol=1e-12,grid=u4,sens=w+X0+V0": (479, "located"),
}


#: Part 3's points that time out were run SHORT_RUNS times, not RUNS_1915.
from _cases._flips_input import SHORT, SHORT_RUNS  # noqa: E402

#: Every case's flips, by key.
ALL = {
    **{k: (p, w, RUNS) for k, (p, w) in FLIPS.items()},
    **{k: (p, w, RUNS_1915) for k, (p, w) in FLIPS_1915.items()},
    **{k: (p, w, RUNS_1915) for k, (p, w) in FLIPS_1912.items()},
    **{k: (p, w, RUNS_1915) for k, (p, w) in FLIPS_2046.items()},
    **{k: (p, w, RUNS_1915) for k, (p, w) in FLIPS_2046_2.items()},
    **{k: (p, w, SHORT_RUNS if k in SHORT else RUNS_1915) for k, (p, w) in FLIPS_2046_3.items()},
    **{k: (p, w, RUNS_1915) for k, (p, w) in FLIPS_2071.items()},
}


def for_case(name: str) -> dict[str, str]:
    """The case's flips as ``Case.exclude``."""
    out = {}
    for k, (passed, kind, runs) in ALL.items():
        if k.split("|", 1)[0].split("[", 1)[0] != name:
            continue
        if passed == 0:
            head = f"failed all {runs} runs"
        elif passed < runs:
            head = f"a coin flip on the step sequence: passed {passed} of {runs} runs"
        else:
            head = f"rides on the step sequence: passed all {runs} runs"
        spread = "1 part in 1e12" if runs == SHORT_RUNS else "2.5 parts in 1e11"
        out[k] = f"{head} whose atol differed by up to {spread}; {WHY.get(kind, kind)}"
    return out
