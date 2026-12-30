"""The points of the discontinuity suite whose outcome changes, or nearly
does, as the step sequence moves by an ulp or so: left out of the sweep and the
PR slice, with their counts.

Every point of every case is run at the committed atol and at ``atol_ratio*(1 +
d)`` for values of d up to 2.5e-11 in size, which moves the step sequence and
nothing else: 545 runs of each of #1914's 14 cases, 480 of every other but
``many_switches_3000``, whose runs take minutes: 24. A point is here if it
passed on some of those runs and failed on others, or passed them all but came
within 1.5 times its allowance, or within 2 times of it from a median at most
two thirds of that, so that another platform's last digits might carry it past.
Every other point kept its outcome on every run.

The list is what those runs found, not a bound: a point outside it can still
change outcome on another step sequence. A single new row of these kinds in the
nightly's diff, after a change that moves the step sequence, is that and not a
regression.

This table is written by ``discontinuity_draws.py flips`` from draw records of
the held engine, the default (#2060): edit ``_flips_input.py`` and regenerate
it, rather than editing it here.
"""

from __future__ import annotations

#: Why the failing runs failed, by kind.
WHY: dict[str, str] = {
    "log_code": "every run refuses at log(X)'s surface, as D8 asks, but on the runs that failed CVODES gave out just before it, so the refusal names the solver's stop (solver.stalled or run.failed) and not solver.branch_not_finite",
    "onset_ulp": "on the runs that failed, dX/don at the row on the onset was read an ulp or so past it: the column goes as k1*s^0.2 in the time s since the onset, so an ulp there moves it from 0 to about 1.7e-3",
    "gauss_floor": "on the runs that failed, the w column came back past its allowance at rtol 1e-12, at up to 3 times it: a solver that takes the narrow pulse in steps of its own choosing reaches a floor there, AMICI too (G11)",
}

#: key: (runs passed, runs, a kind of ``WHY`` or the reason itself).
FLIPS: dict[str, tuple[int, int, str]] = {
    "abs_pow[kd=0.4]|rtol=1e-12,grid=u4,sens=kd+x0": (
        480,
        480,
        "at up to 730 times its tolerance against a median of 687: near enough its allowance to pass it on another step sequence",
    ),
    "counter_onset_sbml|rtol=1e-06,grid=u11,sens=on": (454, 480, "onset_ulp"),
    "counter_onset_sbml|rtol=1e-08,grid=u11,sens=on": (478, 480, "onset_ulp"),
    "gauss_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-12,grid=aligned31,sens=kx+k_clock+c+w": (
        312,
        545,
        "gauss_floor",
    ),
    "gauss_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-12,grid=offset31,sens=kx+k_clock+c+w": (
        312,
        545,
        "gauss_floor",
    ),
    "gauss_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-12,grid=u31,sens=kx+k_clock+c+w": (
        312,
        545,
        "gauss_floor",
    ),
    "log_surface[kd=0.4]|rtol=1e-10,grid=aligned2,sens=kd+x0": (479, 480, "log_code"),
    "log_surface[kd=0.4]|rtol=1e-10,grid=aligned31,sens=kd+x0": (478, 480, "log_code"),
    "log_surface[kd=0.4]|rtol=1e-10,grid=offset31,sens=kd+x0": (478, 480, "log_code"),
    "log_surface[kd=0.4]|rtol=1e-10,grid=u31,sens=kd+x0": (478, 480, "log_code"),
    "log_surface[kd=0.4]|rtol=1e-12,grid=aligned2,sens=kd+x0": (385, 480, "log_code"),
    "log_surface[kd=0.4]|rtol=1e-12,grid=aligned31,sens=kd+x0": (345, 480, "log_code"),
    "log_surface[kd=0.4]|rtol=1e-12,grid=offset31,sens=kd+x0": (348, 480, "log_code"),
    "log_surface[kd=0.4]|rtol=1e-12,grid=u31,sens=kd+x0": (345, 480, "log_code"),
    "log_surface[kd=0.4]|rtol=1e-12,grid=u4,sens=kd+x0": (359, 480, "log_code"),
    "log_surface|rtol=1e-10,grid=aligned2,sens=kd+x0": (467, 480, "log_code"),
    "log_surface|rtol=1e-10,grid=aligned31,sens=kd+x0": (479, 480, "log_code"),
    "log_surface|rtol=1e-10,grid=offset31,sens=kd+x0": (479, 480, "log_code"),
    "log_surface|rtol=1e-10,grid=u31,sens=kd+x0": (479, 480, "log_code"),
    "log_surface|rtol=1e-10,grid=u4,sens=kd+x0": (467, 480, "log_code"),
    "log_surface|rtol=1e-12,grid=aligned2,sens=kd+x0": (397, 480, "log_code"),
    "log_surface|rtol=1e-12,grid=aligned31,sens=kd+x0": (403, 480, "log_code"),
    "log_surface|rtol=1e-12,grid=offset31,sens=kd+x0": (415, 480, "log_code"),
    "log_surface|rtol=1e-12,grid=u31,sens=kd+x0": (403, 480, "log_code"),
    "log_surface|rtol=1e-12,grid=u4,sens=kd+x0": (397, 480, "log_code"),
    "triangle_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-12,grid=aligned2,sens=kx+k_clock+c+w": (
        545,
        545,
        "at up to 2709 times its tolerance against a median of 824: near enough its allowance to pass it on another step sequence",
    ),
    "triangle_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-12,grid=offset31,sens=kx+k_clock+c+w": (
        545,
        545,
        "at up to 2669 times its tolerance against a median of 925: near enough its allowance to pass it on another step sequence",
    ),
    "triangle_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-12,grid=u31,sens=kx+k_clock+c+w": (
        545,
        545,
        "at up to 2598 times its tolerance against a median of 888: near enough its allowance to pass it on another step sequence",
    ),
    "triangle_clock[T0=-49.95,c=0.04999999999999716]|rtol=1e-12,grid=u4,sens=kx+k_clock+c+w": (
        545,
        545,
        "at up to 2521 times its tolerance against a median of 634: near enough its allowance to pass it on another step sequence",
    ),
}
