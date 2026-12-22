- **An event on a stepped clock trigger is no longer skipped in a run with
  sensitivities.** A trigger such as `at (floor((time % 24)/6) >= 2)` or
  `at ((time % 24.5) > 12)`, whose times only evaluating it places, was seen in
  such a run only where a solver step happened to end while it was true. With
  few output rows a dose was missed with nothing said: 0 for 1.653 at `t = 30`,
  and columns of zeros. The run now ends a step just past each change of the
  trigger, on `time` or on a counter that advances at a rate of 1, so the dose
  is given whatever the output rows. A run without sensitivities was right and
  takes the same steps as before. A trigger that changes more than a million
  times in a run is refused with sensitivities too now, as it was without.
  Rerun a fit or a sensitivity analysis whose model has such an event.
