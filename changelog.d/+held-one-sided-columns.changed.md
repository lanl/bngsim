- **`Simulator(model, switches="held")` gives a slope where a fitted delay is 0
  (issue #2060).** At a delay of 0, a switch time falls on another switch time, on the
  start of the run, or on the event that sets it. The solution then has one slope for a
  longer delay and another for a shorter one. The held engine refused the sensitivity
  in the first case, so a fit whose delay reached its lower bound of 0 stopped with an
  error, and returned 0 with no warning in the other two, as the previous engine still does.
  It now returns the slope for the parameter increasing, raises
  `bngsim.OneSidedSensitivityWarning`, and lists the column in
  `Result.one_sided_sensitivities`. It does the same where a run with
  `carry_sensitivities=True` starts on a switch time that the run before it ended on, and
  a dose or a new parameter value comes between them. A switch time that falls on a
  crossing of the state or on another event is refused as before.
