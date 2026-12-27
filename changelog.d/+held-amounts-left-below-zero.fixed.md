- **The held engine no longer refuses a run because an amount came out of the solver a little
  below 0 (issue #2059).** An amount that should be 0 can come out slightly negative, within the
  solver's error. A power such as `P^2.002`, or a logarithm, has no value there. Both engines
  take such an amount as 0 inside their steps, but with `switches="held"` a run could still stop
  at a switch or an event, with `solver.branch_not_finite`, `run.failed` or `solver.chattering`.
  This stopped BioModels' MODEL9811206584 as published, and MODEL0911120000 and
  BIOMD0000000480 when a fit moved their parameters by 0.1%.
