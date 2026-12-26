- **On the held engine, a model with a repeating beat no longer stops with a rate that is not
  a number where a second beat falls at the same time (issue #2059).** With `switches="held"`,
  where the two times differed only by rounding, a condition such as `phase >= 0`, which holds
  before and after a new beat starts, was taken for false for that moment. A piecewise with no
  `otherwise` then had no value, and the run was refused. BioModels' MODEL1006230027, a heart
  paced at 135 beats a minute and then at 220, runs again.
