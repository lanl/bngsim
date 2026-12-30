- **The held engine runs a model with no species (issue #2059).** Such a model has only
  parameters and rules, so its outputs are formulas of the time. `switches="held"` refused it.
  It now gives the same results as the previous engine.
