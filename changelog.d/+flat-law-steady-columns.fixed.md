- **`steady_state(sensitivity_params=...)` no longer refuses a right answer because a rate
  law is flat at the steady state.** With P made at the rate `(X - ks/kd)^2`, P is 0 at
  the steady state, and the law has a slope of 0 in X there. The check that a run stays at
  the returned state compared the 1e-27 that rounding left of P with itself, found that it
  had moved by 100%, and raised `SimulationError`: "the state the solve returned is not
  one a run stays at".
