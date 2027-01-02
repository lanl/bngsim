- **An ODE run reads `rint(x)` of a species at an exact half as BNG does.**
  BNG's `rint(x)` takes a half up: `rint(0.5)` is 1, `rint(2.5)` is 3 and
  `rint(-1.5)` is -1. The default engine took the nearest even number, 0, 2 and
  -2, so a rate law `k*rint(X)` with X at rest on 0.5 never fired, and the run
  said nothing. Halves whose nearest even number is the one above, such as 1.5
  and -0.5, were right, and so were `round()` and runs with `switches="live"`.
