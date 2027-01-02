- **An ODE run reads `rint(x)` of a species at an exact half as BNG does.**
  Where a species sat at 0.5, 2.5 or 4.5, the default engine rounded it to the
  even number below, so a rate law `k*rint(X)` was 0 at X = 0.5 and 2 at
  X = 2.5, where BNG's `floor(x + 0.5)` gives 1 and 3. The run said nothing.
  Halves such as 1.5, whose even number is the one above, were right, and so
  were `round()` and runs with `switches="live"`.
