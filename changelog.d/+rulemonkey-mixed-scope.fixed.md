- **`method="rm"` and `RuleMonkeySession` ran a function that reads one
  observable both through its tag and bare at the wrong rate, with only a
  warning.** In `f(x) = k*(Aon + Aon(x))` the network reads the bare `Aon` as
  the system-wide count; RuleMonkey read it at the tagged molecule, so
  `A%x(s~0) -> A%x(s~1) f(x)` never fired (500 A's on at t = 1, where the
  network gives 1037.2). It is now refused as a `ModelError` wherever
  RuleMonkey reports such a read, even in a function no rule uses. NFsim
  refused it already.
