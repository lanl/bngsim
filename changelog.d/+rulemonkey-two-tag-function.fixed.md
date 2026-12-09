- **RuleMonkey ran a rate law of two local-function arguments at the wrong
  rate, with no error.** BNG2.pl writes `fA(x)*fB(y)`, like `f(x,y)`, as one
  function of two tags. `A%x(b) + B%y(a) -> A%x(b!1).B%y(a!1) fA(x)*fB(y)`
  bound 282.5 of 1,000 pairs on `method="rm"` where the network binds 444.4. A
  `FunctionProduct` with both tags in one reactant ran as low, or never fired.
  RuleMonkey and its session now refuse these rules. A
  `FunctionProduct("fA(x)","fB(y)")` with one tag in each reactant still runs,
  at the network's rate on both engines.
