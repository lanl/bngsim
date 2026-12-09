- **RuleMonkey ran a rate law that is one local function of two tags at about
  half its rate, with no error.** BNG2.pl writes `fA(x)*fB(y)`, like `f(x,y)`,
  as one function of two tags. `A(b)%x + B(a)%y -> A(b!1).B(a!1) fA(x)*fB(y)`
  bound 282.5 of 1,000 pairs on `method="rm"` where the network binds 444.4.
  RuleMonkey and its session now refuse such a rule. The same law written as
  `FunctionProduct("fA(x)","fB(y)")` runs at the network's rate on both
  engines.
