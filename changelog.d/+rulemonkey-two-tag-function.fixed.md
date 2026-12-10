- **`method="rm"` and `RuleMonkeySession` ran a rate law of two local-function
  arguments at the wrong rate, with no error.** BNG2.pl writes `fA(x)*fB(y)`,
  like `f(x,y)`, as one function of two tags.
  `A%x(b) + B%y(a) -> A%x(b!1).B%y(a!1) fA(x)*fB(y)` bound 282.5 of 1,000 pairs
  where the network binds 444.4, and a `FunctionProduct` with a factor of two
  tags never fired. The vendored RuleMonkey is now 3.14.1
  (richardposner/RuleMonkey#183), which takes such a law apart into a factor
  for each place a tag sits and runs it at the network's rate (441.3). It
  refuses, as a `ModelError`, a law it cannot take apart: a sum or built-in
  function of tags in two reactants, and two tags in one reactant.
