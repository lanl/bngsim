- **A local function tagged on a molecule the rule does not change ran too fast
  on `method="nf"` and `method="rm"`.** BioNetGen's network makes one reaction
  for each place a rule acts. Both engines counted that place once for each
  molecule the tag could land on, so `A(b!1,s~0).B%x(a!1) -> A(b!1,s~1).B%x(a!1)
  f(x)` acted twice as often as it should on an A that carries two B's: 630
  where the network gives 393.5, with no error. Both engines, and their
  sessions, now refuse such a rule with a `ModelError` that names it. NFsim
  reads a tag on the whole pattern (`%x:`) on the pattern's first molecule, so
  `%x:B(a!1).A(b!1,s~0)` ran there at 625 against 393.5; NFsim refuses it and
  RuleMonkey runs it. A rule whose changed molecules fix the tagged one (a
  single bond site, or the other copies listed free or changed by the rule)
  and a tag in a reactant the rule does not change still run.
