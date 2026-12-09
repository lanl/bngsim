- **A local function tagged on a molecule the rule does not change ran at the
  wrong rate on `method="nf"` and `method="rm"`, with no error.** BioNetGen's
  network makes one reaction for each place a rule acts. Both engines counted
  that place once for each molecule the tag could land on, so
  `A(b!1,s~0).B%x(a!1) -> A(b!1,s~1).B%x(a!1) f(x)` acted twice as often as it
  should on an A that carries two B's: 630 where the network gives 393.5. Both
  engines, and their sessions, now refuse such a rule with a `ModelError` that
  names it. NFsim also reads a tag on the whole pattern (`%x:`) on the
  pattern's first molecule, and an unchanged tagged molecule written first can
  make it miss changed ones (246 against 393.5). NFsim refuses those patterns,
  and RuleMonkey runs them. A rule whose changed molecules fix the tagged one,
  and a tag in a reactant the rule does not change, still run.
