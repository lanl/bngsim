- **`method="nf"` makes the new bond of a rule that moves a bond to its first
  reactant.** For `Z(l) + A(b!1).B(a!1) -> Z(l!1).A(b!1) + B(a)`, NFsim broke
  the A-B bond and left out the Z-A bond, with no error, so the run lost its
  complexes. The same rule with its reactants in the other order was right. A
  rule that puts a molecule into a chain or a ring could lose one or both new
  bonds. The NFsim that ships with BioNetGen 2.9.5 has the same fault. ODE, SSA and
  RuleMonkey runs were not affected.
