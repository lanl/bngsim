- **A component with two bonds (`A(b!1!2)`) ran wrong on both network-free
  engines, or ended the Python process.** `A(b!?) + C(a) -> A(b!1).C(a!1)`, on
  an A bound already, gave `B().C()` 0.0 on `method="rm"` where the network
  gives 68.2, and made no bond on `method="nf"`. NFsim ended the Python process
  on such a seed species (exit code 1), failed to load such an observable, and
  dropped a rule whose product writes one. Both engines bound no C where a rule
  binds `A(b)` and deletes the B bound there (`DeleteMolecules`), where the
  network binds 50.0 of 100. RuleMonkey 3.14.1 (richardposner/RuleMonkey#171)
  refuses such a species or pattern when it reads the XML, stops the run at
  the firing that would make a second bond, and runs the deletion right.
  bngsim refuses all of these on NFsim and `NfsimSession` before NFsim reads
  the XML. RuleMonkey's errors in reading an XML file that start `XML: ` or
  `XML parse error: ` are a `ModelError`; they were a bare `RuntimeError`.
