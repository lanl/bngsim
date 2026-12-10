- **A component with two bonds (`A(b!1!2)`) ran wrong on both network-free
  engines, or ended the Python process.** `A(b!?) + C(a) -> A(b!1).C(a!1)`, on
  an A bound already, gave `B().C()` 0.0 on `method="rm"` where the network
  gives 68.2, and never fired on `method="nf"`. NFsim ended the Python process
  on such a seed species (exit code 1) or observable (exit code 0, no error),
  and dropped a rule whose product writes one. RuleMonkey 3.14.1
  (richardposner/RuleMonkey#171) refuses such a species or pattern when it
  reads the XML, as a `ModelError`, and stops the run at the firing that would
  make one. bngsim refuses all of these on NFsim and `NfsimSession` before
  NFsim reads the XML. RuleMonkey's other errors in reading an XML file are a
  `ModelError` too; they were a bare `RuntimeError`.
