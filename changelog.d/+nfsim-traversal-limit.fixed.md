- **`method="nf"` and `NfsimSession` ran a model with a pattern that joins
  molecules with `.` and no bond (`L(r).R(l)`) under too small a traversal
  limit, and gave wrong counts with no error.** NFsim's command line sets no
  limit there, since such a pattern can match molecules any distance apart in a
  complex; bngsim set one more than the molecules in the largest pattern. With
  A and B six bonds apart, `A(s~U).B(t~0) -> A(s~P).B(t~0)` gave A(s~P) 9.3
  where the network gives 60. bngsim now sets the limit as NFsim's command line
  does. A model with such a pattern that forms large complexes runs right but
  slower: RuleMonkey's ring-forming `rm_tlbr_rings` takes about 25 times as
  long, and `method="rm"` runs it right in less time than the old, wrong run.
  A `traversal_limit` below 1, below NFsim's limit, or any where it sets none
  for such a pattern, now raises a `UsageError`: on `rm_tlbr_rings`,
  `traversal_limit=5` bound 3 to 5 times the ligand an exact SSA does.
