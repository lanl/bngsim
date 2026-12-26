- **`net_to_sbml` and `write_sbml` keep the grouping of a comparison under a
  unary plus.** `(+(a!=b))<c` compares the truth value of `a!=b` with `c`, and
  was written as `a!=b && b<c`, with no warning.
