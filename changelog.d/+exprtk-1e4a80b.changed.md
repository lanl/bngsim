- **ExprTk is upstream's current master, 1e4a80b, up from 66883f0.** The new
  header fixes memory leaks when the parser rejects an expression and the
  bounds checks on vector access, makes `break` or `continue` outside a loop an
  error, and guards some vector functions. None of these reaches bngsim's
  expressions, which use no vectors or loops; no math function changed. ExprTk
  error messages numbered 249 and up are now two higher.
