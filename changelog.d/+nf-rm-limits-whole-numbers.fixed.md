- **`traversal_limit`, `gml` and `molecule_limit` (on `Simulator`,
  `NfsimSession` and `RuleMonkeySession`, and the sessions'
  `set_molecule_limit`) dropped a fraction, read a string, and let a value
  past a C++ `int` reach the bindings.** `traversal_limit=4.9` was refused as
  4, 5.9 ran as 5, `"6"` ran as 6, and `2**31` raised pybind11's
  `TypeError: incompatible function arguments`. A value that is not a whole
  number now raises an `ArgumentTypeError` (a bool, a string or another
  non-number) or a `UsageError` (a fraction, a NaN or a value past the int),
  naming the argument. A float, `Fraction`, `Decimal` or 0-d array that is a
  whole number, such as `gml=1e6`, is taken as that number, judged exactly:
  `Decimal("4.9999999999999999999")` is refused, not rounded to 5.
