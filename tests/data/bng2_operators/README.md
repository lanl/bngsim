# BNG2.pl's operators `**`, `!`, `~` and `~=`

Models that use the operators BNG2.pl takes and ExprTk does not have. BioNetGen
2.9.6's BNG2.pl wrote the `.net` and `.xml` files, with `BNGPATH` set to that
version:

```
perl BNG2.pl operators.bngl
perl BNG2.pl engine.bngl
```

- `operators.*`: 37 expressions picked by hand and 40 made at random, without
  brackets wherever BNG2.pl's grammar needs none, as a parameter, as a function of
  the parameters and as one of observables that hold the same values. BNG2.pl's
  own value of each parameter is its `value=` in the XML, to eight digits.
- `operators_moved.values`: those values with the six base parameters changed as
  the first line says, from a second run of BNG2.pl.
- `engine.*` and `ramp.tfun`: an energy pattern, an activation energy, a table
  function's wrapper and a function of an observable.
