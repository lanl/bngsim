- **The nightly parity check alerts when bngsim and RoadRunner stop agreeing on a model
  the SSA screen judged over a shorter or longer time span than asked for.** Such a row
  is a provisional difference even while the two agree, so a later disagreement read as
  no change. These rows now have labels of their own, `partial_horizon_diverged` and
  `extended_horizon_diverged`. The screen also reports a disagreement over a longer
  span, which it used to leave out. No model disagreed in this way on the 22 nights
  checked.
