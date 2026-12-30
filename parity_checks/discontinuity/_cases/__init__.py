"""Every case of the discontinuity suite (issue #1912), validated on import,
so a case written wrongly fails the collection of every test that reads it.

A family's cases live in a module of their own; add it to ``_FAMILIES``."""

from __future__ import annotations

from _cases import (
    _flips,
    _flips_input,
    bend,
    clock,
    coincident,
    coupling,
    event,
    gap,
    gap2,
    gap3,
    pair,
    parked,
    pulse,
    residual,
    sawtooth,
    slide,
    step,
)

_FAMILIES = (
    pulse,
    step,
    sawtooth,
    bend,
    event,
    clock,
    parked,
    coincident,
    coupling,
    residual,
    slide,
    gap,
    gap2,
    gap3,
    pair,
)

# #2046 part 3 (G12): every case with a state switch also runs its plain points
# on the compiled code, beside ``ode``'s, which are the interpreter's.
CASES = tuple(gap3.with_twins(c) for m in _FAMILIES for c in m.CASES)
BY_NAME = {c.name: c for c in CASES}

# The points whose outcome rides on the step sequence (``_flips``).
for _c in CASES:
    _c.exclude = {**_c.exclude, **_flips_input.excluded(_c.name)}
_stray = set(_flips.FLIPS) - {k for c in CASES for k in c.exclude}
if _stray:
    raise ValueError(f"_flips names points no case sweeps: {sorted(_stray)[:3]}")

if len(BY_NAME) != len(CASES):
    raise ValueError("two cases share a name")
for _c in CASES:
    _c.validate()
