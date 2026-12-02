"""The SBML loader's undefined-piecewise parameter, as the writers carry it.

An SBML ``piecewise`` with no ``otherwise`` is undefined where none of its
pieces holds (issue #2114). The loader reads it there as an internal parameter
that holds NaN, ``_piecewise_undefined``. BioNetGen has no NaN literal: BNG2.pl
refuses ``nan`` and ``0/0`` as a parameter's value, and reads ``0/0`` inside a
function, whose body muParser evaluates at run time. So the ``.bngl`` and
``.net`` writers write the value there as ``(0/0)`` and leave the parameter out;
a parameter whose own expression reads it has no BioNetGen form, which they
report as lossy. The SBML writer writes the ``piecewise`` with no ``otherwise``
again, as it was read.
"""

from __future__ import annotations

import math
import re
from typing import Any

UNDEFINED_PREFIX = "_piecewise_undefined"


def undefined_names(core: Any) -> frozenset[str]:
    """The loader's undefined-piecewise parameters of *core*. By name and flag
    first: ``codegen_data()`` is too dear to build for every model written."""
    names = list(core.param_names)
    if not any(n.startswith(UNDEFINED_PREFIX) for n in names):
        return frozenset()
    return frozenset(
        n
        for n, is_internal in zip(names, core.param_is_internal, strict=True)
        if is_internal and n.startswith(UNDEFINED_PREFIX) and math.isnan(core.get_param(n))
    )


def name_pattern(names: frozenset[str]) -> re.Pattern[str]:
    """A whole-word match of any of *names*."""
    return re.compile(
        r"(?<![A-Za-z0-9_])(" + "|".join(map(re.escape, sorted(names))) + r")(?![A-Za-z0-9_])"
    )


def inline_undefined(data: dict, core: Any) -> tuple[dict, frozenset[str], list[str]]:
    """*data* (``core.codegen_data()``) with the undefined-piecewise parameter
    written as ``(0/0)`` in the function, reaction and observable bodies that
    read it; the parameter's names, whose rows stay (writers look a parameter
    up by its index) and which a writer leaves out of its parameter lines; and
    the parameters whose own expression reads it, which a BioNetGen file cannot
    carry, written with 0 there best effort."""
    names = undefined_names(core)
    if not names:
        return data, names, []
    pattern = name_pattern(names)
    for kind in ("functions", "reactions", "observables"):
        for row in data.get(kind, ()):
            for key, value in row.items():
                if isinstance(value, str) and pattern.search(value):
                    row[key] = pattern.sub("(0/0)", value)
    unwritable = sorted(
        p["name"]
        for p in data["parameters"]
        if p["name"] not in names
        and isinstance(p.get("expression"), str)
        and pattern.search(p["expression"])
    )
    for row in data["parameters"]:
        if row["name"] in unwritable:
            row["expression"] = pattern.sub("0", row["expression"])
    return data, names, unwritable
