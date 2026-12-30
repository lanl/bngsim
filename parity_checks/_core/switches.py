"""The engine a parity leg's ODE runs take for a model's switches (issues #2053, #2060).

``Simulator(model)`` runs an ODE model on the held engine, which sets each
switch's branch at crossings it schedules ahead of the run (#1781, phase 3).
``Simulator(model, switches="live")`` runs it on the engine that was the
default before #2060, which stays selectable until #2064. Each ODE leg's runner
takes ``--switches``, so that any leg can run on the previous engine by hand or
from the nightly's ``switches`` input, its verdicts compared with the leg's
baseline as usual. The legs do not run on both engines each night.

The option goes to the Simulators of the leg's ODE runs only: another method
(SSA, PSA, NFsim) and another engine (diffrax, AMICI, the reference engines)
take no ``switches``.
"""

from __future__ import annotations

#: ``Simulator``'s ``switches=`` values (``bngsim._held_engine.SWITCHES``;
#: ``parity_checks/tests/test_switches_option.py`` keeps the two the same).
SWITCHES = ("held", "live")

HELP = (
    "the engine for the model's switches in bngsim's ODE runs, Simulator(switches=...): "
    "'held' (the default) bngsim's own default, which refuses by name what it does not "
    "take, 'live' the engine that was the default before issue #2060"
)


def add_switches_arg(parser) -> None:
    """``--switches {held,live}`` on a runner's ``argparse`` parser."""
    parser.add_argument("--switches", choices=SWITCHES, default="held", help=HELP)


def simulator_kwargs(switches: str | None) -> dict:
    """The ``Simulator`` keyword arguments for ``switches``: the engine by name,
    so that a report's ``switches`` is the engine that ran, or none for None,
    which leaves the choice to bngsim."""
    if switches is None:
        return {}
    if switches not in SWITCHES:
        raise ValueError(f"switches must be one of {SWITCHES}, got {switches!r}")
    return {"switches": switches}
