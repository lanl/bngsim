"""The engine a parity leg's ODE runs take for a model's switches (issue #2053).

``Simulator(model, switches="held")`` runs a model on the held engine, which
sets each switch's branch at crossings it schedules ahead of the run (#1781,
phase 3); ``"live"``, the default, is today's engine. Each ODE leg's runner
takes ``--switches``, so that any leg can run on the held engine by hand or
from the nightly's ``switches`` input, its verdicts compared with the leg's
baseline as usual. The legs do not run on both engines each night.

The option goes to the Simulators of the leg's ODE runs only: another method
(SSA, PSA, NFsim) and another engine (diffrax, AMICI, the reference engines)
run as they do on ``"live"``. With ``"live"`` every Simulator is built exactly
as before the option existed.
"""

from __future__ import annotations

#: ``Simulator``'s ``switches=`` values (``bngsim._held_engine.SWITCHES``;
#: ``parity_checks/tests/test_switches_option.py`` keeps the two the same).
SWITCHES = ("live", "held")

HELP = (
    "the engine for the model's switches in bngsim's ODE runs, Simulator(switches=...): "
    "'live' (the default) today's engine, 'held' the held engine, which refuses by name "
    "what it does not take yet (issue #2053)"
)


def add_switches_arg(parser) -> None:
    """``--switches {live,held}`` on a runner's ``argparse`` parser."""
    parser.add_argument("--switches", choices=SWITCHES, default="live", help=HELP)


def simulator_kwargs(switches: str | None) -> dict:
    """The ``Simulator`` keyword arguments for ``switches``: none for
    ``"live"`` (or None), so today's runs are built as they always were."""
    if switches in (None, "live"):
        return {}
    if switches not in SWITCHES:
        raise ValueError(f"switches must be one of {SWITCHES}, got {switches!r}")
    return {"switches": switches}
