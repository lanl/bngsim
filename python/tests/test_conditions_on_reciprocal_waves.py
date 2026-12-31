"""A clock condition on ``sec``, ``csc`` or ``cot`` switches at each pole.

Each changes sign where the wave under it is 0, through infinity. ``tan`` and
``1/cos`` were scheduled there and these three were not: ``if(sec(w*time())>0,
c, 2*c)`` never switched, and Y(20) read 20 for 29.42. The oracle is the time
that the same condition on the wave itself holds, in closed form.
"""

from __future__ import annotations

import math

import bngsim
import pytest

W = 1 / 3
END = 20.0


def _time_above(holds) -> float:
    """How long ``holds`` is true on [0, END]: it changes only at quarter turns."""
    quarter = math.pi / 2 / W
    edges = [0.0]
    while edges[-1] + quarter < END:
        edges.append(edges[-1] + quarter)
    edges.append(END)
    return sum(b - a for a, b in zip(edges, edges[1:], strict=False) if holds(W * (a + b) / 2))


@pytest.mark.parametrize(
    ("condition", "holds"),
    [
        ("sec(w*time())>0", lambda u: math.cos(u) > 0),
        ("sec(w*time())>0.5", lambda u: math.cos(u) > 0),
        ("csc(w*time())>0", lambda u: math.sin(u) > 0),
        ("cot(w*time())>0", lambda u: math.tan(u) > 0),
        ("0<cot(w*time())", lambda u: math.tan(u) > 0),
        ("tan(w*time())>0", lambda u: math.tan(u) > 0),
    ],
)
def test_the_condition_switches_at_every_pole(tmp_path, condition, holds):
    net = tmp_path / "m.net"
    net.write_text(
        f"begin parameters\n 1 w {W!r}\n 2 c 1\nend parameters\n"
        f"begin functions\n 1 f() if({condition},c,2*c)\nend functions\n"
        "begin species\n 1 Y() 0\nend species\n"
        "begin reactions\n 1 0 1 f\nend reactions\n"
        "begin groups\n 1 Yobs 1\nend groups\n"
    )
    result = bngsim.Simulator(bngsim.Model.from_net(net), method="ode").run(
        t_span=(0, END), n_points=5, rtol=1e-9, atol=1e-12
    )
    assert result.species[-1, 0] == pytest.approx(2 * END - _time_above(holds), rel=1e-8)
