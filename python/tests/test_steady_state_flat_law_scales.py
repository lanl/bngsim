"""steady_state() returns a column whose product is made by a law that is flat at rest.

P is made at the rate (X - ks/kd)^2, which is 0 at the steady state with a slope of 0
in X. The columns are asked for once more at the state a run from the answer ends at,
and compared, each entry over its species' size (ss_species_scales). The slope of 0 left P
coupled to nothing, and the run left it at 1e-27, which was then taken for its size: the
run had moved it by 100%, and the answer was refused as "not one a run stays at".

The expected values are closed forms, with P* = 0 and every slope of it 0.
"""

from __future__ import annotations

import bngsim
import numpy as np
import pytest

FED = """begin parameters
    1 ks 0.3
    2 kd 0.5
    3 x0 {x0}
end parameters
begin functions
    1 rate() {law}
end functions
begin species
    1 X() x0
    2 P() 0
end species
begin reactions
    1 0 1 ks
    2 1 0 kd
    3 0 2 rate
    4 2 0 kd
end reactions
begin groups
    1 Xo 1
end groups
"""

EXCHANGED = """begin parameters
    1 kf 1
    2 kr 1
    3 kd 0.5
end parameters
begin functions
    1 rate() (Ao-Bo)^2
end functions
begin species
    1 A() 1
    2 B() 0
    3 P() 0
end species
begin reactions
    1 1 2 kf
    2 2 1 kr
    3 0 3 rate
    4 3 0 kd
end reactions
begin groups
    1 Ao 1
    2 Bo 2
end groups
"""


def _columns(tmp_path, text, params, method):
    net = tmp_path / "m.net"
    net.write_text(text)
    result = bngsim.Simulator(bngsim.Model.from_net(net), method="ode").steady_state(
        sensitivity_params=params, method=method
    )
    assert result.converged
    return np.asarray(result.sensitivity)


@pytest.mark.parametrize("method", ["newton", "integration"])
@pytest.mark.parametrize("x0", [0, 0.6, 2])
@pytest.mark.parametrize("law", ["(Xo-ks/kd)^2", "(Xo-ks/kd)^3"])
def test_a_law_flat_at_rest(tmp_path, law, x0, method):
    """X* = ks/kd = 0.6."""
    columns = _columns(tmp_path, FED.format(law=law, x0=x0), ["ks", "kd"], method)
    assert columns[0] == pytest.approx([2, -1.2], rel=1e-6)
    assert columns[1] == pytest.approx([0, 0], abs=1e-6)


@pytest.mark.parametrize("method", ["newton", "integration"])
def test_a_law_flat_at_rest_with_a_conserved_total(tmp_path, method):
    """A* = kr/(kf + kr) of a total of 1, and B* the rest."""
    columns = _columns(tmp_path, EXCHANGED, ["kf", "kr", "kd"], method)
    assert columns[0] == pytest.approx([-0.25, 0.25, 0], abs=1e-6)
    assert columns[1] == pytest.approx([0.25, -0.25, 0], abs=1e-6)
    assert columns[2] == pytest.approx([0, 0, 0], abs=1e-6)
