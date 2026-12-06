"""Issue #2191: a chunked model's df/dp shard blocks, run end to end.

A forward-sensitivity Simulator built chunked, with blocks of two reactions'
terms, gives the flat build's sensitivities to the bit, on whichever backend the
run picks: MIR on the mir.yml leg (``BNGSIM_CODEGEN_JIT=mir``), MSVC on
windows-tail.yml, cc elsewhere. test_chunked_dfdp.py holds the emitter's own
tests, which build with cc on every leg.

In the network, k1 and k2 are the rate constants of three reactions each and k3
of two, so at two reactions' terms to a block the cases of k1 and k2 span
blocks and share one. A species is fixed, and the last reaction has either a
Functional rate law whose derivatives read an observable, so every block takes
``obs``, or a Michaelis-Menten one, whose terms are braced blocks of their own.
"""

from __future__ import annotations

import os

import bngsim
import numpy as np
import pytest
from bngsim import _codegen as cg

_NET = """\
begin parameters
1 k1 0.5
2 k2 0.25
3 k3 1.5
4 kf 0.8
5 Km 1.5
end parameters
{functions}begin species
1 A() 10
2 B() 1
3 C() 0.5
4 E() 2
5 $F() 3
end species
begin reactions
1 1 2 k1 #_R1
2 2 3 k2 #_R2
3 3 1 k1 #_R3
4 1,2 3 k3 #_R4
5 2,3 1 k1 #_R5
6 1,5 2 k3 #_R6
7 3 2 k2 #_R7
8 2 1 k2 #_R8
9 {reaction} #_R9
end reactions
begin groups
1 Atot 1,2
end groups
"""

_FORMS = {
    "functional": {
        "functions": "begin functions\n1 fsat() kf*Atot/(Km + Atot)\nend functions\n",
        "reaction": "3 4 fsat",
    },
    "michaelis-menten": {"functions": "", "reaction": "1,4 3,4 MM kf Km"},
}


def _has_backend() -> bool:
    try:
        cg._find_c_compiler()
        return True
    except Exception:  # noqa: BLE001 - no compiler is not an error where MIR is built
        return bool(getattr(bngsim, "HAS_MIR", False))


@pytest.mark.skipif(not _has_backend(), reason="no codegen backend available")
@pytest.mark.parametrize("form", list(_FORMS))
def test_a_sensitivity_run_gives_the_flat_ones_numbers(form, tmp_path, monkeypatch):
    """The source each run built is caught on its way to the backend, to show
    that one had the blocks and the other did not."""
    net = tmp_path / f"{form}.net"
    net.write_text(_NET.format(**_FORMS[form]))
    built: list[str] = []
    generate = cg.generate_combined_from_model

    def spy(*args, **kwargs):
        out = generate(*args, **kwargs)
        built.append(out[0])
        return out

    monkeypatch.setattr(cg, "generate_combined_from_model", spy)
    monkeypatch.setenv("BNGSIM_CODEGEN_CHUNK_SIZE", "2")

    def run(chunked: bool):
        monkeypatch.setenv("BNGSIM_CODEGEN_CHUNK", "on" if chunked else "off")
        cache = tmp_path / ("chunked" if chunked else "flat")
        cache.mkdir()
        monkeypatch.setattr(cg, "CACHE_DIR", cache)
        built.clear()
        model = bngsim.Model.load(str(net))
        sim = bngsim.Simulator(model, method="ode", sensitivity_params=model.primary_param_names)
        result = sim.run(t_span=(0.0, 5.0), n_points=11)
        (src,) = built
        assert "bngsim_codegen_sens_rhs" in src
        assert ("dfdp_blk_001(" in src) is chunked and ("dfdp_ts_blk_001(" in src) is chunked
        if form == "functional" and chunked:
            assert "const double* obs, double* dfdp_out) {" in src
        return sim.codegen_backend, np.asarray(result.sensitivities), np.asarray(result.species)

    flat, chunked = run(False), run(True)
    assert chunked[0] == flat[0] != "exprtk"
    if os.environ.get("BNGSIM_CODEGEN_JIT") == "mir":
        assert chunked[0] == "mir"
    assert flat[1].shape[-1] == 5 and np.all(np.any(flat[1], axis=(0, 1)))
    assert np.array_equal(chunked[1], flat[1])
    assert np.array_equal(chunked[2], flat[2])
