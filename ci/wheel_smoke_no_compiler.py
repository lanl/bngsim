"""Wheel smoke test: forward sensitivities on a machine with no C compiler.

Issue #1852. Forward sensitivities compile the model's derivatives. Every wheel
carries the MIR JIT, which compiles the same C in-process, and codegen falls back
to it where no C toolchain can build; before, such a run raised
``CodegenToolchainError`` (issue #1690). The test suites always have a compiler
(mir.yml selects MIR by name and never takes the compilers off ``PATH``), so this
is the one place the case MIR is for is run.

Each case runs in a child process with an empty codegen cache, so nothing a run
before it built is reused:

- **no compiler**: ``PATH`` empty and ``CC`` unset, as in #1690's repro. The run
  must use MIR (``codegen_backend == "mir"``).
- **a compiler that builds nothing** (not on Windows): ``CC`` names ``false``,
  which exits 1, as ``/usr/bin/cc`` does on a Mac without the Command Line
  Tools. The first build fails, the toolchain's verdict is kept, and the run
  must fall back to MIR in the same call.
- **a compiler** (where one is on ``PATH``): ``cc`` must still be used, since it
  makes faster code.

``A -> 0`` at rate k from A(0) = 100 has dA/dk = -t * 100 * exp(-k t); each run's
sensitivity is checked against it. Self-contained like the other smoke tests:
bngsim and numpy only, no data files. Run: ``python ci/wheel_smoke_no_compiler.py``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile

import bngsim

CHILD = r"""
import json, math, sys, tempfile
from pathlib import Path
import numpy as np
import bngsim

NET = (
    "begin parameters\n 1 k 0.1\nend parameters\n"
    "begin species\n 1 A() 100\nend species\n"
    "begin reactions\n 1 1 0 k\nend reactions\n"
)
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "decay.net"
    path.write_text(NET)
    model = bngsim.Model.from_net(str(path))
sim = bngsim.Simulator(model, method="ode", sensitivity_params=["k"])
res = sim.run(t_span=(0, 10), n_points=11, rtol=1e-10, atol=1e-10)
t = np.asarray(res.time)
got = np.asarray(res.sensitivities)[:, 0, 0]
want = -t * 100.0 * np.exp(-0.1 * t)
print(json.dumps({
    "backend": sim.codegen_backend,
    "max_abs_err": float(np.max(np.abs(got - want))),
}))
"""


def _run(name: str, env: dict[str, str]) -> dict | None:
    with tempfile.TemporaryDirectory() as cache:
        env = dict(env, BNGSIM_CODEGEN_CACHE_DIR=cache)
        env.pop("BNGSIM_CODEGEN_JIT", None)
        env.pop("BNGSIM_NO_CODEGEN", None)
        run = subprocess.run(
            [sys.executable, "-c", CHILD],
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
        )
    if run.returncode != 0:
        print(f"FAIL [{name}]: the run exited {run.returncode}\n{run.stdout}\n{run.stderr}")
        return None
    out = json.loads(run.stdout.strip().splitlines()[-1])
    print(f"[{name}] backend {out['backend']}, max |dA/dk - exact| {out['max_abs_err']:.2e}")
    return out


def _check(name: str, out: dict | None, backend: str) -> bool:
    if out is None:
        return False
    ok = True
    if out["backend"] != backend:
        print(f"FAIL [{name}]: ran on {out['backend']!r}, expected {backend!r}")
        ok = False
    # The exact dA/dk peaks at 100/(e k) ~ 368; at rtol 1e-10 the solve is good
    # to far better than 1e-5 of that.
    if not out["max_abs_err"] < 1e-5:
        print(f"FAIL [{name}]: dA/dk is off the closed form by {out['max_abs_err']:.3g}")
        ok = False
    return ok


def main() -> int:
    print(f"Python {sys.version.split()[0]}, bngsim {bngsim.__version__}")
    caps = bngsim.capabilities()
    if not (bngsim.HAS_MIR and caps["features"]["mir"]):
        print("FAIL: this wheel was built without the MIR JIT")
        return 1
    base = dict(os.environ)
    base.pop("CC", None)
    ok = True

    ok &= _check("no compiler", _run("no compiler", dict(base, PATH="")), "mir")

    if os.name != "nt":
        false = shutil.which("false")
        if false is None:
            print("FAIL: no `false` on PATH to stand in for a compiler that builds nothing")
            ok = False
        else:
            out = _run("compiler builds nothing", dict(base, CC=false))
            ok &= _check("compiler builds nothing", out, "mir")

    compiler = [c for c in ("cl", "gcc") if shutil.which(c)] if os.name == "nt" else ["cc"]
    if compiler and shutil.which(compiler[0]):
        ok &= _check("a compiler", _run("a compiler", base), "cc")
    else:
        print("[a compiler] none on PATH here; the cc case is not run")

    print("OK" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
