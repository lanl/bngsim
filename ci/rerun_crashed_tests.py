#!/usr/bin/env python3
"""Rerun alone each test whose pytest-xdist worker crashed, so what it printed
reaches the log (#1901).

pytest-xdist keeps nothing of a worker that dies but the line "worker 'gw3'
crashed while running 'ID'". What named the cause went to the worker's stderr,
which xdist does not pass on: a C++ ``std::terminate`` message, Python's own
fatal-error traceback, a sanitizer report written there. Run again in one
process, with pytest's capture off, the test writes the same thing to this job's
log, under its own name.

    python3 ci/rerun_crashed_tests.py SUITE_LOG --python .venv/bin/python \\
        --out crashes.log

SUITE_LOG is the suite's output. Each crashed test, in the order the log names
them and at most ``--max`` of them, runs under ``--python -m pytest`` with
SAN_PRELOAD (if set) as its LD_PRELOAD, for at most ``--timeout`` seconds. A
sanitizer report goes to the rerun's stderr (log_path=stderr is added to
ASAN_OPTIONS and UBSAN_OPTIONS), so it is printed beside the test that made it,
where the suite's report files do not say which test wrote them. Each rerun's
output is printed in a collapsed group and written to ``--out``.

The defaults fit sanitizers.yml's python job: after a 40-minute build and a
suite stopped at 80 minutes, about 30 of its 150 are left.

Exit status: 0 once the log was read, whatever the reruns did (the suite's own
exit status is what fails the job); 2 when the log could not be read.
"""

from __future__ import annotations

import argparse
import ast
import os
import re
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

#: xdist's message, ``f"worker {id!r} crashed while running {nodeid!r}"``, which
#: it prints on a line of its own in the failures section. The id is a repr:
#: quoted with ' unless it holds a ' and no ", with backslashes doubled and a '
#: escaped where both kinds of quote are in it. At a line's start only, so a
#: failing test's message that quotes the words ("E   AssertionError: worker
#: ...") is not read as a crash.
_CRASHED = re.compile(
    r"""^worker '[^'\n]*' crashed while running ('(?:[^'\\\n]|\\.)*'|"(?:[^"\\\n]|\\.)*")""",
    re.MULTILINE,
)


def crashed_ids(log: str) -> list[str]:
    """The node ids the log says a worker crashed while running, each once, in
    the order the log first names them."""
    seen: dict[str, None] = {}
    for m in _CRASHED.finditer(log):
        seen.setdefault(ast.literal_eval(m.group(1)), None)
    return list(seen)


def rerun(node_id: str, python: str, timeout: float) -> tuple[str, str]:
    """Run *node_id* alone. Its outcome, as a few words, and its output."""
    env = rerun_environment(os.environ)
    command = [python, "-m", "pytest", "-p", "no:cacheprovider", "-s", "-q", "--tb=short",
               "-o", "faulthandler_timeout=300", node_id]  # fmt: skip
    try:
        done = subprocess.run(
            command,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as stop:
        out = stop.output or ""
        text = out.decode(errors="replace") if isinstance(out, bytes) else out
        return f"stopped after {timeout:g} s", text
    code = done.returncode
    outcome = f"killed by signal {-code}" if code < 0 else f"exit {code}"
    return outcome, done.stdout


def rerun_environment(environ: Mapping[str, str]) -> dict[str, str]:
    """*environ* as a rerun gets it: no shard, which would leave the test out;
    SAN_PRELOAD, if set, as LD_PRELOAD; sanitizer reports to stderr (the last
    log_path a sanitizer's options name is the one it uses)."""
    env = dict(environ)
    env.pop("BNGSIM_TEST_SHARD", None)
    if env.get("SAN_PRELOAD"):
        env["LD_PRELOAD"] = env["SAN_PRELOAD"]
    for name in ("ASAN_OPTIONS", "UBSAN_OPTIONS"):
        if env.get(name):
            env[name] += ":log_path=stderr"
    return env


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("log", type=Path, help="the suite's output")
    parser.add_argument("--python", default=sys.executable, help="the interpreter to rerun under")
    parser.add_argument("--max", type=int, default=3, help="rerun at most this many tests")
    parser.add_argument("--timeout", type=float, default=420.0, help="seconds per rerun")
    parser.add_argument("--out", type=Path, help="also write every rerun's output here")
    args = parser.parse_args(argv)
    try:
        log = args.log.read_text(encoding="utf-8", errors="replace")
    except OSError as e:
        print(f"error: cannot read {args.log}: {e}", file=sys.stderr)
        return 2
    ids = crashed_ids(log)
    if not ids:
        print("No worker crashed.")
        return 0
    print(f"{len(ids)} test(s) crashed their worker; rerunning {min(len(ids), args.max)} alone.")
    for node_id in ids[args.max :]:
        print(f"Not rerun (over --max {args.max}): {node_id}")
    sys.stdout.flush()
    if args.out is not None:
        args.out.write_text("", encoding="utf-8")
    # Each rerun is printed, and added to --out, as it ends: a job stopped at its
    # time limit keeps what the reruns before it found.
    for node_id in ids[: args.max]:
        outcome, output = rerun(node_id, args.python, args.timeout)
        print(f"::group::{node_id} run alone: {outcome}")
        print(output, end="" if output.endswith("\n") else "\n")
        print("::endgroup::", flush=True)
        if args.out is not None:
            with args.out.open("a", encoding="utf-8") as out:
                out.write(f"===== {node_id} run alone: {outcome}\n{output}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
