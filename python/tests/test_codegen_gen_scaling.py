"""GH #161 — codegen RHS *source generation* must stay ~linear in model size.

The serial ``.net`` generator (``generate_rhs_c`` / ``generate_sens_rhs_c``,
retired by #803) hid two accidentally-quadratic loops that made source
generation ~11 min on a 113k-reaction genome-scale model, dwarfing the
#160-sharded compile:

  1. ``set(param_idx.keys())`` was rebuilt once per reaction and handed to
     ``_classify_rate_law``, which never used it. Parameter count scales with
     reaction count, so that is O(n_reactions x n_params). (The classifier went
     with the ``.net`` parser in #803 step 4.)
  2. ``_translate_expr`` rebuilt its full identifier lookup (every param +
     observable + function, plus a ``_safe_c_name`` regex per observable and
     function) once per function body. On a model with ~18k functions and
     ~170k identifiers that is O(n_functions x n_identifiers).

The fixes drop the dead classifier argument and build the identifier lookup
once; both leave the emitted source byte-identical. The model-based generator
had the second quadratic too (its string translator, ``_translate_expr_to_c``),
fixed the same way, and since #803 it is the generator every ``.net`` model goes
through. Since #1919 every body is read into the expression tree and printed as
C (``_rate_law_c``), against names built once per emitter (``_c_names``); the
tree's parser takes the model's symbols without copying them per body.

These tests pin the properties, not a wall-clock number on one machine:
  * The translator does not take the input that invited its per-item rebuild —
    a deterministic root-cause guard.
  * An all-elementary model (exercises the RHS + twice-over sensitivity
    generator) and a function-heavy model (exercises function-body translation)
    each generate in about 10x the time of the same model a tenth the size, as a
    linear generator does, where a quadratic one takes about 100x.

The ratio is measured, not seconds (#1479). A 20 s budget took 1.7 s on an
M-series Mac and 22.7 s and 22.2 s on GitHub's ubuntu runners, though neither
change touched codegen. Two things make the ratio steadier than the seconds:
  * Both sizes run in the same process and are timed by its CPU time
    (``time.process_time``), not the wall clock. A slower CPU or a coverage
    tracer slows both sizes alike. pytest-xdist's other workers don't count at
    all. By the wall clock they did: with 32 busy processes on 16 CPUs the
    function-heavy ratio read 23.5-28.0, because a short run lands in a quiet
    moment more often than a long one, and by CPU time 11.4-12.3.
  * The cyclic collector is paused while timing. With it on, the elementary
    generator grew as about n^1.2 from 2.5k to 80k reactions (40k/4k: 16-20).
    With it paused it grew as n^1.00-1.04 (40k/4k: 10.3).
"""

from __future__ import annotations

import gc
import inspect
import math
import random
import re
import time

import bngsim
import pytest
from bngsim import _codegen as cg


def _elementary_net(path, n_species: int, n_rxn: int, seed: int = 1234) -> None:
    """Write an all-elementary mass-action .net so sensitivity RHS is emitted
    too (its all-elementary scan + rxn_data build were the two extra O(n^2)
    sites, on top of the RHS one)."""
    rng = random.Random(seed)
    lines = ["begin parameters"]
    for i in range(n_rxn):
        lines.append(f"{i + 1} k{i} {round(abs(rng.gauss(0.5, 0.3)) + 0.02, 5)}")
    lines += ["end parameters", "begin species"]
    for i in range(n_species):
        lines.append(f"{i + 1} S{i}() {round(abs(rng.gauss(2.0, 1.0)) + 0.1, 5)}")
    lines += ["end species", "begin reactions"]
    for i in range(n_rxn):
        a, b = rng.randrange(n_species) + 1, rng.randrange(n_species) + 1
        c = rng.randrange(n_species) + 1
        lines.append(f"{i + 1} {a},{b} {c} k{i} #_R{i + 1}")
    lines += ["end reactions", "begin groups", "end groups"]
    path.write_text("\n".join(lines) + "\n")


def _function_heavy_net(path, n: int, seed: int = 7) -> None:
    """Write a model with ~n parameters, observables, and functions, where every
    reaction is functional. This drives function-body translation: each body
    is translated against a lookup of all ~3n identifiers, so a per-call rebuild
    is O(n_functions x n_identifiers) (GH #161 quadratic #2)."""
    rng = random.Random(seed)
    n_sp = max(2, n // 3)
    lines = ["begin parameters"]
    for i in range(n):
        lines.append(f"{i + 1} k{i} {round(abs(rng.gauss(0.5, 0.3)) + 0.02, 5)}")
    lines += ["end parameters", "begin species"]
    for i in range(n_sp):
        lines.append(f"{i + 1} S{i}() {round(abs(rng.gauss(2.0, 1.0)) + 0.1, 5)}")
    lines += ["end species", "begin functions"]
    # Each body references a parameter and an observable, so the lookup matters.
    for i in range(n):
        lines.append(f"{i + 1} f{i}() k{i}*O{i % n} + 2.0")
    lines += ["end functions", "begin reactions"]
    for i in range(n):
        a = rng.randrange(n_sp) + 1
        c = rng.randrange(n_sp) + 1
        lines.append(f"{i + 1} {a} {c} f{i} #_R{i + 1}")  # functional rate law
    lines += ["end reactions", "begin groups"]
    for i in range(n):  # n observables, each a single-species group
        lines.append(f"{i + 1} O{i} {(i % n_sp) + 1}")
    lines += ["end groups"]
    path.write_text("\n".join(lines) + "\n")


#: The largest a generator's time may grow when the model grows tenfold. Linear
#: is about 10 (10.3 and 10.5 measured, with the collector paused) and quadratic
#: about 100. The re-introduced GH #161 set-per-reaction loop read 80x and more.
MAX_GROWTH = 30.0


#: The least CPU time one timing covers. Windows reads ``process_time`` in
#: 15.625 ms ticks, and the 1k-function model generates in about 17 ms on an
#: M-series Mac, so one call can start and end inside a tick and read 0 s: the
#: growth ratio then divided by zero (#1934). A timing calls ``fn`` until its span
#: reaches this, 13 ticks or more there, which bounds what the tick can cost
#: the per-call time to about 8 %. A call this long or longer runs once, as before.
MIN_SPAN = 0.2

#: Wall-clock seconds one timing may take before the CPU clock is judged not to
#: be counting: a loaded machine gives a process less CPU time than wall time,
#: but not 300 times less.
MAX_WALL = 60.0


def _fastest_seconds(fn, repeats: int) -> float:
    """The fastest of ``repeats`` timings of ``fn``, in this process's CPU
    seconds per call, each with the cyclic collector paused. The fastest, not
    the mean: cache contention on a shared runner only ever adds time.

    Each timing calls ``fn`` until it spans ``MIN_SPAN`` of CPU time and divides
    by the number of calls, so a call shorter than the clock's tick is still
    timed rather than read as 0."""
    best = math.inf
    for _ in range(repeats):
        gc.collect()
        was_enabled = gc.isenabled()
        gc.disable()
        try:
            calls = 0
            wall0 = time.perf_counter()
            t0 = time.process_time()
            while True:
                fn()
                calls += 1
                spent = time.process_time() - t0
                if spent >= MIN_SPAN:
                    break
                wall = time.perf_counter() - wall0
                if wall > MAX_WALL:
                    raise AssertionError(
                        f"the CPU clock moved {spent:.3f} s in {wall:.0f} s of wall time "
                        f"over {calls} calls; it is not counting this process's time"
                    )
            best = min(best, spent / calls)
        finally:
            if was_enabled:
                gc.enable()
    return best


def _growth(write, generate, tmp_path, n: int, *, small_repeats: int, large_repeats: int):
    """How many times longer ``generate(model)`` takes on the model ``write(path,
    n)`` makes than on the one ``write(path, n // 10)`` makes:
    ``(ratio, small_seconds, large_seconds, large_result)``."""
    times, result = [], None
    for size, repeats in ((n // 10, small_repeats), (n, large_repeats)):
        net = tmp_path / f"model_{size}.net"
        write(net, size)
        model = bngsim.Model.from_net(str(net))
        out = [None]  # the latest call's result only: a timing may make many
        times.append(
            _fastest_seconds(lambda m=model, o=out: o.__setitem__(0, generate(m)), repeats)
        )
        result = out[0]
    small, large = times
    return large / small, small, large, result


def _coarse_cpu_clock(monkeypatch, tick: float = 0.015625) -> list[float]:
    """Make ``time.process_time`` read the way Windows' does, in whole ``tick``s,
    off a CPU time the caller advances by hand. Returns that CPU time's cell."""
    cpu = [0.0]
    monkeypatch.setattr(time, "process_time", lambda: math.floor(cpu[0] / tick) * tick)
    return cpu


def test_a_call_inside_one_clock_tick_is_still_timed(monkeypatch):
    """Windows reads ``process_time`` in 15.625 ms ticks. The small model's
    generation can start and end inside one tick on every repeat, which read 0 s,
    and the growth ratio divided by zero (#1934). On that clock, a call that costs
    1 ms has to time at about 1 ms."""
    cpu = _coarse_cpu_clock(monkeypatch)

    def call():
        cpu[0] += 0.001

    assert _fastest_seconds(call, repeats=5) == pytest.approx(0.001, rel=0.1)


def test_a_cpu_clock_that_does_not_move_fails_rather_than_hangs(monkeypatch):
    """Timing to a span of CPU time waits for the clock to cover it. A clock that
    never moves would make that wait endless, so it ends in a failure that says
    so."""
    _coarse_cpu_clock(monkeypatch)  # nothing advances it
    monkeypatch.setitem(globals(), "MAX_WALL", 0.2)
    with pytest.raises(AssertionError, match="not counting"):
        _fastest_seconds(lambda: None, repeats=1)


def test_the_printer_takes_names_built_once():
    """Root-cause guard for the translation. ``_rate_law_c`` must take the
    names prebuilt, not the per-name maps — rebuilding the combined
    (~245k-entry, species included) table per body was the model-based GH #161
    quadratic that left ``generate_rhs_from_model`` unfinished after >5 min on
    the genome-scale model. Nor may the parser copy the symbols it is given per
    body, which is the same quadratic one step further in."""
    params = list(inspect.signature(cg._rate_law_c).parameters)
    assert params == ["expr", "names"], (
        f"_rate_law_c signature is {params!r}; it must take prebuilt names "
        "(GH #161 — rebuilding them per body is quadratic)."
    )
    # The parse of one short body costs the same against a million names as
    # against ten: a copy of the set per body costs ~40 ms at a million.
    from bngsim._expr_tree import parse

    few = frozenset({"k", "A"} | {f"q{i}" for i in range(8)})
    many = frozenset({"k", "A"} | {f"q{i}" for i in range(1_000_000)})
    seconds = [
        _fastest_seconds(lambda s=symbols: [parse("k*A + 2k", symbols=s) for _ in range(50)], 3)
        for symbols in (few, many)
    ]
    assert seconds[1] < 20 * seconds[0] + 0.05, (
        f"parse() took {seconds[1]:.3f} s for 50 bodies against a million symbols and "
        f"{seconds[0]:.3f} s against ten: it copies the symbols per body (GH #161)"
    )


def test_large_model_generation_is_not_quadratic(tmp_path):
    """A 40k-reaction all-elementary model generates RHS + sensitivity source in
    about 10x the time of a 4k-reaction one, not the ~100x of the pre-#161 O(n^2)
    generator, which needed about a minute at this size. Seconds are not bounded:
    the same generation took 1.7 s on an M-series Mac and 22.7 s on a GitHub
    runner (#1479)."""
    n_rxn = 40_000
    ratio, small, large, (source, has_sens) = _growth(
        lambda path, n: _elementary_net(path, n_species=n // 3, n_rxn=n),
        cg.generate_combined_from_model,
        tmp_path,
        n_rxn,
        small_repeats=5,
        large_repeats=2,
    )

    # Sanity: this is the path that ran both O(n^2) generators (RHS + sens).
    assert has_sens
    assert "bngsim_codegen_rhs" in source
    assert ratio < MAX_GROWTH, (
        f"generate_combined_from_model took {large:.2f}s for {n_rxn} reactions and "
        f"{small:.3f}s for {n_rxn // 10}, {ratio:.0f}x for 10x the model — source "
        "generation looks quadratic again (GH #161)."
    )


def test_function_heavy_generation_is_not_quadratic(tmp_path):
    """A model with 10k functions / observables / parameters generates RHS source
    in about 10x the time of a 1k one. Pre-#161 the translator rebuilt the full
    ~3n-identifier lookup (with a regex per observable/function) for each of the n
    function bodies, tens of seconds at 5000. The lookup is now built once, so
    the time grows with n. 10k and 1k, not 5000 and 500: 500 functions take
    about 6 ms, too near a timer's scatter to divide by."""
    n = 10_000
    ratio, small, large, source = _growth(
        _function_heavy_net,
        cg.generate_rhs_from_model,
        tmp_path,
        n,
        small_repeats=5,
        large_repeats=3,
    )

    # Every function body must have been emitted (the path that ran the O(n^2)).
    # One body per function — ``double func_<name> = …`` below the chunk gate, or
    # ``func[i] = …`` once the obs/func computation is sharded into NOINLINE blocks
    # (GH #165; 5000 reactions ⇒ chunked array form). Count both forms.
    n_bodies = source.count("double func_") + len(re.findall(r"\bfunc\[\d+\] =", source))
    assert n_bodies == n
    assert ratio < MAX_GROWTH, (
        f"generate_rhs_from_model took {large:.3f}s for {n} functions and "
        f"{small:.4f}s for {n // 10}, {ratio:.0f}x for 10x the model — "
        "function-body translation looks quadratic again (GH #161)."
    )
