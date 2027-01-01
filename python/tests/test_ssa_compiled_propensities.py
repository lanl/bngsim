"""Compiled SSA propensities for rates that read functions (issue #2349).

The exact SSA compiled its propensities only for models whose every rate law
was plain mass action and that had no events; any other model, which is every
SBML model with a kinetic law, ran each propensity through the interpreter.
The engine now loads a per-reaction C kernel (``bngsim._ssa_rate_c``) for such
a model, writes each case from what the rate reads (its observables, then its
functions in the interpreter's order, then ``compute_rxn_rate``'s arithmetic),
and uses it in both loops: the events-free loop of a small model, which now
refreshes only the propensities a firing affects, and the dependency-graph
loop, events and more than 64 reactions included.

The oracle is the interpreter, bit for bit: with the flat selection on both
sides (``BNGSIM_SSA_SELECT=flat``, the order the events-free loop sums and
scans in), a compiled run and a ``codegen=False`` run from one seed fire the
same reactions at the same times. Before it runs, the engine holds the kernel
to the interpreter at the start and at a second state, and runs interpreted
where they part; a kernel value that is no number is taken again by the
interpreter, so a run refuses only what the interpreter refuses.
"""

from __future__ import annotations

import ctypes
import hashlib
import math
import re
import shutil

import bngsim
import numpy as np
import pytest
from bngsim import _codegen, _ssa_rate_c
from bngsim._expr_c import ipow

pytest.importorskip("antimony")

_CC = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc") or shutil.which("cl")
pytestmark = pytest.mark.skipif(_CC is None, reason="no C compiler on PATH")

# A law written into a function and read divided by its compartment (the SBML
# loader reads `P2` through the compartment's size), whose rate reads a product.
DIMERISATION = """
compartment C = 2;
species P2 in C;
P2 = 0;
k1 = 0.002; k2 = 0.1;
J1: => P2; k1*(100 - 2*P2*C)*((100 - 2*P2*C) - 1)/2;
J2: P2 => ; k2*P2;
"""

# Hill laws with the coefficient in a parameter that is no whole number (raised
# with pow on both sides), constants set by assignment rules.
HILL = """
species X = 0, Y = 20, Z = 0, PX = 0, PY = 0, PZ = 0;
tau_m = 2; tau_p = 10; eff = 20; KM = 40; n = 2.5; a = 0.5; a0 = 0.0005;
kd_m := log(2)/tau_m;
kd_p := log(2)/tau_p;
k_tl := eff/(tau_m/log(2));
a_tr := (a - a0)*60;
R1: X => ; kd_m*X;
R2: Y => ; kd_m*Y;
R3: Z => ; kd_m*Z;
R4: => PX; k_tl*X;
R5: => PY; k_tl*Y;
R6: => PZ; k_tl*Z;
R7: PX => ; kd_p*PX;
R8: PY => ; kd_p*PY;
R9: PZ => ; kd_p*PZ;
R10: => X; a0*60 + a_tr*KM^n/(KM^n + PZ^n);
R11: => Y; a0*60 + a_tr*KM^n/(KM^n + PX^n);
R12: => Z; a0*60 + a_tr*KM^n/(KM^n + PY^n);
"""

# A function of a function, and a rate reading one beside its reactants.
CHAIN = """
species A = 40, B = 10, C = 0;
k = 0.01; v = 5; K = 20;
tot := A + B;
frac := tot/(K + tot);
J1: A => B; k*A*frac;
J2: B => A; v*frac*B/(K + B);
J3: => C; 0.2*tot;
J4: C => ; 0.05*C;
"""

# Mass action beside a Functional law: a dimerisation (the falling factorial
# A*(A-1)) in a compartment of size 3, and an amount-valued species.
MIXED = """
compartment V = 3;
species A in V, B in V;
substanceOnly species S in V;
A = 60; B = 0; S = 5;
kf = 0.01; kr = 0.2; ks = 0.5;
g := S/(4 + S);
J1: 2 A -> B; kf*A*A;
J2: B -> 2 A; kr*B;
J3: => S; ks*g*B;
J4: S => ; 0.1*S;
"""

# Events: a state trigger and a clock trigger, assigning species and a
# parameter (which the loader makes a species, as it does any value an event
# assigns). kq's function reads parameters alone, so the kernel reads its value
# from the engine's parameter snapshot.
EVENTS = """
species S = 0, P = 0, E = 5;
k = 3; kd = 0.1; kc = 0.4; base = 1; kq = 1;
act := E/(2 + E);
kk := 2*base;
kc2 := kc*kq;
J1: => S; k*act*kk;
J2: S => P; kd*S;
J3: P => ; kc2*P*act;
E1: at S >= 25: E = E/2;
E2: at time >= 30: base = 3;
E3: at P >= 20: S = S - 5;
"""


def _many(n_rxn: int) -> str:
    """A chain of n_rxn conversions, each read through a function of the next
    species: more reactions than the events-free loop takes (64)."""
    lines = [f"species X0 = 200, {', '.join(f'X{i} = 0' for i in range(1, n_rxn + 1))};"]
    for i in range(n_rxn):
        lines.append(f"f{i} := 0.5/(1 + X{i + 1}/50);")
        lines.append(f"J{i}: X{i} => X{i + 1}; f{i}*X{i};")
    lines.append(f"Jback: X{n_rxn} => X0; 0.3*X{n_rxn};")
    return "\n".join(lines)


MODELS = {
    "dimerisation": (DIMERISATION, 50.0),
    "hill": (HILL, 200.0),
    "chain": (CHAIN, 40.0),
    "mixed": (MIXED, 30.0),
    "events": (EVENTS, 60.0),
    "many": (_many(70), 20.0),
}


@pytest.fixture(autouse=True)
def _flat(monkeypatch):
    for flag in ("BNGSIM_SSA_NO_CODEGEN", "BNGSIM_SSA_PROP_CC", "BNGSIM_SSA_PROP_JIT"):
        monkeypatch.delenv(flag, raising=False)
    monkeypatch.delenv("BNGSIM_SSA_GRAPH_LOOP", raising=False)
    monkeypatch.setenv("BNGSIM_SSA_SELECT", "flat")


def _backend(result) -> str:
    return result.ssa_diagnostics["propensity_backend"]


def _arrays(result):
    return (
        np.asarray(result.species),
        np.asarray(result.observables),
        np.asarray(result.expressions),
    )


def _replicates(text, t_end, *, codegen, n=3, seed=11):
    model = bngsim.Model.from_antimony_string(text)
    sim = bngsim.Simulator(model, method="ssa", codegen=codegen)
    return sim.run_replicates(n, seed=seed, t_span=(0.0, t_end), n_points=41)


def _assert_same(got, want):
    for g, w in zip(got, want, strict=True):
        np.testing.assert_array_equal(_arrays(g)[0], _arrays(w)[0])
        np.testing.assert_array_equal(_arrays(g)[1], _arrays(w)[1])
        np.testing.assert_array_equal(_arrays(g)[2], _arrays(w)[2])
        assert g.solver_stats["n_steps"] == w.solver_stats["n_steps"]


@pytest.mark.parametrize("name", sorted(MODELS))
def test_the_compiled_rates_give_the_interpreted_trajectory(name):
    text, t_end = MODELS[name]
    got = _replicates(text, t_end, codegen=None)
    want = _replicates(text, t_end, codegen=False)
    assert {_backend(r) for r in got} == {"cc"}
    assert {_backend(r) for r in want} == {"interpreted"}
    assert min(float(r.solver_stats["n_steps"]) for r in want) > 50  # enough to tell
    _assert_same(got, want)


@pytest.mark.parametrize("name", ["chain", "hill", "mixed"])
def test_the_dependency_graph_loop_gives_the_same_trajectory(name, monkeypatch):
    """A small model without events runs in the events-free loop; held to the
    dependency-graph loop, the kernel gives the interpreter's trajectory too."""
    monkeypatch.setenv("BNGSIM_SSA_GRAPH_LOOP", "1")
    text, t_end = MODELS[name]
    got = _replicates(text, t_end, codegen=None)
    want = _replicates(text, t_end, codegen=False)
    assert {_backend(r) for r in got} == {"cc"}
    _assert_same(got, want)


def test_a_parameter_set_between_runs_reaches_the_compiled_rates():
    """kc2 is a function of parameters only, which the kernel reads from the
    engine's parameter snapshot: set_param between runs must reach it, on the
    simulator's own model and on run_batch's clones."""

    def runs(codegen):
        model = bngsim.Model.from_antimony_string(EVENTS)
        sim = bngsim.Simulator(model, method="ssa", codegen=codegen)
        first = sim.run(t_span=(0.0, 60.0), n_points=31, seed=3)
        model.reset()
        model.set_param("kq", 3.0)
        model.set_param("kd", 0.3)
        second = sim.run(t_span=(0.0, 60.0), n_points=31, seed=3)
        model.reset()
        rows = sim.run_batch(
            params=[{"kq": 0.5}, {"kq": 4.0, "k": 1.5}],
            t_span=(0.0, 60.0),
            n_points=31,
            seed=9,
        )
        return [first, second, *rows]

    got = runs(None)
    want = runs(False)
    assert {_backend(r) for r in got} == {"cc"}
    _assert_same(got, want)
    # The second run's rates read the new values: its trajectory moved.
    assert not np.array_equal(_arrays(want[0])[0], _arrays(want[1])[0])


def _kernel(model, edit) -> str:
    """A propensity library for *model* whose C *edit* has changed."""
    src = edit(_ssa_rate_c.emit(model._core))
    name = "ssaprop_test_" + hashlib.sha256(src.encode()).hexdigest()[:16]
    return str(_codegen.compile_rhs(src, name))


@pytest.mark.parametrize(
    "edit",
    [
        # Wrong at the start already.
        lambda s: s.replace("return rate;", "return rate * 1.5;", 1),
        # Right at the start (X0 = 200), wrong at any other state: only the
        # second look catches it.
        lambda s: s.replace("return rate;", "return rate * (x[0] == 200.0 ? 1.0 : 1.5);", 1),
    ],
    ids=["at_the_start", "elsewhere"],
)
def test_a_kernel_that_parts_from_the_interpreter_is_not_used(edit):
    """And not on the next run either, which starts where the first did."""
    text, t_end = MODELS["many"]

    def runs(sim, model):
        first = sim.run(t_span=(0.0, t_end), n_points=21, seed=4)
        model.reset()
        return [first, sim.run(t_span=(0.0, t_end), n_points=21, seed=4)]

    model = bngsim.Model.from_antimony_string(text)
    sim = bngsim.Simulator(model, method="ssa")
    sim._sim.set_propensity_library(_kernel(model, edit))
    got = runs(sim, model)
    plain = bngsim.Model.from_antimony_string(text)
    want = runs(bngsim.Simulator(plain, method="ssa", codegen=False), plain)
    assert [_backend(r) for r in got] == ["interpreted", "interpreted"]
    _assert_same(got, want)


@pytest.mark.parametrize(("name", "si", "at"), [("chain", 1, 7.0), ("many", 1, 7.0)])
def test_a_kernel_value_that_is_no_number_is_taken_from_the_interpreter(name, si, at):
    """A kernel that gives NaN at one state the engine's two looks miss: the
    value is taken again by the interpreter there, and the run goes on as the
    interpreted one (the events-free loop for chain, the graph loop for many)."""
    text, t_end = MODELS[name]
    model = bngsim.Model.from_antimony_string(text)
    sim = bngsim.Simulator(model, method="ssa")
    sim._sim.set_propensity_library(
        _kernel(
            model,
            lambda s: s.replace("return rate;", f"return x[{si}] == {at} ? NAN : rate;", 1),
        )
    )
    got = sim.run(t_span=(0.0, t_end), n_points=21, seed=4)
    want = (
        bngsim.Simulator(bngsim.Model.from_antimony_string(text), method="ssa", codegen=False)
    ).run(t_span=(0.0, t_end), n_points=21, seed=4)
    assert _backend(got) == "cc"
    assert at in np.asarray(want.species)[:, si]  # the run holds that state at a row
    _assert_same([got], [want])


def test_a_rate_that_is_no_number_is_refused_as_the_interpreter_refuses_it():
    """J2's law divides by 3 - X, infinite once X reaches 3: the kernel's value
    goes to the interpreter, which refuses it, with the interpreter's message."""
    text = "species X = 0, Y = 0; J1: => X; 2; J2: => Y; 1/(3 - X);"

    def refusal(codegen):
        model = bngsim.Model.from_antimony_string(text)
        sim = bngsim.Simulator(model, method="ssa", codegen=codegen)
        with pytest.raises(bngsim.SimulationError) as info:
            sim.run(t_span=(0.0, 50.0), n_points=11, seed=2)
        return str(info.value)

    assert refusal(None) == refusal(False)


@pytest.mark.parametrize(
    "text",
    [
        # A rate rule: the continuous loop.
        "species X = 0, Y = 1; J1: => X; 2*Y/(1 + Y); Y' = -0.1*Y;",
        # A rate that reads the clock.
        "species X = 0; f := 1 + sin(time); J1: => X; 2*f; J2: X => ; 0.1*X;",
    ],
    ids=["rate_rule", "clock"],
)
def test_a_model_the_kernel_does_not_cover_runs_interpreted(text):
    def run(codegen):
        model = bngsim.Model.from_antimony_string(text)
        sim = bngsim.Simulator(model, method="ssa", codegen=codegen)
        return sim.run(t_span=(0.0, 20.0), n_points=11, seed=5)

    got, want = run(None), run(False)
    assert _backend(got) == "interpreted"
    _assert_same([got], [want])


def test_a_whole_exponent_in_a_parameter_is_raised_as_written_in():
    """A Hill coefficient in a parameter: the kernel raises a whole one by
    ExprTk's multiplications, as x^2 written in is raised (bngsim_ipow), and
    any other with pow. std::pow differs from x*x in the last bit at some x."""
    src = "\n".join(
        [
            "#include <math.h>",
            *_ssa_rate_c._prelude(),
            "#if defined(_WIN32)",
            "__declspec(dllexport)",
            "#endif",
            "double rpow_probe(double x, double e) { return bngsim_rpow(x, e); }",
            "#if defined(_WIN32)",
            "__declspec(dllexport)",
            "#endif",
            "double pow_probe(double x, double e) { return pow(x, e); }",
            "",
        ]
    )
    lib = ctypes.CDLL(
        str(_codegen.compile_rhs(src, "rpow_" + hashlib.sha256(src.encode()).hexdigest()[:16]))
    )
    for probe in (lib.rpow_probe, lib.pow_probe):
        probe.restype = ctypes.c_double
        probe.argtypes = (ctypes.c_double, ctypes.c_double)
    rng = np.random.default_rng(1)
    for x in [*rng.uniform(-50.0, 50.0, 200), 0.0, -0.0, 1e-300, 1e300]:
        x = float(x)
        for n in (1, 2, 3, 4, 7, 12, 60):
            assert lib.rpow_probe(x, float(n)) == ipow(x, n), (x, n)
            if ipow(x, n) != 0.0:
                assert lib.rpow_probe(x, float(-n)) == 1.0 / ipow(x, n), (x, -n)
        for e in (2.5, 0.5, 61.0, -61.0, 1e10):
            got, want = lib.rpow_probe(x, e), lib.pow_probe(x, e)
            assert got == want or (math.isnan(got) and math.isnan(want)), (x, e)
    assert lib.rpow_probe(math.nan, 0.0) == 1.0
    assert math.isnan(lib.rpow_probe(2.0, math.nan))


def test_the_kernel_raises_a_parameter_exponent_with_rpow():
    model = bngsim.Model.from_antimony_string(HILL)
    src = _ssa_rate_c.emit(model._core)
    body = src[src.index(_ssa_rate_c.RATE_SYMBOL + "(") :]
    assert "bngsim_rpow(" in body
    assert "pow(" not in body.replace("bngsim_rpow(", "")


def _wide(n: int, readers: int) -> str:
    """n conversions; `readers` of them read a sum over every species."""
    lines = [f"species {', '.join(f'A{i} = 30, B{i} = 0' for i in range(n))};"]
    lines.append("tot := " + " + ".join(f"A{i}" for i in range(n)) + ";")
    for i in range(n):
        law = f"0.2*A{i}*tot/(50 + tot)" if i < readers else f"0.2*A{i}"
        lines.append(f"J{i}: A{i} => B{i}; {law};")
        lines.append(f"K{i}: B{i} => A{i}; 0.1*B{i};")
    return "\n".join(lines)


@pytest.mark.parametrize(("readers", "backend"), [(60, "interpreted"), (1, "cc")])
def test_many_rates_over_one_wide_sum_stay_interpreted(readers, backend):
    """Each case of the kernel recomputes what its rate reads; the interpreter
    refreshes a function once a firing and reads its value for every rate. A
    sum over 60 species read by 60 rates would be summed 60 times a firing
    (the kernel took 3.0 us a firing here, the interpreter 2.1), so the model
    runs interpreted; read by one rate, it compiles."""
    text = _wide(60, readers)
    got = _replicates(text, 5.0, codegen=None)
    want = _replicates(text, 5.0, codegen=False)
    assert {_backend(r) for r in got} == {backend}
    _assert_same(got, want)


def test_a_model_built_again_generates_no_source(tmp_path, monkeypatch):
    """The kernel's library is keyed on the model's structure, so a second
    Simulator on the same model, or on one loaded again from the same text,
    finds it with no source generated; a model the kernel declined is not
    walked again; and a changed function body is a new key. The cache starts
    empty: one that a run before this one filled (BNGSIM_TEST_CACHE_DIR keeps it
    across runs) already holds the changed model's kernel."""
    monkeypatch.setattr(_codegen, "CACHE_DIR", tmp_path / "cache")
    text, t_end = MODELS["chain"]
    declined = _wide(60, 60)
    for t in (text, declined):
        bngsim.Simulator(bngsim.Model.from_antimony_string(t), method="ssa")
    calls = []
    real = _ssa_rate_c.emit
    monkeypatch.setattr(_ssa_rate_c, "emit", lambda core: calls.append(1) or real(core))
    got = _replicates(text, t_end, codegen=None)
    assert {_backend(r) for r in got} == {"cc"}
    assert {_backend(r) for r in _replicates(declined, 5.0, codegen=None)} == {"interpreted"}
    assert calls == []
    _assert_same(got, _replicates(text, t_end, codegen=False))
    changed = text.replace("tot := A + B;", "tot := A + 2*B;")
    assert changed != text
    assert {_backend(r) for r in _replicates(changed, t_end, codegen=None)} == {"cc"}
    assert calls == [1]


def test_an_edit_to_the_kernel_writer_moves_its_key(monkeypatch):
    """The key is the model's structure, not the source, so the writer's own
    source is in it: an edit to _ssa_rate_c must not load a kernel the old one
    wrote."""
    core = bngsim.Model.from_antimony_string(MODELS["chain"][0])._core
    before = _codegen._ssa_rate_key(core)
    monkeypatch.setattr(_ssa_rate_c, "SOURCE_DIGEST", _ssa_rate_c.SOURCE_DIGEST + "x")
    after = _codegen._ssa_rate_key(core)
    assert before is not None and after is not None
    assert before != after


@pytest.mark.parametrize("known", [False, True], ids=["new", "loaded_again"])
def test_a_declined_model_and_its_clones_are_not_keyed_again(known, monkeypatch):
    """Once the writer declined a model, neither it nor a clone is keyed to be
    told so again: the key took longer to make than the rest of the constructor
    (issue #2371). That holds for one loaded again, whose key finds the decline."""
    text = "species X = 0; f := 1 + sin(time); J1: => X; 2*f; J2: X => ; 0.1*X;"
    monkeypatch.setattr(_codegen, "_SSA_RATE_DECLINED", set())
    keyed = []
    real = _codegen._ssa_rate_key
    monkeypatch.setattr(_codegen, "_ssa_rate_key", lambda core: keyed.append(1) or real(core))
    if known:
        bngsim.Simulator(bngsim.Model.from_antimony_string(text), method="ssa")
        keyed.clear()
    model = bngsim.Model.from_antimony_string(text)
    for m in (model, model, model.clone()):
        assert bngsim.Simulator(m, method="ssa")._ssa_propensity_lib == ""
        assert keyed == [1]


def test_a_decline_is_forgotten_when_a_function_body_is_replaced():
    """The decline is of the definitions: a model given a body the writer has C
    for is compiled, and a clone made before keeps its own (issue #2371)."""
    model = bngsim.Model.from_antimony_string(
        "species X = 0; f := 1 + sin(time); J1: => X; 2*f; J2: X => ; 0.1*X;"
    )
    bngsim.Simulator(model, method="ssa")
    clone = model.clone()
    assert model._core.ssa_rates_declined and clone._core.ssa_rates_declined
    assert model._core.set_function_eval_expression("f", "1.5")
    assert not model._core.ssa_rates_declined
    assert clone._core.ssa_rates_declined


def test_the_kernels_key_reads_no_jacobian():
    """Deriving the model's Jacobian leaves the key, and so the library, as it
    was: the kernel reads none of it (issue #2371)."""
    model = bngsim.Model.from_antimony_string(MODELS["chain"][0])
    core = model._core
    before, full = _codegen._ssa_rate_key(core), core.codegen_key_stream()
    model.prepare_analytical_jacobian()
    assert core.codegen_key_stream() != full
    assert before is not None and _codegen._ssa_rate_key(core) == before
    assert core.codegen_key_stream().startswith(core.codegen_data_key_stream())


def _few_functions(n: int):
    """A reversible chain of n species by mass action, and one synthesis whose
    law reads a function of the chain's last species."""
    from bngsim import ModelBuilder

    b = ModelBuilder()
    for name, value in (("kf", 1.0), ("kb", 0.5), ("ks", 40.0), ("K", 20.0)):
        b.add_parameter(name, value)
    for i in range(n):
        b.add_species(f"X{i}", 50.0 if i == 0 else 0.0)
    for i in range(n - 1):
        b.add_reaction([f"X{i}"], [f"X{i + 1}"], rate="kf")
        b.add_reaction([f"X{i + 1}"], [f"X{i}"], rate="kb")
    b.add_function("fb", f"ks*K/(K + X{n - 1})")
    b.add_reaction([], ["X0"], law="fb")
    b.add_reaction([f"X{n - 1}"], [], rate="kb")
    return b.build()


@pytest.mark.parametrize(("n", "cases"), [(40, 80), (1001, 1)])
def test_past_2000_reactions_only_the_rates_that_read_functions_are_compiled(n, cases):
    """Up to 2,000 reactions the kernel has a case for each, mass action
    included; past that only for each rate that reads a function, and the
    engine computes mass action as without the kernel. Compiled whole, a
    network of 60,000 mass-action reactions and one such rate made 8 MB of C
    and held every reaction to the interpreter on every run, which made short
    runs 2.5x slower than without it."""
    src = _ssa_rate_c.emit(_few_functions(n)._core)
    assert len(re.findall(r"^    case \d+: \{", src, re.MULTILINE)) == cases
    runs = {}
    for codegen in (None, False):
        sim = bngsim.Simulator(_few_functions(n), method="ssa", codegen=codegen)
        runs[codegen] = sim.run_replicates(2, seed=5, t_span=(0.0, 20.0), n_points=41)
    assert {_backend(r) for r in runs[None]} == {"cc"}
    assert min(float(r.solver_stats["n_steps"]) for r in runs[False]) > 50
    _assert_same(runs[None], runs[False])


def _equal_rates():
    """kf = kb and ks = K: a case that reads one for the other agrees until a
    parameter sets them apart."""
    from bngsim import ModelBuilder

    b = ModelBuilder()
    for name, value in (("kf", 1.0), ("kb", 1.0), ("ks", 5.0), ("K", 5.0)):
        b.add_parameter(name, value)
    for name, value in (("A", 50.0), ("B", 0.0), ("C", 0.0)):
        b.add_species(name, value)
    b.add_function("f", "ks*K/(K + B)")
    b.add_reaction([], ["A"], law="f")
    b.add_reaction(["A"], ["B"], rate="kf")
    b.add_reaction(["B"], ["A"], rate="kb")
    b.add_reaction(["B"], ["C"], rate="kb")
    return b.build()


@pytest.mark.parametrize(
    ("param", "old", "new"),
    [
        # A mass-action case: kf's reaction reads kb.
        ("kf", "double rate = p[0] *", "double rate = p[1] *"),
        # A case that reads a function: f reads K for ks.
        ("ks", "p[2]*p[3]/(p[3]+o1)", "p[3]*p[3]/(p[3]+o1)"),
    ],
    ids=["mass_action", "function"],
)
def test_a_case_is_held_to_the_interpreter_again_once_a_parameter_moves(param, old, new):
    """A mass-action case is checked again only when the library, the model's
    definitions or a parameter changed since every case last agreed. A kernel
    whose case reads the wrong parameter agrees while the two are equal; after
    set_param sets them apart, the next run finds it and runs interpreted, and
    so does the one after."""

    def edit(src):
        assert src.count(old) == 1
        return src.replace(old, new)

    def runs(sim, model):
        first = sim.run(t_span=(0.0, 20.0), n_points=21, seed=4)
        model.reset()
        model.set_param(param, 2.5)
        second = sim.run(t_span=(0.0, 20.0), n_points=21, seed=4)
        model.reset()
        third = sim.run(t_span=(0.0, 20.0), n_points=21, seed=4)
        return [first, second, third]

    model = _equal_rates()
    sim = bngsim.Simulator(model, method="ssa")
    sim._sim.set_propensity_library(_kernel(model, edit))
    got = runs(sim, model)
    plain = _equal_rates()
    want = runs(bngsim.Simulator(plain, method="ssa", codegen=False), plain)
    assert [_backend(r) for r in got] == ["cc", "interpreted", "interpreted"]
    _assert_same(got, want)


# A Michaelis-Menten law that reads no function, next to a rate that reads one.
MM_NET = """begin parameters
    1 kcat 1.0
    2 Km 50.0
    3 E_0 10.0
    4 S_0 100.0
    5 ks 8.0
    6 K 40.0
    7 kd 0.05
    8 kb 0.02
end parameters
begin species
    1 E() E_0
    2 S() S_0
    3 P() 0
end species
begin functions
    1 fsyn() ks*K/(K+Ptot)
end functions
begin reactions
    1 1,2 1,3 MM kcat Km
    2 0 2 fsyn
    3 3 0 kd
    4 3 2 kb
end reactions
begin groups
    1 Ptot 3
end groups
"""


@pytest.mark.parametrize("graph_loop", [False, True], ids=["fast_loop", "graph_loop"])
def test_a_law_the_kernel_leaves_to_the_engine_runs_as_interpreted(
    tmp_path, monkeypatch, graph_loop
):
    """The kernel has no case for a Michaelis-Menten law that reads no function;
    the engine computes it, in either loop, next to the kernel's cases."""
    path = tmp_path / "mm.net"
    path.write_text(MM_NET)
    src = _ssa_rate_c.emit(bngsim.Model.from_net(str(path))._core)
    assert "bngsim_ssa_propensity_serves[5] = {0,1,1,1,0};" in src
    if graph_loop:
        monkeypatch.setenv("BNGSIM_SSA_GRAPH_LOOP", "1")
    runs = {}
    for codegen in (None, False):
        sim = bngsim.Simulator(bngsim.Model.from_net(str(path)), method="ssa", codegen=codegen)
        runs[codegen] = sim.run_replicates(3, seed=7, t_span=(0.0, 50.0), n_points=41)
    assert {_backend(r) for r in runs[None]} == {"cc"}
    assert min(float(r.solver_stats["n_steps"]) for r in runs[False]) > 50
    _assert_same(runs[None], runs[False])
