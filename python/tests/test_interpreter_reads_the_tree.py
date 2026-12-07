"""The interpreter compiles the text the expression tree printed (issue #1921).

``ExprTkEvaluator::compile()`` no longer reads rate-law text itself. It hands
every text to :func:`bngsim._expr_engine.engine_print`, which reads it into the
expression tree with the evaluator's names and prints it as ExprTk reads it,
and compiles that. So the tree's refusals hold for the interpreter too: four
texts the engine read wrong (#1921's comment) are now refused at load, naming
the text. BNG2.pl refuses all four as syntax errors.

* ``x()k``: the engine dropped the brackets of the scalar ``x`` and read the one
  name ``xk``, another parameter's value where the model has one;
* ``x()2``: likewise ``x2``;
* ``k true`` and ``k if(c,a,b)``: ExprTk read two statements and kept the second.

What the engine used to rewrite before ExprTk saw a text (a scalar's empty
brackets, the names its symbol table keys differently, ``&&`` and ``||``, the
literals ExprTk would misread) is the printer's now, and the tests below hold
each to the old reading's values. ``_bngsim_core._print_through_tree(False)``
selects the engine's own reading, which a program without Python still gets,
so the two can be compared in one build.
"""

from __future__ import annotations

import concurrent.futures
import math
import signal
import struct
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import Model, ModelBuilder, ModelError, Simulator
from bngsim import _bngsim_core as core_mod
from bngsim._expr_engine import engine_text, to_engine
from bngsim._expr_tree import ExpressionSyntaxError, parse

DATA = Path(__file__).resolve().parents[2] / "tests" / "data"

# A -> 0 at rate f(), in a model with k = 2, x = 3, xk = 7 and x2 = 11: each
# text below is meant as the product 6, and the engine read the misread ones as
# the value of another parameter or of the last statement.
_NET = """begin parameters
    1 k   2
    2 x   3
    3 xk  7
    4 x2  11
end parameters
begin species
    1 A() 3
end species
begin reactions
    1 1 0 f #_R1
end reactions
begin functions
    1 f() {}
end functions
"""


def _net(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "m.net"
    path.write_text(_NET.format(text))
    return path


_UNSEEN = iter(range(1_000_000))


def _unseen(text: str) -> str:
    """``text`` with a term of 0 no earlier test wrote: the engine keeps each
    print, so a test that needs the printer to run asks for a new text."""
    return f"{text}+0*{next(_UNSEEN)}"


def _rate(model: Model, *, codegen: bool) -> float:
    model.reset()
    res = Simulator(model, method="ode", codegen=codegen).run(
        t_span=(0, 0.1), n_points=2, rtol=1e-10, atol=1e-12
    )
    return -math.log(res.species[-1, 0] / 3) / 0.1


@pytest.fixture
def engine_reading():
    """The engine's own reading for the length of a test, then the tree's."""
    was = core_mod._print_through_tree(False)
    try:
        yield
    finally:
        core_mod._print_through_tree(was)


class _Names:
    """A model's names as the engine gives them to the printer."""

    def __init__(self, scalars, keys=None):
        self.scalars = set(scalars)
        self.keys = dict(keys or {})

    def __contains__(self, name):
        return name in self.scalars

    def key(self, name):
        if name.startswith("_"):
            return "u_" + name[1:]
        return self.keys.get(name, name)

    def is_function(self, name):
        return name.startswith("tfun_")


def test_the_tree_prints_every_text_compile_reads():
    assert core_mod._print_through_tree(True) is True


# ─── The texts the engine misread ─────────────────────────────────────────────


@pytest.mark.parametrize("text", ["x()k", "x()2", "x()_y", "x().5"])
def test_a_name_or_number_against_a_scalars_brackets_is_refused(tmp_path, text):
    """``x()k`` was the one name ``xk`` (7 here, beside the product 6)."""
    with pytest.raises(ModelError) as info:
        Model.from_net(str(_net(tmp_path, text)))
    message = str(info.value)
    assert repr(text) in message
    assert "written against an empty call" in message


@pytest.mark.parametrize("text", ["k true", "k if(k>1,5,6)"])
def test_a_second_statement_is_refused(tmp_path, text):
    """ExprTk read ``k true`` as 1 and ``k if(k>1,5,6)`` as 5: the last
    statement's value."""
    with pytest.raises(ModelError) as info:
        Model.from_net(str(_net(tmp_path, text)))
    assert repr(text) in str(info.value)
    assert "where the text should end" in str(info.value)


@pytest.mark.parametrize("text", ["x() k", "x()*k", "x*k", "(x)k", "x k", "k x()"])
def test_the_same_product_otherwise_written_runs_on_both_paths(tmp_path, text):
    model = Model.from_net(str(_net(tmp_path, text)))
    for codegen in (False, True):
        assert _rate(model, codegen=codegen) == pytest.approx(6.0, rel=1e-6)


def test_a_function_against_another_functions_brackets_is_refused():
    """The builder drops a function's brackets in the bodies that call it
    (``g()`` -> ``g``) before anything compiles, and ``g()k`` came out the one
    name ``gk``. It refuses the text now, as the tree does."""
    b = ModelBuilder()
    b.add_parameter("k", 2.0)
    b.add_parameter("gk", 7.0)
    b.add_species("A", 3.0)
    b.add_function("g", "3")
    b.add_function("f", "g()k")
    b.add_reaction(["A"], [], law="f")
    with pytest.raises(RuntimeError) as info:
        b.build()
    assert "'g()k'" in str(info.value)
    assert "written against 'g()'" in str(info.value)


def test_the_engines_own_reading_refuses_a_glued_name_too(tmp_path, engine_reading):
    """A program without Python reads text with the engine's own rules, which
    refuse ``x()k`` as well."""
    with pytest.raises(ModelError, match="written against 'x\\(\\)'"):
        Model.from_net(str(_net(tmp_path, "x()k")))
    model = Model.from_net(str(_net(tmp_path, "x()*k")))
    assert _rate(model, codegen=False) == pytest.approx(6.0, rel=1e-6)


def test_a_text_compiled_during_a_run_is_read_by_the_tree_too(tmp_path):
    """Texts are compiled after load as well (switch conditions, clock texts,
    the Jacobian's derivatives); each goes through the printer."""
    model = Model.from_net(str(_net(tmp_path, "x*k")))
    core = model._core
    np.testing.assert_array_equal(core.evaluate_over_times("x()*k", [0.0, 1.0], 0.0), [6.0, 6.0])
    with pytest.raises(RuntimeError, match="written against an empty call"):
        core.evaluate_over_times("x()k", [0.0], 0.0)


# ─── What the engine rewrote is the printer's now ─────────────────────────────


def test_the_printer_writes_the_engines_spelling():
    names = _Names({"obs", "k", "const", "time", "f"}, {"const": "r_const", "time": "r_time"})
    cases = {
        # A scalar written as a call is the name alone; a function's call stays.
        "obs()*k": "obs*k",
        "tfun_t()*k": "tfun_t()*k",
        # The engine's constants and a symbol named as an ExprTk word, by key.
        "_pi*const": "u_pi*r_const",
        # time() is the clock beside a scalar named time.
        "time()+time": "time()+r_time",
        # and, or as ExprTk's words; & and | as they are.
        "(k>1)&&(obs<2)||k": "((k>1) and (obs<2)) or k",
        "(k>1)&(obs<2)": "(k>1)&(obs<2)",
        # A literal ExprTk would read an ulp off, spelled exactly; others as written.
        "k*7.77e-05": "k*" + core_mod._exprtk_literal("7.77e-05"),
        "k*2.5e-3": "k*2.5e-3",
    }
    for text, printed in cases.items():
        assert engine_text(text, names) == printed, text
    assert core_mod._exprtk_literal("7.77e-05") != "7.77e-05"
    assert core_mod._exprtk_literal("2.5e-3") == "2.5e-3"


def test_the_printer_reads_names_by_membership_without_copying_them():
    class Only:
        """No __iter__: a copy would raise."""

        def __contains__(self, name):
            return name == "obs"

        def key(self, name):
            return name

        def is_function(self, name):
            return False

    assert engine_text("obs()*2", Only()) == "obs*2"


def test_a_refusal_names_the_text():
    with pytest.raises(ExpressionSyntaxError) as info:
        engine_text("x()k", _Names({"x", "k", "xk"}))
    assert "'x()k'" in str(info.value)
    # Where no name has a key of its own, the tree reads the print as the
    # text with its scalar's brackets dropped.
    tree = parse("obs()*(k+1)", symbols={"obs", "k"})
    assert parse(to_engine(tree, _Names({"obs", "k"})), symbols={"obs", "k"}) == parse(
        "obs*(k+1)", symbols={"obs", "k"}
    )


@pytest.mark.parametrize(
    "body",
    [
        "obs()*k",
        "_pi*k",
        "if((obs>1)&&(k<3),obs,k)",
        "(obs>1)||(k<1)",
        "k*0.49999999999999997",
        "k*7.77e-05+obs^3",
        "-k^2+(obs)(k)",
        "k*(obs-1e-3)/(1+obs)",
    ],
)
def test_each_rewrite_keeps_its_values(tmp_path, body):
    """The printer's text and the engine's own reading of the original give
    the same doubles."""
    net = tmp_path / "w.net"
    net.write_text(
        "begin parameters\n 1 k 2.5\nend parameters\nbegin species\n 1 A() 3\nend species\n"
        "begin reactions\n 1 1 0 f #_R1\nend reactions\n"
        "begin groups\n 1 obs 1\nend groups\n"
        f"begin functions\n 1 f() {body}\nend functions\n"
    )
    values = {}
    for tree in (True, False):
        was = core_mod._print_through_tree(tree)
        try:
            core = Model.from_net(str(net))._core
            values[tree] = [
                core._eval_functions(t, [s])["f"] for t in (0.0, 2.0) for s in (0.0, 0.3, 3.0, 1e9)
            ]
        finally:
            core_mod._print_through_tree(was)
    assert [_bits(v) for v in values[True]] == [_bits(v) for v in values[False]]


# ─── The two readings over the repository's models ────────────────────────────


def _bits(v: float) -> bytes:
    return struct.pack("<d", float(v))


def _models() -> list[Path]:
    files = sorted(DATA.glob("*.net"))
    files += sorted(p for p in DATA.glob("*.xml") if b"<sbml" in p.read_bytes()[:4000])
    return files


def _reading(path: Path, tree: bool) -> dict:
    was = core_mod._print_through_tree(tree)
    try:
        try:
            load = Model.from_net if path.suffix == ".net" else Model.from_sbml
            model = load(str(path))
        except Exception as e:  # noqa: BLE001 - a refusal is compared too
            return {"refused": type(e).__name__}
        core = model._core
        start = [float(v) for v in core.get_initial_state()]
        states = [start, [0.0] * len(start), [2.0 * v + 0.5 for v in start]]
        out = {
            "params": [_bits(core.get_param(n)) for n in core.param_names],
            "functions": [
                sorted((k, _bits(v)) for k, v in core._eval_functions(t, s).items())
                for t in (0.0, 3.5)
                for s in states
            ],
        }
        if path.suffix == ".net" and core.n_species <= 200:
            res = Simulator(model, method="ode", codegen=False).run(t_span=(0, 5), n_points=6)
            out["trajectory"] = np.asarray(res.species).tobytes()
        return out
    finally:
        core_mod._print_through_tree(was)


@pytest.mark.parametrize("path", _models(), ids=lambda p: p.name)
def test_both_readings_give_the_same_values(path):
    """Every model in tests/data: its parameters, its functions at sampled
    states and, for a network, an interpreted run, bit for bit under the
    printer's text and under the engine's own reading."""
    assert _reading(path, True) == _reading(path, False)


def test_an_interrupt_while_the_tree_prints_reaches_python(tmp_path, monkeypatch):
    """Python runs a Ctrl-C's handler inside the printer, which a load or a
    run calls with Python's lock taken back. The interrupt is raised when the
    engine returns to Python, as one that arrives during a load always was,
    not turned into a text that did not compile (which a switch's lazy
    compile would have cached for the rest of the model's life)."""
    import bngsim._expr_engine as engine

    calls = []

    def interrupted(text, names):
        calls.append(text)
        raise KeyboardInterrupt

    path = _net(tmp_path, _unseen("x*k"))
    monkeypatch.setattr(engine, "engine_print", interrupted)
    # Python's own handler, as an interactive session has (a test runner's
    # worker may ignore the signal).
    handler = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt):
            Model.from_net(str(path))
    finally:
        signal.signal(signal.SIGINT, handler)
    assert calls
    monkeypatch.undo()
    # Afterwards the tree prints again.
    model = Model.from_net(str(path))
    assert _rate(model, codegen=False) == pytest.approx(6.0, rel=1e-6)


class Deadline(Exception):
    """What a SIGALRM handler of the user's raises."""


def test_another_exception_while_the_tree_prints_reaches_python(tmp_path, monkeypatch):
    """An exception the printer meets that is no refusal, as a signal handler
    raises one wherever Python runs, is raised again, whole, when the engine
    returns to Python: not reported as the text failing to compile."""
    import bngsim._expr_engine as engine

    def interrupted(text, names):
        raise Deadline("time is up")

    path = _net(tmp_path, _unseen("x*k"))
    monkeypatch.setattr(engine, "engine_print", interrupted)
    with pytest.raises(Deadline, match="time is up"):
        Model.from_net(str(path))
    monkeypatch.undo()
    assert _rate(Model.from_net(str(path)), codegen=False) == pytest.approx(6.0, rel=1e-6)


class Halt(BaseException):
    """What another thread raises in this one (``PyThreadState_SetAsyncExc``)."""


def test_an_exception_raised_in_a_thread_while_the_tree_prints_reaches_that_thread(
    tmp_path, monkeypatch
):
    """No signal handler runs on a thread but the main one, so there only
    another thread raises in the printer, and only as a class: it is raised
    again in the same thread, as its class. An Exception the printer's own
    code raises there is the compile's failure."""
    import bngsim._expr_engine as engine

    def halted(text, names):
        raise Halt

    def broken(text, names):
        raise Deadline("time is up")

    path = _net(tmp_path, _unseen("x*k"))
    caught: list[BaseException] = []

    def load() -> None:
        try:
            Model.from_net(str(path))
        except BaseException as e:  # noqa: BLE001 - the test is what arrives
            caught.append(e)

    for printer in (halted, broken):
        monkeypatch.setattr(engine, "engine_print", printer)
        worker = threading.Thread(target=load)
        worker.start()
        worker.join(60)
        assert not worker.is_alive()
    assert type(caught[0]) is Halt
    assert isinstance(caught[1], ModelError)
    assert "Deadline: time is up" in str(caught[1])


def test_a_deferred_exception_holds_no_view_of_the_names(tmp_path, monkeypatch):
    """The exception comes back without the printer's frames, and a view of
    names kept past the call refuses to be read rather than read freed
    memory."""
    import bngsim._expr_engine as engine

    kept = []

    def interrupted(text, names):
        kept.append(names)
        raise Deadline("time is up")

    monkeypatch.setattr(engine, "engine_print", interrupted)
    with pytest.raises(Deadline) as info:
        Model.from_net(str(_net(tmp_path, _unseen("x*k"))))
    tb = info.value.__traceback__
    while tb is not None:
        assert "names" not in tb.tb_frame.f_locals
        tb = tb.tb_next
    # One printer call: the texts after it waited for the exception to reach
    # Python, read with the engine's own reading.
    assert len(kept) == 1
    with pytest.raises(RuntimeError, match="now over"):
        "x" in kept[0]  # noqa: B015 - the read is the test


def test_a_kept_print_serves_only_a_model_whose_names_answer_alike(tmp_path):
    """The engine keeps each print with the answers about names it rests on.
    The same text in a model with a parameter named time reads that parameter,
    and in one without it, the clock: neither is given the other's print."""
    text = _unseen("time*2")
    with_time = tmp_path / "with_time.net"
    with_time.write_text(_NET.replace("4 x2  11", "4 x2  11\n    5 time 1.5").format(text))
    without = _net(tmp_path, text)
    for path, value in ((with_time, 3.0), (without, 1.4), (with_time, 3.0), (without, 1.4)):
        core = Model.from_net(str(path))._core
        assert core._eval_functions(0.7, [3.0])["f"] == pytest.approx(value, rel=1e-15)


@pytest.mark.skipif(not bngsim.HAS_NFSIM, reason="NFsim not compiled in")
def test_nfsim_tells_a_parameter_of_minus_zero_from_zero():
    """NFsim keeps the parameter values it worked out for the overrides in
    force; -0.0 is not 0.0 to them (kv = 1/(NA*V))."""
    s = core_mod.NfsimSimulator(str(DATA / "nfsim" / "model_parameters.xml"))
    s.initialize(7)
    got = []
    for v in (0.0, -0.0, 0.0):
        s.set_param("V", v)
        got.append(s.get_parameter("kv"))
    assert got == [math.inf, -math.inf, math.inf]


def test_a_clone_compiles_what_its_source_printed_without_the_printer(monkeypatch):
    """A batch's rows are clones, and each compiles the same switch conditions
    again: from the text its source's evaluator kept, with no Python."""
    import bngsim._expr_engine as engine

    model = Model.from_net(str(DATA / "func_composition.net"))
    texts = [f"A_tot>k1*{i}" for i in range(20)]
    residuals = [model._core.state_switch_residual(t) for t in texts]
    printed: list[str] = []
    real = engine.engine_print

    def counting(text, names):
        printed.append(text)
        return real(text, names)

    monkeypatch.setattr(engine, "engine_print", counting)
    clone = model.clone()
    assert [clone._core.state_switch_residual(t) for t in texts] == residuals
    assert printed == []
    new = _unseen("A_tot>k2")
    clone._core.state_switch_residual(new)
    assert printed == [new]


def _functions_net(tmp_path: Path, bodies: list[str]) -> Path:
    path = tmp_path / "fs.net"
    functions = "".join(f"    {i + 1} f{i}() {body}\n" for i, body in enumerate(bodies))
    path.write_text(
        _NET.split("begin functions")[0].replace("1 1 0 f #_R1", "1 1 0 f0 #_R1")
        + f"begin functions\n{functions}end functions\n"
    )
    return path


def test_a_build_prints_each_text_once_and_stops_at_a_refusal(tmp_path, monkeypatch):
    """A build prints its functions before it compiles them, and compiles
    those prints: each text is printed once. Where one is refused, printing
    stops there, and the compile reports it."""
    import bngsim._expr_engine as engine

    printed: list[str] = []
    real = engine.engine_print

    def counting(text, names):
        printed.append(text)
        return real(text, names)

    monkeypatch.setattr(engine, "engine_print", counting)
    bodies = [_unseen("x*k") for _ in range(5)]
    Model.from_net(str(_functions_net(tmp_path, bodies)))
    assert sorted(printed) == sorted(bodies)
    printed.clear()
    refused = ["k true", *(_unseen("x*k") for _ in range(4))]
    with pytest.raises(ModelError, match="where the text should end"):
        Model.from_net(str(_functions_net(tmp_path, refused)))
    assert printed == ["k true", "k true"]


@pytest.mark.skipif(not bngsim.HAS_NFSIM, reason="NFsim not compiled in")
def test_nfsim_threads_setting_parameters_while_others_run_do_not_deadlock():
    """NFsim's parameter table compiles through the printer, which takes
    Python's lock, and NFsim's bindings that set a parameter keep Python's lock
    while they wait for NFsim's stream lock. The table is worked out before
    that lock is taken, so a thread setting parameters on a live session and
    one starting runs both finish."""
    xml = DATA / "nfsim" / "model_parameters.xml"
    script = textwrap.dedent(
        f"""
        import threading
        import bngsim._bngsim_core as core
        XML = {str(xml)!r}
        stop = False
        def runs():
            ts = core.TimeSpec()
            ts.t_start, ts.t_end, ts.n_points = 0.0, 1.0, 2
            for i in range(40):
                s = core.NfsimSimulator(XML)
                s.set_param("kp", 0.01 + 1e-6 * i)
                s.run(ts, 7, 0.0)
        def session():
            s = core.NfsimSimulator(XML)
            s.initialize(7)
            while not stop:
                s.set_param("km", 0.1)
                s.clear_param_overrides()
        a = threading.Thread(target=runs, daemon=True)
        b = threading.Thread(target=session, daemon=True)
        a.start(); b.start(); a.join(); stop = True; b.join()
        print("finished")
        """
    )
    done = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=300
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert done.stdout.strip() == "finished"


def test_texts_compile_from_many_threads_at_once():
    """from_net reads without Python's lock, and each compile takes it back
    for the printer: loads on many threads finish and agree."""
    path = DATA / "func_composition.net"
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        cores = list(pool.map(lambda _: Model.from_net(str(path))._core, range(32)))
    texts = {tuple(c._compiled_expressions()) for c in cores}
    assert len(texts) == 1
    assert all("()" not in t or "time()" in t for t in next(iter(texts)))
