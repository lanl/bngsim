"""Issue #2536: a ``poplevel`` does not turn a BNGL run into a PSA run.

BNG2.pl's ``simulate`` set the method to ``psa`` whenever a ``poplevel`` was given
through 2.9.3, whatever ``method`` was written. Since 2.9.4 it runs the method as
written, and only ``psa`` reads the ``poplevel``. ``parse_bngl_protocol``,
``run_protocol`` and ``run_bngl`` held the 2.9.3 rule with nothing said, so a file
that asks for an ODE run got a stochastic one.

The model is ``A() -> 0`` at rate ``k = 0.1`` from 1000 molecules, on a
hand-written network, so most tests need no BioNetGen. Each expected value has
an oracle that is not bngsim:

* **ODE**: ``A(t) = 1000 exp(-k t)``. BNG2.pl 2.9.7 writes 367.8794252008 at
  ``t = 10`` for ``simulate({method=>"ode",poplevel=>10,...})``, and 2.9.3, which
  runs PSA there, writes 257.
* **Exact SSA**: each firing removes one molecule, so a run capped at 7 firings
  (``max_sim_steps=>7``) ends at exactly 993. BNG2.pl 2.9.7 writes 993 for
  ``method=>"ssa"`` with ``poplevel=>10``.
* **PSA** at ``poplevel=>10``: each scaled firing removes ``floor(A/10)``
  molecules while ``A`` is past 20, so 7 firings go 1000, 900, 810, 729, 657,
  592, 533, 480. BNG2.pl 2.9.7 writes 480 for ``method=>"psa"``, and 2.9.3
  writes 480 for ``method=>"ssa"`` with the ``poplevel`` too.

The BNG2.pl runs were made with BioNetGen 2.9.7 and 2.9.3 on the same files. One
test here runs whatever BNG2.pl is installed on the issue's file.
"""

from __future__ import annotations

import math
import re
import subprocess
import warnings
from pathlib import Path

import bngsim
import pytest
from bngsim import ConversionError, ConversionWarning
from bngsim._bngl_loader import _bng2_env, generate_network_call
from bngsim._bngpath import resolve_bng
from bngsim.convert import parse_bngl_protocol, write_bngl_protocol, write_sedml_protocol

NET = """\
begin parameters
    1 k   0.1
end parameters
begin species
    1 A() 1000
end species
begin reactions
    1 1 0 k
end reactions
begin groups
    1 Atot 1
end groups
"""

# The runs use run_network's tolerances, 1e-8 relative and absolute, which put
# the ODE's end value within 5e-8 of the closed form here. A stochastic run
# cannot pass at this: PSA at poplevel 10 moves A by tens, and exact SSA has a
# standard deviation of 15 at t = 10 (binomial, n = 1000, p = 1/e).
RTOL = 1e-6

ODE_END = 1000 * math.exp(-1)  # t = 10 at k = 0.1
SSA_AFTER_7 = 993  # 1000 - 7
PSA_AFTER_7 = 480  # A -> A - floor(A/10), seven times


def test_the_psa_oracle_is_the_scaling_rule() -> None:
    """The 480 above, from the rule and not from a run."""
    a = 1000
    for _ in range(7):
        a -= a // 10
    assert a == PSA_AFTER_7


def _model(tmp_path: Path) -> bngsim.Model:
    path = tmp_path / "decay.net"
    path.write_text(NET)
    return bngsim.Model.from_net(str(path))


def _parse(action: str, *, strict: bool = True):
    """The protocol of one action after ``generate_network``, with the parse's
    warnings left out: the tests of what it says read them on their own."""
    text = f"begin model\nend model\ngenerate_network({{overwrite=>1}})\n{action}\n"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConversionWarning)
        return parse_bngl_protocol(text, strict=strict)


def _run(tmp_path: Path, action: str, **kwargs):
    spec = _parse(action, strict=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConversionWarning)
        return bngsim.run_protocol(_model(tmp_path), spec, **kwargs)[0]


def _end(result) -> float:
    return float(result.observables["Atot"][-1])


CAPPED = "poplevel=>10,t_end=>100,n_steps=>1,max_sim_steps=>7,seed=>1"
TO_TEN = "poplevel=>10,t_end=>10,n_steps=>2,seed=>1"
SCAN = 'parameter=>"k",par_min=>0.1,par_max=>0.2,n_scan_pts=>2'


# --------------------------------------------------------------------------- #
# the method written is the method run
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "action",
    [f'simulate({{method=>"ode",{TO_TEN}}})', f"simulate_ode({{{TO_TEN}}})"],
    ids=["method-ode", "simulate_ode"],
)
def test_an_ode_run_with_a_poplevel_is_the_ode_run(tmp_path, action) -> None:
    """The issue's file: it ended at 389, a PSA draw, for the ODE's 367.88."""
    run = _run(tmp_path, action)
    assert run.method == "ode"
    assert _end(run.result) == pytest.approx(ODE_END, rel=RTOL)
    assert run.result.record["run"]["method"] == "ode"


@pytest.mark.parametrize(
    "action",
    [f'simulate({{method=>"ssa",{CAPPED}}})', f"simulate_ssa({{{CAPPED}}})"],
    ids=["method-ssa", "simulate_ssa"],
)
def test_an_ssa_run_with_a_poplevel_is_exact_ssa(tmp_path, action) -> None:
    """Seven firings of exact SSA remove seven molecules. Run as PSA, as it
    was, they remove 520."""
    run = _run(tmp_path, action)
    assert run.method == "ssa"
    assert _end(run.result) == SSA_AFTER_7
    assert run.result.record["run"]["method"] == "ssa"


@pytest.mark.parametrize(
    "action",
    [f'simulate({{method=>"psa",{CAPPED}}})', f"simulate_psa({{{CAPPED}}})"],
    ids=["method-psa", "simulate_psa"],
)
def test_psa_still_reads_its_poplevel(tmp_path, action) -> None:
    """The fix takes the poplevel from no PSA run: seven scaled firings."""
    spec = _parse(action)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # and nothing is said of a PSA run
        run = bngsim.run_protocol(_model(tmp_path), spec)[0]
    assert run.method == "psa"
    assert _end(run.result) == PSA_AFTER_7
    assert run.result.record["run"]["poplevel"] == 10.0


def test_an_ode_scan_with_a_poplevel_is_an_ode_scan(tmp_path) -> None:
    """BNG2.pl 2.9.7's .scan file has 3.67879425e+02 and 1.35335285e+02; 2.9.3,
    which runs each point as PSA, has 257 and 76."""
    run = _run(tmp_path, f'parameter_scan({{method=>"ode",{SCAN},{TO_TEN}}})')
    assert run.method == "ode"
    ends = [_end(r) for r in run.scan_results]
    assert ends == pytest.approx([ODE_END, 1000 * math.exp(-2)], rel=RTOL)


def test_an_ode_bifurcation_with_a_poplevel_is_an_ode_bifurcation(tmp_path) -> None:
    """A bifurcation never resets, so each point decays on from the last:
    exp(-1), then exp(-2) more, and back down exp(-2) and exp(-1) more. BNG2.pl
    2.9.7 writes 3.67879425e+02 and 4.97870669e+01 forward, and 6.73794782e+00
    and 2.47875278e+00 backward."""
    run = _run(tmp_path, f'bifurcate({{method=>"ode",{SCAN},{TO_TEN}}})')
    assert run.method == "ode"
    forward = [_end(r) for r in run.scan_results]
    backward = [_end(r) for r in run.backward_results]
    assert forward == pytest.approx([1000 * math.exp(-1), 1000 * math.exp(-3)], rel=RTOL)
    assert backward == pytest.approx([1000 * math.exp(-5), 1000 * math.exp(-6)], rel=RTOL)


@pytest.mark.parametrize(
    "action, method",
    [
        (f'simulate({{method=>"ode",{TO_TEN}}})', "ode"),
        (f'simulate({{method=>"cvode",{TO_TEN}}})', "ode"),
        (f'simulate({{method=>"ssa",{TO_TEN}}})', "ssa"),
        (f'simulate({{method=>"pla",{TO_TEN}}})', "pla"),
        (f'simulate({{method=>"nf",{TO_TEN}}})', "nf"),
        (f'simulate({{method=>"psa",{TO_TEN}}})', "psa"),
        (f"simulate_ode({{{TO_TEN}}})", "ode"),
        (f"simulate_ssa({{{TO_TEN}}})", "ssa"),
        (f"simulate_pla({{{TO_TEN}}})", "pla"),
        (f"simulate_psa({{{TO_TEN}}})", "psa"),
        (f"simulate_nf({{{TO_TEN}}})", "nf"),
        (f'parameter_scan({{method=>"ssa",{SCAN},{TO_TEN}}})', "ssa"),
        (f'bifurcate({{method=>"ode",{SCAN},{TO_TEN}}})', "ode"),
    ],
)
def test_the_parse_keeps_the_method_written(action, method) -> None:
    """Each row is the method BNG2.pl 2.9.7 prints for the action
    (``ACTION: simulate( method=>... )``, ``cvode`` for ode) and hands
    ``run_network`` or NFsim. 2.9.3 prints ``psa`` for every row but
    ``simulate_nf``."""
    (exp,) = _parse(action, strict=False).experiments
    assert exp.method == method
    assert exp.extra["poplevel"] == 10  # kept, for a writer to give back
    assert exp.approximations == ()


@pytest.mark.parametrize("poplevel", ["", "poplevel=>10,"])
def test_cvode_is_run_as_ode(tmp_path, poplevel) -> None:
    """BNG2.pl's own name for ``ode``: 2.9.7 runs ``cvode`` for either and ends at
    1000/e. With a poplevel it ran here, as PSA, and without one was refused."""
    spec = _parse(f'simulate({{method=>"cvode",{poplevel}t_end=>10,n_steps=>2}})', strict=False)
    (run,) = bngsim.run_protocol(_model(tmp_path), spec)
    assert run.method == "ode"
    assert _end(run.result) == pytest.approx(ODE_END, rel=RTOL)


@pytest.mark.parametrize("method", ["nf", "rm", "pla"])
def test_a_method_a_replay_refuses_is_refused_with_its_poplevel(tmp_path, method) -> None:
    """With a poplevel these ran as PSA. They are refused as they are without
    one, and the refusal says what the poplevel no longer does."""
    spec = _parse(f'simulate({{method=>"{method}",{TO_TEN}}})', strict=False)
    with pytest.raises(ConversionError, match="steps bngsim cannot run") as refused:
        bngsim.run_protocol(_model(tmp_path), spec)
    assert "its poplevel does not make it a PSA run" in str(refused.value)
    assert ("simulate_nf never read one" in str(refused.value)) == (method == "nf")
    plain = _parse(f'simulate({{method=>"{method}",t_end=>10,n_steps=>2}})', strict=False)
    with pytest.raises(ConversionError, match="steps bngsim cannot run") as refused:
        bngsim.run_protocol(_model(tmp_path), plain)
    assert "poplevel" not in str(refused.value)


def test_a_run_with_a_poplevel_round_trips_as_written() -> None:
    spec = _parse(f'simulate({{method=>"ssa",{TO_TEN}}})')
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConversionWarning)
        again = parse_bngl_protocol(write_bngl_protocol(spec))
    assert again.steps == spec.steps
    assert 'method=>"ssa"' in write_bngl_protocol(spec)


# --------------------------------------------------------------------------- #
# what is said, and when
# --------------------------------------------------------------------------- #
def _said(fn) -> list[str]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fn()
    assert all(issubclass(w.category, ConversionWarning) for w in caught), caught
    return [str(w.message) for w in caught]


@pytest.mark.parametrize("strict", [True, False])
def test_the_parse_says_a_poplevel_is_ignored_and_refuses_nothing(strict) -> None:
    """The protocol holds the run BNG2.pl 2.9.4 and later make of the action,
    so it is not lossy, and a strict parse takes it."""
    text = f'begin model\nend model\nsimulate({{method=>"ode",{TO_TEN}}})\n'
    spec = None

    def parse() -> None:
        nonlocal spec
        spec = parse_bngl_protocol(text, strict=strict)

    (message,) = _said(parse)
    assert "'simulate' gives a poplevel" in message
    assert 'carried as method=>"ode"' in message and 'Name method=>"psa"' in message
    assert spec.lossy == () and spec.dropped == ()


def test_the_warning_names_the_callers_line() -> None:
    text = f'begin model\nend model\nsimulate({{method=>"ode",{TO_TEN}}})\n'
    with pytest.warns(ConversionWarning, match="gives a poplevel") as caught:
        parse_bngl_protocol(text)
    assert caught[0].filename == __file__


@pytest.mark.parametrize(
    "action",
    [
        f'simulate({{method=>"psa",{TO_TEN}}})',
        f"simulate_psa({{{TO_TEN}}})",
        'simulate({method=>"ssa",t_end=>10,n_steps=>2,seed=>1})',
        # simulate_nf never read a poplevel, in any BNG2.pl: nothing changed.
        f"simulate_nf({{{TO_TEN}}})",
    ],
    ids=["method-psa", "simulate_psa", "ssa-without-one", "simulate_nf"],
)
def test_the_parse_says_nothing_where_nothing_is_ignored_or_changed(action) -> None:
    text = f"begin model\nend model\n{action}\n"
    assert _said(lambda: parse_bngl_protocol(text, strict=False)) == []


def test_a_replay_says_it_once_for_the_protocol_before_anything_runs(tmp_path) -> None:
    """One warning names every such run. A scan makes one run a point, and a
    warning at each would say it three times here for the scan alone."""
    # The stochastic runs come first, on whole numbers of molecules: after an
    # ODE run they would warn of rounding the amounts too.
    spec = _parse(
        f'parameter_scan({{method=>"ssa",{SCAN},n_scan_pts=>3,{TO_TEN}}})\n'
        f'simulate({{method=>"psa",{TO_TEN}}})\n'
        'simulate({method=>"ode",t_end=>1,n_steps=>1})\n'
        f'simulate({{method=>"ode",{TO_TEN}}})'
    )
    model = _model(tmp_path)
    (message,) = _said(lambda: bngsim.run_protocol(model, spec))
    assert message.startswith(
        'run 1 (parameter_scan method=>"ssa"); run 4 (simulate method=>"ode"): these runs give'
    )
    assert "the poplevel is ignored" in message
    assert "run 2" not in message and "run 3" not in message


def test_a_replay_says_it_before_a_later_step_fails(tmp_path) -> None:
    """Before anything runs: a later step that fails does not take it away."""
    spec = _parse(f'simulate({{method=>"ode",{TO_TEN}}})\nsetParameter("no_such_parameter",1)')
    with (
        pytest.warns(ConversionWarning, match="the poplevel is ignored"),
        pytest.raises(bngsim.BngsimError),
    ):
        bngsim.run_protocol(_model(tmp_path), spec)


# --------------------------------------------------------------------------- #
# a poplevel with no method
# --------------------------------------------------------------------------- #
NO_METHOD = [
    f"simulate({{{TO_TEN}}})",
    f"parameter_scan({{{SCAN},{TO_TEN}}})",
    f"bifurcate({{{SCAN},{TO_TEN}}})",
]


@pytest.mark.parametrize("action", NO_METHOD, ids=["simulate", "parameter_scan", "bifurcate"])
def test_a_poplevel_with_no_method_is_lossy(tmp_path, action) -> None:
    """BNG2.pl 2.9.3 runs it as PSA, and 2.9.4 and later stop the file there
    (``simulate() requires 'method' parameter``). So it is refused, and carried as
    the run 2.9.3 made of it."""
    verb = action.split("(")[0]
    with pytest.raises(ConversionError, match="a poplevel with no method"):
        _parse(action, strict=True)
    spec = _parse(action, strict=False)
    (exp,) = spec.experiments
    assert exp.method == "psa" and spec.lossy == (verb,)
    (note,) = exp.approximations
    assert note.startswith("a poplevel with no method") and 'carried as method=>"psa"' in note
    with pytest.raises(ConversionError, match="a poplevel with no method"):
        bngsim.run_protocol(_model(tmp_path), spec)


def test_allow_lossy_runs_a_poplevel_with_no_method_as_psa_and_says_so_once(tmp_path) -> None:
    spec = _parse(f"simulate({{{CAPPED}}})", strict=False)
    model = _model(tmp_path)
    runs = None

    def run() -> None:
        nonlocal runs
        runs = bngsim.run_protocol(model, spec, allow_lossy=True)

    (message,) = _said(run)  # the lossy warning, and not a second for the poplevel
    assert "a poplevel with no method" in message and 'carried as method=>"psa"' in message
    assert runs[0].method == "psa"
    assert _end(runs[0].result) == PSA_AFTER_7


def test_the_parse_says_a_poplevel_with_no_method_once() -> None:
    text = f"begin model\nend model\nsimulate({{{TO_TEN}}})\n"
    (message,) = _said(lambda: parse_bngl_protocol(text, strict=False))
    assert "a poplevel with no method" in message


def test_an_action_that_names_its_method_is_not_a_run_with_none() -> None:
    """simulate_ode names ode, so its poplevel is ignored and nothing is lossy."""
    spec = _parse(f"simulate_ode({{{TO_TEN}}})", strict=True)
    assert spec.lossy == () and spec.experiments[0].approximations == ()


def test_a_run_with_no_method_and_no_poplevel_is_ode_as_before(tmp_path) -> None:
    spec = _parse("simulate({t_end=>10,n_steps=>2})", strict=True)
    assert spec.lossy == ()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run = bngsim.run_protocol(_model(tmp_path), spec)[0]
    assert run.method == "ode"
    assert _end(run.result) == pytest.approx(ODE_END, rel=RTOL)


# --------------------------------------------------------------------------- #
# the network Model.from_bngl loads
# --------------------------------------------------------------------------- #
_CHAIN = """\
begin model
begin parameters
  k 1
end parameters
begin molecule types
  A(s~0~1~2~3~4~5)
end molecule types
begin seed species
  A(s~0) 1000
end seed species
begin observables
  Molecules A5 A(s~5)
end observables
begin reaction rules
  A(s~0) -> A(s~1) k
  A(s~1) -> A(s~2) k
  A(s~2) -> A(s~3) k
  A(s~3) -> A(s~4) k
  A(s~4) -> A(s~5) k
end reaction rules
end model
"""
_CAP = "generate_network({max_iter=>2})"
_CAPPED_CALL = "generate_network({max_iter=>2,overwrite=>1})"
_DEFAULTS_CALL = "generate_network({overwrite=>1})"
_NF = "poplevel=>10,t_end=>1,n_steps=>1,seed=>1,get_final_state=>0"


@pytest.mark.parametrize(
    "actions, call",
    [
        # BNG2.pl 2.9.7 writes 3 species for each of these, the max_iter=>2
        # network, and 2.9.3, which runs PSA at the action, writes all 6.
        (f'simulate({{method=>"nf",{_NF}}})\n{_CAP}\n', _CAPPED_CALL),
        (f'parameter_scan({{method=>"nf",{SCAN},{_NF}}})\n{_CAP}\n', _CAPPED_CALL),
        (
            f'begin protocol\nsimulate({{method=>"nf",{_NF}}})\nend protocol\n'
            f"simulate_protocol()\n{_CAP}\n",
            _CAPPED_CALL,
        ),
        # A network method generates all 6 at the run, in 2.9.7 as in 2.9.3.
        (f'simulate({{method=>"ode",{TO_TEN}}})\n{_CAP}\n', _DEFAULTS_CALL),
        (
            f'begin protocol\nsimulate({{method=>"ode",{TO_TEN}}})\nend protocol\n'
            f"simulate_protocol()\n{_CAP}\n",
            _DEFAULTS_CALL,
        ),
    ],
    ids=["nf", "nf-scan", "nf-protocol-line", "ode", "ode-protocol-line"],
)
def test_a_poplevel_does_not_decide_where_the_network_is_generated(actions, call) -> None:
    """A network-free run generates no network, with a poplevel or without, so
    the ``generate_network`` after it still sets the limits."""
    assert generate_network_call(_CHAIN + actions) == call


def test_a_protocol_line_with_a_poplevel_and_no_method_generates_nothing() -> None:
    """``simulate_protocol`` hands the line's hash to ``simulate``, which refuses
    it for want of a method, and goes on to the next line. BNG2.pl 2.9.7 writes 3
    species for this file, the ``max_iter=>2`` network; 2.9.3 ran PSA at the first
    line and writes 6."""
    text = (
        _CHAIN
        + f"begin protocol\nsimulate({{{TO_TEN}}})\nsimulate_nf({{{_NF}}})\n"
        + f'simulate({{method=>"nf",{_NF}}})\nend protocol\n'
        + f"simulate_protocol()\n{_CAP}\n"
    )
    assert generate_network_call(text) == _CAPPED_CALL


@pytest.mark.skipif(not resolve_bng().ok, reason=f"BNG2.pl unavailable: {resolve_bng().why_not()}")
def test_from_bngl_loads_the_network_bng2_makes_of_the_issues_chain(tmp_path) -> None:
    """The issue's second file: BNG2.pl 2.9.7 writes a network of 3 species for
    it, the ``max_iter=>2`` one, and ``from_bngl`` loaded all 6."""
    path = tmp_path / "chain.bngl"
    path.write_text(_CHAIN + f'simulate({{method=>"nf",{_NF}}})\n{_CAP}\n')
    assert bngsim.Model.from_bngl(path, cache=False).n_species == 3


# --------------------------------------------------------------------------- #
# SED-ML
# --------------------------------------------------------------------------- #
def test_sedml_names_the_method_written() -> None:
    """An SSA run with a poplevel is Gillespie's direct method, exactly, and not
    the PSA run that has no KiSAO term."""
    spec = _parse(f'simulate({{method=>"ssa",{TO_TEN}}})')
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConversionWarning)
        text = write_sedml_protocol(spec)
    assert re.findall(r'<algorithm kisaoID="([^"]+)"', text) == ["KISAO:0000029"]


# --------------------------------------------------------------------------- #
# BNG2.pl itself
# --------------------------------------------------------------------------- #
_BNG = resolve_bng()
_DECAY = """\
begin model
begin parameters
  k 0.1
end parameters
begin molecule types
  A()
end molecule types
begin seed species
  A() 1000
end seed species
begin observables
  Molecules Atot A()
end observables
begin reaction rules
  A() -> 0 k
end reaction rules
end model
generate_network({overwrite=>1})
simulate({method=>"ode",poplevel=>10,t_end=>10,n_steps=>2,seed=>1})
"""


@pytest.mark.skipif(not _BNG.ok, reason=f"BNG2.pl unavailable: {_BNG.why_not()}")
def test_run_bngl_gives_what_bng2_gives_for_the_issues_file(tmp_path) -> None:
    """The issue's file, run by the BNG2.pl installed and by ``run_bngl``."""
    work = tmp_path / "bng2"
    work.mkdir()
    (work / "decay.bngl").write_text(_DECAY)
    done = subprocess.run(
        ["perl", str(_BNG.bng2_pl), "decay.bngl"],
        cwd=work,
        env=_bng2_env(),
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    ran = re.search(r'ACTION: simulate\( method=>"(\w+)" \)', done.stdout)
    assert ran is not None, done.stdout[-2000:]
    if ran.group(1) == "psa":
        pytest.skip(
            "this BNG2.pl is 2.9.3 or older, which runs PSA for a poplevel; the "
            "comparison needs BNG2.pl 2.9.4 or later"
        )
    assert ran.group(1) == "cvode"
    theirs = float((work / "decay.gdat").read_text().split()[-1])
    # BNG2.pl's own run against the closed form, at the .gdat's 13 digits.
    assert theirs == pytest.approx(ODE_END, rel=RTOL)

    source = tmp_path / "decay.bngl"
    source.write_text(_DECAY)
    with pytest.warns(ConversionWarning, match="the poplevel is ignored") as caught:
        out = bngsim.run_bngl(source, bng2_pl=_BNG.bng2_pl)
    assert len(caught) == 1  # the replay's, once; the parse's is not repeated
    assert caught[0].filename == __file__
    assert out[0].method == "ode"
    # Two CVODE runs at 1e-8 tolerances of one network.
    assert _end(out[0].result) == pytest.approx(theirs, rel=RTOL)
