"""Tests for bngsim.convert._protocol — the BNGL simulation-protocol IR + parser.

The shippable bngl-actions parser that recovers the simulation protocol a
``.net`` discarded at network-generation time, so the converter can hand a
consumer a *faithful* deliverable (GH #211, Option 3). Covers the action-verb
vocabulary, hash/positional argument parsing (incl. literal arithmetic), the
bare-vs-``begin actions`` block forms, line continuations/comments/terminators,
the build/IO-directive drop set, the strict-vs-lossy unknown-action boundary,
sequential continuation + multi-stage scans, the ``ProtocolSpec`` query helpers,
and JSON round-trip.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import bngsim
import pytest
from bngsim.convert._protocol import (
    Experiment,
    ProtocolSpec,
    StateChange,
    combine_protocols,
    parse_bngl_protocol,
    write_bngl_protocol,
)

_BNGSIM = Path(__file__).resolve().parents[2]
_BNGL = _BNGSIM / "benchmarks" / "models" / "bngl"


# ─── Single simulate ────────────────────────────────────────────────────────


_SINGLE = """\
begin model
end model
generate_network({overwrite=>1})
simulate({method=>"ode",t_end=>3000,n_steps=>300,print_functions=>1})
"""


def test_single_simulate() -> None:
    p = parse_bngl_protocol(_SINGLE)
    assert p.dropped == ("generate_network",)
    assert len(p.steps) == 1
    e = p.experiments[0]
    assert e.kind == "simulate" and e.method == "ode"
    assert e.t_span == (0.0, 3000.0) and e.n_points == 301
    assert e.extra.get("print_functions") == 1  # unconsumed hash keys kept for provenance


# ─── Sequential continuation (two simulates, a setParameter between) ─────────


_SEQUENTIAL = """\
begin model
end model
generate_network();
simulate({method=>"ode",t_start=>0,t_end=>600,n_steps=>10})
setParameter("Ligand_isPresent",1)
simulate({method=>"ode",t_start=>0,t_end=>60,n_steps=>60})
"""


def test_sequential_continuation() -> None:
    p = parse_bngl_protocol(_SEQUENTIAL)
    exps = p.experiments
    assert len(exps) == 2
    assert exps[0].t_span == (0.0, 600.0) and exps[0].n_points == 11
    assert exps[1].t_span == (0.0, 60.0) and exps[1].n_points == 61
    # The setParameter precedes the *second* experiment, not the first.
    assert p.state_changes_before(exps[0]) == []
    before2 = p.state_changes_before(exps[1])
    assert len(before2) == 1
    assert before2[0] == StateChange("set_parameter", "Ligand_isPresent", 1.0)


# ─── Multi-stage scans with resetConcentrations ─────────────────────────────


_MULTISTAGE = """\
begin model
end model
generate_network({overwrite=>1})
setParameter("coopRT",0)
setParameter("coopB",0)
parameter_scan({method=>"ode",t_end=>10,n_steps=>10,par_min=>0,par_max=>1,n_scan_pts=>20,reset_conc=>1,parameter=>"log_P_ox",suffix=>"00"})
resetConcentrations()
setParameter("coopRT",1)
parameter_scan({method=>"ode",t_end=>10,n_steps=>10,par_min=>0,par_max=>1,n_scan_pts=>20,parameter=>"log_P_ox",suffix=>"10"})
resetConcentrations()
"""


def test_multistage_scan() -> None:
    p = parse_bngl_protocol(_MULTISTAGE)
    scans = [e for e in p.experiments if e.is_scan]
    assert len(scans) == 2
    s0 = scans[0]
    assert s0.scan_parameter == "log_P_ox"
    assert (s0.scan_min, s0.scan_max, s0.scan_points) == (0.0, 1.0, 20)
    assert s0.reset_between is True and s0.label == "00"
    # resetConcentrations resets concentrations only, as in BNG2.pl: before
    # scan[1] coopB=0 still holds, and coopRT=1 replaces coopRT=0 (issue #1366).
    before = p.state_changes_before(scans[1])
    assert before == [
        StateChange("set_parameter", "coopB", 0.0),
        StateChange("set_parameter", "coopRT", 1.0),
    ]


# ─── Argument parsing edge cases ────────────────────────────────────────────


def test_arithmetic_and_string_args() -> None:
    p = parse_bngl_protocol(
        'begin model\nend model\nsimulate({method=>"ode",t_end=>3600*5,n_steps=>100})\n'
    )
    e = p.experiments[0]
    assert e.t_span[1] == 18000.0  # literal arithmetic evaluated


def test_setconcentration_numeric_and_expr() -> None:
    p = parse_bngl_protocol(
        "begin model\nend model\n"
        'setConcentration("A(b)",100)\n'
        'setConcentration("B",A0*2)\n'
        'simulate({method=>"ode",t_end=>1,n_steps=>1})\n'
    )
    sc = [s for s in p.steps if isinstance(s, StateChange)]
    assert sc[0] == StateChange("set_concentration", "A(b)", 100.0)
    # A parameter-referencing value can't be resolved here — kept verbatim.
    assert sc[1].kind == "set_concentration" and sc[1].target == "B"
    assert sc[1].value is None and sc[1].value_expr == "A0*2"


def test_begin_actions_block_and_comments() -> None:
    text = """\
begin model
  begin parameters
    k1 1.0   # a rate constant, not an action
  end parameters
end model
begin actions
  # leading comment
  simulate({method=>"ssa",\\
            t_end=>50,n_steps=>50});
end actions
"""
    p = parse_bngl_protocol(text)
    assert len(p.experiments) == 1
    e = p.experiments[0]
    assert e.method == "ssa" and e.t_span == (0.0, 50.0)  # continuation joined


def test_model_block_params_not_actions() -> None:
    # `simulate`-looking lines never appear in a model block, but ensure a
    # parameter assignment inside begin/end model is not mistaken for an action.
    text = "begin model\nbegin parameters\n simulate_rate 2.0\nend parameters\nend model\n"
    p = parse_bngl_protocol(text)
    assert p.experiments == []


# ─── Capability boundary: build verbs drop, unknown verbs gate ──────────────


def test_build_directives_dropped() -> None:
    text = (
        "begin model\nend model\n"
        "generate_network({overwrite=>1})\n"
        "writeSBML({})\n"
        "saveConcentrations()\n"
        'simulate({method=>"ode",t_end=>1,n_steps=>1})\n'
    )
    p = parse_bngl_protocol(text)
    assert "generate_network" in p.dropped and "writeSBML" in p.dropped
    # saveConcentrations IS a protocol state action, not a build directive.
    assert any(isinstance(s, StateChange) and s.kind == "save_concentrations" for s in p.steps)


# ─── generate_network finiteness cap capture (lanl/PyBNF #485) ───────────────


def test_generate_network_cap_captured_verbatim() -> None:
    """A generate_network carrying a finiteness cap (max_stoich / max_agg / max_iter) is
    still dropped from the replayable steps, but its call is retained verbatim in
    ``network_gen`` so a re-emitted actions block can honor the cap rather than
    network-generate unbounded (lanl/PyBNF #485)."""
    text = (
        "begin model\nend model\n"
        "generate_network({overwrite=>1,max_stoich=>{EGF=>4,EGFR=>4}})\n"
        'simulate({method=>"ode",t_end=>1,n_steps=>1})\n'
    )
    p = parse_bngl_protocol(text)
    assert p.network_gen == "generate_network({overwrite=>1,max_stoich=>{EGF=>4,EGFR=>4}})"
    # provenance unchanged: generate_network is still a dropped build directive
    assert p.dropped == ("generate_network",)
    assert len(p.experiments) == 1  # the cap is not a simulation step


def test_no_generate_network_leaves_network_gen_none() -> None:
    # A protocol with no generate_network (e.g. one composed from SBML/SED-ML) records None,
    # so the materializer falls back to the bare default.
    p = parse_bngl_protocol(
        'begin model\nend model\nsimulate({method=>"ode",t_end=>1,n_steps=>1})\n'
    )
    assert p.network_gen is None


def test_network_gen_is_the_first_generate_network_not_a_later_one() -> None:
    """BNG2.pl builds the network at the first call. A later one does not start it
    again: with ``overwrite=>1`` it continues it (``continue=>1`` is the default),
    and a ``max_agg`` there takes no species out of what the first call made. The
    last call was captured, so a re-emitted block built the network under a cap
    its source never applied to it (issue #1480)."""
    text = (
        "begin model\nend model\n"
        "generate_network({overwrite=>1})\n"
        "generate_network({overwrite=>1,max_agg=>5})\n"
        'simulate({method=>"ode",t_end=>1,n_steps=>1})\n'
    )
    p = parse_bngl_protocol(text)
    assert p.network_gen == "generate_network({overwrite=>1})"


def test_a_network_run_before_generate_network_leaves_network_gen_none() -> None:
    """The first ODE run generates the network with BNG2.pl's defaults, so the
    round trip writes the bare call before it, not the later call's cap."""
    text = (
        "begin model\nbegin parameters\n k 1\nend parameters\nend model\n"
        'setParameter("k",2)\n'
        'simulate({method=>"ode",t_end=>1,n_steps=>1})\n'
        "generate_network({max_iter=>3})\n"
        'simulate({method=>"ode",t_end=>1,n_steps=>1})\n'
    )
    p = parse_bngl_protocol(text)
    assert p.network_gen is None
    block = write_bngl_protocol(p)
    assert "max_iter" not in block
    lines = [line.strip() for line in block.splitlines() if line.strip()]
    first_run = next(i for i, line in enumerate(lines) if line.startswith("simulate"))
    assert lines[first_run - 1] == "generate_network({overwrite=>1})"
    assert parse_bngl_protocol(block).generation_step == p.generation_step


@pytest.mark.parametrize(
    "line, network_gen",
    [
        ('simulate({method=>"nf",t_end=>1,n_steps=>1})', "generate_network({max_stoich=>{R=>5}})"),
        ('simulate({method=>"ode",t_end=>1,n_steps=>1})', None),
    ],
    ids=["nf-only", "an-ode-run"],
)
def test_simulate_protocol_is_searched_through_the_begin_protocol_block(line, network_gen):
    """The ``begin protocol`` block's lines decide, as they do for the load."""
    text = (
        "begin model\nend model\n"
        f"begin protocol\n{line}\nend protocol\n"
        "simulate_protocol()\n"
        "generate_network({max_stoich=>{R=>5}})\n"
        'simulate({method=>"ode",t_end=>1,n_steps=>1})\n'
    )
    assert parse_bngl_protocol(text, strict=False).network_gen == network_gen


def test_simulate_protocol_does_not_run_a_block_below_it() -> None:
    """BNG2.pl has not read a block below the run yet, so the cap after it still
    builds the network."""
    text = (
        "begin model\nend model\n"
        "simulate_protocol()\n"
        'begin protocol\nsimulate({method=>"ode",t_end=>1,n_steps=>1})\nend protocol\n'
        "generate_network({max_stoich=>{R=>5}})\n"
        'simulate({method=>"ode",t_end=>1,n_steps=>1})\n'
    )
    assert parse_bngl_protocol(text, strict=False).network_gen == (
        "generate_network({max_stoich=>{R=>5}})"
    )


@pytest.mark.parametrize("verb", ["parameter_scan", "bifurcate"])
def test_a_poplevel_does_not_make_a_protocol_scan_psa(verb) -> None:
    """A scan with ``method=>"protocol"`` runs the ``begin protocol`` block at each
    point, and ``simulate_protocol`` hands its lines only a prefix (``BNGAction.pm``),
    so a ``poplevel`` reaches no run. Read as PSA, the scan was no longer refused as
    one the protocol cannot carry, and ran as a PSA scan. The one warning is of
    the block the protocol does not carry: nothing is said of the ``poplevel``,
    which reached no run in any BNG2.pl (issue #2536)."""
    text = (
        "begin model\nend model\n"
        'begin protocol\nsimulate({method=>"ode",t_end=>1,n_steps=>1})\nend protocol\n'
        f'{verb}({{method=>"protocol",poplevel=>100,parameter=>"k",par_min=>1,par_max=>2,'
        "n_scan_pts=>2,t_end=>1})\n"
    )
    with pytest.raises(bngsim.ConversionError, match="begin protocol block"):
        parse_bngl_protocol(text)
    with pytest.warns(bngsim.ConversionWarning) as said:
        assert parse_bngl_protocol(text, strict=False).steps[0].method == "protocol"
    assert len(said) == 1 and "poplevel" not in str(said[0].message)


def test_network_gen_reads_past_quit_as_the_loader_does() -> None:
    """``from_bngl`` keeps the actions after ``quit()`` and forwards the call after
    it, so ``network_gen`` names that call too."""
    text = "begin model\nend model\nquit()\ngenerate_network({max_stoich=>{R=>5}})\n"
    assert parse_bngl_protocol(text).network_gen == "generate_network({max_stoich=>{R=>5}})"


@pytest.mark.parametrize(
    "action",
    ["writeMDL()", 'visualize({type=>"reaction_network"})'],
    ids=["writeMDL", "visualize-reaction_network"],
)
def test_an_action_that_generates_the_network_leaves_network_gen_none(action) -> None:
    """``writeMDL`` and a ``reaction_network`` ``visualize`` generate the network
    with BNG2.pl's defaults when there is none, like a run with a network method."""
    text = (
        "begin model\nend model\n"
        f"{action}\n"
        "generate_network({max_iter=>3})\n"
        'simulate({method=>"ode",t_end=>1,n_steps=>1})\n'
    )
    assert parse_bngl_protocol(text, strict=False).network_gen is None


@pytest.mark.parametrize(
    "nf_run",
    [
        'simulate({method=>"nf",t_end=>1,n_steps=>1})',
        "simulate_nf({t_end=>1,n_steps=>1})",
        'simulate({method=>"rm",t_end=>1,n_steps=>1})',
    ],
    ids=["method-nf", "simulate_nf", "method-rm"],
)
def test_a_network_free_run_before_generate_network_keeps_its_cap(nf_run) -> None:
    """A network-free run generates no network, so the call after it is where
    BNG2.pl generates one."""
    text = (
        "begin model\nend model\n"
        f"{nf_run}\n"
        "generate_network({max_stoich=>{R=>5}})\n"
        'simulate({method=>"ode",t_end=>1,n_steps=>1})\n'
    )
    assert parse_bngl_protocol(text).network_gen == "generate_network({max_stoich=>{R=>5}})"


def test_network_gen_survives_json_round_trip() -> None:
    p = parse_bngl_protocol(
        "begin model\nend model\n"
        "generate_network({overwrite=>1,max_iter=>3})\n"
        'simulate({method=>"ode",t_end=>1,n_steps=>1})\n'
    )
    again = ProtocolSpec.from_json(p.to_json())
    assert again.network_gen == p.network_gen == "generate_network({overwrite=>1,max_iter=>3})"
    assert again.to_dict() == p.to_dict()


def test_actions_block_honors_captured_cap() -> None:
    """The SBML→BNGL materializer emits the source model's own capped generate_network
    verbatim instead of the bare ``generate_network({overwrite=>1})`` default (#485)."""
    from bngsim.convert._bngl_writer import _actions_block

    p = parse_bngl_protocol(
        "begin model\nend model\n"
        "generate_network({overwrite=>1,max_stoich=>{EGF=>4,EGFR=>4}})\n"
        'simulate({method=>"ode",t_end=>1,n_steps=>1})\n'
    )
    block = _actions_block(p, mol_names=[], species_comp=[], species=[])
    assert "max_stoich=>{EGF=>4,EGFR=>4}" in block  # the cap survives materialization
    assert block.count("generate_network") == 1  # not duplicated with the default
    assert "simulate" in block

    # With no captured directive the bare default is used, exactly as before.
    p_none = parse_bngl_protocol(
        'begin model\nend model\nsimulate({method=>"ode",t_end=>1,n_steps=>1})\n'
    )
    block_none = _actions_block(p_none, mol_names=[], species_comp=[], species=[])
    assert "generate_network({overwrite=>1})" in block_none and "max_stoich" not in block_none


def test_generate_network_line_ensures_overwrite() -> None:
    # A captured cap that omits overwrite gets overwrite=>1 injected (the network is rebuilt
    # into a fresh path each run) while the cap options are preserved.
    from bngsim.convert._bngl_writer import _generate_network_line

    assert _generate_network_line(None) == "generate_network({overwrite=>1})"
    line = _generate_network_line("generate_network({max_stoich=>{A=>3}})")
    assert "overwrite=>1" in line and "max_stoich=>{A=>3}" in line
    # A bare hashless call falls back to the safe default rather than risk a no-overwrite re-run.
    assert _generate_network_line("generate_network()") == "generate_network({overwrite=>1})"


def test_named_save_reset_labels_round_trip() -> None:
    """BNG saveConcentrations("name") / resetConcentrations("name") preserve
    the label through parse → write → parse (issue #11)."""
    from bngsim.convert._protocol import write_bngl_protocol

    text = (
        "begin actions\n"
        "saveConcentrations()\n"
        'saveConcentrations("start_competition")\n'
        'simulate({method=>"ode",t_end=>1,n_steps=>1})\n'
        'resetConcentrations("start_competition")\n'
        "resetConcentrations()\n"
        "end actions\n"
    )
    p = parse_bngl_protocol(text)
    labels = [(s.kind, s.label) for s in p.steps if isinstance(s, StateChange)]
    assert labels == [
        ("save_concentrations", None),
        ("save_concentrations", "start_competition"),
        ("reset_concentrations", "start_competition"),
        ("reset_concentrations", None),
    ]

    out = write_bngl_protocol(p)
    assert 'saveConcentrations("start_competition")' in out
    assert 'resetConcentrations("start_competition")' in out
    assert "saveConcentrations()" in out
    assert "resetConcentrations()" in out

    # Re-parse recovers identical labels; JSON round-trip carries the label too.
    p2 = parse_bngl_protocol(out)
    assert [(s.kind, s.label) for s in p2.steps if isinstance(s, StateChange)] == labels
    round = [StateChange.from_dict(s.to_dict()) for s in p.steps if isinstance(s, StateChange)]
    assert any(s.label == "start_competition" for s in round)


def test_unknown_action_strict_raises_lossy_warns() -> None:
    text = (
        "begin model\nend model\nfrobnicate({x=>1})\n"
        'simulate({method=>"ode",t_end=>1,n_steps=>1})\n'
    )
    with pytest.raises(bngsim.ConversionError, match="unrecognized BNGL action"):
        parse_bngl_protocol(text, strict=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        p = parse_bngl_protocol(text, strict=False)
    assert any("frobnicate" in str(w.message) for w in caught)
    assert "frobnicate" in p.dropped
    assert len(p.experiments) == 1  # the valid simulate still parsed


# ─── Action disposition: drop / flag-lossy / quit-truncate (GH #226) ─────────


def _hdr(body: str) -> str:
    return "begin model\nend model\n" + body


_SIM1 = 'simulate({method=>"ode",t_end=>1,n_steps=>1})\n'


def test_pure_io_siblings_drop_cleanly_under_strict() -> None:
    """writeBNGL / setOutputDir are tooling siblings of writeNET/writeSBML/
    readFile and must drop cleanly — no hard-error, no warning — even under the
    default strict mode (the consistency bug from GH #226)."""
    text = _hdr('writeBNGL()\nsetOutputDir("out")\nreadFile("m.bngl")\n' + _SIM1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning would fail the test
        p = parse_bngl_protocol(text, strict=True)
    assert set(p.dropped) == {"writeBNGL", "setOutputDir", "readFile"}
    assert p.lossy == ()
    assert len(p.experiments) == 1


@pytest.mark.parametrize(
    "action,verb",
    [
        ('setVolume("comp",2)', "setVolume"),
        ('substanceUnits("Number")', "substanceUnits"),
        ('readModel("other.bngl")', "readModel"),
        ('readNetwork("other.net")', "readNetwork"),
        ('readSBML("other.xml")', "readSBML"),
        ('setOption("NumberPerQuantityUnit",6.0221e23)', "setOption"),
    ],
)
def test_fidelity_affecting_actions_flag_lossy(action: str, verb: str) -> None:
    """Result-changing actions BNGsim does not execute must REFUSE under strict
    (not silently drop) and warn + record on the lossy channel otherwise."""
    text = _hdr(action + "\n" + _SIM1)
    with pytest.raises(bngsim.ConversionError, match="affects results"):
        parse_bngl_protocol(text, strict=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        p = parse_bngl_protocol(text, strict=False)
    assert verb in p.lossy and verb not in p.dropped
    assert any(verb in str(w.message) for w in caught)
    assert len(p.experiments) == 1  # the valid simulate still parsed


def test_setoption_cosmetic_drops_while_result_changing_flags() -> None:
    """setOption is classified by option name: SpeciesLabel is cosmetic (clean
    drop), NumberPerQuantityUnit changes the unit conversion (lossy)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = parse_bngl_protocol(_hdr('setOption("SpeciesLabel","HNauty")\n' + _SIM1), strict=True)
    assert p.dropped == ("setOption",) and p.lossy == ()


def test_quit_truncates_action_stream() -> None:
    """quit() halts BNG2.pl action processing; the parser truncates there so it
    never replays trailing actions — including ones that would otherwise raise."""
    text = _hdr(
        _SIM1
        + "quit()\n"
        + 'simulate({method=>"ode",t_end=>999,n_steps=>1})\n'
        + "frobnicate({x=>1})\n"  # unknown verb AFTER quit must NOT raise
    )
    p = parse_bngl_protocol(text, strict=True)
    assert len(p.experiments) == 1 and p.experiments[0].t_span == (0.0, 1.0)
    assert p.dropped == ("quit",) and p.lossy == ()


def test_lossy_survives_json_round_trip() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", bngsim.ConversionWarning)
        p = parse_bngl_protocol(_hdr('setVolume("c",2)\n' + _SIM1), strict=False)
    again = ProtocolSpec.from_json(p.to_json())
    assert again.lossy == p.lossy == ("setVolume",)
    assert again.to_dict() == p.to_dict()


# ─── ProtocolSpec query helpers ─────────────────────────────────────────────


def test_primary_experiment_prefers_deterministic() -> None:
    text = (
        "begin model\nend model\n"
        'simulate({method=>"ssa",t_end=>5,n_steps=>5})\n'
        'simulate({method=>"ode",t_end=>200,n_steps=>20})\n'
    )
    p = parse_bngl_protocol(text)
    pe = p.primary_experiment()
    assert pe is not None and pe.method == "ode" and pe.t_span == (0.0, 200.0)


def test_empty_protocol() -> None:
    p = parse_bngl_protocol("begin model\nend model\n")
    assert p.is_empty and p.primary_experiment() is None


# ─── Serialization ──────────────────────────────────────────────────────────


def test_json_round_trip() -> None:
    p = parse_bngl_protocol(_MULTISTAGE)
    again = ProtocolSpec.from_json(p.to_json())
    assert again.to_dict() == p.to_dict()
    assert again.experiments[0].scan_parameter == "log_P_ox"


def test_protocolspec_dataclasses_frozen() -> None:
    import dataclasses

    e = Experiment("simulate", "ode", (0.0, 1.0), 2)
    with pytest.raises(dataclasses.FrozenInstanceError):
        e.method = "ssa"  # type: ignore[misc]


# ─── Real corpus smoke (guarded) ────────────────────────────────────────────


def test_real_benchmark_corpus_parses() -> None:
    if not _BNGL.is_dir():
        pytest.skip("benchmark bngl corpus not present")
    files = sorted(_BNGL.rglob("*.bngl"))
    if not files:
        pytest.skip("no benchmark bngl files present")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", bngsim.ConversionWarning)
        for f in files:
            p = parse_bngl_protocol(f, strict=False)
            # every parse must JSON-round-trip
            assert ProtocolSpec.from_json(p.to_json()).to_dict() == p.to_dict(), f


# ─── combine_protocols: multi-experiment / multi-file composition (GH #222) ──


def test_combine_protocols_concatenates_with_reset_boundary() -> None:
    """Two independent specs merge in order, separated by a resetConcentrations
    boundary (they are not continuations of one another)."""
    p1 = ProtocolSpec(steps=(Experiment("simulate", "ode", (0.0, 10.0), 11),), source="a")
    p2 = ProtocolSpec(steps=(Experiment("simulate", "ode", (0.0, 50.0), 51),), source="b")
    merged = combine_protocols([p1, p2])
    assert len(merged.experiments) == 2
    # The parameters as the first spec found them are saved first and put back
    # at the boundary with the concentrations: one spec's setParameter stood
    # through the next (issue #1662).
    assert [getattr(s, "kind", type(s).__name__) for s in merged.steps] == [
        "save_concentrations",
        "save_parameters",
        "simulate",
        "reset_concentrations",
        "reset_parameters",
        "simulate",
    ]
    assert merged.source == "a + b"


def test_combine_protocols_no_reset_when_disabled() -> None:
    p1 = ProtocolSpec(steps=(Experiment("simulate", "ode", (0.0, 10.0), 11),))
    p2 = ProtocolSpec(steps=(Experiment("simulate", "ode", (0.0, 50.0), 51),))
    merged = combine_protocols([p1, p2], reset_between=False)
    assert [type(s).__name__ for s in merged.steps] == ["Experiment", "Experiment"]


def test_combine_protocols_single_spec_returned_verbatim() -> None:
    """A single spec is returned unchanged — no spurious reset is introduced, so
    the common one-file round trip stays exact."""
    only = ProtocolSpec(
        steps=(
            Experiment("simulate", "ode", (0.0, 10.0), 11),
            StateChange(kind="set_parameter", target="k", value=2.0),
            Experiment("simulate", "ode", (0.0, 5.0), 6),
        ),
        source="x",
    )
    assert combine_protocols([only]) is only


def test_combine_protocols_skips_empty_specs() -> None:
    empty = ProtocolSpec(steps=())
    real = ProtocolSpec(steps=(Experiment("simulate", "ode", (0.0, 10.0), 11),))
    assert combine_protocols([empty, real]) is real
    # All-empty → an empty spec (its provenance preserved), never a crash.
    assert combine_protocols([empty, empty]).is_empty


def test_combine_protocols_keeps_the_first_specs_network_gen_even_when_none() -> None:
    """The merged steps run on the network the first spec's source generated. Its
    ``network_gen`` of None, where an action generated the network first (a run with
    a network method, or ``writeMDL``), says BNG2.pl generated it with its defaults,
    so a later spec's cap must not take its place. A spec with no source that
    generated a network still takes the first cap a spec names."""
    head = "begin model\nend model\n"
    run = 'simulate({method=>"ode",t_end=>1,n_steps=>1})\n'
    run_first = parse_bngl_protocol(head + run + "generate_network({max_iter=>3})\n" + run)
    capped = parse_bngl_protocol(head + "generate_network({max_agg=>5})\n" + run)
    assert run_first.network_gen is None and run_first.generation_step is not None
    assert combine_protocols([run_first, capped]).network_gen is None
    sedml = ProtocolSpec(steps=(Experiment("simulate", "ode", (0.0, 1.0), 2),))
    assert sedml.generation_step is None
    assert combine_protocols([sedml, capped]).network_gen == "generate_network({max_agg=>5})"
    # A .bngl of network-free runs generated no network, so its None is no call,
    # and the later spec's cap is the one that makes the merged network finite.
    nf_only = parse_bngl_protocol(head + "simulate_nf({t_end=>1,n_steps=>1})\n")
    assert nf_only.network_gen is None and nf_only.generation_step is not None
    assert combine_protocols([nf_only, capped]).network_gen == "generate_network({max_agg=>5})"
    # An actions block with no model runs on a network loaded on its own, and one
    # that reads a .net first runs on that, with a model block or without: none of
    # them generated one (issue #1687).
    no_model = parse_bngl_protocol(run)
    read_net = parse_bngl_protocol('readFile({file=>"m.net"})\n' + run, strict=False)
    model_read_net = parse_bngl_protocol(head + 'readFile({file=>"m.net"})\n' + run, strict=False)
    for spec in (no_model, read_net, model_read_net):
        assert spec.network_gen is None and spec.generation_step == 0
        assert combine_protocols([spec, capped]).network_gen == "generate_network({max_agg=>5})"
    # Which of these a spec is lives outside its value: equal after JSON, and read
    # back from it, the spec merges as one built by hand, the first named cap winning.
    read_back = ProtocolSpec.from_json(run_first.to_json())
    assert read_back == run_first
    assert combine_protocols([read_back, capped]).network_gen == "generate_network({max_agg=>5})"
    # A first spec's own cap is kept, and a merged spec carries its first spec's
    # verdict, so merging it again keeps its None.
    assert combine_protocols([capped, run_first]).network_gen == "generate_network({max_agg=>5})"
    assert combine_protocols([combine_protocols([run_first, capped]), capped]).network_gen is None
    # The verdict is the first spec's, not one read again from the merged steps, so
    # merging one spec at a time gives what merging them at once does.
    ode_nogen = parse_bngl_protocol(head + run)
    specs = [nf_only, ode_nogen, capped]
    at_once = combine_protocols(specs).network_gen
    one_at_a_time = specs[0]
    for spec in specs[1:]:
        one_at_a_time = combine_protocols([one_at_a_time, spec])
    assert at_once == one_at_a_time.network_gen == "generate_network({max_agg=>5})"
    # writeMDL generates the network with BNG2.pl's defaults where there is none,
    # though the spec's only run is network-free.
    mdl_first = parse_bngl_protocol(head + "writeMDL()\nsimulate_nf({t_end=>1,n_steps=>1})\n")
    assert combine_protocols([mdl_first, capped]).network_gen is None


def test_combine_protocols_concatenates_dropped_and_lossy() -> None:
    """Provenance — both the dropped (pure IO) and lossy (fidelity-affecting)
    channels survive the merge so the combined deliverable reports every loss."""
    p1 = ProtocolSpec(
        steps=(Experiment("simulate", "ode", (0.0, 10.0), 11),),
        dropped=("writeBNGL",),
        lossy=("setVolume",),
    )
    p2 = ProtocolSpec(
        steps=(Experiment("simulate", "ode", (0.0, 50.0), 51),),
        dropped=("writeNET",),
        lossy=("substanceUnits",),
    )
    merged = combine_protocols([p1, p2])
    assert merged.dropped == ("writeBNGL", "writeNET")
    assert merged.lossy == ("setVolume", "substanceUnits")


def test_combine_protocols_no_double_reset() -> None:
    """A spec already ending in resetConcentrations is not given a second one."""
    p1 = ProtocolSpec(
        steps=(
            Experiment("simulate", "ode", (0.0, 10.0), 11),
            StateChange(kind="reset_concentrations"),
        )
    )
    p2 = ProtocolSpec(steps=(Experiment("simulate", "ode", (0.0, 5.0), 6),))
    merged = combine_protocols([p1, p2])
    resets = [
        s for s in merged.steps if isinstance(s, StateChange) and s.kind == "reset_concentrations"
    ]
    assert len(resets) == 1


# ─── Issue #1366: every state action, bifurcate, and where generation is ────


_REPLAYED = """\
begin model
end model
setParameter("k",2)
saveParameters("p")
generate_network({overwrite=>1})
addConcentration("A()","2*k")
saveConcentrations("eq")
simulate_psa({t_end=>1,n_steps=>2,poplevel=>50})
resetConcentrations("eq")
resetParameters("p")
bifurcate({method=>"ode",parameter=>"k",par_min=>1,par_max=>2,n_scan_pts=>3,t_end=>5})
"""


def test_every_state_action_is_a_step() -> None:
    """saveParameters/resetParameters were dropped as build directives (#1478),
    and addConcentration and bifurcate were unrecognized; none was run."""
    p = parse_bngl_protocol(_REPLAYED)
    assert p.dropped == ("generate_network",) and p.lossy == ()
    kinds = [s.kind for s in p.steps]
    assert kinds == [
        "set_parameter",
        "save_parameters",
        "add_concentration",
        "save_concentrations",
        "simulate",
        "reset_concentrations",
        "reset_parameters",
        "bifurcate",
    ]
    assert p.steps[1].label == "p" and p.steps[6].label == "p"
    assert p.steps[2] == StateChange("add_concentration", "A()", value_expr="2*k")
    bif = p.steps[7]
    assert bif.is_scan and bif.is_bifurcation and bif.reset_between is False


def test_the_generation_step_is_where_the_network_is_made() -> None:
    """Steps before it are in the network from_bngl loads (issue #1366)."""
    assert parse_bngl_protocol(_REPLAYED).generation_step == 2
    no_generate = 'begin model\nend model\nsetParameter("k",2)\nsimulate({t_end=>1})\n'
    assert parse_bngl_protocol(no_generate).generation_step == 1


def test_a_poplevel_does_not_make_a_run_psa() -> None:
    """BNG2.pl's simulate ran PSA whenever a poplevel was given through 2.9.3, and
    since 2.9.4 runs the method as written (issue #2536; BNG2.pl 2.9.7 prints
    ``ACTION: simulate( method=>"ssa" )`` for this action, and 2.9.3 ``"psa"``).
    Only ``simulate_psa`` and ``method=>"psa"`` are PSA."""
    with pytest.warns(bngsim.ConversionWarning, match="the poplevel is ignored"):
        p = parse_bngl_protocol(
            'begin model\nend model\nsimulate({method=>"ssa",t_end=>1,poplevel=>100})\n'
        )
    assert p.steps[0].method == "ssa" and p.steps[0].extra["poplevel"] == 100
    assert parse_bngl_protocol(_REPLAYED).steps[4].method == "psa"


def test_a_poplevel_leaves_a_method_nf_run_and_simulate_nf_network_free() -> None:
    """``BNGAction.pm``'s simulate set the method to psa for a poplevel before it
    looked at the one given, through 2.9.3; since 2.9.4 ``method=>"nf"`` goes to
    ``simulate_nf`` with or without one (issue #2536). ``simulate_nf`` is its own
    action and never read a poplevel, so nothing is said of one there."""
    head = "begin model\nend model\n"
    with pytest.warns(bngsim.ConversionWarning, match="the poplevel is ignored"):
        nf_method = parse_bngl_protocol(
            head + 'simulate({method=>"nf",t_end=>1,n_steps=>1,poplevel=>100})\n', strict=False
        )
    assert nf_method.steps[0].method == "nf"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        nf_action = parse_bngl_protocol(
            head + "simulate_nf({t_end=>1,n_steps=>1,poplevel=>100})\n", strict=False
        )
    assert nf_action.steps[0].method == "nf"


def test_the_new_steps_round_trip_through_bngl_and_json() -> None:
    p = parse_bngl_protocol(_REPLAYED)
    again = parse_bngl_protocol(write_bngl_protocol(p))
    assert again.steps == p.steps
    assert ProtocolSpec.from_json(p.to_json()) == p


def test_uneven_scan_values_round_trip_through_sedml_without_the_annotation() -> None:
    """A vectorRange carries par_scan_vals exactly, for a reader of the standard
    elements alone."""
    import re

    from bngsim.convert import read_sedml_protocol, write_sedml_protocol

    p = parse_bngl_protocol(
        'begin model\nend model\nparameter_scan({parameter=>"k",par_scan_vals=>[1,2,7],'
        'method=>"ode",t_end=>1,n_steps=>2})\n'
    )
    x = write_sedml_protocol(p)
    assert "vectorRange" in x and "uniformRange" not in x
    bare = re.sub(r"<annotation>.*?</annotation>", "", x, flags=re.DOTALL)
    (exp,) = read_sedml_protocol(bare).experiments
    assert exp.scan_values == (1.0, 2.0, 7.0)


def test_combine_protocols_keeps_the_first_specs_generation_split(tmp_path):
    """The parameters are saved at the first spec's generation point, after its
    pre-generation actions, so ``generation_step`` still says where the replay
    starts: saved before them, the split moved by one and an addConcentration
    the network already held was replayed on it (A started at 200 for 150)."""
    import bngsim

    first = parse_bngl_protocol(
        'begin model\nend model\naddConcentration("A()",50)\ngenerate_network()\n'
        'simulate({method=>"ode",t_end=>1,n_steps=>1})\n'
    )
    second = parse_bngl_protocol(
        "begin model\nend model\ngenerate_network()\n"
        'simulate({method=>"ode",t_end=>1,n_steps=>1})\n'
    )
    assert first.generation_step == 1
    merged = combine_protocols([first, second])
    assert merged.generation_step == 1
    assert [getattr(s, "kind", None) for s in merged.steps] == [
        "add_concentration",
        "save_concentrations",
        "save_parameters",
        "simulate",
        "reset_concentrations",
        "reset_parameters",
        "simulate",
    ]
    net = tmp_path / "m.net"
    net.write_text(
        "begin parameters\n 1 k 0.5\nend parameters\nbegin species\n 1 A() 150\nend species\n"
        "begin reactions\n 1 1 0 k\nend reactions\n"
    )
    runs = bngsim.run_protocol(bngsim.Model.from_net(str(net)), merged)
    assert [float(r.result.species[0, 0]) for r in runs] == [150.0, 150.0]
