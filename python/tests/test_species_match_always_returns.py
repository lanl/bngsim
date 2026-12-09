"""Finding a species written another way always returns (issue #1990).

``Model.set_concentration``, ``get_concentration`` and the BNGL action replay
find a species written another way by matching graphs (issue #1833). On a
complex whose molecules, sites and bonds all look alike and close in rings (a
lattice with wrapped edges, a cube) refining the colours splits nothing, and
the search that followed had no bound: another spelling of a 5-cube of
``M(s,s,s,s,s)`` got no answer in 60 s, and a 4x4 lattice bonded otherwise
took 11 to 15 s to be refused.

The matching now gives one node a colour of its own, tries each place it could
go, and refines again; and one lookup is given a fixed amount of work, past
which it is refused by name.

The complexes that had no answer are matched in a child process under a time
limit, so that a matching with no bound fails these tests where it would
otherwise stop the run. Oracles, none of which reads the matching: two
spellings of one complex are one by construction (molecules reordered, bonds
renumbered, sites shuffled); two complexes are told apart by their counts of
closed walks, or by which of them has a ring of odd length; and on small
complexes, every numbering of the molecules is tried.
"""

from __future__ import annotations

import itertools
import json
import random
import re
import subprocess
import sys
import textwrap
from collections import Counter
from pathlib import Path

import bngsim
import pytest
from bngsim import ModelError, _species_graph
from bngsim._bngl_loader import _species_name
from bngsim._species_graph import SpeciesIndex, SpeciesSearchLimit, parse, same_species

# --- Complexes of one molecule type ------------------------------------------

Edges = list[tuple[int, int]]


def _spelled(edges: Edges, n: int, rng: random.Random | None = None) -> str:
    """``M(s,...)`` molecules 0..n-1 bonded along *edges*; with *rng*, the
    molecules in another order, the bonds renumbered and each molecule's
    sites shuffled."""
    labels = list(range(1, len(edges) + 1))
    order = list(range(n))
    if rng:
        rng.shuffle(labels)
        rng.shuffle(order)
    ends: dict[int, list[int]] = {m: [] for m in range(n)}
    for label, (u, v) in zip(labels, edges, strict=True):
        ends[u].append(label)
        ends[v].append(label)
    if rng:
        for e in ends.values():
            rng.shuffle(e)
    return ".".join("M(" + ",".join(f"s!{b}" for b in ends[m]) + ")" for m in order)


def _lattice(rows: int, shift: int = 0) -> Edges:
    """A *rows* x *rows* lattice with wrapped edges; with *shift*, the last
    row joined to the first that many columns along."""
    edges = []
    for i in range(rows):
        for j in range(rows):
            edges.append((i * rows + j, i * rows + (j + 1) % rows))
            down = (i + 1) * rows + j if i < rows - 1 else (j + shift) % rows
            edges.append((i * rows + j, down))
    return edges


def _cube(d: int) -> Edges:
    return [(v, v ^ (1 << k)) for v in range(1 << d) for k in range(d) if v < v ^ (1 << k)]


def _three_bonds_each(n: int, seed: int) -> Edges:
    """*n* molecules, each bonded to three others, at random."""
    rng = random.Random(seed)
    while True:
        stubs = [v for v in range(n) for _ in range(3)]
        rng.shuffle(stubs)
        edges = [(stubs[i], stubs[i + 1]) for i in range(0, len(stubs), 2)]
        if all(u != v for u, v in edges) and len({frozenset(e) for e in edges}) == len(edges):
            return edges


def _ladder(n: int, twisted: bool) -> Edges:
    """Two rails of *n* molecules joined rung by rung and closed in a ring;
    *twisted*, each rail's end joins the other rail's start (a Moebius band)."""
    edges = [(i, n + i) for i in range(n)]
    edges += [(i, i + 1) for i in range(n - 1)] + [(n + i, n + i + 1) for i in range(n - 1)]
    edges += [(n - 1, n), (2 * n - 1, 0)] if twisted else [(n - 1, 0), (2 * n - 1, n)]
    return edges


def _closed_walks(edges: Edges, n: int, longest: int) -> list[int]:
    """How many walks of each length up to *longest* end where they start: a
    count no renumbering changes, so two complexes that differ in it are two."""
    step = [[0] * n for _ in range(n)]
    for u, v in edges:
        step[u][v] += 1
        step[v][u] += 1
    walks = [[int(i == j) for j in range(n)] for i in range(n)]
    counts = []
    for _ in range(longest):
        walks = [
            [sum(row[k] * step[k][j] for k in range(n) if row[k]) for j in range(n)]
            for row in walks
        ]
        counts.append(sum(walks[i][i] for i in range(n)))
    return counts


def _has_odd_ring(edges: Edges, n: int) -> bool:
    joined: dict[int, list[int]] = {m: [] for m in range(n)}
    for u, v in edges:
        joined[u].append(v)
        joined[v].append(u)
    side = {0: 0}
    queue = [0]
    for u in queue:  # grows as it is read
        for v in joined[u]:
            if v not in side:
                side[v] = 1 - side[u]
                queue.append(v)
            elif side[v] == side[u]:
                return True
    return False


def _cases() -> dict[str, tuple[str, str, bool]]:
    """Each case: the network's name, the name asked for, and whether the two
    are one species."""
    rng = random.Random(1990)
    cases: dict[str, tuple[str, str, bool]] = {}
    for rows in (3, 4, 6, 8):
        n = rows * rows
        own, other = _lattice(rows), _lattice(rows, shift=1)
        # The shifted lattice has fewer short rings through its wrapped edge.
        assert _closed_walks(own, n, rows + 1) != _closed_walks(other, n, rows + 1)
        cases[f"lattice {rows}x{rows}, another spelling"] = (
            _spelled(own, n),
            _spelled(own, n, rng),
            True,
        )
        cases[f"lattice {rows}x{rows}, bonded otherwise"] = (
            _spelled(own, n),
            _spelled(other, n, rng),
            False,
        )
    for d in (4, 5, 6):
        n = 1 << d
        cases[f"{d}-cube, another spelling"] = (
            _spelled(_cube(d), n),
            _spelled(_cube(d), n, rng),
            True,
        )
    # A 5-cube with two of its bonds exchanged: 0-1 and 6-7 become 0-7 and 6-1.
    cube = _cube(5)
    switched = [e for e in cube if e not in ((0, 1), (6, 7))] + [(0, 7), (1, 6)]
    assert len(switched) == len(cube) and _closed_walks(cube, 32, 4) != _closed_walks(
        switched, 32, 4
    )
    cases["5-cube, two bonds exchanged"] = (_spelled(cube, 32), _spelled(switched, 32, rng), False)
    one, two = _three_bonds_each(100, 7), _three_bonds_each(100, 8)
    assert _closed_walks(one, 100, 8) != _closed_walks(two, 100, 8)
    cases["100 molecules of three bonds, another spelling"] = (
        _spelled(one, 100),
        _spelled(one, 100, rng),
        True,
    )
    cases["100 molecules of three bonds, another complex"] = (
        _spelled(one, 100),
        _spelled(two, 100, rng),
        False,
    )
    # A ladder of 100 rungs closed in a ring has rings of even length only;
    # closed with a twist, it has one of 101.
    flat, twisted = _ladder(100, False), _ladder(100, True)
    assert not _has_odd_ring(flat, 200) and _has_odd_ring(twisted, 200)
    cases["ladder of 100 rungs, another spelling"] = (
        _spelled(flat, 200),
        _spelled(flat, 200, rng),
        True,
    )
    cases["ladder of 100 rungs, twisted"] = (
        _spelled(flat, 200),
        _spelled(twisted, 200, rng),
        False,
    )
    ring = [(i, (i + 1) % 1000) for i in range(1000)]
    rings = [(i, (i + 1) % 500) for i in range(500)] + [
        (500 + i, 500 + (i + 1) % 500) for i in range(500)
    ]
    cases["ring of 1000 and two rings of 500"] = (
        _spelled(ring, 1000),
        _spelled(rings, 1000, rng),
        False,
    )
    return cases


CASES = _cases()

#: Seconds the child process is given for all of CASES. They take about two
#: seconds together; before the fix the first lattice bonded otherwise that
#: is larger than 4x4 took more than this alone.
TIME_LIMIT = 240

_CHILD = textwrap.dedent(
    """
    import json, sys, time
    from bngsim._species_graph import SpeciesIndex, parse, same_species

    out = {}
    for name, (own, asked, _) in json.load(sys.stdin).items():
        a, b = parse(own), parse(asked)
        start = time.perf_counter()
        both = [same_species(a, b), same_species(b, a)]
        found = SpeciesIndex([own]).find(asked)
        out[name] = {"same": both, "found": found, "seconds": time.perf_counter() - start}
    json.dump(out, sys.stdout)
    """
)


@pytest.fixture(scope="module")
def answers() -> dict[str, dict]:
    try:
        run = subprocess.run(
            [sys.executable, "-c", _CHILD],
            input=json.dumps(CASES),
            capture_output=True,
            text=True,
            timeout=TIME_LIMIT,
            check=False,
        )
    except subprocess.TimeoutExpired:
        pytest.fail(f"the matching of {len(CASES)} complexes gave no answer in {TIME_LIMIT} s")
    assert run.returncode == 0, run.stderr[-2000:]
    return json.loads(run.stdout)


@pytest.mark.parametrize("case", sorted(CASES))
def test_a_complex_of_like_parts_closed_in_rings_is_matched(answers, case):
    own, _asked, same = CASES[case]
    answer = answers[case]
    assert answer["same"] == [same, same]
    assert answer["found"] == (own if same else None)


def test_the_cases_are_alike_in_every_count():
    # Every pair shares its key (each label and degree, counted), so the
    # answers above come from the bonding alone.
    for case, (own, asked, _) in CASES.items():
        a, b = parse(own), parse(asked)
        assert a is not None and b is not None and a.key == b.key, case


# --- Through the model, as the issue reports it -------------------------------


def _net(tmp_path: Path, species: str) -> bngsim.Model:
    path = tmp_path / "m.net"
    path.write_text(
        "begin parameters\n    1 k 0.1\nend parameters\n"
        f"begin species\n    1 {species} 1\nend species\n"
        "begin reactions\n    1 1 0 k\nend reactions\n",
        encoding="utf-8",
    )
    return bngsim.Model.from_net(str(path))


def test_set_concentration_finds_a_small_cube_written_another_way(tmp_path):
    own = _spelled(_cube(3), 8)
    model = _net(tmp_path, own)
    other = _spelled(_cube(3), 8, random.Random(3))
    assert other != own
    model.set_concentration(other, 2.5)
    assert model.get_concentration(own) == 2.5 == model.get_concentration(other)


@pytest.fixture
def little_work(monkeypatch):
    """A lookup's work cut to what a 5-cube written another way exceeds."""
    monkeypatch.setattr(_species_graph, "SEARCH_LIMIT", 20_000)


def test_a_lookup_out_of_work_is_refused_by_name_and_the_own_name_still_works(
    tmp_path, little_work
):
    own = _spelled(_cube(5), 32)
    other = _spelled(_cube(5), 32, random.Random(1))
    model = _net(tmp_path, own)
    for call in (
        lambda: model.set_concentration(other, 2.0),
        lambda: model.get_concentration(other),
    ):
        with pytest.raises(ModelError) as raised:
            call()
        e = raised.value
        assert e.code == "species.search_limit"
        assert e.details == {"name": other, "limit": 20_000}
        assert "20,000 steps" in str(e) and "Model.species_names" in str(e)
        assert "not found" not in str(e)  # it may be a species: nothing says it is none
    # Nothing was set, and the model's own name is found without a search.
    assert model.get_concentration(own) == 1.0
    model.set_concentration(own, 3.0)
    assert model.get_concentration(own) == 3.0
    # The replay's lookup says the same, where "no such species" would be a
    # claim nothing supports.
    with pytest.raises(ModelError) as raised:
        _species_name(model, other)
    assert raised.value.code == "species.search_limit"


def test_a_lookup_out_of_work_is_not_remembered(tmp_path, monkeypatch):
    own = _spelled(_cube(5), 32)
    other = _spelled(_cube(5), 32, random.Random(1))
    model = _net(tmp_path, own)
    monkeypatch.setattr(_species_graph, "SEARCH_LIMIT", 20_000)
    with pytest.raises(ModelError):
        model.get_concentration(other)
    # With the work it needs, the same name on the same model is found.
    monkeypatch.undo()
    assert model.get_concentration(other) == 1.0


def test_the_replay_names_a_lookup_out_of_work_and_the_load_counts_its_action(
    tmp_path, little_work
):
    from bngsim._bngl_loader import dropped_state_changes
    from bngsim._exceptions import ConversionError
    from bngsim._protocol_run import _Runner
    from bngsim.convert._protocol import StateChange

    own = _spelled(_cube(5), 32)
    other = _spelled(_cube(5), 32, random.Random(1))
    model = _net(tmp_path, own)
    # At the load, an action whose species was not looked for to the end
    # counts as a change, as any action that cannot be read does.
    text = (
        "begin model\nend model\ngenerate_network({overwrite=>1})\n"
        f'setConcentration("{other}", 1)\nsimulate({{method=>"ode",t_end=>1,n_steps=>1}})\n'
    )
    assert dropped_state_changes(model, text) == [f"setConcentration('{other}', '1')"]
    # At the replay, the error is the lookup's, not "the network has no species".
    runner = object.__new__(_Runner)
    runner.model, runner.index = model, {own: 0}
    with pytest.raises(ConversionError) as raised:
        runner._species(StateChange("set_concentration", target=other, value=1.0))
    assert "20,000 steps" in str(raised.value) and "has no species" not in str(raised.value)
    assert runner._species(StateChange("set_concentration", target=own, value=1.0)) == 0


def test_a_refused_name_is_refused_at_once_when_asked_again(monkeypatch):
    own = _spelled(_cube(5), 32)
    other = _spelled(_cube(5), 32, random.Random(1))
    monkeypatch.setattr(_species_graph, "SEARCH_LIMIT", 20_000)
    index = SpeciesIndex([own])
    with pytest.raises(SpeciesSearchLimit):
        index.find(other)
    # The second refusal reads no graph: the matching is not entered.
    monkeypatch.setattr(_species_graph, "_by_colours", None)
    monkeypatch.setattr(_species_graph, "_plainly", None)
    with pytest.raises(SpeciesSearchLimit) as raised:
        index.find(other)
    assert raised.value.limit == 20_000


def test_a_name_already_matched_is_found_though_a_look_alike_runs_out_of_work(monkeypatch):
    # A network with a ring of twelve and, of the same parts, a 6x6 lattice's
    # worth of look-alikes is not needed: two names of one key, the asked
    # species and a lattice bonded otherwise. The plain search matches the
    # first; the second needs more than the work given, and takes nothing
    # from the answer.
    rng = random.Random(36)
    own = _spelled(_lattice(6), 36)
    look_alike = _spelled(_lattice(6, shift=1), 36, rng)
    asked = own.replace("!", "!9")  # the same species under other bond labels
    assert asked != own and _species_graph._plainly(parse(asked), parse(own)) is True
    assert _species_graph._plainly(parse(asked), parse(look_alike)) is None
    monkeypatch.setattr(_species_graph, "SEARCH_LIMIT", 500)
    with pytest.raises(SpeciesSearchLimit):
        SpeciesIndex([look_alike]).find(asked)
    for names in ([own, look_alike], [look_alike, own]):
        assert SpeciesIndex(names).find(asked) == own


def _pieces_of(*parts: tuple[Edges, int]) -> tuple[Edges, int]:
    edges: Edges = []
    n = 0
    for part, size in parts:
        edges += [(u + n, v + n) for u, v in part]
        n += size
    return edges, n


def test_unbonded_pieces_are_matched_one_against_one():
    # Four 4x4 lattices, unbonded, against four of which the last is bonded
    # otherwise, and against themselves in another spelling. A choice made
    # in one piece tells nothing of the others; matched whole, the work
    # multiplies over the pieces and passes the limit, and piece by piece it
    # adds: 106,077 steps for the first answer here.
    rng = random.Random(4)
    whole, n = _pieces_of(*[(_lattice(4), 16)] * 4)
    odd, _ = _pieces_of(*[(_lattice(4), 16)] * 3, (_lattice(4, shift=1), 16))
    a = parse(_spelled(whole, n))
    assert a is not None
    work = _species_graph._Work()
    assert not same_species(a, parse(_spelled(odd, n, rng)), work)
    assert work.limit - work.left < 200_000
    assert same_species(a, parse(_spelled(whole, n, rng)))
    # Pieces of other sizes are told apart by their sizes: a ring of twelve
    # and two rings of six.
    ring = [(i, (i + 1) % 12) for i in range(12)]
    rings, _ = _pieces_of(*[([(i, (i + 1) % 6) for i in range(6)], 6)] * 2)
    one, two = parse(_spelled(ring, 12)), parse(_spelled(rings, 12, rng))
    assert one.key == two.key and _species_graph._by_colours(one, two, work) is False


def test_the_work_is_one_lookups_however_many_names_look_alike(monkeypatch):
    # A network with eight names for 6x6 lattices bonded otherwise than the
    # name asked for (which no network BNG2.pl writes has): one comparison
    # fits in the work given, and the eight together do not.
    rng = random.Random(6)
    asked = _spelled(_lattice(6), 36)
    names = [_spelled(_lattice(6, shift=1), 36, rng) for _ in range(8)]
    one = _species_graph._Work()
    assert not same_species(parse(asked), parse(names[0]), one)
    used = one.limit - one.left
    assert used > 1000
    monkeypatch.setattr(_species_graph, "SEARCH_LIMIT", 4 * used)
    assert SpeciesIndex(names[:1]).find(asked) is None
    with pytest.raises(SpeciesSearchLimit):
        SpeciesIndex(names).find(asked)


def test_a_wrong_place_is_told_by_the_colours_not_by_going_on(monkeypatch):
    # An 8x8 lattice against one bonded otherwise: every place tried for the
    # first molecule is wrong, and refinement says so by a colour that holds
    # more nodes of one complex than of the other. Without that, each place
    # is followed further, at more than twice the work: 151,233 steps with
    # it and 347,969 without (steps, which no machine's load changes).
    rng = random.Random(8)
    a = parse(_spelled(_lattice(8), 64))
    b = parse(_spelled(_lattice(8, shift=1), 64, rng))
    work = _species_graph._Work()
    assert not same_species(a, b, work)
    assert work.limit - work.left < 250_000


def _sixteen(joined) -> Edges:
    return [
        (u, v) for u in range(16) for v in range(u + 1, 16) if joined(divmod(u, 4), divmod(v, 4))
    ]


def _four_all_bonded(edges: Edges) -> int:
    bonded = {frozenset(e) for e in edges}
    return sum(
        all(frozenset(pair) in bonded for pair in itertools.combinations(four, 2))
        for four in itertools.combinations(range(16), 4)
    )


def test_two_complexes_no_refinement_tells_apart_are_told_apart():
    # Sixteen molecules of six sites, each bonded to six others, any two
    # bonded molecules sharing two neighbours and any two others two as well,
    # in both complexes: the rook's graph (a 4x4 board, bonded along rows and
    # columns) and Shrikhande's. Their closed walks agree at every length.
    # Oracle: the board has eight sets of four molecules all bonded to each
    # other, its rows and columns, and Shrikhande's graph has none.
    rook = _sixteen(lambda p, q: p[0] == q[0] or p[1] == q[1])
    steps = {(0, 1), (0, 3), (1, 0), (3, 0), (1, 1), (3, 3)}
    shrikhande = _sixteen(lambda p, q: ((p[0] - q[0]) % 4, (p[1] - q[1]) % 4) in steps)
    assert len(rook) == len(shrikhande) == 48
    assert _closed_walks(rook, 16, 8) == _closed_walks(shrikhande, 16, 8)
    assert (_four_all_bonded(rook), _four_all_bonded(shrikhande)) == (8, 0)
    rng = random.Random(16)
    for edges, other in ((rook, shrikhande), (shrikhande, rook)):
        a = parse(_spelled(edges, 16))
        assert same_species(a, parse(_spelled(edges, 16, rng)))
        assert not same_species(a, parse(_spelled(other, 16, rng)))
        assert SpeciesIndex([_spelled(edges, 16)]).find(_spelled(other, 16, rng)) is None


# --- Against every numbering, with the search given nothing -------------------


def _same_by_every_numbering(a: Edges, b: Edges, n: int) -> bool:
    """Whether some numbering of *b*'s molecules makes its bonds *a*'s; every
    site of a molecule is like its others, so nothing else tells two apart."""
    want = Counter(frozenset(e) if e[0] != e[1] else e for e in a)
    for number in itertools.permutations(range(n)):
        got = Counter(
            frozenset((number[u], number[v])) if u != v else (number[u], number[u]) for u, v in b
        )
        if got == want:
            return True
    return False


def _bonded_at_random(n: int, degree: int, rng: random.Random) -> Edges:
    """*n* molecules of *degree* sites, every site bonded: now and then two
    bonds between the same two molecules, or a bond inside one."""
    stubs = [v for v in range(n) for _ in range(degree)]
    rng.shuffle(stubs)
    return [(stubs[i], stubs[i + 1]) for i in range(0, len(stubs), 2)]


def _bonds(text: str) -> Edges:
    """The molecules each bond of *text* joins, read from the text alone."""
    ends: dict[str, list[int]] = {}
    for at, molecule in enumerate(text.split(".")):
        for label in re.findall(r"!(\d+)", molecule):
            ends.setdefault(label, []).append(at)
    return [(u, v) for u, v in ends.values()]


def test_a_place_the_search_rules_out_is_followed_by_the_next():
    # Eight molecules of four sites, with a bond inside two of them and two
    # bonds between one pair. For the first molecule given its own colour,
    # one of the places it could go passes refinement and is ruled out only
    # by the search; the place after it is the right one. Oracle: every
    # numbering of the eight molecules.
    own = (
        "M(s!3,s!8,s!9,s!14).M(s!5,s!11,s!15,s!16).M(s!7,s!10,s!11,s!12).M(s!2,s!8,s!12,s!13)"
        ".M(s!6,s!7,s!15,s!16).M(s!1,s!1,s!6,s!14).M(s!3,s!4,s!4,s!5).M(s!2,s!9,s!10,s!13)"
    )
    other = (
        "M(s!6,s!4,s!1,s!9).M(s!1,s!16,s!2,s!2).M(s!9,s!6,s!5,s!14).M(s!5,s!8,s!3,s!8)"
        ".M(s!15,s!12,s!11,s!7).M(s!4,s!13,s!12,s!14).M(s!15,s!3,s!10,s!16).M(s!13,s!11,s!10,s!7)"
    )
    assert _same_by_every_numbering(_bonds(own), _bonds(other), 8)
    a, b = parse(own), parse(other)
    assert same_species(a, b) and same_species(b, a)
    assert SpeciesIndex([own]).find(other) == own


@pytest.mark.parametrize("places", [(0, 0), (32, 256)], ids=["no search", "the search"])
def test_the_matching_agrees_with_every_numbering_of_the_molecules(monkeypatch, places):
    # With no places to try, the search answers only once every node has a
    # colour of its own: each answer then comes from giving nodes their own
    # colours and refining, which the larger cases above reach and these
    # small ones otherwise would not.
    monkeypatch.setattr(_species_graph, "_PLACES_A_NODE", places[0])
    monkeypatch.setattr(_species_graph, "_PLACES_MORE", places[1])
    rng = random.Random(1990)
    same = different = 0
    for _ in range(300):
        n, degree = rng.choice(((6, 3), (6, 4), (7, 4), (4, 3)))
        a = _bonded_at_random(n, degree, rng)
        b = a if rng.random() < 0.4 else _bonded_at_random(n, degree, rng)
        text_a, text_b = _spelled(a, n), _spelled(b, n, rng)
        graph_a, graph_b = parse(text_a), parse(text_b)
        assert graph_a is not None and graph_b is not None, (text_a, text_b)
        expected = _same_by_every_numbering(a, b, n)
        assert same_species(graph_a, graph_b) == expected, (text_a, text_b)
        assert same_species(graph_b, graph_a) == expected, (text_a, text_b)
        same += expected
        different += not expected
    assert same > 60 and different > 60
