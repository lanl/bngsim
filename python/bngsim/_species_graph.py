"""A BNGL species as a graph, to find the species of a network that a name spells.

BNG2.pl's ``setConcentration("A(y,x)", 50)`` reads its first argument as one
complete species and sets the species of the network that is the same graph,
however the name writes it: the components of a molecule in another order, the
molecules of a complex in another order, other bond labels, the bond of a
symmetric dimer on the other of two equal sites, a compartment as ``@c:A()``,
``@c::A()`` or ``A()@c``. A network names each species one way, so a name
written another way was "not found".

A species is read here as its molecules, each with a compartment and its
components, and the bonds between components. Two names spell one species when
some pairing of the two names' molecules, components and bonds keeps every
name, state, compartment and bond. That pairing is searched for, not computed
from a canonical order: species are small, and a search is easy to see right.
The search is given a fixed amount of work (:data:`SEARCH_LIMIT`), so that a
lookup always returns: a complex it cannot tell within that is refused by
name, and the network's own name for a species is found without a search.

What is no complete species matches nothing, as BNG2.pl refuses it: a bond
wildcard (``!+``, ``!?``), a state wildcard (``~?``), a bond label written once
or three times. A component or a state left out makes another graph, which no
species of the network is. A compartment written before the name is the
species' own: one that the molecules' compartments contradict (``@c:A()@d``)
finds nothing, as BNG2.pl aborts on it.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

_NAME = r"[A-Za-z_]\w*"
_FIXED = re.compile(r"\s*\$")
_PREFIX = re.compile(rf"\s*@({_NAME})::?")
# A molecule: its name, what its parentheses hold, its own compartment.
_MOLECULE = re.compile(rf"\s*({_NAME})\s*(?:\(([^()]*)\))?\s*(?:@({_NAME})\s*)?")
# A component: its name, then states and bonds. BNGL writes a state and a bond
# label as words or numbers (``~P``, ``~0``, ``!1``); a wildcard is neither.
_COMPONENT = re.compile(rf"\s*({_NAME})\s*((?:[~!]\s*\w+\s*)*)")
_MARK = re.compile(r"([~!])\s*(\w+)")
_DOT = re.compile(r"\s*\.")
# The molecules' names, straight from the text: each follows the start of the
# name, a ``.``, the ``:`` of a compartment or a ``$``. A component follows a
# ``(`` or a ``,``, and a compartment an ``@``.
_MOLECULE_NAMES = re.compile(rf"(?:^|[.:$])\s*({_NAME})")

# What must be equal for two nodes to be paired: for a molecule its name and
# compartment, for a component its name and state ("" where there is none);
# every bond has the one label.
_Label = tuple[str, str, str]
_BOND: _Label = ("bond", "", "")
_Key = tuple[tuple[_Label, int], ...]
_Rough = tuple[tuple[str, ...], int, int]


@dataclass(frozen=True)
class SpeciesGraph:
    """A species: a node for each molecule, each component and each bond. A
    molecule is joined to its components, and a bond to the two components it
    joins (so two bonds between the same two sites are two nodes)."""

    labels: tuple[_Label, ...]
    edges: tuple[frozenset[int], ...]  # edges[i]: the nodes joined to node i
    key: _Key  # each node's label and degree, sorted: equal for one species
    prefix: str  # the compartment written before the species, "" for none


def parse(text: str) -> SpeciesGraph | None:
    """*text* as a species graph, or ``None`` if it is not one complete species."""
    pos = 0
    prefix = ""
    m = _FIXED.match(text, pos)  # a fixed species' $, before or after the compartment
    if m:
        pos = m.end()
    m = _PREFIX.match(text, pos)
    if m:
        prefix, pos = m.group(1), m.end()
        m = _FIXED.match(text, pos)
        if m:
            pos = m.end()

    labels: list[_Label] = []
    joined: list[set[int]] = []
    bonds: dict[str, list[int]] = {}
    while True:
        m = _MOLECULE.match(text, pos)
        if not m:
            return None
        name, inside, own = m.groups()
        pos = m.end()
        molecule = len(labels)
        labels.append(("molecule", name, own or prefix))
        joined.append(set())
        for part in inside.split(",") if inside else ():
            if not part.strip():
                continue  # A() and, as BNG2.pl and the replay always took it, A(x,,y)
            c = _COMPONENT.fullmatch(part)
            if not c:
                return None  # a wildcard, or anything else that is no component
            state = ""
            component = len(labels)
            for mark, word in _MARK.findall(c.group(2)) if c.group(2) else ():
                if mark == "!":
                    bonds.setdefault(word, []).append(component)
                elif state:
                    return None  # two states
                else:
                    state = word
            labels.append(("component", c.group(1), state))
            joined.append({molecule})
            joined[molecule].add(component)
        m = _DOT.match(text, pos)
        if not m:
            break
        pos = m.end()
    if text[pos:].strip():
        return None
    for ends in bonds.values():
        if len(ends) != 2 or ends[0] == ends[1]:
            return None  # a dangling bond, a third end, or a site bonded to itself
        bond = len(labels)
        labels.append(_BOND)
        joined.append(set(ends))
        for end in ends:
            joined[end].add(bond)
    edges = tuple(frozenset(s) for s in joined)
    key = tuple(sorted((label, len(edges[i])) for i, label in enumerate(labels)))
    return SpeciesGraph(tuple(labels), edges, key, prefix)


class SpeciesSearchLimit(Exception):
    """Two graphs took more work than one lookup is given without telling
    whether they are one species; ``limit`` is the work it was given."""

    def __init__(self, limit: int) -> None:
        super().__init__(limit)
        self.limit = limit


#: The work one lookup is given: places a node was tried at, and colours
#: worked out again. A species of a rule-based network takes a few hundred;
#: this many take a few seconds.
SEARCH_LIMIT = 10_000_000

#: The places a search may try before the colours are refined: this many for
#: each node, and this many more.
_PLACES_A_NODE, _PLACES_MORE = 32, 256


class _Work:
    """What is left of a lookup's work."""

    __slots__ = ("left", "limit")

    def __init__(self) -> None:
        self.left = self.limit = SEARCH_LIMIT

    def spend(self, amount: int) -> None:
        self.left -= amount
        if self.left < 0:
            raise SpeciesSearchLimit(self.limit)


class _Colours:
    """A colour for each node of two graphs, the second graph's nodes after
    the first's, in one palette: two nodes that some pairing of the graphs
    matches have one colour, so a node may only go where its colour is, and a
    colour holds as many nodes of one graph as of the other."""

    __slots__ = ("edges", "n", "of", "size", "stale")

    def __init__(self, a: SpeciesGraph, b: SpeciesGraph) -> None:
        n = self.n = len(a.labels)
        self.edges: tuple[tuple[int, ...], ...] = tuple(tuple(e) for e in a.edges) + tuple(
            tuple(k + n for k in e) for e in b.edges
        )
        palette = {label: c for c, label in enumerate(sorted(set(a.labels)))}
        self.of = [palette[x] for x in a.labels + b.labels]
        self.size = Counter(self.of)
        # The nodes whose colour may not yet tell what the colours next to
        # them tell: all of them, until the colours are refined.
        self.stale: set[int] = set(range(2 * n))

    def copy(self) -> _Colours:
        new = object.__new__(_Colours)
        new.edges, new.n = self.edges, self.n
        new.of, new.size, new.stale = list(self.of), self.size.copy(), set(self.stale)
        return new

    def halves(self) -> tuple[list[int], list[int]]:
        return self.of[: self.n], self.of[self.n :]

    def refine(self, rounds: int | None, work: _Work) -> bool:
        """Split the colours by the colours next to each node, *rounds* times
        or, with ``None``, until a round splits nothing. ``False`` if a colour
        then holds more nodes of one graph than of the other, which no pairing
        allows. A round reads only the nodes next to one whose colour the
        round before changed, so a change that spreads from one node costs
        what it reaches."""
        of, size, edges, n = self.of, self.size, self.edges, self.n
        while self.stale and rounds != 0:
            if rounds is not None:
                rounds -= 1
            work.spend(len(self.stale))
            groups: dict[int, dict[tuple[int, ...], list[int]]] = {}
            for x in self.stale:
                around = tuple(sorted([of[k] for k in edges[x]]))
                groups.setdefault(of[x], {}).setdefault(around, []).append(x)
            changed: list[int] = []
            fits = True
            for colour, by_around in groups.items():
                # The colour's nodes that were not read keep it: what is next
                # to them is what it was. Where all were read, one group does.
                parts = sorted(by_around)
                if sum(len(by_around[p]) for p in parts) == size[colour]:
                    parts = parts[1:]
                for part in parts:
                    nodes = by_around[part]
                    new = len(size)
                    for x in nodes:
                        of[x] = new
                    size[new] = len(nodes)
                    size[colour] -= len(nodes)
                    fits = fits and 2 * sum(1 for x in nodes if x < n) == len(nodes)
                    changed += nodes
            self.stale = {k for x in changed for k in edges[x]}
            if not fits:
                return False
        return True

    def choice(self) -> tuple[int, list[int]]:
        """A node of the first graph that shares its colour, and the nodes of
        the second it could go to; of the colour that leaves the fewest. Some
        colour must be shared."""
        colour = min((size, c) for c, size in self.size.items() if size > 2)[1]
        n = self.n
        return self.of.index(colour), [j for j in range(n) if self.of[n + j] == colour]

    def pair(self, node: int, other: int) -> None:
        """Give *node* of the first graph and *other* of the second one new
        colour: a pairing that sends the one to the other is looked for."""
        n = self.n
        new = len(self.size)
        self.size[self.of[node]] -= 2
        self.size[new] = 2
        self.of[node] = self.of[n + other] = new
        self.stale.update(self.edges[node])
        self.stale.update(self.edges[n + other])


def _pairing(
    a: SpeciesGraph,
    b: SpeciesGraph,
    ca: list[int],
    cb: list[int],
    budget: int | None,
    work: _Work,
) -> bool | None:
    """Whether some pairing of the nodes keeps every colour and every edge;
    ``None`` if *budget* places were tried without an answer. The places it
    tried are taken from *work*, which whoever spends from it next finds
    short: an answer the search reached is not thrown away."""
    n = len(a.labels)
    # Where a node of each colour can go.
    coloured: dict[int, list[int]] = {}
    for j, c in enumerate(cb):
        coloured.setdefault(c, []).append(j)
    # Breadth first, so that each node after the first of its connected piece
    # is joined to one already placed, which leaves it few places to go. A
    # piece starts at its node of the rarest colour, which has the fewest
    # places: one, for a node whose colour is its own.
    order: list[int] = []
    seen: set[int] = set()
    for start in sorted(range(n), key=lambda i: (len(coloured.get(ca[i], ())), i)):
        if start in seen:
            continue
        seen.add(start)
        queue = [start]
        for i in queue:  # grows as it is read
            order.append(i)
            for j in sorted(a.edges[i]):
                if j not in seen:
                    seen.add(j)
                    queue.append(j)
    # For each node, the nodes placed before it that it is joined to. The
    # neighbours of the image of one such node are the only places it can go.
    position = {i: at for at, i in enumerate(order)}
    before = [sorted(k for k in a.edges[i] if position[k] < at) for at, i in enumerate(order)]
    image: dict[int, int] = {}
    used: set[int] = set()

    def fits(at: int, j: int) -> bool:
        i = order[at]
        if ca[i] != cb[j] or len(a.edges[i]) != len(b.edges[j]):
            return False
        # Joined to the images of the placed nodes it is joined to, and to no
        # other placed node: each of those images is a neighbour, and the
        # neighbours already used are no more than those.
        return all(image[k] in b.edges[j] for k in before[at]) and sum(
            1 for k in b.edges[j] if k in used
        ) == len(before[at])

    # A search with its own stack: a species of hundreds of molecules is
    # deeper than Python lets a function call itself.
    choices: list[Iterator[int]] = []
    at = 0
    tried = 0
    try:
        while at < n:
            if at == len(choices):
                places: Iterable[int] = (
                    sorted(b.edges[image[before[at][0]]])
                    if before[at]
                    else coloured.get(ca[order[at]], [])
                )
                choices.append(iter(places))
            for j in choices[at]:
                tried += 1
                if budget is not None and tried > budget:
                    return None
                if j not in used and fits(at, j):
                    image[order[at]] = j
                    used.add(j)
                    at += 1
                    break
            else:  # nowhere left for this node: move the one before it
                choices.pop()
                if at == 0:
                    return False
                at -= 1
                used.discard(image.pop(order[at]))
        return True
    finally:
        work.left -= tried


def _pieces(g: SpeciesGraph) -> list[SpeciesGraph]:
    """The graph's connected pieces, each a graph of its own."""
    pieces: list[SpeciesGraph] = []
    seen: set[int] = set()
    for start in range(len(g.labels)):
        if start in seen:
            continue
        seen.add(start)
        queue = [start]
        for i in queue:  # grows as it is read
            for j in g.edges[i]:
                if j not in seen:
                    seen.add(j)
                    queue.append(j)
        if len(queue) == len(g.labels):
            return [g]
        at = {i: k for k, i in enumerate(queue)}
        labels = tuple(g.labels[i] for i in queue)
        edges = tuple(frozenset(at[j] for j in g.edges[i]) for i in queue)
        key = tuple(sorted((label, len(edges[k])) for k, label in enumerate(labels)))
        pieces.append(SpeciesGraph(labels, edges, key, g.prefix))
    return pieces


def _plainly(a: SpeciesGraph, b: SpeciesGraph) -> bool | None:
    """Whether *a* and *b* are one species, by the plain search alone: a
    chain, a ring or a small species is done in a few places a node. ``None``
    if it has tried its places without an answer; it costs no more than
    those, which are not taken from a lookup's work."""
    if a.key != b.key:
        return False
    palette = {label: c for c, label in enumerate(sorted(set(a.labels)))}
    ca, cb = [palette[x] for x in a.labels], [palette[x] for x in b.labels]
    return _pairing(a, b, ca, cb, _PLACES_A_NODE * len(a.labels) + _PLACES_MORE, _Work())


def same_species(a: SpeciesGraph, b: SpeciesGraph, work: _Work | None = None) -> bool:
    """Whether *a* and *b* are one species: some pairing of the two graphs'
    nodes keeps every label and every edge. Raises :class:`SpeciesSearchLimit`
    where telling takes more than *work*, :data:`SEARCH_LIMIT` if none is
    given."""
    found = _plainly(a, b)
    if found is None:
        found = _by_colours(a, b, _Work() if work is None else work)
    return found


def _by_colours(a: SpeciesGraph, b: SpeciesGraph, work: _Work) -> bool:
    """:func:`same_species` for two graphs the plain search has not told."""
    n = len(a.labels)
    base = _PLACES_A_NODE * n + _PLACES_MORE
    work.spend(2 * n)
    pieces, unmatched = _pieces(a), _pieces(b)
    if sorted(len(g.labels) for g in pieces) != sorted(len(g.labels) for g in unmatched):
        return False  # one ring and two rings of the same parts
    if len(pieces) > 1:
        # Unbonded pieces are matched one against one: being one species
        # sorts pieces into kinds, so the first match a piece finds is as
        # good as any, and the work adds over the pieces where a choice in
        # one would otherwise be made again for every choice in another.
        for piece in pieces:
            for at, twin in enumerate(unmatched):
                if same_species(piece, twin, work):
                    del unmatched[at]
                    break
            else:
                return False
        return True

    def search(colours: _Colours, budget: int) -> bool | None:
        ca, cb = colours.halves()
        # Colours that are each one node's leave every node one place: the
        # search then runs to its end, which is near.
        return _pairing(a, b, ca, cb, None if len(set(ca)) == n else budget, work)

    # A branched species whose sites share a name can send the search down a
    # wrong branch at every fork. When it has tried too many places, the
    # colours are refined, which tells such branches apart, and it starts
    # again, with more rounds of refinement each time.
    colours = _Colours(a, b)
    budget, rounds = base, 8
    while colours.stale:
        if not colours.refine(rounds, work):
            return False
        budget, rounds = 2 * budget, 4 * rounds
        found = search(colours, budget)
        if found is not None:
            return found
    # The colours are as fine as refinement makes them and the search has not
    # told. In a complex whose molecules, sites and bonds all look alike and
    # close in rings (a lattice with wrapped edges, a cube) they are what they
    # were at the start, and the search would go through the complex's
    # symmetries one at a time. So one node of *a* is given a colour of its
    # own, and so is, in turn, each node of *b* it could go to, which are
    # those of its colour: any pairing sends it to one of them. Refinement
    # then splits the colours around the two nodes, and under each choice the
    # answer is sought the same way. (Individualization and refinement, as
    # nauty does it and BNG2.pl's HNauty; without their pruning by the
    # symmetries found, which the limit on the work stands in for.)
    #
    # The choices still open, innermost last: the colours before the choice,
    # *a*'s node, and *b*'s nodes not yet tried.
    open_: list[tuple[_Colours, int, Iterator[int]]] = []
    while True:
        # Some colour is shared, or the search had run to its end.
        node, places = colours.choice()
        open_.append((colours, node, iter(places)))
        while open_:
            colours, node, others = open_[-1]
            other = next(others, None)
            if other is None:
                open_.pop()
                continue
            colours = colours.copy()
            work.spend(2 * n)
            colours.pair(node, other)
            # Refinement first: where *other* is the wrong place it mostly
            # says so, at the cost of the nodes whose colours it changes.
            if not colours.refine(None, work):
                continue
            found = search(colours, base)
            if found:
                return True
            if found is None:
                break  # no answer under this choice either: choose again
        else:
            return False


def _rough(text: str) -> _Rough:
    """What every spelling of one species shares, read from the text alone: its
    molecules' names, and how many bond ends and states it has. It sorts a
    network's names into small bins, so that a name is compared with few
    names."""
    names = tuple(sorted(_MOLECULE_NAMES.findall(text)))
    return names, text.count("!"), text.count("~")


def _prefix_fits(graph: SpeciesGraph, other: SpeciesGraph) -> bool:
    """Whether the compartment written before *graph*'s name, if there is one,
    is the compartment of *other*, a species of the network: BNG2.pl refuses
    another. That is the one *other*'s name states before it, as BNG2.pl
    writes every species of a compartmental network; or, in a network written
    with the compartment on the molecules alone (``L(r)@EC``), the one every
    molecule of *other* is in. Molecules in two compartments and no prefix
    say nothing of the species' own, which depends on the compartments'
    dimensions: a prefix finds nothing there."""
    if graph.prefix in ("", other.prefix):
        return True
    return not other.prefix and all(
        compartment == graph.prefix for kind, _, compartment in other.labels if kind == "molecule"
    )


class SpeciesIndex:
    """The species of a network by structure, so that a name written
    another way finds the one it spells."""

    def __init__(self, names: Iterable[str]) -> None:
        self._bins: dict[_Rough, list[str]] = {}
        for name in names:
            # A network writes every species with its parentheses. A name with
            # none is an SBML id, which is no BNGL and matches only exactly.
            if "(" in name:
                self._bins.setdefault(_rough(name), []).append(name)
        # A bin's names as graphs, read when a name first falls in it.
        self._graphs: dict[_Rough, dict[_Key, list[tuple[str, SpeciesGraph]]]] = {}
        self._found: dict[str, str | None] = {}
        # The names a lookup ran out of work on, and the work it had.
        self._refused: dict[str, int] = {}

    def find(self, text: str) -> str | None:
        """The network's name for the species *text* spells; ``None`` if it
        spells no species of the network, or is no complete species. Raises
        :class:`SpeciesSearchLimit` where the work of one lookup does not tell,
        and again at once when the same name is asked under the same limit."""
        if text in self._found:
            return self._found[text]
        if self._refused.get(text) == SEARCH_LIMIT:
            raise SpeciesSearchLimit(SEARCH_LIMIT)
        graph = parse(text)
        found = None
        if graph is not None:
            rough = _rough(text)
            if rough not in self._graphs:
                by_key: dict[_Key, list[tuple[str, SpeciesGraph]]] = {}
                for name in self._bins.get(rough, ()):
                    other = parse(name)
                    if other is not None:
                        by_key.setdefault(other.key, []).append((name, other))
                self._graphs[rough] = by_key
            # The plain search on every name first, which tells nearly all;
            # then the names it has not told, with one lookup's work for all
            # of them, so that a lookup returns however many look alike.
            same: list[str] = []
            untold: list[tuple[str, SpeciesGraph]] = []
            for name, other in self._graphs[rough].get(graph.key, ()):
                if _prefix_fits(graph, other):
                    plainly = _plainly(graph, other)
                    if plainly:
                        same.append(name)
                    elif plainly is None:
                        untold.append((name, other))
            work = _Work()
            try:
                same += [name for name, other in untold if _by_colours(graph, other, work)]
            except SpeciesSearchLimit:
                # A name already matched is the species, whatever the names
                # not yet told are: a network names a species once.
                if not same:
                    if len(self._refused) < 4096:
                        self._refused[text] = work.limit
                    raise
            # Two names of one network for one species would be a network
            # BNG2.pl does not write: neither is picked.
            found = same[0] if len(same) == 1 else None
        if len(self._found) < 4096:  # a caller's spellings are few; this is no leak
            self._found[text] = found
        return found
