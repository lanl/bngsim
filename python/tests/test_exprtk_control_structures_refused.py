"""A function that spells a loop, switch or return is refused, not run (issue #1489).

ExprTk 1e4a80b frees a ``break`` or ``continue`` used as an operand in a loop
body twice: compiling ``while (0 > 1) { -break }`` aborts the process. bngsim
turns off ExprTk's ``for``, ``while`` and ``repeat`` loops, ``switch`` and
``return`` on every parser it builds, through
``bngsim::expr_compat::disable_non_bngl_control_structures``, so a function that
spells one is refused with an error instead. BNGL has none of them.

Under Python, bngsim's expression printer reads a function before the engine
does and refuses these statements itself. RuleMonkey's text goes through it, so
RuleMonkey refuses them as it did before this guard. NFsim's does not: the
vendored shim compiles a BioNetGen XML function with a parser of its own, which
is where the double free was reachable, and where the guard now refuses the
keyword as a reserved symbol. (Without Python there is no printer, and the
host's parsers refuse the keyword the same way: tests/test_bngsim.cpp,
test_control_structures_refused, which the sanitizer job runs.)

Each run is in a child process, so a lost guard shows as a child killed by a
signal rather than a lost pytest worker. Oracles: the reason each engine gives,
named in REASON. An ``if()`` function runs on both engines and reads 2, which
also shows the harness can tell a run from a refusal.
"""

from __future__ import annotations

import re
import subprocess
import sys
import textwrap
from pathlib import Path
from xml.sax.saxutils import escape

import bngsim
import pytest

XML = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3" level="3" version="1">
  <model id="control_structures">
    <ListOfParameters>
      <Parameter id="k" type="Constant" value="1" expr="1"/>
    </ListOfParameters>
    <ListOfMoleculeTypes>
      <MoleculeType id="A"/>
    </ListOfMoleculeTypes>
    <ListOfCompartments>
    </ListOfCompartments>
    <ListOfSpecies>
      <Species id="S1" concentration="10" name="A()">
        <ListOfMolecules>
          <Molecule id="S1_M1" name="A"/>
        </ListOfMolecules>
      </Species>
    </ListOfSpecies>
    <ListOfReactionRules>
    </ListOfReactionRules>
    <ListOfObservables>
      <Observable id="O1" name="Atot" type="Molecules">
        <ListOfPatterns>
          <Pattern id="O1_P1">
            <ListOfMolecules>
              <Molecule id="O1_P1_M1" name="A"/>
            </ListOfMolecules>
          </Pattern>
        </ListOfPatterns>
      </Observable>
    </ListOfObservables>
    <ListOfFunctions>
      <Function id="f">
        <ListOfReferences>
        </ListOfReferences>
        <Expression> {expr} </Expression>
      </Function>
    </ListOfFunctions>
  </model>
</sbml>
"""

# The child runs one engine on one file and says what happened. It exits 0
# either way, so any other ending is the process dying.
CHILD = textwrap.dedent(
    """
    import sys, warnings
    warnings.filterwarnings("ignore")
    import bngsim
    net, xml, method = sys.argv[1:4]
    sim = bngsim.Simulator(bngsim.Model.from_net(net), method=method, xml_path=xml)
    try:
        r = sim.run(t_span=(0.0, 1.0), n_points=2, seed=1)
    except Exception as e:
        print("REFUSED", type(e).__name__, str(e).replace("\\n", " "))
    else:
        print("RAN", float(r.expressions["f"][-1]))
    """
)

ENGINES = [
    pytest.param(
        "nf",
        marks=pytest.mark.skipif(not bngsim.HAS_NFSIM, reason="NFsim not compiled in"),
        id="nfsim",
    ),
    pytest.param(
        "rm",
        marks=pytest.mark.skipif(not bngsim.HAS_RULEMONKEY, reason="RuleMonkey not compiled in"),
        id="rulemonkey",
    ),
]


def _run(tmp_path: Path, data_dir: Path, method: str, expr: str) -> str:
    xml = tmp_path / "m.xml"
    xml.write_text(XML.format(expr=escape(expr)))
    cp = subprocess.run(
        [sys.executable, "-c", CHILD, str(data_dir / "simple_decay.net"), str(xml), method],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert cp.returncode == 0, (
        f"the {method} child ended with {cp.returncode} on {expr!r}; "
        f"stderr tail: {cp.stderr[-800:]}"
    )
    return cp.stdout.strip()


# The keyword each refusal names, with the text that spells it. The first three
# are the double free's shapes; a break or continue outside a loop was refused
# before (ExprTk's ERR152/ERR156), so turning loops off leaves none to free.
REFUSED = [
    ("while", "while (0 > 1) { -break }"),
    ("while", "while (0 > 1) { -continue }"),
    ("for", "for (var i := 0; i < 1; i += 1) { -(break) }"),
    ("repeat", "repeat -break until (1 > 0)"),
    ("switch", "switch { case 1 > 0 : 2; default : 3; }"),
    ("return", "return [1]"),
]


# What refuses the keyword on each engine. NFsim: ExprTk itself, in the shim's
# parser, because the structure is off; with it on, `while` starts a loop. The
# echoed text never matches, since the keyword is not quoted alone there.
# RuleMonkey: bngsim's printer, before RuleMonkey's ExprTk sees the text.
REASON = {
    "nf": r"Invalid use of reserved symbol '{keyword}'",
    "rm": r"ExprTk's {keyword} (loop|statement) is not part of a rate law",
}


@pytest.mark.parametrize("method", ENGINES)
@pytest.mark.parametrize(("keyword", "expr"), REFUSED, ids=[e for _, e in REFUSED])
def test_a_control_structure_is_refused(tmp_path, data_dir, method, keyword, expr):
    """Refused with the engine's reason, naming the keyword; under ExprTk
    1e4a80b without the guard, the loop cases abort the NFsim child."""
    out = _run(tmp_path, data_dir, method, expr)
    assert out.startswith("REFUSED"), out
    assert re.search(REASON[method].format(keyword=keyword), out), out


@pytest.mark.parametrize("method", ENGINES)
def test_an_if_function_still_runs(tmp_path, data_dir, method):
    """``if`` is BNGL's if(), and stays on: the function runs and reads 2."""
    out = _run(tmp_path, data_dir, method, "if(1 > 0, 2, 3)")
    assert out == "RAN 2.0", out
