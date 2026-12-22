"""rint() and a derived parameter whose call has no MathML, through net_to_sbml (issue #2447).

BNG2.pl writes a derived parameter into the .net as it was written and marks
it (``n rint((4902*f))  # ConstantExpression``). net_to_sbml refused such a
network when the expression called a function it has no MathML for:
``expression uses function call(s) 'rint' that net2sbml cannot translate``,
with no way to get a document at all.

Two answers, by what the call is:

* ``rint(x)`` is ``floor(x + 0.5)``, BNG2.pl's rounding and the engine's
  (``bngsim::expr_compat::rint``), and ``floor`` is MathML's. It is written so
  wherever it stands, in a parameter, a function or a rate law.
* A derived parameter is evaluated once, when the model is built, from other
  parameters: it is a number whatever it calls. One whose call has no MathML
  form (``mratio``, a ratio of confluent hypergeometric functions) can be
  written as that number, without the ``<initialAssignment>`` that would
  recompute it. That document runs as the .net runs, but a reader who changes
  a parameter the expression read keeps the old number, so the conversion is
  lossy: refused under ``strict=True`` with a message that says so, written
  under ``strict=False`` with a warning. A function of the state that makes
  such a call is not a number, and is refused either way.

Oracles: the .net as bngsim loads and runs it, against the written SBML as
bngsim loads and runs it; and for rint the closed form ``floor(x + 0.5)`` at
ties, where C's rint (half to even) differs.
"""

from __future__ import annotations

import math
import re
import warnings
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim.convert import net_to_omex, net_to_sbml, sbml_capability_report, write_sbml
from bngsim.convert._sbml_writer import _normalize_exprtk

pytestmark = pytest.mark.skipif(not bngsim.HAS_LIBSBML, reason="SBML conversion requires libsbml")

# One decay whose rate is the function g, with a derived parameter n and a
# second one, twice, that reads n.
NET = """begin parameters
    1 f 0.5 # Constant
    2 a 1.5 # Constant
    3 b 2.5 # Constant
    4 n {n} # ConstantExpression
    5 twice 2*n # ConstantExpression
    6 sprint 3 # Constant
end parameters
begin functions
    1 g() {g}
end functions
begin species
    1 A() 10
end species
begin reactions
    1 1 0 g #_R1
end reactions
begin groups
    1 Atot 1
end groups
"""


def _convert(
    tmp_path: Path,
    n: str,
    g: str = "f*Atot",
    validate: str | None = "full",
    strict: bool = True,
):
    """The .net's model, the report of converting it, and the SBML's model."""
    net = tmp_path / "m.net"
    net.write_text(NET.format(n=n, g=g), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        source = bngsim.Model.from_net(str(net))
        report = net_to_sbml(str(net), validate=validate, strict=strict)
        xml = tmp_path / "m.xml"
        xml.write_text(report.output_text, encoding="utf-8")
        target = bngsim.Model.from_sbml(str(xml))
    return source, report, target


def _assignment_of(text: str, name: str) -> str | None:
    """The <initialAssignment> for ``name`` in an SBML text, or None."""
    m = re.search(rf'<initialAssignment symbol="{name}">.*?</initialAssignment>', text, re.S)
    return m.group(0) if m else None


def _species(model) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(bngsim.Simulator(model).run(t_span=(0.0, 4.0), n_points=9).species)


# --- rint ---------------------------------------------------------------------


def test_the_issues_parameter_converts(tmp_path):
    """``n rint((4902*f))``, as BNG2.pl writes it: 2451, with its expression."""
    source, report, target = _convert(tmp_path, "rint((4902*f))")
    assert source.get_param("n") == 2451.0
    assert target.get_param("n") == 2451.0
    written = _assignment_of(report.output_text, "n")
    assert written is not None and "<floor/>" in written
    assert not report.dropped and not report.lossy


@pytest.mark.parametrize(
    ("expr", "value"),
    [
        ("rint(5*f)", 3.0),  # 2.5: half to even would give 2
        ("rint(7*f)", 4.0),  # 3.5: both give 4
        ("rint(-5*f)", -2.0),  # -2.5: half to even would give -2 too; half away, -3
        ("rint(-7*f)", -3.0),  # -3.5: half to even would give -4
        ("rint(a)", 2.0),
        ("rint(b)", 3.0),
        ("rint(0.49999999999999994*a/a)", 1.0),  # floor(x + 0.5), whose sum rounds up to 1
        ("rint (4902*f) + rint(rint(a) + f)", 2454.0),
        ("sprint()*rint(a)", 6.0),
    ],
)
def test_rint_is_floor_of_x_plus_a_half(tmp_path, expr, value):
    """The engine's value, the closed form, and the SBML's value are one number."""
    source, report, target = _convert(tmp_path, expr)
    assert source.get_param("n") == value
    assert target.get_param("n") == value
    assert target.get_param("twice") == 2 * value
    assert not re.search(r"\brint\b", report.output_text)


@pytest.mark.parametrize("amount", [9.5, 2.5, 3.5, 0.5, 0.49999999999999994, 7.2, 0.0, 1e17])
def test_rint_in_a_function_of_the_state(tmp_path, amount):
    """A rate law rounds the observable. At a tie, either side of one, and at
    the double below 0.5 (whose sum with 0.5 rounds up to 1), the SBML's
    function reads the .net's value and the closed form's, to the bit."""
    source, report, target = _convert(tmp_path, "a", g="0.3*rint(Atot) + 0.01")
    assert "<floor/>" in report.output_text
    assert not re.search(r"\brint\b", report.output_text)
    want = 0.3 * math.floor(amount + 0.5) + 0.01
    assert source._core._eval_functions(0.0, [amount])["g"] == want
    assert target._core._eval_functions(0.0, [amount])["g"] == want


def test_a_run_through_the_ties_agrees(tmp_path):
    """Atot falls from 10 through nine ties, where the rate steps; the two runs
    agree as far as two integrations of a stepping rate do."""
    source, _, target = _convert(tmp_path, "a", g="0.3*rint(Atot) + 0.01")
    np.testing.assert_allclose(_species(target), _species(source), rtol=1e-5, atol=1e-9)


def test_only_the_call_rint_is_rewritten():
    """Not a name that ends in rint, nor a member of something else."""
    names = frozenset({"a", "sprint", "Atot"})
    assert _normalize_exprtk("rint(a)", names) == "floor((a) + 0.5)"
    assert _normalize_exprtk("rint (rint(a) + 1)", names) == "floor((floor((a) + 0.5) + 1) + 0.5)"
    assert "floor" not in _normalize_exprtk("sprint(a)", names)
    assert "floor" not in _normalize_exprtk("a_rint(a) + x.rint(a) + rint2(a)", names)


# --- a derived parameter whose call has no MathML ----------------------------


def test_strict_refuses_and_says_how_to_get_the_document(tmp_path):
    """The default: no document that cannot follow its parameters, and the
    message names the parameter, the call and the lenient switch."""
    net = tmp_path / "m.net"
    net.write_text(NET.format(n="(-1./b)*mratio(a,b,f)", g="f*Atot"), encoding="utf-8")
    with pytest.raises(bngsim.ConversionError) as exc:
        net_to_sbml(str(net), validate=None)
    msg = str(exc.value)
    assert "'n'" in msg and "'mratio'" in msg and "strict=False" in msg
    assert "1 derived parameter" in msg and "'twice'" not in msg


def test_lenient_writes_the_value(tmp_path):
    """RuleHub's test_mratio shape, ``(-1./b)*mratio(a,b,z)`` over parameters."""
    source, report, target = _convert(tmp_path, "(-1./b)*mratio(a,b,f)", strict=False)
    want = source.get_param("n")
    assert math.isfinite(want) and want != 0.0
    # libSBML writes a value to 15 digits, as it writes every number.
    assert target.get_param("n") == pytest.approx(want, rel=1e-14, abs=0.0)
    assert _assignment_of(report.output_text, "n") is None
    assert "mratio" not in report.output_text
    # twice = 2*n keeps its expression, and reads the number n was given.
    assert _assignment_of(report.output_text, "twice") is not None
    assert target.get_param("twice") == pytest.approx(2 * want, rel=1e-14, abs=0.0)
    np.testing.assert_allclose(_species(target), _species(source), rtol=1e-9, atol=1e-12)
    (note,) = report.lossy
    assert "'n'" in note and "'mratio'" in note


def test_why_it_is_lossy(tmp_path):
    """The written number does not follow a parameter its expression read, and
    a kept expression does: after a = 3 the .net's n moves and the SBML's does
    not, while twice moves with n on both sides."""
    source, _, target = _convert(tmp_path, "tgamma(a)", strict=False)
    kept_source, _, kept_target = _convert(tmp_path, "sqrt(a)")
    for model in (source, target, kept_source, kept_target):
        model.set_param("a", 3.0)
    assert source.get_param("n") == 2.0  # tgamma(3)
    assert target.get_param("n") == pytest.approx(math.gamma(1.5), rel=1e-14)
    assert kept_target.get_param("n") == kept_source.get_param("n") == math.sqrt(3.0)
    assert kept_target.get_param("twice") == 2 * math.sqrt(3.0)


def test_the_report_and_the_warning(tmp_path):
    """Lossy, with one note; write_sbml warns it when lenient."""
    net = tmp_path / "m.net"
    net.write_text(NET.format(n="mratio(a, b, f)", g="f*Atot"), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = bngsim.Model.from_net(str(net))
    report = sbml_capability_report(model)
    assert report["dropped"] == []
    (note,) = report["lossy"]
    assert "'n'" in note and "'mratio'" in note and "1 derived parameter" in note
    with pytest.raises(bngsim.ConversionError, match="'mratio'"):
        write_sbml(model)
    with pytest.warns(bngsim.ConversionWarning, match="lossy.*'n'.*'mratio'"):
        text = write_sbml(model, strict=False)
    assert 'id="n"' in text


def test_an_archive_is_refused_strict_and_marked_lenient(tmp_path):
    """net_to_omex writes the same SBML: no archive it calls faithful."""
    net = tmp_path / "m.net"
    net.write_text(NET.format(n="mratio(a, b, f)", g="f*Atot"), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(bngsim.ConversionError, match="'mratio'"):
            net_to_omex(str(net), tmp_path / "strict.omex")
        report = net_to_omex(str(net), tmp_path / "lenient.omex", strict=False)
    assert any("'mratio'" in note for note in report.lossy)


@pytest.mark.parametrize(
    "expr",
    ["tgamma(a)", "sign(f - 1)", "erf(f)", "trunc(b) + frac(b)", "sqrt(a)*mratio(a, b, f)"],
)
def test_any_call_without_mathml_in_a_derived_parameter(tmp_path, expr):
    """Not mratio alone: whatever the engine evaluated is the parameter."""
    source, report, target = _convert(tmp_path, expr, strict=False)
    want = source.get_param("n")
    assert target.get_param("n") == pytest.approx(want, rel=1e-14, abs=0.0)
    assert _assignment_of(report.output_text, "n") is None
    assert len(report.lossy) == 1


def test_a_rate_reading_such_a_parameter_passes_the_full_check(tmp_path):
    """validate="full" compares the right-hand sides symbolically; it reads the
    parameter's value where SymPy has no number for the call (it raised
    TypeError on mratio)."""
    _, report, _ = _convert(tmp_path, "mratio(a, b, f)", g="n*Atot", strict=False)
    assert report.ok


@pytest.mark.parametrize("expr", ["a(b+1)", "a(b+1) + mratio(a, b, f)"])
def test_a_model_symbol_before_a_bracket_is_not_a_call(tmp_path, expr):
    """``a(b+1)`` is a product to the engine, not a call that lacks MathML, so
    an expression holding one is not written as a value under that
    description, alone or beside a real such call: refused, as it was, strict
    or not."""
    net = tmp_path / "m.net"
    net.write_text(NET.format(n=expr, g="f*Atot"), encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for strict in (True, False):
            with pytest.raises(bngsim.ConversionError, match="derived parameter 'n'.*'a'"):
                net_to_sbml(str(net), validate=None, strict=strict)


@pytest.mark.parametrize("expr", ["tgamma(2.5)", "2*erf(0.5)"])
def test_a_call_of_literals_alone_is_a_constant(tmp_path, expr):
    """The loader folds it: the parameter reads nothing, so there is no
    expression to lose, and it converts strictly as it did."""
    source, report, target = _convert(tmp_path, expr)
    assert not report.lossy and not report.dropped
    assert target.get_param("n") == pytest.approx(source.get_param("n"), rel=1e-14, abs=0.0)


def test_a_translatable_derived_parameter_keeps_its_expression(tmp_path):
    """The parameter dependency graph is dropped only where it cannot be said."""
    _, report, target = _convert(tmp_path, "sqrt(a)*b + log2(a)")
    assert _assignment_of(report.output_text, "n") is not None
    assert not report.dropped and not report.lossy
    assert target.get_param("n") == math.sqrt(1.5) * 2.5 + math.log(1.5) / math.log(2)


@pytest.mark.parametrize("g", ["mratio(a, b, f)*Atot", "tgamma(a)*Atot"])
def test_a_function_calling_mratio_is_still_refused(tmp_path, g):
    """A function of the state is not a number the model was built with:
    refused, naming the call."""
    net = tmp_path / "m.net"
    net.write_text(NET.format(n="a", g=g), encoding="utf-8")
    call = g.split("(")[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for strict in (True, False):
            with pytest.raises(bngsim.ConversionError, match=rf"function 'g'.*'{call}'.*MathML"):
                net_to_sbml(str(net), validate=None, strict=strict)
