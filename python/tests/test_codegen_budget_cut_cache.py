"""A build a derivation budget cut is not kept under the model's cache key.

Every derivation budget on a codegen build (∂f/∂p, the output-sensitivity
analysis, and the analytic Jacobian before them) is wall-clock, so where a
derivation runs out depends on the machine and its load. The codegen cache keys
its artifact on the model's structure, and kept whichever outcome came first: a
model built once near its limit, on a busy node, stayed on the difference
quotient on every later build that read that cache, where the analytic RHS ran
about 80 times faster (issue #2101). A cut build is now kept under its
generated source's hash, so the next build derives again and the model's key
holds only a build that completed.

The other half: sympy's first import, about 500 modules, ran under the first
budget's clock, so the budget a model got depended on whether the process had
imported sympy already. Each clock now starts after it.
"""

from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import textwrap

import bngsim
import pytest
from bngsim import _codegen as cg
from bngsim import _jacobian as jac

pytest.importorskip("sympy")

_SENS_ENV = "BNGSIM_SENS_DERIV_BUDGET_S"
_JAC_ENV = "BNGSIM_JAC_DERIV_BUDGET_S"


def _has_cc() -> bool:
    try:
        cg._find_c_compiler()
        return True
    except Exception:
        return False


requires_cc = pytest.mark.skipif(not _has_cc(), reason="no C compiler available")

# A Functional rate law over a derived parameter: its ∂f/∂p runs through sympy,
# and so does the output-sensitivity analysis of its function.
SIR = """\
begin parameters
    1 S0     2e7  # Constant
    2 I0     1  # Constant
    3 beta   1/S0  # ConstantExpression
    4 gamma  1/7  # Constant
end parameters
begin functions
    1 betaI() beta*I
end functions
begin species
    1 person(state~S) S0
    2 person(state~I) I0
    3 person(state~R) 0
end species
begin reactions
    1 1 2 betaI #_R1
    2 2 3 gamma #_R2
end reactions
begin groups
    1 S                    1
    2 I                    2
    3 R                    3
end groups
"""


@pytest.fixture(autouse=True)
def _own_cache(tmp_path, monkeypatch):
    """A cache of this test's own, and the default budgets, which are the case
    the issue is about: an explicit one has a key namespace of its own."""
    monkeypatch.setattr(cg, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.delenv(_SENS_ENV, raising=False)
    monkeypatch.delenv(_JAC_ENV, raising=False)


def _model(tmp_path):
    net = tmp_path / "sir.net"
    net.write_text(SIR, encoding="utf-8")
    model = bngsim.Model.from_net(net)
    model._want_output_sens = True  # what a sensitivity_params run sets
    return model


def _model_key(model) -> str:
    return cg.compute_model_codegen_hash(
        model, emit_output_sens=True, emit_sens_rhs=cg.want_sens_rhs(model)
    )


def _has_sens_rhs(so) -> bool:
    return hasattr(ctypes.CDLL(str(so)), "bngsim_codegen_sens_rhs")


def _past_deadline(*_args, **_kwargs) -> float:
    """A deadline that has passed: the cut a slow machine makes, on any machine."""
    return bngsim._jacobian._derivation_clock() - 1.0


def _new_process() -> None:
    """What a new process starts without: this one's record of the builds a
    budget cut, which later builds here reuse."""
    cg._clock_cut_builds.clear()


@pytest.fixture(autouse=True)
def _no_cut_builds_from_other_tests():
    _new_process()
    yield
    _new_process()


@requires_cc
class TestCutBuildsAreNotKeptUnderTheModel:
    def test_a_later_build_derives_again_after_a_cut_one(self, tmp_path, monkeypatch):
        """The issue's item 6. The first build is cut and declines; the second,
        with time enough, was served that declined artifact from the cache and
        never derived. It now derives, and gets the analytic RHS."""
        with monkeypatch.context() as m:
            m.setattr(cg, "_sens_derivation_deadline", _past_deadline)
            cut = cg.prepare_model_codegen(_model(tmp_path))
        assert cut is not None and not _has_sens_rhs(cut)
        assert cg.get_cached_so(_model_key(_model(tmp_path))) is None

        _new_process()
        later = cg.prepare_model_codegen(_model(tmp_path))
        assert later != cut
        assert _has_sens_rhs(later)
        # And the build that completed is the one the model's key now holds.
        assert cg.get_cached_so(_model_key(_model(tmp_path))) == later

    def test_a_completed_build_is_kept_under_the_model(self, tmp_path):
        """The control: with no cut, the artifact is the model's, as before, and
        the next build is served it without generating any source."""
        built = cg.prepare_model_codegen(_model(tmp_path))
        assert _has_sens_rhs(built)
        assert cg.get_cached_so(_model_key(_model(tmp_path))) == built

    def test_a_cut_artifact_is_still_reused_where_a_build_cuts_the_same_way(
        self, tmp_path, monkeypatch
    ):
        """Keyed by its source, a cut build that comes out the same is compiled
        once: what a model that always runs out pays again is the derivation,
        not the compile."""
        monkeypatch.setattr(cg, "_sens_derivation_deadline", _past_deadline)
        first = cg.prepare_model_codegen(_model(tmp_path))
        stamp = first.stat().st_mtime_ns
        compiles = []
        real = cg.compile_rhs
        monkeypatch.setattr(
            cg, "compile_rhs", lambda src, key: compiles.append(key) or real(src, key)
        )
        _new_process()
        second = cg.prepare_model_codegen(_model(tmp_path))
        assert second == first
        assert second.stat().st_mtime_ns == stamp
        assert compiles == []  # served from the source-key lookup, not compiled
        # And this process now remembers it, so the next build derives nothing.
        assert cg._clock_cut_builds == {_model_key(_model(tmp_path)): first}

    def test_a_cut_output_sensitivity_analysis_is_not_kept_either(self, tmp_path, monkeypatch):
        """The output-sensitivity analysis has a clock of its own, and a function
        it did not reach is emitted as NaN. That is as much the machine's as a
        ∂f/∂p decline, and was cached the same way."""
        with monkeypatch.context() as m:
            m.setattr(cg, "_output_sens_derivation_deadline", _past_deadline)
            cut_model = _model(tmp_path)
            cut = cg.prepare_model_codegen(cut_model)
            support = cg.output_sens_support(cut_model)
        assert cut is not None
        assert support["betaI"] is not None  # the premise: the analysis was cut
        assert cg.get_cached_so(_model_key(_model(tmp_path))) is None

        _new_process()
        fresh = _model(tmp_path)
        later = cg.prepare_model_codegen(fresh)
        assert later != cut
        assert cg.output_sens_support(fresh)["betaI"] is None
        assert cg.get_cached_so(_model_key(_model(tmp_path))) == later

    def test_an_analysis_cut_before_the_build_is_read_from_its_record(self, tmp_path, monkeypatch):
        """The analysis is memoized on the model, so the build that emits from it
        may not be the one that ran it: the support map asked first, say. Its
        cut is then on no count the build can read, only on the analysis."""
        model = _model(tmp_path)
        with monkeypatch.context() as m:
            m.setattr(cg, "_output_sens_derivation_deadline", _past_deadline)
            assert cg.output_sens_support(model)["betaI"] is not None
        cut = cg.prepare_model_codegen(model)
        assert cut is not None
        assert cg.get_cached_so(_model_key(_model(tmp_path))) is None


@requires_cc
@pytest.mark.parametrize("phase", ["dfdp", "output_sens"])
def test_a_cut_build_is_not_derived_again_in_the_same_process(tmp_path, monkeypatch, phase):
    """Once per process, not once per construction: after a cut, later builds
    of the model and of its clones here take the cut artifact as they would a
    hit under the model's key, and generate no source. Only a new process
    derives again. (With the output-sensitivity analysis cut, the cut is also
    in the analysis the model and its clones share.)"""
    deadline = (
        "_sens_derivation_deadline" if phase == "dfdp" else "_output_sens_derivation_deadline"
    )
    model = _model(tmp_path)
    with monkeypatch.context() as m:
        m.setattr(cg, deadline, _past_deadline)
        cut = cg.prepare_model_codegen(model)
    generated = []
    real = cg.generate_combined_from_model
    monkeypatch.setattr(
        cg,
        "generate_combined_from_model",
        lambda *a, **k: generated.append(1) or real(*a, **k),
    )
    again = [cg.prepare_model_codegen(model) for _ in range(3)]
    again.append(cg.prepare_model_codegen(model.clone()))
    assert again == [cut] * 4
    assert generated == []


class TestTheCount:
    def test_every_cut_is_counted_where_it_is_made(self):
        """Counted when the signal is made, not where it is caught: some catch
        sites carry on with less, and their source differs all the same."""
        before = jac._budget_cuts()
        try:
            raise jac._DerivationBudgetExceeded
        except jac._DerivationBudgetExceeded:
            pass
        assert jac._budget_cuts() == before + 1

    def test_no_cut_no_count(self, tmp_path):
        before = jac._budget_cuts()
        cg.generate_combined_from_model(_model(tmp_path), emit_output_sens=True)
        assert jac._budget_cuts() == before


# Run first in a child whose budget must not be charged for importing sympy: the
# import is made to take _SYMPY_IMPORT_S, and the budget is _BUDGET_S. Each model
# derives in milliseconds once sympy is in, so a build that leaves the import
# out of its budget finishes well inside it even on a loaded machine, and one
# that charges the import runs out whatever the machine. A budget set below the
# real import time instead was a wall-clock margin that a loaded run crossed.
_SYMPY_IMPORT_S = 3.0
_BUDGET_S = 1.5
_SLOW_SYMPY_IMPORT = f"""
import importlib.abc, sys, time

class _SlowSympy(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name == "sympy":
            sys.meta_path.remove(self)
            time.sleep({_SYMPY_IMPORT_S})
        return None

sys.meta_path.insert(0, _SlowSympy())
"""


def _fresh(script: str, *, slow_sympy: bool = False) -> str:
    """Run *script* in a new process, one that has not imported sympy, and
    return what it printed. With *slow_sympy*, importing sympy there takes
    :data:`_SYMPY_IMPORT_S` more.

    With the Jacobian term records off: the process reads the suite's codegen
    cache, which a local run keeps, and a record an earlier run left there would
    attach the terms without the derivation these tests time.
    """
    source = textwrap.dedent(script)
    if slow_sympy:
        source = _SLOW_SYMPY_IMPORT + source
    out = subprocess.run(
        [sys.executable, "-c", source],
        capture_output=True,
        text=True,
        timeout=300,
        env={**os.environ, "BNGSIM_JAC_TERMS_CACHE": "0"},
    )
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


@pytest.mark.parametrize(
    ("phase", "text"),
    [
        ("dfdp", "TRANSCENDENTAL"),
        ("dfdp", "DERIVED"),
        ("dfdp", "MM_DERIVED"),
        ("output_sens", "SIR"),
        ("output_sens", "TRANSCENDENTAL"),
    ],
    ids=[
        "dfdp_functional",
        "dfdp_derived",
        "dfdp_mm_derived",
        "output_sens_derived",
        "output_sens_functions",
    ],
)
def test_a_budget_is_not_charged_for_loading_sympy(tmp_path, phase, text):
    """Each model derives in milliseconds once sympy is in, and loading sympy
    takes longer than the budget given here: a build that counted the load
    against its budget ran out on it. Two models for ∂f/∂p, one whose sympy is
    a Functional rate law and one whose sympy is a derived rate constant, since
    either alone sends the build to sympy."""
    net = tmp_path / "m.net"
    net.write_text(globals()[text], encoding="utf-8")
    function = "vosc" if text == "TRANSCENDENTAL" else "betaI"
    call = (
        "cg.generate_sens_from_model(model, functional=True) is not None"
        if phase == "dfdp"
        else f'cg.output_sens_support(model)["{function}"] is None'
    )
    printed = _fresh(
        f"""
        import os, sys
        os.environ["{_SENS_ENV}"] = "{_BUDGET_S}"
        import bngsim
        import bngsim._codegen as cg
        model = bngsim.Model.from_net({str(net)!r})
        assert "sympy" not in sys.modules, "premise: bngsim loads sympy lazily"
        derived = {call}
        assert "sympy" in sys.modules, "premise: the derivation ran sympy"
        print(derived)
        """,
        slow_sympy=True,
    )
    assert printed == "True"


# A Michaelis-Menten reaction on a derived Km, whose derivative is taken with no
# deadline of its own, and then an Elementary one on a derived rate constant,
# whose derivative is taken under the build's.
MM_DERIVED = """\
begin parameters
    1 kcat   1.0  # Constant
    2 Km0    25.0  # Constant
    3 Km     2*Km0  # ConstantExpression
    4 kd0    0.1  # Constant
    5 kd     2*kd0  # ConstantExpression
end parameters
begin species
    1 E()  10.0
    2 S()  100.0
    3 P()  0
end species
begin reactions
    1 1,2 1,3 MM kcat Km #Rule1
    2 3 0 kd #Rule2
end reactions
begin groups
    1 Etot  1
    2 Stot  2
    3 Ptot  3
end groups
"""


# Elementary reactions, one of them on a derived rate constant.
DERIVED = """\
begin parameters
    1 k0     0.3  # Constant
    2 f      2.0  # Constant
    3 k1     k0*f  # ConstantExpression
    4 k2     0.1  # Constant
end parameters
begin species
    1 A() 5.0
    2 B() 0.0
end species
begin reactions
    1 1 2 k1 #_R1
    2 2 1 k2 #_R2
end reactions
begin groups
    1 Atot                 1
    2 Btot                 2
end groups
"""


TRANSCENDENTAL = """\
begin parameters
    1 kmax   3.5  # Constant
    2 Km     4.0  # Constant
    3 kdeg   0.2  # Constant
end parameters
begin functions
    1 vosc() kmax*sin(Atot/Km)
end functions
begin species
    1 A() 6.0
    2 B() 1.0
end species
begin reactions
    1 1 2 vosc #_R1
    2 2 1 kdeg #_R2
end reactions
begin groups
    1 Atot                 1
    2 Btot                 2
end groups
"""


def test_the_jacobian_clock_starts_after_sympy_is_imported(tmp_path):
    """The same for the analytic Jacobian's budget, the first derivation a run
    makes, in a process that has not imported sympy. This rate law derives in
    milliseconds once sympy is in, and importing it takes longer than the
    budget given here, so an attach that counted the import ran out."""
    net = tmp_path / "osc.net"
    net.write_text(TRANSCENDENTAL, encoding="utf-8")
    printed = _fresh(
        f"""
        import os, sys
        os.environ["{_JAC_ENV}"] = "{_BUDGET_S}"
        import bngsim
        model = bngsim.Model.from_net({str(net)!r})
        assert "sympy" not in sys.modules, "premise: bngsim loads sympy lazily"
        model.prepare_analytical_jacobian()
        assert "sympy" in sys.modules, "premise: the attach ran sympy"
        print(model._core.analytical_jacobian_complete)
        """,
        slow_sympy=True,
    )
    assert printed == "True"


OSC_SBML = """\
<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">
 <model id="osc">
  <listOfCompartments><compartment id="c" size="1" constant="true"/></listOfCompartments>
  <listOfSpecies>
   <species id="A" compartment="c" initialConcentration="6"
    hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
   <species id="B" compartment="c" initialConcentration="1"
    hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>
  </listOfSpecies>
  <listOfParameters>
   <parameter id="kmax" value="3.5" constant="true"/>
   <parameter id="Km" value="4" constant="true"/>
   <parameter id="kdeg" value="0.2" constant="true"/>
  </listOfParameters>
  <listOfReactions>
   <reaction id="R1" reversible="false">
    <listOfReactants>
     <speciesReference species="A" stoichiometry="1" constant="true"/>
    </listOfReactants>
    <listOfProducts>
     <speciesReference species="B" stoichiometry="1" constant="true"/>
    </listOfProducts>
    <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">
     <apply><times/><ci>kmax</ci>
      <apply><sin/><apply><divide/><ci>A</ci><ci>Km</ci></apply></apply>
     </apply>
    </math></kineticLaw>
   </reaction>
   <reaction id="R2" reversible="false">
    <listOfReactants>
     <speciesReference species="B" stoichiometry="1" constant="true"/>
    </listOfReactants>
    <listOfProducts>
     <speciesReference species="A" stoichiometry="1" constant="true"/>
    </listOfProducts>
    <kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML">
     <apply><times/><ci>kdeg</ci><ci>B</ci></apply>
    </math></kineticLaw>
   </reaction>
  </listOfReactions>
 </model>
</sbml>
"""


def test_the_jacobian_clock_leaves_out_sympy_on_the_sbml_path(tmp_path):
    """The same on the per-species path an SBML model's Jacobian takes."""
    xml = tmp_path / "osc.xml"
    xml.write_text(OSC_SBML, encoding="utf-8")
    printed = _fresh(
        f"""
        import os, sys
        os.environ["{_JAC_ENV}"] = "{_BUDGET_S}"
        import bngsim
        model = bngsim.Model.from_sbml({str(xml)!r})
        assert "sympy" not in sys.modules, "premise: bngsim loads sympy lazily"
        model.prepare_analytical_jacobian()
        assert "sympy" in sys.modules, "premise: the attach ran sympy"
        print(model._core.analytical_jacobian_complete)
        """,
        slow_sympy=True,
    )
    assert printed == "True"


# A saturable law, which the Jacobian derives natively (GH #151), and a model of
# Elementary reactions only, whose sensitivity RHS needs no derivative.
SATURABLE = """\
begin parameters
    1 Vmax   2.0  # Constant
    2 Km     3.0  # Constant
    3 kdeg   0.2  # Constant
end parameters
begin functions
    1 v() Vmax*Atot/(Km+Atot)
end functions
begin species
    1 A() 6.0
    2 B() 1.0
end species
begin reactions
    1 1 2 v #_R1
    2 2 1 kdeg #_R2
end reactions
begin groups
    1 Atot                 1
    2 Btot                 2
end groups
"""

ELEMENTARY = """\
begin parameters
    1 k1     0.3  # Constant
    2 k2     0.1  # Constant
end parameters
begin species
    1 A() 5.0
    2 B() 0.0
end species
begin reactions
    1 1 2 k1 #_R1
    2 2 1 k2 #_R2
end reactions
begin groups
    1 Atot                 1
    2 Btot                 2
end groups
"""


# Elementary reactions, and a derived parameter nothing reads.
UNREAD_DERIVED = """\
begin parameters
    1 k1     0.3  # Constant
    2 k2     0.1  # Constant
    3 unused 2*k1  # ConstantExpression
end parameters
begin species
    1 A() 2.0
    2 B() 0.0
end species
begin reactions
    1 1 2 k1 #_R1
    2 2 1 k2 #_R2
end reactions
begin groups
    1 Atot                 1
    2 Btot                 2
end groups
"""


@pytest.mark.parametrize(
    ("text", "call"),
    [
        (SATURABLE, "model.prepare_analytical_jacobian()"),
        (SATURABLE, "bngsim.Simulator(model, method='ode').run(t_span=(0, 5), n_points=3)"),
        (ELEMENTARY, "cg.generate_sens_from_model(model)"),
        (UNREAD_DERIVED, "cg.generate_sens_from_model(model)"),
        (
            UNREAD_DERIVED,
            "bngsim.Simulator(model, method='ode', codegen=True, sensitivity_params=['k1'])"
            ".run(t_span=(0, 5), n_points=3)",
        ),
    ],
    ids=[
        "saturable_attach",
        "saturable_run",
        "elementary_sens_rhs",
        "unread_derived_sens_rhs",
        "unread_derived_sens_run",
    ],
)
def test_no_sympy_is_loaded_where_none_runs(tmp_path, text, call):
    """A budget loads sympy where its derivation is about to use it, not where
    the budget is set: a model whose laws all derive natively, and a
    sensitivity RHS with nothing to differentiate, load none, as before."""
    net = tmp_path / "m.net"
    net.write_text(text, encoding="utf-8")
    printed = _fresh(
        f"""
        import os, sys
        os.environ["BNGSIM_CODEGEN_CACHE_DIR"] = {str(tmp_path / "cache")!r}
        import bngsim
        import bngsim._codegen as cg
        model = bngsim.Model.from_net({str(net)!r})
        {call}
        print("sympy" in sys.modules)
        """
    )
    assert printed == "False"
