"""A derivation that stays long on one part says so (issue #2333).

The time budgets are asked between steps, so one SymPy call that runs long held a build
with nothing said. ``_long_derivation`` names the part and the way out, and stops nothing.
"""

from __future__ import annotations

import logging
import threading
import time

import bngsim
import numpy as np
import pytest
from bngsim import _codegen as cg
from bngsim import _jacobian as J
from bngsim import _long_derivation as L
from bngsim import _notices

pytest.importorskip("sympy")

NET = """\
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


@pytest.fixture(autouse=True)
def _soon(monkeypatch, tmp_path):
    """Said after 0.2 s, and no derivation served from a cache."""
    monkeypatch.setattr(L, "FIRST_S", 0.2)
    monkeypatch.setattr(cg, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setenv("BNGSIM_JAC_TERMS_CACHE", "0")


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "m.net"
    path.write_text(NET)
    return bngsim.Model.from_net(str(path))


def _said(caplog) -> list[str]:
    return [m for m in (r.getMessage() for r in caplog.records) if m.startswith("Deriving ")]


def _watching() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == "bngsim-derivation"]


def _gone(within: float = 5.0) -> bool:
    end = time.monotonic() + within
    while _watching() and time.monotonic() < end:
        time.sleep(0.01)
    return not _watching()


def _slow(monkeypatch, module, name, seconds=0.5):
    real = getattr(module, name)

    def slow(*args, **kwargs):
        time.sleep(seconds)
        return real(*args, **kwargs)

    monkeypatch.setattr(module, name, slow)


@pytest.mark.parametrize(
    ("module", "slow", "derive", "what", "part", "way_out"),
    [
        (
            J,
            "build_per_observable_terms",
            lambda m: J.attach_functional_jacobian(m._core),
            "the analytical Jacobian",
            "the rate law 'kmax*sin(Atot/Km)'",
            "BNGSIM_ANALYTICAL_FUNCTIONAL_JAC=0",
        ),
        (
            cg,
            "_functional_rate_law_partials",
            lambda m: cg.generate_sens_from_model(m, functional=True),
            "the sensitivity right-hand side",
            "the rate law of reaction 1 (vosc), 'kmax*sin(Atot/Km)'",
            "BNGSIM_NO_FUNCTIONAL_SENS_RHS=1",
        ),
        (
            J,
            "differentiate_expression_output_partials",
            cg._analyze_output_sens,
            "the sensitivities of the model's functions",
            "the function vosc, 'kmax*sin(Atot/Km)'",
            "without sensitivity_params",
        ),
    ],
    ids=["jacobian", "sensitivity", "outputs"],
)
def test_a_long_part_is_named_with_its_way_out(
    module, slow, derive, what, part, way_out, model, monkeypatch, caplog
):
    _slow(monkeypatch, module, slow)
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        derive(model)
    said = _said(caplog)
    assert said, "nothing was said"
    assert said[0].startswith(f"Deriving {what} has spent ")
    assert f" on {part} so far" in said[0]
    assert way_out in said[0]
    assert _gone()


def test_the_settings_it_names_leave_that_derivation_out(tmp_path, monkeypatch, caplog):
    """Each way out is one: with it set, the slow part is not reached."""
    path = tmp_path / "m.net"
    path.write_text(NET)
    _slow(monkeypatch, J, "build_per_observable_terms")
    _slow(monkeypatch, cg, "_functional_rate_law_partials")
    monkeypatch.setenv("BNGSIM_ANALYTICAL_FUNCTIONAL_JAC", "0")
    monkeypatch.setenv("BNGSIM_NO_FUNCTIONAL_SENS_RHS", "1")
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        sim = bngsim.Simulator(
            bngsim.Model.from_net(str(path)), method="ode", sensitivity_params=["Km"]
        )
        sim.run(t_span=(0.0, 1.0), n_points=3)
    assert _said(caplog) == []


def test_a_quick_derivation_says_nothing_and_leaves_no_thread(model, caplog, monkeypatch):
    monkeypatch.setattr(L, "FIRST_S", 30.0)
    started = []
    real = L._Watch.start
    monkeypatch.setattr(L._Watch, "start", lambda self: started.append(1) or real(self))
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        assert cg.generate_sens_from_model(model, functional=True)
    assert started == [1]  # it was watched, by one thread
    assert _said(caplog) == []
    assert _gone()


def test_a_model_that_derives_nothing_starts_no_thread(tmp_path, monkeypatch):
    started = []
    monkeypatch.setattr(L._Watch, "start", lambda self: started.append(1))
    path = tmp_path / "e.net"
    path.write_text(NET.replace("1 1 2 vosc", "1 1 2 kmax"))
    m = bngsim.Model.from_net(str(path))
    assert cg.generate_sens_from_model(m, functional=True)
    assert started == []


def _work(parts):
    @L.watched("the thing", "Leave it.")
    def work():
        for name, seconds in parts:
            with L.part(name):
                time.sleep(seconds)

    return work


def test_it_says_it_again_at_each_doubling(caplog):
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        _work([("one", 1.1)])()
    # Due at 0.2, 0.4 and 0.8 s. A busy machine may run two of them together, or
    # sleep long enough for a fourth and fifth.
    assert 2 <= len(_said(caplog)) <= 5


def test_the_time_is_of_one_part_and_not_of_the_derivation(caplog, monkeypatch):
    monkeypatch.setattr(L, "FIRST_S", 0.6)
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        _work([(f"part {i}", 0.02) for i in range(30)] + [("the long one", 1.2)])()
    said = _said(caplog)
    assert said and all("the long one" in s for s in said)


def test_one_inside_another_is_said_under_its_own_name(caplog):
    inner = _work([("inner part", 0.5)])

    @L.watched("the outer thing", "Or not.")
    def outer():
        with L.part("outer part"):
            inner()
        with L.part("last part"):
            time.sleep(0.5)

    with caplog.at_level(logging.WARNING, logger="bngsim"):
        outer()
    said = _said(caplog)
    assert "the thing has" in said[0] and "inner part" in said[0]
    assert "the outer thing has" in said[-1] and "last part" in said[-1]
    assert _gone()


def test_a_derivation_that_raises_ends_the_watch():
    @L.watched("the thing", "Leave it.")
    def fails():
        with L.part("a part"):
            raise KeyError("x")

    with pytest.raises(KeyError):
        fails()
    assert _gone()
    with L.part("outside any"):  # nothing under way: nothing happens
        pass
    assert not _watching()


def test_it_is_a_notice_of_the_call_that_builds():
    with _notices.collecting() as notes:
        _work([("one", 0.5)])()
    assert {n.code for n in notes} == {"derivation.long_step"}


def test_a_derivation_goes_on_where_no_thread_can_be_started(monkeypatch):
    def refuse(self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", refuse)
    done = []

    @L.watched("the thing", "Leave it.")
    def work():
        with L.part("a part"):
            done.append(1)

    work()
    assert done == [1]


def test_a_long_law_is_quoted_short(caplog):
    @L.watched("the thing", "Leave it.")
    def work():
        with L.part("the rate law", "x+" * 5000):
            time.sleep(0.5)

    with caplog.at_level(logging.WARNING, logger="bngsim"):
        work()
    assert len(_said(caplog)[0]) < 500


def test_what_follows_a_part_is_not_charged_to_it(caplog):
    """The C++ check and the printing of the source follow the last rate law."""

    @L.watched("the thing", "Leave it.")
    def work():
        with L.part("a quick part"):
            pass
        time.sleep(0.5)

    with caplog.at_level(logging.WARNING, logger="bngsim"):
        work()
    assert _said(caplog) == []


ELEMENTARY = NET.replace("1 1 2 vosc", "1 1 2 kd2").replace(
    "end parameters", "    4 kd2    kdeg*2  # ConstantExpression\nend parameters"
)
MICHAELIS_MENTEN = NET.replace("1 1 2 vosc", "1 1,2 2 MM kmax kd2").replace(
    "end parameters", "    4 kd2    kdeg*2  # ConstantExpression\nend parameters"
)


@pytest.mark.parametrize("net", [ELEMENTARY, MICHAELIS_MENTEN], ids=["mass action", "MM"])
def test_a_derived_rate_constant_is_named_and_offered_no_setting(
    net, tmp_path, monkeypatch, caplog
):
    """No setting leaves it out: a mass-action model derives it with each of them set."""
    path = tmp_path / "d.net"
    path.write_text(net)
    m = bngsim.Model.from_net(str(path))
    _slow(monkeypatch, cg, "_derived_param_jacobian_checked")
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        assert cg.generate_sens_from_model(m, functional=True)
    said = _said(caplog)
    assert said and " on the rate constant kd2, 'kdeg*2' so far" in said[0]
    assert "more simply" in said[0] and "BNGSIM_" not in said[0]


@pytest.mark.parametrize(
    ("n_species", "says", "setting"),
    [
        (10, "difference-quotient Jacobian.", True),
        (J._FD_COSTLY_SPECIES, "slow at this model's size", True),
        (J._FD_NONVIABLE_SPECIES, "let it finish", False),
    ],
)
def test_the_way_out_of_the_jacobian_goes_by_the_models_size(n_species, says, setting):
    said = J._jacobian_way_out(n_species)
    assert says in said
    assert ("BNGSIM_ANALYTICAL_FUNCTIONAL_JAC=0" in said) is setting


def test_what_it_says_of_a_model_that_switches_on_the_state_holds(tmp_path, monkeypatch):
    """Without the analytic right-hand side such a model is refused with
    ``switches="live"``, and the default engine's columns are as they were."""
    path = tmp_path / "s.net"
    path.write_text(NET.replace("kmax*sin(Atot/Km)", "if(Atot>Km,kmax*Atot,Km*Atot)"))

    def run(**kwargs):
        sim = bngsim.Simulator(
            bngsim.Model.from_net(str(path)), method="ode", sensitivity_params=["Km"], **kwargs
        )
        res = sim.run(t_span=(0.0, 1.0), n_points=5, rtol=1e-8, atol=1e-10)
        return sim.has_analytic_sens_rhs, np.asarray(res.sensitivities)

    analytic, columns = run()
    run(switches="live")
    monkeypatch.setenv("BNGSIM_NO_FUNCTIONAL_SENS_RHS", "1")
    without, fallback = run()
    assert (analytic, without) == (True, False)
    assert np.abs(columns).max() > 0.1
    np.testing.assert_allclose(fallback, columns, atol=1e-6)
    with pytest.raises(bngsim.SensitivityUnsupportedError):
        run(switches="live")
