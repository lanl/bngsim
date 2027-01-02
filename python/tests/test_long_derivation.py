"""A derivation that stays long on one part says so (issue #2333).

The time budgets are asked between steps, so one SymPy call that runs long held a build
with nothing said. ``_long_derivation`` names the part and the way out, and stops nothing.
"""

from __future__ import annotations

import logging
import threading
import time

import bngsim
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
            "the function vosc",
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
            L.at(name)
            time.sleep(seconds)

    return work


def test_it_says_it_again_at_each_doubling(caplog):
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        _work([("one", 1.1)])()
    # Due at 0.2, 0.4 and 0.8 s; a busy machine may run two of them together.
    assert 2 <= len(_said(caplog)) <= 3


def test_the_time_is_of_one_part_and_not_of_the_derivation(caplog):
    with caplog.at_level(logging.WARNING, logger="bngsim"):
        _work([(f"part {i}", 0.02) for i in range(30)] + [("the long one", 0.5)])()
    said = _said(caplog)
    assert said and all("the long one" in s for s in said)


def test_one_inside_another_is_said_under_its_own_name(caplog):
    inner = _work([("inner part", 0.5)])

    @L.watched("the outer thing", "Or not.")
    def outer():
        L.at("outer part")
        inner()
        L.at("last part")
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
        L.at("a part")
        raise KeyError("x")

    with pytest.raises(KeyError):
        fails()
    assert _gone()
    L.at("outside any")  # nothing under way: nothing happens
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
        L.at("a part")
        done.append(1)

    work()
    assert done == [1]


def test_a_long_law_is_quoted_short(caplog):
    @L.watched("the thing", "Leave it.")
    def work():
        L.at("the rate law", "x+" * 5000)
        time.sleep(0.5)

    with caplog.at_level(logging.WARNING, logger="bngsim"):
        work()
    assert len(_said(caplog)[0]) < 500
