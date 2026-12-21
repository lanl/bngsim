"""The threshold scope reads each rule-bound parameter's body once (issue #2222).

``_threshold_scope`` admits the rule-bound parameters whose bodies reduce to
arithmetic over parameters, pass after pass until none is added. It rebuilt
the same name sets and scanned every body again on every pass, for every
rule: on a model with 442 such rules that was 45 of a sensitivity run's
128 ms. What it returns is unchanged: the same entries in the same order.
"""

from __future__ import annotations

import math
import re

import bngsim
import bngsim._switch_sensitivity as SW
import pytest

pytest.importorskip("antimony")


def _scope_of(text: str):
    core = bngsim.Model.from_antimony_string(text)._core
    ctx = core.functional_jacobian_context()
    return SW.switch_condition_scope(core, ctx), ctx


def _as_it_was_written(scope, ctx):
    """The loop before the change, kept here as the oracle."""
    exprs = dict(scope.derived_exprs)
    rule_bound = {
        name: body
        for name, body in SW._scan_function_map(ctx).items()
        if name in scope.param_idx and body
    }
    call = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z_]\w*\s*\(")
    resolvable: dict[str, str] = {}
    for _ in range(len(rule_bound) + 1):
        grew = False
        for name, body in rule_bound.items():
            if name in resolvable or call.search(body):
                continue
            idents = {m.group(0) for m in SW._IDENTIFIER.finditer(body)}
            unknown = idents - set(exprs) - set(resolvable)
            if unknown - (set(scope.param_idx) - set(rule_bound)):
                continue
            resolvable[name] = body
            grew = True
        if not grew:
            break
    exprs.update(resolvable)
    primaries = frozenset(scope.primary_names) - set(exprs) - set(rule_bound)
    return list(exprs.items()), primaries


HEAD = "species A; A = 1; k = 0.2; t1 = 2; len = 3\n"
TAIL = "J0: -> A; k*A\nE1: at (time > t3): A = A/2\n"
MODELS = {
    # t3 is written before the rule it reads: admitted on the second pass.
    "a rule over a later rule": "t3 := t2 + len; t2 := t1 + len\n",
    "a chain of five, last first": (
        "t3 := t6 + 1; t6 := t5 + 1; t5 := t4 + 1; t4 := t2 + 1; t2 := t1 + len\n"
    ),
    "a call, a species, and rules over them": (
        "t3 := t2 + len; t2 := t1 + len; tf := floor(t1); ta := A + t1; tb := ta + 1; "
        "tc := tf + t3\n"
    ),
    "the time": "t3 := t1 + len; tt := time + t1; tu := tt + 1\n",
    "no rule": "t3 = 5\n",
}


@pytest.mark.parametrize("name", list(MODELS))
def test_the_scope_is_what_it_was(name):
    scope, ctx = _scope_of(HEAD + MODELS[name] + TAIL)
    got = SW._threshold_scope(scope, ctx)
    exprs, primaries = _as_it_was_written(scope, ctx)
    assert list(got.exprs.items()) == exprs  # the order too
    assert got.primaries == primaries


def test_what_is_admitted_and_what_is_not():
    scope, ctx = _scope_of(HEAD + MODELS["a call, a species, and rules over them"] + TAIL)
    got = SW._threshold_scope(scope, ctx)
    admitted = [n for n in got.exprs if n not in scope.derived_exprs]
    # t2 before t3, which reads it. Not the call, the species' reader, the
    # rule over that reader, or the rule over the call.
    assert admitted == ["t2", "t3"]
    for left_out in ("tf", "ta", "tb", "tc"):
        assert left_out not in got.exprs
        assert left_out not in got.primaries
    assert {"t1", "len", "k"} <= got.primaries


def test_a_call_by_a_settled_name_is_still_a_call(monkeypatch):
    # A body that calls through a name the scope has settled, `k(t1)`, reads
    # nothing it waits on: only the call itself keeps it out.
    scope, ctx = _scope_of(HEAD + MODELS["a rule over a later rule"] + TAIL)
    bodies = dict(SW._scan_function_map(ctx))
    bodies["t2"] = "(k(t1)+len)"
    monkeypatch.setattr(SW, "_scan_function_map", lambda _ctx: bodies)
    got = SW._threshold_scope(scope, ctx)
    assert "t2" not in got.exprs and "t3" not in got.exprs
    exprs, primaries = _as_it_was_written(scope, ctx)
    assert list(got.exprs.items()) == exprs and got.primaries == primaries


def test_a_chain_is_admitted_whole():
    scope, ctx = _scope_of(HEAD + MODELS["a chain of five, last first"] + TAIL)
    got = SW._threshold_scope(scope, ctx)
    assert {"t2", "t4", "t5", "t6", "t3"} <= set(got.exprs)


class _Counting:
    """``_IDENTIFIER`` with its scans counted."""

    def __init__(self, pattern):
        self._pattern = pattern
        self.scans = 0

    def finditer(self, text):
        self.scans += 1
        return self._pattern.finditer(text)

    def __getattr__(self, name):
        return getattr(self._pattern, name)


def test_each_body_is_scanned_once_whatever_the_passes(monkeypatch):
    # 40 rules, each over the one written after it: 40 passes. Scanned on
    # every pass, the bodies were read 40 + 39 + ... + 1 = 820 times.
    n = 40
    rules = "; ".join(f"r{i} := r{i + 1} + 1" for i in range(n - 1)) + f"; r{n - 1} := t1 + len\n"
    text = HEAD + rules + "J0: -> A; k*A\nE1: at (time > r0): A = A/2\n"
    scope, ctx = _scope_of(text)
    counting = _Counting(SW._IDENTIFIER)
    monkeypatch.setattr(SW, "_IDENTIFIER", counting)
    got = SW._threshold_scope(scope, ctx)
    assert {f"r{i}" for i in range(n)} <= set(got.exprs)
    assert counting.scans == n


class _CountingNames(dict):
    """``scope.param_idx`` with its walks counted."""

    walks = 0

    def __iter__(self):
        type(self).walks += 1
        return super().__iter__()


def test_the_parameter_names_are_walked_once_whatever_the_rules(monkeypatch):
    # The sets rebuilt for every rule on every pass were nearly all the cost:
    # set(scope.param_idx) was built 820 times for this chain.
    n = 40
    rules = "; ".join(f"r{i} := r{i + 1} + 1" for i in range(n - 1)) + f"; r{n - 1} := t1 + len\n"
    scope, ctx = _scope_of(HEAD + rules + "J0: -> A; k*A\nE1: at (time > r0): A = A/2\n")
    counted = scope._replace(param_idx=_CountingNames(scope.param_idx))
    _CountingNames.walks = 0
    got = SW._threshold_scope(counted, ctx)
    assert {f"r{i}" for i in range(n)} <= set(got.exprs)
    assert _CountingNames.walks <= 2


def test_the_event_time_column_of_a_rule_over_a_rule_is_unchanged():
    # at (time > t3): A = A/2 + 1, with t3 = t2 + len, t2 = t1 + len: the fire,
    # at 8, moves one for one with t1 and twice with len. With A' = kA,
    # A(15) = e^{15k}/2 + e^{k(15 - t3)}, and dA(15)/dt3 = -k·e^{k(15 - t3)}.
    text = HEAD + MODELS["a rule over a later rule"] + TAIL.replace("A = A/2", "A = A/2 + 1")
    sim = bngsim.Simulator(
        bngsim.Model.from_antimony_string(text), method="ode", sensitivity_params=["t1", "len"]
    )
    r = sim.run(sample_times=[0.0, 15.0], rtol=1e-10, atol=1e-12)
    slope = -0.2 * math.exp(0.2 * 7.0)
    assert r.sensitivities[-1, 0, :] == pytest.approx([slope, 2.0 * slope], rel=1e-7)
