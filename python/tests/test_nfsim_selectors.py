"""Regression tests for NFsim reaction-rule selectors (internal#60).

Before the vendored NFsim was bumped to absorb selector enforcement
(base_commit 43f635dd, RuleWorld/nfsim PR #23), a selector-bearing BNGL ran
to a *silently incorrect* trajectory through the NFsim backend because the
vendored source had no selector code at all. These tests pin the post-bump
contract with an analytical oracle so a future stale-vendor refresh that
drops selector handling fails loudly instead of going silently wrong.

Oracle (from RuleWorld/nfsim#63):

    include_reactants(1, A(p~P))   # only phosphorylated A may bind B
    k_phos = 0                     # nothing ever gets phosphorylated
    => AB_total MUST stay exactly 0 if the selector is enforced
    => AB_total grows (A+B bind freely) if the selector is ignored

The ungated control (no selector) binds freely, proving the gated == 0 is the
selector doing its job rather than the model being trivially unable to bind.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import bngsim
import numpy as np
import pytest


def _has_nfsim() -> bool:
    return getattr(bngsim, "HAS_NFSIM", False)


pytestmark = pytest.mark.skipif(
    not _has_nfsim(),
    reason="NFsim not compiled in",
)


def _nfsim_data(data_dir: Path) -> Path:
    return data_dir / "nfsim"


def _run_ab_total(
    xml_path: Path, *, t_end: float = 20.0, n_points: int = 21, seed: int = 7
) -> np.ndarray:
    """Run an NFsim XML and return the AB_total observable trajectory."""
    with bngsim.NfsimSession(str(xml_path)) as nf:
        nf.initialize(seed=seed)
        result = nf.simulate(0.0, t_end, n_points=n_points)
    names = list(result.observable_names)
    obs = np.asarray(result.observables)
    return obs[:, names.index("AB_total")]


class TestReactantSelectors:
    """include_/exclude_reactants must gate the binding rule."""

    @pytest.mark.parametrize(
        "fixture",
        ["include_reactants_gate", "exclude_reactants_gate"],
    )
    def test_gated_binding_stays_zero(self, data_dir: Path, fixture: str):
        """With k_phos=0 no A qualifies, so an enforced selector keeps AB_total==0.

        A regression that drops selector enforcement lets A(s,p~U) bind B(s)
        freely and AB_total grows away from 0 — this assertion catches it.
        """
        ab = _run_ab_total(_nfsim_data(data_dir) / f"{fixture}.xml")
        assert np.all(ab == 0.0), (
            f"{fixture}: selector not enforced — AB_total reached {ab.max()} "
            f"(expected 0 for all time). Vendored NFsim may have lost selector "
            f"handling (see internal#60 / RuleWorld/nfsim#63)."
        )

    def test_ungated_control_binds(self, data_dir: Path):
        """Same kinetics without the selector: A binds B freely, AB_total > 0.

        This is the control proving the gated cases' AB_total==0 is the
        selector working, not the model being incapable of binding.
        """
        ab = _run_ab_total(_nfsim_data(data_dir) / "include_reactants_ungated.xml")
        assert ab.max() > 0.0, (
            "ungated control produced no binding — fixture is degenerate, so "
            "the gated == 0 oracle would be meaningless."
        )


class TestSelectorSessionLifetime:
    """Two selector-bearing sessions in one process must not double-free.

    The selector cleanup in TransformationSet::~TransformationSet deleted the
    readPattern-generated TemplateMolecules, which MoleculeType already frees on
    System teardown (system.cpp:169). That double-free crashed (SIGABRT/SIGSEGV)
    intermittently on a single selector session and deterministically (12/12)
    once two selector-bearing sessions shared a process — which is exactly what
    PyBNF fitting does. Fixed in the vendored NFsim by not deleting them here.

    A regression re-introducing the delete crashes the interpreter on the second
    iteration, failing this test (and the suite) loudly. See internal#60.
    """

    def test_two_selector_sessions_same_process(self, data_dir: Path):
        nfsim = _nfsim_data(data_dir)
        for fixture in ("include_reactants_gate", "exclude_reactants_gate"):
            ab = _run_ab_total(nfsim / f"{fixture}.xml")
            assert np.all(ab == 0.0)


K, T, SEEDS = 0.3, 2.0, 200
SESSIONS = [
    pytest.param("NfsimSession", id="nf"),
    pytest.param(
        "RuleMonkeySession",
        id="rm",
        marks=pytest.mark.skipif(
            not getattr(bngsim, "HAS_RULEMONKEY", False), reason="RuleMonkey not compiled in"
        ),
    ),
]


class TestProductSelectors:
    """include_/exclude_products are tested on what a firing would make.

    NFsim before v2.0.3 did not test them, and bngsim's stopped the load. In
    ``product_filters.bngl`` each group of molecules has a rule of another kind
    whose filter lets one half react and no other: a state change, a bond broken
    or made, a molecule deleted or created, on the product itself, on the second
    product and on a partner the rule leaves bound. Each molecule reacts on its
    own at k, so 30 (1 - exp(-k t)) of the 30 have reacted at t, and G's ten
    make k t each.
    """

    @pytest.mark.parametrize("session", SESSIONS)
    def test_a_product_filter_decides_which_molecules_react(self, data_dir: Path, session: str):
        xml = str(_nfsim_data(data_dir) / "product_filters.xml")
        totals: dict[str, float] = {}
        for seed in range(1, SEEDS + 1):
            with getattr(bngsim, session)(xml) as nf:
                nf.initialize(seed=seed)
                nf.step_to(T)
                for name, value in zip(
                    nf.get_observable_names(), nf.get_observable_values(), strict=True
                ):
                    totals[name] = totals.get(name, 0.0) + value
        reacted = {name: totals.pop(name) for name in ("A1", "C1", "D1", "E1", "F1")}
        made = totals.pop("G1")
        # What is left is what each filter forbids.
        assert totals == dict.fromkeys(("A0", "B0", "C0", "D0", "E0", "F0"), 0.0)
        p = 1 - math.exp(-K * T)
        n = 30 * SEEDS
        for name, value in reacted.items():
            assert value == pytest.approx(n * p, abs=5 * math.sqrt(n * p * (1 - p))), name
        mean = 10 * SEEDS * K * T
        assert made == pytest.approx(mean, abs=5 * math.sqrt(mean))


_REACTANT_FILTERS = ("IncludeReactants", "ExcludeReactants")
_PRODUCT_FILTERS = ("IncludeProducts", "ExcludeProducts")


def _with_law_and_filter(data_dir: Path, tmp_path: Path, law: str, filter_: str) -> str:
    """``include_reactants_gate.xml`` with its binding rule's rate law and the
    kind of its filter replaced."""
    text = (_nfsim_data(data_dir) / "include_reactants_gate.xml").read_text(encoding="utf-8")
    side = "PP1" if "Products" in filter_ else "RP1"
    for pattern, new in (
        (r'<RateLaw id="RR1_RateLaw".*?</RateLaw>', law),
        (r'<ListOfIncludeReactants id="RR1_RP1">', f'<ListOf{filter_} id="RR1_{side}">'),
        (r"</ListOfIncludeReactants>", f"</ListOf{filter_}>"),
    ):
        text, n = re.subn(pattern, new, text, flags=re.S)
        assert n == 1, pattern
    path = tmp_path / "filtered.xml"
    path.write_text(text, encoding="utf-8")
    return str(path)


def _named_r_and_d(path: Path) -> None:
    """Name the model in *path* as BNG2.pl does one read from ``r&d.bngl``."""
    text, n = re.subn(r'<model id="[^"]*"', '<model id="r&d"', path.read_text("utf-8"))
    assert n == 1
    path.write_text(text, encoding="utf-8")


def _law(kind: str, *constants: float, total: int = 0) -> str:
    values = "".join(f'<RateConstant value="{c}"/>' for c in constants)
    return (
        f'<RateLaw id="L" type="{kind}" totalrate="{total}">'
        f"<ListOfRateConstants>{values}</ListOfRateConstants></RateLaw>"
    )


_MM = _law("MM", 1, 50)
_TOTAL = _law("Ele", 6, total=1)
_ARRHENIUS = _law("Arrhenius", 0.5, 1)


class TestFiltersARateLawCannotCarry:
    """An engine drops a firing a filter excludes, which is the network's rate
    only where the rate is proportional to the reactants. A Michaelis-Menten law
    saturates on what the filter excludes too, and a TotalRate rule runs below
    the rate it states, unless the engine picks reactants that pass, as NFsim
    does for reactant filters. NFsim leaves a product filter off an energy rule."""

    @pytest.mark.parametrize("filter_", _REACTANT_FILTERS + _PRODUCT_FILTERS)
    @pytest.mark.parametrize("law", [_MM, _TOTAL], ids=["mm", "total_rate"])
    @pytest.mark.parametrize("session", SESSIONS)
    def test_a_filter_on_a_rate_not_proportional_to_the_counts(
        self, data_dir: Path, tmp_path: Path, session: str, law: str, filter_: str
    ):
        xml = _with_law_and_filter(data_dir, tmp_path, law, filter_)
        load = getattr(bngsim, session)
        if (session, law) == ("NfsimSession", _TOTAL) and filter_ in _REACTANT_FILTERS:
            # NFsim picks an A its filter lets react, so the rule keeps the rate
            # of 6 it states with half of the A excluded.
            bound = 0.0
            for seed in range(1, SEEDS + 1):
                with load(xml) as nf:
                    nf.initialize(seed=seed)
                    nf.add_species("A(s,p~P)", 100)
                    nf.step_to(T)
                    bound += nf.get_observable_values()[0]
            mean = SEEDS * 6 * T
            assert bound == pytest.approx(mean, abs=5 * math.sqrt(mean))
            return
        named = "a Michaelis-Menten rule: '_R1'" if law is _MM else "a TotalRate rule: '_R1'"
        with pytest.raises(bngsim.ModelError, match=named) as refused:
            load(xml)
        # A network runs a TotalRate law as an ordinary rate constant.
        assert ("method='ssa'" in str(refused.value)) is (law is _MM)

    @pytest.mark.parametrize("filter_", _PRODUCT_FILTERS)
    def test_nfsim_refuses_a_product_filter_on_an_energy_rule(
        self, data_dir: Path, tmp_path: Path, filter_: str
    ):
        """NFsim v2.0.3 runs it as if the filter were not there: 39.4 bonds where
        the network has 22.2."""
        xml = _with_law_and_filter(data_dir, tmp_path, _ARRHENIUS, filter_)
        with pytest.raises(bngsim.ModelError, match=r"an Arrhenius \(energy\) rule: '_R1'"):
            bngsim.NfsimSession(xml)

    @pytest.mark.parametrize("law", [_MM, _TOTAL, _ARRHENIUS], ids=["mm", "total", "energy"])
    def test_a_file_python_cannot_parse_is_checked_too(
        self, data_dir: Path, tmp_path: Path, law: str
    ):
        """BNG2.pl writes the model's file name into the XML unescaped, and NFsim
        reads ``<model id="r&d">``, so it would run the rule at the wrong rate."""
        path = Path(_with_law_and_filter(data_dir, tmp_path, law, "ExcludeProducts"))
        _named_r_and_d(path)
        with pytest.raises(bngsim.ModelError, match="filter on a.* rule: '_R1'"):
            bngsim.NfsimSession(str(path))

    @pytest.mark.parametrize("method", ["nf", "rm"])
    def test_the_simulator_refuses_it_too(self, data_dir: Path, tmp_path: Path, method: str):
        if method == "rm" and not getattr(bngsim, "HAS_RULEMONKEY", False):
            pytest.skip("RuleMonkey not compiled in")
        xml = _with_law_and_filter(data_dir, tmp_path, _MM, "ExcludeReactants")
        model = bngsim.Model.from_net(str(data_dir / "simple_decay.net"))
        with pytest.raises(bngsim.ModelError, match="a Michaelis-Menten rule: '_R1'"):
            bngsim.Simulator(model, method=method, xml_path=xml)
