"""PSA takes its rates as exact SSA does, and does its own work only where a
reaction is, or can become, scaled (issue #1949)."""

import bngsim
import numpy as np
import pytest

# Every shape the leap reads: a synthesis, a reaction whose only large species
# is its product, a dimerization, and species that pass 2 N_c both ways.
GROWTH = """begin parameters
  1 kin 400
  2 kout 2
  3 kon 0.004
  4 koff 0.5
  5 kcat 3
end parameters
begin species
  1 A() 0
  2 B() 30
  3 D() 0
  4 E() 4
end species
begin reactions
  1 0 1 kin
  2 1 2 kout
  3 2 0 koff
  4 1,1 3 kon
  5 3 1,1 koff
  6 4 2,4 kcat
  7 4 4,1 kcat
end reactions
begin groups
  1 Btot 2
end groups
"""

# The same with a rate that reads a function.
HILL = GROWTH.replace(
    "begin species",
    "begin functions\n  1 up() 0.5*kin*(0.05+Btot^2/(900+Btot^2))\nend functions\nbegin species",
).replace("  1 0 1 kin\n", "  1 0 1 up\n")


def _model(tmp_path, text):
    path = tmp_path / "m.net"
    path.write_text(text)
    return bngsim.Model.from_net(path)


def _run(model, method="psa", codegen=False, seed=1, t_end=6.0, **kw):
    model.reset()
    poplevel = {"poplevel": kw.pop("poplevel")} if method == "psa" else {}
    sim = bngsim.Simulator(model, method=method, codegen=codegen, **poplevel)
    return sim, sim.run(t_span=(0.0, t_end), n_points=7, seed=seed, **kw)


@pytest.mark.parametrize("text", [GROWTH, HILL], ids=["mass_action", "functional"])
def test_psa_that_scales_nothing_is_exact_ssa_to_the_last_bit(text, tmp_path):
    model = _model(tmp_path, text)
    for seed in (1, 2, 3):
        _, exact = _run(model, "ssa", seed=seed, output_step_interval=1)
        _, psa = _run(model, poplevel=1e9, seed=seed, output_step_interval=1)
        assert exact.solver_stats["n_steps"] > 1000
        np.testing.assert_array_equal(np.asarray(psa.time), np.asarray(exact.time))
        np.testing.assert_array_equal(np.asarray(psa.species), np.asarray(exact.species))


def _leap(counts, n_c):
    return max(1.0, np.floor(min(counts) / n_c))


# At 95, A (about 200) passes 2 N_c both ways, and the leap of the reaction
# that only makes it goes between 1 and 2.
@pytest.mark.parametrize("n_c", [3.0, 20.0, 95.0, 1e9])
def test_each_firing_takes_the_leap_of_the_state_before_it(n_c, tmp_path):
    """Read from a row per firing: the leap is floor(min(n) / N_c) over what the
    reaction takes and makes, at the state it fires from, and the diagnostics
    are the integrals of the same leaps over the same dwells."""
    model = _model(tmp_path, GROWTH)
    _, res = _run(model, poplevel=n_c, output_step_interval=1)
    t, x = np.asarray(res.time), np.asarray(res.species)
    # (species read by the leap, net change, rate) per reaction, as written above.
    rxns = [
        ((0,), (1, 0, 0, 0), lambda a, b, d, e: 400.0),
        ((0, 1), (-1, 1, 0, 0), lambda a, b, d, e: 2 * a),
        ((1,), (0, -1, 0, 0), lambda a, b, d, e: 0.5 * b),
        ((0, 2), (-2, 0, 1, 0), lambda a, b, d, e: 0.004 * a * (a - 1)),
        ((2, 0), (2, 0, -1, 0), lambda a, b, d, e: 0.5 * d),
        ((3, 1), (0, 1, 0, 0), lambda a, b, d, e: 3 * e),
        ((3, 0), (1, 0, 0, 0), lambda a, b, d, e: 3 * e),
    ]
    exact = scaled = 0.0
    peak, leaps = 0.0, set()
    for k in range(len(t)):
        rates = [max(0.0, rate(*x[k])) for _, _, rate in rxns]
        ms = [
            _leap(x[k][list(s)], n_c) if a > 0 else 1.0
            for (s, _, _), a in zip(rxns, rates, strict=False)
        ]
        peak = max(
            [peak]
            + [x[k][i] for (s, _, _), a in zip(rxns, rates, strict=False) if a > 0 for i in s]
        )
        if k + 1 == len(t):
            break
        dt = t[k + 1] - t[k]
        exact += dt * sum(rates)
        scaled += dt * sum(a / m for a, m in zip(rates, ms, strict=False))
        step = x[k + 1] - x[k]
        if step.any():
            allowed = [
                m * np.array(d) for (_, d, _), a, m in zip(rxns, rates, ms, strict=False) if a > 0
            ]
            assert any(np.array_equal(step, d) for d in allowed), (k, x[k], step)
            leaps.add(float(np.abs(step).max()))
    diag = res.psa_diagnostics
    assert (diag["speedup"] > 1.001) == (n_c < 1e9), leaps
    assert diag["speedup"] == pytest.approx(exact / scaled, rel=1e-9)
    assert diag["peak_population"] == peak


@pytest.mark.parametrize("n_c", [5.0, 40.0])
def test_the_compiled_rates_give_the_interpreted_psa_run(n_c, tmp_path, monkeypatch):
    """A model whose rates read a function gets the compiled library under PSA
    too; a mass-action one has the engine's table and builds nothing."""
    monkeypatch.setenv("BNGSIM_SSA_SELECT", "fenwick")  # one order of summing
    model = _model(tmp_path, HILL)
    _, want = _run(model, poplevel=n_c)
    sim, got = _run(model, poplevel=n_c, codegen=None)
    assert want.ssa_diagnostics["propensity_backend"] == "interpreted"
    if not sim._ssa_propensity_lib:
        pytest.skip("no C compiler: the library cannot be built here")
    assert got.ssa_diagnostics["propensity_backend"] == "cc"
    assert want.psa_diagnostics["speedup"] > 1.1
    np.testing.assert_array_equal(np.asarray(got.species), np.asarray(want.species))

    sim, res = _run(_model(tmp_path, GROWTH), poplevel=n_c, codegen=None)
    assert sim._ssa_propensity_lib == ""
    assert res.ssa_diagnostics["propensity_backend"] == "interpreted"
    assert sim._sim.rate_table_size() == 7


def test_the_table_gives_the_psa_run_without_it(tmp_path, monkeypatch):
    model = _model(tmp_path, GROWTH)
    sim, got = _run(model, poplevel=10.0)
    assert sim._sim.rate_table_size() == 7
    monkeypatch.setenv("BNGSIM_SSA_NO_RATE_TABLE", "1")
    sim, want = _run(model, poplevel=10.0)
    assert sim._sim.rate_table_size() == 0
    np.testing.assert_array_equal(np.asarray(got.species), np.asarray(want.species))
    assert got.psa_diagnostics["speedup"] == want.psa_diagnostics["speedup"] > 1.5


@pytest.mark.parametrize("codegen", [None, False], ids=["compiled", "interpreted"])
@pytest.mark.parametrize(
    ("text", "name", "value", "most"),
    [(GROWTH, "kout", 40.0, 0.3), (HILL, "kout", 40.0, 0.3), (HILL, "kin", 1.0, 0.3)],
    ids=["mass_action", "beside_a_functional", "in_a_functional"],
)
def test_a_rate_constant_a_stop_callback_sets_holds_from_there(
    text, name, value, most, codegen, tmp_path
):
    """The table and the library read the parameters as they stood at the start;
    PSA reads them as they stand, as it did through the interpreter."""
    model = _model(tmp_path, text)
    times = bngsim._bngsim_core.TimeSpec()
    times.t_start, times.t_end, times.n_points = 0.0, 8.0, 9

    def tail(change):
        model.reset()
        model.set_param("kout", 2.0)
        model.set_param("kin", 400.0)

        def stop(k, *_):
            if change and k == 2:
                model._core.set_param(name, value)
            return False

        sim = bngsim.Simulator(model, method="psa", poplevel=5.0, codegen=codegen)
        if codegen is None and "begin functions" in text and not sim._ssa_propensity_lib:
            pytest.skip("no C compiler: the library cannot be built here")
        res = sim._sim.run_psa(times, 3, 5.0, stop=stop)
        return np.asarray(res.species_data).reshape(9, -1)[4:, 0].mean()

    kept, moved = tail(False), tail(True)
    assert moved < most * kept, (kept, moved)


def test_the_peak_counts_a_species_that_is_only_made(tmp_path):
    """X passes no threshold and no rate reads it, so nothing but the peak does."""
    text = GROWTH.split("begin species")[0] + (
        "begin species\n  1 X() 0\nend species\nbegin reactions\n  1 0 1 kin\nend reactions\n"
    )
    _, res = _run(_model(tmp_path, text), poplevel=1e9)
    made = res.solver_stats["n_steps"]
    assert made > 1000
    assert res.psa_diagnostics["peak_population"] == made


def test_a_leap_an_event_raised_comes_down_again():
    """An event puts X at 2 N_c, where making it leaps by 2. The next firing
    takes X below, and from there every firing is of one molecule."""
    pytest.importorskip("antimony")
    model = bngsim.Model.from_antimony_string(
        "species S = 1000, X = 0; J1: S => S + X; 0.005*S; J2: X => ; X; E1: at time > 5: X = 40;"
    )
    sim = bngsim.Simulator(model, method="psa", poplevel=20.0, codegen=False)
    res = sim.run(t_span=(0.0, 30.0), n_points=4, seed=1, output_step_interval=1)
    t = np.asarray(res.time)
    x = np.asarray(res.species)[:, list(res.species_names).index("X")]
    assert x.max() >= 38
    below = (x[:-1] < 40) & (t[1:] > 5.0) & (x[1:] < 38)
    assert below.sum() > 50
    assert np.abs(np.diff(x))[below].max() == 1
