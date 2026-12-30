"""SBML distrib draws in event assignments (issue #2351).

An event assignment may call the twelve functions of the SBML Level 3
Distributions package, `distrib_normal(mean, stdev)` and the others, each
drawing from the stream a run keeps for its events. Everywhere else a draw is
refused, and so are sensitivities of a model with one.

Oracles:

* the distributions themselves, from scipy.stats, an implementation that shares
  nothing with the engine's: each sample's empirical CDF at the distribution's
  quartiles lies within five binomial standard errors of the exact CDF (a false
  failure rate of about 6e-7 per check), and its mean within five standard
  errors of the exact mean where the variance is finite;
* exact values where a distribution has one: a zero standard deviation, a
  probability of 0 or 1, bounds that hold one whole number;
* metamorphic relations: one-argument cauchy and laplace are the two-argument
  forms at location 0; a draw added to a model leaves the reaction stream, and
  so the SSA trajectory of everything else, as it was; equal seeds give equal
  draws, on a clone too;
* the refusals, by the error each site raises.
"""

from __future__ import annotations

import math
import warnings

import bngsim
import numpy as np
import pytest
from bngsim._seed import derived_seeds

scipy_stats = pytest.importorskip("scipy.stats")

K = 10  # species one firing assigns, each its own draw
M = 400  # firings in one run: K * M = 4000 draws

STOCHASTIC = [
    pytest.param("ssa", {}, id="ssa"),
    pytest.param("psa", {"poplevel": 10.0}, id="psa"),
]
METHODS = [pytest.param("ode", {}, id="ode"), *STOCHASTIC]


def _run(model, method="ode", kw=None, **run_kw):
    with warnings.catch_warnings():
        # A continuous draw assigned to an SSA count is not a whole number.
        warnings.simplefilter("ignore", bngsim.SsaRoundingWarning)
        sim = bngsim.Simulator(model, method=method, **(kw or {}))
        return sim.run(start="initial", **run_kw)


def _species(result, name):
    names = list(result.species_names)
    return np.asarray(result.species)[:, names.index(name)]


def _one_draw_model(assign, *, extra_events=()):
    """A at 100 decays; at t = 1 an event sets y to `assign`."""
    b = bngsim.ModelBuilder()
    b.add_parameter("k", 0.1)
    b.add_species("A", 100.0)
    b.add_species("y", 0.0)
    b.add_reaction(["A"], [], rate="k")
    b.add_event("time() >= 1", {"y": assign}, name="E")
    for i, (trigger, assignments) in enumerate(extra_events):
        b.add_event(trigger, assignments, name=f"X{i}")
    return b.build()


def _draw(assign, method="ode", kw=None, seed=None):
    r = _run(_one_draw_model(assign), method, kw, t_span=(0.0, 2.0), n_points=3, seed=seed)
    return float(_species(r, "y")[-1])


def _sample(assign):
    """K * M draws of `assign` from one ODE run: a clock species rises at rate
    1 and an event resets it each time it reaches 1, assigning K species a draw
    each. The sample at t = j + 0.5 holds the draws of the firing at t = j."""
    b = bngsim.ModelBuilder()
    b.add_species("clk", 0.0)
    for i in range(K):
        b.add_species(f"y{i}", 0.0)
    b.add_reaction([], ["clk"], rate="1")
    b.add_event("clk >= 1", {"clk": "0", **{f"y{i}": assign for i in range(K)}}, name="E")
    r = _run(
        b.build(),
        t_span=(0.0, M + 0.75),
        sample_times=[j + 0.5 for j in range(1, M + 1)],
        seed=11,
    )
    draws = np.stack([_species(r, f"y{i}") for i in range(K)], axis=1)
    assert draws.shape == (M, K)
    return draws.ravel()


# (assignment, the scipy distribution it draws from)
DISTRIBUTIONS = [
    ("distrib_normal(2, 3)", scipy_stats.norm(loc=2, scale=3)),
    ("distrib_uniform(-1, 3)", scipy_stats.uniform(loc=-1, scale=4)),
    ("distrib_bernoulli(0.3)", scipy_stats.bernoulli(0.3)),
    ("distrib_binomial(20, 0.3)", scipy_stats.binom(20, 0.3)),
    # Past 64 trials the count is split by beta draws (Knuth's recursion).
    ("distrib_binomial(1000, 0.3)", scipy_stats.binom(1000, 0.3)),
    ("distrib_binomial(100000, 0.97)", scipy_stats.binom(100000, 0.97)),
    ("distrib_cauchy(1, 2)", scipy_stats.cauchy(loc=1, scale=2)),
    ("distrib_chisquare(4)", scipy_stats.chi2(4)),
    # SBML's exponential takes a rate; scipy's a scale, its inverse.
    ("distrib_exponential(2)", scipy_stats.expon(scale=0.5)),
    ("distrib_gamma(3, 2)", scipy_stats.gamma(a=3, scale=2)),
    ("distrib_laplace(1, 2)", scipy_stats.laplace(loc=1, scale=2)),
    # mean and stdev of the underlying normal: exp(N(0.5, 0.4)).
    ("distrib_lognormal(0.5, 0.4)", scipy_stats.lognorm(s=0.4, scale=math.exp(0.5))),
    ("distrib_poisson(4)", scipy_stats.poisson(4)),
    ("distrib_rayleigh(2)", scipy_stats.rayleigh(scale=2)),
]


def _assert_cdf_matches(draws, cdf, points):
    n = draws.size
    for x in points:
        f = float(cdf(x))
        se = math.sqrt(f * (1.0 - f) / n)
        got = float(np.mean(draws <= x))
        # Five standard errors: a false failure about once in 1.7 million.
        assert abs(got - f) <= 5.0 * se + 1e-12, (x, got, f)


@pytest.mark.parametrize(("assign", "dist"), DISTRIBUTIONS, ids=[d[0] for d in DISTRIBUTIONS])
def test_each_draw_follows_its_distribution(assign, dist):
    draws = _sample(assign)
    assert draws.size == K * M
    _assert_cdf_matches(draws, dist.cdf, dist.ppf([0.25, 0.5, 0.75]))
    mean, var = dist.stats(moments="mv")
    if np.isfinite(var):
        se = math.sqrt(float(var) / draws.size)
        assert abs(float(np.mean(draws)) - float(mean)) <= 5.0 * se


def _truncated_cdf(dist, lo, hi):
    lo_mass, hi_mass = dist.cdf(lo), dist.cdf(hi)
    return lambda x: (np.clip(dist.cdf(x), lo_mass, hi_mass) - lo_mass) / (hi_mass - lo_mass)


@pytest.mark.parametrize(
    ("assign", "dist", "lo", "hi", "discrete"),
    [
        # A half-normal: min inclusive, max infinite.
        ("distrib_normal(0, 1, 0, INF)", scipy_stats.norm(), 0.0, math.inf, False),
        ("distrib_exponential(1, 1, 3)", scipy_stats.expon(), 1.0, 3.0, False),
        ("distrib_gamma(2, 1, 1, 4)", scipy_stats.gamma(a=2), 1.0, 4.0, False),
        # Discrete: max inclusive, so 6 is drawn.
        ("distrib_poisson(4, 2, 6)", scipy_stats.poisson(4), 2, 6, True),
        ("distrib_binomial(20, 0.3, 4, 8)", scipy_stats.binom(20, 0.3), 4, 8, True),
    ],
)
def test_a_truncated_draw_keeps_to_its_bounds(assign, dist, lo, hi, discrete):
    draws = _sample(assign.replace("INF", "1e308*10"))
    if discrete:
        assert draws.min() == lo and draws.max() == hi  # both bounds inclusive
        assert np.all(draws == np.round(draws))
        # The conditional CDF on {lo..hi}: lo - 1 is below the support.
        cdf = _truncated_cdf(dist, lo - 1, hi)
        points = range(lo, hi)
    else:
        assert draws.min() >= lo and draws.max() < hi
        cdf = _truncated_cdf(dist, lo, hi)
        # The truncated distribution's own quartiles.
        lo_mass, hi_mass = dist.cdf(lo), dist.cdf(hi)
        points = dist.ppf(lo_mass + np.array([0.25, 0.5, 0.75]) * (hi_mass - lo_mass))
    _assert_cdf_matches(draws, cdf, points)


@pytest.mark.parametrize(
    ("assign", "want"),
    [
        ("distrib_normal(5, 0)", 5.0),
        ("distrib_uniform(2, 2)", 2.0),
        ("distrib_bernoulli(0)", 0.0),
        ("distrib_bernoulli(1)", 1.0),
        ("distrib_binomial(7, 1)", 7.0),
        ("distrib_binomial(7, 0)", 0.0),
        ("distrib_poisson(0)", 0.0),
        # Bounds that hold one whole number, inclusive at both ends.
        ("distrib_poisson(3, 2, 2)", 2.0),
        ("distrib_binomial(10, 0.5, 5, 5)", 5.0),
    ],
)
def test_a_draw_with_one_possible_value_is_that_value(assign, want):
    for seed in (1, 2):
        assert _draw(assign, seed=seed) == want


def test_a_lognormal_with_no_spread_is_exp_of_its_mean():
    # exp(1) by the engine's libm and by Python's: both within an ulp of e.
    assert _draw("distrib_lognormal(1, 0)") == pytest.approx(math.e, rel=4e-16)


@pytest.mark.parametrize("name", ["cauchy", "laplace"])
def test_one_argument_is_the_scale_at_location_zero(name):
    for seed in (1, 2, 3):
        one = _draw(f"distrib_{name}(2.5)", seed=seed)
        two = _draw(f"distrib_{name}(0, 2.5)", seed=seed)
        assert one == two  # the same stream, the same draw
    assert _draw(f"distrib_{name}(2.5)", seed=1) != _draw(f"distrib_{name}(1, 2.5)", seed=1)


@pytest.mark.parametrize(("method", "kw"), METHODS)
def test_equal_seeds_give_equal_draws(method, kw):
    a = _draw("distrib_normal(50, 5)", method, kw, seed=7)
    b = _draw("distrib_normal(50, 5)", method, kw, seed=7)
    c = _draw("distrib_normal(50, 5)", method, kw, seed=8)
    assert a == b
    assert a != c


def test_an_ode_run_without_a_seed_draws_the_same_each_time():
    """ODE's event stream has a fixed default seed, as for its ties."""
    assert _draw("distrib_normal(50, 5)") == _draw("distrib_normal(50, 5)")


def _clock_model():
    """clk rises at rate k = 1; an event resets it at 1 and assigns y a draw,
    so y holds the draw of the last firing, at t = 1, 2, 3, ..."""
    b = bngsim.ModelBuilder()
    b.add_parameter("k", 1.0)
    b.add_species("clk", 0.0)
    b.add_species("y", 0.0)
    b.add_reaction([], ["clk"], rate="k")
    b.add_event("clk >= 1", {"clk": "0", "y": "distrib_normal(0, 1)"}, name="E")
    return b.build()


def _y(result):
    return float(_species(result, "y")[-1])


def _stepped(model, steps=6):
    sim = bngsim.Simulator(model, method="ode")
    return [_y(sim.run_until(j + 0.5, n_points=2)) for j in range(1, steps + 1)]


def test_a_stepped_ode_run_draws_anew_at_each_step():
    """Oracle: six normal draws are pairwise distinct with probability 1; the
    same steps of a fresh model repeat them (the default seed, then each
    step's seed derived from the last). One stream restarted at each step
    gave the first draw six times."""
    got = _stepped(_clock_model())
    assert len(set(got)) == len(got)
    assert _stepped(_clock_model()) == got


def test_start_initial_starts_the_ode_stream_again():
    sim = bngsim.Simulator(_clock_model(), method="ode")
    first = _y(sim.run(start="initial", t_span=(0.0, 1.5), n_points=2))
    leg = _y(sim.run(start="live", t_span=(1.5, 2.5), n_points=2))
    again = _y(sim.run(start="initial", t_span=(0.0, 1.5), n_points=2))
    assert leg != first
    assert again == first


def test_an_ode_batch_seeds_each_point_from_its_seed():
    """Row 0's seed is the batch's own (as for SSA), so it repeats run() with
    that seed; the other rows draw their own numbers. Without a seed every row
    uses run()'s default."""
    m = _clock_model()
    sim = bngsim.Simulator(m, method="ode")
    batch = sim.run_batch(t_span=(0.0, 1.5), n_points=2, params=[{"k": 1.0}] * 3, seed=4)
    rows = [_y(r) for r in batch]
    # Each row reports the seed its stream took, as a stochastic row does.
    assert [r.seed for r in batch] == list(derived_seeds(4, 3))
    alone = _y(
        bngsim.Simulator(m, method="ode").run(
            start="initial", t_span=(0.0, 1.5), n_points=2, seed=4
        )
    )
    assert rows[0] == alone
    assert len(set(rows)) == 3
    m.reset()  # the run above left the model off its initial state
    unseeded = [
        _y(r) for r in sim.run_batch(t_span=(0.0, 1.5), n_points=2, params=[{"k": 1.0}] * 2)
    ]
    default = _y(
        bngsim.Simulator(m, method="ode").run(start="initial", t_span=(0.0, 1.5), n_points=2)
    )
    assert unseeded == [default, default]


def test_an_ode_parameter_scan_draws_by_its_seed():
    m = _clock_model()
    sim = bngsim.Simulator(m, method="ode")

    def scan(seed):
        rs = sim.parameter_scan("k", [1.0, 1.0, 1.0], t_span=(0.0, 1.5), n_points=2, seed=seed)
        return [_y(r) for r in rs]

    assert len(set(scan(4))) == 3
    assert scan(4) == scan(4)
    assert scan(4) != scan(5)


def _ties():
    """No draw: at t = 1..6 two events tie, x = 2*x and x = x + 1, so x at the
    end depends on the order the event stream picks for each tie."""
    b = bngsim.ModelBuilder()
    b.add_parameter("k", 1.0)
    b.add_species("x", 1.0)
    b.add_species("A", 1.0)
    b.add_reaction(["A"], [], rate="k*A")
    for j in range(1, 7):
        b.add_event(f"time() >= {j}", {"x": "2*x"}, name=f"a{j}")
        b.add_event(f"time() >= {j}", {"x": "x + 1"}, name=f"b{j}")
    return b.build()


def test_a_model_without_a_draw_breaks_its_ties_as_before():
    """Oracle: the default seed's tie order, which every unseeded run of a
    model without a draw keeps (as before the draws), so repeated runs, a run
    from a state set back by hand, and a scan or a batch, seeded or not, all
    agree; an ODE batch row of such a model reports no seed, as before."""
    m = _ties()
    sim = bngsim.Simulator(m, method="ode")

    def x(r):
        return float(_species(r, "x")[-1])

    alone = x(sim.run(start="initial", t_span=(0.0, 6.5), n_points=2))
    # Set back by hand and run on from the model's state: no reset, so a
    # model that draws would continue its stream here; this one does not.
    m.set_concentration("x", 1.0)
    m.set_concentration("A", 1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the clock is set back on purpose
        assert x(sim.run(start="live", t_span=(0.0, 6.5), n_points=2)) == alone
    m.reset()
    assert x(sim.run(start="initial", t_span=(0.0, 6.5), n_points=2)) == alone
    m.reset()
    scan = [x(r) for r in sim.parameter_scan("k", [1.0] * 3, t_span=(0.0, 6.5), n_points=2)]
    assert scan == [alone] * 3
    # Seeds 4 and 5 give these six ties other orders (x = 11 and 12 at a
    # point) when they reach the stream; here they must not.
    for seed in (4, 5):
        m.reset()
        scan = sim.parameter_scan("k", [1.0] * 3, t_span=(0.0, 6.5), n_points=2, seed=seed)
        assert [x(r) for r in scan] == [alone] * 3
        batch = sim.run_batch(t_span=(0.0, 6.5), n_points=2, params=[{"k": 1.0}] * 3, seed=seed)
        assert [x(r) for r in batch] == [alone] * 3
        assert [r.seed for r in batch] == [None] * 3


def test_an_unseeded_ode_scan_of_a_model_that_draws_repeats():
    sim = bngsim.Simulator(_clock_model(), method="ode")

    def scan():
        return [_y(r) for r in sim.parameter_scan("k", [1.0] * 3, t_span=(0.0, 1.5), n_points=2)]

    first = scan()
    assert first == [first[0]] * 3  # every point the default stream
    assert scan() == first


def test_a_scan_leaves_the_stream_where_it_was():
    def next_leg(scan_between):
        m = _clock_model()
        sim = bngsim.Simulator(m, method="ode")
        sim.run_until(1.5, n_points=2)
        if scan_between:
            with warnings.catch_warnings():
                # Its points start from the state the step left, as meant here.
                warnings.simplefilter("ignore", bngsim.LiveStartWarning)
                sim.parameter_scan("k", [1.0, 1.0], t_span=(0.0, 1.5), n_points=2, seed=3)
        return _y(sim.run_until(2.5, n_points=2))

    assert next_leg(True) == next_leg(False)


def test_a_clone_continues_its_originals_stream():
    m = _clock_model()
    bngsim.Simulator(m, method="ode").run_until(1.5, n_points=2)
    c = m.clone()
    a, b = (
        _y(bngsim.Simulator(x, method="ode").run(start="live", t_span=(1.5, 2.5), n_points=2))
        for x in (m, c)
    )
    assert a == b


def test_a_failed_start_initial_run_leaves_the_stream_where_it_was():
    def next_leg(fail_between):
        b = bngsim.ModelBuilder()
        b.add_parameter("k", 1.0)
        b.add_parameter("sd", 1.0)
        b.add_species("clk", 0.0)
        b.add_species("y", 0.0)
        b.add_reaction([], ["clk"], rate="k")
        b.add_event("clk >= 1", {"clk": "0", "y": "distrib_normal(0, sd)"}, name="E")
        m = b.build()
        sim = bngsim.Simulator(m, method="ode")
        sim.run_until(1.5, n_points=2)
        if fail_between:
            m.set_param("sd", -1.0)  # the draw's domain error fails the run
            with pytest.raises(bngsim.SimulationError):
                sim.run(start="initial", t_span=(0.0, 1.5), n_points=2)
            m.set_param("sd", 1.0)
        return _y(sim.run_until(2.5, n_points=2))

    assert next_leg(True) == next_leg(False)


def test_restoring_a_snapshot_puts_the_stream_back():
    sim = bngsim.Simulator(_clock_model(), method="ode")
    sim.run_until(1.5, n_points=2)
    snap = sim.snapshot()
    first = _y(sim.run_until(2.5, n_points=2))
    sim.restore(snap)
    assert _y(sim.run_until(2.5, n_points=2)) == first
    # And by the stack: restore() with no argument takes the last snapshot.
    sim.restore(snap)
    sim.snapshot()
    sim.run_until(2.5, n_points=2)
    sim.restore()
    assert _y(sim.run_until(2.5, n_points=2)) == first


def test_a_clone_draws_what_its_original_draws():
    m = _one_draw_model("distrib_gamma(2, 3)")
    c = m.clone()
    got = [
        float(_species(_run(x, t_span=(0.0, 2.0), n_points=3, seed=5), "y")[-1]) for x in (m, c)
    ]
    assert got[0] == got[1]
    assert got[0] != 0.0  # the event fired


def test_each_call_is_its_own_draw():
    """Two assignments of the same call, with constant arguments, are two
    draws: not one draw shared, and not one folded to a constant at compile."""
    b = bngsim.ModelBuilder()
    b.add_species("y1", 0.0)
    b.add_species("y2", 0.0)
    b.add_event(
        "time() >= 1", {"y1": "distrib_normal(0, 1)", "y2": "distrib_normal(0, 1)"}, name="E"
    )
    m = b.build()
    r1 = _run(m, t_span=(0.0, 2.0), n_points=3, seed=1)
    r2 = _run(m, t_span=(0.0, 2.0), n_points=3, seed=2)
    y1, y2 = _species(r1, "y1")[-1], _species(r1, "y2")[-1]
    assert y1 != y2
    assert y1 != _species(r2, "y1")[-1]


@pytest.mark.parametrize(("method", "kw"), STOCHASTIC)
def test_a_draw_leaves_the_reaction_stream_alone(method, kw):
    """The draw comes from the event stream, so A's trajectory, which only
    reactions move, is the one the model without the draw gives."""
    plain = _one_draw_model("3")
    drawing = _one_draw_model("distrib_poisson(3)")
    for seed in (1, 2, 3):
        a = _run(plain, method, kw, t_span=(0.0, 20.0), n_points=41, seed=seed)
        b = _run(drawing, method, kw, t_span=(0.0, 20.0), n_points=41, seed=seed)
        np.testing.assert_array_equal(_species(a, "A"), _species(b, "A"))  # counts


def test_a_draw_in_an_ssa_run_follows_its_distribution():
    """The SSA's own path to an assignment: y = poisson(4) at t = 1, over
    seeds. 400 runs: the mean within five standard errors of 4."""
    m = _one_draw_model("distrib_poisson(4)")
    draws = np.array(
        [
            _species(_run(m, "ssa", t_span=(0.0, 2.0), n_points=3, seed=s), "y")[-1]
            for s in range(400)
        ]
    )
    assert abs(draws.mean() - 4.0) <= 5.0 * math.sqrt(4.0 / draws.size)


REFUSED = "draws a random number, and only an event assignment may call it"


def _builder():
    b = bngsim.ModelBuilder()
    b.add_parameter("k", 0.1)
    b.add_species("A", 100.0)
    return b


@pytest.mark.parametrize(
    "site",
    ["rate law", "function", "trigger", "delay", "priority", "glued", "spaced", "comment"],
)
def test_a_draw_anywhere_but_an_event_assignment_is_refused(site):
    b = _builder()
    if site == "rate law":
        b.add_reaction(["A"], [], rate="k*distrib_uniform(0, 1)")
    elif site == "function":
        b.add_function("f", "distrib_normal(0, 1)")
    elif site == "trigger":
        b.add_event("time() >= distrib_uniform(1, 2)", {"A": "1"})
    elif site == "delay":
        # The Python builder takes a constant delay; the engine's an expression.
        b._core.add_event("E", "time() >= 1", [(0, "1")], delay_expr="distrib_exponential(1)")
    elif site == "priority":
        b._core.add_event("E", "time() >= 1", [(0, "1")], priority_expr="distrib_normal(0, 1)")
    elif site == "glued":
        b.add_function("f", "2distrib_normal(0, 1)")
    elif site == "spaced":
        b.add_function("f", "distrib_normal (0, 1)")
    else:
        b.add_function("f", "distrib_normal/* a comment */(0, 1)")
    with pytest.raises((bngsim.InvalidModelError, RuntimeError), match=REFUSED):
        b.build()


def test_a_name_that_only_contains_a_draw_is_not_refused():
    b = _builder()
    b.add_parameter("my_distrib_normal", 2.0)
    b.add_function("f", "my_distrib_normal*2")
    b.add_event("time() >= 1", {"A": "f"})
    m = b.build()
    r = _run(m, t_span=(0.0, 2.0), n_points=3)
    assert _species(r, "A")[-1] == 4.0


def test_a_model_symbol_named_like_a_draw_is_read_with_brackets():
    # A parameter is read as `name()` as well as bare: the model's own symbol,
    # not a draw, so the two models give the same trajectory.
    def last(ref):
        b = _builder()
        b.add_parameter("distrib_normal", 0.2)
        b.add_reaction(["A"], [], rate=f"k*{ref}")
        return _species(_run(b.build(), t_span=(0.0, 2.0), n_points=3), "A")[-1]

    assert last("distrib_normal()") == last("distrib_normal")
    assert last("distrib_normal") == pytest.approx(100.0 * math.exp(-0.02 * 2.0), rel=1e-5)


def test_sensitivities_of_a_model_that_draws_are_refused():
    m = _one_draw_model("distrib_normal(50, 5)")
    with pytest.raises(bngsim.SensitivityUnsupportedError, match="draws a random number"):
        bngsim.Simulator(m, method="ode", sensitivity_params=["k"]).run(
            t_span=(0.0, 2.0), n_points=3
        )


def test_sensitivities_of_a_model_without_a_draw_still_run():
    m = _one_draw_model("50")
    r = bngsim.Simulator(m, method="ode", sensitivity_params=["k"]).run(
        t_span=(0.0, 2.0), n_points=3
    )
    assert np.all(np.isfinite(np.asarray(r.species)))


@pytest.mark.parametrize(
    "assign",
    [
        "distrib_normal(1)",
        "distrib_normal(1, 2, 3)",
        "distrib_uniform(1, 2, 3, 4)",
        "distrib_bernoulli(0.5, 1)",
        "distrib_poisson(1, 2)",
        "distrib_rayleigh(1, 2)",
        "distrib_cauchy(1, 2, 3)",
    ],
)
def test_a_draw_with_a_wrong_number_of_arguments_is_refused_at_build(assign):
    name = assign.split("(")[0]
    with pytest.raises(RuntimeError, match=name):
        _one_draw_model(assign)


@pytest.mark.parametrize(
    ("assign", "why"),
    [
        ("distrib_normal(0, -1)", "standard deviation must not be negative"),
        ("distrib_bernoulli(1.5)", r"probability must be in \[0, 1\]"),
        ("distrib_binomial(2.5, 0.5)", "number of trials must be a whole number"),
        ("distrib_exponential(0)", "rate must be positive"),
        ("distrib_uniform(3, 1)", "min must not be greater than max"),
        # A continuous max is exclusive, so [1, 1) holds nothing.
        ("distrib_normal(0, 1, 1, 1)", "min must be less than max"),
        ("distrib_poisson(3, 2.2, 2.8)", r"\[min, max\] must hold a whole number"),
        ("distrib_normal(0, 1, 40, 41)", "hold too little of the distribution"),
        # Past 2^53 a double no longer holds every count; a rate past 2^63
        # overflowed the sampler's integer type, and a gamma shape past ~1e307
        # never returned.
        ("distrib_binomial(1e15, 0.5)", "number of trials must be a whole number from 0 to 2"),
        ("distrib_poisson(1e19)", "rate must be from 0 to 2"),
        ("distrib_gamma(3e307, 1e-300)", "the shape at most 2"),
        ("distrib_gamma(2^49, 1)", "the shape at most 2"),
        ("distrib_chisquare(2^49)", "degrees of freedom must be positive, at most 2"),
        # hi - lo overflows a double; exp(1000 + ...) too.
        ("distrib_uniform(-1e308, 1e308)", "the draw is not a finite number"),
        ("distrib_lognormal(1000, 1)", "the draw is not a finite number"),
    ],
)
def test_a_draw_outside_its_domain_stops_the_run(assign, why):
    with pytest.raises(bngsim.SimulationError, match=why):
        _draw(assign)


@pytest.mark.parametrize(
    ("assign", "lo", "hi"),
    [
        # The largest arguments accepted still draw a value at once, near the mean.
        ("distrib_binomial(2^48, 0.5)", 2**47 - 2e8, 2**47 + 2e8),  # sd 2^23 ~ 8.4e6
        ("distrib_binomial(2^48, 1)", 2**48 - 0.5, 2**48 + 0.5),  # every trial a success
        ("distrib_poisson(2^53)", 2**53 - 1e10, 2**53 + 1e10),  # sd ~ 9.5e7
        ("distrib_gamma(2^48, 1)", 2**48 - 5e8, 2**48 + 5e8),  # sd 2^24 ~ 1.7e7
        ("distrib_chisquare(2^48)", 2**48 - 7e8, 2**48 + 7e8),  # sd 2^24.5 ~ 2.4e7
    ],
)
def test_a_draw_at_its_largest_argument_is_near_its_mean(assign, lo, hi):
    # Twenty standard deviations and more either side: a miss means a wrong draw.
    assert lo < _draw(assign) < hi


@pytest.mark.parametrize("seed", [3138459, 1176090, 1455093])
def test_a_binomial_draw_with_many_trials_is_near_its_mean(seed):
    # With libc++'s std::binomial_distribution these seeds drew 0 after a walk
    # over half the trials: 3e4 standard deviations low. Fifty standard
    # deviations either side has probability below 1e-500 of a miss.
    n = 1e9
    assert abs(_draw("distrib_binomial(1e9, 0.5)", seed=seed) - n / 2) < 50 * math.sqrt(n) / 2


def test_the_draws_are_reserved_names():
    functions = set(bngsim.reserved_names()["functions"])
    assert {name.split("(")[0] for name, _ in DISTRIBUTIONS} <= functions


def test_a_rateof_model_whose_event_draws_runs_and_draws_exactly():
    """A model that reads rateOf has every event expression re-read for the
    variables it reads, the drawing assignment too; that re-read must know the
    draws. Exact oracles: a zero-spread normal draw is its mean (3), and a
    uniform draw on [7, 7] is 7."""
    from bngsim._bngsim_core import ModelBuilder as CoreBuilder

    b = CoreBuilder()
    b.enable_rateof()
    b.add_parameter("k", 0.1)
    a = b.add_species("A", 100.0)
    y = b.add_species("y", 0.0)
    z = b.add_species("z", 0.0)
    w = b.add_species("w", 0.0)
    b.add_function("fB", "0 - rate_of__A")
    b.add_reaction([a], [], "elementary", "k", 1.0)
    b.add_reaction([], [w], "functional", "fB")
    b.add_event("E", "time() >= 1", [(y, "distrib_normal(3, 0)"), (z, "distrib_uniform(7, 7)")])
    r = bngsim.Simulator(bngsim.Model(_core=b.build()), method="ode").run(
        t_span=(0.0, 2.0), n_points=3, seed=5
    )
    assert list(_species(r, "y")) == [0.0, 3.0, 3.0]
    assert list(_species(r, "z")) == [0.0, 7.0, 7.0]


# ── On the held engine (switches="held") ─────────────────────────────────────
#
# #2366 gave the held engine an event loop of its own. A draw there takes its
# number from that loop's stream, which the run's seed seeds as it seeds
# run()'s, and the stream goes on between runs, and starts again after a
# reset, as on run()'s loop.


def _steps(switches):
    """y after each of four steps of the clock model, the first from its
    initial state and each later one continuing the last: one firing each."""
    sim = bngsim.Simulator(_clock_model(), method="ode", switches=switches)
    got = [_y(sim.run(start="initial", t_span=(0.0, 1.5), n_points=2))]
    for j in range(1, 4):
        got.append(_y(sim.run(start="live", t_span=(j + 0.5, j + 1.5), n_points=2)))
    return got


def test_a_held_run_draws_what_a_live_run_draws():
    """Oracle: both engines seed the run's event stream with its seed and
    take the one firing's draw first, so a model with one firing draws the
    same number on either; three seeds draw three numbers. Before the held
    engine bound its stream the run stopped at the firing."""
    held = []
    for seed in (None, 1, 2):
        r = bngsim.Simulator(
            _one_draw_model("distrib_normal(50, 5)"), method="ode", switches="held"
        ).run(start="initial", t_span=(0.0, 2.0), n_points=3, seed=seed)
        held.append(float(_species(r, "y")[-1]))
        live = _draw("distrib_normal(50, 5)", kw={"switches": "live"}, seed=seed)
        assert held[-1] == live
    assert len(set(held)) == 3


def test_held_runs_in_steps_draw_what_live_runs_in_steps_draw():
    """Each step continues the stream from the seed the last step left, on
    either engine: four distinct draws, the same on both."""
    held = _steps("held")
    assert len(set(held)) == len(held)
    assert held == _steps("live")


def test_reset_starts_a_held_runs_stream_again():
    """Model.reset() on the model given starts the stream again for the held
    copy too: the run after it draws the first run's number. A copy that kept
    its own place in the stream drew the next number instead."""
    m = _clock_model()
    sim = bngsim.Simulator(m, method="ode", switches="held")
    first = _y(sim.run(start="initial", t_span=(0.0, 1.5), n_points=2))
    leg = _y(sim.run(start="live", t_span=(1.5, 2.5), n_points=2))
    m.reset()
    again = _y(sim.run(start="live", t_span=(0.0, 1.5), n_points=2))
    assert leg != first
    assert again == first


def test_a_live_run_continues_the_stream_a_held_run_left():
    """The model given learns where a held run left the stream: a live run
    continuing it draws what a second live run draws."""
    m = _clock_model()
    bngsim.Simulator(m, method="ode", switches="held").run(
        start="initial", t_span=(0.0, 1.5), n_points=2
    )
    live = bngsim.Simulator(m, method="ode", switches="live")
    after_held = _y(live.run(start="live", t_span=(1.5, 2.5)))
    assert after_held == _steps("live")[1]


def test_held_sensitivities_of_a_model_that_draws_are_refused():
    m = _one_draw_model("distrib_normal(50, 5)")
    sim = bngsim.Simulator(m, method="ode", switches="held", sensitivity_params=["k"])
    with pytest.raises(bngsim.SensitivityUnsupportedError, match="draws a random number"):
        sim.run(t_span=(0.0, 2.0), n_points=3)
