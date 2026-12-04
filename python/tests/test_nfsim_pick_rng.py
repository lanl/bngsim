"""Every random number an NFsim run draws comes from its own session (issue #1438).

NFsim drew the waiting time and the choice of reaction from each System's own
generator, but the molecules a reaction acts on, and whether a whole-complex
deletion fires on a pick, from NFutil's process-wide Mersenne Twister. bngsim
reseeded that generator with each session's seed when it prepared the session.
That did two kinds of harm:

- Preparing a session moved the picks of every other live session.
  ``test_nfsim_process_state.py`` holds a seeded session to its trajectory with
  another session prepared between its segments.
- Seeded with the same value, the two generators ran in step, so a bimolecular
  rule's reactant was picked with the number that had just chosen the rule
  (RuleWorld/nfsim#124). In ``pick_bias.xml``, A(t~0) and A(t~1) bound about 7
  and 166 by t = 0.1, where both should be about 87.

NFsim carry 27 draws every pick from the System's generator, as upstream NFsim
has since v2.0.0 (9a2b938). The pinned rows below are NFsim's own output, not
bngsim's. Each was run as ``NFsim -xml <model>.xml -sim <t_end> -oSteps <n - 1>
-cb -seed <seed>``: NFsim 2.0.1 (BioNetGen 2.9.5) for the default selector, and
NFsim 1.14.3 (BioNetGen 2.9.3) for ``v1143_compat=True``. 1.14.3 drew every
number from one generator, so with the picks on the System's generator the
compatible selector draws as 1.14.3 did again. It matches 1.14.3 exactly only
where nothing else has changed since 1.14.3: a population pick, for one, takes a
number now and took none in 1.14.3. On main no row below matched: the default
selector gave its own rows, and the compatible one gave NFsim 2.0.1's row for
``pick_draw_order.xml``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import bngsim
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _source_root import bngsim_source_root  # noqa: E402

_DATA = (bngsim_source_root() or Path(__file__).resolve().parents[2]) / "tests" / "data" / "nfsim"

if not bngsim._bngsim_core.HAS_NFSIM:
    pytest.skip("NFsim not compiled in", allow_module_level=True)


def _run(name: str, t_end: float, n_points: int, seed: int, *, v1143_compat: bool = False):
    path = _DATA / name
    assert path.is_file(), f"fixture missing: {path}"
    with bngsim.NfsimSession(str(path), v1143_compat=v1143_compat) as session:
        session.initialize(seed=seed)
        return np.asarray(session.simulate(0.0, t_end, n_points=n_points).observables)


# Each covers a different place NFsim draws a pick: a molecule out of a list
# (pick_draw_order, pick_bias, tlbr_shared_rng, where it shows in the
# aggregates), the weighted pick out of a population (pick_population), and the
# draw that keeps or drops a whole-complex deletion on a homodimer
# (pick_thinning). The RuleMonkey pair pick moved too, but nothing in bngsim
# turns NFsim's RuleMonkey mode on, so no run reaches it.
NFSIM_2_0_1 = [
    pytest.param(
        "pick_draw_order.xml", 1.0, 6, 42, [[1000], [817], [672], [551], [449], [374]],
        id="pick_draw_order",
    ),
    pytest.param("pick_bias.xml", 0.1, 2, 1, [[0, 0, 0], [93, 72, 167]], id="pick_bias"),
    pytest.param(
        "pick_population.xml", 1.0, 3, 1, [[1000, 0], [613, 101], [372, 163]],
        id="pick_population",
    ),
    pytest.param("pick_thinning.xml", 50.0, 3, 1, [[2000], [1544], [1218]], id="pick_thinning"),
    pytest.param(
        "tlbr_shared_rng.xml", 10.0, 3, 1,
        [
            [0, 0, 12600, 600, 4200, 300, 4200, 300],
            [12, 31, 12569, 569, 4188, 269, 4200, 300],
            [26, 84, 12516, 516, 4170, 219, 4200, 300],
        ],
        id="tlbr",
    ),
]  # fmt: skip


@pytest.mark.parametrize(("name", "t_end", "n_points", "seed", "expected"), NFSIM_2_0_1)
def test_the_default_selector_draws_as_nfsim_2_0_1_does(name, t_end, n_points, seed, expected):
    np.testing.assert_array_equal(_run(name, t_end, n_points, seed), np.array(expected, float))


NFSIM_1_14_3 = [
    pytest.param(
        "pick_draw_order.xml", 1.0, 6, 42, [[1000], [829], [689], [579], [485], [392]],
        id="pick_draw_order",
    ),
    pytest.param("pick_bias.xml", 0.1, 2, 1, [[0, 0, 0], [90, 79, 143]], id="pick_bias"),
]  # fmt: skip


@pytest.mark.parametrize(("name", "t_end", "n_points", "seed", "expected"), NFSIM_1_14_3)
def test_the_v1143_selector_draws_as_nfsim_1_14_3_did(name, t_end, n_points, seed, expected):
    got = _run(name, t_end, n_points, seed, v1143_compat=True)
    np.testing.assert_array_equal(got, np.array(expected, float))


def test_a_pick_does_not_reuse_the_number_that_chose_the_rule():
    """B binds A(t~0) and A(t~1) at the same rate, so their bound counts agree.

    The network BioNetGen generates gives 86.89 for both at t = 0.1 by ODE, and
    bngsim's SSA on it gives 86.89 and 87.57 over 400 seeds, with a spread of
    about 8.5 per seed. A mean over 20 seeds then has a standard error of about
    1.9, so the band of 10 is about 5 standard errors. With the picks in step
    with the choice of rule, the means were 8.1 and 163.0 over these seeds.
    The test holds the counts themselves, so it does not hang on NFsim's draw
    order, which a re-vendor may change.
    """
    rows = np.array([_run("pick_bias.xml", 0.1, 2, seed)[-1, :2] for seed in range(1, 21)])
    a0_bound, a1_bound = rows.mean(axis=0)
    assert abs(a0_bound - 86.89) < 10 and abs(a1_bound - 86.89) < 10, (a0_bound, a1_bound)
