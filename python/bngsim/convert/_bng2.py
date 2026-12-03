"""BNG2.pl round-trip validation of cBNGL output (GH #224).

cBNGL faithfulness is validated by an **independent oracle**: write the ``.bngl``,
run ``BNG2.pl generate_network`` to flatten it to a ``.net``, reload that through
:meth:`bngsim.Model.from_net`, and compare the reloaded ODE right-hand side to the
source's. There is no in-tree cBNGL reader by design — a Python re-implementation of
BNG's volume bake would no longer be an independent check. This module is shared by
the production gate (``sbml_to_bngl(validate="bng2")``), the test suite, and the
corpus sweep so all three measure faithfulness the same way.

The RHS is probed at several **t > 0** times (not just t=0): BNG2.pl rewrites
``>=``/``<=`` against numeric literals to ``>``/``<``, so a time-pulse that is "on"
at exactly t=0 in the source reads "off" in BNG — a measure-zero boundary that is
trajectory-faithful but trips a t=0-only probe. Sampling generic t>0 instants both
dodges that artifact and actually exercises time-dependent forcing.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from bngsim._bngl_loader import finished_network, shown
from bngsim._exceptions import ConversionError

if TYPE_CHECKING:
    from bngsim._model import Model

# Generic (non-round) instants spanning ~5 decades. Non-round so they never land on a
# pulse edge (BNG's >=→> rewrite makes edges differ only at the exact boundary, a
# measure-zero set generic floats avoid); spread wide so time-dependent forcing at
# any scale is exercised. RHS of an autonomous model is time-independent, so these
# reduce to a plain state probe for it.
_PROBE_TIMES = (0.0137, 0.37, 4.1, 53.0, 6700.0)


def find_bng2() -> Path | None:
    """Locate ``BNG2.pl``, or ``None`` when it cannot be found.

    A thin front for :func:`bngsim._bngpath.resolve_bng` (GH #162). This used to
    be its own lookup over ``$BNGPATH`` and ``$PATH`` — a seventh near-duplicate
    of a resolver that exists *because* near-duplicates drifted — and it was the
    weakest of them: it never consulted ``$BNG2_PL`` or PyBioNetGen's bundled
    copy, so a machine carrying either looked BNG-less here while the parity
    suite found it fine. Delegating makes both mechanisms work and keeps one
    precedence order for the whole project.

    Deliberately still does **not** hardcode an absolute path: the contract is
    ``$BNG2_PL`` / ``$BNGPATH`` / ``BNG2.pl`` on ``PATH`` / an installed
    PyBioNetGen. Returns the path even when ``perl`` is missing — callers here
    report their own failure; :func:`bngsim._bngpath.skip_reason` is the
    perl-aware form.
    """
    from bngsim._bngpath import resolve_bng

    return resolve_bng().bng2_pl


def _strip_pattern(name: str) -> str:
    """``@comp::Mol()`` (from_net) → ``Mol`` (the molecule = source species name)."""
    s = name.split("::")[-1] if "::" in name else name
    return s[:-2] if s.endswith("()") else s


def _name_aligned_perm(src: Model, reloaded: Model) -> list[int]:
    """Map each source species index to the reloaded species index by molecule name.

    BNG2.pl may reorder/rename species, so alignment is by the writer's sanitized
    molecule name rather than position. Raises :class:`ConversionError` if a source
    species has no counterpart in the reloaded network, or the reloaded network
    has species the source does not: both probes read the reload at a source
    state, which says nothing of an extra species' value (``_eval_rhs`` refused
    the length with a ValueError, and the report probe an IndexError).
    """
    from bngsim.convert._bngl_writer import _molecule_names, _rule_species_carriers

    sd = src._core.codegen_data()
    rl_names = [_strip_pattern(s["name"]) for s in reloaded._core.codegen_data()["species"]]
    # The writer's own names, the marked rule species' included (issue #1400).
    _, src_mol = _molecule_names(
        sd["species"],
        sd["parameters"],
        sd["functions"],
        {f["name"] for f in sd["functions"]} | {o["name"] for o in sd["observables"]},
        _rule_species_carriers(src, sd["species"]),
    )
    pos = {n: i for i, n in enumerate(rl_names)}
    missing = [n for n in src_mol if n not in pos]
    if missing:
        raise ConversionError(
            f"cannot align {len(missing)} species after BNG2.pl round-trip (e.g. {missing[:5]})"
        )
    if len(rl_names) != len(src_mol):
        raise ConversionError(
            f"cannot align the species after BNG2.pl round-trip: its network has "
            f"{len(rl_names)}, the source {len(src_mol)}"
        )
    return [pos[n] for n in src_mol]


def _rhs_delta(src: Model, reloaded: Model, perm: list[int], times=_PROBE_TIMES) -> float:
    """Largest scale-relative ``|Δ dy/dt|`` over the shared initial state and a few
    aligned probe states, evaluated at each of ``times``. Non-finite cells
    (out-of-domain probes) are skipped.

    ``perm[i]`` is the reload's index of source species ``i``
    (:func:`_name_aligned_perm`): the reload's state puts ``y[i]`` at
    ``perm[i]``, and its derivative is read back in source order as ``b[perm]``,
    as ``_validate._ar_report_delta`` reads ``back_perm``. ``y[perm]`` is the
    inverse, the same only when BNG2.pl's reorder is its own inverse."""
    import numpy as np

    y0 = np.asarray(src.get_state(), dtype=float)
    rng = np.random.default_rng(0)
    states = [y0] + [np.abs(y0 * (0.3 + rng.random(len(y0)) * 2.0) + 1e-9) for _ in range(5)]
    worst = 0.0
    for t in times:
        for y in states:
            a = np.asarray(src._core._eval_rhs(t, y.tolist()), dtype=np.float64)
            yr = np.empty_like(y)
            yr[perm] = y
            b = np.asarray(reloaded._core._eval_rhs(t, yr.tolist()), dtype=np.float64)
            bb = b[perm]
            finite = np.isfinite(a) & np.isfinite(bb)
            if not finite.any():
                continue
            scale = max(float(np.abs(a[finite]).max(initial=0.0)), 1.0)
            worst = max(worst, float(np.abs(a[finite] - bb[finite]).max() / scale))
    return worst


def roundtrip_rhs_delta(
    model: Model,
    bngl_text: str,
    *,
    stem: str = "model",
    timeout: int = 300,
    bng2: Path | None = None,
) -> tuple[float, int]:
    """:func:`roundtrip_deltas` without the assignment-rule report check:
    ``(max_rhs_delta, reloaded_n_species)``."""
    rhs, _ar, n = roundtrip_deltas(model, bngl_text, stem=stem, timeout=timeout, bng2=bng2)
    return rhs, n


def roundtrip_deltas(
    model: Model,
    bngl_text: str,
    *,
    stem: str = "model",
    timeout: int = 300,
    bng2: Path | None = None,
) -> tuple[float, float, int]:
    """Run ``bngl_text`` through ``BNG2.pl generate_network`` → ``.net`` →
    :meth:`Model.from_net`, and return ``(max_rhs_delta, max_ar_report_delta,
    reloaded_n_species)``.

    ``max_rhs_delta`` is the scale-relative RHS difference vs ``model`` (see
    :func:`_rhs_delta`). ``max_ar_report_delta`` is what each species an
    assignment rule sets reports on the two sides (``_validate._ar_report_delta``):
    the right-hand side cannot see it, as such a species has dy/dt = 0 on both
    (issue #1400). Raises :class:`ConversionError` when ``BNG2.pl`` is
    unavailable, times out, produces no network, or the reloaded network's species
    cannot be name-aligned — i.e. whenever faithfulness cannot be established.
    """
    from bngsim._model import Model

    bng2 = bng2 or find_bng2()
    if bng2 is None:
        raise ConversionError(
            "validate='bng2' needs BNG2.pl — set $BNGPATH or put BNG2.pl on PATH"
        )

    d = Path(tempfile.mkdtemp())
    try:
        bp = d / f"{stem}.bngl"
        bp.write_text(bngl_text + "\ngenerate_network({overwrite=>1})\n", encoding="utf-8")
        try:
            # Through perl, as the loader runs it: a BNG2.pl without its execute
            # bit loads a model, so it validates one too (issue #2016 review).
            proc = subprocess.run(
                ["perl", str(bng2), "--outdir", str(d), str(bp)],
                capture_output=True,
                text=True,
                timeout=timeout,
                # Every byte kept, so the path it prints names the file it
                # wrote (finished_network); messages show it as "replace" did.
                encoding="utf-8",
                errors="surrogateescape",
            )
        except subprocess.TimeoutExpired as e:
            raise ConversionError(
                f"BNG2.pl generate_network timed out after {timeout}s — cannot "
                "validate (network may be too combinatorial to flatten)"
            ) from e
        except OSError as e:
            # Not executable, or gone: a refusal to validate, not a crash.
            raise ConversionError(f"BNG2.pl could not be run ({e}) — cannot validate") from e
        net = d / f"{stem}.net"
        if not net.is_file():
            tail = shown((proc.stdout or "")[-400:] + (proc.stderr or "")[-200:]).strip()
            raise ConversionError(
                f"BNG2.pl produced no network — the generated .bngl did not build:\n{tail}"
            )
        if proc.returncode != 0 and not finished_network(proc.stdout, net.name):
            # A network BNG2.pl wrote before it failed, and before it said the
            # file was whole, may be cut short: a verdict on it would be on a
            # smaller model (issue #2016 review). A later action that fails
            # (a simulate with no run_network) leaves a whole one.
            tail = shown((proc.stdout or "")[-400:] + (proc.stderr or "")[-200:]).strip()
            raise ConversionError(
                f"BNG2.pl failed (exit {proc.returncode}) before it said the network was "
                f"written — cannot validate:\n{tail}"
            )
        from bngsim.convert._validate import _ar_report_delta

        reloaded = Model.from_net(net)
        perm = _name_aligned_perm(model, reloaded)
        src_names = list(model.species_names)
        back_names = list(reloaded.species_names)
        names = {src_names[i]: back_names[j] for i, j in enumerate(perm)}
        ar = _ar_report_delta(model, reloaded, back_names=names, back_perm=perm)
        return _rhs_delta(model, reloaded, perm), ar, reloaded.n_species
    finally:
        shutil.rmtree(d, ignore_errors=True)
