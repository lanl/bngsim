"""Issue #1674: a BNGL model's table files are read from the model's directory.

BioNetGen 2.9.5 accepts ``tfun()`` in a BNGL functions block and writes it into
the ``.net`` it generates, naming a table file as the model does, relative to
the model's directory: ``F() tfun('lin.tfun',dose)``. ``Model.from_bngl`` keeps
that network in its cache (or at ``net_out=``) and loaded it from there, so the
file was looked for beside the cached network and every file-based table failed
to load: "cannot open file '~/.cache/bngsim/networks/lin.tfun'". The model's
directory is now where a relative table file is read from, as it is where
BNG2.pl ran.

The cache key is the model's text, so two copies of one model in two
directories share a cached network; each must still read its own table files.

The tests marked as needing BioNetGen 2.9.5 run it for real; the rest stand in a
fake for BNG2.pl that writes the network 2.9.5 writes for this model.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import _bngl_loader
from bngsim._bngpath import resolve_bng

# BioNetGen 2.9.5's network for a model with F() = tfun("lin.tfun", dose) and
# 0 -> A() F(): A' = F, the table at dose.
NET = """\
begin parameters
    1 dose  0.3  # Constant
end parameters
begin functions
    1 F() tfun('lin.tfun',dose)
end functions
begin species
    1 A() 0
end species
begin reactions
    1 0 1 F #_R1
end reactions
begin groups
    1 Atot                 1
end groups
"""

BNGL = """\
begin model
begin parameters
  dose 0.3
end parameters
begin molecule types
  A()
end molecule types
begin seed species
  A() 0
end seed species
begin observables
  Molecules Atot A()
end observables
begin functions
  F() = tfun("lin.tfun", dose)
end functions
begin reaction rules
  0 -> A() F()
end reaction rules
end model
"""


def _table(slope: float, index: str = "dose") -> str:
    """A linear table, slope*x, indexed by *index*, for the function F."""
    return f"# {index} F\n" + "".join(f"{x} {slope * x}\n" for x in (0, 1, 2, 100))


def _a(model: bngsim.Model) -> np.ndarray:
    r = bngsim.Simulator(model, method="ode").run(t_span=(0, 5), n_points=6)
    return np.asarray(r.observables["Atot"])


T = np.linspace(0, 5, 6)


def _model_dir(root: Path, slope: float = 10.0) -> Path:
    """A directory holding the model and its table, slope*x."""
    root.mkdir(parents=True)
    (root / "m.bngl").write_text(BNGL, encoding="utf-8")
    (root / "lin.tfun").write_text(_table(slope), encoding="utf-8")
    return root


@pytest.fixture
def cache(tmp_path, monkeypatch):
    cache = tmp_path / "cache"
    monkeypatch.setattr(_bngl_loader, "CACHE_DIR", cache)
    return cache


@pytest.fixture
def fake_bng2(tmp_path, monkeypatch):
    """Stand in for BNG2.pl 2.9.5: write its network for the model, into the
    directory it is given, and record each call."""
    bng2 = tmp_path / "bng" / "BNG2.pl"
    bng2.parent.mkdir()
    bng2.write_text("# not run\n")
    calls: list[Path | None] = []

    def run(bng2_path, scratch, workdir, *, timeout, source_name, cwd=None, env=None):
        calls.append(cwd)
        net = workdir / f"{scratch.stem}.net"
        net.write_text(NET, encoding="utf-8")
        return net

    monkeypatch.setattr(_bngl_loader, "resolve_bng2", lambda explicit=None: bng2)
    monkeypatch.setattr(_bngl_loader, "_run_bng2", run)
    return calls


def test_a_table_file_beside_the_model_is_read_through_the_cache(tmp_path, cache, fake_bng2):
    # A' = 10*dose = 3: A = 3t. It failed to load, the table looked for in
    # the cache directory.
    model = _model_dir(tmp_path / "model") / "m.bngl"
    np.testing.assert_allclose(_a(bngsim.Model.from_bngl(model)), 3.0 * T, rtol=1e-8)
    # Served from the cache, and written to net_out, alike.
    np.testing.assert_allclose(_a(bngsim.Model.from_bngl(model)), 3.0 * T, rtol=1e-8)
    assert len(fake_bng2) == 1
    elsewhere = tmp_path / "elsewhere" / "m.net"
    elsewhere.parent.mkdir()
    loaded = bngsim.Model.from_bngl(model, net_out=elsewhere)
    assert elsewhere.is_file()
    np.testing.assert_allclose(_a(loaded), 3.0 * T, rtol=1e-8)
    # A rerun loads the model again, and its table with it.
    r = bngsim.Simulator(bngsim.Model.from_bngl(model), method="ode").run(
        t_span=(0, 5), n_points=6
    )
    np.testing.assert_allclose(np.asarray(r.rerun().observables["Atot"]), 3.0 * T, rtol=1e-8)


def test_two_copies_of_a_model_read_their_own_tables(tmp_path, cache, fake_bng2):
    # One model text in two directories is one cached network, read with
    # each directory's own table: A = 3t and A = 6t, never one table for both.
    first = _model_dir(tmp_path / "first", slope=10.0) / "m.bngl"
    second = _model_dir(tmp_path / "second", slope=20.0) / "m.bngl"
    np.testing.assert_allclose(_a(bngsim.Model.from_bngl(first)), 3.0 * T, rtol=1e-8)
    np.testing.assert_allclose(_a(bngsim.Model.from_bngl(second)), 6.0 * T, rtol=1e-8)
    np.testing.assert_allclose(_a(bngsim.Model.from_bngl(first)), 3.0 * T, rtol=1e-8)
    assert len(fake_bng2) == 1  # one network, generated once


def test_from_net_reads_tables_from_the_directory_it_is_given(tmp_path):
    net = tmp_path / "net" / "m.net"
    net.parent.mkdir()
    net.write_text(NET, encoding="utf-8")
    tables = tmp_path / "tables"
    tables.mkdir()
    (tables / "lin.tfun").write_text(_table(10.0), encoding="utf-8")
    with pytest.raises(bngsim.ModelError, match="cannot open file"):
        bngsim.Model.from_net(net)
    np.testing.assert_allclose(
        _a(bngsim.Model.from_net(net, table_dir=tables)), 3.0 * T, rtol=1e-8
    )
    # Relative to the working directory, made absolute when given.
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(tmp_path)
        np.testing.assert_allclose(
            _a(bngsim.Model.from_net(net, table_dir="tables")), 3.0 * T, rtol=1e-8
        )
    # Control: by default, beside the .net, as before.
    (net.parent / "lin.tfun").write_text(_table(20.0), encoding="utf-8")
    np.testing.assert_allclose(_a(bngsim.Model.from_net(net)), 6.0 * T, rtol=1e-8)


# ─── Against BioNetGen 2.9.5 itself ──────────────────────────────────────────


def _bng_version() -> str | None:
    """BNG2.pl's own version string, or None where there is no BNG2.pl."""
    import shutil

    bng = resolve_bng()
    perl = shutil.which("perl")
    if not bng.ok or perl is None:
        return None
    out = subprocess.run(
        [perl, str(bng.bng2_pl), "-v"], capture_output=True, text=True, timeout=60
    )
    m = re.search(r"BioNetGen version (\d+(?:\.\d+)+)", out.stdout + out.stderr)
    return m.group(1) if m else "unknown"


def _at_least(version: str | None, wanted: tuple[int, ...]) -> bool:
    if version is None or version == "unknown":
        return False
    return tuple(int(x) for x in version.split(".")) >= wanted


_VERSION = _bng_version()
needs_bng_2_9_5 = pytest.mark.skipif(
    not _at_least(_VERSION, (2, 9, 5)),
    reason=f"needs BioNetGen 2.9.5 or later; BNG2.pl here is {_VERSION or 'missing'}",
)


@needs_bng_2_9_5
@pytest.mark.parametrize(
    ("call", "files", "exact"),
    [
        ('tfun("lin.tfun", dose)', {"lin.tfun": _table(10.0)}, lambda t: 3.0 * t),
        ('tfun("lin.tfun")', {"lin.tfun": _table(10.0, "time")}, lambda t: 5.0 * t**2),
        ('tfun("lin.tfun", Btot)', {"lin.tfun": _table(10.0, "Btot")}, lambda t: 20.0 * t),
        ('2*tfun("lin.tfun", Btot)', {"lin.tfun": _table(10.0, "Btot")}, lambda t: 40.0 * t),
        (
            'tfun("step.tfun", time, method=>"step")',
            {"step.tfun": "# time F\n0 0\n1 5\n3 0\n50 0\n"},
            lambda t: 5.0 * np.clip(t - 1.0, 0.0, 2.0),
        ),
    ],
)
def test_bionetgen_2_9_5_writes_the_tables_bngsim_reads(tmp_path, call, files, exact):
    """Each spelling the table-function guide lists, in a BNGL functions
    block, generated by BioNetGen itself and checked against its closed form
    (B holds at 2 and dose is 0.3)."""
    text = (
        BNGL.replace('  F() = tfun("lin.tfun", dose)', f"  F() = {call}")
        .replace("  A()\nend molecule types", "  A()\n  B()\nend molecule types")
        .replace("  A() 0\nend seed species", "  A() 0\n  B() 2\nend seed species")
        .replace(
            "  Molecules Atot A()\nend observables",
            "  Molecules Atot A()\n  Molecules Btot B()\nend observables",
        )
    )
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "m.bngl").write_text(text, encoding="utf-8")
    for name, data in files.items():
        (model_dir / name).write_text(data, encoding="utf-8")
    model = bngsim.Model.from_bngl(model_dir / "m.bngl", cache=False)
    r = bngsim.Simulator(model, method="ode").run(sample_times=list(T), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.asarray(r.observables["Atot"]), exact(T), rtol=1e-7, atol=1e-9)


@needs_bng_2_9_5
def test_an_inline_table_needs_no_file(tmp_path):
    """Control: an inline table names no file, and loaded on main with
    BioNetGen 2.9.5 too."""
    text = BNGL.replace(
        '  F() = tfun("lin.tfun", dose)',
        '  F() = tfun([0,1,3,50],[0,5,0,0], time, method=>"step")',
    )
    (tmp_path / "m.bngl").write_text(text, encoding="utf-8")
    model = bngsim.Model.from_bngl(tmp_path / "m.bngl", cache=False)
    r = bngsim.Simulator(model, method="ode").run(sample_times=list(T), rtol=1e-10, atol=1e-12)
    exact = 5.0 * np.clip(T - 1.0, 0.0, 2.0)
    np.testing.assert_allclose(np.asarray(r.observables["Atot"]), exact, rtol=1e-7, atol=1e-9)
