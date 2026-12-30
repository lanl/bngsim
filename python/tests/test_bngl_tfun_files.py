"""Issue #1674: a BNGL model's table files are read from the model's directory.

BioNetGen 2.9.5 accepts ``tfun()`` in a BNGL functions block, reads a relative
table file from the directory it runs in, the model's under ``Model.from_bngl``,
and writes the name into the ``.net`` as the model gave it:
``F() tfun('lin.tfun',dose)``. ``Model.from_bngl`` keeps that network in its
cache (or at ``net_out=``) and loaded it from there, so the file was looked for
beside the cached network and every file-based table failed to load: "cannot
open file '~/.cache/bngsim/networks/lin.tfun'". The model's directory is now
where a relative table file is read from.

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


def _table(slope: float, index: str = "dose", name: str = "F") -> str:
    """A linear table, slope*x, indexed by *index*, for the function *name*."""
    return f"# {index} {name}\n" + "".join(f"{x} {slope * x}\n" for x in (0, 1, 2, 100))


def _tables(where: Path, slopes: dict[str, float]) -> None:
    """A time-indexed table file, ``<name>.tfun``, for each function named."""
    for name, slope in slopes.items():
        (where / f"{name}.tfun").write_text(_table(slope, "time", name), encoding="utf-8")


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


class FakeBng2:
    """BNG2.pl 2.9.5's network for the model (``net``), and each call made."""

    def __init__(self) -> None:
        self.net = NET
        self.calls: list[Path | None] = []


@pytest.fixture
def fake_bng2(tmp_path, monkeypatch):
    """Stand in for BNG2.pl 2.9.5: write its network for the model, into the
    directory it is given, and record each call."""
    bng2 = tmp_path / "bng" / "BNG2.pl"
    bng2.parent.mkdir()
    bng2.write_text("# not run\n")
    fake = FakeBng2()

    def run(
        bng2_path, scratch, workdir, *, timeout, source_name, cwd=None, env=None, confine=None
    ):
        fake.calls.append(cwd)
        net = workdir / f"{scratch.stem}.net"
        net.write_text(fake.net, encoding="utf-8")
        return net

    monkeypatch.setattr(_bngl_loader, "resolve_bng2", lambda explicit=None: bng2)
    monkeypatch.setattr(_bngl_loader, "_run_bng2", run)
    return fake


def test_a_table_file_beside_the_model_is_read_through_the_cache(tmp_path, cache, fake_bng2):
    # A' = 10*dose = 3: A = 3t. It failed to load, the table looked for in
    # the cache directory.
    model = _model_dir(tmp_path / "model") / "m.bngl"
    np.testing.assert_allclose(_a(bngsim.Model.from_bngl(model)), 3.0 * T, rtol=1e-8)
    # Served from the cache, and written to net_out, alike.
    np.testing.assert_allclose(_a(bngsim.Model.from_bngl(model)), 3.0 * T, rtol=1e-8)
    assert len(fake_bng2.calls) == 1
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
    assert len(fake_bng2.calls) == 1  # one network, generated once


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


def test_a_rerun_reads_tables_from_the_directory_the_load_was_given(tmp_path):
    # It raised "cannot open file '<the .net's directory>/lin.tfun'": the
    # record kept the .net's path and not where its tables were read from.
    net = tmp_path / "net" / "m.net"
    net.parent.mkdir()
    net.write_text(NET, encoding="utf-8")
    tables = tmp_path / "tables"
    tables.mkdir()
    (tables / "lin.tfun").write_text(_table(10.0), encoding="utf-8")
    model = bngsim.Model.from_net(net, table_dir=tables)
    r = bngsim.Simulator(model, method="ode").run(t_span=(0, 5), n_points=6)
    assert r.record["model"]["table_dir"] == str(tables.resolve())
    assert f"table files read from: {tables.resolve()}" in str(model.describe())
    np.testing.assert_allclose(np.asarray(r.rerun().observables["Atot"]), 3.0 * T, rtol=1e-8)
    # Control: a load given no directory records none.
    (net.parent / "lin.tfun").write_text(_table(10.0), encoding="utf-8")
    plain = bngsim.Simulator(bngsim.Model.from_net(net), method="ode").run(
        t_span=(0, 5), n_points=6
    )
    assert "table_dir" not in plain.record["model"]


# ─── Rules BioNetGen 2.9.5 merges wrongly ────────────────────────────────────

# Two rules, 0 -> A() f1() and 0 -> A() f2(), as BioNetGen 2.9.5 writes them:
# one reaction, 2*f1, and f2's table gone.
MERGED = """\
begin parameters
    1 k  1  # Constant
end parameters
begin functions
    1 f1() tfun('f1.tfun',time)
    2 f2() {f2}
end functions
begin species
    1 A() 0
end species
begin reactions
    1 0 1 2*{rate} #_R1,_R2
end reactions
begin groups
    1 Atot                 1
end groups
"""


@pytest.mark.parametrize(
    ("f2", "rate"),
    [
        ("tfun('f2.tfun',time)", "f1"),
        ("tfun('f2.tfun',time)", "f2"),
        # A table and the number 0 merge too, either one kept.
        ("0", "f1"),
        ("0.0", "f2"),
        ("tfun([0,1],[0,7],time)", "f1"),
        ("tfun('f2.tfun',dose,method=>\"step\")", "f1"),
    ],
)
def test_rules_whose_tables_bionetgen_merged_are_refused(tmp_path, cache, fake_bng2, f2, rate):
    # The network loaded and ran one table where the model gave two.
    fake_bng2.net = MERGED.format(f2=f2, rate=rate)
    model = _model_dir(tmp_path / "model") / "m.bngl"
    _tables(model.parent, {"f1": 10.0, "f2": 20.0})
    for _ in range(2):  # generated, then served from the cache
        with pytest.raises(bngsim.ModelError, match=r"1\*") as e:
            bngsim.Model.from_bngl(model)
        assert e.value.code == "model.unsupported_construct"
        assert "_R1, _R2" in str(e.value)
    assert len(fake_bng2.calls) == 1


@pytest.mark.parametrize(
    ("f2", "rate"),
    [
        # Not one function to BioNetGen, so it kept the reactions apart.
        ("1*tfun('f2.tfun',time)", "f1"),
        ("tfun('f2.tfun',time)+1", "f1"),
        ("2*g()", "f1"),
        # Two rules of the one function f1 make one reaction, rightly.
        ("Atot+1", "f1"),
    ],
)
def test_functions_bionetgen_keeps_apart_load(tmp_path, cache, fake_bng2, f2, rate):
    fake_bng2.net = MERGED.format(f2=f2, rate=rate).replace(
        "end functions", "    3 g() 3*tfun('g.tfun',time)\nend functions"
    )
    model = _model_dir(tmp_path / "model") / "m.bngl"
    _tables(model.parent, {"f1": 10.0, "f2": 20.0, "g": 30.0})
    # A' = 2*10t: A = 10t^2.
    np.testing.assert_allclose(_a(bngsim.Model.from_bngl(model)), 10.0 * T**2, rtol=1e-6)


@pytest.mark.parametrize(
    "stamp", ["", "# Created by BioNetGen 2.9.6\n", "# Created by BioNetGen 2.9.7\n"]
)
def test_only_a_network_an_older_bionetgen_wrote_is_checked(tmp_path, cache, fake_bng2, stamp):
    """BioNetGen 2.9.7 keeps the tables apart: two rules' reactions are one there
    only where the tables are, so a network that names it loads."""
    fake_bng2.net = stamp + MERGED.format(f2="tfun('f2.tfun',time) + 0.0", rate="f1")
    model = _model_dir(tmp_path / "model") / "m.bngl"
    _tables(model.parent, {"f1": 10.0, "f2": 20.0})
    if "2.9.7" not in stamp:
        with pytest.raises(bngsim.ModelError, match="or use BioNetGen 2.9.7"):
            bngsim.Model.from_bngl(model)
        return
    np.testing.assert_allclose(_a(bngsim.Model.from_bngl(model)), 10.0 * T**2, rtol=1e-6)


def test_one_rules_reaction_with_twin_tables_loads(tmp_path, cache, fake_bng2):
    # Control: twin functions, each rule's reaction its own.
    fake_bng2.net = MERGED.format(f2="tfun('f2.tfun',time)", rate="f1").replace(
        "    1 0 1 2*f1 #_R1,_R2", "    1 0 1 f1 #_R1\n    2 0 1 f2 #_R2"
    )
    model = _model_dir(tmp_path / "model") / "m.bngl"
    _tables(model.parent, {"f1": 10.0, "f2": 20.0})
    np.testing.assert_allclose(_a(bngsim.Model.from_bngl(model)), 15.0 * T**2, rtol=1e-6)


def test_twin_tables_in_files_named_with_a_blank_are_refused(tmp_path, cache, fake_bng2):
    # The function was cut at its first blank, both read "tfun('my", and the
    # twins went unseen: A = 10t^2 where the model gives 15t^2.
    fake_bng2.net = MERGED.format(f2="tfun('my f2.tfun',time)", rate="f1").replace(
        "tfun('f1.tfun',time)", "tfun('my f1.tfun',time)"
    )
    model = _model_dir(tmp_path / "model") / "m.bngl"
    with pytest.raises(bngsim.ModelError, match=r"f1\(\) = tfun\('my f1\.tfun',time\) and"):
        bngsim.Model.from_bngl(model)


@pytest.mark.parametrize(
    ("first", "second"),
    [("1.tfun", "01.tfun"), ("d-1.0.tfun", "d-1.00.tfun")],
)
def test_twin_tables_in_files_named_alike_by_value_are_refused(
    tmp_path, cache, fake_bng2, first, second
):
    # The by-value comparison read the numbers in the file names too, so these
    # were one function and the merge loaded: A = 10t^2 where the model gives
    # 15t^2.
    fake_bng2.net = MERGED.format(f2=f"tfun('{second}',time)", rate="f1").replace(
        "tfun('f1.tfun',time)", f"tfun('{first}',time)"
    )
    model = _model_dir(tmp_path / "model") / "m.bngl"
    with pytest.raises(bngsim.ModelError, match="differ only inside tfun"):
        bngsim.Model.from_bngl(model)


def test_functions_equal_by_value_merge_rightly_and_load(tmp_path, cache, fake_bng2):
    # 1e1*k and 10.0*k are one function to BioNetGen and to the model: 2*f1 is
    # right. A table elsewhere in the model brings the check to them.
    fake_bng2.net = (
        MERGED.format(f2="10.0*k", rate="f1")
        .replace("tfun('f1.tfun',time)", "1e1*k")
        .replace("end functions", "    3 g() tfun('g.tfun',time)\nend functions")
    )
    model = _model_dir(tmp_path / "model") / "m.bngl"
    _tables(model.parent, {"g": 1.0})
    np.testing.assert_allclose(_a(bngsim.Model.from_bngl(model)), 20.0 * T, rtol=1e-8)


# BioNetGen 2.9.5 wrote max(0.0, tfun("f1.tfun", time) - 15) so: the table
# where the 0.0 was, and the 0.0 where the table was.
SWAPPED = """\
begin parameters
    1 dose  0.3  # Constant
    2 _rateLaw1  {param}  # Constant
    3 k  3  # Constant
end parameters
begin functions
    1 F() {function}
end functions
begin species
    1 A() 0
end species
begin reactions
    1 0 1 F #_R1
    2 0 1 _rateLaw1 #_R2
end reactions
begin groups
    1 Atot                 1
end groups
"""


@pytest.mark.parametrize(
    ("function", "param"),
    [
        ("max(tfun('F.tfun',time),(0.0-15))", "0"),
        ("(tfun('F.tfun',time)*k)+0.0", "0"),
        ("max(tfun('my F.tfun',time),-0.0)", "0"),
        # A rule's own rate, written as a parameter.
        ("0", "max(tfun('F.tfun',dose),(0.0-1))"),
    ],
)
def test_a_table_beside_a_zero_point_zero_is_refused(tmp_path, cache, fake_bng2, function, param):
    # It loaded and ran the swapped expression: A = 5t^2 for max(0.0, 10t - 15).
    fake_bng2.net = SWAPPED.format(function=function, param=param)
    model = _model_dir(tmp_path / "model") / "m.bngl"
    with pytest.raises(bngsim.ModelError, match="Write 0 for 0.0") as e:
        bngsim.Model.from_bngl(model)
    assert e.value.code == "model.unsupported_construct"
    # The expression as BNG2.pl wrote it, without its "# Constant".
    assert f"= {function if function != '0' else param} into" in str(e.value)


@pytest.mark.parametrize(
    ("function", "param"),
    [
        ("(tfun('B.tfun',time)+1)/(tfun('A.tfun',time)+1)", "0"),
        ("0", "tfun('A.tfun',dose)*tfun('B.tfun',dose)"),
    ],
)
def test_two_tables_in_one_expression_are_refused(tmp_path, cache, fake_bng2, function, param):
    # BioNetGen 2.9.5 wrote (tfun(B)+1)/(tfun(A)+1) as (tfun(A)+1)/(tfun(B)+1),
    # and it loaded: 72% off.
    fake_bng2.net = SWAPPED.format(function=function, param=param)
    model = _model_dir(tmp_path / "model") / "m.bngl"
    with pytest.raises(bngsim.ModelError, match="more than one tfun"):
        bngsim.Model.from_bngl(model)


@pytest.mark.parametrize(
    ("function", "exact"),
    [
        ("max(tfun('F.tfun',time),(0-15))", lambda t: 10.0 * t**2 / 2),
        ("max(0,tfun('F.tfun',time)-15)", lambda t: 5.0 * np.clip(t - 1.5, 0.0, None) ** 2),
        ("tfun('F.tfun',time)*10.0+0.05", lambda t: 50.0 * t**2 + 0.05 * t),
    ],
)
def test_a_table_beside_other_numbers_loads(tmp_path, cache, fake_bng2, function, exact):
    # Control: 0, 10.0 and 0.05 are no 0.0 to BioNetGen.
    fake_bng2.net = SWAPPED.format(function=function, param="0")
    model = _model_dir(tmp_path / "model") / "m.bngl"
    _tables(model.parent, {"F": 10.0})
    m = bngsim.Model.from_bngl(model)
    r = bngsim.Simulator(m, method="ode").run(sample_times=list(T), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(np.asarray(r.observables["Atot"]), exact(T), rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize(
    "body",
    [
        "tfun([0,100],[0,1000],time + 1)",
        "tfun([0,100],[0,1000],k + time)",
        "tfun('lin.tfun',dose + 1)",
        "2*tfun('lin.tfun',dose + 1)",
        "tfun('lin.tfun',dose + 1,method=>\"step\")",
    ],
)
def test_a_table_index_of_more_than_one_name_is_refused(tmp_path, body):
    # The index stopped at its first blank: time + 1 ran as time, k + time as k.
    net = tmp_path / "m.net"
    net.write_text(
        NET.replace("tfun('lin.tfun',dose)", body).replace(
            "end parameters", "    2 k  3  # Constant\nend parameters"
        ),
        encoding="utf-8",
    )
    (tmp_path / "lin.tfun").write_text(_table(10.0), encoding="utf-8")
    with pytest.raises(bngsim.ModelError, match="is not one name"):
        bngsim.Model.from_net(net)


@pytest.mark.parametrize(
    ("body", "exact"),
    [
        ("tfun('lin.tfun',dose )", 3.0 * T),
        ("tfun('lin.tfun', dose)", 3.0 * T),
        ("tfun('lin.tfun',dose() ,method=>\"linear\")", 3.0 * T),
        ("tfun('lin.tfun',dose ())", 3.0 * T),
        ("tfun([0,100],[0,1000], time )", 5.0 * T**2),
    ],
)
def test_a_one_name_index_with_blanks_around_it_loads(tmp_path, body, exact):
    # Control.
    net = tmp_path / "m.net"
    net.write_text(NET.replace("tfun('lin.tfun',dose)", body), encoding="utf-8")
    (tmp_path / "lin.tfun").write_text(_table(10.0), encoding="utf-8")
    np.testing.assert_allclose(_a(bngsim.Model.from_net(net)), exact, rtol=1e-8)


@pytest.mark.parametrize(
    ("parameters", "driver"),
    [
        ('  kt tfun("f1.tfun", time)', False),
        ("  kt 1 + tfun([0,10],[0,1], dose)", False),
        ('  kt tfun("f1.tfun", time)', True),
    ],
)
def test_a_table_in_the_parameters_block_is_refused(
    tmp_path, cache, fake_bng2, parameters, driver
):
    # BioNetGen 2.9.5 wrote kt tfun(...) into the network as kt 0.0, and
    # 1 + tfun(...) as 1+0.0, with nothing said.
    model = _model_dir(tmp_path / "model") / "m.bngl"
    model.write_text(BNGL.replace("  dose 0.3\n", f"  dose 0.3\n{parameters}\n"), encoding="utf-8")
    if driver:
        # Read from BNG2.pl's working directory, the driver's.
        (model.parent / "inner").mkdir()
        model.rename(model.parent / "inner" / "m.bngl")
        model = model.parent / "drive.bngl"
        model.write_text('readFile({file=>"inner/m.bngl"})\ngenerate_network({overwrite=>1})\n')
    with pytest.raises(bngsim.ModelError, match="table in its parameters block") as e:
        bngsim.Model.from_bngl(model)
    assert e.value.code == "model.unsupported_construct"
    assert fake_bng2.calls == []


def test_a_table_in_a_parameters_comment_loads(tmp_path, cache, fake_bng2):
    # Control.
    model = _model_dir(tmp_path / "model") / "m.bngl"
    model.write_text(
        BNGL.replace("  dose 0.3\n", '  dose 0.3  # was tfun("f1.tfun", time)\n'),
        encoding="utf-8",
    )
    np.testing.assert_allclose(_a(bngsim.Model.from_bngl(model)), 3.0 * T, rtol=1e-8)


def test_an_old_bionetgen_abort_on_tfun_says_which_version_to_use(tmp_path, monkeypatch):
    # BioNetGen 2.9.3's abort, quoted as it was with no word of the version.
    bng2 = tmp_path / "BNG2.pl"
    bng2.write_text("# not run\n")
    said = [
        "BioNetGen version 2.9.3\n"
        'ABORT: Expecting operator argument in tfun("lin.tfun", dose) at "lin.tfun", dose)\n'
    ]

    class Popen:
        # BNG2.pl, as the loader starts it, aborting with what it said.
        returncode = 1
        stdout = stderr = None

        def __init__(self, args, **kwargs):
            self.args = args

        def communicate(self, timeout=None):
            return said[0], ""

        def kill(self):
            pass

        def wait(self, timeout=None):
            return 1

    monkeypatch.setattr(_bngl_loader, "resolve_bng2", lambda explicit=None: bng2)
    monkeypatch.setattr(_bngl_loader.subprocess, "Popen", Popen)
    (tmp_path / "m.bngl").write_text(BNGL, encoding="utf-8")
    with pytest.raises(bngsim.ModelError, match="needs BioNetGen 2.9.5 or later") as e:
        bngsim.Model.from_bngl(tmp_path / "m.bngl", bng2_pl=bng2, cache=False)
    assert "Expecting operator argument" in str(e.value)
    assert "is BioNetGen 2.9.3" in str(e.value)
    # The abort quotes the whole expression, which need not begin with tfun(,
    # and its line can be longer than the output an error quotes.
    for said[0] in (
        "BioNetGen version 2.9.3\nABORT: Expecting operator argument in "
        'max(0, tfun("f.tfun", time) - 15) at "f.tfun", time) - 15)\n',
        "BioNetGen version 2.9.3\nABORT: Expecting operator argument in tfun(["
        + ",".join(["0"] * 1000)
        + "], [0], time) at x\n",
    ):
        with pytest.raises(bngsim.ModelError, match="needs BioNetGen 2.9.5 or later"):
            bngsim.Model.from_bngl(tmp_path / "m.bngl", bng2_pl=bng2, cache=False)
    # Controls: BioNetGen 2.9.5 says the same of a tfun() it cannot parse, such
    # as two in one function; another abort; no banner. None gets the word.
    for said[0] in (
        'BioNetGen version 2.9.5\nABORT: Expecting operator argument in tfun("a") at x\n',
        "BioNetGen version 2.9.3\nABORT: Some other problem\n",
        'ABORT: Expecting operator argument in tfun("a") at x\n',
    ):
        with pytest.raises(bngsim.ModelError) as e:
            bngsim.Model.from_bngl(tmp_path / "m.bngl", bng2_pl=bng2, cache=False)
        assert "needs BioNetGen" not in str(e.value)


# ─── Against BioNetGen 2.9.5 itself ──────────────────────────────────────────


def _bng_version() -> str | None:
    """BNG2.pl's own version string, or None where there is no BNG2.pl."""
    import shutil

    bng = resolve_bng()
    perl = shutil.which("perl")
    if not bng.ok or perl is None:
        return None
    try:
        out = subprocess.run(
            [perl, str(bng.bng2_pl), "-v"], capture_output=True, text=True, timeout=60
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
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
# BioNetGen 2.9.7 fixed the faults 2.9.5 and 2.9.6 have, so what is refused there
# gives the model's answer here.
_FIXED = _at_least(_VERSION, (2, 9, 7))


def _ode_a(path: Path) -> np.ndarray:
    model = bngsim.Model.from_bngl(path, cache=False)
    r = bngsim.Simulator(model, method="ode").run(sample_times=list(T), rtol=1e-10, atol=1e-12)
    return np.asarray(r.observables["Atot"])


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


@needs_bng_2_9_5
@pytest.mark.parametrize(
    ("f2", "refused", "slope"),
    [
        ('tfun("f2.tfun", time)', True, 15.0),
        ("0", True, 5.0),
        ('1*tfun("f2.tfun", time)', False, 15.0),
    ],
)
def test_bionetgen_2_9_5_merging_two_rules_tables_is_refused(tmp_path, f2, refused, slope):
    """Two rules make one reaction: BioNetGen 2.9.5 ran them both with f1 when
    f2 differed from it only inside tfun(), and wrote "Duplicate of rxn"; with
    f2 = 1*tfun(...) it keeps them apart, and A' = 10t + 20t."""
    text = BNGL.replace(
        '  F() = tfun("lin.tfun", dose)',
        f'  f1() = tfun("f1.tfun", time)\n  f2() = {f2}',
    ).replace("  0 -> A() F()", "  0 -> A() f1()\n  0 -> A() f2()")
    (tmp_path / "m.bngl").write_text(text, encoding="utf-8")
    _tables(tmp_path, {"f1": 10.0, "f2": 20.0})
    if refused and not _FIXED:
        with pytest.raises(bngsim.ModelError, match="differ only inside tfun"):
            bngsim.Model.from_bngl(tmp_path / "m.bngl", cache=False)
        return
    np.testing.assert_allclose(_ode_a(tmp_path / "m.bngl"), slope * T**2, rtol=1e-7)


@needs_bng_2_9_5
@pytest.mark.parametrize(
    ("function", "message"),
    [
        ('max(0.0, tfun("F.tfun", time) - 15)', None if _FIXED else "Write 0 for 0.0"),
        ('max(0, tfun("F.tfun", time) - 15)', None),
        ("tfun([0,100], [0,1000], time + 1)", "is not one name|must be a single variable name"),
    ],
    ids=["0.0", "0", "index"],
)
def test_bionetgen_2_9_5_tables_written_wrongly_are_refused(tmp_path, function, message):
    """BioNetGen 2.9.5 wrote the table over the model's 0.0, and copied an
    index of two names, which ran as its first; both are refused, and 0 for
    0.0 gives the model's answer. 2.9.7 writes the 0.0 right and stops at the
    index itself."""
    text = BNGL.replace('  F() = tfun("lin.tfun", dose)', f"  F() = {function}")
    (tmp_path / "m.bngl").write_text(text, encoding="utf-8")
    _tables(tmp_path, {"F": 10.0})
    if message is not None:
        with pytest.raises(bngsim.ModelError, match=message):
            bngsim.Model.from_bngl(tmp_path / "m.bngl", cache=False)
        return
    exact = 5.0 * np.clip(T - 1.5, 0.0, None) ** 2
    np.testing.assert_allclose(_ode_a(tmp_path / "m.bngl"), exact, rtol=1e-6, atol=1e-8)


@needs_bng_2_9_5
def test_bionetgen_2_9_5_twin_tables_named_with_a_blank_are_refused(tmp_path):
    text = BNGL.replace(
        '  F() = tfun("lin.tfun", dose)',
        '  f1() = tfun("my f1.tfun", time)\n  f2() = tfun("my f2.tfun", time)',
    ).replace("  0 -> A() F()", "  0 -> A() f1()\n  0 -> A() f2()")
    (tmp_path / "m.bngl").write_text(text, encoding="utf-8")
    for name, slope in (("f1", 10.0), ("f2", 20.0)):
        (tmp_path / f"my {name}.tfun").write_text(_table(slope, "time", name), encoding="utf-8")
    if _FIXED:
        np.testing.assert_allclose(_ode_a(tmp_path / "m.bngl"), 15.0 * T**2, rtol=1e-7)
        return
    with pytest.raises(bngsim.ModelError, match="differ only inside tfun"):
        bngsim.Model.from_bngl(tmp_path / "m.bngl", cache=False)


@needs_bng_2_9_5
@pytest.mark.parametrize("split", [False, True])
def test_bionetgen_2_9_5_two_tables_in_one_function(tmp_path, split):
    """BioNetGen 2.9.5 wrote (tfun(B)+1)/(tfun(A)+1) as (tfun(A)+1)/(tfun(B)+1);
    it is refused, and each table in a function of its own gives the model's
    answer: A' = (0.2t+1)/(0.1t+1), A = 2t - 10 ln(1+0.1t)."""
    a = "tfun([0,10],[0,1],time)"
    b = "tfun([0,10],[0,2],time)"
    body = (
        f"fa() = {a}\n  fb() = {b}\n  F() = (fb()+1)/(fa()+1)"
        if split
        else f"F() = ({b}+1)/({a}+1)"
    )
    text = BNGL.replace('  F() = tfun("lin.tfun", dose)', f"  {body}")
    (tmp_path / "m.bngl").write_text(text, encoding="utf-8")
    if not split and not _FIXED:
        with pytest.raises(bngsim.ModelError, match="more than one tfun"):
            bngsim.Model.from_bngl(tmp_path / "m.bngl", cache=False)
        return
    exact = 2.0 * T - 10.0 * np.log1p(0.1 * T)
    np.testing.assert_allclose(_ode_a(tmp_path / "m.bngl"), exact, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize(
    ("rate", "table", "factor"),
    [
        ("tfun('F.tfun',time)", "_rateLaw1", 1.0),
        ("2*tfun('F.tfun',time)", "_rateLaw1__tfun0", 2.0),
    ],
)
def test_a_rates_table_takes_new_data_under_any_header(tmp_path, rate, table, factor):
    """As BioNetGen 2.9.7 writes a table given as a rule's rate. The file it was
    loaded from, and another with that header, are taken as new data too."""
    (tmp_path / "m.net").write_text(
        f"begin functions\n    1 _rateLaw1() {rate}\nend functions\n"
        "begin species\n    1 A() 0\nend species\n"
        "begin reactions\n    1 0 1 _rateLaw1 #_R1\nend reactions\n"
        "begin groups\n    1 Atot 1\nend groups\n",
        encoding="utf-8",
    )
    _tables(tmp_path, {"F": 10.0})
    (tmp_path / "new.tfun").write_text(_table(20.0, "time", "F"), encoding="utf-8")
    for file, slope in (("F.tfun", 10.0), ("new.tfun", 20.0)):
        model = bngsim.Model.from_net(str(tmp_path / "m.net"))
        assert model.table_function_names == [table]
        model.add_table_function(table, file=tmp_path / file)
        np.testing.assert_allclose(_a(model), factor * slope / 2 * T**2, rtol=1e-6)


def test_another_functions_table_still_needs_its_header(tmp_path):
    """Control: a function the modeller named has its header checked."""
    (tmp_path / "m.net").write_text(
        "begin functions\n    1 F() 2*tfun('F.tfun',time)\nend functions\n"
        "begin species\n    1 A() 0\nend species\n"
        "begin reactions\n    1 0 1 F #_R1\nend reactions\n",
        encoding="utf-8",
    )
    _tables(tmp_path, {"F": 10.0})
    (tmp_path / "new.tfun").write_text(_table(20.0, "time", "G"), encoding="utf-8")
    model = bngsim.Model.from_net(str(tmp_path / "m.net"))
    with pytest.raises(bngsim.ModelError, match="header column 2 'G'"):
        model.add_table_function("F__tfun0", file=tmp_path / "new.tfun")


@pytest.mark.skipif(
    not _FIXED, reason=f"needs BioNetGen 2.9.7 or later; BNG2.pl here is {_VERSION or 'missing'}"
)
def test_bionetgen_2_9_7_reads_a_table_as_a_rules_rate(tmp_path):
    """Written with no function around it, it was a parameter of value 0. 2.9.7
    names the function _rateLaw1, which the table's author cannot know, so its
    header may name the column as it likes, as run_network and NFsim have it."""
    text = BNGL.replace("  0 -> A() F()", '  0 -> A() 2*tfun("F.tfun", time)').replace(
        '  F() = tfun("lin.tfun", dose)', "  F() = 1"
    )
    (tmp_path / "m.bngl").write_text(text, encoding="utf-8")
    _tables(tmp_path, {"F": 10.0})
    np.testing.assert_allclose(_ode_a(tmp_path / "m.bngl"), 10.0 * T**2, rtol=1e-7)
