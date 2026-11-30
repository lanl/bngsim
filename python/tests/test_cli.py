"""The ``bngsim`` command (issue #1708, part 1): doctor, guide, skill, examples,
inspect, and convert and cache handed to the existing commands.

The command is a thin layer over public calls, so each test compares what it
prints with what the call returns. The rules that make it usable by a program
are tested as rules: one JSON object on standard output and nothing else there,
an error as a JSON object on standard error, and an exit code per outcome.
"""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import textwrap
from pathlib import Path

import bngsim
import numpy as np
import pytest
from bngsim import _cli

_ALGEBRAIC = """<?xml version="1.0" encoding="UTF-8"?>
<sbml xmlns="http://www.sbml.org/sbml/level3/version1/core" level="3" version="1">
<model id="m"><listOfCompartments>
<compartment id="c" size="1" constant="true"/></listOfCompartments>
<listOfSpecies>
<species id="A" compartment="c" initialConcentration="1" hasOnlySubstanceUnits="false"
 boundaryCondition="false" constant="false"/>
<species id="B" compartment="c" initialConcentration="1" hasOnlySubstanceUnits="false"
 boundaryCondition="false" constant="false"/>
</listOfSpecies><listOfRules><algebraicRule>
<math xmlns="http://www.w3.org/1998/Math/MathML"><apply><minus/><ci>A</ci><ci>B</ci></apply>
</math></algebraicRule></listOfRules></model></sbml>"""


def _bngsim(
    *args: str,
    script: str | None = None,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess:
    """``python -m bngsim ARGS``, or ``script`` then ``main(ARGS)``."""
    if script is None:
        cmd = [sys.executable, "-m", "bngsim", *args]
    else:
        code = script + f"\nfrom bngsim._cli import main\nraise SystemExit(main({list(args)!r}))\n"
        cmd = [sys.executable, "-c", code]
    return subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", timeout=300, cwd=cwd, env=env
    )


def _json_out(run: subprocess.CompletedProcess) -> dict:
    """The one JSON object a successful ``--json`` command prints, and nothing more."""
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout)  # raises on anything before or after the object


def _json_error(run: subprocess.CompletedProcess, exit_code: int, code: str) -> dict:
    """The JSON error a failed ``--json`` command prints, with nothing on stdout."""
    assert run.returncode == exit_code, (run.returncode, run.stderr)
    assert run.stdout == ""
    error = json.loads(run.stderr)
    assert set(error) == {
        "type",
        "code",
        "message",
        "details",
        "remedies",
        "docs_url",
        "notices",
    }
    assert error["code"] == code
    return error


def _plain(value):
    """``value`` as JSON reads it back."""
    return json.loads(json.dumps(value))


# ─── The commands ────────────────────────────────────────────────────────────


def test_doctor_is_capabilities_with_the_python_platform_and_compiler():
    report = _json_out(_bngsim("doctor", "--json"))
    caps = bngsim.capabilities()
    for key in caps:
        assert report[key] == _plain(caps[key]), key
    assert report["python"]["executable"] == sys.executable
    assert Path(report["package_path"]) == Path(bngsim.__file__).resolve().parent
    assert set(report["compiler"]) == {"command", "builds", "problem", "fallback"}
    # A compiler that builds has no problem; one that does not says why.
    assert (report["compiler"]["builds"] is True) == (report["compiler"]["problem"] is None)
    # MIR builds instead only where there is a problem, and only in a MIR build
    # (issue #1852).
    assert report["compiler"]["fallback"] in (None, "mir")
    if report["compiler"]["fallback"] == "mir":
        assert report["compiler"]["problem"] is not None and bngsim.HAS_MIR
    assert set(report["platform"]) == {"system", "release", "machine"}


def test_doctor_text_names_every_missing_feature_with_its_fix():
    run = _bngsim("doctor")
    assert run.returncode == 0, run.stderr
    assert f"bngsim {bngsim.__version__}" in run.stdout
    for name, fix in bngsim.capabilities()["missing"].items():
        assert f"{name}: {fix}" in run.stdout


@pytest.mark.parametrize("command", ["guide", "skill"])
def test_guide_and_skill_as_json_carry_the_guide(command):
    payload = _json_out(_bngsim(command, "--json"))
    assert payload == {
        "version": bngsim.__version__,
        "format": "skill" if command == "skill" else "markdown",
        "text": bngsim.agent_guide(skill=command == "skill"),
        "out": None,
    }


@pytest.mark.parametrize("command", ["guide", "skill"])
def test_out_writes_the_bytes_the_command_prints_and_makes_the_folder(command, tmp_path):
    printed = subprocess.run(
        [sys.executable, "-m", "bngsim", command], capture_output=True, check=True, timeout=300
    ).stdout
    target = tmp_path / "skills" / "bngsim" / "SKILL.md"
    target.parent.parent.mkdir()
    target.parent.with_name("other").write_text("not touched", encoding="utf-8")
    run = _bngsim(command, "--out", str(target))
    assert run.returncode == 0, run.stderr
    assert run.stdout == f"{command} written to {target}\n"
    assert target.read_bytes() == printed
    assert printed == bngsim.agent_guide(skill=command == "skill").encode("utf-8")
    # A second write replaces the file; --json says where, and the text stays
    # in the file rather than coming back too.
    target.write_text("old", encoding="utf-8")
    payload = _json_out(_bngsim(command, "--out", str(target), "--json"))
    assert payload == {
        "version": bngsim.__version__,
        "format": "skill" if command == "skill" else "markdown",
        "text": None,
        "out": str(target),
    }
    assert target.read_bytes() == printed
    assert (tmp_path / "skills" / "other").read_text(encoding="utf-8") == "not touched"


@pytest.mark.parametrize("command", ["guide", "skill"])
def test_out_expands_a_leading_tilde_itself(command, tmp_path):
    env = {**os.environ, "HOME": str(tmp_path), "USERPROFILE": str(tmp_path)}
    # First that the child's home is tmp_path, so a failure here writes nothing
    # into the real home folder.
    home = subprocess.run(
        [sys.executable, "-c", "import os; print(os.path.expanduser('~'))"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
        timeout=60,
    ).stdout.strip()
    assert Path(home) == tmp_path
    # Passed as a program argument, as PowerShell passes it: no shell expands it.
    run = _bngsim(command, "--out", "~/.claude/skills/bngsim/SKILL.md", cwd=tmp_path, env=env)
    assert run.returncode == 0, run.stderr
    written = tmp_path / ".claude" / "skills" / "bngsim" / "SKILL.md"
    assert written.read_text(encoding="utf-8") == bngsim.agent_guide(skill=command == "skill")
    assert not (tmp_path / "~").exists()


@pytest.mark.parametrize(("command", "name"), [("guide", "agent_guide.md"), ("skill", "SKILL.md")])
def test_out_naming_a_folder_is_a_usage_error_that_writes_nothing(command, name, tmp_path):
    error = _json_error(
        _bngsim(command, "--out", str(tmp_path), "--json"), 2, "usage.invalid_argument"
    )
    assert error["details"] == {"argument": "--out", "value": str(tmp_path)}
    assert str(tmp_path / name) in error["message"]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("out", "why"),
    [
        ("", "an empty path names no file"),
        ("-", "this writes a file named '-'"),
        # abspath would drop the separator and make a file "new".
        ("new" + os.sep, "a path ending in a separator is a folder"),
        ("a_file" + os.sep + "SKILL.md", "cannot write"),  # a parent that is a file
        ("~nosuchuser" + os.sep + "SKILL.md", "~nosuchuser is not a home folder"),
    ],
)
def test_out_a_file_cannot_be_written_to_is_a_usage_error_that_writes_nothing(out, why, tmp_path):
    (tmp_path / "a_file").write_text("a file", encoding="utf-8")
    # Where ~user names a folder whatever the user (Windows guesses one beside
    # the home folder), expanduser is held to what it does on POSIX.
    script = "import os.path\n_e = os.path.expanduser\n"
    script += "os.path.expanduser = lambda p: p if p.startswith('~nosuchuser') else _e(p)\n"
    run = _bngsim("skill", "--out", out, "--json", script=script, cwd=tmp_path)
    error = _json_error(run, 2, "usage.invalid_argument")
    assert error["details"] == {"argument": "--out", "value": out}
    assert error["message"].startswith(f"--out {out or repr(out)}: {why}")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a_file"]
    assert (tmp_path / "a_file").read_text(encoding="utf-8") == "a file"


_FULL_DISK = textwrap.dedent(
    """
    import errno
    import bngsim._cli as cli

    class Full:
        def __init__(self, f):
            self.f = f
        def __enter__(self):
            return self
        def __exit__(self, *exc):
            self.f.close()
        def write(self, data):
            self.f.write(data[:100])
            raise OSError(errno.ENOSPC, "No space left on device")

    cli.open = lambda *args, **kwargs: Full(open(*args, **kwargs))
    """
)


def test_out_a_write_that_fails_part_way_exits_1_and_leaves_the_file_as_it_was(tmp_path):
    # A full disk part way through: not a usage error, no half file, and the
    # skill already there is kept, not lost with the failed upgrade.
    target = tmp_path / "SKILL.md"
    target.write_text("old", encoding="utf-8")
    error = _json_error(
        _bngsim("skill", "--out", str(target), "--json", script=_FULL_DISK), 1, "error"
    )
    assert error["type"] == "OSError"
    assert "No space left" in error["message"]
    assert [p.name for p in tmp_path.iterdir()] == ["SKILL.md"]
    assert target.read_text(encoding="utf-8") == "old"
    # With no file there before, there is none after.
    target.unlink()
    _json_error(_bngsim("skill", "--out", str(target), "--json", script=_FULL_DISK), 1, "error")
    assert list(tmp_path.iterdir()) == []


def test_out_a_read_only_file_is_a_usage_error_and_kept(tmp_path):
    target = tmp_path / "SKILL.md"
    target.write_text("old", encoding="utf-8")
    target.chmod(stat.S_IREAD)
    try:
        error = _json_error(
            _bngsim("skill", "--out", str(target), "--json"), 2, "usage.invalid_argument"
        )
        assert error["message"] == f"--out {target}: cannot write {target}: it is read-only"
        assert target.read_text(encoding="utf-8") == "old"
    finally:
        target.chmod(stat.S_IREAD | stat.S_IWRITE)


def test_out_a_file_another_program_holds_is_a_usage_error_and_kept(tmp_path):
    # Windows refuses to replace a file another program holds open.
    script = textwrap.dedent(
        """
        import os

        def held(src, dst):
            raise PermissionError(13, "Access is denied", src, None, dst)

        os.replace = held
        """
    )
    target = tmp_path / "SKILL.md"
    target.write_text("old", encoding="utf-8")
    run = _bngsim("skill", "--out", str(target), "--json", script=script)
    error = _json_error(run, 2, "usage.invalid_argument")
    assert error["message"] == f"--out {target}: cannot write {target}: Access is denied"
    assert [p.name for p in tmp_path.iterdir()] == ["SKILL.md"]
    assert target.read_text(encoding="utf-8") == "old"


@pytest.mark.skipif(
    sys.platform == "win32", reason="POSIX-specific: os.mkfifo, and a symlink needs privileges"
)
def test_out_a_target_that_is_not_a_regular_file_or_a_link_to_nothing_is_refused(tmp_path):
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    error = _json_error(
        _bngsim("skill", "--out", str(fifo), "--json"), 2, "usage.invalid_argument"
    )
    assert error["message"] == f"--out {fifo}: cannot write {fifo}: it is not a regular file"
    assert stat.S_ISFIFO(fifo.stat().st_mode)
    dangling = tmp_path / "dangling"
    dangling.symlink_to(tmp_path / "nowhere")
    out = str(dangling / "SKILL.md")
    error = _json_error(_bngsim("skill", "--out", out, "--json"), 2, "usage.invalid_argument")
    assert error["message"] == f"--out {out}: cannot write {out}: {dangling} is a link to nothing"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["dangling", "fifo"]


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="POSIX-specific: creating a symlink needs privileges, and file modes are POSIX's",
)
def test_out_writes_through_a_link_and_keeps_a_files_mode(tmp_path):
    expected = bngsim.agent_guide(skill=True)
    # A skill kept in a dotfiles folder, linked into ~/.claude/skills.
    kept = tmp_path / "dotfiles" / "SKILL.md"
    kept.parent.mkdir()
    kept.write_text("old", encoding="utf-8")
    kept.chmod(0o640)
    link = tmp_path / "skills" / "bngsim" / "SKILL.md"
    link.parent.mkdir(parents=True)
    link.symlink_to(kept)
    _json_error(_bngsim("skill", "--out", str(link), "--json", script=_FULL_DISK), 1, "error")
    assert link.is_symlink() and kept.read_text(encoding="utf-8") == "old"
    assert sorted(p.name for p in kept.parent.iterdir()) == ["SKILL.md"]
    run = _bngsim("skill", "--out", str(link))
    assert run.returncode == 0, run.stderr
    assert link.is_symlink() and link.resolve() == kept.resolve()
    assert kept.read_text(encoding="utf-8") == expected
    assert stat.S_IMODE(kept.stat().st_mode) == 0o640
    # A new file has the mode the umask gives any new file, not a temporary
    # file's 0600.
    umask = os.umask(0)
    os.umask(umask)
    fresh = tmp_path / "fresh" / "SKILL.md"
    assert _bngsim("skill", "--out", str(fresh)).returncode == 0
    assert stat.S_IMODE(fresh.stat().st_mode) == 0o666 & ~umask


def test_examples_lists_every_example_with_its_files():
    listed = _json_out(_bngsim("examples", "--json"))["examples"]
    assert [e["name"] for e in listed] == bngsim.examples.names()
    for entry in listed:
        assert entry["formats"] == bngsim.examples.formats(entry["name"])
        for fmt, path in entry["paths"].items():
            assert Path(path) == bngsim.examples.path(entry["name"], fmt)
    one = _json_out(_bngsim("examples", "decay", "--json"))
    assert one == next(e for e in listed if e["name"] == "decay")


def test_an_unknown_example_is_a_usage_error():
    error = _json_error(_bngsim("examples", "nope", "--json"), 2, "usage.invalid_argument")
    assert error["details"]["expected"] == bngsim.examples.names()


@pytest.mark.parametrize("limit", [None, 1])
def test_inspect_is_the_models_description(limit):
    path = str(bngsim.examples.path("binding", "sbml"))
    args = ["inspect", path, "--json"]
    if limit is not None:
        args += ["--limit", str(limit)]
    else:
        args += ["--limit", "all"]
    described = _json_out(_bngsim(*args))
    assert described == _plain(bngsim.Model.load(path).describe(limit=limit))


def test_inspect_text_is_the_descriptions_text():
    path = str(bngsim.examples.path("decay", "net"))
    run = _bngsim("inspect", path)
    assert run.returncode == 0, run.stderr
    assert run.stdout == str(bngsim.Model.load(path).describe()) + "\n"


# ─── Errors and exit codes ───────────────────────────────────────────────────


def test_a_refused_model_exits_3_with_the_refusal(tmp_path):
    model = tmp_path / "algebraic.xml"
    model.write_text(_ALGEBRAIC, encoding="utf-8")
    error = _json_error(_bngsim("inspect", str(model), "--json"), 3, "model.unsupported_construct")
    assert error["details"]["constructs"] == [{"construct": "AlgebraicRule", "where": "0 = A - B"}]
    # Without --json the same refusal, as text, and the same exit code.
    run = _bngsim("inspect", str(model))
    assert run.returncode == 3 and run.stdout == ""
    assert "[model.unsupported_construct]" in run.stderr


def test_a_missing_model_file_exits_1(tmp_path):
    missing = tmp_path / "no_such_model.xml"
    error = _json_error(_bngsim("inspect", str(missing), "--json"), 1, "file.not_found")
    assert error["details"]["path"] == str(missing)


@pytest.mark.parametrize(
    "args",
    [
        [],  # no command
        ["frobnicate"],  # no such command
        ["inspect"],  # MODEL missing
        ["inspect", "m.xml", "--limit", "-1"],
        ["doctor", "--no-such-option"],
    ],
)
def test_a_wrong_command_line_exits_2_with_a_json_usage_error(args):
    error = _json_error(_bngsim("--json", *args), 2, "usage.invalid_argument")
    assert error["type"] == "UsageError"
    assert error["details"]["usage"].startswith("usage: bngsim")


def test_json_is_taken_before_or_after_the_command():
    before = _json_out(_bngsim("--json", "examples", "decay"))
    after = _json_out(_bngsim("examples", "decay", "--json"))
    assert before == after


def test_version():
    run = _bngsim("--version")
    assert (run.returncode, run.stdout) == (0, f"bngsim {bngsim.__version__}\n")
    assert _json_out(_bngsim("--version", "--json")) == {"version": bngsim.__version__}


@pytest.mark.parametrize(
    ("error", "exit_code"),
    [
        (bngsim.SimulationTimeout("slow", timeout=1.0, elapsed=2.0), _cli.EXIT_TIMEOUT),
        (bngsim.SimulationError("solver", code="run.timeout"), _cli.EXIT_TIMEOUT),
        (bngsim.ModelError("no", code="model.unsupported_construct"), _cli.EXIT_REFUSED),
        (bngsim.ModelError("no", code="model.unset_symbol"), _cli.EXIT_REFUSED),
        (bngsim.SsaValidationError([]), _cli.EXIT_REFUSED),
        (bngsim.SensitivityUnsupportedError("no"), _cli.EXIT_REFUSED),
        # A refusal partway through a run is a refusal, though it is a SimulationError.
        (bngsim.SensitivityRefusedDuringRunError("no"), _cli.EXIT_REFUSED),
        (bngsim.SimulationError("CVODE failed with flag=-4"), _cli.EXIT_RUN_FAILED),
        (bngsim.UsageError("bad"), _cli.EXIT_USAGE),
        (bngsim.ModelError("bad", code="usage.missing_argument"), _cli.EXIT_USAGE),
        (bngsim.ModelError("unreadable"), _cli.EXIT_ERROR),
        (bngsim.DependencyError("pip install x"), _cli.EXIT_ERROR),
        (ValueError("a bug"), _cli.EXIT_ERROR),
    ],
)
def test_each_outcome_has_its_own_exit_code(error, exit_code):
    assert _cli.exit_code_for(error) == exit_code


def test_exit_codes_are_distinct_and_documented():
    codes = [
        _cli.EXIT_OK,
        _cli.EXIT_ERROR,
        _cli.EXIT_USAGE,
        _cli.EXIT_REFUSED,
        _cli.EXIT_RUN_FAILED,
        _cli.EXIT_TIMEOUT,
        _cli.EXIT_CHECK_FAILED,
        _cli.EXIT_NOT_CONVERGED,
    ]
    assert len(set(codes)) == len(codes)
    assert sorted(_cli.EXIT_CODES) == sorted(codes)
    page = (Path(__file__).parents[2] / "docs" / "reference" / "command-line.md").read_text(
        encoding="utf-8"
    )
    for code in codes:
        # Each row starts with the meaning's first words, as --help gives them.
        assert f"| {code} | {_cli.EXIT_CODES[code].split(':')[0]}" in page, code


def test_an_error_that_is_not_bngsims_has_the_same_keys():
    d = _cli.error_dict(OSError("disk full"))
    assert d == {
        "type": "OSError",
        "code": "error",
        "message": "disk full",
        "details": {},
        "remedies": [],
        "docs_url": None,
        "notices": [],
    }


# ─── Standard output carries the one object ──────────────────────────────────

_NOISY = textwrap.dedent(
    """
    import ctypes, os, sys
    from bngsim import _cli

    def noisy(args):
        print("python noise")
        sys.stdout.flush()
        os.write(1, b"fd noise\\n")
        sys.__stdout__.write("held noise\\n")  # buffered, not flushed
        ctypes.CDLL(None).puts(b"c noise")  # buffered by C's stdio, not flushed
        return {"answer": 42}, "text\\n"

    _cli._COMMANDS["doctor"] = noisy
    """
)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-specific: ctypes.CDLL(None)")
def test_what_else_writes_to_stdout_goes_to_stderr():
    run = _bngsim("doctor", "--json", script=_NOISY)
    assert _json_out(run) == {"answer": 42}
    for noise in ("python noise", "fd noise", "held noise", "c noise"):
        assert noise in run.stderr


def test_a_reader_that_goes_away_is_not_an_error():
    proc = subprocess.Popen(
        [sys.executable, "-m", "bngsim", "guide"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None and proc.stderr is not None
    proc.stdout.readline()
    proc.stdout.close()  # as `bngsim guide | head -1` does
    stderr = proc.stderr.read()
    assert proc.wait(timeout=120) == 0
    assert stderr == b""


def test_a_broken_pipe_inside_a_command_is_an_error():
    script = textwrap.dedent(
        """
        from bngsim import _cli

        def fails(args):
            raise BrokenPipeError("a subprocess's pipe")

        _cli._COMMANDS["doctor"] = fails
        """
    )
    run = _bngsim("doctor", "--json", script=script)
    error = _json_error(run, 1, "error")
    assert error["type"] == "BrokenPipeError"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX-specific: a shell closes fd 1")
def test_a_closed_stdout_is_an_error():
    run = subprocess.run(
        ["sh", "-c", f'"{sys.executable}" -m bngsim --version >&-'],
        capture_output=True,
        text=True,
    )
    assert run.returncode == 1
    assert run.stderr == "bngsim: error: standard output is closed\n"


def test_an_error_with_details_json_has_no_form_for_is_still_json():
    error = bngsim.ModelError("x", details={"path": Path("/a"), "names": {"b", "a"}})
    assert json.loads(_cli._dumps(_cli.error_dict(error)))["details"] == {
        "path": str(Path("/a")),
        "names": ["a", "b"],
    }


def test_numbers_json_cannot_hold_are_strings():
    text = _cli._dumps({"a": float("nan"), "b": np.float64("inf"), "c": [-np.inf, np.int64(3)]})
    assert json.loads(text) == {"a": "nan", "b": "inf", "c": ["-inf", 3]}


# ─── convert and cache: the existing commands, unchanged ─────────────────────


def test_cache_is_the_bngsim_cache_command(tmp_path):
    ours = _bngsim("cache", "-C", str(tmp_path), "info", "--json")
    theirs = subprocess.run(
        [sys.executable, "-m", "bngsim.cache", "-C", str(tmp_path), "info", "--json"],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert (ours.returncode, ours.stdout) == (theirs.returncode, theirs.stdout)


def test_convert_runs_the_converter(tmp_path):
    source = bngsim.examples.path("binding", "sbml")
    ours, theirs = tmp_path / "ours.net", tmp_path / "theirs.net"
    run = _bngsim("convert", "sbml2net", str(source), "-o", str(ours))
    assert run.returncode == 0, run.stderr
    from bngsim.convert._cli import main as sbml2net

    assert sbml2net([str(source), "-o", str(theirs)]) == 0
    assert ours.read_text(encoding="utf-8") == theirs.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("ours", "theirs"),
    [
        (["convert", "sbml2net"], ["bngsim.convert"]),
        (
            ["convert", "net2sbml"],
            ["-c", "from bngsim.convert._cli import net2sbml_main as m; m()"],
        ),
        (
            ["convert", "sbml2bngl"],
            ["-c", "from bngsim.convert._cli import sbml2bngl_main as m; m()"],
        ),
        (
            ["convert", "validate"],
            ["-c", "from bngsim.convert._cli import validate_main as m; m()"],
        ),
        (["convert", "omex"], ["-c", "from bngsim.convert._cli import omex_main as m; m()"]),
        (["cache"], ["bngsim.cache"]),
    ],
)
def test_convert_and_cache_help_names_the_bngsim_command(ours, theirs):
    run = _bngsim(*ours, "--help")
    assert run.returncode == 0, run.stderr
    assert run.stdout.startswith(f"usage: bngsim {' '.join(ours)} ")
    # The same help as the old command's, but for its name.
    cmd = [sys.executable, *(["-m"] if theirs[0] != "-c" else []), *theirs, "--help"]
    old = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", check=True)
    old_name = old.stdout.split()[1]
    assert old_name.startswith("bngsim-")
    # argparse wraps usage lines at the name's width, so compare the words.
    assert run.stdout.split() == old.stdout.replace(old_name, f"bngsim {' '.join(ours)}").split()


@pytest.mark.parametrize(
    ("args", "usage"),
    [
        (["convert"], "usage: bngsim convert"),
        (["convert", "nope"], "usage: bngsim convert"),
        (["--quiet", "cache", "info"], "usage: bngsim cache"),
    ],
)
def test_convert_and_cache_usage_errors_exit_2(args, usage):
    run = _bngsim(*args)
    assert run.returncode == 2 and run.stdout == ""
    assert run.stderr.startswith(usage)
    error = _json_error(_bngsim(*args, "--json"), 2, "usage.invalid_argument")
    assert error["details"]["usage"].startswith(usage)


def test_the_console_script_is_this_main():
    tomllib = pytest.importorskip("tomllib", reason="tomllib is 3.11+")
    pyproject = Path(__file__).parents[2] / "pyproject.toml"
    scripts = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["scripts"]
    assert scripts["bngsim"] == "bngsim._cli:main"
