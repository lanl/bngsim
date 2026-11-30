"""The ``bngsim`` command takes a BioModels id wherever it takes MODEL (#1971).

Before, every command that takes MODEL refused an id with a Python call as its
advice, under the generic ``model.error`` with empty details. Now the command
fetches the entry as ``Model.from_biomodels`` does, names it by its id in the
JSON, and a failed fetch has a code of its own.

BioModels answers here with responses shaped like its own (as in
test_from_biomodels.py), serving the ``decay`` example, so no network is used
and the run is judged against the example's closed form. The behavior was also
checked live against BIOMD0000000073 and BIOMD0000000010.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import bngsim
import pytest
from bngsim import ModelError, _biomodels

ID = "BIOMD0000000010"
FILE = f"{ID}_url.xml"
SBML = bngsim.examples.path("decay", "sbml").read_bytes()
SHA = hashlib.sha256(SBML).hexdigest()

#: Run before the command: answers BioModels' two requests with the decay
#: example, logs each URL to $FAKE_LOG, and is unreachable with $FAKE_OFFLINE.
FAKE = f"""
import json, os, urllib.error
from bngsim import _biomodels

def _get(url):
    with open(os.environ["FAKE_LOG"], "a") as f:
        f.write(url + "\\n")
    if os.environ.get("FAKE_OFFLINE"):
        raise urllib.error.URLError("no network")
    if "?format=json" in url:
        entry = url.split("/")[-1].split("?")[0]
        if entry.split(".")[0] != {ID!r} or entry.endswith(".9"):
            raise urllib.error.HTTPError(url, 404, "Not Found", {{}}, None)
        return json.dumps({{
            "files": {{"main": [{{"name": {FILE!r}, "sha256sum": {SHA!r}}}]}},
            "history": {{"revisions": [{{"version": v}} for v in (1, 2, 4)]}},
        }}).encode()
    return open({str(bngsim.examples.path("decay", "sbml"))!r}, "rb").read()

_biomodels._get = _get
"""


class Command:
    """Runs ``bngsim`` against the fake BioModels, in a folder of its own."""

    def __init__(self, tmp_path: Path) -> None:
        self.cwd = tmp_path / "work"
        self.cwd.mkdir()
        self.cache = tmp_path / "cache"
        self.log = tmp_path / "urls.log"
        self.offline = False

    def __call__(self, *args: str) -> subprocess.CompletedProcess:
        code = FAKE + f"\nfrom bngsim._cli import main\nraise SystemExit(main({list(args)!r}))\n"
        env = {
            **os.environ,
            "BNGSIM_BIOMODELS_CACHE_DIR": str(self.cache),
            "FAKE_LOG": str(self.log),
        }
        env.pop("FAKE_OFFLINE", None)
        if self.offline:
            env["FAKE_OFFLINE"] = "1"
        return subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=300,
            cwd=self.cwd,
            env=env,
        )

    @property
    def urls(self) -> list[str]:
        return self.log.read_text().split() if self.log.exists() else []


@pytest.fixture
def bngsim_cmd(tmp_path):
    return Command(tmp_path)


def _json(run: subprocess.CompletedProcess, exit_code: int = 0) -> dict:
    assert run.returncode == exit_code, (run.returncode, run.stderr)
    return json.loads(run.stdout)


def _error(run: subprocess.CompletedProcess, exit_code: int, code: str) -> dict:
    assert run.returncode == exit_code, (run.returncode, run.stderr)
    assert run.stdout == ""
    error = json.loads(run.stderr)
    assert error["code"] == code, error
    return error


# ─── Every command that takes MODEL takes an id ─────────────────────────────

COMMANDS = {
    "inspect": [],
    "run": ["--t-end", "10", "--n-points", "3"],
    "check": ["--t-end", "10", "--n-points", "3"],
    "run-until": ["--t-end", "10", "--stop-when", "A < 1"],
    "run-batch": ["--t-end", "10", "--params", '[{"k": 0.5}, {"k": 1}]'],
    "parameter-scan": ["--t-end", "10", "--parameter", "k", "--par-scan-vals", "0.5,1"],
    "steady-state": [],
    "steady-state-batch": ["--params", '[{"k": 0.5}, {"k": 1}]'],
    "steady-states": ["--n-starts", "3", "--seed", "1"],
}


@pytest.mark.parametrize("command", sorted(COMMANDS))
def test_every_command_that_takes_model_takes_a_biomodels_id(bngsim_cmd, command):
    payload = _json(bngsim_cmd(command, ID, *COMMANDS[command], "--json"))
    if command == "inspect":
        assert payload["source"]["biomodels_id"] == ID
    else:
        assert payload["model"] == ID
    assert bngsim_cmd.urls == [
        f"https://www.biomodels.org/{ID}?format=json",
        f"https://www.biomodels.org/model/download/{ID}.4?filename={FILE}",
    ]


def test_the_run_is_the_entry_and_its_record_names_it(bngsim_cmd):
    d = _json(bngsim_cmd("run", ID, "--t-end", "10", "--n-points", "3", "--json"))
    (column,) = d["digest"]["observables"]["columns"]
    exact = bngsim.examples.exact("decay", [10.0])["A"][0]
    assert column["last"] == pytest.approx(exact, rel=1e-6)
    source = d["record"]["model"]
    assert source["biomodels_id"] == ID
    assert source["biomodels_version"] == 4
    assert source["biomodels_file"] == FILE
    assert source["sha256"] == SHA


def test_a_steady_state_payload_names_where_the_model_came_from(bngsim_cmd):
    d = _json(bngsim_cmd("steady-state", ID, "--json"))
    assert d["model"] == ID
    assert d["source"]["biomodels_id"] == ID
    assert d["source"]["biomodels_version"] == 4
    # A file's payload has its source too.
    path = str(bngsim.examples.path("decay", "sbml"))
    f = _json(bngsim_cmd("steady-state", path, "--json"))
    assert f["model"] == os.path.abspath(path)
    assert f["source"]["path"] == os.path.abspath(path)
    assert "biomodels_id" not in f["source"]


def test_the_text_names_the_id(bngsim_cmd):
    inspect = bngsim_cmd("inspect", ID)
    assert inspect.returncode == 0, inspect.stderr
    assert f"BioModels {ID}, version 4, file {FILE}" in inspect.stdout
    run = bngsim_cmd("run", ID, "--t-end", "10", "--n-points", "3")
    assert run.returncode == 0, run.stderr
    assert run.stdout.startswith(f"{ID}: ")


def test_a_second_command_reads_the_cache_offline(bngsim_cmd):
    first = _json(bngsim_cmd("run", ID, "--t-end", "10", "--n-points", "3", "--json"))
    bngsim_cmd.offline = True
    again = _json(bngsim_cmd("run", ID, "--t-end", "10", "--n-points", "3", "--json"))
    assert len(bngsim_cmd.urls) == 2  # the first command's two requests only
    assert again["digest"] == first["digest"]


def test_the_check_reruns_the_cached_entry(bngsim_cmd):
    d = _json(bngsim_cmd("check", ID, "--t-end", "10", "--n-points", "3", "--json"))
    assert d["check"]["ok"] is True
    assert {c["status"] for c in d["check"]["checks"]} == {"pass"}


# ─── The fetch's options ────────────────────────────────────────────────────


def test_biomodels_version_pins_the_file(bngsim_cmd):
    d = _json(bngsim_cmd("run", ID, "--t-end", "1", "--biomodels-version", "2", "--json"))
    assert d["record"]["model"]["biomodels_version"] == 2
    assert bngsim_cmd.urls[0] == f"https://www.biomodels.org/{ID}.2?format=json"


def test_biomodels_refresh_fetches_again(bngsim_cmd):
    _json(bngsim_cmd("inspect", ID, "--json"))
    _json(bngsim_cmd("inspect", ID, "--json"))
    assert len(bngsim_cmd.urls) == 2
    _json(bngsim_cmd("inspect", ID, "--biomodels-refresh", "--json"))
    assert len(bngsim_cmd.urls) == 4


@pytest.mark.parametrize(
    "option", [["--biomodels-version", "2"], ["--biomodels-refresh"]], ids=lambda o: o[0]
)
def test_the_fetch_options_are_refused_for_a_file(bngsim_cmd, option):
    path = str(bngsim.examples.path("decay", "sbml"))
    error = _error(
        bngsim_cmd("run", path, "--t-end", "1", *option, "--json"), 2, "usage.invalid_argument"
    )
    assert error["details"]["argument"] == option[0]
    assert "is for a BioModels id" in error["message"]


def test_a_version_must_be_a_positive_whole_number(bngsim_cmd):
    for bad in ("0", "1.5", "x"):
        _error(
            bngsim_cmd("inspect", ID, "--biomodels-version", bad, "--json"),
            2,
            "usage.invalid_argument",
        )
    assert bngsim_cmd.urls == []


def test_a_file_of_that_name_wins(bngsim_cmd):
    # A file named as the id is the file, as in Model.load: nothing is fetched.
    (bngsim_cmd.cwd / ID).write_bytes(SBML)
    _error(bngsim_cmd("inspect", ID, "--json"), 1, "model.unknown_format")
    assert bngsim_cmd.urls == []


def test_a_path_is_never_an_id(bngsim_cmd):
    # Only MODEL as an id is fetched; a missing path that ends in one is not.
    error = _error(bngsim_cmd("inspect", f"models/{ID}", "--json"), 1, "model.biomodels_id")
    assert error["details"]["id"] == ID
    assert bngsim_cmd.urls == []


# ─── A failed fetch ─────────────────────────────────────────────────────────


def test_no_network_and_no_copy_is_fetch_failed_with_details(bngsim_cmd):
    bngsim_cmd.offline = True
    error = _error(bngsim_cmd("run", ID, "--t-end", "1", "--json"), 1, "model.fetch_failed")
    assert error["details"] == {
        "id": ID,
        "version": None,
        "host": "https://www.biomodels.org",
        "reason": "no network",
        "cache_dir": str(bngsim_cmd.cache),
        "cached_versions": [],
    }
    assert error["remedies"] == []
    assert "Model.from_biomodels(" not in error["message"]
    assert "as the bngsim command's MODEL" in error["message"]


def test_offline_a_cached_version_is_offered_as_the_command_option(bngsim_cmd):
    _json(bngsim_cmd("inspect", ID, "--biomodels-version", "2", "--json"))
    bngsim_cmd.offline = True
    error = _error(bngsim_cmd("inspect", ID, "--json"), 1, "model.fetch_failed")
    assert error["details"]["cached_versions"] == [2]
    assert error["remedies"] == [
        {"kind": "pass_argument", "argument": "--biomodels-version", "value": 2}
    ]
    # ... and the option the remedy names works offline.
    d = _json(bngsim_cmd("inspect", ID, "--biomodels-version", "2", "--json"))
    assert d["source"]["biomodels_version"] == 2


def test_a_refresh_that_fails_says_a_copy_is_cached(bngsim_cmd):
    _json(bngsim_cmd("inspect", ID, "--json"))
    bngsim_cmd.offline = True
    error = _error(
        bngsim_cmd("inspect", ID, "--biomodels-refresh", "--json"), 1, "model.fetch_failed"
    )
    assert "A copy of it is cached" in error["message"]
    assert "No copy" not in error["message"]
    _json(bngsim_cmd("inspect", ID, "--json"))  # the copy is still there


def test_a_missing_entry_or_version_is_not_found(bngsim_cmd):
    other = "BIOMD0000000999"
    error = _error(bngsim_cmd("inspect", other, "--json"), 1, "model.biomodels_not_found")
    assert error["details"] == {"id": other, "version": None, "host": "https://www.biomodels.org"}
    error = _error(
        bngsim_cmd("inspect", ID, "--biomodels-version", "9", "--json"),
        1,
        "model.biomodels_not_found",
    )
    assert error["details"]["version"] == 9
    assert f"no version 9 of {ID}" in error["message"]


# ─── In Python ──────────────────────────────────────────────────────────────


def test_load_of_an_id_has_a_code_details_and_a_remedy():
    with pytest.raises(ModelError) as exc:
        bngsim.Model.load(ID)
    e = exc.value
    assert e.code == "model.biomodels_id"
    assert e.details == {"id": ID, "path": ID}
    assert e.remedies == [{"kind": "use_call", "call": "Model.from_biomodels", "name": ID}]


def test_a_failed_fetch_in_python_names_the_keyword(monkeypatch, tmp_path):
    calls = []

    def get(url):
        calls.append(url)
        if len(calls) > 2:
            import urllib.error

            raise urllib.error.URLError("no network")
        if "?format=json" in url:
            return json.dumps(
                {
                    "files": {"main": [{"name": FILE, "sha256sum": SHA}]},
                    "history": {"revisions": [{"version": 2}]},
                }
            ).encode()
        return SBML

    monkeypatch.setattr(_biomodels, "_get", get)
    monkeypatch.setattr(_biomodels, "CACHE_DIR", tmp_path)
    bngsim.Model.from_biomodels(ID, version=2)
    with pytest.raises(ModelError) as exc:
        bngsim.Model.from_biomodels(ID, version=1)
    assert exc.value.code == "model.fetch_failed"
    assert exc.value.details["cached_versions"] == [2]
    assert exc.value.remedies == []  # a version was asked for: another is no remedy
    with pytest.raises(ModelError) as exc:
        bngsim.Model.from_biomodels(ID, version=2, refresh=True)
    assert exc.value.code == "model.fetch_failed"
    assert "A copy of it is cached" in str(exc.value)


def test_a_download_that_is_not_the_published_file_is_a_failed_fetch(monkeypatch, tmp_path):
    def get(url):
        if "?format=json" in url:
            return json.dumps(
                {"files": {"main": [{"name": FILE, "sha256sum": "0" * 64}]}}
            ).encode()
        return SBML

    monkeypatch.setattr(_biomodels, "_get", get)
    monkeypatch.setattr(_biomodels, "CACHE_DIR", tmp_path)
    with pytest.raises(ModelError, match="not the 0+ it publishes") as exc:
        bngsim.Model.from_biomodels(ID)
    assert exc.value.code == "model.fetch_failed"
    assert "try again later" in exc.value.details["reason"]


# ─── Review round 1 ─────────────────────────────────────────────────────────


def test_a_cached_version_whose_file_is_damaged_is_not_offered(monkeypatch, tmp_path):
    # Offering it would loop: asking for it fails the same way.
    _serve(monkeypatch, tmp_path)
    bngsim.Model.from_biomodels(ID, version=2)
    (tmp_path / f"{SHA}.xml").write_bytes(b"damaged")
    _serve(monkeypatch, tmp_path, offline=True)
    with pytest.raises(ModelError) as exc:
        bngsim.Model.from_biomodels(ID)
    assert exc.value.details["cached_versions"] == []
    assert exc.value.remedies == []
    assert "Cached versions" not in str(exc.value)


def test_an_http_error_names_its_status(monkeypatch, tmp_path):
    import urllib.error

    def get(url):
        raise urllib.error.HTTPError(url, 500, "", {}, None)  # type: ignore[arg-type]

    monkeypatch.setattr(_biomodels, "_get", get)
    monkeypatch.setattr(_biomodels, "CACHE_DIR", tmp_path)
    with pytest.raises(ModelError) as exc:
        bngsim.Model.from_biomodels(ID, version=3000000000)
    assert exc.value.code == "model.fetch_failed"
    assert exc.value.details["reason"] == "HTTP 500"
    assert "( )" not in str(exc.value) and "()" not in str(exc.value)


def test_a_dangling_link_named_like_an_id_is_the_file(bngsim_cmd):
    (bngsim_cmd.cwd / ID).symlink_to(bngsim_cmd.cwd / "nowhere")
    _error(bngsim_cmd("inspect", ID, "--json"), 1, "model.unknown_format")
    assert bngsim_cmd.urls == []


def test_a_folder_named_like_an_id_wins(bngsim_cmd):
    (bngsim_cmd.cwd / ID).mkdir()
    _error(bngsim_cmd("inspect", ID, "--json"), 1, "model.unknown_format")
    assert bngsim_cmd.urls == []


def _serve(monkeypatch, cache, *, offline=False):
    import urllib.error

    def get(url):
        if offline:
            raise urllib.error.URLError("no network")
        if "?format=json" in url:
            return json.dumps(
                {
                    "files": {"main": [{"name": FILE, "sha256sum": SHA}]},
                    "history": {"revisions": [{"version": 2}]},
                }
            ).encode()
        return SBML

    monkeypatch.setattr(_biomodels, "_get", get)
    monkeypatch.setattr(_biomodels, "CACHE_DIR", cache)
