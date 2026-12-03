"""Fetch a BioModels entry by its id, and keep a copy (issue #1706).

``Model.from_biomodels("BIOMD0000000010")`` asks BioModels' REST API which
file is the entry's main SBML file, downloads it, checks it against the
sha256 BioModels publishes, and keeps it in a cache, so a second call needs
no network. Only the standard library is used, and nothing is fetched unless
a model is asked for by its id.

The same answer lists the entry's SED-ML files, each with BioModels'
description and published sha256, which ``Model.describe()`` shows. With
``experiment=``, one of them is fetched too (issue #1972), with the SBML file it
runs, and read into a ``ProtocolSpec``. A SED-ML file is untrusted data: it is
checked against its published sha256 and kept under that sha256, and the files
it names are compared, as strings, with the files the entry lists, never
opened as paths.

BioModels' answers change over time, so the fetch relies on as little of them
as it can, and refuses with an error code where an answer is not shaped as it
reads it, rather than guess:

* a file is labeled BioModels' generic template where its description says so
  (``CRBM auto-generated "template" SED-ML file.``, on 597 of the 1,178 files
  of the curated entries on 2026-12-01, and on no other), or where its content
  carries the ids the template generator writes (:func:`is_template_content`),
  which no rewording of a description changes: 14 templates had descriptions
  that did not say so, one of them naming a figure. Nothing is labeled a
  figure: the description is shown as written, for the caller to read;
* a SED-ML file, and the model file it runs, must have a published sha256.

The cache is ``~/.cache/bngsim/biomodels``, or ``$BNGSIM_BIOMODELS_CACHE_DIR``.
Each file is kept under its sha256 (``<sha256>.xml`` for SBML,
``<sha256>.sedml`` for SED-ML), beside a small record per id and version that
also holds the entry's listing.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import numbers
import os
import re
import threading
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from bngsim._exceptions import ConversionError, ModelError, UsageError
from bngsim._xml_text import looks_like_xml, read_xml_text, xml_codec, xml_text

#: BioModels' host. The old https://www.ebi.ac.uk/biomodels/ URLs redirect here.
BASE = "https://www.biomodels.org"

#: A BioModels id: a curated entry (BIOMD) or a non-curated one (MODEL).
ID = re.compile(r"(BIOMD|MODEL)\d{10}\Z")

TIMEOUT = 60.0

#: A sha256 as BioModels publishes one.
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


def _default_cache_dir() -> Path:
    env = os.environ.get("BNGSIM_BIOMODELS_CACHE_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    return Path.home() / ".cache" / "bngsim" / "biomodels"


CACHE_DIR = _default_cache_dir()


def _user_agent() -> str:
    from bngsim._version import __version__

    return f"bngsim/{__version__} (+https://github.com/lanl/bngsim)"


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": _user_agent()})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        data: bytes = response.read()
        return data


def _record_path(cache_dir: Path, model_id: str, version: int | None) -> Path:
    return cache_dir / f"{model_id}.{'latest' if version is None else version}.json"


def _read_cached(cache_dir: Path, model_id: str, version: int | None) -> dict[str, Any] | None:
    try:
        record: dict[str, Any] = json.loads(
            _record_path(cache_dir, model_id, version).read_text(encoding="utf-8")
        )
        path = cache_dir / f"{record['sha256']}.xml"
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            return None
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not _valid_listing(record.get("experiments"), record.get("files")):
        # Written by another bngsim, or damaged: not known, so asked for again.
        record["experiments"] = record["files"] = None
    record["path"] = str(path)
    return record


def _valid_listing(experiments: object, files: object) -> bool:
    """Whether a cached listing has the shape :func:`_listing` gives one."""
    if not isinstance(files, dict) or not isinstance(experiments, list):
        return False
    if not all(isinstance(k, str) and (v is None or isinstance(v, str)) for k, v in files.items()):
        return False
    return all(
        isinstance(e, dict)
        and {"file", "description", "sha256", "template"} <= set(e)
        and isinstance(e.get("file"), str)
        and (e.get("description") is None or isinstance(e.get("description"), str))
        and (e.get("sha256") is None or isinstance(e.get("sha256"), str))
        and e.get("template") in (True, False, None)
        for e in experiments
    )


def _write_atomic(path: Path, data: bytes) -> None:
    from bngsim import _phases

    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    # Removed by a command's --deadline that ends it mid-write, which runs no
    # finally; none is made once it has fired (issue #2016).
    with _phases.scratch(tmp):
        tmp.write_bytes(data)
        os.replace(tmp, path)


def _meta(model_id: str, version: int | None) -> dict[str, Any]:
    """The entry's JSON, as BioModels answers ``?format=json``."""
    entry = model_id if version is None else f"{model_id}.{version}"
    try:
        answer = _get(f"{BASE}/{urllib.parse.quote(entry)}?format=json")
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            what = f"entry {entry!r}" if version is None else f"version {version} of {model_id}"
            raise ModelError(
                f"BioModels has no {what} ({BASE}/{entry} answered 404)",
                code="model.biomodels_not_found",
                details={"id": model_id, "version": version, "host": BASE},
            ) from None
        raise
    try:
        meta = json.loads(answer)
    except ValueError:
        # A refusal often comes back as a web page with status 200 (#807).
        raise _Unreachable("it answered with a web page, not its API's JSON") from None
    if not isinstance(meta, dict):
        raise _Unreachable("it answered with JSON that is not an entry's")
    return meta


def _fetch(model_id: str, version: int | None) -> tuple[dict[str, Any], bytes]:
    """The entry's main file: its record (file, version, sha256, and the
    entry's listing, :func:`_listing`) and its bytes."""
    entry = model_id if version is None else f"{model_id}.{version}"
    meta = _meta(model_id, version)
    files = meta.get("files")
    main = (files.get("main") if isinstance(files, dict) else None) or []
    main = [f for f in main if isinstance(f, dict) and isinstance(f.get("name"), str)]
    if not main and version is not None:
        raise ModelError(
            f"BioModels has no released version {version} of {model_id}",
            code="model.biomodels_not_found",
            details={"id": model_id, "version": version, "host": BASE},
        )
    if not main:
        raise ModelError(f"BioModels lists no main file for {entry!r}")
    if len(main) > 1:
        # BioModels names an entry's SBML file <id>_url.xml.
        named = [f for f in main if f["name"].endswith("_url.xml")]
        if len(named) != 1:
            names = ", ".join(f["name"] for f in main)
            raise ModelError(
                f"BioModels lists several main files for {entry!r} ({names}); download "
                "the one you want and load it by its path (Model.from_sbml(path), or the "
                "path as the bngsim command's MODEL)"
            )
        main = named
    name = main[0]["name"]
    published = main[0].get("sha256sum")
    if version is None:
        history = meta.get("history")
        revisions = (history.get("revisions") if isinstance(history, dict) else None) or []
        # A number, or the digits of one; a row in another shape is left out.
        versions = [
            int(v)
            for r in revisions
            if isinstance(r, dict)
            and (
                (isinstance(v := r.get("version"), int) and not isinstance(v, bool))
                or (isinstance(v, str) and v.isdigit())
            )
        ]
        version = max(versions) if versions else None
    where = model_id if version is None else f"{model_id}.{version}"
    data = _download(where, name)
    sha256 = hashlib.sha256(data).hexdigest()
    if published and sha256 != published:
        raise _Unreachable(
            f"the file it sent for {where} ({name}) has sha256 {sha256}, not the "
            f"{published} it publishes for that file; try again later"
        )
    if not _is_sbml(data, name, {"id": model_id, "version": version, "file": name, "host": BASE}):
        # The entry's main file is another format (MATLAB, Python, an archive):
        # no retry will make it SBML.
        raise ModelError(
            f"the main file of BioModels entry {where} ({name}) is not SBML, which is "
            "what BNGsim reads",
            code="model.biomodels_not_sbml",
            details={"id": model_id, "version": version, "file": name, "host": BASE},
        )
    experiments, listed = _listing(meta)
    record = {
        "id": model_id,
        "version": version,
        "file": name,
        "sha256": sha256,
        "experiments": experiments,
        "files": listed,
    }
    return record, data


def _download(where: str, name: str) -> bytes:
    """The file *name* of entry *where* (``<id>.<version>``), as BioModels sends it."""
    return _get(
        f"{BASE}/model/download/{urllib.parse.quote(where)}?"
        + urllib.parse.urlencode({"filename": name})
    )


def _listing(meta: dict[str, Any]) -> tuple[list[dict[str, Any]] | None, dict[str, Any] | None]:
    """The entry's SED-ML files, and the sha256 BioModels publishes for each of
    its files by name (``None`` for one it publishes none for), from its JSON.

    ``(None, None)`` where the JSON does not list the files as BioModels did on
    2026-12-01: ``files.main`` and ``files.additional``, lists of dicts with a
    ``name``, a ``description`` and a ``sha256sum``. BioModels leaves
    ``additional`` out of an entry with no other file. A row in another shape
    is left out."""
    files = meta.get("files")
    if not isinstance(files, dict):
        return None, None
    main = files.get("main", [])
    additional = files.get("additional", [])
    if not isinstance(main, list) or not isinstance(additional, list):
        return None, None
    # A name with a control, format or separator character in it (a newline,
    # U+2028, a bidirectional override) is no file name.
    rows = [
        r
        for r in (*main, *additional)
        if isinstance(r, dict)
        and isinstance(r.get("name"), str)
        and r["name"]
        and not any(c != " " and unicodedata.category(c)[0] in ("C", "Z") for c in r["name"])
    ]
    listed: dict[str, Any] = {}
    for row in rows:
        sha = row.get("sha256sum")
        listed.setdefault(
            row["name"], sha if isinstance(sha, str) and _SHA256.match(sha) else None
        )
    experiments = []
    for row in rows:
        if not row["name"].lower().endswith(".sedml"):
            continue
        description = row.get("description")
        description = description if isinstance(description, str) else None
        experiments.append(
            {
                "file": row["name"],
                "description": description,
                "sha256": listed[row["name"]],
                # True where the description says so. None leaves it to the
                # file's content, which is read when the file is fetched.
                "template": True if is_template_description(description) else None,
            }
        )
    experiments.sort(key=lambda e: e["file"])
    return experiments, listed


#: "template" followed by "SED-ML", as in ``CRBM auto-generated "template"
#: SED-ML file.``, in any case, with or without the quotes or the hyphen.
_TEMPLATE_DESCRIPTION = re.compile(r"\btemplate\W{0,3}sed-?ml\b", re.I)


def is_template_description(description: object) -> bool:
    """Whether BioModels' description of a SED-ML file says it is the CRBM's
    generic template. ``CRBM auto-generated "template" SED-ML file.`` was the
    description of all 597 on 2026-12-01, and no other description had the
    word. "template" followed by "SED-ML" is read, so a rewording that keeps
    them still counts, and "template" in another sense ("template-directed
    replication") does not."""
    return isinstance(description, str) and bool(_TEMPLATE_DESCRIPTION.search(description))


def is_template_content(data: bytes) -> bool:
    """Whether a SED-ML file is one the CRBM's template generator wrote, by the
    ids it gives: every simulation's begins ``auto_`` (``auto_ten_seconds``, a
    time course from 0 to 10 with 1,000 steps, whatever the model's time
    scale), and so does every data generator's (``auto_time_for_task1``,
    ``auto_dg_for_task1_<id>``).

    On 2026-12-01 these ids marked 606 of the 1,178 files of the curated
    entries, 14 of them under descriptions that did not say template, one
    naming a figure. The fetch checks a file against its published sha256, so
    no change to BioModels' descriptions can take this label off."""
    text = xml_text(data)  # as XML says, not by expat, which has no multi-byte codecs
    if text is None:
        return False
    try:
        root = ET.fromstring(text)
    except (ET.ParseError, LookupError, ValueError):
        return False
    simulations = [
        e.get("id") or ""
        for e in root.iter()
        if _local(e.tag) in ("uniformTimeCourse", "steadyState", "oneStep", "analysis")
    ]
    generators = [e.get("id") or "" for e in root.iter() if _local(e.tag) == "dataGenerator"]
    return (
        bool(simulations)
        and bool(generators)
        and all(i.startswith("auto_") for i in (*simulations, *generators))
    )


def _local(tag: object) -> str:
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


class _Unreachable(Exception):
    """BioModels could not be reached, or answered with something other than its API."""


#: What a request that did not get BioModels' answer raises.
_UNREACHABLE = (_Unreachable, OSError, TimeoutError, http.client.HTTPException)


def _why(exc: BaseException) -> str:
    """Why a request did not get BioModels' answer, in a few words."""
    if isinstance(exc, urllib.error.HTTPError):
        why: object = f"HTTP {exc.code} {exc.reason or ''}".strip()
    elif isinstance(exc, urllib.error.URLError):
        why = exc.reason
    else:
        why = exc
    return str(why) or type(exc).__name__


def fetch(
    model_id: str,
    *,
    version: int | None = None,
    cache: bool = True,
    refresh: bool = False,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """The entry's main SBML file, from the cache or from BioModels.

    Returns ``{"id", "version", "file", "sha256", "experiments", "files",
    "path"}``, where ``path`` is the cached file, ``experiments`` the entry's
    SED-ML files and ``files`` the sha256 published for each of its files
    (:func:`_listing`; both ``None`` from a copy cached before they were kept,
    or where BioModels answered in another shape). ``fetched`` is True where
    this call asked BioModels. ``refresh=True`` fetches again and updates the
    cache. With ``cache=False`` nothing is read from or written to the cache:
    ``path`` is ``None`` and ``data`` holds the file's bytes.
    """
    if not isinstance(model_id, str) or not ID.match(model_id):
        raise UsageError(
            f"{model_id!r} is not a BioModels id, which looks like 'BIOMD0000000010' "
            "or 'MODEL1006230000'"
        )
    if version is not None and (
        isinstance(version, bool) or not isinstance(version, numbers.Integral) or version < 1
    ):
        raise UsageError(f"version={version!r} is not a version number (1, 2, ...)")
    cache_dir = CACHE_DIR if cache_dir is None else Path(cache_dir)
    if version is not None:
        version = int(version)
    if cache and not refresh:
        cached = _read_cached(cache_dir, model_id, version)
        if cached is not None:
            return cached
    try:
        record, data = _fetch(model_id, version)
    except _UNREACHABLE as exc:
        why = _why(exc)
        entry = model_id if version is None else f"{model_id} version {version}"
        on_disk: list[int] | None = None
        remedies: list[dict[str, Any]] = []
        if not cache:
            note = f"With cache=False, the cache in {cache_dir} was not read."
        else:
            from bngsim._error_codes import pass_argument

            # Only the versions a read would take: a record whose file is
            # missing or damaged is no copy.
            on_disk = sorted(
                int(v)
                for f in cache_dir.glob(f"{model_id}.*.json")
                if (v := f.name.split(".")[1]).isdigit()
                and _read_cached(cache_dir, model_id, int(v)) is not None
            )
            if refresh and _read_cached(cache_dir, model_id, version) is not None:
                # A refresh that fails leaves the copy it would have replaced.
                note = (
                    f"A copy of it is cached in {cache_dir}: leave out refresh "
                    "(--biomodels-refresh to the bngsim command) to use it."
                )
            else:
                note = f"No copy of it is cached in {cache_dir}."
                if on_disk:
                    note += (
                        f" Cached versions: {', '.join(map(str, on_disk))}; pass version= "
                        "(--biomodels-version to the bngsim command)."
                    )
                    if version is None:
                        remedies.append(pass_argument("version", on_disk[-1]))
        raise ModelError(
            f"could not fetch {entry} from {BASE} ({why}). {note} BioModels refuses "
            "some cloud hosts. You can download the SBML file yourself and load it "
            "by its path (Model.from_sbml(path), or the path as the bngsim command's "
            "MODEL).",
            code="model.fetch_failed",
            details={
                "id": model_id,
                "version": version,
                "host": BASE,
                "reason": why,
                "cache_dir": str(cache_dir),
                "cached_versions": on_disk,
            },
            remedies=remedies,
        ) from None
    if not cache:
        return {**record, "path": None, "data": data, "fetched": True}
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{record['sha256']}.xml"
    _write_atomic(path, data)  # also replaces a damaged copy
    _store(cache_dir, record, latest=version is None)
    return {**record, "path": str(path), "fetched": True}


def _store(cache_dir: Path, record: dict[str, Any], *, latest: bool) -> None:
    """Write *record* for its id and version, and as the latest where *latest*."""
    text = json.dumps(record, indent=1).encode()
    _write_atomic(_record_path(cache_dir, record["id"], record["version"]), text)
    if latest:
        _write_atomic(_record_path(cache_dir, record["id"], None), text)


def experiment(
    got: dict[str, Any],
    name: str,
    *,
    cache: bool = True,
    refresh: bool = False,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """The entry's SED-ML file *name*, and the SBML file it runs (issue #1972).

    *got* is what :func:`fetch` returned for the entry; the SED-ML file and its
    model file come from the same version. Returns ``{"file", "sha256",
    "description", "template", "data", "model", "experiments"}``: ``data`` is
    the SED-ML's bytes, ``model`` the SBML file it runs (``{"file", "sha256",
    "path", "data"}``, as :func:`fetch` gives one), and ``experiments`` the
    entry's listing. Each file is checked against the sha256 BioModels
    publishes, and kept under it, unless ``cache=False``.

    Refused, each with its own error code: a name the entry does not list as
    SED-ML; an answer that does not list the files, or a file with no
    published sha256; and a SED-ML file that needs more than one SBML file the
    entry lists (a data file, a second model, a file the entry does not list,
    a model language other than SBML).
    """
    cache_dir = CACHE_DIR if cache_dir is None else Path(cache_dir)
    model_id, version = got["id"], got["version"]
    where = model_id if version is None else f"{model_id}.{version}"
    entry = model_id if version is None else f"{model_id} version {version}"
    experiments, listed = got.get("experiments"), got.get("files")
    if (experiments is None or listed is None) and not got.get("fetched"):
        # A copy cached before the listing was kept, or with a listing BioModels
        # gave in another shape then: ask for the entry's list again.
        try:
            meta = _meta(model_id, version)
        except _UNREACHABLE as exc:
            raise _fetch_failed(
                exc,
                model_id,
                version,
                "its list of files",
                cache_dir,
                cache,
                note=f"The copy cached in {cache_dir} was kept without the entry's list of "
                "SED-ML files, which has to be asked for once.",
            ) from None
        experiments, listed = _listing(meta)
        if cache and experiments is not None and got.get("path") is not None:
            kept = {k: got[k] for k in ("id", "version", "file", "sha256")}
            latest = _read_cached(cache_dir, model_id, None)
            _store(
                cache_dir,
                {**kept, "experiments": experiments, "files": listed},
                latest=latest is not None and latest["version"] == version,
            )
    if experiments is None or listed is None:
        raise _unexpected(
            model_id,
            version,
            name,
            f"BioModels' answer for {entry} does not list its files as BNGsim reads them "
            "(files.main and files.additional, each file with its name, description and "
            "sha256sum), so the SED-ML files it has are not known",
        )
    rows = [e for e in experiments if e["file"] == name]
    if not rows:
        names = [e["file"] for e in experiments]
        listing = ", ".join(names) if names else "none"
        raise ModelError(
            f"BioModels lists no SED-ML file {name!r} for {entry}. Its SED-ML files: "
            f"{listing}. Model.from_biomodels({model_id!r}).describe() lists them, each "
            f"with BioModels' description of it, as `bngsim inspect {model_id}` does; read "
            "them to choose one, since a template is BioModels' generic time course, not "
            "the paper's.",
            code="model.biomodels_no_experiment",
            details={
                "id": model_id,
                "version": version,
                "experiment": name,
                "experiments": names,
                "host": BASE,
            },
            # None: choosing one is the caller's, from the descriptions.
            remedies=[],
        )
    if len(rows) > 1:
        raise _unexpected(model_id, version, name, f"BioModels lists {name} twice for {entry}")
    row = rows[0]
    if row["sha256"] is None:
        raise _unexpected(
            model_id,
            version,
            name,
            f"BioModels publishes no sha256 for {name} of {entry}, so the file it sends "
            "cannot be checked",
        )
    data = _file(model_id, version, name, row["sha256"], ".sedml", cache, refresh, cache_dir)
    model_file = _model_file(data, model_id, version, name, listed)
    published = listed[model_file]
    if published is None:
        raise _unexpected(
            model_id,
            version,
            name,
            f"BioModels publishes no sha256 for {model_file}, the model file {name} runs, so "
            "the file it sends cannot be checked",
        )
    if model_file == got["file"]:
        if published != got["sha256"]:
            raise _unexpected(
                model_id,
                version,
                name,
                f"the copy of {model_file} BNGsim has (sha256 {got['sha256']}) is not the file "
                f"BioModels lists for {entry} now (sha256 {published}); refresh=True "
                "(--biomodels-refresh to the bngsim command) fetches it again",
            )
        model = {k: got.get(k) for k in ("file", "sha256", "path", "data")}
    else:
        sbml = _file(model_id, version, model_file, published, ".xml", cache, refresh, cache_dir)
        if not _is_sbml(
            sbml,
            model_file,
            {"id": model_id, "version": version, "file": model_file, "host": BASE},
        ):
            raise ModelError(
                f"{model_file}, the model file {name} of BioModels entry {where} runs, is "
                "not SBML, which is what BNGsim reads",
                code="model.biomodels_not_sbml",
                details={"id": model_id, "version": version, "file": model_file, "host": BASE},
            )
        model = {
            "file": model_file,
            "sha256": published,
            "path": str(cache_dir / f"{published}.xml") if cache else None,
            "data": None if cache else sbml,
        }
    return {
        "file": name,
        "sha256": row["sha256"],
        "description": row["description"],
        "template": row["template"] is True or is_template_content(data),
        "data": data,
        "model": model,
        "experiments": experiments,
    }


def _file(
    model_id: str,
    version: int | None,
    name: str,
    sha256: str,
    suffix: str,
    cache: bool,
    refresh: bool,
    cache_dir: Path,
) -> bytes:
    """The file *name* of the entry, whose published sha256 is *sha256*: the
    copy kept under it, or BioModels', checked and then kept."""
    path = cache_dir / f"{sha256}{suffix}"
    if cache and not refresh:
        try:
            data = path.read_bytes()
        except OSError:
            pass
        else:
            if hashlib.sha256(data).hexdigest() == sha256:
                return data
    where = model_id if version is None else f"{model_id}.{version}"
    try:
        data = _download(where, name)
        got = hashlib.sha256(data).hexdigest()
        if got != sha256:
            raise _Unreachable(
                f"the file it sent for {where} ({name}) has sha256 {got}, not the "
                f"{sha256} it publishes for that file; try again later"
            )
    except _UNREACHABLE as exc:
        raise _fetch_failed(exc, model_id, version, name, cache_dir, cache) from None
    if cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        _write_atomic(path, data)  # also replaces a damaged copy
    return data


def _is_sbml(data: bytes, name: str, details: dict[str, Any]) -> bool:
    """Whether *data* opens as SBML: an ``<sbml`` in its head, read in the
    encoding XML names, so a UTF-16 or UTF-32 file is seen as one (issue #1881)."""
    if b"<sbml" in data[:8192].lower():
        return True
    if xml_codec(data)[1] in (
        "as its byte-order mark says",
        "as its first bytes say",
    ) and looks_like_xml(data):
        # Wide or marked: read it, so a file that does not decode says why,
        # rather than "not SBML".
        try:
            text = read_xml_text(data, name)
        except ConversionError as exc:
            raise ModelError(str(exc), code="model.biomodels_not_sbml", details=details) from None
        return "<sbml" in text[:8192].lower()
    # In any other encoding Python reads that is ASCII where "<sbml" is, the
    # check above sees it; one that is not (EBCDIC) is not read as SBML here.
    return False


def _model_file(
    data: bytes, model_id: str, version: int | None, name: str, listed: dict[str, Any]
) -> str:
    """The one SBML file of the entry the SED-ML file *name* runs. A file it
    names is compared with the entry's files as a string, and never read as a
    path."""
    # Decoded as XML says (issue #1881): expat, handed the bytes, refuses every
    # multi-byte encoding (Shift_JIS, EUC-JP, GB2312) a declaration can name.
    text = read_xml_text(data, name)
    try:
        root = ET.fromstring(text)
    except (ET.ParseError, ValueError) as exc:
        raise ConversionError(f"{name} is not a parseable SED-ML document: {exc}") from None
    if _local(root.tag) not in ("sedML", "sedml"):
        raise ConversionError(
            f"{name}'s root element is <{_local(root.tag)}>, not <sedML>: not a SED-ML document"
        )
    models = {e.get("id"): e for e in root.iter() if _local(e.tag) == "model"}
    ends: set[str] = set()
    languages: set[str] = set()
    for model in models.values():
        source = model.get("source") or ""
        seen: set[str] = set()
        # "#other" is another model of the document, with its changes on top.
        while source.startswith("#") and source[1:] in models and source[1:] not in seen:
            seen.add(source[1:])
            source = models[source[1:]].get("source") or ""
        ends.add(source)
        language = model.get("language")
        if language and "sbml" not in language.lower():
            languages.add(language)
    data_files = sorted(
        e.get("source") or "" for e in root.iter() if _local(e.tag) == "dataDescription"
    )
    why = []
    if data_files:
        why.append(f"it reads data from {', '.join(map(repr, data_files))}")
    if languages:
        why.append(f"its model is in {', '.join(sorted(languages))}, not SBML")
    if len(ends) > 1:
        why.append(f"it runs {len(ends)} model files, {', '.join(map(repr, sorted(ends)))}")
    elif not ends:
        why.append("it names no model file")
    unlisted = sorted(e for e in ends if e not in listed)
    if unlisted:
        why.append(f"the entry does not list {', '.join(map(repr, unlisted))}, which it runs")
    if why:
        entry = model_id if version is None else f"{model_id} version {version}"
        raise ModelError(
            f"{name} of BioModels entry {entry} needs files the fetch does not supply: "
            f"{'; '.join(why)}. BNGsim fetches a SED-ML file with the one SBML file of the "
            "entry it runs. You can download the files yourself and read them with "
            "bngsim.convert.read_sedml_protocol(path, sbml=...).",
            code="model.biomodels_experiment_files",
            details={
                "id": model_id,
                "version": version,
                "experiment": name,
                "files": sorted(ends | set(data_files)),
                "host": BASE,
            },
        )
    return ends.pop()


def _unexpected(model_id: str, version: int | None, name: str, what: str) -> ModelError:
    return ModelError(
        f"{what}. BioModels may have changed how it answers; BNGsim refuses rather than "
        "guess. You can download the SED-ML file and the SBML file it runs yourself and "
        "read them with bngsim.convert.read_sedml_protocol(path, sbml=...).",
        code="model.biomodels_unexpected",
        details={"id": model_id, "version": version, "experiment": name, "host": BASE},
    )


def _fetch_failed(
    exc: BaseException,
    model_id: str,
    version: int | None,
    what: str,
    cache_dir: Path,
    cache: bool,
    note: str | None = None,
) -> ModelError:
    """The error for a request of *what* of the entry that did not get
    BioModels' answer."""
    why = _why(exc)
    entry = model_id if version is None else f"{model_id} version {version}"
    if note is None:
        note = (
            f"No copy of it is cached in {cache_dir}."
            if cache
            else f"With cache=False, the cache in {cache_dir} was not read."
        )
    return ModelError(
        f"could not fetch {what} of {entry} from {BASE} ({why}). {note} BioModels refuses "
        "some cloud hosts. You can download the SED-ML file and the SBML file it runs "
        "yourself and read them with bngsim.convert.read_sedml_protocol(path, sbml=...).",
        code="model.fetch_failed",
        details={
            "id": model_id,
            "version": version,
            "host": BASE,
            "reason": why,
            "cache_dir": str(cache_dir),
            "cached_versions": None,
            "file": what,
        },
    )
