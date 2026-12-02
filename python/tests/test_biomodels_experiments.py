"""A BioModels entry's SED-ML experiments, fetched with its SBML (#1972).

``Model.from_biomodels(id)`` fetched the entry's SBML and nothing else, so
"simulate BIOMD0000000700 as in the paper" ended in a time span the caller
invented. Now ``describe()`` lists the entry's SED-ML files, with BioModels'
own descriptions, and ``Model.from_biomodels(id, experiment=name)`` returns the
model the file runs and the protocol it holds, for :func:`bngsim.run_protocol`.

What the census of the 1,096 curated entries (2026-12-01) found, and these
tests hold:

* BioModels' descriptions do not tell a figure file from a template, and
  neither do file names: 14 files are the CRBM's generic template by their
  content under descriptions that do not say so. A file is labeled a template
  when its description says so or its content carries the generator's ids,
  and no file is labeled a figure.
* A template is returned only when asked for by name, and labeled.
* 58 files run another SBML file of their entry; the fetch loads that file.
  A file the entry does not list, a data file, or a second model file is
  refused, by a code of its own.
* A run's record names the experiment only when ``run_protocol`` ran it from
  the spec as read, on the model as loaded. A run made by hand names none.

BioModels is served by :class:`_biomodels_entry.FakeBioModels`: CI runners
cannot reach it (#807). ``test_live_biomodels`` fetches from BioModels itself,
and runs only with ``BNGSIM_LIVE_BIOMODELS=1``.
"""

from __future__ import annotations

import dataclasses
import json
import os
import subprocess
import sys
import warnings

import bngsim
import numpy as np
import pytest
from bngsim import ModelError, _biomodels

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import _biomodels_entry as entry  # noqa: E402
from _biomodels_entry import ID, MAIN, VERSION  # noqa: E402


@pytest.fixture
def biomodels(monkeypatch, tmp_path):
    fake = entry.FakeBioModels()
    monkeypatch.setattr(_biomodels, "_get", fake)
    monkeypatch.setattr(_biomodels, "CACHE_DIR", tmp_path)
    return fake


def _load(name: str, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return bngsim.Model.from_biomodels(ID, experiment=name, **kw)


def _a(run) -> np.ndarray:
    return run.result.species["A"]


# ─── describe() lists the entry's SED-ML ────────────────────────────────────


def test_describe_lists_the_entrys_sedml_with_biomodels_descriptions(biomodels):
    model = bngsim.Model.from_biomodels(ID)
    listed = model.describe()["source"]["biomodels_experiments"]
    assert [row["file"] for row in listed] == entry.EXPERIMENTS
    by_name = {row["file"]: row for row in listed}
    figure = by_name["figure1.sedml"]
    assert figure["description"] == entry.FILES["figure1.sedml"][1]
    assert figure["sha256"] == entry.sha("figure1.sedml")
    # The description alone decides nothing but a template: the file's content
    # decides the rest when it is fetched.
    assert figure["template"] is None
    assert by_name[f"{ID}_url.sedml"]["template"] is True
    assert by_name["unpublished.sedml"]["sha256"] is None
    # Listing them costs no request beyond the two the SBML needs.
    assert biomodels.downloads() == [MAIN]


def test_the_listing_is_in_describes_text(biomodels):
    text = str(bngsim.Model.from_biomodels(ID).describe())
    assert "experiment=" in text
    assert "figure1.sedml" in text
    assert "reproducing figure 1B" in text
    line = next(ln for ln in text.splitlines() if f"{ID}_url.sedml" in ln)
    assert "template" in line


def test_an_entry_with_no_sedml_says_so(biomodels):
    files = {MAIN: entry.FILES[MAIN]}
    biomodels.meta = entry.meta(files)
    model = bngsim.Model.from_biomodels(ID)
    assert model.describe()["source"]["biomodels_experiments"] == []
    assert "no SED-ML" in str(model.describe())
    with pytest.raises(ModelError) as caught:
        bngsim.Model.from_biomodels(ID, experiment="figure1.sedml")
    assert caught.value.code == "model.biomodels_no_experiment"
    assert caught.value.details["experiments"] == []


def test_a_model_from_a_file_has_no_listing():
    model = bngsim.examples.load("decay", "sbml")
    assert "biomodels_experiments" not in model.describe()["source"]


# ─── Fetching one experiment ─────────────────────────────────────────────────


def test_an_experiment_comes_back_as_the_model_and_its_protocol(biomodels, tmp_path):
    model, spec = bngsim.Model.from_biomodels(ID, experiment="figure1.sedml")
    assert isinstance(model, bngsim.Model)
    assert isinstance(spec, bngsim.convert.ProtocolSpec)
    assert spec.source == f"BioModels {ID} version {VERSION}, figure1.sedml"
    out = bngsim.run_protocol(model, spec)
    run = out[0]
    assert run.experiment.t_span == (0.0, 4.0) and run.experiment.n_points == 41
    # The file sets k to 0.25; the model's own k is 0.5.
    exact = bngsim.examples.exact("decay", run.result.time, k=0.25)["A"]
    assert np.allclose(_a(run), exact, rtol=1e-6)
    # The file is cached under its sha256, as the SBML is.
    assert (tmp_path / f"{entry.sha('figure1.sedml')}.sedml").read_bytes() == entry.FILES[
        "figure1.sedml"
    ][0]
    assert biomodels.downloads() == [MAIN, "figure1.sedml"]


def test_describe_and_the_record_name_the_experiment(biomodels):
    model, spec = bngsim.Model.from_biomodels(ID, experiment="figure1.sedml")
    source = model.describe()["source"]
    assert source["biomodels_file"] == MAIN
    assert source["biomodels_experiment"] == {
        "file": "figure1.sedml",
        "sha256": entry.sha("figure1.sedml"),
        "description": entry.FILES["figure1.sedml"][1],
        "template": False,
    }
    assert "figure1.sedml" in str(model.describe())
    record = bngsim.run_protocol(model, spec)[0].result.record
    assert record["run"]["experiment"] == {
        "biomodels_id": ID,
        "version": VERSION,
        "file": "figure1.sedml",
        "sha256": entry.sha("figure1.sedml"),
        "template": False,
        "step": 1,
    }
    json.dumps(record)


def test_a_run_made_by_hand_names_no_experiment(biomodels):
    model, _ = bngsim.Model.from_biomodels(ID, experiment="figure1.sedml")
    record = bngsim.Simulator(model).run(t_span=(0, 1), n_points=3).record
    assert record["run"]["experiment"] is None
    # The model part says where the model came from, not what it was run as.
    assert "biomodels_experiment" not in record["model"]
    assert "biomodels_experiments" not in record["model"]


def test_a_second_fetch_needs_no_network(biomodels):
    first, _ = bngsim.Model.from_biomodels(ID, experiment="figure1.sedml")
    biomodels.offline = True
    model, spec = bngsim.Model.from_biomodels(ID, experiment="figure1.sedml")
    assert model.describe()["source"]["biomodels_experiment"]["file"] == "figure1.sedml"
    assert bngsim.run_protocol(model, spec)[0].result.record["run"]["experiment"] is not None
    assert len(biomodels.urls) == 3


def test_an_experiment_not_cached_needs_the_network(biomodels):
    bngsim.Model.from_biomodels(ID)
    biomodels.offline = True
    with pytest.raises(ModelError) as caught:
        bngsim.Model.from_biomodels(ID, experiment="figure1.sedml")
    assert caught.value.code == "model.fetch_failed"


def test_cache_false_keeps_nothing(biomodels, tmp_path):
    model, spec = _load("figure1.sedml", cache=False)
    assert list(tmp_path.iterdir()) == []
    run = bngsim.run_protocol(model, spec)[0]
    assert run.result.record["run"]["experiment"]["file"] == "figure1.sedml"


def test_refresh_fetches_the_experiment_again(biomodels):
    bngsim.Model.from_biomodels(ID, experiment="figure1.sedml")
    bngsim.Model.from_biomodels(ID, experiment="figure1.sedml", refresh=True)
    assert biomodels.downloads() == [MAIN, "figure1.sedml"] * 2


def test_a_damaged_cached_experiment_is_fetched_again(biomodels, tmp_path):
    bngsim.Model.from_biomodels(ID, experiment="figure1.sedml")
    (tmp_path / f"{entry.sha('figure1.sedml')}.sedml").write_bytes(b"damaged")
    model, spec = bngsim.Model.from_biomodels(ID, experiment="figure1.sedml")
    assert biomodels.downloads()[-1] == "figure1.sedml"
    assert bngsim.run_protocol(model, spec)


def test_a_file_that_is_not_the_published_one_is_refused(biomodels):
    data, description, _ = entry.FILES["figure1.sedml"]
    biomodels.files["figure1.sedml"] = (data.replace(b"0.25", b"0.35"), description, True)
    with pytest.raises(ModelError) as caught:
        bngsim.Model.from_biomodels(ID, experiment="figure1.sedml")
    assert caught.value.code == "model.fetch_failed"
    assert "sha256" in str(caught.value)


def test_a_name_with_spaces_is_fetched_by_that_name(biomodels):
    model, spec = _load("Fig (2) b.sedml")
    assert biomodels.downloads()[-1] == "Fig (2) b.sedml"
    assert any(
        "Fig+%282%29+b.sedml" in u or "Fig%20%282%29%20b.sedml" in u for u in biomodels.urls
    )
    assert bngsim.run_protocol(model, spec)


# ─── Never choose for the caller, and label a template ───────────────────────


def test_a_name_the_entry_does_not_list_is_refused_with_the_list(biomodels):
    with pytest.raises(ModelError) as caught:
        bngsim.Model.from_biomodels(ID, experiment="figure")
    error = caught.value
    assert error.code == "model.biomodels_no_experiment"
    assert error.details["experiments"] == entry.EXPERIMENTS
    assert error.details["experiment"] == "figure"
    # No remedy: a remedy is a fix a program takes, and choosing one of these is
    # the caller's, from their descriptions (the first, by name, is a template).
    assert error.remedies == []
    assert "describe()" in str(error)


def test_a_file_that_is_not_sedml_is_not_an_experiment(biomodels):
    with pytest.raises(ModelError) as caught:
        bngsim.Model.from_biomodels(ID, experiment=f"{ID}-biopax3.owl")
    assert caught.value.code == "model.biomodels_no_experiment"


@pytest.mark.parametrize("name", [f"{ID}_url.sedml", "figure2.sedml"])
def test_a_template_asked_for_by_name_comes_back_labeled(biomodels, name):
    with pytest.warns(UserWarning, match="template"):
        model, spec = bngsim.Model.from_biomodels(ID, experiment=name)
    assert model.describe()["source"]["biomodels_experiment"]["template"] is True
    assert "template" in str(model.describe()).split(name, 1)[1].splitlines()[0]
    # The listing on the model says so too, once the file's content is read.
    listed = {r["file"]: r for r in model.describe()["source"]["biomodels_experiments"]}
    assert listed[name]["template"] is True
    assert "template" in str(model.describe()).rsplit(f"    {name}", 1)[1].splitlines()[0]
    run = bngsim.run_protocol(model, spec)[0]
    assert run.experiment.t_span == (0.0, 10.0)
    assert run.result.record["run"]["experiment"]["template"] is True
    assert "biomodels.template" in [n["code"] for n in run.result.notices]


def test_a_figure_file_warns_nothing(biomodels):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model, spec = bngsim.Model.from_biomodels(ID, experiment="figure1.sedml")
        run = bngsim.run_protocol(model, spec)[0]
    assert "biomodels.template" not in [n["code"] for n in run.result.notices]


def test_the_template_test_reads_the_generators_ids():
    assert _biomodels.is_template_content(entry.TEMPLATE)
    assert not _biomodels.is_template_content(entry.FILES["figure1.sedml"][0])
    # One output of the curator's own among the generator's is not a template.
    mixed = entry.TEMPLATE.replace(b'id="auto_dg_for_task1_A"', b'id="curated_A"')
    assert not _biomodels.is_template_content(mixed)
    assert not _biomodels.is_template_content(b"not xml")


def test_the_template_description_is_the_word_template():
    assert _biomodels.is_template_description(entry.TEMPLATE_DESCRIPTION)
    assert _biomodels.is_template_description("An auto-generated TEMPLATE SEDML file")
    assert not _biomodels.is_template_description("SED-ML file for figure 2")
    assert not _biomodels.is_template_description(
        "SED-ML file for figure 3 of the template-directed replication paper"
    )
    assert not _biomodels.is_template_description(None)


@pytest.mark.parametrize("odd", ["\n", "\x85", "\u2028", "\u202e", "\t"])
def test_a_name_with_a_control_character_is_left_out_of_the_listing(biomodels, odd):
    meta = entry.meta()
    meta["files"]["additional"].append(
        {"name": f"x.sedml{odd}figure9.sedml", "description": "x", "sha256sum": "0" * 64}
    )
    biomodels.meta = meta
    listed = bngsim.Model.from_biomodels(ID).describe()["source"]["biomodels_experiments"]
    assert [row["file"] for row in listed] == entry.EXPERIMENTS


# ─── A fetched file is untrusted data ───────────────────────────────────────


def test_an_annotation_in_a_fetched_file_is_not_read(biomodels):
    # bngsim's own annotation holds a whole protocol; in a file from elsewhere it
    # would replace what the file's elements say (k = 100, 0 to 1 here).
    model, spec = bngsim.Model.from_biomodels(ID, experiment="annotated.sedml")
    run = bngsim.run_protocol(model, spec)[0]
    assert run.experiment.t_span == (0.0, 4.0)
    exact = bngsim.examples.exact("decay", run.result.time, k=0.25)["A"]
    assert np.allclose(_a(run), exact, rtol=1e-6)


@pytest.mark.parametrize("name", ["latin1.sedml", "utf16.sedml", "sjis.sedml"])
def test_a_file_in_another_encoding_is_read(biomodels, name):
    model, spec = bngsim.Model.from_biomodels(ID, experiment=name)
    run = bngsim.run_protocol(model, spec)[0]
    assert run.result.record["run"]["experiment"]["file"] == name
    assert _a(run)[-1] == pytest.approx(100 * np.exp(-0.25 * 4), rel=1e-6)


@pytest.mark.parametrize("cache", [True, False], ids=["from-the-cache", "in-memory"])
@pytest.mark.parametrize(
    ("sedml", "codec"),
    [("variant_latin1.sedml", "ISO-8859-1"), ("variant_utf16.sedml", "UTF-16")],
    ids=["iso-8859-1", "utf-16"],
)
def test_a_model_in_another_encoding_is_read(biomodels, cache, sedml, codec):
    name = "Modèle"
    # Issue #1881: the SBML the experiment names is in ISO-8859-1. Kept in
    # memory (cache=False), its bytes were decoded as strict UTF-8; from the
    # cache, libSBML reads the file. Either way, the same model, its names read
    # as written.
    assert (
        entry.FILES[sedml.replace(".sedml", ".xml")][0]
        .decode("utf-16" if codec == "UTF-16" else "latin-1")
        .count(f'encoding="{codec}"')
        == 1
    )
    model, spec = bngsim.Model.from_biomodels(ID, experiment=sedml, cache=cache)
    assert f'A "{name}"' in str(model.describe())
    run = bngsim.run_protocol(model, spec)[0]
    assert _a(run)[-1] == pytest.approx(100 * np.exp(-2 * 4), rel=1e-6)
    # Rebuilt from its record, the model's recorded bytes are read the same way.
    assert np.array_equal(run.result.rerun().species["A"], _a(run))


def test_a_wide_model_that_cannot_be_read_says_why_not_that_it_is_not_sbml(biomodels):
    # UTF-16 by its mark, declared UTF-8: the encoding is the problem, and the
    # message says so, where it said "is not SBML".
    with pytest.raises(
        ModelError,
        match=r"variant_liar16\.xml is UTF-16 by its byte-order mark but declares 'UTF-8'",
    ):
        bngsim.Model.from_biomodels(ID, experiment="variant_liar16.sedml")


def test_a_wide_model_that_cannot_be_read_keeps_the_not_sbml_code(biomodels):
    with pytest.raises(ModelError) as info:
        bngsim.Model.from_biomodels(ID, experiment="variant_liar16.sedml")
    assert info.value.code == "model.biomodels_not_sbml"
    assert info.value.details == {
        "id": ID,
        "version": 2,
        "file": "variant_liar16.xml",
        "host": "https://www.biomodels.org",
    }


def test_a_model_that_is_not_its_declared_encoding_is_refused_as_a_model(biomodels):
    # Kept in memory, it is a ModelError naming the file and the encoding, as
    # a model load says a model cannot be read.
    with pytest.raises(ModelError, match=r"variant_bad\.xml is not valid windows-1252") as info:
        bngsim.Model.from_biomodels(ID, experiment="variant_bad.sedml", cache=False)
    # The fetch's code and details, as the sniff gives a wide file it cannot read.
    assert info.value.code == "model.biomodels_not_sbml"
    # As the sniff gives them: the version fetched, and the host.
    assert info.value.details == {
        "id": ID,
        "version": 2,
        "file": "variant_bad.xml",
        "host": "https://www.biomodels.org",
    }


@pytest.mark.parametrize(
    "name, points", [("huge.sedml", "4,000,000,000,001"), ("hugescan.sedml", "1,230,000,041")]
)
def test_a_file_of_too_many_points_is_refused(biomodels, name, points):
    # A scan's points each count: 30,000,001 values of k, 41 points each.
    with pytest.raises(ModelError) as caught:
        bngsim.Model.from_biomodels(ID, experiment=name)
    assert caught.value.code == "model.biomodels_unexpected"
    assert points in str(caught.value)


def test_an_encoding_there_is_none_of_is_refused_with_a_code(biomodels):
    with pytest.raises(bngsim.ConversionError, match="nope-9"):
        bngsim.Model.from_biomodels(ID, experiment="nope.sedml")
    assert not _biomodels.is_template_content(entry.FILES["nope.sedml"][0])


# ─── The model the experiment runs ───────────────────────────────────────────


def test_an_experiment_of_another_model_file_loads_that_file(biomodels):
    model, spec = bngsim.Model.from_biomodels(ID, experiment="variant.sedml")
    source = model.describe()["source"]
    assert source["biomodels_file"] == "variant.xml"
    assert source["sha256"] == entry.sha("variant.xml")
    run = bngsim.run_protocol(model, spec)[0]
    exact = bngsim.examples.exact("decay", run.result.time, k=2.0)["A"]
    assert np.allclose(_a(run), exact, rtol=1e-6)
    assert biomodels.downloads() == [MAIN, "variant.sedml", "variant.xml"]
    # A rerun builds it again from the cached file.
    assert np.array_equal(run.result.rerun().species["A"], _a(run))


@pytest.mark.parametrize(
    "name, named",
    [
        ("unlisted.sedml", "model.xml"),
        ("outside.sedml", "../../outside.xml"),
        ("data.sedml", "data.csv"),
        ("cellml.sedml", "cellml"),
        ("two_models.sedml", "variant.xml"),
    ],
)
def test_an_experiment_that_needs_other_files_is_refused(biomodels, tmp_path, name, named):
    with pytest.raises(ModelError) as caught:
        bngsim.Model.from_biomodels(ID, experiment=name)
    error = caught.value
    assert error.code == "model.biomodels_experiment_files"
    assert named in str(error)
    assert error.details["experiment"] == name
    # A name the file gives is never read as a path.
    assert not (tmp_path.parent / "outside.xml").exists()
    assert "model.xml" not in biomodels.downloads()


def test_another_model_file_that_is_not_sbml_is_refused(biomodels):
    biomodels.files["variant.xml"] = (b"<model>not SBML</model>", "Not SBML.", True)
    biomodels.meta = entry.meta(biomodels.files)
    with pytest.raises(ModelError) as caught:
        bngsim.Model.from_biomodels(ID, experiment="variant.sedml")
    assert caught.value.code == "model.biomodels_not_sbml"
    assert caught.value.details["file"] == "variant.xml"


def test_a_file_listed_twice_is_refused(biomodels):
    meta = entry.meta()
    twice = next(r for r in meta["files"]["additional"] if r["name"] == "figure1.sedml")
    meta["files"]["additional"].append(dict(twice))
    biomodels.meta = meta
    with pytest.raises(ModelError) as caught:
        bngsim.Model.from_biomodels(ID, experiment="figure1.sedml")
    assert caught.value.code == "model.biomodels_unexpected"
    assert "twice" in str(caught.value)


def test_an_unpublished_sha256_is_refused(biomodels):
    with pytest.raises(ModelError) as caught:
        bngsim.Model.from_biomodels(ID, experiment="unpublished.sedml")
    assert caught.value.code == "model.biomodels_unexpected"
    assert "sha256" in str(caught.value)
    assert "unpublished.sedml" not in biomodels.downloads()


def test_a_sha256_in_another_form_is_no_published_sha256(biomodels):
    meta = entry.meta()
    for row in meta["files"]["additional"]:
        if row["name"] == "figure1.sedml":
            row["sha256sum"] = row["sha256sum"].upper()
    biomodels.meta = meta
    with pytest.raises(ModelError) as caught:
        bngsim.Model.from_biomodels(ID, experiment="figure1.sedml")
    assert caught.value.code == "model.biomodels_unexpected"


def test_a_model_file_with_no_published_sha256_is_refused(biomodels):
    data, description, _ = entry.FILES["variant.xml"]
    biomodels.files["variant.xml"] = (data, description, False)
    biomodels.meta = entry.meta(biomodels.files)
    with pytest.raises(ModelError) as caught:
        bngsim.Model.from_biomodels(ID, experiment="variant.sedml")
    assert caught.value.code == "model.biomodels_unexpected"


def test_a_file_with_no_time_course_is_refused_by_the_reader(biomodels):
    with pytest.raises(bngsim.ConversionError, match="uniformTimeCourse"):
        bngsim.Model.from_biomodels(ID, experiment="steady.sedml")


# ─── BioModels' answer changes shape: refuse, never guess ────────────────────


def test_a_listing_in_another_shape_is_unknown_and_refused(biomodels):
    meta = entry.meta()
    meta["files"]["additional"] = {"renamed": meta["files"]["additional"]}
    biomodels.meta = meta
    model = bngsim.Model.from_biomodels(ID)
    assert model.describe()["source"]["biomodels_experiments"] is None
    with pytest.raises(ModelError) as caught:
        bngsim.Model.from_biomodels(ID, experiment="figure1.sedml", refresh=True)
    assert caught.value.code == "model.biomodels_unexpected"


def test_rows_in_another_shape_are_left_out_of_the_listing(biomodels):
    meta = entry.meta()
    meta["files"]["additional"] += ["figure9.sedml", {"name": 7}, {"description": "no name"}]
    biomodels.meta = meta
    listed = bngsim.Model.from_biomodels(ID).describe()["source"]["biomodels_experiments"]
    assert [row["file"] for row in listed] == entry.EXPERIMENTS


def test_a_cached_main_file_that_is_not_the_one_listed_now_is_refused(biomodels, tmp_path):
    bngsim.Model.from_biomodels(ID)
    for record in tmp_path.glob(f"{ID}.*.json"):
        old = json.loads(record.read_text())
        old.pop("experiments")
        record.write_text(json.dumps(old))
    # BioModels now lists another main file under the same version.
    changed = entry.DECAY.replace(b'value="0.5"', b'value="0.6"')
    biomodels.files[MAIN] = (changed, entry.FILES[MAIN][1], True)
    biomodels.meta = entry.meta(biomodels.files)
    with pytest.raises(ModelError) as caught:
        bngsim.Model.from_biomodels(ID, experiment="figure1.sedml")
    assert caught.value.code == "model.biomodels_unexpected"
    assert "refresh=True" in str(caught.value)


@pytest.mark.parametrize(
    "listing",
    [[{"file": "figure1.sedml"}], "x", [{"file": 1, "sha256": None}], None],
)
def test_a_cached_listing_in_another_shape_is_asked_for_again(biomodels, tmp_path, listing):
    bngsim.Model.from_biomodels(ID)
    for record in tmp_path.glob(f"{ID}.*.json"):
        old = json.loads(record.read_text())
        old["experiments"] = listing
        record.write_text(json.dumps(old))
    biomodels.offline = True
    model = bngsim.Model.from_biomodels(ID)
    assert model.describe()["source"]["biomodels_experiments"] is None
    str(model.describe())
    with pytest.raises(ModelError) as caught:
        bngsim.Model.from_biomodels(ID, experiment="figure1.sedml")
    assert caught.value.code == "model.fetch_failed"
    assert "kept without the entry's list" in str(caught.value)
    biomodels.offline = False
    model, _ = bngsim.Model.from_biomodels(ID, experiment="figure1.sedml")
    assert model.describe()["source"]["biomodels_experiment"]["file"] == "figure1.sedml"


def test_a_clone_has_a_listing_of_its_own(biomodels):
    model = bngsim.Model.from_biomodels(ID)
    copy = model.clone()
    copy._source["biomodels_experiments"][0]["template"] = "changed"
    assert model.describe()["source"]["biomodels_experiments"][0]["template"] is True


def test_a_copy_cached_before_listings_fetches_the_listing(biomodels, tmp_path):
    bngsim.Model.from_biomodels(ID)
    for record in tmp_path.glob(f"{ID}.*.json"):
        old = json.loads(record.read_text())
        for key in ("experiments", "files"):
            old.pop(key)
        record.write_text(json.dumps(old))
    biomodels.offline = True
    model = bngsim.Model.from_biomodels(ID)
    assert model.describe()["source"]["biomodels_experiments"] is None
    assert "refresh" in str(model.describe())
    biomodels.offline = False
    model, _ = bngsim.Model.from_biomodels(ID, experiment="figure1.sedml")
    assert model.describe()["source"]["biomodels_experiment"]["file"] == "figure1.sedml"


# ─── The record names the experiment only where it ran as read ──────────────


def test_a_changed_protocol_is_not_recorded_as_the_experiment(biomodels):
    model, spec = bngsim.Model.from_biomodels(ID, experiment="figure1.sedml")
    shorter = dataclasses.replace(
        spec,
        steps=(spec.steps[0], dataclasses.replace(spec.steps[1], t_span=(0.0, 1.0))),
    )
    with pytest.warns(UserWarning, match="not recorded as"):
        run = bngsim.run_protocol(model, shorter)[0]
    assert run.result.record["run"]["experiment"] is None


def test_a_lossy_run_is_not_recorded_as_the_experiment(biomodels):
    with pytest.warns(bngsim.ConversionWarning, match="compartment"):
        model, spec = bngsim.Model.from_biomodels(ID, experiment="lossy.sedml")
    with pytest.raises(bngsim.ConversionError):
        bngsim.run_protocol(model, spec)
    with (
        pytest.warns(UserWarning, match="only approximately"),
        pytest.warns(bngsim.ConversionWarning, match="as nearly as it holds it"),
    ):
        run = bngsim.run_protocol(model, spec, allow_lossy=True)[0]
    assert run.result.record["run"]["experiment"] is None


@pytest.mark.parametrize("given", [{"rtol": 1e-3}, {"atol": 1e-12}])
def test_tolerances_in_place_of_the_files_are_not_the_experiment(biomodels, given):
    model, spec = bngsim.Model.from_biomodels(ID, experiment="figure1.sedml")
    with pytest.warns(UserWarning, match="replaced the tolerances"):
        run = bngsim.run_protocol(model, spec, **given)[0]
    assert run.result.record["run"]["experiment"] is None


def test_a_seed_is_still_the_experiment(biomodels):
    # A seed seeds only the runs the file names none for: still the file as written.
    model, spec = bngsim.Model.from_biomodels(ID, experiment="ssa.sedml")
    run = bngsim.run_protocol(model, spec, seed=7)[0]
    assert run.result.record["run"]["experiment"]["file"] == "ssa.sedml"


def test_an_algorithm_bngsim_does_not_have_is_not_the_experiment(biomodels):
    with pytest.warns(bngsim.ConversionWarning, match="KISAO:0000304"):
        model, spec = bngsim.Model.from_biomodels(ID, experiment="unmapped.sedml")
    with pytest.warns(UserWarning, match="KISAO:0000304"):
        run = bngsim.run_protocol(model, spec)[0]
    assert run.result.record["run"]["experiment"] is None


def test_a_simulation_no_task_runs_is_not_read_for_its_algorithm(biomodels):
    model, spec = bngsim.Model.from_biomodels(ID, experiment="unused_sim.sedml")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run = bngsim.run_protocol(model, spec)[0]
    assert run.result.record["run"]["experiment"]["file"] == "unused_sim.sedml"


@pytest.mark.parametrize("name", ["noalgorithm.sedml", "noalgorithmelement.sedml"])
def test_an_algorithm_named_by_no_term_is_not_the_experiment(biomodels, name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", bngsim.ConversionWarning)
        model, spec = bngsim.Model.from_biomodels(ID, experiment=name)
    with pytest.warns(UserWarning, match="no algorithm"):
        run = bngsim.run_protocol(model, spec)[0]
    assert run.result.record["run"]["experiment"] is None


def test_a_file_with_no_task_is_read_for_its_time_courses_algorithm(biomodels):
    # With no task, the reader runs each time course; its algorithm counts.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", bngsim.ConversionWarning)
        model, spec = bngsim.Model.from_biomodels(ID, experiment="notask.sedml")
    with pytest.warns(UserWarning, match="KISAO:0000304"):
        run = bngsim.run_protocol(model, spec)[0]
    assert run.result.record["run"]["experiment"] is None


def test_a_changed_model_is_not_recorded_as_the_experiment(biomodels):
    model, spec = bngsim.Model.from_biomodels(ID, experiment="figure1.sedml")
    model.set_concentration("A", 50.0)
    with pytest.warns(UserWarning, match="not recorded as"):
        run = bngsim.run_protocol(model, spec)[0]
    assert run.result.record["run"]["experiment"] is None


def test_a_changed_parameter_is_not_recorded_as_the_experiment(biomodels):
    model, spec = bngsim.Model.from_biomodels(ID, experiment="figure1.sedml")
    model.set_param("k", 1.0)
    with pytest.warns(UserWarning, match="parameter k"):
        run = bngsim.run_protocol(model, spec)[0]
    assert run.result.record["run"]["experiment"] is None


def test_a_pinned_parameter_is_not_recorded_as_the_experiment(biomodels):
    # A pin at the value the expression gives moves no number: only the
    # parameter's attachment to its expression says the model changed.
    model, spec = bngsim.Model.from_biomodels(ID, experiment="derived.sedml")
    model.set_param("k2", model.get_param("k2"), force_override=True)
    with pytest.warns(UserWarning, match="no longer follows its expression"):
        run = bngsim.run_protocol(model, spec)[0]
    assert run.result.record["run"]["experiment"] is None
    model, spec = bngsim.Model.from_biomodels(ID, experiment="derived.sedml")
    assert bngsim.run_protocol(model, spec)[0].result.record["run"]["experiment"]


def test_a_model_with_compartment_sizes_is_not_recorded_as_the_experiment(biomodels):
    model, spec = bngsim.Model.from_biomodels(ID, experiment="figure1.sedml")
    resized = bngsim.Model.from_sbml(
        model.describe()["source"]["path"], compartment_sizes={"default_compartment": 2.0}
    )
    with pytest.warns(UserWarning, match="compartment sizes"):
        run = bngsim.run_protocol(resized, spec)[0]
    assert run.result.record["run"]["experiment"] is None


def test_an_edited_model_is_not_recorded_as_the_experiment(biomodels):
    model, spec = bngsim.Model.from_biomodels(ID, experiment="figure1.sedml")
    with pytest.warns(UserWarning, match="nothing in the model reads"):
        model.add_table_function("drive", times=[0.0, 10.0], values=[1.0, 1.0])
    with pytest.warns(UserWarning, match="changed since its load"):
        run = bngsim.run_protocol(model, spec)[0]
    assert run.result.record["run"]["experiment"] is None


def test_the_same_file_loaded_by_hand_is_the_experiment(biomodels):
    # The experiment is the file and the protocol, not the call that loaded it.
    model, spec = bngsim.Model.from_biomodels(ID, experiment="figure1.sedml")
    again = bngsim.Model.from_sbml(model.describe()["source"]["path"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run = bngsim.run_protocol(again, spec)[0]
    assert run.result.record["run"]["experiment"]["file"] == "figure1.sedml"


def test_a_model_whose_file_could_not_be_read_is_not_the_experiment(biomodels):
    # The load re-reads the file for its sha256, and records None where it cannot:
    # two unknowns are no match.
    model, spec = bngsim.Model.from_biomodels(ID, experiment="figure1.sedml")
    model._source["sha256"] = None
    spec = dataclasses.replace(spec, _origin={**spec._origin, "model_sha256": None})
    with pytest.warns(UserWarning, match="not the SBML file"):
        run = bngsim.run_protocol(model, spec)[0]
    assert run.result.record["run"]["experiment"] is None


def test_another_model_is_not_recorded_as_the_experiment(biomodels):
    _, spec = bngsim.Model.from_biomodels(ID, experiment="figure1.sedml")
    other, _ = bngsim.Model.from_biomodels(ID, experiment="variant.sedml")
    with pytest.warns(UserWarning, match="not recorded as"):
        run = bngsim.run_protocol(other, spec)[0]
    assert run.result.record["run"]["experiment"] is None


def test_a_spec_read_back_from_json_carries_no_experiment(biomodels):
    model, spec = bngsim.Model.from_biomodels(ID, experiment="figure1.sedml")
    again = bngsim.convert.ProtocolSpec.from_json(spec.to_json())
    assert again == spec
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        run = bngsim.run_protocol(model, again)[0]
    assert run.result.record["run"]["experiment"] is None


def test_the_experiment_is_checked_and_rerun_as_any_run(biomodels):
    model, spec = bngsim.Model.from_biomodels(ID, experiment="figure1.sedml")
    result = bngsim.run_protocol(model, spec)[0].result
    assert result.check(require=["tolerance", "grid"])["ok"]
    again = result.rerun()
    assert np.array_equal(again.species["A"], result.species["A"])
    assert again.record["run"]["rerun_of"] is not None


# ─── The call's arguments ────────────────────────────────────────────────────


def test_an_experiment_is_named_by_a_string(biomodels):
    with pytest.raises(bngsim.ArgumentTypeError):
        bngsim.Model.from_biomodels(ID, experiment=1)  # type: ignore[call-overload]


def test_an_experiment_takes_no_compartment_sizes(biomodels):
    with pytest.raises(bngsim.UsageError, match="compartment_sizes"):
        bngsim.Model.from_biomodels(
            ID, experiment="figure1.sedml", compartment_sizes={"default_compartment": 2.0}
        )
    assert biomodels.urls == []


def test_a_version_pins_the_experiment_too(biomodels):
    model, _ = bngsim.Model.from_biomodels(ID, version=VERSION, experiment="figure1.sedml")
    assert model.describe()["source"]["biomodels_version"] == VERSION
    assert all(f"{ID}.{VERSION}" in u for u in biomodels.urls)


# ─── The bngsim command: run and check --experiment ─────────────────────────

#: Run before the command: BioModels answers as FakeBioModels does, and each
#: request is logged to $FAKE_LOG.
_FAKE = f"""
import os, sys
sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r})
import _biomodels_entry
from bngsim import _biomodels
_biomodels._get = _biomodels_entry.FakeBioModels(log=os.environ["FAKE_LOG"])
from bngsim._cli import main
raise SystemExit(main(sys.argv[1:]))
"""


@pytest.fixture
def command(tmp_path):
    log = tmp_path / "urls.log"

    def run(*args: str) -> tuple[subprocess.CompletedProcess, list[str]]:
        env = {**os.environ, "BNGSIM_BIOMODELS_CACHE_DIR": str(tmp_path / "cache")}
        env["FAKE_LOG"] = str(log)
        done = subprocess.run(
            [sys.executable, "-c", _FAKE, *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=300,
            cwd=tmp_path,
            env=env,
        )
        return done, (log.read_text().split("\n")[:-1] if log.exists() else [])

    return run


def test_run_experiment_runs_the_file_and_records_it(command, tmp_path):
    done, _ = command("run", ID, "--experiment", "figure1.sedml", "--json", "--out", "arrays")
    assert done.returncode == 0, done.stderr
    payload = json.loads(done.stdout)
    assert payload["model"] == ID
    assert payload["recorded_as_experiment"] is True
    assert payload["experiment"]["file"] == "figure1.sedml"
    assert payload["experiment"]["template"] is False
    (run,) = payload["runs"]
    assert run["record"]["run"]["experiment"]["file"] == "figure1.sedml"
    assert run["record"]["run"]["t_end"] == 4.0
    last = run["digest"]["observables"]["columns"][0]["last"]
    assert last == pytest.approx(100 * np.exp(-0.25 * 4), rel=1e-6)
    assert np.load(tmp_path / "arrays" / "0.npz")["time"][-1] == 4.0


def test_check_experiment_checks_each_run(command):
    done, _ = command("check", ID, "--experiment", "figure1.sedml", "--json")
    assert done.returncode == 0, done.stderr
    (run,) = json.loads(done.stdout)["runs"]
    assert run["check"]["ok"] is True
    assert {c["name"] for c in run["check"]["checks"]} >= {"tolerance", "grid"}
    done, _ = command("check", ID, "--experiment", "figure1.sedml")
    assert done.returncode == 0, done.stderr
    assert "reproducing figure 1B" in done.stdout
    assert "OK:" in done.stdout


def test_check_experiment_exits_6_where_a_check_is_not_ok(command):
    # A stochastic run is one draw, which check() never calls ok.
    done, _ = command("check", ID, "--experiment", "ssa.sedml", "--seed", "1", "--json")
    assert done.returncode == 6, done.stderr
    (run,) = json.loads(done.stdout)["runs"]
    assert run["method"] == "ssa"
    assert run["check"]["ok"] is False
    assert run["record"]["run"]["seed"] is not None


def test_options_the_file_has_no_run_for_are_refused(command):
    done, _ = command("run", ID, "--experiment", "figure1.sedml", "--seed", "1", "--json")
    assert done.returncode == 2
    assert json.loads(done.stderr)["details"]["argument"] == "--seed"


def test_a_file_bngsim_cannot_read_as_a_protocol_exits_3(command):
    done, _ = command("run", ID, "--experiment", "steady.sedml", "--json")
    assert done.returncode == 3, done.stderr
    assert json.loads(done.stderr)["type"] == "ConversionError"


def test_check_of_a_scan_names_each_point(command):
    done, _ = command("check", ID, "--experiment", "scan.sedml")
    assert done.returncode == 0, done.stderr
    assert "k = 0.25: OK" in done.stdout
    assert "k = 0.5: OK" in done.stdout
    done, _ = command("check", ID, "--experiment", "scan.sedml", "--json")
    (run,) = json.loads(done.stdout)["runs"]
    assert run["values"] == [0.25, 0.5]
    assert [c["ok"] for c in run["checks"]] == [True, True]
    assert run["record"]["run"]["experiment"]["file"] == "scan.sedml"


@pytest.mark.parametrize(
    "name, extra, why",
    [
        ("lossy.sedml", ["--allow-lossy"], "only approximately"),
        ("unmapped.sedml", [], "KISAO:0000304"),
    ],
)
def test_a_run_not_of_the_file_as_written_says_so_from_the_command(command, name, extra, why):
    done, _ = command("run", ID, "--experiment", name, "--json", *extra)
    assert done.returncode == 0, done.stderr
    # Said once: the read and the check before the run say nothing of it.
    assert done.stderr.count(why) == 1, done.stderr
    payload = json.loads(done.stdout)
    assert payload["recorded_as_experiment"] is False
    assert payload["runs"][0]["record"]["run"]["experiment"] is None
    done, _ = command("run", ID, "--experiment", name, *extra)
    assert "no run is recorded as the experiment" in done.stdout


def test_a_template_run_from_the_command_says_so(command):
    done, _ = command("run", ID, "--experiment", "figure2.sedml", "--json")
    assert done.returncode == 0, done.stderr
    payload = json.loads(done.stdout)
    assert payload["experiment"]["template"] is True
    notices = payload["runs"][0]["record"]["notices"]
    assert "biomodels.template" in [n["code"] for n in notices]
    done, _ = command("run", ID, "--experiment", "figure2.sedml")
    assert "a template" in done.stdout.splitlines()[0]


@pytest.mark.parametrize(
    "extra, flag",
    [
        (["--t-end", "3"], "--t-end"),
        (["--n-points", "3"], "--n-points"),
        (["--sample-times", "1,2"], "--sample-times"),
        (["--set", "k=1"], "--set"),
        (["--method", "ssa"], "--method"),
        (["--sensitivity-params", "k"], "--sensitivity-params"),
        (["--atol", "auto"], "--atol"),
        (["--atol", "1e-12"], "--atol"),
        (["--rtol", "1e-9"], "--rtol"),
        (["--network"], "--network"),
    ],
)
def test_options_the_experiment_sets_are_refused_before_any_fetch(command, extra, flag):
    done, urls = command("run", ID, "--experiment", "figure1.sedml", "--json", *extra)
    assert done.returncode == 2, done.stderr
    error = json.loads(done.stderr)
    assert error["details"]["argument"] == flag
    assert urls == []


def test_experiment_is_for_a_biomodels_id(command, tmp_path):
    (tmp_path / "model.xml").write_bytes(entry.DECAY)
    done, urls = command("run", "model.xml", "--experiment", "figure1.sedml", "--json")
    assert done.returncode == 2
    assert json.loads(done.stderr)["details"]["argument"] == "--experiment"
    done, urls = command("run", ID, "--t-end", "1", "--allow-lossy", "--json")
    assert done.returncode == 2
    assert json.loads(done.stderr)["details"]["argument"] == "--allow-lossy"
    assert urls == []


def test_an_unlisted_experiment_names_the_option(command):
    done, _ = command("run", ID, "--experiment", "figure", "--json")
    assert done.returncode == 1
    error = json.loads(done.stderr)
    assert error["code"] == "model.biomodels_no_experiment"
    assert error["remedies"] == []
    assert f"bngsim inspect {ID}" in error["message"]


def test_inspect_lists_the_experiments(command):
    done, _ = command("inspect", ID)
    assert done.returncode == 0, done.stderr
    assert "figure1.sedml" in done.stdout
    assert "experiment=" in done.stdout


# ─── BioModels itself, only when asked for ───────────────────────────────────


@pytest.mark.skipif(
    os.environ.get("BNGSIM_LIVE_BIOMODELS") != "1",
    reason="fetches from BioModels; set BNGSIM_LIVE_BIOMODELS=1 to run it",
)
def test_live_biomodels(tmp_path, monkeypatch):
    """What the fetch relies on BioModels for, checked against BioModels.

    A failure here says what BioModels changed: the JSON's fields, a published
    sha256, the CRBM template's description or ids, or a reference the fetch
    refuses."""
    monkeypatch.setattr(_biomodels, "CACHE_DIR", tmp_path)
    model = bngsim.Model.from_biomodels("BIOMD0000000700")
    listed = model.describe()["source"]["biomodels_experiments"]
    assert listed is not None, "BioModels' JSON no longer lists files as the fetch reads them"
    figure = {row["file"]: row for row in listed}["figure1.sedml"]
    assert figure["sha256"], "BioModels no longer publishes the SED-ML's sha256"
    assert "figure 1B" in figure["description"]
    model, spec = bngsim.Model.from_biomodels("BIOMD0000000700", experiment="figure1.sedml")
    result = bngsim.run_protocol(model, spec)[0].result
    assert result.record["run"]["experiment"]["template"] is False
    assert result.check()["ok"]
    # A template by BioModels' description, and one by its content alone.
    listed = bngsim.Model.from_biomodels("BIOMD0000000019").describe()["source"][
        "biomodels_experiments"
    ]
    assert [row["template"] for row in listed] == [True]
    with pytest.warns(UserWarning, match="template"):
        model, _ = bngsim.Model.from_biomodels("BIOMD0000000931", experiment="Voliotis2019.sedml")
    assert model.describe()["source"]["biomodels_experiment"]["template"] is True
    # Experiments of another model file of the entry.
    model, spec = bngsim.Model.from_biomodels("BIOMD0000000278", experiment="lemaire04_addB.sedml")
    assert model.describe()["source"]["biomodels_file"] == "lemaire04_addB.xml"
    assert bngsim.run_protocol(model, spec)
