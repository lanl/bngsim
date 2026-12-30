"""``ci/unstarted_jobs.py``: which forced-jit jobs GitHub never started (#1488).

GitHub sometimes gives a job no runner. The job ends cancelled having run
nothing, and the run is marked failed. forced-jit-rerun.yml re-runs such a run up
to three times, and forced-jit.yml's Report leaves the tracking issue to the last
attempt, which names the jobs that still got no runner. Both
ask this script whether a run failed only that way. A wrong "yes" would hide a
real failure from the tracking issue until the re-run reports it, and re-run a
real failure. A wrong "no" leaves the night without its macOS result.

The job listings below are cut down from GitHub's own listings for forced-jit's
red runs of November 2026, keeping the fields the script reads.
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _ci_workflow import strip_comments  # noqa: E402
from _source_root import bngsim_source_root  # noqa: E402

REPO_ROOT = bngsim_source_root() or Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "ci" / "unstarted_jobs.py"
WORKFLOWS = REPO_ROOT / ".github" / "workflows"

if not SCRIPT.is_file():  # an installed wheel carries no ci/ directory
    pytest.skip("ci/unstarted_jobs.py lives in the source root", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("bngsim_ci_unstarted_jobs", SCRIPT)
assert _spec and _spec.loader
uj = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(uj)

PREFIX = "Python suite"
SUITE = "Python suite · every model through MIR · "


def _ran(name, conclusion="success", job_id=1):
    """A job a runner took: it has a runner and steps, whatever its outcome."""
    steps = [{"name": "Set up job", "conclusion": "success"}]
    return {"id": job_id, "name": name, "conclusion": conclusion, "runner_id": 1000129795,
            "runner_name": "GitHub Actions 1000129795", "steps": steps}  # fmt: skip


def _no_runner(name, job_id):
    """A job GitHub gave no runner, as its listing shows one."""
    return {"id": job_id, "name": name, "conclusion": "cancelled", "runner_id": 0,
            "runner_name": "", "steps": []}  # fmt: skip


def _report(conclusion=None):
    """Report, as it lists itself while it runs (conclusion None), or after."""
    return {"id": 9, "name": "Report", "conclusion": conclusion, "runner_id": 7, "steps": [{}]}


def _run(stdin_jobs, total=None):
    listing = {"total_count": len(stdin_jobs) if total is None else total, "jobs": stdin_jobs}
    return _main(json.dumps(listing))


def _main(text):
    stdin, stdout, stderr = sys.stdin, sys.stdout, sys.stderr
    sys.stdin, sys.stdout, sys.stderr = io.StringIO(text), io.StringIO(), io.StringIO()
    try:
        code = uj.main(["--prefix", PREFIX])
        return code, sys.stdout.getvalue(), sys.stderr.getvalue()
    finally:
        sys.stdin, sys.stdout, sys.stderr = stdin, stdout, stderr


def test_a_leg_given_no_runner_is_named_with_its_id():
    """2026-11-12: macOS 1/2 never started, the other three passed, and Report
    was running when it asked."""
    code, out, _ = _run(
        [
            _ran(SUITE + "ubuntu-latest · 1/2", job_id=1),
            _no_runner(SUITE + "macos-15 · 1/2", 131321176639),
            _ran(SUITE + "ubuntu-latest · 2/2", job_id=2),
            _ran(SUITE + "macos-15 · 2/2", job_id=3),
            _report(),
        ]
    )
    assert code == 0
    assert out == f"131321176639\t{SUITE}macos-15 · 1/2\n"


def test_two_legs_given_no_runner_are_both_named():
    """2026-11-04: both macOS shards never started."""
    code, out, _ = _run(
        [
            _no_runner(SUITE + "macos-15 · 2/2", 126684814082),
            _no_runner(SUITE + "macos-15 · 1/2", 126684814134),
            _ran(SUITE + "ubuntu-latest · 1/2", job_id=1),
            _ran(SUITE + "ubuntu-latest · 2/2", job_id=2),
            _report("failure"),
        ]
    )
    assert code == 0
    assert [line.split("\t")[0] for line in out.splitlines()] == ["126684814082", "126684814134"]


@pytest.mark.parametrize(
    "sign",
    [
        pytest.param({"runner_id": 1000129795, "steps": []}, id="a-runner-and-no-step-yet"),
        pytest.param(
            {"runner_id": 0, "steps": [{"name": "Set up job"}]}, id="a-step-and-no-runner"
        ),
    ],
)
def test_either_sign_of_having_run_means_the_leg_ran(sign):
    """A cancelled leg with a runner, or with a step, was started and stopped:
    its result is a cancellation of its own, not a missing one."""
    leg = {**_no_runner(SUITE + "macos-15 · 1/2", 5), **sign}
    assert _run([leg, _ran(SUITE + "ubuntu-latest · 1/2")]) == (0, "", "")


def test_a_skipped_leg_is_no_failure_beside_one_given_no_runner():
    """A job its ``if:`` skipped has no runner and no steps either, but it is
    not missing a result, and must not stop the missing leg's re-run."""
    skipped = {"id": 4, "name": SUITE + "ubuntu-latest · 2/2", "conclusion": "skipped",
               "runner_id": None, "steps": []}  # fmt: skip
    code, out, _ = _run([_no_runner(SUITE + "macos-15 · 1/2", 5), skipped])
    assert (code, out.split("\t")[0]) == (0, "5")


@pytest.mark.parametrize(
    "jobs",
    [
        pytest.param(  # 2026-11-07: tests failed on ubuntu-26.04
            [_ran(SUITE + "ubuntu-latest · 2/2", "failure"), _ran(SUITE + "macos-15 · 1/2")],
            id="a-leg-that-ran-and-failed",
        ),
        pytest.param(  # a real failure the same night as a missing leg
            [
                _ran(SUITE + "ubuntu-latest · 2/2", "failure"),
                _no_runner(SUITE + "macos-15 · 1/2", 5),
            ],
            id="a-failure-beside-a-leg-with-no-runner",
        ),
        pytest.param(  # cancelled once running: a timeout, or a person, mid-suite
            [_ran(SUITE + "macos-15 · 1/2", "cancelled"), _ran(SUITE + "ubuntu-latest · 1/2")],
            id="a-leg-cancelled-while-it-ran",
        ),
        pytest.param(  # 2026-11-09: every leg passed and the run was red anyway
            [_ran(SUITE + "macos-15 · 1/2"), _ran(SUITE + "ubuntu-latest · 1/2", "skipped")],
            id="every-leg-passed-or-skipped",
        ),
        pytest.param(  # a leg still running cannot be called never-started
            [{**_no_runner(SUITE + "macos-15 · 1/2", 5), "conclusion": None}],
            id="a-leg-with-no-conclusion-yet",
        ),
    ],
)
def test_a_run_with_a_result_of_its_own_names_nothing(jobs):
    """Only a run whose every missing result is a job that never started is
    left to the re-run; anything else is reported as it stands."""
    assert _run(jobs + [_report("failure")]) == (0, "", "")


def test_jobs_outside_the_prefix_are_not_judged():
    """Report is not a suite leg: its failure says nothing about the suite, and
    a Report that never started is no reason to re-run the run."""
    assert _run([_ran(SUITE + "macos-15 · 1/2"), _report("failure")]) == (0, "", "")
    assert _run([_ran(SUITE + "macos-15 · 1/2"), _no_runner("Report", 9)]) == (0, "", "")


def test_a_partial_listing_is_refused():
    """A failed job on a page this did not read would be missed, and the run
    re-run instead of reported."""
    code, out, err = _run([_no_runner(SUITE + "macos-15 · 1/2", 5)], total=150)
    assert (code, out) == (2, "")
    assert "1 of 150" in err


@pytest.mark.parametrize(
    "text",
    ["", "<!DOCTYPE html>", "[]", '{"jobs": {}}', '{"jobs": ["x"]}', '{"message": "Not Found"}'],
)
def test_what_is_not_a_job_listing_is_refused(text):
    """An error page or an API error reads as no listing, not as an empty one:
    both callers then report the run as it stands."""
    code, out, err = _main(text)
    assert (code, out) == (2, "")
    assert err.startswith("unstarted_jobs: ")


def _text(name: str) -> str:
    return (WORKFLOWS / name).read_text(encoding="utf-8")


@pytest.mark.skipif(not WORKFLOWS.is_dir(), reason=".github/workflows is not in this checkout")
def test_the_workflows_ask_about_the_suite_jobs_by_their_name():
    """The prefix both callers pass must be how forced-jit's suite jobs are
    named; renamed, every job would fall outside it, and no run would be re-run."""
    forced = _text("forced-jit.yml")
    rerun = _text("forced-jit-rerun.yml")
    suite_name = re.search(r"^  suite:\n    name: (.+)$", forced, re.M)
    assert suite_name and suite_name.group(1).startswith(PREFIX + " ")
    asked = r'ci/unstarted_jobs\.py --prefix "([^"]+)"'
    assert re.findall(asked, forced) == [PREFIX]
    assert re.findall(asked, rerun) == [PREFIX]


@pytest.mark.skipif(not WORKFLOWS.is_dir(), reason=".github/workflows is not in this checkout")
def test_the_rerun_follows_forced_jit_by_its_name():
    """workflow_run matches a workflow by its name: line, not its file name."""
    name = re.search(r"^name: (.+)$", _text("forced-jit.yml"), re.M)
    assert name
    assert re.search(
        rf"^    workflows: \[{re.escape(name.group(1))}\]$", _text("forced-jit-rerun.yml"), re.M
    )


def _steps(name: str, job: str) -> list[str]:
    """The steps of one job of a workflow, comments dropped, each as its text
    from its ``- `` line up to the next step's."""
    text = strip_comments(_text(name))
    body = re.split(rf"^  {job}:$", text, flags=re.M)[1]
    body = re.split(r"^  [A-Za-z0-9_-]+:$", body, flags=re.M)[0]  # up to the next job
    return re.split(r"^      - ", body, flags=re.M)[1:]


@pytest.mark.skipif(not WORKFLOWS.is_dir(), reason=".github/workflows is not in this checkout")
def test_the_rerun_is_bounded_and_only_for_a_failed_run_of_its_own():
    """Without the attempt guard, a re-run that failed would be re-run for ever;
    without the event guard, a pull request's run would be re-run; without the
    conclusion guard, a run a person cancelled would be."""
    text = strip_comments(_text("forced-jit-rerun.yml"))
    cond = re.search(r"^    if: >-\n((?:      .+\n)+)", text, re.M)
    assert cond, "the rerun job's if: is no longer a folded block"
    for guard in (
        "github.event.workflow_run.conclusion == 'failure'",
        "github.event.workflow_run.run_attempt < 4",
        "github.event.workflow_run.event != 'pull_request'",
    ):
        assert guard in cond.group(1), guard
    # The jobs of the attempt that failed: the first one's would still show jobs
    # that never started when a later attempt has a failure of its own.
    assert "ATTEMPT: ${{ github.event.workflow_run.run_attempt }}" in text
    assert "/attempts/$ATTEMPT/jobs?" in text


@pytest.mark.skipif(not WORKFLOWS.is_dir(), reason=".github/workflows is not in this checkout")
def test_report_decides_on_every_attempt_and_never_loses_the_issue():
    """Report asks on every attempt which jobs never started, to hold the issue
    for a re-run or to name them, never on a pull request, and the
    steps that decide it cannot fail the job: a failed checkout would skip the
    issue step, whose condition carries an implicit success()."""
    steps = _steps("forced-jit.yml", "report")
    deciding = [s for s in steps if "ci/unstarted_jobs.py" in s]
    assert len(deciding) == 2  # the sparse checkout and the step that runs it
    for step in deciding:
        assert "github.event_name != 'pull_request'" in step
        assert "run_attempt" not in step.split("run: |")[0]
        assert "continue-on-error: true" in step
    gated = [s for s in steps if s.startswith(("name: Open or update", "name: Fail the run"))]
    assert len(gated) == 2
    assert all("steps.unstarted.outputs.rerun != 'true'" in s for s in gated)


@pytest.mark.skipif(not WORKFLOWS.is_dir(), reason=".github/workflows is not in this checkout")
def test_both_workflows_report_to_the_same_tracking_issue():
    """The re-run's fallback comment finds the issue by title, as Report does."""
    titles = [
        re.findall(r'^\s+TITLE: "([^"]+)"$', _text(name), re.M)
        for name in ("forced-jit.yml", "forced-jit-rerun.yml")
    ]
    assert titles[0] == titles[1] == ["Nightly forced-JIT suite: failures"]


@pytest.mark.skipif(not WORKFLOWS.is_dir(), reason=".github/workflows is not in this checkout")
def test_the_fallback_comment_and_the_hold_are_wired_up():
    """The re-run's comment on the tracking issue is for when it could not
    re-run; unconditioned, it would post after every re-run that worked. Its
    job needs the permissions to re-run and to comment. Report's hold needs the
    step id the issue and fail steps read, and the output it reads; without
    them the hold is silently dead."""
    rerun_text = strip_comments(_text("forced-jit-rerun.yml"))
    assert re.search(r"^      actions: write\b", rerun_text, re.M)
    assert re.search(r"^      issues: write\b", rerun_text, re.M)
    comment = [s for s in _steps("forced-jit-rerun.yml", "rerun") if "gh issue comment" in s]
    assert len(comment) == 1
    assert re.search(r"^        if: failure\(\)$", comment[0], re.M)

    report_text = strip_comments(_text("forced-jit.yml")).split("\n  report:\n", 1)[1]
    assert re.search(r"^      actions: read\b", report_text, re.M)
    hold = [s for s in _steps("forced-jit.yml", "report") if "--prefix" in s]
    assert len(hold) == 1
    assert re.search(r"^        id: unstarted$", hold[0], re.M)
    assert 'echo "rerun=true" >> "$GITHUB_OUTPUT"' in hold[0]


def _script(step: str) -> str:
    """The shell text of a step's ``run: |``."""
    return textwrap.dedent(step.split("run: |\n", 1)[1])


@pytest.mark.skipif(not WORKFLOWS.is_dir(), reason=".github/workflows is not in this checkout")
@pytest.mark.skipif(
    os.name == "nt" or shutil.which("bash") is None,
    reason="POSIX-specific: the workflow's steps run under bash",
)
@pytest.mark.parametrize(
    ("attempt", "conclusion", "held", "said"),
    [
        (1, "cancelled", True, None),
        (3, "cancelled", True, None),
        (4, "cancelled", False, "gave them no runner in 4 attempts:\n  - " + SUITE + "macos-15"),
        (1, "failure", False, "**failure**"),
        (4, "failure", False, "**failure**"),
    ],
)
def test_report_holds_until_the_last_attempt_then_names_the_jobs(
    tmp_path, attempt, conclusion, held, said
):
    """The steps' own shell, with a ``gh`` that lists one leg and keeps the comment.
    The re-run stops at the same attempt: below it a held issue is reported by the
    next attempt, and at it by this one."""
    started = {} if conclusion == "cancelled" else {"runner_id": 7, "steps": [{"name": "x"}]}
    job = {"id": 1, "name": SUITE + "macos-15", "conclusion": conclusion, **started}
    (tmp_path / "jobs.json").write_text(json.dumps({"total_count": 1, "jobs": [job]}))
    (tmp_path / "ci").mkdir()
    shutil.copy(SCRIPT, tmp_path / "ci")
    gh = tmp_path / "gh"
    gh.write_text(
        '#!/bin/sh\ncase "$1 $2" in\n'
        f'  "api repos/o/r/actions/runs/9/attempts/{attempt}/"*) cat jobs.json;;\n'
        '  "issue list") echo 5;;\n  "issue comment") cp body.md said.md;;\n  *) exit 1;;\nesac\n'
    )
    gh.chmod(0o755)
    env = {
        "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
        "GITHUB_REPOSITORY": "o/r",
        "GITHUB_RUN_ID": "9",
        "GITHUB_RUN_ATTEMPT": str(attempt),
        "GITHUB_SHA": "0123456789",
        "GITHUB_OUTPUT": str(tmp_path / "output"),
        "RESULT": conclusion,
        "RUN_URL": "https://example.invalid",
        "TITLE": "t",
    }
    steps = _steps("forced-jit.yml", "report")
    (hold,) = (s for s in steps if "--prefix" in s)
    (tell,) = (s for s in steps if s.startswith("name: Open or update"))
    (tmp_path / "output").touch()
    subprocess.run(["bash", "-c", _script(hold)], cwd=tmp_path, env=env, check=True)
    assert ("rerun=true" in (tmp_path / "output").read_text()) is held
    if held:
        return
    subprocess.run(["bash", "-c", _script(tell)], cwd=tmp_path, env=env, check=True)
    assert said in (tmp_path / "said.md").read_text()
