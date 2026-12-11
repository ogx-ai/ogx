#!/usr/bin/env python3
# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""
Triage a failed replay run for missing recordings.

This is the on-demand half of the targeted record-if-missing design (the
typed signal it consumes was added in the RecordingNotFoundError change).
When the replay workflow ("Integration Tests (Replay)") fails, the
record-missing-on-replay-failure.yml workflow runs this script to answer:

1. Did any failed test fail because a recording is *missing* (the
   "Recording not found" log line from the API recording layer), as
   opposed to a genuine failure of a recorded response (bug or flake)?
2. Which providers and tests need recording, so the record workflow can
   be dispatched for only the affected lanes and tests?

Classification:
- miss event whose hash is ABSENT from the branch -> missing -> dispatch
- miss event whose hash is PRESENT on the branch  -> context-race flake
  (the #7069 race: a background worker's lookup context can resolve
  differently on the re-run) -> no dispatch; the test just needs a re-run
- failed job with no miss events -> real bug/flake -> no dispatch

Only the secret-free provider set (the same set the record workflow runs
automatically on pull_request) may be dispatched; key-bearing providers
stay on the maintainer-dispatch path.

The script prints a JSON plan to stdout and exits 0. A "no dispatch"
outcome is not an error.
"""

import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Make the repo root importable so the single source of truth for
# secret-free setups (tests/integration/suites.py) can be imported when the
# script runs as `python scripts/recording_triage.py`.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Replay job names: "Integration Tests (<client>, <setup>, <python>, client=<version>, <suite>)"
JOB_NAME_RE = re.compile(
    r"Integration Tests \(\s*[^,]+,\s*(?P<setup>[^,]+),\s*[^,]+,\s*client=[^,]+,\s*(?P<suite>\w+)\s*\)"
)

# A log record starts with a level prefix + ISO timestamp (ogx.log console format);
# any other non-blank line is a Rich continuation of the previous record.
RECORD_START_RE = re.compile(r"^\s*(TRACE|DEBUG|INFO|WARNING|ERROR|CRITICAL|Exception)\b.*\d{4}-\d{2}-\d{2}T")

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")

MISS_MESSAGE = "Recording not found"


def strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences from a log line."""
    return ANSI_RE.sub("", text)


def _split_logical_lines(log_text: str) -> list[str]:
    """Split raw log text into logical lines, joining Rich's line wrapping.

    ogx.log's console renderer wraps long records; the continuation lines
    carry no level/timestamp prefix, so any non-blank line that does not
    match RECORD_START_RE belongs to the previous record.
    """
    records: list[str] = []
    current = ""
    for raw in log_text.splitlines():
        line = strip_ansi(raw)
        if not line.strip():
            if current:
                records.append(current)
                current = ""
            continue
        if RECORD_START_RE.match(line):
            if current:
                records.append(current)
            current = line.strip()
        else:
            current = f"{current} {line.strip()}" if current else line.strip()
    if current:
        records.append(current)
    return records


@dataclass(frozen=True)
class MissEvent:
    """One 'Recording not found' log event from a failed job's log."""

    recording_id: str
    test_context: str | None
    method: str | None
    endpoint: str | None
    job_name: str


def _extract(pattern: str, record: str) -> str | None:
    match = re.search(pattern, record)
    return match.group(1) if match else None


def parse_miss_events(log_text: str, job_name: str = "") -> list[MissEvent]:
    """Extract all 'Recording not found' events from one job log.

    The structured line (added with RecordingNotFoundError) carries the
    request hash, method, endpoint, and test context. `model` and `url`
    are redacted by the repo's log processor and are not relied on.
    """
    events: list[MissEvent] = []
    for record in _split_logical_lines(log_text):
        if MISS_MESSAGE not in record:
            continue
        recording_id = _extract(r"recording_id=([0-9a-fA-F]{64})", record)
        if not recording_id:
            # The phrase can also appear in an error detail (e.g. a 500 body
            # dumped by a failing test) without the structured fields; those
            # are not triage-able and are skipped.
            continue
        events.append(
            MissEvent(
                recording_id=recording_id,
                test_context=_extract(r"test_context=(\S+)", record),
                method=_extract(r"method=([A-Z]+)", record),
                endpoint=_extract(r"endpoint=(\S+)", record),
                job_name=job_name,
            )
        )
    return events


def lane_from_job_name(job_name: str) -> tuple[str, str] | None:
    """Map a replay job name to (setup, suite); None if it is not a test lane."""
    match = JOB_NAME_RE.search(job_name)
    if not match:
        return None
    return match.group("setup").strip(), match.group("suite").strip()


def test_function_name(test_context: str) -> str | None:
    """Extract the test function name for a pytest -k expression.

    Parameterization is intentionally dropped: -k cannot match parameters
    anyway, and over-selecting sibling parameters is harmless under
    record-if-missing (the extra tests replay, idling the server seconds).
    """
    match = re.search(r"::test_[\w]+", test_context)
    return match.group(0).removeprefix("::") if match else None


def existing_recording_hashes(repo_root: Path) -> set[str]:
    """Collect every request hash that has a recording file on the branch.

    Mirrors the on-disk layout: tests/integration/**/recordings/<hash>.json,
    plus the model-list variant models-<hash>-<digest>.json.
    """
    hashes: set[str] = set()
    for path in Path(repo_root).glob("tests/integration/**/recordings/*.json"):
        stem = path.stem
        if stem.startswith("models-"):
            # models-<hash>-<digest>
            middle = stem[len("models-") :]
            if "-" in middle:
                hashes.add(middle.rsplit("-", 1)[0])
        else:
            hashes.add(stem)
    return hashes


@dataclass
class DispatchPlan:
    """The triage result: what (if anything) to dispatch."""

    should_dispatch: bool
    providers: list[str] = field(default_factory=list)
    pattern: str = ""
    missing: list[MissEvent] = field(default_factory=list)
    present: list[MissEvent] = field(default_factory=list)  # context-race flakes
    maintainer_path: list[MissEvent] = field(default_factory=list)  # key-bearing lanes
    unmatched_failed_jobs: list[str] = field(default_factory=list)
    failed_jobs: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(
            {
                "should_dispatch": self.should_dispatch,
                "failed_jobs": self.failed_jobs,
                "dispatch": {
                    "providers": ",".join(self.providers),
                    "pattern": self.pattern,
                    "suite": "",
                    "inference_mode": "record-if-missing",
                    "commit_mode": "pr",
                },
                "missing": [
                    {
                        "recording_id": e.recording_id,
                        "test_context": e.test_context,
                        "method": e.method,
                        "endpoint": e.endpoint,
                        "job_name": e.job_name,
                    }
                    for e in self.missing
                ],
                "present": [
                    {
                        "recording_id": e.recording_id,
                        "test_context": e.test_context,
                        "job_name": e.job_name,
                    }
                    for e in self.present
                ],
                "maintainer_path": [
                    {
                        "recording_id": e.recording_id,
                        "test_context": e.test_context,
                        "job_name": e.job_name,
                    }
                    for e in self.maintainer_path
                ],
                "unmatched_failed_jobs": self.unmatched_failed_jobs,
                "notes": self.notes,
            },
            indent=2,
        )


def secret_free_providers() -> frozenset[str]:
    """The setups marked secret_free in tests/integration/suites.py."""
    from tests.integration.suites import SETUP_DEFINITIONS

    return frozenset(k for k, v in SETUP_DEFINITIONS.items() if v.secret_free)


def build_plan(
    events: list[MissEvent],
    existing: set[str],
    failed_jobs: list[str],
    allowed_providers: frozenset[str] | None = None,
) -> DispatchPlan:
    """Classify miss events and build the dispatch plan.

    A miss is dispatchable when its hash is absent from the branch AND its
    job lane maps to a provider in the allowed (secret-free) set. Events
    from lanes outside the allowed set are dropped (they stay on the
    maintainer path); their jobs are still reported.
    """
    if allowed_providers is None:
        allowed_providers = secret_free_providers()
    missing: list[MissEvent] = []
    present: list[MissEvent] = []
    maintainer_path: list[MissEvent] = []
    lanes: set[str] = set()
    for event in events:
        if event.recording_id in existing:
            present.append(event)
            continue
        lane = lane_from_job_name(event.job_name)
        if lane is None or lane[0] not in allowed_providers:
            # Key-bearing (or unparseable) lane: stays on the maintainer
            # dispatch path; reported, not dispatched.
            maintainer_path.append(event)
            continue
        missing.append(event)
        lanes.add(lane[0])

    named = {n for e in missing if (n := test_function_name(e.test_context or ""))}
    unnamable = [e for e in missing if not test_function_name(e.test_context or "")]
    # Fail closed: a miss event without a parseable test id (e.g. a background
    # worker whose test context was reset) would leave the pattern incomplete,
    # and the record run would commit recordings that do not repair the red
    # lane (stalling the loop). Report it for manual dispatch instead.
    if unnamable:
        names = set()
    names = sorted(named)
    matched_jobs = {e.job_name for e in events}
    notes = []
    if unnamable:
        notes.append(
            f"No dispatch: {len(unnamable)} missing event(s) lacked a parseable test id "
            "(test_context missing in the log line), so the pattern would be incomplete. "
            "Dispatch the record workflow manually for these lanes."
        )
    plan = DispatchPlan(
        should_dispatch=bool(missing) and not unnamable,
        providers=sorted(lanes),
        pattern=" or ".join(names) if names else "",
        missing=missing,
        present=present,
        maintainer_path=maintainer_path,
        unmatched_failed_jobs=[j for j in failed_jobs if j not in matched_jobs],
        failed_jobs=failed_jobs,
        notes=notes,
    )
    return plan


# --- GitHub API plumbing (used by main; kept out of the pure functions) ---


def _fetch(url: str, token: str) -> str:
    import httpx2  # imported lazily so the pure functions stay importable in bare unit tests

    response = httpx2.get(
        url, headers={"Authorization": f"Bearer {token}", "Accept": "application/json"}, follow_redirects=True
    )
    response.raise_for_status()
    return response.text


def fetch_failed_jobs(repo: str, run_id: str, token: str) -> list[tuple[str, str]]:
    """Return (job_name, logs_download_url) for every failed job of a run."""
    url = f"https://api.github.com/repos/{repo}/actions/runs/{run_id}/jobs?per_page=100"
    data = json.loads(_fetch(url, token))
    return [(job["name"], job["logs_url"]) for job in data.get("jobs", []) if job.get("conclusion") == "failure"]


def main() -> int:
    repo = os.environ["REPO"]
    run_id = os.environ["RUN_ID"]
    token = os.environ["GITHUB_TOKEN"]
    pr_number = os.environ.get("PR_NUMBER", "")
    pr_head_ref = os.environ.get("PR_HEAD_REF", "")
    pr_head_repo = os.environ.get("PR_HEAD_REPO", "")
    head_root = Path(os.environ["REPO_ROOT"])

    failed_jobs = fetch_failed_jobs(repo, run_id, token)
    events: list[MissEvent] = []
    for job_name, logs_url in failed_jobs:
        events.extend(parse_miss_events(_fetch(logs_url, token), job_name=job_name))

    existing = existing_recording_hashes(head_root)
    plan = build_plan(events, existing, failed_jobs=[name for name, _ in failed_jobs])

    report = {
        "repo": repo,
        "run_id": run_id,
        "pr_number": pr_number,
        "pr_head_ref": pr_head_ref,
        "pr_head_repo": pr_head_repo,
        "failed_jobs": [name for name, _ in failed_jobs],
    }
    output = plan.to_json()
    print(json.dumps({"plan": json.loads(output), **{k: v for k, v in report.items() if v}}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
