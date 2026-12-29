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
   Only a miss message triggers recording: a lane that failed without one
   is a bug or flake and is reported, not dispatched.
2. Which exact lanes and tests need recording? The miss events are grouped
   into a per-lane matrix — one entry per (setup, suite) pair, each with a
   pattern narrowed to the tests that missed in that lane — so the record
   workflow reruns only what actually missed, instead of one global
   pattern over-selecting across lanes.

Classification:
- miss event whose hash is ABSENT from the branch -> missing -> dispatch
- miss event whose hash is PRESENT on the branch  -> context-race flake
  (the #7069 race: a background worker's lookup context can resolve
  differently on the re-run) -> no dispatch; the test just needs a re-run
- failed job with no miss events -> real bug/flake -> no dispatch

Only the secret-free provider set (derived from the Setup.secret_free
flags in tests/integration/suites.py) may be dispatched; key-bearing
providers stay on the maintainer-dispatch path.

A lane's pattern is bounded (MAX_PATTERN_TESTS / MAX_PATTERN_CHARS) so the
pytest -k expression can never grow into an oversized command line; a lane
whose misses exceed the cap — or whose miss events lack a parseable test id
(e.g. a background worker with test_context=None) — falls back to a whole
-suite record run, which still repairs every missing recording in the lane.
The total lanes payload is also bounded (MAX_LANES_JSON_CHARS, under GitHub's
65,535-character workflow_dispatch input cap); oversized plans shrink by
emptying the largest patterns.

The script prints a JSON plan to stdout and exits 0. A "no dispatch"
outcome is not an error.
"""

import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import quote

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

# Raw job-log lines (the logs API format) carry a "<ISO timestamp> " prefix on
# every physical line, plus a UTF-8 BOM on the first one. Strip both (and
# ANSI) before any parsing: the pytest structures below never survive a
# prefixed line, and the structured-log RECORD_START_RE below needs the
# bare console format.
LOG_PREFIX_RE = re.compile(r"^\ufeff?\d{4}-\d{2}-\d{2}T[\d:.]+Z ?")

MISS_MESSAGE = "Recording not found"

# Bounds on a lane's pytest -k pattern. The pattern is built from
# test_<word> names joined with " or "; the caps keep the expression small
# enough for the dispatch API input and fast enough for pytest to evaluate.
# A lane exceeding either cap records its whole suite instead (pattern ""),
# which record-if-missing keeps correct — it only records what is missing.
MAX_PATTERN_TESTS = 100
MAX_PATTERN_CHARS = 6000

# GitHub caps the total workflow_dispatch inputs payload at 65,535 characters;
# keep the serialized lanes list comfortably under it. If the total exceeds
# the cap, the largest patterns are emptied (whole-suite fallback) until it
# fits — bounded by the number of lanes, each shrinking at most once.
MAX_LANES_JSON_CHARS = 60_000


def strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences from a log line."""
    return ANSI_RE.sub("", text)


def _clean_line(raw: str) -> str:
    """Strip the job-log timestamp prefix, BOM, and ANSI escapes from one line."""
    return strip_ansi(LOG_PREFIX_RE.sub("", raw))


def _split_logical_lines(log_text: str) -> list[str]:
    """Split raw log text into logical lines, joining Rich's line wrapping.

    ogx.log's console renderer wraps long records; the continuation lines
    carry no level/timestamp prefix, so any non-blank line that does not
    match RECORD_START_RE belongs to the previous record.
    """
    records: list[str] = []
    current = ""
    for raw in log_text.splitlines():
        line = _clean_line(raw)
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


# --- Pytest failure-output formats (what job logs actually carry) ---
#
# Live-tested 2026-12-26 (run 51954075001): the server's structured log
# lines (recording_id=..., test_context=...) never reach the job log — the
# server's stdout is not captured there. The only miss trace in a job log
# is pytest's failure output: the error message round-trips through the
# HTTP error response, so it appears as the test's 500 body inside the
# FAILURES traceback and again under "short test summary info". A miss is
# therefore attributed to its test positionally:
# - in the FAILURES region, by the section header (_ test_name[params] _)
#   plus the traceback frame naming the test's own file;
# - in the summary region, by the preceding "FAILED <nodeid> - ..." line.
# The structured parser below is kept for the day the server logs do reach
# the job log; both paths merge and dedupe by (hash, context, job).

SECTION_HEADER_RE = re.compile(r"^_+ (?P<test>.+) _+$")
FAILURES_BANNER_RE = re.compile(r"^=+ FAILURES =+$")
SUMMARY_BANNER_RE = re.compile(r"^=+ short test summary info =+$")
TRACE_FILE_RE = re.compile(r"^(?P<file>tests/\S+\.py):\d+: in (?P<func>test_\w+)")
PYTEST_MISS_RE = re.compile(r"Recording not found for request hash: ([0-9a-fA-F]{64})")
MISS_REQUEST_RE = re.compile(r"Request: (?P<method>[A-Z]+) (?P<url>http[^\s\\]+)")


def _parse_pytest_misses(lines: list[str], job_name: str) -> list[MissEvent]:
    """Extract miss events from pytest failure output (see comment above)."""
    events: list[MissEvent] = []
    section: str | None = None  # FAILURES-section test name ("test_x[params]")
    section_file: str | None = None  # the section's test file, from its traceback
    in_summary = False
    current_failed: str | None = None  # most recent "FAILED <nodeid>" line
    for line in lines:
        if FAILURES_BANNER_RE.match(line):
            section = section_file = current_failed = None
            in_summary = False
            continue
        if SUMMARY_BANNER_RE.match(line):
            in_summary = True
            section = section_file = None
            continue
        header = SECTION_HEADER_RE.match(line)
        if header:
            section = header.group("test")
            section_file = None
            current_failed = None
            continue
        if line.startswith("FAILED "):
            # "FAILED <nodeid> - <exception summary>"; nodeids never contain
            # " - " (parameters in this repo have no spaces).
            current_failed = line[len("FAILED ") :].split(" - ")[0]
            continue
        trace = TRACE_FILE_RE.match(line)
        if trace:
            # Attribute the file only when the frame is the section's own
            # test function (helper frames from other test files must not
            # shadow it).
            if section is not None and section_file is None:
                func = re.search(r"test_\w+", section)
                if func and trace.group("func") == func.group(0):
                    section_file = trace.group("file")
            continue
        miss = PYTEST_MISS_RE.search(line)
        if miss:
            if in_summary and current_failed:
                context = current_failed
            elif section:
                # Section headers use dots for the class ("Class.test_x");
                # pytest nodeids use "::" separators — normalize so the
                # context is a pasteable nodeid (and test_function_name's
                # "::test_" anchor matches).
                section_nodeid = re.sub(r"\.test_", "::test_", section)
                context = f"{section_file}::{section_nodeid}" if section_file else f"::{section_nodeid}"
            else:
                context = None
            request = MISS_REQUEST_RE.search(line)
            events.append(
                MissEvent(
                    recording_id=miss.group(1),
                    test_context=context,
                    method=request.group("method") if request else None,
                    endpoint=request.group("url") if request else None,
                    job_name=job_name,
                )
            )
    return events


def parse_miss_events(log_text: str, job_name: str = "") -> list[MissEvent]:
    """Extract all 'Recording not found' events from one job log.

    Two formats are parsed and merged (see the formats comment above):
    the structured console line (added with RecordingNotFoundError) carries
    the request hash, method, endpoint, and test context directly; the
    pytest failure output carries the hash in the test's error body and
    needs positional attribution. `model` and `url` in the structured line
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
    events.extend(_parse_pytest_misses([_clean_line(raw) for raw in log_text.splitlines()], job_name))

    # The same miss surfaces twice in pytest output (FAILURES traceback and
    # short-summary dump); collapse exact duplicates.
    seen: set[tuple[str, str | None, str]] = set()
    unique: list[MissEvent] = []
    for event in events:
        key = (event.recording_id, event.test_context, event.job_name)
        if key not in seen:
            seen.add(key)
            unique.append(event)
    return unique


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


def _recording_stems_to_hashes(stems: list[str]) -> set[str]:
    """Convert recordings filenames (without extension) to request hashes.

    Mirrors the on-disk layout: <hash>.json plus the model-list variant
    models-<hash>-<digest>.json.
    """
    hashes: set[str] = set()
    for stem in stems:
        if stem.startswith("models-"):
            # models-<hash>-<digest>
            middle = stem[len("models-") :]
            if "-" in middle:
                hashes.add(middle.rsplit("-", 1)[0])
        else:
            hashes.add(stem)
    return hashes


@dataclass(frozen=True)
class DispatchLane:
    """One record-workflow lane: a (setup, suite) pair with its test filter.

    pattern "" means "record the whole suite" (used when the miss set is too
    large to narrow, or when a miss event lacked a parseable test id — a
    partial pattern could commit recordings that leave the lane red).
    """

    setup: str
    suite: str
    pattern: str


@dataclass
class DispatchPlan:
    """The triage result: what (if anything) to dispatch."""

    should_dispatch: bool
    lanes: list[DispatchLane] = field(default_factory=list)
    missing: list[MissEvent] = field(default_factory=list)
    present: list[MissEvent] = field(default_factory=list)  # context-race flakes
    maintainer_path: list[MissEvent] = field(default_factory=list)  # key-bearing lanes
    manual_lanes: list[tuple[str, str]] = field(default_factory=list)  # failed key-bearing lanes (for the PR comment)
    unmatched_failed_jobs: list[str] = field(default_factory=list)
    failed_jobs: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def providers(self) -> list[str]:
        """The distinct setups across the lanes (reporting + manual fallback)."""
        return sorted({lane.setup for lane in self.lanes})

    def to_json(self) -> str:
        return json.dumps(
            {
                "should_dispatch": self.should_dispatch,
                "failed_jobs": self.failed_jobs,
                "dispatch": {
                    "lanes": [
                        {"setup": lane.setup, "suite": lane.suite, "pattern": lane.pattern} for lane in self.lanes
                    ],
                    "providers": ",".join(self.providers),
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
                "manual": {
                    "lanes": [{"setup": s, "suite": t} for s, t in self.manual_lanes],
                    "providers": ",".join(sorted({s for s, _ in self.manual_lanes})),
                },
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
    """Classify miss events and build the per-lane dispatch plan.

    A miss is dispatchable when its hash is absent from the branch AND its
    job lane maps to a provider in the allowed (secret-free) set. Events
    from lanes outside the allowed set are dropped (they stay on the
    maintainer path); their jobs are still reported.

    The dispatchable misses are grouped into one DispatchLane per
    (setup, suite) pair, each narrowed to the tests that missed in that
    lane. Two situations fall back to a whole-suite lane (pattern ""):
    - the lane's misses exceed the pattern caps (an oversized -k expression
      is a command-line hazard), or
    - any of the lane's misses lacks a parseable test id — a partial pattern
      would commit recordings that leave the lane red (stalling the loop),
      while a whole-suite run repairs every missing recording in it.
    """
    if allowed_providers is None:
        allowed_providers = secret_free_providers()
    missing: list[MissEvent] = []
    present: list[MissEvent] = []
    maintainer_path: list[MissEvent] = []
    lane_tests: dict[tuple[str, str], set[str]] = {}
    lane_unnamable: dict[tuple[str, str], int] = {}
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
        name = test_function_name(event.test_context or "")
        if name:
            lane_tests.setdefault(lane, set()).add(name)
        else:
            lane_unnamable[lane] = lane_unnamable.get(lane, 0) + 1

    lanes: list[DispatchLane] = []
    notes: list[str] = []
    for lane in sorted(lane_tests.keys() | lane_unnamable.keys()):
        names = sorted(lane_tests.get(lane, set()))
        unnamable = lane_unnamable.get(lane, 0)
        pattern = ""
        if names and unnamable == 0:
            candidate = " or ".join(names)
            if len(names) <= MAX_PATTERN_TESTS and len(candidate) <= MAX_PATTERN_CHARS:
                pattern = candidate
            else:
                notes.append(
                    f"{lane[0]}/{lane[1]}: {len(names)} missing tests exceed the pattern cap "
                    f"({MAX_PATTERN_TESTS} tests / {MAX_PATTERN_CHARS} chars); "
                    "recording the whole suite for this lane instead."
                )
        elif unnamable:
            notes.append(
                f"{lane[0]}/{lane[1]}: {unnamable} missing event(s) lacked a parseable test id "
                "(test_context missing in the log line); recording the whole suite for this lane "
                "so those recordings are repaired too."
            )
        lanes.append(DispatchLane(setup=lane[0], suite=lane[1], pattern=pattern))

    # Failed lanes on key-bearing setups: never auto-dispatched (the secret-free
    # allowlist), so they are reported for the PR comment's manual-dispatch note.
    # This includes lanes whose failure is not a parseable recording miss (e.g. a
    # 404 for a model the lane's stack does not serve) — the operator still sees
    # them as "failed, and not covered by this run" instead of a silent red.
    manual_lanes: list[tuple[str, str]] = []
    for job_name in failed_jobs:
        lane = lane_from_job_name(job_name)
        if lane is None or lane[0] in allowed_providers:
            continue
        if lane not in manual_lanes:
            manual_lanes.append(lane)
    manual_lanes.sort()

    matched_jobs = {e.job_name for e in events}

    # Keep the serialized lanes under the workflow_dispatch input cap.
    def serialized(lane_list: list[DispatchLane]) -> str:
        return json.dumps([{"setup": ln.setup, "suite": ln.suite, "pattern": ln.pattern} for ln in lane_list])

    while len(serialized(lanes)) > MAX_LANES_JSON_CHARS:
        shrinkable = [ln for ln in lanes if ln.pattern]
        if not shrinkable:
            break
        victim = max(shrinkable, key=lambda ln: len(ln.pattern))
        lanes = [DispatchLane(ln.setup, ln.suite, "" if ln is victim else ln.pattern) for ln in lanes]
        notes.append(
            f"{victim.setup}/{victim.suite}: the lanes payload exceeded the dispatch input cap; "
            "recording the whole suite for this lane instead."
        )

    plan = DispatchPlan(
        should_dispatch=bool(missing),
        lanes=lanes,
        missing=missing,
        present=present,
        maintainer_path=maintainer_path,
        manual_lanes=manual_lanes,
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
    """Return (job_name, job_id) for every failed job of a run.

    The jobs API carries no logs_url field; each job's log is downloaded
    separately via fetch_job_logs().
    """
    url = f"https://api.github.com/repos/{repo}/actions/runs/{run_id}/jobs?per_page=100"
    data = json.loads(_fetch(url, token))
    return [(job["name"], str(job["id"])) for job in data.get("jobs", []) if job.get("conclusion") == "failure"]


def fetch_job_logs(repo: str, job_id: str, token: str) -> str:
    """Download one job's log text.

    The logs endpoint answers 302 with a signed blob URL; follow it
    manually and never send the bearer token to the redirect target.
    """
    import httpx2  # imported lazily so the pure functions stay importable in bare unit tests

    url = f"https://api.github.com/repos/{repo}/actions/jobs/{job_id}/logs"
    response = httpx2.get(url, headers={"Authorization": f"Bearer {token}"}, follow_redirects=False)
    if response.is_redirect:
        response = httpx2.get(response.headers["location"])
    response.raise_for_status()
    return response.text


def _find_entry(entries: list[dict], name: str) -> dict | None:
    for entry in entries:
        if entry.get("path") == name:
            return entry
    return None


def recordings_tree_shas(repo: str, head_sha: str, token: str) -> list[str]:
    """Tree shas of every recordings/ directory under tests/integration/.

    The PR head is read through the git trees API instead of a checkout:
    GitHub mirrors fork commits into the base repo's object store, so the
    walk works from the base repo with contents:read and no fork data ever
    reaches the runner. The layout is flat (tests/integration/<suite>/
    recordings, plus the top-level tests/integration/recordings); each
    suite directory costs one cheap probe call.
    """
    base = f"https://api.github.com/repos/{repo}/git/trees"
    root = _find_entry(json.loads(_fetch(f"{base}/{head_sha}", token)).get("tree", []), "tests")
    if root is None or root.get("type") != "tree":
        raise RuntimeError(f"Failed to find tests/ in the PR head tree {head_sha}")
    integration = _find_entry(json.loads(_fetch(f"{base}/{root['sha']}", token)).get("tree", []), "integration")
    if integration is None or integration.get("type") != "tree":
        raise RuntimeError("Failed to find tests/integration/ in the PR head tree")
    entries = json.loads(_fetch(f"{base}/{integration['sha']}", token)).get("tree", [])
    shas: list[str] = []
    top = _find_entry(entries, "recordings")
    if top is not None and top.get("type") == "tree":
        shas.append(top["sha"])
    for entry in entries:
        if entry.get("type") != "tree" or entry.get("path") == "recordings":
            continue
        sub = _find_entry(json.loads(_fetch(f"{base}/{entry['sha']}", token)).get("tree", []), "recordings")
        if sub is not None and sub.get("type") == "tree":
            shas.append(sub["sha"])
    return shas


def existing_recording_hashes(repo: str, head_sha: str, token: str) -> set[str]:
    """Collect every request hash that has a recording file on the branch.

    Reads the branch through the git trees API (no checkout); see
    recordings_tree_shas(). Mirrors the on-disk layout:
    tests/integration/**/recordings/<hash>.json, plus the model-list variant
    models-<hash>-<digest>.json.
    """
    base = f"https://api.github.com/repos/{repo}/git/trees"
    stems: list[str] = []
    for tree_sha in recordings_tree_shas(repo, head_sha, token):
        for entry in json.loads(_fetch(f"{base}/{tree_sha}", token)).get("tree", []):
            if entry.get("type") == "blob" and entry["path"].endswith(".json"):
                stems.append(Path(entry["path"]).stem)
    return _recording_stems_to_hashes(stems)


def open_pr_for_head(repo: str, head_owner: str, head_branch: str, head_sha: str, token: str) -> dict:
    """Find the open PR whose head is the triggering run's branch.

    The workflow_run event payload carries no pull_request object, so the PR
    is derived from the head owner + branch (both in the payload). The pulls
    API head filter is <owner-login>:<branch>; the fork owner's login is used
    for fork PRs and the base owner's for same-repo PRs (both forms verified
    against live PRs).
    """
    head = quote(f"{head_owner}:{head_branch}", safe="")
    url = f"https://api.github.com/repos/{repo}/pulls?state=open&head={head}&per_page=5"
    prs = json.loads(_fetch(url, token))
    for pr in prs:
        if pr.get("head", {}).get("sha") == head_sha:
            return pr
    if len(prs) == 1:
        # The branch's head may have moved past the replay run's head sha
        # (a push between replay start and triage); the branch has one open
        # PR, so take it.
        return prs[0]
    raise RuntimeError(f"Failed to find a single open PR for head {head_owner}:{head_branch} at {head_sha}")


def main() -> int:
    repo = os.environ["REPO"]
    run_id = os.environ["RUN_ID"]
    token = os.environ["GITHUB_TOKEN"]
    pr_head_ref = os.environ["PR_HEAD_REF"]
    pr_head_repo = os.environ.get("PR_HEAD_REPO", "")
    pr_head_owner = os.environ["PR_HEAD_OWNER"]
    pr_head_sha = os.environ["PR_HEAD_SHA"]

    pr = open_pr_for_head(repo, pr_head_owner, pr_head_ref, pr_head_sha, token)
    pr_number = str(pr["number"])

    failed_jobs = fetch_failed_jobs(repo, run_id, token)
    events: list[MissEvent] = []
    for job_name, job_id in failed_jobs:
        events.extend(parse_miss_events(fetch_job_logs(repo, job_id, token), job_name=job_name))

    existing = existing_recording_hashes(repo, pr_head_sha, token)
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
