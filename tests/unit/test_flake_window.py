# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Tests for the merge-group integration gate's flake-window loop.

The gate lives in a separate workflow_run-triggered workflow
(integration-gate-watch.yml), not in the matrix run: GitHub only permits
reruns of completed runs, so an in-run gate kept the matrix run
in_progress for the whole window and `gh run rerun --failed` was refused
("This workflow is already running") — the rescue path was impossible.
The separate watch run stays pending while the (completed) matrix run's
failed legs can be rerun in place.

The tests extract the gate job's run script from the workflow and run it
under bash with a stubbed gh that replays canned jobs JSON through the
script's own --jq program, so the exact production code path is
exercised.
"""

import json
import re
import subprocess
from pathlib import Path


def _gate_run_block() -> str:
    """Extract the gate job's run body (dedented) from the workflow file."""
    path = Path(__file__).resolve().parents[2] / ".github/workflows/integration-gate-watch.yml"
    text = path.read_text()
    idx = text.index("name: Integration Tests (gate)")
    start = text.index("run: |", idx) + len("run: |")
    body = text[start:]
    # The body ends at the next 2-space-indented job key (or EOF).
    m = re.search(r"\n  [a-z-]+:", body)
    if m:
        body = body[: m.start()]
    # Workflow run bodies are indented 10 spaces.
    lines = [ln[10:] if ln.startswith(" " * 10) else ln for ln in body.strip("\n").splitlines()]
    return "\n".join(lines)


def _write_fixture(tmp, name: str, lanes: list[dict]) -> None:
    jobs = [
        {"name": "generate-matrix", "run_attempt": 1, "status": "completed", "conclusion": "success"},
        # The matrix run's jobs also carry non-lane jobs (the PR gate is
        # skipped on merge groups) — the script must exclude them by name
        # or every scenario would misread the state.
        {"name": "Integration Tests (PR gate)", "run_attempt": 1, "status": "completed", "conclusion": "skipped"},
    ]
    jobs.extend(lanes)
    (tmp / name).write_text(json.dumps({"jobs": jobs}))


def _run_gate(
    tmp, state_script: str, window: int = 2, poll: int = 1, conclusion: str = "failure"
) -> subprocess.CompletedProcess:
    block = _gate_run_block()
    gh_stub = (
        "gh() {\n"
        '  local prog=""\n'
        '  while [ $# -gt 0 ]; do case "$1" in --jq) prog="$2"; shift 2 ;; *) shift ;; esac; done\n'
        f'  local n; n=$(( $(cat "{tmp}/count" 2>/dev/null || echo 0) + 1 )); echo "$n" > "{tmp}/count"\n'
        "  local f\n"
        f'  case "$n" in\n{state_script}\n  esac\n'
        f'  jq -r "$prog" "{tmp}/$f"\n'
        "}\n"
    )
    # Fake the clock: the gate's deadline is wall-clock based while the
    # stubbed gh advances per API call, so a real sleep 1 + jq startup on a
    # loaded runner can drift the polls past the deadline (observed: a CI
    # runner failed test_red_rerun_grants_fresh_window_then_green while the
    # same test passed locally). Each sleep advances the clock exactly one
    # fake second, making every scenario deterministic. The 60s subprocess
    # timeout still guards against a non-terminating loop (if sleep were
    # removed, the fake clock would never advance and the loop would spin
    # until the timeout).
    clock_stub = (
        f'sleep() {{ local t; t=$(( $(cat "{tmp}/tick" 2>/dev/null || echo 0) + 1 )); echo "$t" > "{tmp}/tick"; }}\n'
        f'date() {{ local t; t=$(cat "{tmp}/tick" 2>/dev/null || echo 0); echo $((100 + t)); }}\n'
    )
    # -r in the stub mirrors gh api --jq's raw string rendering.
    script = (
        gh_stub + clock_stub + "GEN_RESULT=success\n" + "MATRIX_RESULT=failure\n"
        "GITHUB_REPOSITORY=ogx-ai/ogx\n"
        "TARGET_RUN_ID=42\n"
        f"TRIGGER_CONCLUSION={conclusion}\n"
        f"FLAKE_WINDOW_SECONDS={window}\n"
        f"FLAKE_POLL_SECONDS={poll}\n" + block
    )
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60)


def _lanes(attempt_b: int, status_b: str, conclusion_b) -> list[dict]:
    return [
        {"name": "Integration Tests (a)", "run_attempt": 1, "status": "completed", "conclusion": "success"},
        {"name": "Integration Tests (b)", "run_attempt": attempt_b, "status": status_b, "conclusion": conclusion_b},
    ]


class TestFlakeWindow:
    def test_success_is_green_immediately(self, tmp_path):
        # A green matrix run verdicts from the payload: no API calls at all.
        result = _run_gate(tmp_path, "*) f=missing.json ;;", conclusion="success")
        assert result.returncode == 0, result.stdout + result.stderr
        assert "gate green" in result.stdout
        assert not (tmp_path / "count").exists(), "success path must not call the API"

    def test_cancelled_matrix_is_neutral_green(self, tmp_path):
        # A cancelled matrix run is already dead; the gate must not enter
        # the window (and must not call the API).
        result = _run_gate(tmp_path, "*) f=missing.json ;;", conclusion="cancelled")
        assert result.returncode == 0, result.stdout + result.stderr
        assert not (tmp_path / "count").exists(), "cancelled path must not call the API"

    def test_no_rerun_fails_after_window(self, tmp_path):
        # The red state never changes: after FLAKE_WINDOW_SECONDS idle the
        # gate must fail (exit 1), not hang. Time is faked (see _run_gate),
        # so the window elapses in fake seconds; a non-terminating loop
        # would instead hit the subprocess timeout.
        _write_fixture(tmp_path, "red.json", _lanes(1, "completed", "failure"))
        result = _run_gate(tmp_path, "*) f=red.json ;;", window=2, poll=1)
        assert result.returncode == 1, result.stdout + result.stderr
        assert "no rerun within" in result.stdout

    def test_rerun_within_window_goes_green(self, tmp_path):
        # Red -> a rerun appears (attempt 2, in flight) -> the rerun goes
        # green -> gate green.
        _write_fixture(tmp_path, "red.json", _lanes(1, "completed", "failure"))
        _write_fixture(tmp_path, "inflight.json", _lanes(2, "in_progress", None))
        _write_fixture(tmp_path, "green.json", _lanes(2, "completed", "success"))
        result = _run_gate(tmp_path, "1|2) f=red.json ;; 3|4) f=inflight.json ;; *) f=green.json ;;")
        assert result.returncode == 0, result.stdout + result.stderr
        assert "gate green" in result.stdout

    def test_failed_run_with_no_lanes_fails_after_window(self, tmp_path):
        # A failed run with zero matrix lanes (e.g. generate-matrix itself
        # failed, so no lanes were ever created) has no green evidence:
        # the gate must go through the window and fail, not report "all
        # lanes green" on an empty matrix. The in-run gate this watch
        # replaces failed hard on this case via its GEN_RESULT guard.
        # _write_fixture always includes the non-lane jobs (generate-
        # matrix, PR gate); with no lanes the parser sees nothing.
        _write_fixture(tmp_path, "nolanes.json", [])
        result = _run_gate(tmp_path, "*) f=nolanes.json ;;", window=2, poll=1)
        assert result.returncode == 1, result.stdout + result.stderr
        assert "no rerun within" in result.stdout
        assert "gate green" not in result.stdout

    def test_red_rerun_grants_fresh_window_then_green(self, tmp_path):
        # A rerun that stays red grants a fresh window; the next rerun is
        # green -> gate green.
        _write_fixture(tmp_path, "red1.json", _lanes(1, "completed", "failure"))
        _write_fixture(tmp_path, "inflight2.json", _lanes(2, "in_progress", None))
        _write_fixture(tmp_path, "red2.json", _lanes(2, "completed", "failure"))
        _write_fixture(tmp_path, "inflight3.json", _lanes(3, "in_progress", None))
        _write_fixture(tmp_path, "green3.json", _lanes(3, "completed", "success"))
        result = _run_gate(
            tmp_path,
            "1|2) f=red1.json ;; 3) f=inflight2.json ;; 4) f=red2.json ;; 5) f=inflight3.json ;; *) f=green3.json ;;",
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "gate green" in result.stdout
        # Both rerun completions were observed (fresh window granted for attempt 2).
        assert "granting a fresh" in result.stdout
