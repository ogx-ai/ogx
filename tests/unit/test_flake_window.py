# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Tests for the merge-group integration gate's flake-window loop.

Regression (2026-12-27): the original loop polled the run's own status.
The gate job lives inside that run, so while the gate runs the run is
in_progress — the "a rerun is in flight" branch was permanently true, the
idle deadline was unreachable, and a flake wedged the merge-queue entry
until the 360-minute backstop (while also blocking `gh run rerun` with
"already running"). The fix polls the matrix jobs instead: a rerun
replaces only the re-run legs, so a higher .run_attempt appearing among
the lanes signals a new rerun.

The tests extract the gate job's run script from the workflow and run it
under bash with a stubbed gh that replays canned jobs JSON through the
script's own --jq program, so the exact production code path is exercised.
"""

import json
import re
import subprocess
import time
from pathlib import Path


def _gate_run_block() -> str:
    """Extract the gate job's run body (dedented) from the workflow file."""
    path = Path(__file__).resolve().parents[2] / ".github/workflows/integration-tests.yml"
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
        # The gate job itself is in flight the whole time — the script must
        # exclude it by name or every scenario would hang on "in flight".
        {"name": "Integration Tests (gate)", "run_attempt": 1, "status": "in_progress"},
    ]
    jobs.extend(lanes)
    (tmp / name).write_text(json.dumps({"jobs": jobs}))


def _run_gate(tmp, state_script: str, window: int = 2, poll: int = 1) -> subprocess.CompletedProcess:
    block = _gate_run_block()
    gh_stub = (
        "gh() {\n"
        '  local prog=""\n'
        '  while [ $# -gt 0 ]; do case "$1" in --jq) prog="$2"; shift 2 ;; *) shift ;; esac; done\n'
        f'  local n; n=$(( $(cat "{tmp}/count" 2>/dev/null || echo 0) + 1 )); echo "$n" > "{tmp}/count"\n'
        "  local f\n"
        f'  case "$n" in\n{state_script}\n  esac\n'
        # -r: gh api --jq renders strings raw (real newlines, no JSON
        # quoting); plain jq would hand the loop escaped text.
        f'  jq -r "$prog" "{tmp}/$f"\n'
        "}\n"
    )
    script = (
        gh_stub + "GEN_RESULT=success\n"
        "MATRIX_RESULT=failure\n"
        "GITHUB_REPOSITORY=ogx-ai/ogx\n"
        "GITHUB_RUN_ID=42\n"
        f"FLAKE_WINDOW_SECONDS={window}\n"
        f"FLAKE_POLL_SECONDS={poll}\n" + block
    )
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, timeout=60)


class TestFlakeWindow:
    def test_no_rerun_fails_after_window(self, tmp_path):
        # The red state never changes: after FLAKE_WINDOW_SECONDS idle the
        # gate must fail (exit 1), not hang.
        _write_fixture(
            tmp_path,
            "red.json",
            [
                {"name": "Integration Tests (a)", "run_attempt": 1, "status": "completed", "conclusion": "success"},
                {"name": "Integration Tests (b)", "run_attempt": 1, "status": "completed", "conclusion": "failure"},
            ],
        )
        start = time.monotonic()
        result = _run_gate(tmp_path, "*) f=red.json ;;", window=2, poll=1)
        elapsed = time.monotonic() - start
        assert result.returncode == 1, result.stdout + result.stderr
        assert "no rerun within" in result.stdout
        # It waited for the window, but not an unbounded time.
        assert 2 <= elapsed < 15

    def test_rerun_within_window_goes_green(self, tmp_path):
        # Red -> a rerun appears (attempt 2, in flight) -> the rerun goes
        # green -> gate green.
        lanes_red = [
            {"name": "Integration Tests (a)", "run_attempt": 1, "status": "completed", "conclusion": "success"},
            {"name": "Integration Tests (b)", "run_attempt": 1, "status": "completed", "conclusion": "failure"},
        ]
        _write_fixture(tmp_path, "red.json", lanes_red)
        _write_fixture(
            tmp_path,
            "inflight.json",
            [
                {"name": "Integration Tests (a)", "run_attempt": 1, "status": "completed", "conclusion": "success"},
                {"name": "Integration Tests (b)", "run_attempt": 2, "status": "in_progress"},
            ],
        )
        _write_fixture(
            tmp_path,
            "green.json",
            [
                {"name": "Integration Tests (a)", "run_attempt": 1, "status": "completed", "conclusion": "success"},
                {"name": "Integration Tests (b)", "run_attempt": 2, "status": "completed", "conclusion": "success"},
            ],
        )
        result = _run_gate(tmp_path, "1|2) f=red.json ;; 3|4) f=inflight.json ;; *) f=green.json ;;")
        assert result.returncode == 0, result.stdout + result.stderr
        assert "gate green" in result.stdout

    def test_red_rerun_grants_fresh_window_then_green(self, tmp_path):
        # A rerun that stays red grants a fresh window; the next rerun is
        # green -> gate green.
        def lanes(attempt_b: int, status_b: str, conclusion_b):
            return [
                {"name": "Integration Tests (a)", "run_attempt": 1, "status": "completed", "conclusion": "success"},
                {
                    "name": "Integration Tests (b)",
                    "run_attempt": attempt_b,
                    "status": status_b,
                    "conclusion": conclusion_b,
                },
            ]

        _write_fixture(tmp_path, "red1.json", lanes(1, "completed", "failure"))
        _write_fixture(tmp_path, "inflight2.json", lanes(2, "in_progress", None))
        _write_fixture(tmp_path, "red2.json", lanes(2, "completed", "failure"))
        _write_fixture(tmp_path, "inflight3.json", lanes(3, "in_progress", None))
        _write_fixture(tmp_path, "green3.json", lanes(3, "completed", "success"))
        result = _run_gate(
            tmp_path,
            "1|2) f=red1.json ;; 3) f=inflight2.json ;; 4) f=red2.json ;; 5) f=inflight3.json ;; *) f=green3.json ;;",
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "gate green" in result.stdout
        # Both rerun completions were observed (fresh window granted for attempt 2).
        assert "granting a fresh" in result.stdout
