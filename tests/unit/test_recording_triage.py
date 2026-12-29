# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Tests for scripts/recording_triage.py (the on-demand record-if-missing triage)."""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

# test_function_name is imported under an alias: a bare module-level name
# starting with "test" would be collected by pytest as a test function.
from recording_triage import (  # noqa: E402
    MAX_PATTERN_CHARS,
    MAX_PATTERN_TESTS,
    DispatchLane,
    MissEvent,
    _recording_stems_to_hashes,
    build_plan,
    existing_recording_hashes,
    lane_from_job_name,
    open_pr_for_head,
    parse_miss_events,
)
from recording_triage import (
    test_function_name as extract_test_function_name,
)

# The exact Rich console format ogx.log renders in CI (captured from the real
# helper; note the line wrapping and the redacted model/url fields).
WRAPPED_LOG = """
INFO    2026-12-07T16:44:30.100000Z  ogx.log:100 Server started   category=server
ERROR    2026-12-07T16:44:37.009778Z  ogx.testing.api_recorder:792 Recording not found   category=testing
         endpoint=/v1/chat/completions method=POST model=<REDACTED> recording_id=deadbeefcafe0000deadbeefcafe0000deadbeefcafe0000deadbeefcafe0000
         test_context=tests/integration/inference/test_openai_completion.py::test_chat url=<REDACTED>
INFO    2026-12-07T16:44:38.000000Z  uvicorn.error:123 shutdown complete   category=server
"""

ANSI_LOG = (
    "\x1b[31mERROR\x1b[0m    2026-12-07T16:44:37.009778Z  ogx.testing.api_recorder:792 "
    "Recording not found   category=testing endpoint=/v1/chat/completions method=POST "
    "model=<REDACTED> recording_id=deadbeefcafe0000deadbeefcafe0000deadbeefcafe0000deadbeefcafe0000 "
    "test_context=tests/integration/inference/test_openai_completion.py::test_chat url=<REDACTED>"
)

# A miss phrase appearing in pytest output without the structured fields
# (e.g. a failing test echoing the error detail) must not be counted.
NON_STRUCTURED_LOG = """
ERROR    2026-12-07T16:44:37.000000Z  uvicorn.error:100 request finished   category=server
FAILED tests/integration/inference/test_openai_completion.py::test_chat - RuntimeError: Recording not found for request hash: deadbeef
"""


class TestParseMissEvents:
    def test_wrapped_rich_log(self):
        events = parse_miss_events(
            WRAPPED_LOG, job_name="Integration Tests (server, vllm, 3.13, client=latest, inference)"
        )
        assert len(events) == 1
        event = events[0]
        assert event.recording_id == "deadbeefcafe0000deadbeefcafe0000deadbeefcafe0000deadbeefcafe0000"
        assert event.method == "POST"
        assert event.endpoint == "/v1/chat/completions"
        assert event.test_context == "tests/integration/inference/test_openai_completion.py::test_chat"
        assert event.job_name.startswith("Integration Tests")

    def test_ansi_stripped(self):
        events = parse_miss_events(ANSI_LOG)
        assert len(events) == 1
        assert events[0].recording_id == "deadbeefcafe0000deadbeefcafe0000deadbeefcafe0000deadbeefcafe0000"

    def test_multiple_events(self):
        # Two distinct misses (different hashes/tests) both parse.
        second = WRAPPED_LOG.replace(
            "deadbeefcafe0000deadbeefcafe0000deadbeefcafe0000deadbeefcafe0000",
            "cafebabe00000000cafebabe00000000cafebabe00000000cafebabe00000000",
        ).replace("::test_chat", "::test_other")
        events = parse_miss_events(WRAPPED_LOG + second)
        assert len(events) == 2
        assert {e.recording_id for e in events} == {
            "deadbeefcafe0000deadbeefcafe0000deadbeefcafe0000deadbeefcafe0000",
            "cafebabe00000000cafebabe00000000cafebabe00000000cafebabe00000000",
        }

    def test_exact_duplicate_events_collapse(self):
        # The same miss logged twice is one event (pytest output surfaces it
        # in both the FAILURES traceback and the short summary).
        events = parse_miss_events(WRAPPED_LOG + WRAPPED_LOG)
        assert len(events) == 1

    def test_non_structured_phrase_is_ignored(self):
        assert parse_miss_events(NON_STRUCTURED_LOG) == []


class TestLaneFromJobName:
    def test_replay_lane(self):
        assert lane_from_job_name("Integration Tests (server, vllm, 3.13, client=latest, inference)") == (
            "vllm",
            "inference",
        )

    def test_replay_lane_library_client(self):
        assert lane_from_job_name("Integration Tests (library, ollama, 3.13, client=published, base)") == (
            "ollama",
            "base",
        )

    def test_generate_matrix_job_is_not_a_lane(self):
        assert lane_from_job_name("generate-matrix") is None


class TestTestFunctionName:
    def test_plain(self):
        assert (
            extract_test_function_name("tests/integration/inference/test_openai_completion.py::test_chat")
            == "test_chat"
        )

    def test_parameterized(self):
        assert (
            extract_test_function_name("tests/integration/inference/test_x.py::test_chat[txt=vllm/llama3.2:3b]")
            == "test_chat"
        )

    def test_no_test(self):
        assert extract_test_function_name("no-test-here") is None


class TestOpenPrForHead:
    def _fake_fetch(self, prs: list[dict]):
        def fake_fetch(url: str, token: str) -> str:
            assert "/pulls?state=open&head=" in url
            return json.dumps(prs)

        return fake_fetch

    def test_exact_sha_match(self, monkeypatch):
        prs = [
            {"number": 1, "head": {"sha": "old", "ref": "b"}},
            {"number": 2, "head": {"sha": "new", "ref": "b"}},
        ]
        monkeypatch.setattr("recording_triage._fetch", self._fake_fetch(prs))
        got = open_pr_for_head("org/repo", "owner", "b", "new", "tok")
        assert got["number"] == 2

    def test_single_pr_sha_moved(self, monkeypatch):
        # The branch's head moved past the replay run's head sha.
        prs = [{"number": 7, "head": {"sha": "later", "ref": "b"}}]
        monkeypatch.setattr("recording_triage._fetch", self._fake_fetch(prs))
        got = open_pr_for_head("org/repo", "owner", "b", "replay-head", "tok")
        assert got["number"] == 7

    def test_no_prs_raises(self, monkeypatch):
        monkeypatch.setattr("recording_triage._fetch", self._fake_fetch([]))
        with pytest.raises(RuntimeError):
            open_pr_for_head("org/repo", "owner", "b", "sha", "tok")

    def test_multiple_prs_no_sha_match_raises(self, monkeypatch):
        prs = [
            {"number": 1, "head": {"sha": "a", "ref": "b"}},
            {"number": 2, "head": {"sha": "c", "ref": "b"}},
        ]
        monkeypatch.setattr("recording_triage._fetch", self._fake_fetch(prs))
        with pytest.raises(RuntimeError):
            open_pr_for_head("org/repo", "owner", "b", "d", "tok")


class TestTriageWorkflowEnvFields:
    """Regression: the triage step's env block must only reference fields
    that exist in a workflow_run payload (run_id and pull_request do not,
    and silently evaluate to empty strings)."""

    def _env_block(self) -> str:
        path = Path(__file__).resolve().parents[2] / ".github/workflows/record-missing-on-replay-failure.yml"
        text = path.read_text()
        start = text.index("id: run-triage")
        end = text.index("run: |", start)
        return text[start:end]

    def test_only_payload_fields(self):
        env_block = self._env_block()
        assert "workflow_run.pull_request" not in env_block
        assert "workflow_run.run_id" not in env_block
        assert "workflow_run.id" in env_block
        assert "workflow_run.head_sha" in env_block
        assert "head_repository.owner.login" in env_block


class TestTriageWorkflowShellSyntax:
    """Regression: shell quoting in the record-missing workflow's run scripts.

    Both failure classes were latent until the canary ran the pipeline end
    to end (2026-12-27):

    1. A pipe inside ${...} (e.g. ${PLAN | jq ...}) is invalid bash
       ("bad substitution"); only $( ... ) may pipe.
    2. A single-quoted segment ending in word-boundary "#" (as in
       contains("PR #"'"${PR_NUMBER}"'...)) trips a bash parsing quirk
       that leaves the adjacent double quotes literal, so the constructed
       jq program is malformed (contains("PR #"7329")).
    """

    def _workflow_text(self) -> str:
        path = Path(__file__).resolve().parents[2] / ".github/workflows/record-missing-on-replay-failure.yml"
        return path.read_text()

    def test_no_pipe_inside_brace_expansion(self):
        # ${... | ...} is a runtime "bad substitution" in bash; piping
        # requires $(...).
        assert re.search(r"\$\{[^}]*\|[^}]*\}", self._workflow_text()) is None

    def test_dispatch_wait_jq_program(self):
        # Evaluate the exact jq construction from the dispatch wait step
        # under bash (gh stubbed to echo the program) and validate the
        # result with the real jq.
        text = self._workflow_text()
        m = re.search(r"PR_TITLE_FILTER=.*?length'\)", text, re.DOTALL)
        assert m is not None, "jq construction not found in the dispatch wait step"
        script = (
            'gh() { while [ $# -gt 0 ]; do if [ "$1" = "--jq" ]; then '
            "printf '%s\\n' \"$2\"; return 0; fi; shift; done; }\n"
            "REPO=ogx-ai/ogx\n"
            "PR_NUMBER=42\n" + m.group(0) + '\nprintf "%s\\n" "$IN_PROGRESS"\n'
        )
        result = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        program = result.stdout.strip().splitlines()[-1]
        assert '"PR #42"' in program
        assert '#"' not in program
        check = subprocess.run(["jq", program], input='{"workflow_runs": []}', capture_output=True, text=True)
        assert check.returncode == 0, check.stderr
        assert check.stdout.strip() == "0"


class TestRecordingStems:
    def test_collects_plain_and_model_list(self):
        stems = ["aaaabbbb", "models-ccccdddd-eef00112", "models-incomplete"]
        assert _recording_stems_to_hashes(stems) == {"aaaabbbb", "ccccdddd"}

    def test_empty_list(self):
        assert _recording_stems_to_hashes([]) == set()


class TestExistingRecordingHashes:
    # Fake git-trees responses keyed by the sha segment of the request URL.
    TREES = {
        "HEADSHA": {"tree": [{"path": "tests", "type": "tree", "sha": "TESTS"}]},
        "TESTS": {"tree": [{"path": "integration", "type": "tree", "sha": "INTEG"}]},
        "INTEG": {
            "tree": [
                {"path": "README.md", "type": "blob", "sha": "x"},
                {"path": "recordings", "type": "tree", "sha": "TOPREC"},
                {"path": "inference", "type": "tree", "sha": "INF"},
                {"path": "responses", "type": "tree", "sha": "RES"},
            ]
        },
        "TOPREC": {"tree": [{"path": "aaaa1111.json", "type": "blob", "sha": "x"}]},
        "INF": {
            "tree": [
                {"path": "test_x.py", "type": "blob", "sha": "y"},
                {"path": "recordings", "type": "tree", "sha": "INFREC"},
            ]
        },
        "INFREC": {
            "tree": [
                {"path": "bbbb2222.json", "type": "blob", "sha": "y"},
                {"path": "models-cccc3333-dddd.json", "type": "blob", "sha": "z"},
                {"path": "notes.txt", "type": "blob", "sha": "w"},
            ]
        },
        # A suite without a recordings directory: the probe finds nothing.
        "RES": {"tree": [{"path": "test_y.py", "type": "blob", "sha": "v"}]},
    }

    def test_walks_trees_to_collect_hashes(self, monkeypatch):
        calls: list[str] = []

        def fake_fetch(url: str, token: str) -> str:
            calls.append(url)
            return json.dumps(self.TREES[url.rsplit("/", 1)[1]])

        monkeypatch.setattr("recording_triage._fetch", fake_fetch)
        got = existing_recording_hashes("org/repo", "HEADSHA", "tok")
        # Top-level recordings + nested suite recordings; the models variant
        # maps to its request hash; non-json entries are ignored.
        assert got == {"aaaa1111", "bbbb2222", "cccc3333"}
        # No checkout: every call is a git trees API read.
        assert calls and all("/git/trees/" in url for url in calls)

    def test_missing_tests_dir_raises(self, monkeypatch):
        monkeypatch.setattr("recording_triage._fetch", lambda url, token: json.dumps({"tree": []}))
        with pytest.raises(RuntimeError):
            existing_recording_hashes("org/repo", "HEADSHA", "tok")


class TestBuildPlan:
    VLLM_LANE = "Integration Tests (server, vllm, 3.13, client=latest, inference)"
    GPT_LANE = "Integration Tests (server, gpt, 3.13, client=latest, responses)"
    MISSING_HASH = "deadbeefcafe0000deadbeefcafe0000deadbeefcafe0000deadbeefcafe0000"
    PRESENT_HASH = "0000111122223333444455556666777788889999000011112222333344445555"

    def test_missing_hash_dispatches_narrowed(self):
        events = [
            MissEvent(
                recording_id=self.MISSING_HASH,
                test_context="tests/integration/inference/test_openai_completion.py::test_chat[txt=vllm/llama3.2:3b]",
                method="POST",
                endpoint="/v1/chat/completions",
                job_name=self.VLLM_LANE,
            )
        ]
        plan = build_plan(events, existing=set(), failed_jobs=[self.VLLM_LANE])
        assert plan.should_dispatch
        assert plan.lanes == [DispatchLane(setup="vllm", suite="inference", pattern="test_chat")]
        assert plan.providers == ["vllm"]
        assert [e.recording_id for e in plan.missing] == [self.MISSING_HASH]
        assert plan.unmatched_failed_jobs == []

    def test_present_hash_is_a_flake_not_a_dispatch(self):
        events = [
            MissEvent(
                recording_id=self.PRESENT_HASH,
                test_context="tests/integration/inference/test_openai_completion.py::test_chat",
                method="POST",
                endpoint="/v1/chat/completions",
                job_name=self.VLLM_LANE,
            )
        ]
        plan = build_plan(events, existing={self.PRESENT_HASH}, failed_jobs=[self.VLLM_LANE])
        assert not plan.should_dispatch
        assert plan.lanes == []
        assert len(plan.present) == 1

    def test_key_bearing_provider_never_dispatched(self):
        events = [
            MissEvent(
                recording_id=self.MISSING_HASH,
                test_context="tests/integration/responses/test_responses.py::test_background",
                method="POST",
                endpoint="/v1/responses",
                job_name=self.GPT_LANE,
            )
        ]
        plan = build_plan(events, existing=set(), failed_jobs=[self.GPT_LANE])
        assert not plan.should_dispatch
        assert plan.lanes == []
        assert plan.missing == []
        # The gpt-lane miss is reported for a maintainer, not silently dropped
        # and not treated as an unmatched (bug/flake) job.
        assert len(plan.maintainer_path) == 1
        assert plan.unmatched_failed_jobs == []

    def test_secret_free_flag_drives_the_default_allowlist(self):
        # The dispatch allowlist is derived from the Setup.secret_free flags in
        # tests/integration/suites.py (single source of truth, shared with the
        # record workflow) — so a gpt-lane miss goes to the maintainer path and
        # a vllm-lane miss dispatches, with no explicit allowlist passed.
        from tests.integration.suites import SETUP_DEFINITIONS

        assert SETUP_DEFINITIONS["gpt"].secret_free is False
        assert SETUP_DEFINITIONS["vllm"].secret_free is True

        gpt_event = [MissEvent(self.MISSING_HASH, "a/test_r.py::test_r", "POST", "/v1/responses", self.GPT_LANE)]
        vllm_event = [
            MissEvent(self.MISSING_HASH, "a/test_c.py::test_c", "POST", "/v1/chat/completions", self.VLLM_LANE)
        ]
        assert build_plan(gpt_event, existing=set(), failed_jobs=[self.GPT_LANE]).should_dispatch is False
        assert build_plan(vllm_event, existing=set(), failed_jobs=[self.VLLM_LANE]).should_dispatch is True

    def test_unnamable_event_falls_back_to_whole_suite_lane(self):
        # A background worker can log a miss with test_context=None. A partial
        # pattern would commit recordings that leave the lane red (stalling the
        # loop), so the lane falls back to a whole-suite record run, which
        # repairs every missing recording in it — the dispatch still happens.
        events = [
            MissEvent(self.MISSING_HASH, None, "POST", "/v1/chat/completions", self.VLLM_LANE),
        ]
        plan = build_plan(events, existing=set(), failed_jobs=[self.VLLM_LANE])
        assert plan.should_dispatch
        assert plan.lanes == [DispatchLane(setup="vllm", suite="inference", pattern="")]
        assert len(plan.missing) == 1
        assert any("whole suite" in n for n in plan.notes)

    def test_named_and_unnamable_in_same_lane_falls_back_to_whole_suite(self):
        # Mixing a named and an unnamable miss in one lane must not narrow to
        # the named subset — the unnamable recording would stay missing.
        events = [
            MissEvent(self.MISSING_HASH, "a/test_c.py::test_c", "POST", "/v1/chat/completions", self.VLLM_LANE),
            MissEvent(self.MISSING_HASH + "1", None, "POST", "/v1/chat/completions", self.VLLM_LANE),
        ]
        plan = build_plan(events, existing=set(), failed_jobs=[self.VLLM_LANE])
        assert plan.should_dispatch
        assert plan.lanes == [DispatchLane(setup="vllm", suite="inference", pattern="")]
        assert any("whole suite" in n for n in plan.notes)

    def test_no_events_all_failed_jobs_reported(self):
        plan = build_plan(
            [], existing=set(), failed_jobs=["Integration Tests (server, vllm, 3.13, client=latest, inference)"]
        )
        assert not plan.should_dispatch
        assert plan.lanes == []
        assert len(plan.unmatched_failed_jobs) == 1

    def test_per_lane_patterns_not_one_global_pattern(self):
        # Each lane is filtered to the tests that missed in THAT lane: the old
        # single global pattern made every lane run every lane's tests.
        ollama_lane = "Integration Tests (server, ollama, 3.13, client=latest, base)"
        events = [
            MissEvent(self.MISSING_HASH, "a/test_one.py::test_one", "POST", "/v1/chat/completions", self.VLLM_LANE),
            MissEvent(self.MISSING_HASH + "1", "a/test_two.py::test_two", "POST", "/v1/chat/completions", ollama_lane),
        ]
        plan = build_plan(events, existing=set(), failed_jobs=[self.VLLM_LANE, ollama_lane])
        assert plan.providers == ["ollama", "vllm"]
        assert plan.lanes == [
            DispatchLane(setup="ollama", suite="base", pattern="test_two"),
            DispatchLane(setup="vllm", suite="inference", pattern="test_one"),
        ]

    def test_same_setup_different_suites_stays_suite_precise(self):
        # (setup, suite) is the lane key: two suites of one setup are two
        # lanes, each with its own filter.
        other_suite = "Integration Tests (server, vllm, 3.13, client=latest, responses)"
        events = [
            MissEvent(self.MISSING_HASH, "a/test_one.py::test_one", "POST", "/v1/chat/completions", self.VLLM_LANE),
            MissEvent(self.MISSING_HASH + "1", "a/test_two.py::test_two", "POST", "/v1/responses", other_suite),
        ]
        plan = build_plan(events, existing=set(), failed_jobs=[self.VLLM_LANE, other_suite])
        assert plan.lanes == [
            DispatchLane(setup="vllm", suite="inference", pattern="test_one"),
            DispatchLane(setup="vllm", suite="responses", pattern="test_two"),
        ]

    def test_client_variants_collapse_into_one_lane(self):
        # library and server client variants of the same (setup, suite) are one
        # record lane; duplicate test names dedupe.
        library_lane = "Integration Tests (library, vllm, 3.13, client=latest, inference)"
        events = [
            MissEvent(self.MISSING_HASH, "a/test_one.py::test_one", "POST", "/v1/chat/completions", self.VLLM_LANE),
            MissEvent(self.MISSING_HASH + "1", "a/test_one.py::test_one", "POST", "/v1/chat/completions", library_lane),
        ]
        plan = build_plan(events, existing=set(), failed_jobs=[self.VLLM_LANE, library_lane])
        assert plan.lanes == [DispatchLane(setup="vllm", suite="inference", pattern="test_one")]

    def test_pattern_cap_falls_back_to_whole_suite(self, monkeypatch):
        monkeypatch.setattr("recording_triage.MAX_PATTERN_TESTS", 3)
        events = [
            MissEvent(f"{i:064x}", f"a/test_{i}.py::test_{i}", "POST", "/v1/chat/completions", self.VLLM_LANE)
            for i in range(4)
        ]
        plan = build_plan(events, existing=set(), failed_jobs=[self.VLLM_LANE])
        assert plan.should_dispatch
        assert plan.lanes == [DispatchLane(setup="vllm", suite="inference", pattern="")]
        assert any("exceed the pattern cap" in n for n in plan.notes)

    def test_pattern_char_cap_falls_back_to_whole_suite(self, monkeypatch):
        monkeypatch.setattr("recording_triage.MAX_PATTERN_CHARS", 19)
        events = [
            MissEvent(self.MISSING_HASH, "a/test_one.py::test_one", "POST", "/v1/chat/completions", self.VLLM_LANE),
            MissEvent(
                self.MISSING_HASH + "1", "a/test_two.py::test_two", "POST", "/v1/chat/completions", self.VLLM_LANE
            ),
        ]
        plan = build_plan(events, existing=set(), failed_jobs=[self.VLLM_LANE])
        # "test_one or test_two" is 20 chars > the 19-char cap.
        assert plan.lanes == [DispatchLane(setup="vllm", suite="inference", pattern="")]
        assert any("exceed the pattern cap" in n for n in plan.notes)

    def test_plan_json_shape(self):
        events = [
            MissEvent(self.MISSING_HASH, "a/test_one.py::test_one", "POST", "/v1/chat/completions", self.VLLM_LANE),
        ]
        plan = build_plan(events, existing=set(), failed_jobs=[self.VLLM_LANE])
        import json

        doc = json.loads(plan.to_json())
        assert doc["should_dispatch"] is True
        assert doc["dispatch"]["lanes"] == [{"setup": "vllm", "suite": "inference", "pattern": "test_one"}]
        assert doc["dispatch"]["providers"] == "vllm"
        assert doc["dispatch"]["inference_mode"] == "record-if-missing"
        assert doc["dispatch"]["commit_mode"] == "pr"

    def test_lanes_payload_cap_shrinks_patterns(self, monkeypatch):
        # workflow_dispatch inputs are capped at 65,535 chars total; oversized
        # lanes lists shrink by emptying the largest patterns (whole-suite
        # fallback) until they fit.
        monkeypatch.setattr("recording_triage.MAX_LANES_JSON_CHARS", 100)
        ollama_lane = "Integration Tests (server, ollama, 3.13, client=latest, base)"
        events = [
            MissEvent(self.MISSING_HASH, f"a/test_{'a' * 30}.py::test_{'a' * 30}", "POST", "/v1/x", self.VLLM_LANE),
            MissEvent(self.MISSING_HASH + "1", f"a/test_{'b' * 30}.py::test_{'b' * 30}", "POST", "/v1/x", ollama_lane),
        ]
        plan = build_plan(events, existing=set(), failed_jobs=[self.VLLM_LANE, ollama_lane])
        import json

        size = len(json.dumps([{"setup": ln.setup, "suite": ln.suite, "pattern": ln.pattern} for ln in plan.lanes]))
        assert size <= 100 or all(not ln.pattern for ln in plan.lanes)
        assert any("dispatch input cap" in n for n in plan.notes)


def test_pattern_cap_constants_are_bounded():
    # The caps exist so the pytest -k expression can never grow into an
    # oversized command line; both must stay finite and generous.
    assert 0 < MAX_PATTERN_TESTS <= 1000
    assert 0 < MAX_PATTERN_CHARS <= 100_000


def test_fetch_failed_jobs_returns_job_ids_not_urls(monkeypatch):
    # The jobs API has no logs_url field (verified empirically 2026-12-26);
    # fetch_failed_jobs must return job ids, and only for failed jobs.
    import json

    from recording_triage import fetch_failed_jobs

    canned = json.dumps(
        {
            "jobs": [
                {"name": "job-a", "id": 42, "conclusion": "failure"},
                {"name": "job-b", "id": 43, "conclusion": "success"},
                {"name": "job-c", "id": 44, "conclusion": "cancelled"},
            ]
        }
    )
    seen: list[str] = []

    def fake_fetch(url: str, token: str) -> str:
        seen.append(url)
        return canned

    monkeypatch.setattr("recording_triage._fetch", fake_fetch)
    jobs = fetch_failed_jobs("o/r", "123", "tok")
    assert jobs == [("job-a", "42")]
    assert seen == ["https://api.github.com/repos/o/r/actions/runs/123/jobs?per_page=100"]


def test_fetch_job_logs_does_not_send_token_to_redirect(monkeypatch):
    # The logs endpoint answers 302 with a signed blob URL. The follow-up
    # request must NOT carry the Authorization header, or the token leaks
    # to the redirect target.
    import httpx2  # noqa: PLC0415
    import recording_triage

    calls: list[tuple[str, dict[str, str] | None]] = []

    class FakeResponse:
        def __init__(self, status: int, text: str = "", location: str = "") -> None:
            self.status_code = status
            self.text = text
            self.headers = {"location": location} if location else {}

        @property
        def is_redirect(self) -> bool:
            return self.status_code in (301, 302, 303, 307, 308)

        def raise_for_status(self) -> None:
            pass

    def fake_get(url: str, headers: dict[str, str] | None = None, follow_redirects: bool = False) -> FakeResponse:
        calls.append((url, headers))
        if follow_redirects is False and url.endswith("/logs"):
            return FakeResponse(302, location="https://blob.example/logs.txt?sig=x")
        return FakeResponse(200, text="log line one\nlog line two\n")

    monkeypatch.setattr(httpx2, "get", fake_get)
    text = recording_triage.fetch_job_logs("o/r", "99", "secret-token")
    assert text == "log line one\nlog line two\n"
    assert len(calls) == 2
    first_url, first_headers = calls[0]
    second_url, second_headers = calls[1]
    assert first_url == "https://api.github.com/repos/o/r/actions/jobs/99/logs"
    assert first_headers and first_headers.get("Authorization") == "Bearer secret-token"
    assert second_url == "https://blob.example/logs.txt?sig=x"
    assert second_headers is None, "the redirect target must be fetched without auth headers"


# --- Pytest failure-output format ---
#
# What job logs actually carry (server log lines never reach them; captured
# live 2026-12-26 from run 51954075001's ollama/base job, trimmed to the
# load-bearing lines). The miss message round-trips through the HTTP error
# response, so it appears in the FAILURES traceback AND again under
# "short test summary info" — both occurrences must dedupe to one event.
# Note the literal backslash-n inside the JSON message (JSON escaping in
# the log line, not a real newline).

HASH_CANARY = "a5be3aa9024dd2dfc05158d838e21b95464a9b2382169102a91a9b51f8fc5c4f"
CANARY_TEST = "test_openai_completion_non_streaming[txt=ollama/qwen3.5:0.8b-inference:completion:sanity]"
CANARY_CONTEXT = f"tests/integration/inference/test_openai_completion.py::{CANARY_TEST}"
OLLAMA_BASE_LANE = "Integration Tests (server, ollama, 3.13, client=latest, base)"

_MISS_BODY = (
    '{"error":{"message":"Recording not found for request hash: '
    + HASH_CANARY
    + "\\nModel: qwen3.5:0.8b | Request: POST http://0.0.0.0:11434/v1/v1/completions"
    + "\\n\\nRun './scripts/integration-tests.sh --inference-mode record-if-missing'"
    + ' with required API keys to generate.","code":"recording_not_found"}}'
)

PYTEST_LOG = "\n".join(
    [
        "\ufeff2026-12-26T13:25:31.7469283Z Current runner version: '2.338.2'",
        # Progress lines carry the nodeid first and FAILED last — they must
        # not be mistaken for summary attribution lines.
        f"2026-12-26T13:27:46.2159876Z tests/integration/inference/test_openai_completion.py::{CANARY_TEST} \x1b[31mFAILED\x1b[0m\x1b[31m [  5%]\x1b[0m",
        "2026-12-26T13:31:25.6799370Z \x1b[31m\x1b[1m=================================== FAILURES ===================================\x1b[0m",
        f"2026-12-26T13:31:25.6800443Z \x1b[31m\x1b[1m_ {CANARY_TEST} _\x1b[0m",
        "2026-12-26T13:31:25.6817471Z \x1b[1m\x1b[31mtests/integration/inference/test_openai_completion.py\x1b[0m:230: in test_openai_completion_non_streaming",
        "2026-12-26T13:31:25.6818338Z     response = ogx_client.completions.create(",
        f"2026-12-26T13:31:25.6846659Z \x1b[1m\x1b[31mE   HTTP response body: {_MISS_BODY}\x1b[0m",
        # A second failing test with NO miss (the vision flake): it must not
        # steal attribution from the canary's summary dump.
        "2026-12-26T13:31:25.6848784Z \x1b[31m\x1b[1m________ test_image_chat_completion_streaming[vis=ollama/qwen3.5:0.8b] _________\x1b[0m",
        "2026-12-26T13:31:25.6850899Z .venv/lib/python3.13/site-packages/ogx_client/api_client.py:326: in response_deserialize",
        "2026-12-26T13:31:26.5199013Z \x1b[36m\x1b[1m=========================== short test summary info ============================\x1b[0m",
        f"2026-12-26T13:31:26.5203417Z \x1b[31mFAILED\x1b[0m tests/integration/inference/test_openai_completion.py::\x1b[1m{CANARY_TEST}\x1b[0m - ogx_client.exceptions.ServiceException: (500)",
        "2026-12-26T13:31:26.5204732Z Reason: Internal Server Error",
        f"2026-12-26T13:31:26.5208184Z HTTP response body: {_MISS_BODY}",
        "2026-12-26T13:31:26.5210914Z \x1b[31mFAILED\x1b[0m tests/integration/inference/test_vision_inference.py::\x1b[1mtest_image_chat_completion_streaming[vis=ollama/qwen3.5:0.8b]\x1b[0m - ogx_client.exceptions.BadRequestException: (400)",
        '2026-12-26T13:31:26.5214585Z HTTP response body: {"error":{"message":"Failed to fetch image: HTTP 503 for https://raw.githubusercontent.com/x/y.png","code":"x"}}',
        "2026-12-26T13:31:26.5216252Z \x1b[31m= \x1b[31m\x1b[1m2 failed\x1b[0m, \x1b[32m365 passed\x1b[0m, \x1b[33m114 skipped\x1b[0m\x1b[0m",
    ]
)


def test_pytest_failure_output_parses_and_dedupes():
    events = parse_miss_events(PYTEST_LOG, job_name=OLLAMA_BASE_LANE)
    # The miss surfaces twice (FAILURES traceback + summary dump); one event.
    assert len(events) == 1
    event = events[0]
    assert event.recording_id == HASH_CANARY
    assert event.test_context == CANARY_CONTEXT
    assert event.method == "POST"
    assert event.endpoint == "http://0.0.0.0:11434/v1/v1/completions"
    assert event.job_name == OLLAMA_BASE_LANE


def test_pytest_miss_without_traceback_file_still_nameable():
    # No tests/ frame in the section: context degrades to ::name, which
    # test_function_name still extracts (no whole-suite fallback needed).
    log = (
        "2026-12-26T13:31:25.6799370Z =============================== FAILURES ================================\n"
        "2026-12-26T13:31:25.6800443Z _ test_thing[params] _\n"
        "2026-12-26T13:31:25.6846659Z E   HTTP response body: " + _MISS_BODY + "\n"
    )
    events = parse_miss_events(log, job_name=OLLAMA_BASE_LANE)
    assert len(events) == 1
    assert events[0].test_context == "::test_thing[params]"
    assert extract_test_function_name(events[0].test_context or "") == "test_thing"


def test_pytest_miss_outside_failure_regions_is_unnamed():
    # A miss phrase with no section and no FAILED line: reported without a
    # test context (the plan then falls back to whole-suite recording).
    log = "2026-12-26T13:31:25.6846659Z some stray line Recording not found for request hash: " + HASH_CANARY + "\n"
    events = parse_miss_events(log, job_name=OLLAMA_BASE_LANE)
    assert len(events) == 1
    assert events[0].test_context is None


def test_pytest_helper_frame_does_not_shadow_test_file():
    # A tests/ frame from a helper module must not be attributed to the
    # section; only the frame naming the section's test function counts.
    log = (
        "2026-12-26T13:31:25.6799370Z =============================== FAILURES ================================\n"
        "2026-12-26T13:31:25.6800443Z _ test_thing[params] _\n"
        "2026-12-26T13:31:25.6810000Z tests/integration/common/helpers.py:12: in make_request\n"
        "2026-12-26T13:31:25.6817471Z tests/integration/inference/test_thing.py:99: in test_thing\n"
        "2026-12-26T13:31:25.6846659Z E   HTTP response body: " + _MISS_BODY + "\n"
    )
    events = parse_miss_events(log, job_name=OLLAMA_BASE_LANE)
    assert len(events) == 1
    assert events[0].test_context == "tests/integration/inference/test_thing.py::test_thing[params]"


def test_pytest_class_based_test_attribution():
    log = (
        "2026-12-26T13:31:25.6799370Z =============================== FAILURES ================================\n"
        "2026-12-26T13:31:25.6800443Z ___ TestErrors.test_batch_cancel_completed[txt=ollama/qwen3.5:0.8b] ___\n"
        "2026-12-26T13:31:25.6817471Z tests/integration/batches/test_batches_errors.py:200: in test_batch_cancel_completed\n"
        "2026-12-26T13:31:25.6846659Z E   HTTP response body: " + _MISS_BODY + "\n"
    )
    events = parse_miss_events(log, job_name=OLLAMA_BASE_LANE)
    assert len(events) == 1
    context = events[0].test_context
    # The section header's dot separator is normalized to the pytest nodeid
    # form ("Class::test_method").
    assert (
        context
        == "tests/integration/batches/test_batches_errors.py::TestErrors::test_batch_cancel_completed[txt=ollama/qwen3.5:0.8b]"
    )
    assert extract_test_function_name(context or "") == "test_batch_cancel_completed"


def test_pytest_decoy_miss_phrase_without_hash_is_ignored():
    # "Recording not found in either location" (recorder debug line) and
    # other near-miss phrasings carry no request hash: no events.
    log = (
        "2026-12-26T13:31:25.6846659Z   Recording not found in either location\n"
        "2026-12-26T13:31:25.6846660Z   Recording not found for request hash: shortdeadbeef\n"
    )
    assert parse_miss_events(log, job_name=OLLAMA_BASE_LANE) == []


def test_real_canary_log_builds_expected_plan():
    # End to end on the captured log: one missing hash on the ollama/base
    # lane -> one lane, pattern narrowed to the canary test.
    events = parse_miss_events(PYTEST_LOG, job_name=OLLAMA_BASE_LANE)
    plan = build_plan(events, existing=set(), failed_jobs=[OLLAMA_BASE_LANE])
    assert plan.should_dispatch
    assert [(lane.setup, lane.suite, lane.pattern) for lane in plan.lanes] == [
        ("ollama", "base", "test_openai_completion_non_streaming")
    ]
    assert len(plan.missing) == 1
    assert plan.unmatched_failed_jobs == []
