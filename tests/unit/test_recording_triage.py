# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Tests for scripts/recording_triage.py (the on-demand record-if-missing triage)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "scripts"))

# test_function_name is imported under an alias: a bare module-level name
# starting with "test" would be collected by pytest as a test function.
from recording_triage import (  # noqa: E402
    MissEvent,
    build_plan,
    existing_recording_hashes,
    lane_from_job_name,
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
        log = WRAPPED_LOG + WRAPPED_LOG
        events = parse_miss_events(log)
        assert len(events) == 2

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


class TestExistingRecordingHashes:
    def test_collects_plain_and_model_list(self, tmp_path):
        (tmp_path / "tests/integration/inference/recordings").mkdir(parents=True)
        (tmp_path / "tests/integration/recordings").mkdir(parents=True)
        (tmp_path / "tests/integration/inference/recordings/aaaabbbb.json").write_text("{}")
        (tmp_path / "tests/integration/recordings/models-ccccdddd-eef00112.json").write_text("{}")
        hashes = existing_recording_hashes(tmp_path)
        assert hashes == {"aaaabbbb", "ccccdddd"}

    def test_empty_tree(self, tmp_path):
        assert existing_recording_hashes(tmp_path) == set()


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
        assert plan.providers == ["vllm"]
        assert plan.pattern == "test_chat"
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

    def test_missing_event_without_test_id_fails_closed(self):
        # A background worker can log a miss with test_context=None. Dispatching
        # with an incomplete pattern would commit recordings that do not repair
        # the red lane (stalling the loop), so the plan must not dispatch.
        events = [
            MissEvent(self.MISSING_HASH, None, "POST", "/v1/chat/completions", self.VLLM_LANE),
        ]
        plan = build_plan(events, existing=set(), failed_jobs=[self.VLLM_LANE])
        assert not plan.should_dispatch
        assert plan.pattern == ""
        assert len(plan.missing) == 1
        assert any("No dispatch" in n for n in plan.notes)

    def test_no_events_all_failed_jobs_reported(self):
        plan = build_plan(
            [], existing=set(), failed_jobs=["Integration Tests (server, vllm, 3.13, client=latest, inference)"]
        )
        assert not plan.should_dispatch
        assert len(plan.unmatched_failed_jobs) == 1

    def test_multiple_lanes_and_pattern_joined(self):
        ollama_lane = "Integration Tests (server, ollama, 3.13, client=latest, base)"
        events = [
            MissEvent(self.MISSING_HASH, "a/test_one.py::test_one", "POST", "/v1/chat/completions", self.VLLM_LANE),
            MissEvent(self.MISSING_HASH + "1", "a/test_two.py::test_two", "POST", "/v1/chat/completions", ollama_lane),
        ]
        plan = build_plan(events, existing=set(), failed_jobs=[self.VLLM_LANE, ollama_lane])
        assert plan.providers == ["ollama", "vllm"]
        assert plan.pattern == "test_one or test_two"
