# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Tests for scripts/generate_ci_matrix.py: matrix selection, the
workflow_dispatch --test-setup lane filter, and merge-only lane exclusion."""

import importlib.util
import json
import pathlib

import pytest

_script_path = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "generate_ci_matrix.py"
_spec = importlib.util.spec_from_file_location("generate_ci_matrix", _script_path)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)


def _lanes(matrix_json: str) -> list[dict]:
    return json.loads(matrix_json)["include"]


def _pairs(matrix_json: str) -> list[tuple[str, str]]:
    return [(entry["setup"], entry["suite"]) for entry in _lanes(matrix_json)]


_ALL_PAIRS = [(entry["setup"], entry["suite"]) for entry in _mod.DEFAULT_MATRIX]
_POSTGRES = ("ollama-postgres", "base")


class TestTestSetupSelection:
    def test_empty_selects_full_matrix(self) -> None:
        # Default behavior unchanged: every lane of the default matrix.
        assert _pairs(_mod.generate_matrix(test_setup="")) == _ALL_PAIRS

    def test_setup_filters_to_that_setup(self) -> None:
        expected = [pair for pair in _ALL_PAIRS if pair[0] == "ollama"]
        assert expected, "the real matrix must contain ollama lanes"
        assert _pairs(_mod.generate_matrix(test_setup="ollama")) == expected

    def test_single_lane_setup_keeps_entry_metadata(self) -> None:
        # The postgres lane's stack_config and allowed_clients must survive
        # the filter — the workflow steps depend on both.
        lanes = _lanes(_mod.generate_matrix(test_setup="ollama-postgres"))
        assert [(e["setup"], e["suite"]) for e in lanes] == [("ollama-postgres", "base")]
        assert lanes[0]["stack_config"] == "server:ci-tests::run-with-postgres-store.yaml"
        assert lanes[0]["allowed_clients"] == ["server"]

    def test_unknown_setup_raises_instead_of_running_everything(self) -> None:
        # A typo'd dispatch input must fail loudly, not silently run the
        # full matrix.
        with pytest.raises(ValueError, match="Unknown test setup 'no-such-setup'"):
            _mod.generate_matrix(test_setup="no-such-setup")

    def test_unknown_setup_error_lists_available(self) -> None:
        with pytest.raises(ValueError, match="ollama-postgres"):
            _mod.generate_matrix(test_setup="no-such-setup")

    def test_setup_applies_to_schedule_matrix(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setitem(
            _mod.SCHEDULE_MATRICES,
            "0 0 * * 0",
            [{"setup": "ollama", "suite": "base"}, {"setup": "gpt", "suite": "inference"}],
        )
        out = _mod.generate_matrix(schedule="0 0 * * 0", test_setup="gpt")
        assert _pairs(out) == [("gpt", "inference")]

    def test_docs_only_noop_wins_over_test_setup(self) -> None:
        # A dispatch never carries changed files, but if a caller ever
        # combines the two, the docs-only no-op short-circuit stays intact.
        out = _mod.generate_matrix(changed_files=["docs/some-page.md"], test_setup="ollama")
        assert _lanes(out) == [dict(_mod.NOOP_MATRIX_CONFIG)]

    def test_core_change_does_not_widen_past_test_setup(self) -> None:
        # Manual selection outranks the changed-files full-matrix path:
        # core code changed, but only ollama was asked for.
        changed = ["src/ogx/core/storage/relational_db.py"]
        expected = [pair for pair in _ALL_PAIRS if pair[0] == "ollama"]
        assert _pairs(_mod.generate_matrix(changed_files=changed, test_setup="ollama")) == expected

    def test_provider_change_within_selected_setup(self) -> None:
        # vllm provider code changed and vllm was selected: the provider
        # mapping adds vllm-systemone plus the ollama baseline, but the
        # manual selection keeps the result at the vllm lanes only.
        changed = ["src/ogx/providers/remote/inference/vllm/engine.py"]
        out = _mod.generate_matrix(changed_files=changed, test_setup="vllm")
        assert all(setup == "vllm" for setup, _ in _pairs(out))


class TestMergeOnlyExclusion:
    def test_pull_request_drops_merge_only_lanes(self) -> None:
        out = _mod.generate_matrix(event_name="pull_request")
        pairs = _pairs(out)
        merge_only_count = sum(1 for entry in _mod.DEFAULT_MATRIX if entry.get("merge_only"))
        assert merge_only_count, "the real matrix should carry at least one merge-only lane"
        assert len(pairs) == len(_ALL_PAIRS) - merge_only_count
        assert not any(entry.get("merge_only") for entry in _lanes(out))
        # The ollama baseline survives the exclusion.
        assert ("ollama", "base") in pairs

    @pytest.mark.parametrize("event", ["merge_group", "push", "schedule", "workflow_dispatch", ""])
    def test_other_events_keep_merge_only_lanes(self, event: str) -> None:
        # Merge groups, pushes, schedules, and dispatches (the manual escape
        # hatch) all keep the merge-only lanes.
        assert _POSTGRES in _pairs(_mod.generate_matrix(event_name=event))

    def test_changed_files_path_also_drops_merge_only(self) -> None:
        # An ollama-provider diff maps to {ollama, ollama-postgres,
        # ollama-systemone} + baseline; on a PR the postgres lane must still
        # be excluded.
        changed = ["src/ogx/providers/remote/inference/ollama/server.py"]
        pairs = _pairs(_mod.generate_matrix(event_name="pull_request", changed_files=changed))
        assert _POSTGRES not in pairs
        assert ("ollama", "base") in pairs
        assert ("ollama-systemone", "systemone") in pairs

    def test_docs_only_noop_unaffected(self) -> None:
        out = _mod.generate_matrix(event_name="pull_request", changed_files=["docs/some-page.md"])
        assert _lanes(out) == [dict(_mod.NOOP_MATRIX_CONFIG)]

    def test_empty_exclusion_fails_loudly(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # If merge_only flags ever covered the whole matrix, fail with a
        # clear error instead of handing GitHub an empty matrix.
        monkeypatch.setattr(
            _mod,
            "matrix_config",
            {"default": [{"setup": "only-lane", "suite": "base", "merge_only": True}]},
        )
        with pytest.raises(ValueError, match="emptied the matrix"):
            _mod.generate_matrix(event_name="pull_request")
