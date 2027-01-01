#!/usr/bin/env python3
# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""
Generate CI test matrix from ci_matrix.json with schedule/input overrides.

This script is used by .github/workflows/integration-tests.yml to generate
the test matrix dynamically based on the CI_MATRIX definition.
"""

import json
import sys
from pathlib import Path

CI_MATRIX_FILE = Path(__file__).parent.parent / "tests/integration/ci_matrix.json"

with open(CI_MATRIX_FILE) as f:
    matrix_config = json.load(f)

DEFAULT_MATRIX = matrix_config["default"]
SCHEDULE_MATRICES: dict[str, list[dict[str, str]]] = matrix_config.get("schedules", {})

# Maps path prefixes to the test setup names they should trigger.
# Order matters: more specific paths should come before broader ones.
PROVIDER_PATH_TO_SETUPS: list[tuple[str, list[str]]] = [
    (
        "src/ogx/providers/remote/inference/ollama/",
        ["ollama", "ollama-postgres", "ollama-systemone"],
    ),
    ("src/ogx/providers/remote/inference/openai/", ["gpt"]),
    ("src/ogx/providers/remote/inference/azure/", ["azure"]),
    ("src/ogx/providers/remote/inference/bedrock/", ["bedrock"]),
    ("src/ogx/providers/remote/inference/vllm/", ["vllm", "vllm-systemone"]),
    ("src/ogx/providers/remote/inference/sglang/", ["sglang", "sglang-systemone"]),
    ("src/ogx/providers/remote/inference/watsonx/", ["watsonx"]),
    ("src/ogx/providers/remote/inference/vertexai/", ["vertexai"]),
    ("src/ogx/providers/remote/inference/gemini/", ["gemini"]),
    ("src/ogx/providers/remote/inference/fireworks/", ["fireworks"]),
    ("src/ogx/providers/remote/inference/llama_cpp_server/", ["llama-cpp-server", "llama-cpp-server-systemone"]),
    ("src/ogx/providers/remote/inference/text_embeddings_inference/", ["text-embeddings-inference"]),
]

# Changes to these paths trigger the full matrix (core/shared code).
CORE_PATHS = [
    "src/ogx/core/",
    "src/ogx/providers/utils/",
    "src/ogx/providers/inline/responses/",
    "src/ogx/providers/inline/agents/",
    "src/ogx_api/",
    "tests/integration/conftest",
]

# Diffs consisting solely of these paths need no test lanes at all. The
# integration-tests workflow fires on every PR (no path filter) so branch
# protection can require its fixed-name gate check; when the whole diff is
# docs-only we emit a single no-op lane instead of the real matrix.
# Deliberately narrow: nested .md files (e.g. src/ogx/README.md) and anything
# under src/, tests/, scripts/, or .github/ stay in the conservative
# full-matrix path.
NOOP_PATH_PREFIXES = (
    "docs/",
    ".github/ISSUE_TEMPLATE/",
    ".github/pull_request_template.md",
)
NOOP_FILENAMES = ("LICENSE", "LICENSE.txt")

# Emitted when the whole diff is docs-only. The workflow's steps short-circuit
# on the "noop" flag, so the lane checks out nothing and runs no tests.
NOOP_MATRIX_CONFIG: dict[str, object] = {"suite": "noop", "setup": "noop", "noop": True}


def _is_noop_file(filepath: str) -> bool:
    """Whether a changed file can never affect test outcomes."""
    if filepath.startswith(NOOP_PATH_PREFIXES):
        return True
    # Top-level files only: LICENSE and any top-level *.md (README.md etc.).
    return "/" not in filepath and (filepath.endswith(".md") or filepath in NOOP_FILENAMES)


def _setups_from_changed_files(changed_files: list[str]) -> set[str] | None:
    """Determine which test setups are needed based on changed files.

    Returns None if core code changed (meaning: run everything).
    Returns a set of setup names if only provider-specific code changed.
    """
    setups: set[str] = set()

    for filepath in changed_files:
        # Core paths → run everything
        if any(filepath.startswith(core) for core in CORE_PATHS):
            return None

        matched = False
        for prefix, setup_names in PROVIDER_PATH_TO_SETUPS:
            if filepath.startswith(prefix):
                setups.update(setup_names)
                matched = True
                break

        if not matched:
            return None

    return setups


def _filter_matrix_by_setups(matrix: list[dict], setups: set[str]) -> list[dict]:
    """Filter matrix configs to only those matching the given setups."""
    # Always include ollama/base as a baseline smoke test
    setups.add("ollama")
    return [config for config in matrix if config.get("setup") in setups]


def generate_matrix(
    schedule="",
    test_setup="",
    matrix_key="default",
    changed_files: list[str] | None = None,
    event_name="",
):
    """
    Generate test matrix based on schedule, manual input, or matrix key.

    Args:
        schedule: GitHub cron schedule string (e.g., "1 0 * * 0" for weekly)
        test_setup: Manual test setup input (e.g., "ollama", "gpt"); when
            non-empty only that setup's matrix lanes are generated
        matrix_key: Matrix configuration key from ci_matrix.json (e.g., "default")
        changed_files: List of changed file paths for targeted PR testing
        event_name: GitHub event name; merge-only lanes are excluded on
            pull_request runs (merge groups, pushes, and schedules keep them)

    Returns:
        Matrix configuration as JSON string
    """
    # Weekly scheduled test matrices (highest priority)
    if schedule and schedule in SCHEDULE_MATRICES:
        matrix = SCHEDULE_MATRICES[schedule]
    # Use specified matrix key from ci_matrix.json
    elif matrix_key:
        if matrix_key not in matrix_config:
            raise ValueError(f"Invalid matrix_key '{matrix_key}'. Available keys: {list(matrix_config.keys())}")
        matrix = matrix_config[matrix_key]
    # Default: use JSON-defined default matrix
    else:
        matrix = DEFAULT_MATRIX

    # Manual setup selection (workflow_dispatch --test-setup): run only the
    # lanes for that setup — the escape hatch for running a lane that PR
    # filtering or the merge-only exclusion keeps out of the default matrix.
    # An unknown setup name is a typo, so fail loudly instead of silently
    # running the full matrix.
    if test_setup:
        selected = [config for config in matrix if config.get("setup") == test_setup]
        if not selected:
            available = sorted({str(config.get("setup")) for config in matrix})
            raise ValueError(f"Unknown test setup '{test_setup}'. Available setups: {', '.join(available)}")
        matrix = selected

    # For PRs with changed files, filter to only relevant provider tests
    if changed_files is not None:
        if changed_files and all(_is_noop_file(f) for f in changed_files):
            print("Docs-only diff; emitting no-op matrix lane", file=sys.stderr)
            return json.dumps({"include": [dict(NOOP_MATRIX_CONFIG)]})
        setups = _setups_from_changed_files(changed_files)
        if setups is not None:
            filtered = _filter_matrix_by_setups(matrix, setups)
            if filtered:
                matrix = filtered
                print(
                    f"Filtered matrix to {len(matrix)} config(s) based on changed files: {', '.join(sorted(setups))}",
                    file=sys.stderr,
                )
            else:
                print("No matching configs after filtering, using full matrix", file=sys.stderr)

    # Merge-only lanes (flagged in ci_matrix.json) run on merge groups,
    # pushes, and schedules — never on pull_request runs, keeping the
    # PR-side matrix lean. The workflow_dispatch escape hatch is unaffected:
    # a dispatch is not a pull_request event.
    if event_name == "pull_request":
        kept = [config for config in matrix if not config.get("merge_only")]
        if not kept:
            raise ValueError("Merge-only exclusion emptied the matrix; check the merge_only flags in ci_matrix.json")
        matrix = kept

    # GitHub Actions expects {"include": [...]} format
    return json.dumps({"include": matrix})


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate CI test matrix")
    parser.add_argument("--schedule", default="", help="GitHub schedule cron string")
    parser.add_argument("--test-setup", default="", help="Manual test setup input")
    parser.add_argument("--matrix-key", default="default", help="Matrix configuration key from ci_matrix.json")
    parser.add_argument(
        "--changed-files-file",
        default="",
        help="Path to a file with one changed file path per line",
    )
    parser.add_argument(
        "--event-name",
        default="",
        help="GitHub event name; merge-only lanes are excluded on pull_request runs",
    )

    args = parser.parse_args()

    changed = None
    if args.changed_files_file:
        changed_file = Path(args.changed_files_file)
        if changed_file.is_file():
            changed = [line.strip() for line in changed_file.read_text().splitlines() if line.strip()] or None
    print(generate_matrix(args.schedule, args.test_setup, args.matrix_key, changed, args.event_name))
