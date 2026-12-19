#!/usr/bin/env python3
# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Pre-commit hook to enforce a maximum line count per Python file.

Prevents files from growing beyond 1000 lines. Generated files, vendored
specs, and test files are excluded.
"""

import sys
from pathlib import Path

MAX_LINES = 1000

EXCLUDE_PATTERNS = [
    "docs/static/",
    "client-sdks/spec/",
    # Test files are exempt from the line limit as a class: pytest suites
    # grow by adding cases, so per-file grandfathering was pure churn.
    "tests/",
]

# Pre-existing large source files that haven't been split yet.
# Remove entries from this list as files get refactored.
GRANDFATHERED_FILES = {
    "scripts/openapi_generator/schema_transforms.py",
    "src/ogx/cli/stack/lets_go.py",
    "src/ogx/core/library_client.py",
    "src/ogx/providers/inline/responses/builtin/responses/openai_responses.py",
    "src/ogx/providers/inline/responses/builtin/responses/streaming.py",
    "src/ogx/providers/utils/memory/openai_vector_store_mixin.py",
    "src/ogx/providers/registry/vector_io.py",
    "src/ogx/providers/remote/vector_io/pgvector/pgvector.py",  # 1000+ lines after type fixes
    "src/ogx/testing/api_recorder.py",
    "src/ogx_api/__init__.py",
    "src/ogx_api/openai_responses.py",
    "src/ogx_api/inference/models.py",
    "src/ogx/providers/remote/inference/vertexai/vertexai.py",  # 1006 lines
}


def main() -> int:
    failures: list[tuple[str, int]] = []

    for path_str in sys.argv[1:]:
        path = Path(path_str)
        if not path.suffix == ".py":
            continue
        if any(pattern in path_str for pattern in EXCLUDE_PATTERNS):
            continue
        if path_str in GRANDFATHERED_FILES:
            continue
        try:
            line_count = sum(1 for _ in path.open())
        except OSError:
            continue
        if line_count > MAX_LINES:
            failures.append((path_str, line_count))

    if failures:
        for path_str, count in sorted(failures):
            print(f"::error file={path_str}::{path_str} exceeds {MAX_LINES} lines ({count} lines)")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
