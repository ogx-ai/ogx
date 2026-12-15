# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Guard on the directory layout of tests/integration.

Suites select tests by listing roots, and nothing derives those roots from the
directory tree. A new directory therefore belongs to no suite until someone adds
it, and this test is what makes that omission visible.
"""

from pathlib import Path

from tests.integration.suites import SUITE_DEFINITIONS, SUPPORT_DIRS

INTEGRATION_DIR = Path(__file__).resolve().parents[1] / "integration"


def test_every_integration_directory_is_a_suite_root_or_declared_support():
    present = {p.name for p in INTEGRATION_DIR.iterdir() if p.is_dir() and not p.name.startswith((".", "__"))}
    rooted = {
        Path(root.split("::")[0]).relative_to("tests/integration").parts[0]
        for suite in SUITE_DEFINITIONS.values()
        for root in suite.roots
    }
    assert not rooted & SUPPORT_DIRS, f"listed both as a suite root and as support: {sorted(rooted & SUPPORT_DIRS)}"
    assert present == rooted | SUPPORT_DIRS, (
        f"in no suite and not declared as support: {sorted(present - rooted - SUPPORT_DIRS)}; "
        f"listed in suites.py but missing on disk: {sorted((rooted | SUPPORT_DIRS) - present)}"
    )
