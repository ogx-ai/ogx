# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import json
from pathlib import Path

import pytest
from click.testing import CliRunner


@pytest.mark.parametrize(
    ("score", "baseline", "expected"),
    [
        (1, 0.5, "Yes"),
        (0.5, 0.5, "NO"),
        (0.50001, 0.5, "Yes"),
        (0.25, 0.5, "NO"),
        (0.5, None, None),
    ],
)
def test_compare_multihop_to_majority_baseline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    score: int | float,
    baseline: float | None,
    expected: str | None,
) -> None:
    pytest.importorskip("pandas")
    pytest.importorskip("tabulate")
    from benchmarking.rag import compare_results

    result_dir = tmp_path / "ogx" / "multihop"
    result_dir.mkdir(parents=True)
    metrics = {"f1": score}
    if baseline is not None:
        metrics["majority_baseline_f1"] = baseline
    (result_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    monkeypatch.setattr(compare_results, "RESULTS_DIR", tmp_path)

    result = CliRunner().invoke(compare_results.main, ["--format", "json"])

    assert result.exit_code == 0, result.output
    (row,) = json.loads(result.output)
    assert row.get("Beats baseline?") == expected
