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


def test_compare_includes_default_and_nested_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("pandas")
    pytest.importorskip("tabulate")
    from benchmarking.rag import compare_results

    runs = {
        "multihop": {"f1": 0.4, "search_mode": "default", "majority_baseline_f1": 0.5},
        "multihop/hybrid": {"f1": 0.8, "search_mode": "hybrid", "majority_baseline_f1": 0.5},
        "multihop/keyword/contextual": {"f1": 0.6},
        "beir/scifact": {"ndcg_cut_10": 0.2},
        "beir/scifact/vector": {"ndcg_cut_10": 0.3},
    }
    for name, metrics in runs.items():
        result_dir = tmp_path / "ogx" / name
        result_dir.mkdir(parents=True, exist_ok=True)
        (result_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    monkeypatch.setattr(compare_results, "RESULTS_DIR", tmp_path)

    result = CliRunner().invoke(compare_results.main, ["--format", "json"])

    assert result.exit_code == 0, result.output
    assert [
        (row["Benchmark"], row["Dataset"], row["Search Mode"], row["Beats baseline?"])
        for row in json.loads(result.output)
    ] == [
        ("beir", "scifact", "default", None),
        ("beir", "scifact", "vector", None),
        ("multihop", "-", "default", "NO"),
        ("multihop", "-", "hybrid", "Yes"),
        ("multihop", "-", "keyword", None),
    ]
