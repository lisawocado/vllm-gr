# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""The MiniOneRec accuracy gate fails on every miss and passes at its floor."""

from typing import Any

import pytest

from benchmarks.minionerec import upstream
from tests.e2e.minionerec_accuracy_gate import REPLAY_OBSERVED, gate_failures, summarize
from tests.helpers.baseline import get_baseline_path, read_baseline

pytestmark = [pytest.mark.l1, pytest.mark.cpu_test]

EXPECTED = {
    "rows": 2,
    "prompts_digest": "sha256:p",
    "evaluate_py": {"HR@10": 0.5, "NDCG@10": 0.25},
}


def passing(**changes: Any) -> dict[str, Any]:
    summary = {
        "rows": 2,
        "prompts_digest": "sha256:p",
        "invalid_sids": 0,
        "min_unique_beams": 50,
        "graph_mode": REPLAY_OBSERVED,
        "metrics": {"HR@10": 0.495, "NDCG@10": 0.245},
    }
    return summary | changes


def test_summarize_scores_records_as_calc_py() -> None:
    filler = [f"<x_{i}><x_{i}><x_{i}>" for i in range(50)]
    valid: dict[str, Any] = {"invalid": 0, "unique": 50}
    records = [
        {"output": "<a_1><b_1><c_1>\n", "predict": ["<a_1><b_1><c_1>", *filler[1:]], **valid},
        {"output": "<a_2><b_2><c_2>\n", "predict": filler, **valid},
    ]
    summary = summarize(
        records,
        {"category": "Office_Products", "digests": {"prompts": "sha256:p"}},
        {"graph_mode": REPLAY_OBSERVED},
    )
    assert summary["rows"] == 2 and summary["prompts_digest"] == "sha256:p"
    assert summary["metrics"]["HR@1"] == summary["metrics"]["HR@10"] == 0.5
    assert summary["metrics"]["NDCG@10"] == 0.5


def test_a_run_at_the_floor_passes() -> None:
    assert gate_failures(passing(), EXPECTED, margin_pt=0.5) == []


@pytest.mark.parametrize(  # type: ignore[misc]
    "changes,reason",
    [
        ({"metrics": {"HR@10": 0.4949, "NDCG@10": 0.25}}, "HR@10 0.4949 is below 0.4950"),
        ({"metrics": {"HR@10": 0.5, "NDCG@10": 0.2449}}, "NDCG@10 0.2449 is below 0.2450"),
        ({"rows": 1}, "rows 1 differs"),
        ({"prompts_digest": "sha256:q"}, "prompts_digest 'sha256:q' differs"),
        ({"invalid_sids": 3}, "3 predicted SIDs are not in the catalog"),
        ({"min_unique_beams": 49}, "49 distinct beams"),
        ({"graph_mode": "graphs enabled, replay not observed"}, "replay not observed"),
    ],
)
def test_each_miss_fails_with_its_reason(changes: dict[str, Any], reason: str) -> None:
    (failure,) = gate_failures(passing(**changes), EXPECTED, margin_pt=0.5)
    assert reason in failure


def test_the_baseline_covers_every_category_at_k10() -> None:
    baseline = read_baseline(get_baseline_path("minionerec_accuracy.json"))
    assert baseline["inputs"] == {
        "minionerec_commit": upstream.MINIONEREC_COMMIT,
        "hf_repo": upstream.HF_REPO,
        "hf_revision": upstream.HF_REVISION,
    }
    assert set(baseline["categories"]) == set(upstream.CATEGORIES)
    for entry in baseline["categories"].values():
        assert set(entry["evaluate_py"]) == {"HR@10", "NDCG@10"}
