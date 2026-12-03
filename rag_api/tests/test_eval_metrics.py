import json
from pathlib import Path

from evaluation.metrics import (first_relevant_rank, hit_at_k, is_relevant, mean,
                                reciprocal_rank)


def test_hit_and_mrr():
    assert hit_at_k([False, False, True], 5) == 1.0
    assert hit_at_k([False, False, True], 2) == 0.0
    assert reciprocal_rank([True, False], 5) == 1.0
    assert reciprocal_rank([False, True, True], 5) == 0.5     # PEHLA relevant hi count hota hai
    assert reciprocal_rank([False] * 5 + [True], 5) == 0.0    # k ke bahar = miss
    assert first_relevant_rank([False, False]) is None
    # MRR = 3 sawaalon ka average: rank 1, rank 4, miss -> (1 + 0.25 + 0) / 3
    assert abs(mean([1.0, 0.25, 0.0]) - 0.41666) < 1e-4


def test_mean_skips_none():
    assert mean([1.0, None, 0.0]) == 0.5
    assert mean([None]) is None


def test_relevance_needs_file_and_evidence():
    text = "Employees receive 24 days  of paid\nannual leave."
    assert is_relevant("leave.pdf", text, "leave.pdf", "24 days of PAID annual leave")
    assert not is_relevant("other.pdf", text, "leave.pdf", "24 days")      # galat file
    assert not is_relevant("leave.pdf", text, "leave.pdf", "30 days")      # evidence nahi


def test_golden_set_shape():
    path = Path(__file__).resolve().parent.parent / "data" / "eval" / "golden_set.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert len(rows) >= 50
    assert len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        assert r["question"] and r["reference_answer"]
        assert r["source"]["filename"].endswith(".pdf") and r["source"]["evidence"]
