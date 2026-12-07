"""Task 6: dataset + scoring checks (torch ki zaroorat nahi). Docker image mein finetune/ nahi hai -> skip."""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if not (ROOT / "finetune" / "common.py").exists() or not (ROOT / "data" / "finetune" / "train.jsonl").exists():
    pytest.skip("finetune/ not present (API image)", allow_module_level=True)
sys.path.insert(0, str(ROOT / "finetune"))

from common import load, messages, parse, score, target  # noqa: E402

from app.extraction.schemas import Invoice, invoice_rules  # noqa: E402


def test_splits_sizes_and_labels_valid():
    sizes = {s: len(load(s)) for s in ("train", "val", "test_synth", "test_real")}
    assert sizes == {"train": 400, "val": 40, "test_synth": 40, "test_real": 10}
    for split in ("train", "val", "test_synth"):
        for row in load(split):
            assert not invoice_rules(Invoice.model_validate(row["label"])), row["id"]


def test_no_overlap_between_train_and_tests():
    key = lambda r: (r["label"]["vendor_name"], r["label"]["invoice_number"], r["label"]["total"])  # noqa: E731
    train = {key(r) for r in load("train")}
    assert not train & {key(r) for r in load("test_synth")}
    assert not train & {key(r) for r in load("test_real")}
    assert {r["family"] for r in load("test_real")} == {"task4"}      # real layouts training mein nahi


def test_non_inr_documents_print_their_currency():
    """gpt-oss reference run ne pakda: USD invoice pe currency hi nahi chhapi thi -> label tay nahi ho sakta."""
    for row in load("train") + load("test_synth"):
        cur = row["label"]["currency"]
        if cur != "INR":
            assert any(m in row["text"] for m in {"USD": ("USD", "$"), "EUR": ("EUR",), "GBP": ("GBP",)}[cur]), row["id"]


def test_prompts_and_target_roundtrip():
    row = load("train", 1)[0]
    base, ft = messages(row["text"], "base"), messages(row["text"], "ft")
    assert "JSON schema" in base[0]["content"] and len(ft[0]["content"]) < len(base[0]["content"]) / 3
    assert json.loads(target(row["label"])) == row["label"]
    assert score(row, target(row["label"]))["all_correct"]


def test_parse_outcomes():
    row = load("test_real")[6]                       # inv07: document ka total khud galat
    good = target(row["label"])
    assert parse("```json\n" + good + "\n```")[0] == "rule_error"   # schema valid, rules fail = sahi pakda
    assert parse("Sure! Here is the JSON: " + good)[0] == "rule_error"
    assert parse('{"vendor_name": "x"')[0] == "invalid_json"
    out, data, errs = parse('{"vendor_name": "x", "total": 5}')
    assert out == "schema_error" and data["vendor_name"] == "x"
    assert score(row, "garbage")["fields_correct"] < 4
