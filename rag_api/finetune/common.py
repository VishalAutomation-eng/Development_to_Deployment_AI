"""Task 6: prompts + scoring, shared by train / evaluate / reference (sab ek hi niyam se naape jaayein).

Do prompt modes:
  base  = Task 4 ka production prompt: rules (INVOICE_GUIDE) + poora JSON schema. Base model ko format
          prompt se samjhana padta hai ("base + prompt").
  ft    = chhota prompt: sirf key list. Fine-tuned model ne format training se seekha hai.
          (Training bhi isi prompt pe hoti hai.)

Scoring = Task 4 ka `score_invoice` (field-level, rules pehle se tay) + Pydantic schema + business rules.
Single attempt, koi retry / guided decoding nahi: yahan MODEL ki apni kaabiliyat naap rahe hain.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pydantic import ValidationError  # noqa: E402

from app.extraction.extractor import SYSTEM as TASK4_SYSTEM  # noqa: E402
from app.extraction.schemas import INVOICE_GUIDE, Invoice, invoice_rules  # noqa: E402
from evaluation.extraction_metrics import HEADER_FIELDS, score_invoice  # noqa: E402

DATA = ROOT / "data" / "finetune"

FT_SYSTEM = ("Extract the invoice as one JSON object with keys: vendor_name, vendor_gstin, buyer_name, "
             "invoice_number, invoice_date, due_date, currency, line_items (description, quantity, unit_price, "
             "amount), subtotal, discount, tax_total, total. Dates YYYY-MM-DD, amounts as numbers, null if not "
             "printed. Output only JSON.")


def load(split: str, limit: int | None = None) -> list[dict]:
    rows = [json.loads(line) for line in open(DATA / f"{split}.jsonl")]
    return rows[:limit] if limit else rows


def messages(text: str, mode: str) -> list[dict]:
    if mode == "base":
        system = TASK4_SYSTEM.format(guide=INVOICE_GUIDE, schema=json.dumps(Invoice.model_json_schema()))
    elif mode == "ft":
        system = FT_SYSTEM
    else:
        raise ValueError(mode)
    return [{"role": "system", "content": system}, {"role": "user", "content": f"<document>\n{text}\n</document>"}]


def target(label: dict) -> str:
    """Training target: compact JSON, schema ka key order. Wahi jo model ko generate karna hai."""
    return json.dumps(Invoice.model_validate(label).model_dump(mode="json"), ensure_ascii=False)


def parse(raw: str) -> tuple[str, dict | None, list[str]]:
    """-> (outcome, data, errors). outcome: valid | rule_error | schema_error | invalid_json."""
    s = raw.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", s, re.S)
    if m:
        s = m[1].strip()
    if not s.startswith("{") and "{" in s:              # model ne JSON se pehle kuch likha
        s = s[s.index("{"): s.rindex("}") + 1] if "}" in s else s
    try:
        data = json.loads(s)
    except json.JSONDecodeError as e:
        return "invalid_json", None, [e.msg]
    if not isinstance(data, dict):
        return "invalid_json", None, ["not an object"]
    try:
        obj = Invoice.model_validate(data)
    except ValidationError as e:
        # schema fail: phir bhi jo fields sahi hain unhe score karo (raw dict se)
        return "schema_error", data, [f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()[:5]]
    errs = invoice_rules(obj)
    return ("rule_error" if errs else "valid"), obj.model_dump(mode="json"), errs


def score(row: dict, raw: str) -> dict:
    outcome, data, errors = parse(raw)
    sc = score_invoice(row["label"], data if isinstance(data, dict) else None)
    return {"id": row["id"], "outcome": outcome, "errors": errors, **{k: sc[k] for k in
            ("fields_correct", "fields_total", "items_correct", "items_total", "all_correct", "wrong")},
            "raw": raw}


def summarize(results: list[dict]) -> dict:
    n = len(results)
    return {
        "docs": n,
        "valid_json": sum(r["outcome"] != "invalid_json" for r in results) / n,
        "schema_valid": sum(r["outcome"] in ("valid", "rule_error") for r in results) / n,
        "rules_pass": sum(r["outcome"] == "valid" for r in results) / n,
        "field_accuracy": sum(r["fields_correct"] for r in results) / sum(r["fields_total"] for r in results),
        "line_item_accuracy": sum(r["items_correct"] for r in results) / max(1, sum(r["items_total"] for r in results)),
        "docs_fully_correct": sum(r["all_correct"] for r in results) / n,
        "wrong_fields": {f: sum(f in r["wrong"] for r in results) for f in HEADER_FIELDS},
    }
