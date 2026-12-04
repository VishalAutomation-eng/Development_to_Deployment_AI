"""Task 4: extracted invoice vs ground truth, field by field.

Scoring rules (pehle se tay, results dekhne se pehle):
  * strings (vendor/buyer name): case, spaces aur punctuation ignore ("Pvt. Ltd." == "Pvt Ltd").
    Lekin shabd alag = galat ("Infotech" vs "Infotech Solutions LLP" galat).
  * invoice_number, GSTIN, currency: exact (sirf bahar ki spaces ignore). Ek character galat = galat.
  * dates: exact ISO date.
  * amounts: |diff| <= 0.01.
  * null vs null = sahi. Label null + model ne kuch bhara = galat (hallucination).
  * line items: index se pair; ek item tab sahi jab description + quantity + unit_price + amount
    chaaron sahi hon. Count alag ho to extra/missing items galat gine jaate hain.
"""
import re
from typing import Any

HEADER_FIELDS = ["vendor_name", "vendor_gstin", "buyer_name", "invoice_number", "invoice_date",
                 "due_date", "currency", "subtotal", "discount", "tax_total", "total"]
FUZZY = {"vendor_name", "buyer_name"}
NUMERIC = {"subtotal", "discount", "tax_total", "total"}


def _norm(s: Any) -> str:
    return re.sub(r"[^0-9a-z]", "", str(s).casefold())


def field_equal(name: str, truth: Any, got: Any) -> bool:
    if truth is None or got is None:
        if name in NUMERIC:     # discount/tax 0 vs missing: dono "kuch nahi"
            return (truth or 0) == (got or 0)
        return truth is None and got is None
    if name in NUMERIC or name in {"quantity", "unit_price", "amount"}:
        try:
            return abs(float(truth) - float(got)) <= 0.01
        except (TypeError, ValueError):
            return False
    if name in FUZZY or name == "description":
        return _norm(truth) == _norm(got)
    return str(truth).strip() == str(got).strip()


def score_invoice(truth: dict, got: dict | None) -> dict:
    got = got or {}
    fields = {f: field_equal(f, truth.get(f), got.get(f)) for f in HEADER_FIELDS}
    t_items, g_items = truth["line_items"], got.get("line_items") or []
    items_ok = 0
    for i, t in enumerate(t_items):
        g = g_items[i] if i < len(g_items) and isinstance(g_items[i], dict) else {}
        items_ok += all(field_equal(k, t[k], g.get(k)) for k in ("description", "quantity", "unit_price", "amount"))
    n_items = max(len(t_items), len(g_items))
    return {
        "fields": fields,
        "fields_correct": sum(fields.values()),
        "fields_total": len(fields),
        "items_correct": items_ok,
        "items_total": n_items,
        "all_correct": all(fields.values()) and items_ok == n_items,
        "wrong": [f for f, ok in fields.items() if not ok],
    }
