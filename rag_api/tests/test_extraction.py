"""Task 4: extraction retry/fallback logic (offline, scripted fake LLM) + API endpoints."""
import asyncio
import copy
import json

import pytest

from app.extraction.extractor import Extractor
from app.extraction.fallback import invoice_fallback
from app.extraction.schemas import Invoice, invoice_rules
from evaluation.extraction_metrics import score_invoice
from tests.helpers import make_pdf, new_key, upload, wait_job, ws_name

GOOD = {
    "vendor_name": "Sharma Office Supplies Pvt. Ltd.", "vendor_gstin": "27AAFCS1234K1Z5",
    "buyer_name": "Infotech Solutions LLP", "invoice_number": "SOS/2025-26/0147",
    "invoice_date": "2026-03-05", "due_date": "2026-04-04", "currency": "INR",
    "line_items": [{"description": "A4 Paper Ream", "quantity": 10, "unit_price": 285.0, "amount": 2850.0},
                   {"description": "Stapler", "quantity": 4, "unit_price": 450.0, "amount": 1800.0}],
    "subtotal": 4650.0, "discount": 0.0, "tax_total": 837.0, "total": 5487.0,
}
TEXT = """Sharma Office Supplies Pvt. Ltd.        TAX INVOICE
GSTIN: 27AAFCS1234K1Z5
Bill To: Infotech Solutions LLP         Invoice No.: SOS/2025-26/0147
GSTIN: 27AAGFI5678M1Z2                  Invoice Date: 05/03/2026
                                        Grand Total (Rs.)              5,487.00"""


def with_(**changes):
    d = copy.deepcopy(GOOD)
    d.update(changes)
    return d


class FakeLLM:
    """Har call pe script ka agla item: dict -> JSON, str -> raw text, Exception -> raise."""
    name = "fake"

    def __init__(self, *script):
        self.script, self.calls = list(script), []

    async def complete(self, messages, schema, effort):
        self.calls.append({"messages": copy.deepcopy(messages), "schema": schema, "effort": effort})
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return json.dumps(item) if isinstance(item, dict) else item


def run(llm, **kw):
    return asyncio.run(Extractor(llm, **kw).extract(TEXT, "invoice"))


# ------------------------------------------------------------------ happy path
def test_valid_first_try():
    llm = FakeLLM(GOOD)
    res = run(llm)
    assert res.status == "ok" and res.method == "llm" and len(res.attempts) == 1
    assert res.data["total"] == 5487.0 and res.data["invoice_date"] == "2026-03-05"
    assert llm.calls[0]["schema"]["title"] == "Invoice"          # guided decoding ko schema gaya
    assert "<document>" in llm.calls[0]["messages"][1]["content"]


def test_markdown_fenced_json_is_accepted():
    res = run(FakeLLM("```json\n" + json.dumps(GOOD) + "\n```"))
    assert res.status == "ok"


# ------------------------------------------------------------------ retry with errors
def test_invalid_json_then_retry_succeeds():
    llm = FakeLLM('{"vendor_name": "Sharma", "total": ', GOOD)
    res = run(llm)
    assert res.status == "ok_after_retry"
    assert [a.outcome for a in res.attempts] == ["invalid_json", "valid"]
    feedback = llm.calls[1]["messages"][-1]["content"]
    assert "not valid JSON" in feedback                            # error model ko wapas gaya
    assert llm.calls[1]["messages"][-2]["role"] == "assistant"     # uska galat output bhi context mein


def test_schema_error_is_fed_back_by_field_name():
    llm = FakeLLM(with_(vendor_gstin="27AAFCS1234K", invoice_date="05/03/2026"), GOOD)
    res = run(llm)
    assert res.status == "ok_after_retry"
    feedback = llm.calls[1]["messages"][-1]["content"]
    assert "vendor_gstin" in feedback and "invoice_date" in feedback


def test_hallucinated_extra_field_is_rejected():
    res = run(FakeLLM(with_(payment_status="paid"), GOOD))
    assert res.attempts[0].outcome == "schema_error" and res.status == "ok_after_retry"


def test_model_misread_fixed_by_retry():
    llm = FakeLLM(with_(total=5847.0), GOOD)                       # digits ulte padhe
    res = run(llm)
    assert res.status == "ok_after_retry"
    assert "total is 5847.0" in llm.calls[1]["messages"][-1]["content"]


def test_last_attempt_escalates_reasoning_effort():
    llm = FakeLLM("nope", "nope", GOOD)
    run(llm)
    assert [c["effort"] for c in llm.calls] == ["low", "low", "medium"]


# ------------------------------------------------------------------ document itself wrong
def test_inconsistent_document_needs_review_and_stops_early():
    """inv07 jaisa: printed total galat. Model har baar wahi deta hai -> 2nd attempt pe ruk jao."""
    bad = with_(total=5587.0)
    llm = FakeLLM(bad, bad, bad)
    res = run(llm)
    assert res.status == "needs_review" and len(llm.calls) == 2    # teesra (mehenga) call nahi hua
    assert res.data["total"] == 5587.0                             # printed value, "theek" nahi ki
    assert any("but total is 5587.0" in e for e in res.errors)


def test_rule_tolerance_is_rounding_not_mistakes():
    assert invoice_rules(Invoice.model_validate(with_(total=5487.4))) == []     # paise rounding
    assert invoice_rules(Invoice.model_validate(with_(total=5587.0))) != []     # 100 ki galti


# ------------------------------------------------------------------ fallback
def test_llm_down_falls_back_to_regex():
    llm = FakeLLM(ConnectionError("down"), ConnectionError("down"), ConnectionError("down"))
    res = run(llm)
    assert res.status == "fallback" and res.method == "regex"
    assert res.data == {"invoice_number": "SOS/2025-26/0147", "invoice_date": "2026-03-05",
                        "vendor_gstin": "27AAFCS1234K1Z5", "total": 5487.0}
    assert all(a.outcome == "llm_error" for a in res.attempts)


def test_all_attempts_invalid_falls_back():
    res = run(FakeLLM("x", "y", "z"))
    assert res.status == "fallback" and len(res.attempts) == 3


def test_no_llm_and_nothing_found_is_failed():
    res = asyncio.run(Extractor(None).extract("hello world", "invoice"))
    assert res.status == "failed" and res.data is None


def test_fallback_skips_buyer_gstin_printed_first():
    text = "BILL TO\nZenith Hospitals\nGSTIN 24AAACZ1111B1Z4\nInvoice: ME/2026/0458\nIssued by MedEquip GSTIN 24AADFM3456H1Z9"
    assert invoice_fallback(text)["vendor_gstin"] == "24AADFM3456H1Z9"


# ------------------------------------------------------------------ scoring
def test_scoring_rules():
    sc = score_invoice(GOOD, with_(vendor_name="SHARMA OFFICE SUPPLIES PVT LTD"))
    assert sc["all_correct"]                                       # case/punctuation ignore
    sc = score_invoice(with_(due_date=None), GOOD)
    assert sc["wrong"] == ["due_date"]                             # label null, model ne bhara = galat
    sc = score_invoice(GOOD, with_(line_items=GOOD["line_items"][:1]))
    assert (sc["items_correct"], sc["items_total"]) == (1, 2)


# ------------------------------------------------------------------ API
@pytest.fixture
def fake_extractor(monkeypatch):
    import app.main as main
    llm = FakeLLM(*[GOOD] * 10)
    monkeypatch.setattr(main, "get_extractor", lambda: Extractor(llm))
    return llm


def test_extract_endpoint(client, tmp_path, fake_extractor):
    auth = new_key(client, ws_name())
    pdf = make_pdf(tmp_path / "inv.pdf", "TAX INVOICE No. SOS/2025-26/0147 Grand Total 5,487.00")
    with open(pdf, "rb") as f:
        assert client.post("/extract", files={"file": ("inv.pdf", f)}).status_code == 401
    with open(pdf, "rb") as f:
        r = client.post("/extract", headers=auth, files={"file": ("inv.pdf", f, "application/pdf")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["status"] == "ok" and body["data"]["invoice_number"] == "SOS/2025-26/0147"
    assert "SOS/2025-26/0147" in fake_extractor.calls[0]["messages"][1]["content"]   # PDF text pahuncha
    with open(pdf, "rb") as f:
        bad = client.post("/extract", headers=auth, data={"doc_type": "passport"},
                          files={"file": ("inv.pdf", f, "application/pdf")})
    assert bad.status_code == 422
    txt = tmp_path / "a.txt"
    txt.write_text("hi")
    with open(txt, "rb") as f:
        assert client.post("/extract", headers=auth, files={"file": ("a.txt", f)}).status_code == 415
    assert 'rag_extractions_total{doc_type="invoice",status="ok"}' in client.get("/metrics").text


def test_extract_uploaded_document_is_workspace_scoped(client, tmp_path, fake_extractor):
    a, b = new_key(client, ws_name()), new_key(client, ws_name())
    res = upload(client, a, make_pdf(tmp_path / "x.pdf", "Invoice No. A-1 Total 10.00"))
    wait_job(client, a, res["job_id"])
    assert client.post(f"/documents/{res['document_id']}/extract", headers=b).status_code == 404
    r = client.post(f"/documents/{res['document_id']}/extract", headers=a)
    assert r.status_code == 200 and r.json()["status"] == "ok"
