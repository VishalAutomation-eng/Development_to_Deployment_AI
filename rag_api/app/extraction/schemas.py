"""Task 4: extraction schemas. Validation do level pe hoti hai:

1. Schema (hard): types, required fields, formats (date, GSTIN, currency code).
   Fail = model ka output use hi nahi ho sakta -> error ke saath retry.
2. Business rules (soft, `check_rules`): arithmetic jo document par sach honi chahiye
   (qty x rate = amount, items ka jod = subtotal, subtotal - discount + tax = total).
   Fail = ya to model ne galat padha (retry se theek hota hai), ya DOCUMENT khud galat hai
   (vendor ki galti). Retries ke baad bhi fail -> data lautao, par `needs_review` mark karke.
   Asli invoices mein galtiyan hoti hain; unhe chupchaap "theek" kar dena sabse bura result hai.

Naya document type = ek schema class + rules function + registry entry (neeche DOC_TYPES).
"""
import re
from dataclasses import dataclass
from datetime import date
from typing import Callable

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .fallback import invoice_fallback

# 15 chars: 2 state code + PAN (5 letters, 4 digits, 1 letter) + entity no. + 'Z' + checksum
GSTIN_RE = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")


class LineItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    description: str = Field(min_length=1, description="Item or service description as printed")
    quantity: float = Field(gt=0, description="Quantity, hours or units. 1 if the line has no quantity")
    unit_price: float = Field(ge=0, description="Price per unit before tax")
    amount: float = Field(description="Line amount before tax, as printed")


class Invoice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    vendor_name: str = Field(min_length=2, description="Seller / supplier that ISSUED the invoice (not the buyer). "
                             "Legal name only, without address")
    vendor_gstin: str | None = Field(None, description="Seller's 15-character GSTIN, null if not printed")
    buyer_name: str | None = Field(None, description="Customer billed (Bill To): name only, without address, "
                                   "null if not printed")
    invoice_number: str = Field(min_length=1, description="Invoice number exactly as printed")
    invoice_date: date = Field(description="Invoice date, ISO YYYY-MM-DD")
    due_date: date | None = Field(None, description="Payment due date, ISO YYYY-MM-DD, null if not printed")
    currency: str = Field(description="ISO 4217 code, e.g. INR, USD, EUR")
    line_items: list[LineItem] = Field(min_length=1)
    subtotal: float = Field(description="Sum of line amounts before discount and tax")
    discount: float = Field(0, ge=0, description="Total discount amount, 0 if none")
    tax_total: float = Field(0, ge=0, description="All taxes combined (CGST+SGST+IGST, VAT, sales tax), 0 if none")
    total: float = Field(description="Grand total of the invoice (not balance due after advance payments)")

    @field_validator("vendor_gstin")
    @classmethod
    def gstin_format(cls, v: str | None) -> str | None:
        if v is None:
            return v
        v = v.replace(" ", "").upper()
        if not GSTIN_RE.match(v):
            raise ValueError("GSTIN must be 15 characters like 27AABCU9603R1ZM (or null if not printed)")
        return v

    @field_validator("currency")
    @classmethod
    def currency_code(cls, v: str) -> str:
        v = v.strip().upper()
        if not re.fullmatch(r"[A-Z]{3}", v):
            raise ValueError("currency must be a 3-letter ISO 4217 code such as INR, USD or EUR")
        return v


def _close(a: float, b: float) -> bool:
    """Paise/cents ki rounding chalegi: 1 unit ya 0.01%, jo bada ho. (Pehle 0.5% tha: 35,264 pe
    176 ki chhoot, aur inv07 ki 100 ki galti chhup gayi. Tolerance = sirf rounding, galti nahi.)"""
    return abs(a - b) <= max(1.0, 0.0001 * abs(b))


def invoice_rules(inv: Invoice) -> list[str]:
    errs = []
    for i, it in enumerate(inv.line_items, 1):
        if not _close(it.quantity * it.unit_price, it.amount):
            errs.append(f"line_items[{i}]: quantity {it.quantity} x unit_price {it.unit_price} "
                        f"= {it.quantity * it.unit_price:.2f}, but amount is {it.amount}")
    items = sum(it.amount for it in inv.line_items)
    if not _close(items, inv.subtotal):
        errs.append(f"sum of line_items amounts is {items:.2f}, but subtotal is {inv.subtotal}")
    expect = inv.subtotal - inv.discount + inv.tax_total
    if not _close(expect, inv.total):
        errs.append(f"subtotal - discount + tax_total = {expect:.2f}, but total is {inv.total}")
    if inv.due_date and inv.due_date < inv.invoice_date:
        errs.append(f"due_date {inv.due_date} is before invoice_date {inv.invoice_date}")
    return errs


INVOICE_GUIDE = """Rules for invoices:
- vendor = the business that issued the invoice (letterhead, "From", seller). The "Bill To" party is the buyer.
- Names are names only: drop the street, city or PIN that may follow on the same line.
- Dates: Indian/European documents write DD/MM/YYYY (05/03/2026 = 5 March 2026). Output ISO YYYY-MM-DD.
- Amounts: output plain numbers. Indian grouping 1,23,456.50 = 123456.50; European 1.234,50 = 1234.50.
- tax_total = every tax line added together (CGST + SGST, or IGST, or VAT, or sales tax).
- total = the invoice grand total. Advance payments and "balance due" do not change it.
- A line without a quantity column (a fixed fee) has quantity 1 and unit_price = amount.
- Copy numbers exactly as printed, even if the document's own arithmetic looks wrong."""


@dataclass(frozen=True)
class DocType:
    name: str
    model: type[BaseModel]
    rules: Callable[[BaseModel], list[str]]
    guide: str
    fallback: Callable[[str], dict] | None = None   # regex: LLM fail ho tab core fields


DOC_TYPES: dict[str, DocType] = {
    "invoice": DocType("invoice", Invoice, invoice_rules, INVOICE_GUIDE, invoice_fallback),
}
