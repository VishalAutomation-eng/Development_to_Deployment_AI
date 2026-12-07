"""Task 6: fine-tuning data. Random invoices (4 layout families) -> PDF -> layout text -> (text, label JSON).

    python finetune/make_dataset.py          # -> data/finetune/{train,val,test_synth,test_real}.jsonl

Splits:
  train       400  random invoices (seed 1)
  val          40  random invoices (seed 2)  -> training ke dauran loss check
  test_synth   40  random invoices (seed 3)  -> SAME distribution as train (in-distribution)
  test_real    10  Task 4 ke haath se bane invoices (data/extraction/invoices): inke layouts training
                   mein KABHI nahi aate -> asli generalisation test (out-of-distribution layouts)

Har label Task 4 ke `Invoice` schema + business rules se validate hota hai (galat label = generator bug,
script ruk jaati hai). Text wahi `pdf_text()` (layout mode) jo production extraction use karta hai.
PDFs temp folder mein bante hain; git mein sirf jsonl.
"""
import json
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.extraction.pdftext import pdf_text  # noqa: E402
from app.extraction.schemas import Invoice, invoice_rules  # noqa: E402
from scripts.generate_invoices import (W, Pdf, d_dmon, d_dmy, d_us, euro, indian,  # noqa: E402
                                       western)
from scripts.generate_invoices import L as REAL_LABELS  # noqa: E402

OUT = ROOT / "data" / "finetune"
REAL_DIR = ROOT / "data" / "extraction" / "invoices"

VENDORS_IN = ["Shree Ganesh Traders", "Patel Hardware Mart", "Nilgiri Packaging Pvt. Ltd.", "Sai Krupa Enterprises",
              "Deccan Office Solutions", "Vardhman Textiles Ltd.", "Rathi Steel Works", "Konark Printers",
              "Malabar Spice Exports", "Gupta Medical Agencies", "Bharat Lab Instruments", "Sundaram Auto Parts LLP",
              "Pune Tech Rentals", "Himalaya Water Systems", "Lotus Interiors Pvt. Ltd."]
VENDORS_W = ["Oakridge Supply Co.", "Bluefin Analytics LLC", "Maple & Stone Builders", "Northstar Freight Inc.",
             "Greenleaf Florists", "Pixelcraft Media Ltd.", "Harborview Legal LLP", "Summit IT Services",
             "Riverside Print Shop", "Copperline Electric Ltd."]
VENDORS_EU = ["Müller Bürotechnik GmbH", "Schmidt & Partner KG", "Bauer Logistik GmbH", "Atelier Laurent SARL",
              "Rossi Forniture S.r.l.", "Van Dijk Techniek B.V."]
BUYERS = ["Infosys Facilities Team", "Apex Hospitals", "Greenfield School Trust", "Orion Retail Pvt Ltd",
          "Blue Ocean Logistics", "Zenith Software LLP", "Sunrise Hotels", "Metro Clinics", "Crescent Builders",
          "Acme Corporation", "Globex Ltd.", "Initech GmbH", "Stark Industries", "Wayne Foods Inc.",
          "Nimbus Cloud Pvt Ltd", "Kalyan Jewellers Showroom"]
PRODUCTS = [("A4 Copier Paper Ream", 180, 420), ("Ink Cartridge Black", 650, 2400), ("Office Chair Ergonomic", 4200, 15800),
            ("LED Tube Light 20W", 160, 450), ("Network Cable Cat6 (box)", 5200, 9800), ("Hand Sanitizer 5L", 900, 1600),
            ("Packing Tape 2 inch", 35, 90), ("Corrugated Box Large", 28, 75), ("Steel Almirah", 9500, 18500),
            ("Water Purifier Service", 750, 1500), ("Laptop Bag", 900, 2600), ("Wireless Mouse", 450, 1400),
            ("Cotton Fabric (metre)", 120, 380), ("Safety Helmet", 260, 900), ("Spice Mix 1kg", 380, 950),
            ("Lab Glass Beaker 500ml", 140, 420), ("Brake Pad Set", 1100, 3200), ("Printer Toner", 2100, 5400)]
SERVICES = [("Consulting (hours)", 60, 220), ("Website maintenance", 300, 1500), ("Graphic design (hours)", 40, 120),
            ("Cloud hosting - monthly", 80, 600), ("Legal review (hours)", 150, 450), ("Equipment rental (days)", 90, 400),
            ("Training session", 500, 2500), ("Delivery charges", 20, 150)]


def rdate(r: random.Random) -> str:
    return f"2026-{r.randint(1, 11):02d}-{r.randint(1, 28):02d}"


def plus_days(iso: str, n: int) -> str:
    from datetime import date, timedelta
    return (date.fromisoformat(iso) + timedelta(days=n)).isoformat()


def make_label(r: random.Random, region: str, receipt: bool = False) -> tuple[dict, dict]:
    """label (jo chhapa hai) + meta (tax split, advance etc. sirf drawing ke liye)."""
    vendor = r.choice({"IN": VENDORS_IN, "US": VENDORS_W, "UK": VENDORS_W, "EU": VENDORS_EU}[region])
    currency = {"IN": "INR", "US": "USD", "UK": "GBP", "EU": "EUR"}[region]
    services = r.random() < 0.35 and not receipt
    pool = SERVICES if services else PRODUCTS
    scale = 1 if region == "IN" else (0.5 if services else 0.02)   # USD/EUR/GBP: services ~30-220/h
    rows = []
    for name, lo, hi in r.sample(pool, r.randint(1, 3) if receipt else r.randint(1, min(8, len(pool)))):
        qty = r.choice([0.5, 1.5, 2.5, 7.5]) if services and r.random() < 0.3 else r.randint(1, 3 if receipt else 40)
        price = round(r.uniform(lo, hi) * scale, 2) if scale != 1 else float(r.randint(lo, hi))
        rows.append({"description": name, "quantity": qty, "unit_price": price, "amount": round(qty * price, 2)})
    subtotal = round(sum(x["amount"] for x in rows), 2)
    disc_rate = r.choice([0.05, 0.1]) if not receipt and r.random() < 0.3 else 0.0
    discount = round(subtotal * disc_rate, 2)
    tax_rate = {"IN": r.choice([0.05, 0.12, 0.18, 0.18, 0.28]), "US": r.choice([0.0, 0.06, 0.0725, 0.08875]),
                "UK": r.choice([0.0, 0.2]), "EU": r.choice([0.19, 0.2, 0.21])}[region]
    tax = round((subtotal - discount) * tax_rate, 2)
    inv_date = rdate(r)
    gstin = None
    if region == "IN" and not receipt and r.random() < 0.85:
        state = r.choice(["27", "29", "07", "24", "33", "09"])
        gstin = f"{state}{''.join(r.choices('ABCDEFGHJKLMNPRSTUVWXYZ', k=5))}{r.randint(1000, 9999)}" \
                f"{r.choice('ABCDEFGHJKLMNPQRSTUVWXYZ')}1Z{r.choice('0123456789ABCDEFGH')}"
    number = r.choice([f"INV-{r.randint(1000, 99999)}", f"{r.choice(['SGT', 'PHM', 'DOS', 'KP', 'BX'])}/2026-27/{r.randint(1, 999):04d}",
                       f"{r.randint(100000, 999999)}", f"B{r.randint(10, 99)}-{r.randint(100, 999)}",
                       f"RE-2026-{r.randint(1, 9999):04d}"])
    label = {"vendor_name": vendor, "vendor_gstin": gstin,
             "buyer_name": None if receipt or r.random() < 0.1 else r.choice(BUYERS),
             "invoice_number": number, "invoice_date": inv_date,
             "due_date": plus_days(inv_date, r.choice([7, 15, 30, 45])) if not receipt and r.random() < 0.6 else None,
             "currency": currency, "line_items": rows, "subtotal": subtotal, "discount": discount,
             "tax_total": tax, "total": round(subtotal - discount + tax, 2)}
    meta = {"tax_rate": tax_rate, "disc_rate": disc_rate,
            "igst": region == "IN" and r.random() < 0.35,
            "advance": round(label["total"] * r.choice([0.25, 0.5]), 2) if not receipt and r.random() < 0.15 else 0.0,
            "buyer_gstin": region == "IN" and label["buyer_name"] and r.random() < 0.5}
    return label, meta


FMT = {"INR": [indian], "USD": [western], "GBP": [western], "EUR": [euro, western]}
# Non-INR pe currency HAMESHA chhapi: warna label (USD) document se pata hi nahi chal sakta (gpt-oss reference
# run ne pakda). INR bina nishaan ke bhi: CGST/SGST/IGST lines se India saaf hai.
SYM = {"INR": ["Rs.", "INR", ""], "USD": ["$", "USD"], "GBP": ["GBP"], "EUR": ["EUR"]}


def date_fmt(r, region):
    opts = {"IN": [lambda d: d_dmy(d), lambda d: d_dmy(d, "-"), lambda d: d_dmon(d), lambda d: d],
            # MM/DD sirf jab din > 12: "02/11/2026" ka matlab document se tay hi nahi hota (label galat ho jaata)
            "US": [lambda d: d_us(d), lambda d: f"{d[5:7]}/{d[8:]}/{d[:4]}" if int(d[8:]) > 12 else d_us(d), lambda d: d],
            "UK": [lambda d: d_dmy(d), lambda d: d_dmon(d, " "), lambda d: d],
            "EU": [lambda d: d_dmy(d, "."), lambda d: d]}[region]
    return r.choice(opts)


def fake_gstin(r):
    return f"{r.choice(['27', '29', '33'])}AAB{r.choice('CDEF')}{r.choice('GHKL')}{r.randint(1000, 9999)}M1Z{r.randint(1, 9)}"


def tax_lines(lab, meta, money, region):
    t = lab["tax_total"]
    if not t:
        return []
    pct = f"{meta['tax_rate'] * 100:g}%"
    if region == "IN":
        if meta["igst"]:
            return [(f"IGST @ {pct}", money(t))]
        half = round(t / 2, 2)
        return [(f"CGST @ {meta['tax_rate'] * 50:g}%", money(half)), (f"SGST @ {meta['tax_rate'] * 50:g}%", money(round(t - half, 2)))]
    return [({"US": f"Sales Tax ({pct})", "UK": f"VAT {pct}", "EU": f"MwSt. {pct}"}[region], money(t))]


# ------------------------------------------------------------------ 4 layout families
def fam_classic(p, lab, meta, r, region):
    money, sym, df = r.choice(FMT[lab["currency"]]), r.choice(SYM[lab["currency"]]), date_fmt(r, region)
    p.text(40, 800, lab["vendor_name"], r.choice([14, 16]), bold=True)
    p.text(40, 785, r.choice(["12 Industrial Estate, Phase 2", "Unit 4, Riverside Park", "Main Road, Sector 18"]))
    if lab["vendor_gstin"]:
        p.text(40, 771, f"GSTIN: {lab['vendor_gstin']}")
    p.text(W - 40, 800, r.choice(["TAX INVOICE", "INVOICE", "Invoice"]), 18, bold=True, right=True)
    p.line(758)
    y = 740
    if lab["buyer_name"]:
        p.text(40, y, r.choice(["Bill To:", "Billed To", "Customer:", "Buyer"]), bold=True)
        p.text(40, y - 14, lab["buyer_name"])
        if meta["buyer_gstin"]:
            p.text(40, y - 28, f"GSTIN: {fake_gstin(r)}")
    p.text(340, y, f"{r.choice(['Invoice No.', 'Invoice #', 'Inv. No', 'Bill No.'])}: {lab['invoice_number']}")
    p.text(340, y - 14, f"{r.choice(['Invoice Date', 'Date', 'Dated'])}: {df(lab['invoice_date'])}")
    if lab["due_date"]:
        p.text(340, y - 28, f"{r.choice(['Due Date', 'Payment Due'])}: {df(lab['due_date'])}")
    cols = [("#", 45, False), (r.choice(["Description", "Item", "Particulars"]), 70, False), ("Qty", 370, True),
            (r.choice(["Rate", "Unit Price", "Price"]), 450, True), ("Amount", W - 45, True)]
    rows = [(str(i), it["description"], f"{it['quantity']:g}", money(it["unit_price"]), money(it["amount"]))
            for i, it in enumerate(lab["line_items"], 1)]
    y = p.table(680, cols, rows, money)
    pairs = [("Sub Total", money(lab["subtotal"]), False)]
    if lab["discount"]:
        pairs.append((f"Discount ({meta['disc_rate'] * 100:g}%)", "-" + money(lab["discount"]), False))
    pairs += [(a, b, False) for a, b in tax_lines(lab, meta, money, region)]
    pairs.append((f"{r.choice(['Grand Total', 'Total', 'Total Amount'])}{' (' + sym + ')' if sym else ''}", money(lab["total"]), True))
    if meta["advance"]:
        pairs += [("Advance Received", money(meta["advance"]), False),
                  ("Balance Due", money(round(lab["total"] - meta["advance"], 2)), True)]
    y = totals(p, y - 6, pairs)
    p.text(40, y - 20, r.choice(["Thank you for your business.", "Payment within terms. Bank details on request.",
                                 "Subject to local jurisdiction."]))


def fam_centered(p, lab, meta, r, region):
    money, sym, df = r.choice(FMT[lab["currency"]]), r.choice(SYM[lab["currency"]]), date_fmt(r, region)
    p.c.setFont("Helvetica-Bold", 17)
    p.c.drawCentredString(W / 2, 805, lab["vendor_name"].upper() if r.random() < 0.5 else lab["vendor_name"])
    p.c.setFont("Helvetica", 9)
    sub = "Head Office: " + r.choice({"IN": ["Mumbai", "Chennai", "Delhi"], "US": ["Austin", "Denver"],
                                      "UK": ["London", "Leeds"], "EU": ["Berlin", "Munich", "Lyon"]}[region])
    if lab["vendor_gstin"]:
        sub += f" | GSTIN {lab['vendor_gstin']}"
    elif region == "EU":
        sub += f" | USt-IdNr. DE{r.randint(100000000, 999999999)}"
    p.c.drawCentredString(W / 2, 790, sub)
    p.line(778)
    p.text(40, 760, f"{r.choice(['Invoice Number', 'Invoice No', 'Rechnung Nr.' if region == 'EU' else 'Invoice No'])}  {lab['invoice_number']}")
    p.text(260, 760, f"Date  {df(lab['invoice_date'])}")
    if lab["due_date"]:
        p.text(420, 760, f"Due  {df(lab['due_date'])}")
    if lab["buyer_name"]:
        p.text(40, 738, f"{r.choice(['Customer', 'Sold To', 'Client'])}: {lab['buyer_name']}")
    cols = [(r.choice(["Item", "Description"]), 45, False), ("Qty", 330, True), ("Price", 430, True), ("Total", W - 45, True)]
    rows = [(it["description"], f"{it['quantity']:g}", money(it["unit_price"]), money(it["amount"])) for it in lab["line_items"]]
    y = p.table(705, cols, rows, money)
    pairs = [("Net amount" if region == "EU" else "Subtotal", money(lab["subtotal"]), False)]
    if lab["discount"]:
        pairs.append(("Less: Discount", money(lab["discount"]), False))
    pairs += [(a, b, False) for a, b in tax_lines(lab, meta, money, region)]
    pairs.append((f"Amount Payable {sym}".strip(), money(lab["total"]), True))
    totals(p, y - 6, pairs, x_label=360)


def fam_modern(p, lab, meta, r, region):
    money, sym, df = r.choice(FMT[lab["currency"]]), r.choice(SYM[lab["currency"]]), date_fmt(r, region)
    p.text(40, 795, "INVOICE", 26, bold=True)
    p.text(W - 40, 800, lab["vendor_name"], 12, bold=True, right=True)
    p.text(W - 40, 786, r.choice(["hello@example.com", "billing@company.test", "+44 20 7946 0000"]), 9, right=True)
    if lab["vendor_gstin"]:
        p.text(W - 40, 772, f"GSTIN {lab['vendor_gstin']}", 9, right=True)
    p.text(40, 750, r.choice(["Issue date", "Invoice date"]), 9, bold=True)
    p.text(40, 737, df(lab["invoice_date"]))
    p.text(160, 750, "Invoice #", 9, bold=True)
    p.text(160, 737, lab["invoice_number"])
    if lab["due_date"]:
        p.text(300, 750, "Due", 9, bold=True)
        p.text(300, 737, df(lab["due_date"]))
    if lab["buyer_name"]:
        p.text(420, 750, "Billed to", 9, bold=True)
        p.text(420, 737, lab["buyer_name"])
    cols = [("Description", 45, False), (r.choice(["Qty", "Hours", "Units"]), 330, True), ("Rate", 430, True), ("Amount", W - 45, True)]
    rows = [(it["description"], f"{it['quantity']:g}", money(it["unit_price"]), money(it["amount"])) for it in lab["line_items"]]
    y = p.table(700, cols, rows, money)
    pairs = [("Subtotal", money(lab["subtotal"]), False)]
    if lab["discount"]:
        pairs.append(("Discount", "(" + money(lab["discount"]) + ")", False))
    pairs += [(a, b, False) for a, b in tax_lines(lab, meta, money, region)]
    pairs.append((f"Total due {sym}".strip(), money(lab["total"]), True))
    totals(p, y - 6, pairs)


def fam_receipt(p, lab, meta, r, region):
    money, df = r.choice(FMT[lab["currency"]]), date_fmt(r, region)
    x = 180
    p.text(x, 800, lab["vendor_name"], 13, bold=True)
    p.text(x, 786, r.choice(["Shop 3, Station Road", "MG Road", "Food Court, Level 2"]), 9)
    p.text(x, 768, f"{r.choice(['Bill No', 'Receipt #', 'Token'])}: {lab['invoice_number']}", 9)
    p.text(x, 755, f"Date: {df(lab['invoice_date'])}  {r.randint(8, 22):02d}:{r.randint(0, 59):02d}", 9)
    y = 735
    for it in lab["line_items"]:
        p.text(x, y, f"{it['quantity']:g} x {it['description']} @ {money(it['unit_price'])} = {money(it['amount'])}", 9)
        y -= 14
    p.text(x, y - 4, f"Subtotal: {money(lab['subtotal'])}", 9)
    y -= 18
    for a, b in tax_lines(lab, meta, money, region):
        p.text(x, y, f"{a}: {b}", 9)
        y -= 14
    p.text(x, y - 4, f"TOTAL: {money(lab['total'])}", 11, bold=True)
    p.text(x, y - 24, "Thank you! Visit again", 9)


def totals(p, y, pairs, x_label=380):
    for label, val, bold in pairs:
        p.text(x_label, y, label, 10, bold=bold)
        p.text(W - 45, y, val, 10, bold=bold, right=True)
        y -= 16
    return y


FAMILIES = [("classic", fam_classic), ("centered", fam_centered), ("modern", fam_modern), ("receipt", fam_receipt)]


def generate(n: int, seed: int, tmp: Path, prefix: str) -> list[dict]:
    r = random.Random(seed)
    out = []
    for i in range(n):
        fam_name, fam = r.choices(FAMILIES, weights=[4, 3, 3, 1])[0]
        region = "IN" if fam_name == "receipt" else r.choices(["IN", "US", "UK", "EU"], weights=[5, 2, 1, 2])[0]
        label, meta = make_label(r, region, receipt=fam_name == "receipt")
        obj = Invoice.model_validate(label)                 # generator bug = yahin pakdo
        assert not invoice_rules(obj), (label, invoice_rules(obj))
        path = tmp / f"{prefix}{i:04d}.pdf"
        p = Pdf(path)
        fam(p, label, meta, r, region)
        p.save()
        out.append({"id": f"{prefix}{i:04d}", "family": fam_name, "region": region,
                    "text": pdf_text(path), "label": obj.model_dump(mode="json")})
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        splits = {"train": generate(400, 1, tmp, "tr"), "val": generate(40, 2, tmp, "va"),
                  "test_synth": generate(40, 3, tmp, "ts")}
    splits["test_real"] = [{"id": k, "family": "task4", "region": "-", "text": pdf_text(REAL_DIR / f"{k}.pdf"),
                            "label": v} for k, v in sorted(REAL_LABELS.items())]
    seen = set()
    for name, rows in splits.items():
        for row in rows:
            key = (row["label"]["vendor_name"], row["label"]["invoice_number"])
            assert key not in seen or name == "test_real", f"duplicate across splits: {key}"
            seen.add(key)
        with open(OUT / f"{name}.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        fams = {}
        for row in rows:
            fams[row["family"]] = fams.get(row["family"], 0) + 1
        chars = sorted(len(row["text"]) for row in rows)
        print(f"{name:<11} {len(rows):>4} docs  families={fams}  text chars median={chars[len(chars) // 2]} max={chars[-1]}")


if __name__ == "__main__":
    main()
