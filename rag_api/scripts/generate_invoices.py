"""Task 4: 10 sample invoices (PDF) + ground-truth labels.

    python scripts/generate_invoices.py   ->  data/extraction/invoices/*.pdf + labels.json

Har invoice ek asli-duniya ki mushkil test karta hai (README mein table):
  inv01 Indian GST (CGST+SGST), DD/MM/YYYY, buyer ka GSTIN bhi chhapa (kaunsa vendor ka?)
  inv02 IGST, "12-Jan-2026", lakh grouping 1,86,263.00
  inv03 US: "March 4, 2026", USD, discount + sales tax, GSTIN nahi
  inv04 2 pages, 14 line items, totals doosre page pe
  inv05 "Bill To" (buyer) sabse upar bada, vendor neeche chhota; ISO dates
  inv06 Advance received + Balance due (total != balance due), amount in words
  inv07 Document KHUD galat: printed total 100 zyada -> expected status needs_review
  inv08 Germany: EUR, 1.234,50 format, 15.02.2026, VAT ID (GSTIN nahi!)
  inv09 Services: hours x rate, ek fixed-fee line bina qty, 5% discount, "GST @ 18%"
  inv10 Cafe receipt: "Bill No", "2 x Masala Chai @ 40.00 = 80.00", buyer nahi

Labels = document par jo CHHAPA hai (inv07 ka galat total bhi). Generator labels se hi PDF banata
hai, isliye label aur PDF kabhi alag nahi ho sakte; extraction output ko phir bhi haath se dekha
(README: manual review).
"""
import json
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

OUT = Path(__file__).resolve().parent.parent / "data" / "extraction" / "invoices"
W, H = A4


# ------------------------------------------------------------------ number/date formats
def indian(x: float) -> str:
    s = f"{x:.2f}"
    whole, frac = s.split(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        whole = ",".join(groups) + "," + tail
    return f"{whole}.{frac}"


def western(x: float) -> str:
    return f"{x:,.2f}"


def euro(x: float) -> str:
    return f"{x:,.2f}".replace(",", "#").replace(".", ",").replace("#", ".")


MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]


def d_dmy(iso, sep="/"):
    y, m, d = iso.split("-")
    return f"{d}{sep}{m}{sep}{y}"


def d_dmon(iso, sep="-"):
    y, m, d = iso.split("-")
    return f"{d}{sep}{MONTHS[int(m) - 1][:3]}{sep}{y}"


def d_us(iso):
    y, m, d = iso.split("-")
    return f"{MONTHS[int(m) - 1]} {int(d)}, {y}"


# ------------------------------------------------------------------ labels
def items(*rows):
    return [{"description": d, "quantity": q, "unit_price": p, "amount": round(q * p, 2)} for d, q, p in rows]


def invoice(**kw):
    inv = {"vendor_gstin": None, "buyer_name": None, "due_date": None, "discount": 0.0, "tax_total": 0.0, **kw}
    inv["subtotal"] = round(sum(i["amount"] for i in inv["line_items"]), 2)
    return inv


def finish(inv, tax_rate=0.0, discount_rate=0.0, total_override=None):
    inv["discount"] = round(inv["subtotal"] * discount_rate, 2)
    inv["tax_total"] = round((inv["subtotal"] - inv["discount"]) * tax_rate, 2)
    inv["total"] = total_override if total_override is not None else round(
        inv["subtotal"] - inv["discount"] + inv["tax_total"], 2)
    return inv


L = {}
L["inv01"] = finish(invoice(
    vendor_name="Sharma Office Supplies Pvt. Ltd.", vendor_gstin="27AAFCS1234K1Z5",
    buyer_name="Infotech Solutions LLP", invoice_number="SOS/2025-26/0147",
    invoice_date="2026-03-05", due_date="2026-04-04", currency="INR",
    line_items=items(("A4 Paper Ream 75 GSM", 10, 285.0), ("Stapler Heavy Duty", 4, 450.0),
                     ("Whiteboard Marker (pack of 10)", 6, 320.0))), tax_rate=0.18)
L["inv02"] = finish(invoice(
    vendor_name="Kaveri Electronics", vendor_gstin="29AAKCK4321P1Z8",
    buyer_name="Northwind Retail Pvt Ltd", invoice_number="KE-INV-2026-0091",
    invoice_date="2026-01-12", due_date="2026-02-11", currency="INR",
    line_items=items(("Laptop Dell Latitude 3540", 2, 58500.0), ("24 inch LED Monitor", 3, 11200.0),
                     ("Wireless Keyboard Mouse Combo", 5, 1450.0))), tax_rate=0.18)
L["inv03"] = finish(invoice(
    vendor_name="Brightline Design Studio LLC", buyer_name="Harbor & Pine Coffee Co.",
    invoice_number="INV-3318", invoice_date="2026-03-04", due_date="2026-04-03", currency="USD",
    line_items=items(("Logo redesign", 1, 1800.0), ("Brand guidelines (hours)", 12, 95.0),
                     ("Business card layout", 1, 250.0))), tax_rate=0.08875, discount_rate=0.10)
L["inv04"] = finish(invoice(
    vendor_name="Annapurna Catering Services", vendor_gstin="07AAJFA7788Q1Z3",
    buyer_name="Meridian Tech Park", invoice_number="ACS/0326/112", invoice_date="2026-03-31",
    currency="INR",
    line_items=items(("Veg lunch box", 120, 140.0), ("Non-veg lunch box", 80, 180.0),
                     ("Breakfast combo", 60, 90.0), ("Evening snacks", 150, 45.0),
                     ("Tea and coffee (litres)", 40, 220.0), ("Fruit platter", 25, 350.0),
                     ("Dessert cups", 100, 60.0), ("Mineral water 1L", 300, 20.0),
                     ("Buttermilk", 200, 25.0), ("Special thali (Friday)", 75, 250.0),
                     ("Salad bowl", 50, 110.0), ("Fresh juice (litres)", 30, 160.0),
                     ("Live counter charges", 4, 3500.0), ("Disposable cutlery sets", 500, 8.0))),
    tax_rate=0.05)
L["inv05"] = finish(invoice(
    vendor_name="MedEquip Traders", vendor_gstin="24AADFM3456H1Z9",
    buyer_name="Zenith Hospitals Ltd", invoice_number="ME/2026/0458",
    invoice_date="2026-02-18", due_date="2026-03-20", currency="INR",
    line_items=items(("Pulse Oximeter", 20, 1250.0), ("Digital BP Monitor", 8, 2300.0))), tax_rate=0.12)
L["inv06"] = finish(invoice(
    vendor_name="Greenleaf Interiors", vendor_gstin="33AAHFG2468L1Z6", buyer_name="Ananya Iyer",
    invoice_number="GLI-2026-017", invoice_date="2026-02-20", due_date="2026-03-06", currency="INR",
    line_items=items(("Modular wardrobe", 1, 85000.0), ("Kitchen cabinets", 1, 120000.0),
                     ("Installation", 1, 15000.0))), tax_rate=0.18)
L["inv07"] = finish(invoice(
    vendor_name="Rapid Print House", vendor_gstin="19AAPFR9090D1Z1",
    buyer_name="Bengal Book Fair Committee", invoice_number="RPH/1123",
    invoice_date="2026-01-07", currency="INR",
    line_items=items(("Flyers A5 (colour)", 5000, 2.40), ("Posters A2", 200, 35.0),
                     ("Vinyl banners 6x3 ft", 6, 1800.0))), tax_rate=0.18,
    total_override=35264.00)   # sahi jod 35,164.00 hai: vendor ki galti, jaan-boojh ke
L["inv08"] = finish(invoice(
    vendor_name="Müller Maschinenbau GmbH", buyer_name="Patel Engineering Works",
    invoice_number="RE-2026-0215", invoice_date="2026-02-15", due_date="2026-03-17", currency="EUR",
    line_items=items(("Spindle bearing SKF 7210", 4, 1234.50), ("Hydraulic seal kit", 10, 89.90),
                     ("Technician visit (hours)", 6, 120.0))), tax_rate=0.19)
L["inv09"] = finish(invoice(
    vendor_name="CodeCraft Consulting", vendor_gstin="36AAICC7531N1Z7",
    buyer_name="Deccan Logistics Pvt. Ltd.", invoice_number="CC/25-26/088",
    invoice_date="2026-02-28", due_date="2026-03-30", currency="INR",
    line_items=items(("Backend development", 120, 1500.0), ("Code review", 16, 1200.0),
                     ("Cloud setup (fixed fee)", 1, 25000.0))), tax_rate=0.18, discount_rate=0.05)
L["inv10"] = finish(invoice(
    vendor_name="Chai Point Cafe", invoice_number="4471", invoice_date="2026-03-03", currency="INR",
    line_items=items(("Masala Chai", 2, 40.0), ("Veg Sandwich", 1, 120.0), ("Samosa", 3, 25.0))),
    tax_rate=0.05)


# ------------------------------------------------------------------ drawing helpers
class Pdf:
    def __init__(self, path):
        self.c = canvas.Canvas(str(path), pagesize=A4)
        self.c.setTitle(path.stem)

    def text(self, x, y, s, size=10, bold=False, right=False):
        self.c.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        (self.c.drawRightString if right else self.c.drawString)(x, y, s)

    def line(self, y, x0=40, x1=W - 40):
        self.c.line(x0, y, x1, y)

    def table(self, y, cols, rows, fmt, size=9.5):
        """cols: [(header, x, right_align)]; rows: list of tuples of strings."""
        for h, x, r in cols:
            self.text(x, y, h, size, bold=True, right=r)
        self.line(y - 5)
        y -= 18
        for row in rows:
            for (h, x, r), v in zip(cols, row):
                self.text(x, y, v, size, right=r)
            y -= 15
        self.line(y + 8)
        return y - 6

    def save(self):
        self.c.save()


def std_rows(inv, fmt, numbered=True):
    return [((f"{i}",) if numbered else ()) + (it["description"], f"{it['quantity']:g}", fmt(it["unit_price"]),
             fmt(it["amount"])) for i, it in enumerate(inv["line_items"], 1)]


STD_COLS = [("#", 45, False), ("Description", 70, False), ("Qty", 370, True), ("Rate", 450, True),
            ("Amount", W - 45, True)]


def totals(p, y, pairs, x_label=380, size=10):
    for label, val, bold in pairs:
        p.text(x_label, y, label, size, bold=bold)
        p.text(W - 45, y, val, size, bold=bold, right=True)
        y -= 16
    return y


# ------------------------------------------------------------------ the 10 documents
def inv01(p, v):
    p.text(40, 800, v["vendor_name"], 16, bold=True)
    p.text(40, 784, "Plot 14, MIDC Industrial Area, Andheri East, Mumbai 400093")
    p.text(40, 770, f"GSTIN: {v['vendor_gstin']}   |   PAN: AAFCS1234K")
    p.text(W - 40, 800, "TAX INVOICE", 18, bold=True, right=True)
    p.line(758)
    p.text(40, 740, "Bill To:", bold=True)
    p.text(40, 726, v["buyer_name"])
    p.text(40, 712, "4th Floor, Kalpataru Square, Pune 411001")
    p.text(40, 698, "GSTIN: 27AAGFI5678M1Z2")
    p.text(340, 740, f"Invoice No.: {v['invoice_number']}")
    p.text(340, 726, f"Invoice Date: {d_dmy(v['invoice_date'])}")
    p.text(340, 712, f"Due Date: {d_dmy(v['due_date'])}")
    p.text(340, 698, "Place of Supply: Maharashtra (27)")
    y = p.table(668, STD_COLS, std_rows(v, indian), indian)
    half = round(v["tax_total"] / 2, 2)
    y = totals(p, y - 6, [("Sub Total", indian(v["subtotal"]), False), ("CGST @ 9%", indian(half), False),
                          ("SGST @ 9%", indian(half), False), ("Grand Total (Rs.)", indian(v["total"]), True)])
    p.text(40, y - 20, "Payment terms: 30 days. Bank: HDFC Bank, A/c 50200012345678, IFSC HDFC0000123")


def inv02(p, v):
    p.text(W / 2, 805, v["vendor_name"].upper(), 18, bold=True)
    p.c.setFont("Helvetica", 9)
    p.c.drawCentredString(W / 2, 790, "No. 88, SP Road, Bengaluru, Karnataka 560002 | GSTIN " + v["vendor_gstin"])
    p.c.setFont("Helvetica-Bold", 13)
    p.c.drawCentredString(W / 2, 765, "TAX INVOICE (Inter-State Supply)")
    p.line(755)
    p.text(40, 735, f"Invoice # {v['invoice_number']}")
    p.text(40, 721, f"Dated {d_dmon(v['invoice_date'])}")
    p.text(40, 707, f"Payment due by {d_dmon(v['due_date'])}")
    p.text(320, 735, "Consignee / Buyer", bold=True)
    p.text(320, 721, v["buyer_name"])
    p.text(320, 707, "Connaught Place, New Delhi 110001  (State code 07)")
    cols = [("Sl", 45, False), ("Item", 70, False), ("Qty", 330, True), ("Unit Price (Rs)", 440, True),
            ("Taxable Value (Rs)", W - 45, True)]
    y = p.table(675, cols, std_rows(v, indian), indian)
    y = totals(p, y - 6, [("Taxable Value", indian(v["subtotal"]), False), ("IGST 18%", indian(v["tax_total"]), False),
                          ("Invoice Total", indian(v["total"]), True)], x_label=360)
    p.text(40, y - 16, "Rupees One Lakh Eighty Six Thousand Two Hundred Sixty Three Only")


def inv03(p, v):
    p.text(40, 800, v["vendor_name"], 15, bold=True)
    p.text(40, 785, "1200 Alder Street, Suite 4, Portland, OR 97205, USA")
    p.text(W - 40, 800, "INVOICE", 22, bold=True, right=True)
    p.text(W - 40, 778, f"Invoice number: {v['invoice_number']}", right=True)
    p.text(W - 40, 764, f"Date of issue: {d_us(v['invoice_date'])}", right=True)
    p.text(W - 40, 750, f"Date due: {d_us(v['due_date'])}", right=True)
    p.text(40, 750, "Billed to", bold=True)
    p.text(40, 736, v["buyer_name"])
    p.text(40, 722, "88 Pier Road, Seattle, WA 98101")
    cols = [("Description", 45, False), ("Qty", 360, True), ("Unit price", 450, True), ("Amount", W - 45, True)]
    y = p.table(690, cols, std_rows(v, lambda x: "$" + western(x), numbered=False), western)
    y = totals(p, y - 6, [("Subtotal", "$" + western(v["subtotal"]), False),
                          ("Discount (10%)", "-$" + western(v["discount"]), False),
                          ("Sales tax (8.875%)", "$" + western(v["tax_total"]), False),
                          ("Amount due (USD)", "$" + western(v["total"]), True)], x_label=350)
    p.text(40, y - 16, "Thank you for your business! Please pay within 30 days.")


def inv04(p, v):
    rows = std_rows(v, indian)

    def header(page):
        p.text(40, 805, v["vendor_name"], 15, bold=True)
        p.text(40, 790, f"Okhla Phase II, New Delhi 110020  |  GSTIN {v['vendor_gstin']}")
        p.text(W - 40, 805, f"TAX INVOICE  (page {page} of 2)", 11, bold=True, right=True)
        p.text(W - 40, 790, f"Invoice No: {v['invoice_number']}   Date: {d_dmy(v['invoice_date'])}", right=True)
        p.line(780)

    header(1)
    p.text(40, 760, f"Client: {v['buyer_name']}, Gurugram Sector 44")
    p.text(40, 746, "Period: Monthly catering, March 2026")
    y = p.table(716, STD_COLS, rows[:9], indian)
    p.text(40, y - 10, "continued on next page ...")
    p.c.showPage()
    header(2)
    y = p.table(756, STD_COLS, rows[9:], indian)
    half = round(v["tax_total"] / 2, 2)
    totals(p, y - 6, [("Total before tax", indian(v["subtotal"]), False), ("CGST 2.5%", indian(half), False),
                      ("SGST 2.5%", indian(half), False), ("Total payable", indian(v["total"]), True)], x_label=360)


def inv05(p, v):
    p.text(40, 805, "BILL TO", 10, bold=True)
    p.text(40, 783, v["buyer_name"], 22, bold=True)
    p.text(40, 765, "Sola Road, Ahmedabad 380060  |  GSTIN 24AAACZ1111B1Z4")
    p.line(750)
    p.text(40, 730, f"Invoice: {v['invoice_number']}")
    p.text(200, 730, f"Issued: {v['invoice_date']}")
    p.text(360, 730, f"Due: {v['due_date']}")
    y = p.table(700, STD_COLS, std_rows(v, indian), indian)
    half = round(v["tax_total"] / 2, 2)
    totals(p, y - 6, [("Subtotal", indian(v["subtotal"]), False), ("CGST 6%", indian(half), False),
                      ("SGST 6%", indian(half), False), ("TOTAL INR", indian(v["total"]), True)])
    p.line(120)
    p.text(40, 104, "Invoice issued by:", 8, bold=True)
    p.text(40, 92, f"{v['vendor_name']}, 12 Relief Road, Ahmedabad 380001", 8)
    p.text(40, 80, f"GSTIN {v['vendor_gstin']}  |  accounts@medequip.example", 8)


def inv06(p, v):
    p.text(40, 805, v["vendor_name"], 16, bold=True)
    p.text(40, 790, f"Anna Nagar, Chennai 600040  |  GSTIN {v['vendor_gstin']}")
    p.text(W - 40, 805, "INVOICE", 16, bold=True, right=True)
    p.line(778)
    p.text(40, 758, f"Invoice No. {v['invoice_number']}")
    p.text(40, 744, f"Invoice Date: {d_dmon(v['invoice_date'], sep=' ')}")
    p.text(40, 730, f"Due Date: {d_dmon(v['due_date'], sep=' ')}")
    p.text(330, 758, "Customer", bold=True)
    p.text(330, 744, v["buyer_name"])
    p.text(330, 730, "Flat 7B, Adyar, Chennai 600020")
    y = p.table(700, STD_COLS, std_rows(v, indian), indian)
    half = round(v["tax_total"] / 2, 2)
    y = totals(p, y - 6, [("Sub Total", indian(v["subtotal"]), False), ("CGST 9%", indian(half), False),
                          ("SGST 9%", indian(half), False), ("Invoice Total", indian(v["total"]), True),
                          ("Less: Advance received (12-Feb-2026)", "-" + indian(100000), False),
                          ("Balance Due", indian(v["total"] - 100000), True)], x_label=300)
    p.text(40, y - 14, "Amount in words: Rupees Two Lakh Fifty Nine Thousand Six Hundred Only")


def inv07(p, v):
    p.text(40, 805, v["vendor_name"], 16, bold=True)
    p.text(40, 790, f"College Street, Kolkata 700073  |  GSTIN {v['vendor_gstin']}")
    p.text(W - 40, 805, "TAX INVOICE", 14, bold=True, right=True)
    p.text(W - 40, 790, f"No. {v['invoice_number']}   Date {d_dmy(v['invoice_date'], '.')}", right=True)
    p.line(778)
    p.text(40, 758, f"To: {v['buyer_name']}, Salt Lake, Kolkata")
    y = p.table(728, STD_COLS, std_rows(v, indian), indian)
    half = round(v["tax_total"] / 2, 2)
    totals(p, y - 6, [("Sub Total", indian(v["subtotal"]), False), ("CGST 9%", indian(half), False),
                      ("SGST 9%", indian(half), False), ("Grand Total", indian(v["total"]), True)])


def inv08(p, v):
    p.text(40, 805, v["vendor_name"], 15, bold=True)
    p.text(40, 790, "Industriestrasse 12, 70565 Stuttgart, Deutschland")
    p.text(40, 776, "USt-IdNr. / VAT ID: DE123456789   |   HRB 74512")
    p.text(W - 40, 805, "RECHNUNG / INVOICE", 13, bold=True, right=True)
    p.line(764)
    p.text(40, 744, "Kunde / Customer:", bold=True)
    p.text(40, 730, v["buyer_name"])
    p.text(40, 716, "GIDC Estate, Rajkot 360003, India")
    p.text(330, 744, f"Rechnungsnr. / Invoice no.: {v['invoice_number']}")
    p.text(330, 730, f"Datum / Date: {d_dmy(v['invoice_date'], '.')}")
    p.text(330, 716, f"Faellig / Due: {d_dmy(v['due_date'], '.')}")
    cols = [("Pos.", 45, False), ("Bezeichnung / Description", 75, False), ("Menge", 360, True),
            ("Einzelpreis EUR", 455, True), ("Gesamt EUR", W - 45, True)]
    y = p.table(686, cols, std_rows(v, euro), euro)
    totals(p, y - 6, [("Nettobetrag / Net", euro(v["subtotal"]), False),
                      ("MwSt. / VAT 19%", euro(v["tax_total"]), False),
                      ("Gesamtbetrag / Total EUR", euro(v["total"]), True)], x_label=330)


def inv09(p, v):
    p.text(40, 805, v["vendor_name"], 16, bold=True)
    p.text(40, 790, f"HITEC City, Hyderabad 500081  |  GSTIN {v['vendor_gstin']}")
    p.text(W - 40, 805, "INVOICE", 16, bold=True, right=True)
    p.line(778)
    p.text(40, 758, f"Invoice No: {v['invoice_number']}")
    p.text(40, 744, f"Date: {d_dmy(v['invoice_date'])}     Due: {d_dmy(v['due_date'])}")
    p.text(330, 758, "Client", bold=True)
    p.text(330, 744, v["buyer_name"])
    cols = [("#", 45, False), ("Service", 70, False), ("Hours", 370, True), ("Rate / hr", 450, True),
            ("Amount", W - 45, True)]
    rows = []
    for i, it in enumerate(v["line_items"], 1):
        fixed = "fixed fee" in it["description"]
        rows.append((str(i), it["description"], "-" if fixed else f"{it['quantity']:g}",
                     "-" if fixed else indian(it["unit_price"]), indian(it["amount"])))
    y = p.table(714, cols, rows, indian)
    totals(p, y - 6, [("Sub Total", indian(v["subtotal"]), False), ("Discount 5%", "-" + indian(v["discount"]), False),
                      ("Taxable Amount", indian(v["subtotal"] - v["discount"]), False),
                      ("GST @ 18%", indian(v["tax_total"]), False), ("Total (INR)", indian(v["total"]), True)],
           x_label=360)


def inv10(p, v):
    x = 200
    p.text(x, 805, v["vendor_name"].upper(), 14, bold=True)
    p.text(x, 790, "Koramangala 5th Block, Bengaluru")
    p.text(x, 770, f"Bill No: {v['invoice_number']}")
    p.text(x, 756, f"Date: {d_dmy(v['invoice_date'])}  14:22   Table 6")
    p.text(x, 742, "-" * 48)
    y = 726
    for it in v["line_items"]:
        p.text(x, y, f"{it['quantity']:g} x {it['description']} @ {it['unit_price']:.2f} = {it['amount']:.2f}")
        y -= 14
    p.text(x, y, "-" * 48)
    p.text(x, y - 14, f"Subtotal: {v['subtotal']:.2f}")
    p.text(x, y - 28, f"GST 5%: {v['tax_total']:.2f}")
    p.text(x, y - 44, f"TOTAL Rs. {v['total']:.2f}", 12, bold=True)
    p.text(x, y - 64, "Thank you! Visit again.")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, label in L.items():
        p = Pdf(OUT / f"{name}.pdf")
        globals()[name](p, label)
        p.save()
    (OUT / "labels.json").write_text(json.dumps(L, indent=2, ensure_ascii=False))
    print(f"wrote {len(L)} invoices + labels.json to {OUT}")


if __name__ == "__main__":
    main()
