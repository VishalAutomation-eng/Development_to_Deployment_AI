"""Last fallback: LLM se kuch bhi kaam ka nahi mila (server down, har attempt invalid).

Regex se sirf wo core fields jo label ke saath chhapte hain: invoice number, date, GSTIN, total.
Ye data kabhi "ok" nahi hota: status `fallback` = insaan ko dekhna hoga. Fayda: queue mein
document "failed" ke bajaye kam se kam searchable/sortable fields ke saath pahunchta hai.
"""
import re
from datetime import date


_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_NUM = r"([0-9][0-9.,]*[0-9])"


def _parse_date(s: str) -> str | None:
    s = s.strip()
    m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", s)
    if m:
        y, mo, d = map(int, m.groups())
    elif m := re.fullmatch(r"(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4})", s):
        d, mo, y = map(int, m.groups())          # DD/MM/YYYY (India/Europe). US docs: LLM ka kaam.
    elif m := re.fullmatch(r"(\d{1,2})[\s\-]([A-Za-z]{3})[A-Za-z]*[\s\-,]+(\d{4})", s):
        d, mo, y = int(m[1]), _MONTHS.get(m[2].lower()), int(m[3])
    elif m := re.fullmatch(r"([A-Za-z]{3})[A-Za-z]*\s+(\d{1,2}),?\s+(\d{4})", s):
        mo, d, y = _MONTHS.get(m[1].lower()), int(m[2]), int(m[3])
    else:
        return None
    try:
        return date(y, mo, d).isoformat()
    except (TypeError, ValueError):
        return None


# GSTIN kiska hai? Usse pehle (150 chars mein) jo role-shabd SABSE PAAS hai wo batata hai.
_ROLE = re.compile(r"(bill\s*to|buyer|customer|consignee|client|kunde)|(issued\s*by|from|seller|supplier|vendor)", re.I)


def _is_buyer_gstin(text: str, start: int) -> bool:
    roles = list(_ROLE.finditer(text[max(0, start - 150): start]))
    return bool(roles) and roles[-1].group(1) is not None


def invoice_fallback(text: str) -> dict:
    out: dict = {}
    # label aur value ek hi line pe ([ \t], newline nahi); number mein kam se kam ek digit
    # (warna "INVOICE" heading ke neeche wali address line ka "1200" pakad leta)
    num = r"([A-Za-z0-9][A-Za-z0-9/\-]*[0-9][A-Za-z0-9/\-]*)"
    if m := re.search(r"(?:invoice|bill|rechnung)\w*[ \t]*(?:no\.?|number|#)?[ \t]*[:#.]?[ \t]*" + num, text, re.I):
        out["invoice_number"] = m[1]
    elif m := re.search(r"\bno\.\s*" + num, text, re.I):
        out["invoice_number"] = m[1]
    date_pat = r"(\d{4}-\d{1,2}-\d{1,2}|\d{1,2}[/.\-]\d{1,2}[/.\-]\d{4}|\d{1,2}[\s\-][A-Za-z]{3,9}[\s\-,]+\d{4}|[A-Za-z]{3,9}\s+\d{1,2},?\s+\d{4})"
    label = r"(?<!due )(?<!due: )\b(?:invoice\s+date|date\s+of\s+issue|dated|date|issued|datum)\s*[:.]?\s*"
    if m := re.search(label + date_pat, text, re.I):
        if d := _parse_date(m[1]):
            out["invoice_date"] = d
    # pehla GSTIN jo buyer block mein na ho (buyer ka GSTIN bhi aksar chhapa hota hai)
    for m in re.finditer(r"\b[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b", text):
        if not _is_buyer_gstin(text, m.start()):
            out["vendor_gstin"] = m[0]
            break
    # layout text mein label aur number ke beech bahut spaces hote hain -> 60 tak
    totals = re.findall(r"(?:grand\s+total|total\s+amount|invoice\s+total|total\s+payable|amount\s+due"
                        r"|gesamtbetrag|\btotal)\b[^0-9\n]{0,60}" + _NUM, text, re.I)
    if totals:
        raw = totals[-1]
        if re.fullmatch(r"[0-9.]+,[0-9]{2}", raw):          # European 7.802,83
            raw = raw.replace(".", "").replace(",", ".")
        try:
            out["total"] = float(raw.replace(",", ""))      # aakhri "total" = grand total
        except ValueError:
            pass
    return out
