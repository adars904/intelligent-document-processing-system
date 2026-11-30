"""form_extractor.py - generic key/value extraction for filled-in forms.

Forms have no fixed field list, so the *schema* is fixed but the *content* is open:
  form_title, key_values[{label, key, value, type, normalized, empty}], checkboxes[{label, checked}],
  emails[], phones[], dates[], filled_count, empty_count
Typed values: dates -> ISO, e-mails lower-cased, phones normalised, amounts -> float.
Drawn (graphical) check-boxes are NOT detected - only text glyphs such as [X] [ ] ☑ ☐.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from docai_common import (
    cross_check, DATE_RE, EMAIL_RE, FieldResult, OCRResult, build_envelope, iso_date, normalize_email, normalize_phone,
    ocr_document, parse_kv, snake,
)

FORM_SCHEMA = ("form_title", "key_values", "checkboxes", "emails", "phones", "dates", "filled_count", "empty_count")
REQUIRED = ("form_title", "key_values")

_TITLE_WORDS = re.compile(r"(?i)\b(form|application|registration|enrol+ment|questionnaire|declaration|claim|"
                          r"request|survey|admission|nomination|consent|undertaking|affidavit)\b")
_CHECK = re.compile(r"(?P<mark>\[\s*[xX✓✔vV]?\s*\]|\(\s*[xX✓✔vV]?\s*\)|[☐☑☒✓✔□■])\s*(?P<label>[A-Za-z][A-Za-z0-9 /&'.\-]{1,40}?)(?=\s{2,}|\s*[\[\(☐☑☒□■]|$)")
_CHECKED = re.compile(r"[xX✓✔vV☑☒■]")


def _typed(value: str) -> Dict[str, Any]:
    v = value.strip()
    if EMAIL_RE.fullmatch(v.replace(" ", "")) and normalize_email(v):
        return {"type": "email", "normalized": normalize_email(v)}
    if DATE_RE.fullmatch(v):
        d = iso_date(v)
        if d:
            return {"type": "date", "normalized": d}
    digits = re.sub(r"\D", "", v)
    if re.fullmatch(r"\+?[\d\s\-().]{8,20}", v) and 8 <= len(digits) <= 15:
        p = normalize_phone(v)
        if p:
            return {"type": "phone", "normalized": p}
    if re.fullmatch(r"(?:Rs\.?|INR|₹|\$)?\s*\d[\d,]*(?:\.\d{1,2})?(?:/-)?", v) and re.search(r"\d", v) and len(digits) <= 12 \
            and re.search(r"(?i)rs|inr|₹|\$|,|\.\d{2}", v):
        try:
            return {"type": "amount", "normalized": float(re.sub(r"[^\d.]", "", v))}
        except ValueError:
            pass
    if re.fullmatch(r"\d{1,9}", v):
        return {"type": "number", "normalized": int(v)}
    return {"type": "text", "normalized": v}


def _title(lines: List[str]) -> FieldResult:
    top = [(i, l.strip()) for i, l in enumerate(lines[:10]) if l.strip()]
    for i, s in top:
        s1 = re.sub(r"\s{2,}.*$", "", s)
        if _TITLE_WORDS.search(s1) and len(s1) <= 90 and ":" not in s1:
            return FieldResult(s1, "high", f"line {i}", i)
    for i, s in top[:3]:
        s1 = re.sub(r"\s{2,}.*$", "", s)
        letters = [c for c in s1 if c.isalpha()]
        if letters and sum(c.isupper() for c in letters) / len(letters) > 0.8 and 4 <= len(s1) <= 80 and ":" not in s1:
            return FieldResult(s1, "low", "uppercase header", i, ["title_inferred"])
    return FieldResult()


def extract_form_from_text(ocr: OCRResult) -> Dict[str, Any]:
    lines = [l.rstrip() for l in ocr.text.splitlines()]
    flat = "\n".join(l.strip() for l in lines)
    kvs = parse_kv(lines)

    pairs, seen = [], set()
    for kv in kvs:
        key = snake(kv.raw_label)
        if not key or (key, kv.value) in seen:
            continue
        seen.add((key, kv.value))
        t = _typed(kv.value) if kv.value else {"type": "empty", "normalized": None}
        verified = cross_check(ocr, kv.value) if kv.value else None   # does a 2nd, independent OCR pass agree?
        pairs.append({"label": kv.raw_label.strip(), "key": key, "value": kv.value or None, "type": t["type"],
                      "normalized": t["normalized"], "empty": not kv.value, "verified": verified})

    boxes = []
    for line in lines:
        for m in _CHECK.finditer(line):
            boxes.append({"label": m.group("label").strip(), "checked": bool(_CHECKED.search(m.group("mark")))})

    emails = sorted({e for m in EMAIL_RE.finditer(flat) if (e := normalize_email(m.group(0)))})
    phones = []
    for m in re.finditer(r"(?<![\w.])\+?\d[\d\s\-().]{7,18}\d(?![\w])", flat):
        p = normalize_phone(m.group(0))
        if p and p not in phones and not DATE_RE.fullmatch(m.group(0).strip()):
            phones.append(p)
    dates = []
    for m in DATE_RE.finditer(flat):
        d = iso_date(m.group(0))
        if d and d not in dates:
            dates.append(d)

    filled = sum(1 for p in pairs if not p["empty"])
    empty = len(pairs) - filled
    title = _title(lines)
    fields = {"form_title": title}
    extra = {"key_values": pairs, "checkboxes": boxes, "emails": emails, "phones": phones, "dates": dates,
             "filled_count": filled, "empty_count": empty}
    warns: List[str] = []
    unverified = [p["label"] for p in pairs if p["verified"] is False]
    if unverified:
        warns.append(f"values_not_confirmed_by_second_ocr: {', '.join(unverified[:6])}")
    if not pairs:
        warns.append("no_key_value_pairs_found")
    elif pairs and filled / len(pairs) < 0.5:
        warns.append(f"many_empty_fields: {empty}/{len(pairs)} labels have no value")
    env = build_envelope("form", fields, REQUIRED, ocr, extra=extra, warnings=warns)
    env["fields"] = {k: env["fields"].get(k) for k in FORM_SCHEMA}
    return env


def process_form(source, filename: Optional[str] = None) -> Dict[str, Any]:
    try:
        ocr = ocr_document(source, filename, psm_order=(4, 6, 3, 11))
    except Exception as exc:
        return {"document_type": "form", "extraction_status": "failed",
                "fields": {k: ([] if k in ("key_values", "checkboxes", "emails", "phones", "dates") else None) for k in FORM_SCHEMA},
                "field_details": {}, "missing_required_fields": list(REQUIRED),
                "warnings": [f"{type(exc).__name__}: {exc}"], "ocr_confidence": None, "page_count": 0, "raw_text": ""}
    return extract_form_from_text(ocr)


if __name__ == "__main__":
    import json, sys
    print(json.dumps(process_form(sys.argv[1]), indent=2, ensure_ascii=False))
