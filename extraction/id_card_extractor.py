"""id_card_extractor.py - fixed-schema extraction for ID cards.

Subtypes: aadhaar, employee, student, company, other.
Schema (always present, null when not found):
  id_type, name, id_number, dob, gender, address, phone, email,
  organization, designation_or_course, department, blood_group, valid_until

Aadhaar numbers are validated with the Verhoeff checksum and MASKED by default
(XXXX XXXX 1234) because they are sensitive personal data - pass mask_aadhaar=False to disable.
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from docai_common import (
    DATE_RE, EMAIL_RE, FieldResult, KV, OCRResult, build_envelope, find_date_in, iso_date, kv_find,
    normalize_email, normalize_phone, ocr_document, parse_kv, plausible_person, verhoeff_valid,
)

ID_SCHEMA = ("id_type", "name", "id_number", "dob", "gender", "address", "phone", "email",
             "organization", "designation_or_course", "department", "blood_group", "valid_until")
REQUIRED = ("id_type", "name", "id_number")

# ------------------------------------------------------------------ type detection
_TYPE_KEYWORDS = {
    "aadhaar": [r"aadhaa?r", r"uidai", r"unique identification", r"\bvid\b", r"आधार", r"मेरा आधार"],
    "student": [r"\bstudent\b", r"\broll\b", r"enrol+ment", r"\bcollege\b", r"\buniversity\b",
                r"\bschool\b", r"\bcourse\b", r"\bsemester\b", r"\bprogramme?\b"],
    "employee": [r"\bemployee\b", r"\bemp\.?\s*(?:id|no|code)", r"\bdesignation\b", r"\bstaff\b",
                 r"\bdepartment\b", r"\bdept\b"],
    "company": [r"\bcompany\b", r"\bcorporate\b", r"\bvisitor\b", r"\bcontractor\b", r"\bbadge\b",
                r"\baccess\b", r"\bauthori[sz]ed\b"],
}
_AADHAAR_RE = re.compile(r"(?<!\d)([2-9]\d{3})[\s\-]?(\d{4})[\s\-]?(\d{4})(?!\d)")


def detect_id_type(text: str) -> str:
    low = text.lower()
    if any(re.search(p, low) for p in _TYPE_KEYWORDS["aadhaar"]):
        return "aadhaar"
    for m in _AADHAAR_RE.finditer(text):
        if verhoeff_valid("".join(m.groups())):
            return "aadhaar"
    scores = {t: sum(1 for p in pats if re.search(p, low)) for t, pats in _TYPE_KEYWORDS.items() if t != "aadhaar"}
    # an explicit "Student"/"Employee" word is a much stronger signal than generic words
    if re.search(r"\bstudent\b", low):
        scores["student"] += 3
    if re.search(r"\bemployee\b|\bemp\.?\s*(?:id|no|code)", low):
        scores["employee"] += 3
    best, score = max(scores.items(), key=lambda kv: kv[1])
    return best if score >= 2 else ("company" if scores["company"] >= 1 else "other")


# ------------------------------------------------------------------ individual fields
_ID_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-/_.]{2,24}")
_ID_LABELS = [
    r"^(emp(loyee)?|staff|worker|badge|card|student|member|visitor|contractor) ?(id|no|number|code|num)( no)?$",
    r"^(roll|enrol+ment|enrolment|admission|registration|reg|regn|usn|prn|id) ?(no|number|num|code)?$",
    r"^(id|identity) ?(no|number|card no|card number)$",
    r"^(emp|employee|staff|student) ?(id)?$",
    r"(id|roll|enrol+ment|admission|badge|registration) ?(no|number|code)",
]


def _aadhaar_candidates(text: str) -> List[Dict[str, Any]]:
    out = []
    for m in re.finditer(r"(?<![\dA-Za-z])([2-9OoIlSB$]\d{3}|[2-9][\dOoIlSB$]{3})[\s\-]{0,2}([\dOoIlSB$]{4})[\s\-]{0,2}([\dOoIlSB$]{4})(?!\d)", text):
        raw = "".join(m.groups())
        fixed = raw.translate(str.maketrans("OoIlSB$", "0011585"))
        if len(fixed) == 12 and fixed.isdigit() and fixed[0] in "23456789":
            out.append({"digits": fixed, "valid": verhoeff_valid(fixed), "repaired": fixed != raw, "pos": m.start()})
    return out


def _mask(digits: str) -> str:
    return f"XXXX XXXX {digits[-4:]}"


def extract_aadhaar_number(text: str, mask: bool) -> FieldResult:
    cands = _aadhaar_candidates(text)
    if not cands:
        return FieldResult()
    cands.sort(key=lambda c: (not c["valid"], c["pos"]))
    c = cands[0]
    shown = _mask(c["digits"]) if mask else f"{c['digits'][:4]} {c['digits'][4:8]} {c['digits'][8:]}"
    flags = [] if c["valid"] else ["aadhaar_checksum_invalid"]
    if c["repaired"]:
        flags.append("info:digits_ocr_repaired")
    return FieldResult(shown, "high" if c["valid"] else "low", "12-digit number (Verhoeff %s)" %
                       ("ok" if c["valid"] else "FAILED"), None, flags)


def _repair_id_token(tok: str) -> tuple[str, bool]:
    """'1ID75422' -> 'ID75422' (stray leading 1), '1D55163' -> 'ID55163' (I misread as 1)."""
    m = re.fullmatch(r"1([A-Z]{2,4})(\d{3,})", tok)
    if m:
        return m.group(1) + m.group(2), True
    m = re.fullmatch(r"1([A-Z])(\d{4,})", tok)
    if m:
        return "I" + m.group(1) + m.group(2), True
    return tok, False


def extract_generic_id_number(kvs: List[KV], lines: List[str]) -> FieldResult:
    for pat in _ID_LABELS:
        for kv in kvs:
            if not kv.value or not re.search(pat, kv.label):
                continue
            if re.search(r"(father|mother|phone|mobile|aadhaar|pan|account|pin)", kv.label):
                continue
            m = _ID_TOKEN.search(kv.value.replace(" ", "") if re.fullmatch(r"[A-Za-z0-9 \-/]+", kv.value) and
                                 len(kv.value.split()) <= 3 and re.search(r"\d", kv.value) else kv.value)
            if m and re.search(r"\d", m.group(0)):
                tok, fixed = _repair_id_token(m.group(0).strip(".-/_"))
                return FieldResult(tok, "low" if fixed else "high", f"{kv.raw_label} -> {kv.value}", kv.line_idx,
                                   ["id_number_ocr_repaired"] if fixed else [])
    return FieldResult()


def extract_dob(kvs: List[KV], text: str) -> FieldResult:
    kv = kv_find(kvs, [r"^(dob|d o b|date of birth|birth date|born|date birth)$", r"birth"])
    if kv:
        d = find_date_in(kv.value) or iso_date(kv.value)
        if d:
            return FieldResult(d, "high", f"{kv.raw_label} -> {kv.value}", kv.line_idx)
        y = re.search(r"(?<!\d)(19|20)\d{2}(?!\d)", kv.value)
        if y:
            return FieldResult(y.group(0), "medium", kv.value, kv.line_idx, ["info:year_of_birth_only"])
    m = re.search(r"(?i)(?:dob|d\.o\.b\.?|date\s*of\s*birth|birth)\s*[:/\-]?\s*(" + DATE_RE.pattern + ")", text)
    if m:
        d = iso_date(m.group(1))
        if d:
            return FieldResult(d, "medium", m.group(0), None)
    m = re.search(r"(?i)year\s*of\s*birth\s*[:\-]?\s*((?:19|20)\d{2})", text)
    if m:
        return FieldResult(m.group(1), "medium", m.group(0), None, ["info:year_of_birth_only"])
    return FieldResult()


def extract_gender(kvs: List[KV], text: str) -> FieldResult:
    kv = kv_find(kvs, [r"^(gender|sex)$"])
    src = kv.value if kv else ""
    m = re.search(r"(?i)\b(female|male|transgender|f|m)\b", src)
    if m:
        g = m.group(1).lower()
        return FieldResult({"f": "Female", "m": "Male"}.get(g, g.capitalize()), "high", src, kv.line_idx)
    m = re.search(r"(?i)(?<![A-Za-z])(female|male|transgender)(?![A-Za-z])", text)
    if m:
        return FieldResult(m.group(1).capitalize(), "medium", m.group(0), None)
    return FieldResult()


_ADDR_STOP = re.compile(r"(?i)^\s*(?:phone|mobile|email|e-mail|dob|date|gender|blood|valid|signature|issued|name|"
                        r"emp|id\b|roll|designation|department)\b")
_PIN = re.compile(r"(?<!\d)\d{6}(?!\d)")


def extract_address(lines: List[str], kvs: List[KV]) -> FieldResult:
    for i, line in enumerate(lines):
        m = re.search(r"(?i)\b(?:address|addr|residence)\b\s*[:\-]?\s*(.*)$", line)
        if not m:
            continue
        parts = [m.group(1).strip()] if m.group(1).strip() else []
        for j in range(i + 1, min(i + 5, len(lines))):
            seg = lines[j].strip()
            if not seg or _ADDR_STOP.match(seg) or re.match(r"^[A-Za-z ]{2,24}\s*:", seg):
                break
            parts.append(re.split(r"\s{3,}", seg)[0])
            if _PIN.search(seg):
                break
        addr = re.sub(r"\s+", " ", ", ".join(p.strip(" ,") for p in parts if p)).strip(" ,")
        if len(addr) >= 8:
            return FieldResult(addr, "high" if _PIN.search(addr) else "medium", f"Address @ line {i}", i)
    return FieldResult()


def extract_phone(kvs: List[KV], text: str) -> FieldResult:
    kv = kv_find(kvs, [r"(mobile|phone|contact|mob|tel|emergency)"])
    if kv:
        for cand in re.findall(r"\+?\d[\d\s\-().]{7,18}\d", kv.value):
            p = normalize_phone(cand)
            if p:
                return FieldResult(p, "high", f"{kv.raw_label} -> {kv.value}", kv.line_idx)
    return FieldResult()


def extract_email(text: str) -> FieldResult:
    for m in EMAIL_RE.finditer(text):
        e = normalize_email(m.group(0))
        if e:
            return FieldResult(e, "high", m.group(0), None)
    return FieldResult()


_BLOOD = re.compile(r"(?i)blood\s*(?:group|grp|type)?\s*[:\-]?\s*((?:AB|A|B|O)\s*(?:\+|-|–|positive|negative|\+ve|-ve))")


_BLOOD_VAL = re.compile(r"(?i)^\W*((?:AB|A|B|O)\s*(?:\+|-|–|—|positive|negative|\+ve|-ve))")


def extract_blood(text: str, kvs: Optional[List[KV]] = None) -> FieldResult:
    m = None
    kv = kv_find(kvs or [], [r"blood"])
    if kv:
        m = _BLOOD_VAL.match(kv.value)
    if not m:
        m = _BLOOD.search(text) or re.search(r"(?i)blood[^\n:]{0,12}[^A-Za-z0-9\n]{1,6}((?:AB|A|B|O)\s*(?:\+|-|–|—|positive|negative))", text)
    if not m:
        return FieldResult()
    v = re.sub(r"\s+", "", m.group(1).upper()).replace("–", "-").replace("—", "-")
    v = v.replace("POSITIVE", "+").replace("NEGATIVE", "-").replace("+VE", "+").replace("-VE", "-")
    return FieldResult(v, "high", m.group(0), None)


def extract_valid_until(kvs: List[KV]) -> FieldResult:
    kv = kv_find(kvs, [r"(valid|validity|expiry|expires|exp date|valid till|valid upto|valid until)"])
    if kv:
        d = find_date_in(kv.value)
        if d:
            return FieldResult(d, "high", f"{kv.raw_label} -> {kv.value}", kv.line_idx)
    return FieldResult()


_ORG_WORDS = re.compile(r"(?i)\b(pvt|private|ltd|limited|llp|inc|corp|technolog\w*|solutions|systems|software|"
                        r"university|college|institute|school|academy|vidyalaya|industries|enterprises|"
                        r"services|labs?|bank|group|infotech|consulting)\b")


def _garbled(name: str) -> bool:
    toks = [t for t in re.split(r"\s+", name) if t]
    short = [t for t in toks if len(re.sub(r"\W", "", t)) <= 2 and t.lower() not in {"of", "&", "and", "the", "co", "llp"}]
    return bool(re.search(r"[\]\[{}|<>~^]", name)) or len(short) >= 2 or sum(c.isalpha() for c in name) / max(1, len(name)) < 0.8


def extract_organization(kvs: List[KV], lines: List[str]) -> FieldResult:
    r = _extract_organization(kvs, lines)
    if r.value and _garbled(r.value):
        r.confidence = "low"
        r.flags.append("organization_text_looks_garbled")
    return r


def _extract_organization(kvs: List[KV], lines: List[str]) -> FieldResult:
    kv = kv_find(kvs, [r"^(company|organi[sz]ation|employer|institute|institution|college|university|school)( name)?$"])
    if kv:
        return FieldResult(kv.value, "high", f"{kv.raw_label} -> {kv.value}", kv.line_idx)
    for i, line in enumerate(lines[:6]):
        s = line.strip()
        if _ORG_WORDS.search(s) and not re.search(r"(?i)id card|identity|^\s*(name|emp)", s) and 4 <= len(s) <= 70 \
                and ":" not in s:
            return FieldResult(re.sub(r"\s{2,}.*$", "", s), "medium", "header line", i)
    return FieldResult()


# ------------------------------------------------------------------ names
def _aadhaar_name(lines: List[str]) -> FieldResult:
    """Aadhaar cards carry no 'Name:' label - the name is the person-like line just above DOB / YOB."""
    anchor = None
    for i, line in enumerate(lines):
        if re.search(r"(?i)\b(dob|d\.o\.b|date\s*of\s*birth|year\s*of\s*birth)\b", line):
            anchor = i
            break
    order = list(range(anchor - 1, max(-1, anchor - 5), -1)) if anchor is not None else range(len(lines))
    for i in order:
        # S/O, D/O and C/O lines sit between name and DOB on some layouts
        cand = re.split(r"\s{3,}", lines[i].strip())[0]
        n = plausible_person(cand) or plausible_person(" ".join(w[:1].upper() + w[1:] for w in cand.split()))
        if n:
            return FieldResult(n, "medium", f"line above DOB: {lines[i].strip()}", i)
    return FieldResult()


def extract_name(kvs: List[KV], lines: List[str], id_type: str) -> FieldResult:
    kv = kv_find(kvs, [r"^(full |employee |student |holder |cardholder |visitor |candidate |card holder )?name( of (the )?(employee|student|holder|candidate))?$",
                       r"^name$", r"(employee|student|holder) name"],
                 exclude=[r"father", r"mother", r"company", r"college", r"school", r"organi", r"guardian",
                          r"spouse", r"university", r"institute"])
    if kv:
        n = re.sub(r"(?i)^(mr|mrs|ms|miss|dr|shri|smt)\.?\s+", "", kv.value).strip(" .,")
        if re.fullmatch(r"[A-Za-z][A-Za-z.' \-]{1,50}", n) and len(n.split()) <= 5:
            return FieldResult(n.title() if n.isupper() else n, "high", f"{kv.raw_label} -> {kv.value}", kv.line_idx)
    if id_type == "aadhaar" or id_type == "other":
        return _aadhaar_name(lines)
    return FieldResult()


# ------------------------------------------------------------------ main
def extract_id_card_from_text(ocr: OCRResult, mask_aadhaar: bool = True) -> Dict[str, Any]:
    lines = [l.rstrip() for l in ocr.text.splitlines()]
    flat = "\n".join(l.strip() for l in lines)
    kvs = parse_kv(lines, canon=True)
    id_type = detect_id_type(flat)

    if id_type == "aadhaar":
        id_number = extract_aadhaar_number(flat, mask_aadhaar)
    else:
        id_number = extract_generic_id_number(kvs, lines)
        if not id_number.value:                                  # unlabelled but Verhoeff-valid Aadhaar
            alt = extract_aadhaar_number(flat, mask_aadhaar)
            if alt.value and alt.confidence == "high":
                id_type, id_number = "aadhaar", alt

    desig = kv_find(kvs, [r"^(designation|position|role|title|post)$", r"^(course|program(me)?|class|branch|stream|degree)$"])
    dept = kv_find(kvs, [r"^(department|dept|division|section|team)$"])
    fields = {
        "id_type": FieldResult(id_type, "medium" if id_type == "other" else "high", "keyword/pattern detection"),
        "name": extract_name(kvs, lines, id_type),
        "id_number": id_number,
        "dob": extract_dob(kvs, flat),
        "gender": extract_gender(kvs, flat),
        "address": extract_address(lines, kvs),
        "phone": extract_phone(kvs, flat),
        "email": extract_email(flat),
        "organization": extract_organization(kvs, lines) if id_type != "aadhaar" else FieldResult(),
        "designation_or_course": FieldResult(desig.value, "high", desig.raw_label, desig.line_idx) if desig else FieldResult(),
        "department": FieldResult(dept.value, "high", dept.raw_label, dept.line_idx) if dept else FieldResult(),
        "blood_group": extract_blood(flat, kvs),
        "valid_until": extract_valid_until(kvs),
    }
    required = list(REQUIRED) + (["dob"] if id_type == "aadhaar" else [])
    warns: List[str] = []
    if id_type == "other":
        warns.append("id_type_unrecognised")
    env = build_envelope("id_card", fields, required, ocr, warnings=warns,
                         critical=list(required) + ["dob", "valid_until", "phone"])
    env["fields"] = {k: env["fields"].get(k) for k in ID_SCHEMA}
    return env


def process_id_card(source, filename: Optional[str] = None, mask_aadhaar: bool = True) -> Dict[str, Any]:
    try:
        # cards are small and dense: block mode (6) first, then column/sparse modes
        ocr = ocr_document(source, filename, psm_order=(6, 4, 11, 3))
    except Exception as exc:                                   # never crash the service
        return {"document_type": "id_card", "extraction_status": "failed", "fields": {k: None for k in ID_SCHEMA},
                "field_details": {}, "missing_required_fields": list(REQUIRED),
                "warnings": [f"{type(exc).__name__}: {exc}"], "ocr_confidence": None, "page_count": 0, "raw_text": ""}
    return extract_id_card_from_text(ocr, mask_aadhaar)


if __name__ == "__main__":
    import json, sys
    print(json.dumps(process_id_card(sys.argv[1]), indent=2, ensure_ascii=False))
