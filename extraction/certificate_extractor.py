"""certificate_extractor.py - fixed-schema extraction for marksheets and degree certificates.

certificate_type: 10th_marksheet | 12th_marksheet | degree_certificate | marksheet | other
Schema (always present, null when not found):
  certificate_type, holder_name, father_name, mother_name, institution_or_board, exam_or_degree,
  roll_number, registration_number, year_of_passing, marks_obtained, total_marks, percentage, cgpa,
  result, division_or_grade, issue_date, subjects[]
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from docai_common import (
    FieldResult, KV, OCRResult, build_envelope, current_year, find_date_in, iso_date, kv_find,
    ocr_document, parse_kv, plausible_person,
)

CERT_SCHEMA = ("certificate_type", "holder_name", "father_name", "mother_name", "institution_or_board",
               "exam_or_degree", "roll_number", "registration_number", "year_of_passing", "marks_obtained",
               "total_marks", "percentage", "cgpa", "result", "division_or_grade", "issue_date", "subjects")
REQUIRED = ("certificate_type", "holder_name", "institution_or_board", "year_of_passing")

_ORG = re.compile(r"(?i)\b(board|university|institute|college|school|council|vidyalaya|vidyapeeth|academy|"
                  r"commission|directorate|iit|nit|iiit)\b")
_MONTHS = r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_DEGREE_RE = re.compile(r"(?i)\b((?:bachelor|master|doctor)(?:s)?\s+of\s+[A-Za-z&]+(?:\s+(?:in\s+)?[A-Za-z&]+){0,4}|"
                        r"b\.?\s?tech|m\.?\s?tech|b\.?\s?sc|m\.?\s?sc|b\.?\s?com|m\.?\s?com|b\.?\s?e\b|bca|mca|bba|mba|ph\.?\s?d)")


# ------------------------------------------------------------------ type
def detect_certificate_type(text: str) -> str:
    low = re.sub(r"\s+", " ", text.lower())
    if re.search(r"senior (school|secondary)|higher secondary|class[\s-]*(xii|12)\b|\b12th\b|\bxii\b|\bhsc\b|\bpuc\b|\bisc\b|\baissce\b", low):
        return "12th_marksheet"
    if re.search(r"secondary school|class[\s-]*(x|10)\b|\b10th\b|matriculation|\bsslc\b|\bssc\b|\baisse\b|high school", low):
        return "10th_marksheet"
    if re.search(r"intermediate", low) and not re.search(r"bachelor|master|degree", low):
        return "12th_marksheet"
    if re.search(r"bachelor|master of|doctor of|convocation|degree|b\.?\s?tech|m\.?\s?tech|\bph\.?d", low):
        return "degree_certificate"
    if re.search(r"mark ?sheet|statement of marks|grade card|marks obtained|semester", low):
        return "marksheet"
    return "other"


# ------------------------------------------------------------------ fields
def extract_holder_name(kvs: List[KV], lines: List[str]) -> FieldResult:
    kv = kv_find(kvs, [r"^(name of (the )?(candidate|student|holder|examinee)|candidate( s)? name|student( s)? name|"
                       r"name of candidate|name)$", r"(candidate|student|holder)( s)? name", r"^name$"],
                 exclude=[r"father", r"mother", r"guardian", r"school", r"college", r"institution", r"board",
                          r"university", r"subject"])
    if kv:
        n = re.sub(r"(?i)^(mr|mrs|ms|miss|kum|shri|smt)\.?\s+", "", kv.value).strip(" .,")
        if re.fullmatch(r"[A-Za-z][A-Za-z.' \-]{2,50}", n):
            return FieldResult(n.title() if n.isupper() else n, "high", f"{kv.raw_label} -> {kv.value}", kv.line_idx)
    for i, line in enumerate(lines):
        m = re.search(r"(?i)(?:certif(?:y|ies)\s+that|awarded\s+to|conferred\s+(?:up)?on|presented\s+to|this is to certify that)\s*[:,]?\s*(.*)$", line)
        if m:
            cand = m.group(1).strip()
            names = [cand] if cand else []
            names += [lines[j].strip() for j in range(i + 1, min(i + 3, len(lines))) if lines[j].strip()]
            for c in names:
                n = plausible_person(re.sub(r"(?i)^(mr|mrs|ms|miss|kum|shri|smt)\.?\s+", "", c))
                if n:
                    return FieldResult(n, "high", f"after '{m.group(0)[:30].strip()}'", i)
    return FieldResult()


def extract_parent(kvs: List[KV], who: str) -> FieldResult:
    pat = {"father": [r"father", r"s o\b", r"son of", r"d o\b", r"daughter of", r"guardian"],
           "mother": [r"mother"]}[who]
    kv = kv_find(kvs, [p for p in pat])
    if kv and who == "father" and "mother" in kv.label:
        kv = None
    if kv:
        n = re.sub(r"(?i)^(mr|mrs|ms|shri|smt)\.?\s+", "", kv.value).strip(" .,")
        return FieldResult(n.title() if n.isupper() else n, "high", f"{kv.raw_label} -> {kv.value}", kv.line_idx)
    return FieldResult()


def extract_institution(kvs: List[KV], lines: List[str]) -> FieldResult:
    kv = kv_find(kvs, [r"^(name of )?(the )?(board|university|institution|institute|school|college)( name)?$",
                       r"(board|university|institution) name", r"^(issued by|awarding body)$"])
    if kv:
        return FieldResult(kv.value, "high", f"{kv.raw_label} -> {kv.value}", kv.line_idx)
    for i, line in enumerate(lines[:12]):
        s = re.sub(r"\s{2,}.*$", "", line.strip())
        if _ORG.search(s) and not re.search(r"(?i)certificate|marksheet|mark sheet|statement of|this is to|degree of|awarded", s) \
                and 6 <= len(s) <= 90 and ":" not in s:
            return FieldResult(s, "medium", "header line", i)
    for i, line in enumerate(lines[:12]):          # header that also says 'Certificate' etc.
        s = line.strip()
        m = re.search(r"((?:[A-Z][A-Za-z.&']+\s+){0,6}(?:Board|University|Institute|College|Council)(?:\s+(?:of|for|&)\s+[A-Z][A-Za-z.&']+){0,5})", s)
        if m and len(m.group(1)) > 8:
            return FieldResult(m.group(1).strip(), "low", "header pattern", i, ["institution_inferred"])
    return FieldResult()


def extract_exam_or_degree(kvs: List[KV], lines: List[str], text: str) -> FieldResult:
    kv = kv_find(kvs, [r"^(name of )?(the )?(examination|exam|degree|course|programme|program|qualification|class)$",
                       r"(examination|degree|course) name"], exclude=[r"roll", r"year", r"date"])
    if kv:
        return FieldResult(kv.value, "high", f"{kv.raw_label} -> {kv.value}", kv.line_idx)
    for i, line in enumerate(lines):
        m = re.search(r"(?i)(secondary school examination|senior school certificate examination|"
                      r"senior secondary (?:school )?(?:certificate )?examination|higher secondary (?:school )?(?:certificate )?examination|"
                      r"(?:all india )?secondary school certificate)", line)
        if m:
            return FieldResult(re.sub(r"\s+", " ", m.group(1)).title(), "medium", line.strip(), i)
        m = re.search(r"(?i)((?:bachelor|master|doctor)(?:s)?\s+of\s+[A-Za-z&]+(?:\s+(?:and\s+)?[A-Za-z&]+){0,3}(?:\s*\([^)]+\))?)", line)
        if m:
            deg = re.split(r"(?i)\s+(?:has|have|with|in the|on|from|during|having|was|and has)\b", m.group(1))[0]
            return FieldResult(deg.strip(" ,."), "medium", line.strip(), i)
        m = _DEGREE_RE.search(line)
        if m and re.search(r"(?i)degree|awarded|conferred|programme|course", line):
            return FieldResult(m.group(1).strip(), "low", line.strip(), i)
    return FieldResult()


def _tok_after(kv_value: str) -> Optional[str]:
    m = re.search(r"[A-Za-z0-9][A-Za-z0-9\-/_.]{2,24}", kv_value)
    return m.group(0).strip(".-/_") if m and re.search(r"\d", m.group(0)) else None


def extract_roll(kvs: List[KV]) -> FieldResult:
    kv = kv_find(kvs, [r"^(roll|seat|hall ticket|candidate id|exam) ?(no|number|num|code)?$", r"roll ?(no|number)",
                       r"(seat|hall ticket) ?(no|number)", r"^(roll)$"],
                 exclude=[r"registration", r"enrol"])
    if kv:
        v = _tok_after(kv.value.replace(" ", "") if re.fullmatch(r"[A-Za-z0-9 \-/]+", kv.value) else kv.value)
        if v:
            return FieldResult(v, "high", f"{kv.raw_label} -> {kv.value}", kv.line_idx)
    return FieldResult()


def extract_registration(kvs: List[KV]) -> FieldResult:
    kv = kv_find(kvs, [r"(registration|regn|reg|enrol+ment|enrolment|prn|usn) ?(no|number|num|id)?$"],
                 exclude=[r"roll"])
    if kv:
        v = _tok_after(kv.value.replace(" ", "") if re.fullmatch(r"[A-Za-z0-9 \-/]+", kv.value) else kv.value)
        if v:
            return FieldResult(v, "high", f"{kv.raw_label} -> {kv.value}", kv.line_idx)
    return FieldResult()


def extract_year(kvs: List[KV], text: str, issue: Optional[str]) -> FieldResult:
    now = current_year()
    kv = kv_find(kvs, [r"year of (passing|examination|completion)", r"passing year", r"^(year|session|exam year|examination year)$",
                       r"(month and year|held in|examination held)", r"graduation year"])
    if kv:
        ys = [int(y) for y in re.findall(r"(?<!\d)((?:19|20)\d{2})(?!\d)", kv.value) if 1950 <= int(y) <= now + 1]
        if ys:
            return FieldResult(str(ys[-1]), "high", f"{kv.raw_label} -> {kv.value}", kv.line_idx)
    m = re.search(rf"(?i)(?:{_MONTHS})[\s,\-]*((?:19|20)\d{{2}})", text)
    if m:
        y = int(m.group(1))
        if 1950 <= y <= now + 1:
            return FieldResult(str(y), "medium", m.group(0), None)
    if issue:
        return FieldResult(issue[:4], "low", "taken from issue date", None, ["year_from_issue_date"])
    return FieldResult()


def extract_issue_date(kvs: List[KV], text: str) -> FieldResult:
    kv = kv_find(kvs, [r"(date of issue|issue date|issued on|date issued|date of declaration|declared on|^date$|^dated$|convocation date|date of award)"])
    if kv:
        d = find_date_in(kv.value) or iso_date(kv.value)
        if d:
            return FieldResult(d, "high", f"{kv.raw_label} -> {kv.value}", kv.line_idx)
    return FieldResult()


_NUM = r"(\d{1,4}(?:\.\d{1,2})?)"


def extract_marks(kvs: List[KV], text: str) -> Dict[str, FieldResult]:
    out: Dict[str, FieldResult] = {k: FieldResult() for k in ("marks_obtained", "total_marks", "percentage", "cgpa")}
    kv = kv_find(kvs, [r"(total )?marks obtained", r"^(total|grand total|aggregate|total marks)$", r"^obtained marks$"])
    if kv:
        m = re.search(rf"{_NUM}\s*(?:/|out of|of)\s*{_NUM}", kv.value)
        if m:
            out["marks_obtained"] = FieldResult(float(m.group(1)), "high", kv.value, kv.line_idx)
            out["total_marks"] = FieldResult(float(m.group(2)), "high", kv.value, kv.line_idx)
        else:
            m = re.match(_NUM, kv.value)
            if m:
                out["marks_obtained"] = FieldResult(float(m.group(1)), "high", f"{kv.raw_label} -> {kv.value}", kv.line_idx)
    kv = kv_find(kvs, [r"(maximum|max|total) marks$", r"^max(imum)? marks", r"out of"])
    if kv and not out["total_marks"].value:
        m = re.match(_NUM, kv.value)
        if m:
            out["total_marks"] = FieldResult(float(m.group(1)), "high", f"{kv.raw_label} -> {kv.value}", kv.line_idx)
    kv = kv_find(kvs, [r"percentage|percent|^per cent$|^%$"])
    pm = re.search(rf"{_NUM}\s*%", kv.value) if kv else None
    if kv and not pm:
        pm = re.match(_NUM, kv.value)
    if pm and 0 <= float(pm.group(1)) <= 100:
        out["percentage"] = FieldResult(float(pm.group(1)), "high", f"{kv.raw_label} -> {kv.value}", kv.line_idx)
    elif (m := re.search(rf"(?i)percentage\D{{0,12}}{_NUM}", text)) and float(m.group(1)) <= 100:
        out["percentage"] = FieldResult(float(m.group(1)), "medium", m.group(0), None)
    kv = kv_find(kvs, [r"^(cgpa|cpi|sgpa|gpa|grade point average|cumulative grade point average)$", r"cgpa|cpi"])
    cm = re.search(rf"{_NUM}", kv.value) if kv else None
    if cm and 0 < float(cm.group(1)) <= 10:
        out["cgpa"] = FieldResult(float(cm.group(1)), "high", f"{kv.raw_label} -> {kv.value}", kv.line_idx)
    # "456 / 500" style totals when no label matched
    if not out["marks_obtained"].value:
        m = re.search(rf"(?i)(?:total|aggregate|grand total)[^\n\d]{{0,25}}{_NUM}\s*(?:/|out of)\s*{_NUM}", text)
        if m and float(m.group(1)) <= float(m.group(2)):
            out["marks_obtained"] = FieldResult(float(m.group(1)), "medium", m.group(0), None)
            out["total_marks"] = FieldResult(float(m.group(2)), "medium", m.group(0), None)
    return out


def extract_result(kvs: List[KV], text: str) -> FieldResult:
    kv = kv_find(kvs, [r"^(result|final result|status|result status|remarks)$"])
    src = kv.value if kv else ""
    m = re.search(r"(?i)\b(passed|pass|failed|fail|qualified|compartment|essential repeat|promoted)\b", src)
    if m:
        return FieldResult(m.group(1).upper() if m.group(1).lower() in ("pass", "fail") else m.group(1).title(),
                           "high", src, kv.line_idx)
    m = re.search(r"(?i)\b(passed|pass|failed|qualified|compartment|essential repeat)\b", text)
    return FieldResult(m.group(1).title(), "low", m.group(0), None) if m else FieldResult()


def extract_division(kvs: List[KV], text: str) -> FieldResult:
    kv = kv_find(kvs, [r"^(division|class|grade|class awarded|honou?rs|distinction)$", r"division|grade awarded"],
                 exclude=[r"exam"])
    rx = r"(?i)\b((?:first|second|third)\s+(?:division|class)|distinction|pass class|[A-E][12]?\s+grade|grade\s+[A-E][12]?\+?|"
    rx += r"with\s+(?:honou?rs|distinction)|first class(?: with distinction)?)\b"
    if kv:
        m = re.search(rx, kv.value) or re.match(r"(?i)^(?:grade\s+)?([A-E][12]?\+?|O|S)$", kv.value.strip())
        return FieldResult(kv.value.strip(), "high", f"{kv.raw_label} -> {kv.value}", kv.line_idx)
    m = re.search(rx, text)
    return FieldResult(re.sub(r"\s+", " ", m.group(1)).title(), "medium", m.group(0), None) if m else FieldResult()


_SUBJ_LINE = re.compile(r"^\s*(?:\d{2,3}\s+)?(?P<name>[A-Za-z][A-Za-z .&()/\-]{2,38}?)\s{1,}(?P<nums>\d{1,3}(?:\s+\d{1,3}){0,3})\s*(?P<grade>[A-E][12]?\+?)?\s*$")
_SUBJ_SKIP = re.compile(r"(?i)^(total|grand|aggregate|percentage|result|marks|max|roll|name|date|subject|sr|s\.?no|serial|theory|practical|division|grade|cgpa|obtained)")


def extract_subjects(lines: List[str]) -> List[Dict[str, Any]]:
    subs = []
    for line in lines:
        s = line.strip()
        if len(s) > 70:
            continue
        m = _SUBJ_LINE.match(re.sub(r"\s{2,}", "  ", s))
        if not m:
            continue
        name = m.group("name").strip(" .-")
        if _SUBJ_SKIP.match(name) or len(name.split()) > 5:
            continue
        nums = [int(n) for n in m.group("nums").split()]
        if len(nums) >= 2:
            mx, ob = max(nums[:2]), min(nums[:2])
        else:
            mx, ob = None, nums[0]
        if mx is not None and ob > mx or ob > 100 and mx is None:
            continue
        subs.append({"subject": name, "marks_obtained": ob, "max_marks": mx})
    return subs


# ------------------------------------------------------------------ validation
def _validate(fields: Dict[str, FieldResult], subjects: List[Dict[str, Any]]) -> List[str]:
    w: List[str] = []
    ob, tot = fields["marks_obtained"].value, fields["total_marks"].value
    pct, cg = fields["percentage"].value, fields["cgpa"].value
    if ob is not None and tot is not None:
        if ob > tot:
            w.append("marks_obtained_exceeds_total")
        elif pct is not None and abs(ob / tot * 100 - pct) > 1.5:
            w.append(f"percentage_mismatch: {ob}/{tot} = {ob / tot * 100:.1f}% but printed {pct}%")
    if subjects and ob is not None:
        s = sum(x["marks_obtained"] for x in subjects)
        if abs(s - ob) > 0.5 and len(subjects) >= 3:
            w.append(f"subject_sum_mismatch: subjects add to {s} but total is {ob}")
    y = fields["year_of_passing"].value
    if y and not (1950 <= int(y) <= current_year() + 1):
        w.append(f"implausible_year:{y}")
    return w


def extract_certificate_from_text(ocr: OCRResult) -> Dict[str, Any]:
    lines = [l.rstrip() for l in ocr.text.splitlines()]
    flat = "\n".join(l.strip() for l in lines)
    kvs = parse_kv(lines, canon=True)
    ctype = detect_certificate_type(flat)
    issue = extract_issue_date(kvs, flat)
    marks = extract_marks(kvs, flat)
    subjects = extract_subjects(lines) if ctype != "degree_certificate" else []
    fields = {
        "certificate_type": FieldResult(ctype, "low" if ctype == "other" else "high", "keyword detection"),
        "holder_name": extract_holder_name(kvs, lines),
        "father_name": extract_parent(kvs, "father"),
        "mother_name": extract_parent(kvs, "mother"),
        "institution_or_board": extract_institution(kvs, lines),
        "exam_or_degree": extract_exam_or_degree(kvs, lines, flat),
        "roll_number": extract_roll(kvs),
        "registration_number": extract_registration(kvs),
        "year_of_passing": extract_year(kvs, flat, issue.value),
        **marks,
        "result": extract_result(kvs, flat),
        "division_or_grade": extract_division(kvs, flat),
        "issue_date": issue,
    }
    warns = _validate(fields, subjects)
    if ctype == "other":
        warns.append("certificate_type_unrecognised")
    required = list(REQUIRED)
    if ctype.endswith("marksheet"):
        required.append("roll_number")
        if not any(fields[k].value is not None for k in ("marks_obtained", "percentage", "cgpa")):
            warns.append("no_marks_percentage_or_cgpa_found")
        if not subjects:
            warns.append("no_subject_table_parsed")
    elif ctype == "degree_certificate":
        required.append("exam_or_degree")
        if not any(fields[k].value is not None for k in ("roll_number", "registration_number", "issue_date", "cgpa")):
            warns.append("no_roll_registration_cgpa_or_issue_date_found")
    env = build_envelope("certificate", fields, required, ocr, extra={"subjects": subjects}, warnings=warns)
    env["fields"] = {k: env["fields"].get(k) for k in CERT_SCHEMA}
    return env


def process_certificate(source, filename: Optional[str] = None) -> Dict[str, Any]:
    try:
        ocr = ocr_document(source, filename, psm_order=(4, 6, 3, 11))
    except Exception as exc:
        return {"document_type": "certificate", "extraction_status": "failed",
                "fields": {k: ([] if k == "subjects" else None) for k in CERT_SCHEMA}, "field_details": {},
                "missing_required_fields": list(REQUIRED), "warnings": [f"{type(exc).__name__}: {exc}"],
                "ocr_confidence": None, "page_count": 0, "raw_text": ""}
    return extract_certificate_from_text(ocr)


if __name__ == "__main__":
    import json, sys
    print(json.dumps(process_certificate(sys.argv[1]), indent=2, ensure_ascii=False))
