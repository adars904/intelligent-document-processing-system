"""docai_common.py - shared building blocks for the ID-card, certificate and form extractors.

Re-uses the OCR core of invoice_extractor.py (loading, preprocessing, Tesseract, layout text)
so there is exactly one OCR implementation for the new extractors.

Public pieces
-------------
ocr_document(source)      -> OCRResult(text, mean_conf, page_count)
parse_kv(lines)           -> label/value pairs ("Name: Rahul", stacked labels, dotted leaders)
build_envelope(...)       -> the unified JSON result shape used by every class
verhoeff_valid/generate   -> Aadhaar checksum
"""
from __future__ import annotations

import datetime as _dt
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from invoice_extractor import (  # noqa: F401  (re-exported on purpose)
    DATE_RE, EMAIL_RE, FieldResult, InvoiceError, OCRError, config, ensure_lines,
    load_document, normalize_email, normalize_phone, parse_date, perform_ocr, preprocess_image,
)

Source = Union[str, os.PathLike, bytes]


# --------------------------------------------------------------------------- OCR wrapper
@dataclass
class OCRResult:
    text: str
    mean_conf: float
    page_count: int
    words: Optional[list] = None          # [(text, conf)] - used for per-field confidence
    alt_text: str = ""                    # independent 2nd OCR pass (different preprocessing) for cross-checking

    @property
    def agreement(self) -> Optional[float]:
        """Share of words (>=4 chars) of the main OCR pass that the 2nd pass also contains.
        ~1.0 for a clean scan; drops on blurred / low-resolution / noisy ones."""
        if not self.alt_text or not self.text:
            return None
        toks = [t.lower() for t in re.findall(r"[A-Za-z0-9]{4,}", self.text)]
        if len(toks) < 5:
            return None
        alt = self.alt_text.lower()
        return sum(1 for t in toks if t in alt) / len(toks)


def _materialise(source: Source, filename: Optional[str]) -> tuple[str, Optional[str]]:
    """invoice_extractor.load_document wants a path; write bytes to a temp file if needed."""
    if isinstance(source, (bytes, bytearray)):
        suffix = Path(filename).suffix if filename else ""
        fd, tmp = tempfile.mkstemp(suffix=suffix or ".bin")
        with os.fdopen(fd, "wb") as fh:
            fh.write(bytes(source))
        return tmp, tmp
    return str(source), None


def ocr_document(source: Source, filename: Optional[str] = None,
                 psm_order: Optional[Sequence[int]] = None, lang: str = "eng",
                 fix_dark: bool = True, verify: bool = True) -> OCRResult:
    """File/bytes (PDF, JPG, PNG) -> layout-preserving text + mean word confidence."""
    path, tmp = _materialise(source, filename)
    try:
        images = load_document(path)
    finally:
        if tmp and os.path.exists(tmp):
            os.remove(tmp)
    texts, alt_texts, conf_sum, n_words, all_words = [], [], 0.0, 0, []
    for i, img in enumerate(images):
        if fix_dark:   # white text on a coloured band (card headers, sidebars) -> dark text on light
            import cv2
            from resume_extractor import invert_dark_regions
            img = invert_dark_regions(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)) if img.ndim == 3 else img
        page = perform_ocr(preprocess_image(img), lang=lang,
                           psm_order=psm_order or config.OCR_PSM_ORDER, page_index=i)
        texts.append(page.text)
        if verify:    # same page, other preprocessing (no binarisation) and other page-segmentation mode
            try:
                first = (psm_order or config.OCR_PSM_ORDER)[0]
                alt = perform_ocr(preprocess_image(img, threshold=False), lang=lang,
                                  psm_order=(4 if first == 6 else 6,), page_index=i)
                alt_texts.append(alt.text)
            except Exception:
                pass
        conf_sum += sum(w.conf for w in page.words)
        n_words += len(page.words)
        all_words.extend((w.text, w.conf) for w in page.words)
    return OCRResult("\n\n".join(t for t in texts if t.strip()),
                     conf_sum / n_words if n_words else 0.0, len(images), all_words,
                     "\n\n".join(alt_texts))


# --------------------------------------------------------------------------- small helpers
def norm_label(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def snake(s: str) -> str:
    return re.sub(r"\s+", "_", norm_label(s))


def clean_value(v: str) -> str:
    v = re.sub(r"^[\s_.\-:|]+|[\s_|]+$", "", v or "")
    return re.sub(r"\s+", " ", v).strip()


def is_blank_fill(v: str) -> bool:
    return not re.search(r"[A-Za-z0-9]", v or "")


_MON = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
_MI = {m: i for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}


def iso_date(raw: str, dayfirst: bool = True, min_year: int = 1900) -> Optional[str]:
    """Any common date text -> YYYY-MM-DD.  Unlike invoice_extractor.parse_date this accepts birth
    years back to 1900 (invoices are never older than 1990, birth dates often are)."""
    s = re.sub(r"\s+", " ", (raw or "").strip().strip(",.:;"))
    if not s:
        return None

    def mk(y, m, d):
        y = int(y)
        if y < 100:
            y += 2000 if y <= 40 else 1900
        try:
            return _dt.date(y, int(m), int(d)).isoformat() if min_year <= y <= 2100 else None
        except ValueError:
            return None
    m = re.fullmatch(r"(\d{4})[/\-.](\d{1,2})[/\-.](\d{1,2})", s)
    if m:
        return mk(m.group(1), m.group(2), m.group(3))
    m = re.fullmatch(r"(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4}|\d{2})", s)
    if m:
        a, b, y = int(m.group(1)), int(m.group(2)), m.group(3)
        if a > 12 >= b:
            return mk(y, b, a)
        if b > 12 >= a:
            return mk(y, a, b)
        return mk(y, b, a) if dayfirst else mk(y, a, b)
    m = re.fullmatch(rf"(\d{{1,2}})(?:st|nd|rd|th)?[\s\-./,]*{_MON}[a-z]*[\s\-./,]*(\d{{4}}|\d{{2}})", s, re.I)
    if m:
        return mk(m.group(3), _MI[m.group(2)[:3].lower()], m.group(1))
    m = re.fullmatch(rf"{_MON}[a-z]*\.?[\s\-./]*(\d{{1,2}})(?:st|nd|rd|th)?,?[\s\-./]*(\d{{4}})", s, re.I)
    if m:
        return mk(m.group(3), _MI[m.group(1)[:3].lower()], m.group(2))
    return None


def find_date_in(text: str) -> Optional[str]:
    m = DATE_RE.search(text or "")
    return iso_date(m.group(0)) if m else None


PERSON_STOP = {
    "government", "india", "republic", "authority", "identification", "unique", "card", "identity",
    "employee", "student", "company", "university", "college", "school", "institute", "board",
    "department", "certificate", "marksheet", "statement", "marks", "name", "date", "birth", "male",
    "female", "address", "signature", "valid", "issued", "authorised", "authorized", "signatory",
    "principal", "director", "registrar", "controller", "examination", "secondary", "senior",
    "education", "limited", "ltd", "pvt", "private", "technologies", "solutions", "of", "the",
    "and", "to", "this", "that", "is", "certify", "awarded", "has", "been", "bachelor", "master",
    "technology", "science", "arts", "commerce", "engineering", "visitor", "contractor", "staff",
    "mobile", "phone", "email", "blood", "group", "roll", "number", "no", "id", "year", "result",
    "class", "grade", "division", "pass", "fail", "father", "mother", "dob", "gender", "photo",
}


def plausible_person(line: str) -> Optional[str]:
    t = re.sub(r"\s+", " ", line).strip(" ,;:|-.")
    toks = t.split()
    if not (2 <= len(toks) <= 4):
        return None
    if re.search(r"[\d@/\\()_=+<>{}\[\]:]", t):
        return None
    if any(not re.fullmatch(r"[A-Za-z][A-Za-z.'\-]*", k) for k in toks):
        return None
    if any(k.lower().strip(".") in PERSON_STOP for k in toks):
        return None
    if all(len(k.strip(".")) == 1 for k in toks):
        return None
    if not t.isupper() and not all(k[0].isupper() for k in toks):
        return None
    return " ".join(w.capitalize() if len(w) > 1 else w for w in t.split()) if (t.isupper() or t.islower()) else t


# --------------------------------------------------------------------------- label/value parser
@dataclass
class KV:
    label: str            # normalised label ("date of birth")
    raw_label: str
    value: str
    line_idx: int
    source: str           # "same_line" | "below" | "empty"


_PAIR = re.compile(r"^(?P<label>[A-Za-z][A-Za-z0-9 .'’/&()#\-]{0,44}?)\s*[:：]\s*(?P<value>.*)$")
_LEADER = re.compile(r"^(?P<label>[A-Za-z][A-Za-z0-9 .'’/&()#\-]{0,44}?)\s*(?:\.{3,}|_{3,}|…+)\s*(?P<value>.*)$")
_BAD_LABELS = {"http", "https", "mailto", "www", "note", "ps"}


# OCR turns ':' into '>', '=', ';', '—' or '=:' and pads it with wide gaps; fold all of that to ' : '
_SEP_FIX = re.compile(r"(?<=[A-Za-z0-9)])\s+(?:[:=>;§»~—–]\s*){1,3}(?=\S|$)")


def _segments(line: str) -> List[str]:
    line = _SEP_FIX.sub(" : ", line.strip())
    line = re.sub(r":\s{2,}(?=\S)", ": ", line)           # "Name :     Rahul" -> one segment
    return [s.strip() for s in re.split(r"\s{2,}", line) if s.strip()]


# Labels that may appear WITHOUT a colon ("Name        Rahul Sharma").  Only used when the segment
# is exactly such a label and another segment follows on the same row.
KNOWN_LABELS = re.compile(
    r"^(?:full name|name|name of (?:the )?\w+|father'?s? name|mother'?s? name|emp(?:loyee)? ?(?:id|no|code)|id no|roll no|"
    r"enrol+ment no|registration no|designation|department|dept|course|branch|class|blood group|"
    r"phone|mobile|contact|email|e-?mail|address|date of birth|dob|gender|sex|valid (?:till|upto|until)|valid thru|"
    r"issue date|date of issue|joining date|city|state|pin ?code|nationality|occupation)$", re.I)


CANON_LABELS = [
    "name", "full name", "father s name", "mother s name", "candidate s name", "student s name", "name of candidate",
    "roll no", "roll number", "registration no", "registration number", "enrolment no", "seat no", "emp id",
    "employee id", "id no", "designation", "department", "blood group", "phone", "mobile", "contact", "email",
    "address", "date of birth", "dob", "gender", "valid till", "valid upto", "valid until", "course", "branch",
    "year of passing", "year of examination", "total marks obtained", "marks obtained", "maximum marks",
    "total marks", "percentage", "result", "division", "grade", "cgpa", "date of issue", "issue date", "class",
    "examination", "board", "university", "institution", "company", "organization", "date of declaration",
]


def canon_label(nl: str) -> str:
    """'roll ne' -> 'roll no', 'tetal marks obtaleed' -> 'total marks obtained' (OCR typos in labels)."""
    if nl in CANON_LABELS or len(nl) < 4:
        return nl
    import difflib
    close = difflib.get_close_matches(nl, CANON_LABELS, n=1, cutoff=0.82)
    return close[0] if close else nl


def parse_kv(lines: Sequence[str], below: bool = True, canon: bool = False) -> List[KV]:
    """Extract label/value pairs.  Handles 'Label: value', 'Label ..... value', several pairs on
    one row (separated by 2+ spaces) and a label whose value sits on the next row."""
    out: List[KV] = []
    n = len(lines)
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        segs = _segments(line)
        # a colon label whose value was split into the next 2+-space segment: "Name :   Rahul"
        merged: List[str] = []
        for s in segs:
            if merged and re.search(r"[:：]\s*$", merged[-1]):
                merged[-1] = merged[-1] + " " + s
            else:
                merged.append(s)
        skip_next = False
        for si, seg in enumerate(merged):
            if skip_next:
                skip_next = False
                continue
            m = _PAIR.match(seg) or _LEADER.match(seg)
            if not m and KNOWN_LABELS.match(norm_label(seg)) and si + 1 < len(merged) \
                    and not KNOWN_LABELS.match(norm_label(merged[si + 1])) and not _PAIR.match(merged[si + 1]):
                out.append(KV(canon_label(norm_label(seg)) if canon else norm_label(seg), seg.strip(),
                              clean_value(merged[si + 1]), i, "same_line"))
                skip_next = True
                continue
            if not m:
                continue
            raw = m.group("label").strip()
            nl = canon_label(norm_label(raw)) if canon else norm_label(raw)
            if not nl or nl in _BAD_LABELS or len(nl) < 2 or len(nl.split()) > 6:
                continue
            val = clean_value(m.group("value"))
            if is_blank_fill(val):
                val = ""
            if val:
                out.append(KV(nl, raw, val, i, "same_line"))
                continue
            nxt = None
            if below:
                j = i + 1
                while j < n and not lines[j].strip():
                    j += 1
                    if j - i > 2:
                        break
                if j < n and lines[j].strip():
                    cand = _segments(lines[j])[0] if _segments(lines[j]) else ""
                    if cand and not _PAIR.match(cand) and not _LEADER.match(cand) and len(cand) < 90:
                        nxt = (j, clean_value(cand))
            if nxt and not is_blank_fill(nxt[1]):
                out.append(KV(nl, raw, nxt[1], nxt[0], "below"))
            else:
                out.append(KV(nl, raw, "", i, "empty"))
    return out


def kv_find(kvs: Sequence[KV], patterns: Sequence[str], exclude: Sequence[str] = ()) -> Optional[KV]:
    """First non-empty pair whose normalised label matches any regex (earlier patterns win)."""
    for pat in patterns:
        rx = re.compile(pat)
        for kv in kvs:
            if kv.value and rx.search(kv.label) and not any(re.search(e, kv.label) for e in exclude):
                return kv
    return None


# --------------------------------------------------------------------------- Verhoeff (Aadhaar)
_VD = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
       [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
       [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
       [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_VP = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
       [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
       [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]
_VINV = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]


def verhoeff_valid(num: str) -> bool:
    if not num.isdigit():
        return False
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _VD[c][_VP[i % 8][int(ch)]]
    return c == 0


def verhoeff_check_digit(num_without_check: str) -> str:
    c = 0
    for i, ch in enumerate(reversed(num_without_check)):
        c = _VD[c][_VP[(i + 1) % 8][int(ch)]]
    return str(_VINV[c])


# --------------------------------------------------------------------------- unified result
def _flex(value: str) -> str:
    return r"\s*".join(re.escape(t) for t in str(value).split()) if " " in str(value).strip() else re.escape(str(value))


def _present(text: str, value: str) -> bool:
    pat = r"(?<![A-Za-z0-9])" + _flex(value) + r"(?![A-Za-z0-9])"
    return re.search(pat, text, re.I) is not None


def _number_forms(v: float) -> List[str]:
    forms = {f"{v:g}", f"{v:.2f}", f"{v:,.2f}", f"{v:,.0f}", f"{v:.1f}"}
    if float(v).is_integer():
        forms.add(str(int(v)))
    return [f for f in forms if f]


def _conflicts(alt_text: str, value: str) -> bool:
    """True if the 2nd pass contains a string that is *almost* the value but not equal to it
    (e.g. 'INV-2024-5772' vs 'INV-2024-5', 'Rohan' vs 'Tohan') - a real disagreement between readings."""
    import difflib
    v = re.sub(r"\s+", " ", str(value)).strip().lower()
    alt_toks = re.findall(r"[^\s]+", alt_text.lower())
    for vt in v.split():
        if len(vt) < 3:
            continue
        for at in alt_toks:
            if at == vt:
                continue
            if abs(len(at) - len(vt)) <= 3 and 0.72 <= difflib.SequenceMatcher(None, at, vt).ratio() < 1.0:
                return True
            if at.startswith(vt) and len(at) > len(vt) and re.fullmatch(r"[\w\-/]+", at) and vt[-1:].isdigit():
                return True                                   # value is a truncated version of the alt token
    return False


def cross_check(ocr: OCRResult, value: Any, evidence: str = "") -> Optional[bool]:
    """True  = the 2nd OCR pass printed the same text.
    False = the 2nd pass printed something *similar but different* (a real conflict -> review).
    None  = cannot be judged (no 2nd pass, value is derived/normalised, or the 2nd pass simply missed the line)."""
    if not ocr.alt_text or value in (None, "", [], {}) or isinstance(value, (bool, list, dict)):
        return None
    if isinstance(value, (int, float)):
        forms = [f for f in _number_forms(float(value)) if _present(ocr.text, f)]
        if not forms:
            return None                                       # computed value, not printed as such
        if any(_present(ocr.alt_text, f) for f in forms):
            return True
        return False if any(_conflicts(ocr.alt_text, f) for f in forms if len(f) >= 3) else None
    v = str(value)
    if v.startswith("XXXX"):                                  # masked Aadhaar: check the visible tail
        tail = v[-4:]
        if not re.search(rf"(?<!\d){tail}(?!\d)", ocr.text):
            return None
        return True if re.search(rf"(?<!\d){tail}(?!\d)", ocr.alt_text) else None
    src = evidence.split("->")[-1].strip() if "->" in evidence else v
    for cand in (src, v):
        if cand and _present(ocr.text, cand):
            if _present(ocr.alt_text, cand):
                return True
            return False if _conflicts(ocr.alt_text, cand) else None
    return None


MIN_AGREEMENT = float(os.environ.get("DOCAI_MIN_AGREEMENT", 0.86))   # calibrated on the dev set
_NO_WORD_CHECK = {"id_type", "certificate_type", "currency", "result", "gender", "form_title"}
LOW_WORD_CONF = 70.0


def word_confidence(ocr: OCRResult, f: FieldResult, name: str) -> Optional[float]:
    """Lowest Tesseract confidence among the OCR words that make up this field's value."""
    if not ocr.words or name in _NO_WORD_CHECK or f.value is None or isinstance(f.value, (int, float, list, dict)):
        return None
    src = f.evidence.split("->")[-1] if "->" in f.evidence else str(f.value)
    if re.fullmatch(r"[\d\-]{8,10}", str(f.value)) and src == str(f.value):
        return None                                           # normalised ISO date without raw evidence
    toks = [t.lower() for t in re.findall(r"[A-Za-z0-9]{2,}", src)]
    if not toks:
        return None
    confs = []
    for t in toks:
        match = [c for w, c in ocr.words if t in w.lower() or (len(w) >= 3 and w.lower() in t)]
        if match:
            confs.append(max(match))                          # same word can occur twice (header + body)
    return min(confs) if confs else None


def build_envelope(
    doc_type: str,
    fields: Dict[str, FieldResult],
    required: Sequence[str],
    ocr: OCRResult,
    extra: Optional[Dict[str, Any]] = None,
    warnings: Optional[List[str]] = None,
    min_text_chars: int = 25,
    critical: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Same shape for every class:  document_type / extraction_status / fields / field_details /
    missing_required_fields / warnings / ocr_confidence.  'success' means no automatic check failed,
    never that the values are guaranteed correct."""
    warnings = list(warnings or [])
    field_warnings: List[str] = []       # flags on non-critical fields: reported, but do not block auto-processing
    crit = set(critical) if critical is not None else set(fields) | set(required)
    values = {k: f.value for k, f in fields.items()}
    if extra:
        values.update(extra)
    missing = [r for r in required if values.get(r) in (None, "", [])]
    for k, f in fields.items():
        wc = word_confidence(ocr, f, k)
        if wc is not None and wc < LOW_WORD_CONF:
            f.flags.append(f"low_ocr_word_confidence:{wc:.0f}")
            if f.confidence in ("high", "medium"):
                f.confidence = "low"
        if k not in _NO_WORD_CHECK and cross_check(ocr, f.value, f.evidence) is False:
            f.flags.append("ocr_disagreement")
            f.confidence = "low"
        for fl in f.flags:
            if not fl.startswith("info:"):
                (warnings if k in crit else field_warnings).append(f"{k}:{fl}")
        if k in crit and f.value is not None and f.confidence == "low" and not any(w.startswith(f"{k}:") for w in warnings):
            warnings.append(f"low_confidence:{k}")
    if ocr.mean_conf < config.LOW_CONF_PAGE:
        warnings.append(f"low_ocr_confidence:{ocr.mean_conf:.0f}")
    ag = ocr.agreement
    if ag is not None and ag < MIN_AGREEMENT:
        warnings.append(f"unstable_ocr: only {ag:.0%} of words confirmed by a second OCR pass - scan quality too low to trust")
    if len(ocr.text.strip()) < min_text_chars:
        status = "failed"
    elif len(required) and len(missing) >= max(2, len(required) - 1):
        status = "failed" if len(missing) == len(required) else "needs_review"
    elif missing or warnings:
        status = "needs_review"
    else:
        status = "success"
    return {
        "document_type": doc_type,
        "extraction_status": status,
        "fields": values,
        "field_details": {k: {"confidence": f.confidence, "evidence": f.evidence, "flags": f.flags}
                          for k, f in fields.items()},
        "missing_required_fields": missing,
        "warnings": warnings,
        "field_warnings": field_warnings,
        "ocr_confidence": round(ocr.mean_conf, 1),
        "page_count": ocr.page_count,
        "raw_text": ocr.text,
    }


def current_year() -> int:
    return _dt.date.today().year
