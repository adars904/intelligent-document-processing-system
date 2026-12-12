"""router.py - one entry point for all five classes.

    from router import process_document
    result = process_document("scan.pdf", predicted_class="invoice")   # class from the CNN
    result = process_document("scan.pdf")                               # no CNN: text keywords decide

The CNN is ~89 % accurate, so its label is CROSS-CHECKED against keywords found in the OCR text.
If they disagree strongly the result is flagged `classifier_text_mismatch` and sent to review;
if no class was given the keyword guess is used.  Every class returns the same envelope:
document_type / extraction_status / fields / field_details / missing_required_fields / warnings.
"""
from __future__ import annotations

import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

from certificate_extractor import extract_certificate_from_text
from docai_common import MIN_AGREEMENT, OCRResult, cross_check, ocr_document
from form_extractor import extract_form_from_text
from id_card_extractor import extract_id_card_from_text
from invoice_extractor import extract_invoice_fields, gstin_checksum
from resume_extractor import process_resume

CLASSES = ("invoice", "form", "resume", "id_card", "certificate")

_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "invoice": (r"\binvoice\b", r"\bgstin\b", r"\bsub ?total\b", r"\bgrand total\b", r"\bbill to\b", r"\bhsn\b",
                r"\bcgst\b|\bsgst\b|\bigst\b", r"\bamount due\b|\bbalance due\b", r"\bqty\b|\bquantity\b", r"\bunit price\b|\brate\b"),
    "resume": (r"\bexperience\b", r"\beducation\b", r"\bskills\b", r"\bprojects?\b", r"\bsummary\b|\bobjective\b",
               r"\bcurriculum vitae\b|\bresume\b", r"\blinkedin\b|\bgithub\b", r"\binternship\b", r"\bcertifications?\b"),
    "id_card": (r"\bid card\b|\bidentity card\b", r"\bemployee id\b|\bemp id\b|\bstudent id\b", r"\baadhaa?r\b|\buidai\b",
                r"\bblood group\b", r"\bvalid (till|upto|until)\b", r"\bdob\b|\bdate of birth\b", r"\bdesignation\b",
                r"\bgovernment of india\b",
                r"(?<!\d)\d{4}\s\d{4}\s\d{4}(?!\d)"),          # a number written like an Aadhaar number
    "certificate": (r"\bcertificate\b", r"\bmark ?sheet\b|\bstatement of marks\b", r"\bboard\b", r"\broll (no|number)\b",
                    r"\bthis is to certify\b", r"\bexamination\b", r"\bmarks obtained\b", r"\bpercentage\b|\bcgpa\b",
                    r"\bconvocation\b|\bdegree\b|\bbachelor\b", r"\bresult\b"),
    "form": (r"\bform\b", r"\bapplication\b", r"\bsignature\b", r"\bdeclaration\b", r"\bapplicant\b", r"\bplace\b",
             r"\bfor office use\b", r"\bfill\b|\bplease\b", r"\bregistration\b", r"\[\s*[xX ]?\s*\]|☐|☑"),
}


def keyword_scores(text: str) -> Dict[str, int]:
    low = text.lower()
    return {c: sum(1 for p in pats if re.search(p, low)) for c, pats in _KEYWORDS.items()}


def guess_class(text: str) -> Tuple[Optional[str], Dict[str, int]]:
    s = keyword_scores(text)
    ranked = sorted(s.items(), key=lambda kv: -kv[1])
    best, second = ranked[0], ranked[1]
    if best[1] < 2 or best[1] == second[1]:
        return None, s
    return best[0], s


_GSTIN_BAD_TAIL = re.compile(r"(?<![A-Za-z0-9])(\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z)[^\w\s]{1,2}(?![A-Za-z0-9])")
_LABEL_TYPOS = [
    (re.compile(r"(?i)\b[O0Q]ue\s+[DO]ate\b"), "Due Date"),
    (re.compile(r"(?i)\bInvoice\s+D[ao]te\b"), "Invoice Date"),
    (re.compile(r"(?i)\bInvoice\s+N[eco]\b"), "Invoice No"),
    (re.compile(r"(?i)\b(?:Emel|Emai1|Emall|Ernail)\b"), "Email"),
    (re.compile(r"(?i)\bGrand\s+T[eo]tal\b|\bGrand\s+Tota1\b"), "Grand Total"),
    (re.compile(r"(?i)\bSub\s*T[eo]tal\b|\bSubtota1\b"), "Subtotal"),
]


def repair_invoice_text(text: str):
    """Checksum-guided / dictionary repairs on OCR text. Returns (text, notes).
    * GSTIN whose 15th (check) character is an unreadable symbol -> computed from the first 14.
    * label typos that make a field invisible to the label matchers (Oue Date -> Due Date)."""
    notes = []
    def gst(m):
        notes.append(f"gstin_check_character_reconstructed:{m.group(1)}")
        return m.group(1) + gstin_checksum(m.group(1))
    text = _GSTIN_BAD_TAIL.sub(gst, text)
    for rx, rep in _LABEL_TYPOS:
        text, n = rx.subn(rep, text)
        if n:
            notes.append(f"label_typo_repaired:{rep}")
    return text, notes


def _wrap_invoice(ext, ocr: OCRResult) -> Dict[str, Any]:
    r = ext.result
    extra_warn = []
    if r.get("gstin") is None and re.search(r"(?i)\bgstin\b", ocr.text):
        extra_warn.append("gstin_printed_on_page_but_none_extracted: likely misread - verify")
        if r["extraction_status"] == "success":
            r = {**r, "extraction_status": "needs_review"}
    fields = {k: v for k, v in r.items() if k not in ("missing_required_fields", "amounts_consistent", "extraction_status")}
    return {"document_type": "invoice", "extraction_status": r["extraction_status"], "fields": fields,
            "field_details": ext.field_details, "missing_required_fields": r["missing_required_fields"],
            "warnings": ext.warnings + extra_warn, "ocr_confidence": round(ocr.mean_conf, 1), "page_count": ocr.page_count,
            "raw_text": ocr.text, "amounts_consistent": r["amounts_consistent"]}


def _wrap_resume(r: Dict[str, Any]) -> Dict[str, Any]:
    meta = ("extraction_status", "missing_fields", "raw_text", "warnings", "ocr_confidence", "page_count")
    return {"document_type": "resume", "extraction_status": r["extraction_status"],
            "fields": {k: v for k, v in r.items() if k not in meta}, "field_details": {},
            "missing_required_fields": [m for m in r.get("missing_fields", []) if m.startswith("personal_information.full_name")],
            "warnings": r.get("warnings", []), "ocr_confidence": r.get("ocr_confidence"),
            "page_count": r.get("page_count"), "raw_text": r.get("raw_text", ""), "all_missing_fields": r.get("missing_fields", [])}


def _digits_present(text: str, digits: str) -> bool:
    return re.search(r"(?<!\d)" + r"\D?".join(digits) + r"(?!\d)", text) is not None


def _flag(out: Dict[str, Any], name: str) -> None:
    out["warnings"] = out.get("warnings", []) + [f"{name}:ocr_disagreement"]
    fd = out.setdefault("field_details", {}).setdefault(name, {})
    fd["confidence"] = "low"
    fd.setdefault("flags", []).append("ocr_disagreement")
    if out.get("extraction_status") == "success":
        out["extraction_status"] = "needs_review"


def apply_cross_checks(out: Dict[str, Any], ocr: OCRResult) -> None:
    """Second-opinion check for classes whose extractor does its own OCR/validation (invoice, resume)."""
    if not ocr.alt_text:
        return
    ag = ocr.agreement
    if ag is not None and ag < MIN_AGREEMENT:
        out["warnings"] = out.get("warnings", []) + [
            f"unstable_ocr: only {ag:.0%} of words confirmed by a second OCR pass - scan quality too low to trust"]
        if out.get("extraction_status") == "success":
            out["extraction_status"] = "needs_review"
    f = out.get("fields", {})
    if out["document_type"] == "invoice":
        for name, fd in list(out.get("field_details", {}).items()):
            if fd.get("value") is not None and cross_check(ocr, fd["value"], fd.get("evidence") or "") is False:
                _flag(out, name)
    elif out["document_type"] == "resume":
        pi = f.get("personal_information", {})
        for name in ("full_name", "email"):
            if pi.get(name) and cross_check(ocr, pi[name]) is False:
                _flag(out, name)
        ph = re.sub(r"\D", "", pi.get("phone") or "")[-10:]
        if len(ph) == 10 and _digits_present(ocr.text, ph) and not _digits_present(ocr.alt_text, ph):
            _flag(out, "phone")


def _as_path(source: Union[str, os.PathLike, bytes], filename: Optional[str]) -> Tuple[str, Optional[str]]:
    if isinstance(source, (bytes, bytearray)):
        fd, tmp = tempfile.mkstemp(suffix=Path(filename).suffix if filename else ".bin")
        with os.fdopen(fd, "wb") as fh:
            fh.write(bytes(source))
        return tmp, tmp
    return str(source), None


# When the model is less sure than this, clear words on the page can overrule it.
SURE_ENOUGH = 0.70


def text_overrules_model(model_class, model_confidence, text_class, scores):
    """Should the words on the page overrule the model's type?

    Yes only when ALL of these are true:
      - we know how sure the model was, and it was below SURE_ENOUGH
      - the words point to a different type
      - that type has at least 3 keyword hits and at least 2 more than the model's type
    """
    if model_confidence is None or model_confidence >= SURE_ENOUGH:
        return False
    if text_class is None or text_class == model_class:
        return False
    if scores[text_class] < 3:
        return False
    if scores[text_class] < scores[model_class] + 2:
        return False
    return True


def process_document(source: Union[str, os.PathLike, bytes], predicted_class: Optional[str] = None,
                     filename: Optional[str] = None, mask_aadhaar: bool = True,
                     classifier_confidence: Optional[float] = None) -> Dict[str, Any]:
    """OCR once, pick the extractor, run it, cross-check the class, return the unified envelope.

    classifier_confidence (0 to 1) is how sure the model was. When it is low and the words on the
    page clearly say another type, the words win and the warning class_changed_by_text is added."""
    path, tmp = _as_path(source, filename)
    try:
        try:
            ocr = ocr_document(path, psm_order=(4, 6, 3, 11))
        except Exception as exc:
            return {"document_type": predicted_class, "extraction_status": "failed", "fields": {}, "field_details": {},
                    "missing_required_fields": [], "warnings": [f"{type(exc).__name__}: {exc}"],
                    "ocr_confidence": None, "page_count": 0, "raw_text": ""}
        guessed, scores = guess_class(ocr.text)
        warnings = []
        doc_type = predicted_class if predicted_class in CLASSES else None
        if doc_type is None:
            doc_type = guessed
            if doc_type is None:
                return {"document_type": None, "extraction_status": "needs_review", "fields": {}, "field_details": {},
                        "missing_required_fields": [], "warnings": ["document_type_undetermined: send to human review"],
                        "ocr_confidence": round(ocr.mean_conf, 1), "page_count": ocr.page_count,
                        "raw_text": ocr.text, "keyword_scores": scores}
            warnings.append(f"class_guessed_from_text:{doc_type}")
        elif text_overrules_model(doc_type, classifier_confidence, guessed, scores):
            warnings.append(f"class_changed_by_text:{doc_type}>{guessed}")
            doc_type = guessed
        elif guessed and guessed != doc_type and scores[guessed] >= scores[doc_type] + 3:
            warnings.append(f"classifier_text_mismatch: model said {doc_type}, text looks like {guessed}")

        if doc_type == "invoice":
            fixed, notes = repair_invoice_text(ocr.text)
            alt_fixed, _ = repair_invoice_text(ocr.alt_text) if ocr.alt_text else ("", [])
            ocr = OCRResult(fixed, ocr.mean_conf, ocr.page_count, ocr.words, alt_fixed)
            out = _wrap_invoice(extract_invoice_fields(ocr.text, ocr_mean_conf=ocr.mean_conf, page_count=ocr.page_count), ocr)
            out["warnings"] = out["warnings"] + [f"info:{n}" for n in notes]
        elif doc_type == "resume":
            out = _wrap_resume(process_resume(path))
        elif doc_type == "id_card":
            out = extract_id_card_from_text(ocr, mask_aadhaar)
        elif doc_type == "certificate":
            out = extract_certificate_from_text(ocr)
        else:
            out = extract_form_from_text(ocr)
        if doc_type in ("invoice", "resume"):
            apply_cross_checks(out, ocr)
        if warnings:
            out["warnings"] = warnings + out.get("warnings", [])
            changed = any(w.startswith("classifier_text_mismatch") or w.startswith("class_changed_by_text") for w in warnings)
            if changed and out["extraction_status"] == "success":
                out["extraction_status"] = "needs_review"
        out["keyword_scores"] = scores
        ag = ocr.agreement
        out["ocr_agreement"] = None if ag is None else round(ag, 3)
        return out
    finally:
        if tmp and os.path.exists(tmp):
            os.remove(tmp)


if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--cls", choices=CLASSES)
    ap.add_argument("--no-raw", action="store_true")
    a = ap.parse_args()
    res = process_document(a.file, a.cls)
    if a.no_raw:
        res.pop("raw_text", None)
    print(json.dumps(res, indent=2, ensure_ascii=False))
