"""Text-level regression tests (no OCR needed).  Run:  cd extraction && python -m pytest tests -q"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from certificate_extractor import detect_certificate_type, extract_certificate_from_text
from docai_common import OCRResult, iso_date, parse_kv, verhoeff_check_digit, verhoeff_valid
from form_extractor import extract_form_from_text
from id_card_extractor import detect_id_type, extract_id_card_from_text
from router import guess_class, repair_invoice_text


def ocr(text, conf=95.0):
    return OCRResult(text, conf, 1, None, "")


def test_verhoeff_roundtrip():
    base = "23456789012"
    assert verhoeff_valid(base + verhoeff_check_digit(base))
    assert not verhoeff_valid("234567890124" if verhoeff_check_digit(base) != "4" else "234567890125")


def test_iso_date_accepts_old_birth_years():
    assert iso_date("17/02/1987") == "1987-02-17"
    assert iso_date("1 Dec 1975") == "1975-12-01"
    assert iso_date("13/05/99") == "1999-05-13"


def test_parse_kv_handles_ocr_separators_and_colonless_rows():
    kv = {k.label: k.value for k in parse_kv(["Blood Group   =: AB+", "Mobile        - 7295223958",
                                              "Name        Rahul Sharma", "Date of Birth § ;: 01/12/1987"])}
    assert kv["blood group"] == "AB+" and kv["mobile"] == "7295223958"
    assert kv["name"] == "Rahul Sharma" and kv["date of birth"] == "01/12/1987"


def test_aadhaar_card_masked_and_checksummed():
    base = "23456789012"
    num = base + verhoeff_check_digit(base)
    text = f"Government of India\nRahul Sharma\nDOB: 17/02/1987\nMale\n{num[:4]} {num[4:8]} {num[8:]}"
    r = extract_id_card_from_text(ocr(text))
    assert r["fields"]["id_type"] == "aadhaar"
    assert r["fields"]["id_number"] == f"XXXX XXXX {num[-4:]}"
    assert r["fields"]["name"] == "Rahul Sharma" and r["fields"]["dob"] == "1987-02-17"


def test_aadhaar_bad_checksum_is_flagged():
    r = extract_id_card_from_text(ocr("Government of India\nRahul Sharma\nDOB: 17/02/1987\nMale\n2345 6789 0123"))
    assert r["extraction_status"] != "success"


def test_employee_card():
    t = ("Nova Systems Limited\nEMPLOYEE ID CARD\nName : Priya Nair\nEmp ID : EMP12345\nDesignation : Team Lead\n"
         "Blood Group : O+\nPhone : 9876543210\nValid Till : 31/12/2028")
    f = extract_id_card_from_text(ocr(t))["fields"]
    assert (f["id_type"], f["id_number"], f["blood_group"], f["valid_until"]) == ("employee", "EMP12345", "O+", "2028-12-31")


def test_marksheet_fuzzy_labels_and_subject_sum():
    t = ("CENTRAL BOARD OF SECONDARY EDUCATION\nSTATEMENT OF MARKS - SENIOR SCHOOL CERTIFICATE EXAMINATION\n"
         "Candidate's Name: Ritu Rao\nRoll Ne: 5957487\nYear of Examination: March 2014\n"
         "English 100 70\nPhysics 100 81\nChemistry 100 95\nMathematics 100 48\nComputer Science 100 97\n"
         "Tetal Marks Obtaleed: 391 / 500\nPercentage: 78.2%\nResult: PASS")
    r = extract_certificate_from_text(ocr(t))
    f = r["fields"]
    assert f["certificate_type"] == "12th_marksheet" and f["roll_number"] == "5957487"
    assert f["holder_name"] == "Ritu Rao" and f["marks_obtained"] == 391.0 and len(f["subjects"]) == 5


def test_certificate_type_priority():
    assert detect_certificate_type("Board of Intermediate Education\nSecondary School Examination") == "10th_marksheet"


def test_degree_certificate():
    t = ("DELHI TECHNOLOGICAL UNIVERSITY\nDEGREE CERTIFICATE\nThis is to certify that\nMANOJ JOSHI\n"
         "has been awarded the degree of\nMaster of Technology in Data Science\nRoll No: 9111970\nCGPA: 8.74\nDate of Issue: 17/08/2014")
    f = extract_certificate_from_text(ocr(t))["fields"]
    assert f["holder_name"] == "Manoj Joshi" and f["cgpa"] == 8.74 and f["issue_date"] == "2014-08-17"


def test_form_pairs_checkboxes_and_types():
    t = "STUDENT ADMISSION APPLICATION FORM\nFull Name: Isha Mehta\nEmail: isha@x.com\nGender: [X] Male    [ ] Female"
    f = extract_form_from_text(ocr(t))["fields"]
    assert f["form_title"].startswith("STUDENT ADMISSION")
    assert any(c["label"] == "Male" and c["checked"] for c in f["checkboxes"])
    assert any(p["key"] == "email" and p["type"] == "email" for p in f["key_values"])


def test_gstin_check_character_reconstruction():
    text, notes = repair_invoice_text("GSTIN: 33FVSCB4059A1Z)")
    assert text.endswith("33FVSCB4059A1ZJ") and notes


def test_router_keyword_guess():
    assert guess_class("TAX INVOICE GSTIN Subtotal Grand Total Bill To")[0] == "invoice"
    assert guess_class("hello world")[0] is None
