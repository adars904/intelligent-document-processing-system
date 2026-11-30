"""Generate synthetic documents WITH ground truth for all 5 classes, in several layouts and at three
degradation levels (clean / mild / hard).  Usage: python gen_testdata.py OUT_DIR [per_level]

NOTE: synthetic data written by the same person who wrote the extractors is optimistic - it measures
'does the pipeline work', not 'how will it do on real-world scans'."""
import io, json, random, sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "extraction"))
from docai_common import verhoeff_check_digit            # noqa: E402
from invoice_extractor import gstin_checksum              # noqa: E402

FD = "/usr/share/fonts/truetype/"
FONTS = {
    "sans": FD + "dejavu/DejaVuSans.ttf", "sansb": FD + "dejavu/DejaVuSans-Bold.ttf",
    "lib": FD + "liberation/LiberationSans-Regular.ttf", "libb": FD + "liberation/LiberationSans-Bold.ttf",
    "serif": FD + "liberation/LiberationSerif-Regular.ttf", "serifb": FD + "liberation/LiberationSerif-Bold.ttf",
    "mono": FD + "dejavu/DejaVuSansMono.ttf",
}
_fc = {}


def font(name, size):
    k = (name, size)
    if k not in _fc:
        _fc[k] = ImageFont.truetype(FONTS[name], size)
    return _fc[k]


FIRST = ["Rahul", "Priya", "Amit", "Sneha", "Vikram", "Anjali", "Rohan", "Kavya", "Arjun", "Divya", "Karan", "Neha",
         "Suresh", "Meera", "Aditya", "Pooja", "Nikhil", "Isha", "Manoj", "Swati", "Harsh", "Ritu", "Deepak", "Aarti"]
LAST = ["Sharma", "Verma", "Patel", "Reddy", "Nair", "Gupta", "Iyer", "Singh", "Kulkarni", "Mehta", "Joshi", "Rao",
        "Bose", "Das", "Khan", "Pillai", "Chopra", "Menon", "Agarwal", "Banerjee"]
COMPANIES = ["Infosys Technologies Pvt Ltd", "Bright Path Solutions Pvt Ltd", "Nova Systems Limited", "Zenith Software Pvt Ltd",
             "Orbit Analytics LLP", "Greenfield Traders", "Apex Infotech Pvt Ltd", "BlueWave Consulting Pvt Ltd",
             "Sunrise Enterprises", "Metro Logistics Pvt Ltd", "Quantum Labs Pvt Ltd", "Pioneer Industries Limited"]
COLLEGES = ["National Institute of Technology", "Sri Venkateswara College of Engineering", "Delhi Technological University",
            "Mumbai Institute of Technology", "Bangalore Engineering College", "Pune University of Science",
            "Anna Institute of Technology", "Osmania University"]
BOARDS = ["Central Board of Secondary Education", "Maharashtra State Board of Secondary Education",
          "Karnataka Secondary Education Examination Board", "Board of Intermediate Education"]
CITIES = [("Bengaluru", "Karnataka", "560001"), ("Pune", "Maharashtra", "411001"), ("Hyderabad", "Telangana", "500001"),
          ("Chennai", "Tamil Nadu", "600001"), ("Mumbai", "Maharashtra", "400001"), ("Jaipur", "Rajasthan", "302001")]
STREETS = ["MG Road", "Gandhi Nagar", "Residency Road", "Lake View Colony", "Station Road", "Park Street"]
DEPTS = ["Engineering", "Finance", "Human Resources", "Marketing", "Operations", "Quality Assurance"]
DESIG = ["Software Engineer", "Senior Analyst", "Project Manager", "Accounts Executive", "Team Lead", "Design Engineer"]
COURSES = ["B.Tech Computer Science", "B.Tech Electronics", "MBA Finance", "B.Sc Physics", "BCA", "M.Tech Data Science"]
DEGREES = [("Bachelor of Technology in Computer Science", "B.Tech Computer Science"),
           ("Bachelor of Technology in Mechanical Engineering", "B.Tech Mechanical"),
           ("Master of Business Administration", "MBA"), ("Bachelor of Science in Physics", "B.Sc Physics"),
           ("Master of Technology in Data Science", "M.Tech Data Science")]
SUBJ10 = ["English", "Hindi", "Mathematics", "Science", "Social Science"]
SUBJ12 = ["English", "Physics", "Chemistry", "Mathematics", "Computer Science"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
SKILLS = ["Python", "Java", "SQL", "Docker", "Git", "React", "Flask", "Pandas", "TensorFlow", "AWS", "MongoDB", "Linux",
          "FastAPI", "OpenCV", "PostgreSQL", "JavaScript", "Kubernetes", "Tableau"]


def pick_name(r): return f"{r.choice(FIRST)} {r.choice(LAST)}"
def rdate(r, y0=1985, y1=2003): return date(r.randint(y0, y1), r.randint(1, 12), r.randint(1, 28))
def dmy(d, sep="/"): return d.strftime(f"%d{sep}%m{sep}%Y")
def phone(r): return f"{r.choice('6789')}{r.randint(100000000, 999999999)}"
def email(name, r): return f"{name.lower().replace(' ', '.')}@{r.choice(['gmail.com', 'outlook.com', 'yahoo.com'])}"


def pan_like(r):
    L = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    return "".join(r.choice(L) for _ in range(3)) + "C" + r.choice(L) + f"{r.randint(1000, 9999)}" + r.choice(L)


def make_gstin(r):
    first14 = f"{r.choice(['27', '29', '33', '36', '07'])}{pan_like(r)}1Z"
    return first14 + gstin_checksum(first14)


class Pg:
    def __init__(self, w, h, bg=(255, 255, 255)):
        self.im = Image.new("RGB", (w, h), bg)
        self.d = ImageDraw.Draw(self.im)
        self.w, self.h = w, h

    def t(self, x, y, s, f="sans", size=24, fill=(20, 20, 20), anchor="la"):
        self.d.text((x, y), s, font=font(f, size), fill=fill, anchor=anchor)

    def line(self, x0, y0, x1, y1, w=2, fill=(60, 60, 60)): self.d.line((x0, y0, x1, y1), fill=fill, width=w)
    def rect(self, x0, y0, x1, y1, w=2, fill=None, outline=(60, 60, 60)): self.d.rectangle((x0, y0, x1, y1), fill=fill, outline=outline, width=w)


def degrade(im, level, r):
    if level == "clean":
        return im, "png"
    hard = level == "hard"
    ang = r.uniform(-2.5, 2.5) if hard else r.uniform(-1.0, 1.0)
    im = im.rotate(ang, expand=True, fillcolor=(255, 255, 255), resample=Image.BICUBIC)
    if hard:
        im = im.resize((int(im.width * 0.62), int(im.height * 0.62)), Image.BILINEAR)
    im = im.filter(ImageFilter.GaussianBlur(0.9 if hard else 0.4))
    a = np.asarray(im).astype(np.float32)
    a += np.random.default_rng(r.randint(0, 10 ** 6)).normal(0, 13 if hard else 5, a.shape)
    if hard:                                         # uneven lighting
        gx = np.linspace(0.82, 1.0, a.shape[1])[None, :, None]
        a *= gx
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)), "jpg"


# ============================================================ ID CARDS
def gen_id(r, idx):
    kind = ["aadhaar", "employee", "student", "company"][idx % 4]
    P = Pg(1011, 638, (250, 250, 245))
    name = pick_name(r)
    dob = rdate(r)
    valid = date(r.randint(2026, 2030), r.randint(1, 12), r.randint(1, 28))
    if kind == "aadhaar":
        base = "".join(r.choice("0123456789") for _ in range(11))
        base = r.choice("23456789") + base[1:]
        num = base + verhoeff_check_digit(base)
        gender = r.choice(["Male", "Female"])
        P.rect(0, 0, 1010, 90, fill=(255, 140, 30), outline=(255, 140, 30))
        P.t(505, 45, "Government of India", "sansb", 36, (255, 255, 255), "mm")
        P.t(60, 150, name, "sansb", 40)
        if r.random() < 0.5:
            P.t(60, 215, f"DOB: {dmy(dob)}", "sans", 32)
            P.t(60, 265, gender, "sans", 32)
        else:
            P.t(60, 215, f"Date of Birth: {dmy(dob)}", "sans", 32)
            P.t(60, 265, f"Gender: {gender}", "sans", 32)
        P.rect(700, 130, 950, 420, outline=(120, 120, 120))
        P.t(505, 480, f"{num[:4]} {num[4:8]} {num[8:]}", "sansb", 58, (0, 0, 0), "mm")
        P.line(0, 540, 1010, 540, 6, (255, 140, 30))
        P.t(505, 585, "Aadhaar - Aam Aadmi ka Adhikar", "sans", 28, (40, 40, 40), "mm")
        truth = {"id_type": "aadhaar", "name": name, "dob": dob.isoformat(), "gender": gender,
                 "id_number": f"XXXX XXXX {num[-4:]}"}
        return P.im, truth
    org = r.choice(COMPANIES if kind in ("employee", "company") else COLLEGES)
    code = f"{r.choice(['EMP', 'IND', 'ST', 'CN', 'ID'])}{r.randint(10000, 99999)}"
    layout = r.choice(["colon", "colon", "plain"])
    P.rect(0, 0, 1010, 110, fill=(20, 60, 140), outline=(20, 60, 140))
    P.t(505, 38, org, "sansb", 32, (255, 255, 255), "mm")
    title = {"employee": "EMPLOYEE ID CARD", "student": "STUDENT IDENTITY CARD", "company": "COMPANY ID CARD"}[kind]
    P.t(505, 82, title, "sans", 26, (220, 230, 255), "mm")
    rows = [("Name", name)]
    truth = {"id_type": kind, "name": name, "organization": org}
    if kind == "employee":
        dsg, dep = r.choice(DESIG), r.choice(DEPTS)
        rows += [("Emp ID", code), ("Designation", dsg), ("Department", dep), ("Blood Group", r.choice(["A+", "B+", "O+", "AB+", "O-"])),
                 ("Phone", phone(r)), ("Valid Till", dmy(valid))]
        truth.update(id_number=code, designation_or_course=dsg, department=dep, valid_until=valid.isoformat())
    elif kind == "student":
        crs = r.choice(COURSES)
        rows += [("Roll No", code), ("Course", crs), ("Date of Birth", dmy(dob)), ("Blood Group", r.choice(["A+", "B+", "O+", "AB+"])),
                 ("Mobile", phone(r)), ("Valid Upto", dmy(valid))]
        truth.update(id_number=code, designation_or_course=crs, dob=dob.isoformat(), valid_until=valid.isoformat())
    else:
        dsg = r.choice(DESIG)
        rows += [("ID No", code), ("Designation", dsg), ("Company", org), ("Contact", phone(r)), ("Valid Till", dmy(valid))]
        truth.update(id_number=code, designation_or_course=dsg, valid_until=valid.isoformat())
    truth["blood_group"] = next((v for k, v in rows if k == "Blood Group"), None)
    truth["phone"] = "+91" + next((v for k, v in rows if k in ("Phone", "Mobile", "Contact")))
    y = 150
    for k, v in rows:
        if layout == "colon":
            P.t(60, y, f"{k}", "sansb", 28); P.t(300, y, f": {v}", "sans", 28)
        else:
            P.t(60, y, f"{k}", "sansb", 28); P.t(330, y, f"{v}", "sans", 28)
        y += 56
    P.rect(760, 150, 960, 400, outline=(120, 120, 120))
    if layout == "plain":
        truth["_layout"] = "no_colon"
    return P.im, truth


# ============================================================ CERTIFICATES
def gen_cert(r, idx):
    kind = ["10th", "12th", "degree"][idx % 3]
    P = Pg(1240, 1754)
    name, father, mother = pick_name(r), pick_name(r), pick_name(r)
    roll = f"{r.randint(1000000, 9999999)}"
    year = r.randint(2012, 2024)
    if kind in ("10th", "12th"):
        board = r.choice(BOARDS)
        P.t(620, 80, board.upper(), "serifb", 34, anchor="mm")
        ex = "SECONDARY SCHOOL EXAMINATION" if kind == "10th" else "SENIOR SCHOOL CERTIFICATE EXAMINATION"
        P.t(620, 140, f"STATEMENT OF MARKS - {ex}", "serifb", 28, anchor="mm")
        P.line(100, 175, 1140, 175, 3)
        y = 220
        lab = r.choice(["Name of Candidate", "Candidate's Name", "Name"])
        rows = [(lab, name), ("Father's Name", father), ("Mother's Name", mother), ("Roll No", roll),
                ("Registration No", f"{r.randint(10, 99)}{r.randint(100000, 999999)}")]
        reg = rows[-1][1]
        for k, v in rows:
            P.t(100, y, f"{k}:", "serifb", 28); P.t(430, y, v, "serif", 28); y += 48
        mon = r.choice(["March", "April", "May"])
        yl = r.choice(["Year of Passing", "Year of Examination"])
        P.t(100, y, f"{yl}:", "serifb", 28); P.t(430, y, f"{year}" if yl == "Year of Passing" else f"{mon} {year}", "serif", 28); y += 70
        P.t(100, y, "Subject", "serifb", 28); P.t(620, y, "Max Marks", "serifb", 28); P.t(850, y, "Marks Obtained", "serifb", 28)
        y += 8; P.line(100, y + 30, 1140, y + 30, 2); y += 50
        subs = SUBJ10 if kind == "10th" else SUBJ12
        marks, sub_truth = [], []
        for s in subs:
            m = r.randint(48, 98); marks.append(m); sub_truth.append({"subject": s, "marks_obtained": m, "max_marks": 100})
            P.t(100, y, s, "serif", 28); P.t(660, y, "100", "serif", 28); P.t(920, y, str(m), "serif", 28); y += 46
        tot = sum(marks); pct = round(tot / 5, 1)
        y += 20; P.line(100, y, 1140, y, 2); y += 25
        P.t(100, y, "Total Marks Obtained:", "serifb", 28); P.t(520, y, f"{tot} / 500", "serif", 28); y += 48
        P.t(100, y, "Percentage:", "serifb", 28); P.t(520, y, f"{pct}%", "serif", 28); y += 48
        P.t(100, y, "Result:", "serifb", 28); P.t(520, y, "PASS", "serif", 28); y += 48
        div = "First Division" if pct >= 60 else "Second Division"
        P.t(100, y, "Division:", "serifb", 28); P.t(520, y, div, "serif", 28); y += 70
        idate = date(year, r.randint(5, 7), r.randint(1, 28))
        P.t(100, y, "Date of Issue:", "serifb", 28); P.t(520, y, dmy(idate), "serif", 28)
        truth = {"certificate_type": f"{kind}_marksheet", "holder_name": name, "father_name": father, "mother_name": mother,
                 "institution_or_board": board, "roll_number": roll, "registration_number": reg,
                 "year_of_passing": str(year), "marks_obtained": float(tot), "total_marks": 500.0, "percentage": pct,
                 "result": "PASS", "issue_date": idate.isoformat(), "subjects": sub_truth}
        return P.im, truth
    uni = r.choice(COLLEGES)
    full, short = r.choice(DEGREES)
    P.rect(40, 40, 1200, 1714, 6, outline=(150, 110, 30))
    P.t(620, 170, uni.upper(), "serifb", 40, anchor="mm")
    P.t(620, 260, "DEGREE CERTIFICATE", "serifb", 52, (150, 110, 30), "mm")
    P.t(620, 400, "This is to certify that", "serif", 32, anchor="mm")
    P.t(620, 480, name.upper(), "serifb", 48, anchor="mm")
    P.t(620, 570, "has been awarded the degree of", "serif", 32, anchor="mm")
    P.t(620, 640, full, "serifb", 38, anchor="mm")
    cg = round(r.uniform(6.2, 9.6), 2)
    P.t(620, 710, f"with First Class, having completed the programme in {MONTHS[r.randint(4, 6)]} {year}", "serif", 26, anchor="mm")
    reg = f"{r.randint(10, 99)}{r.randint(100000, 999999)}"
    P.t(150, 900, "Roll No:", "serifb", 28); P.t(400, 900, roll, "serif", 28)
    P.t(150, 960, "Registration No:", "serifb", 28); P.t(400, 960, reg, "serif", 28)
    P.t(150, 1020, "CGPA:", "serifb", 28); P.t(400, 1020, f"{cg}", "serif", 28)
    idate = date(year, r.randint(6, 12), r.randint(1, 28))
    P.t(150, 1080, "Date of Issue:", "serifb", 28); P.t(400, 1080, dmy(idate), "serif", 28)
    P.t(250, 1500, "Registrar", "serifb", 26, anchor="mm"); P.t(990, 1500, "Vice Chancellor", "serifb", 26, anchor="mm")
    truth = {"certificate_type": "degree_certificate", "holder_name": name, "institution_or_board": uni,
             "exam_or_degree": full, "roll_number": roll, "registration_number": reg, "year_of_passing": str(year),
             "cgpa": cg, "issue_date": idate.isoformat()}
    return P.im, truth


# ============================================================ FORMS
def gen_form(r, idx):
    kind = idx % 2
    P = Pg(1240, 1754)
    name, father = pick_name(r), pick_name(r)
    dob, c = rdate(r, 1995, 2006), r.choice(CITIES)
    ph, em = phone(r), email(name, r)
    gender = r.choice(["Male", "Female"])
    course = r.choice(COURSES)
    addr = f"{r.randint(1, 120)} {r.choice(STREETS)}, {c[0]}"
    sig = r.choice([True, False])
    if kind == 0:
        title = "STUDENT ADMISSION APPLICATION FORM"
        P.t(620, 90, title, "sansb", 38, anchor="mm"); P.line(100, 130, 1140, 130, 3)
        rows = [("Full Name", name), ("Father's Name", father), ("Date of Birth", dmy(dob)), ("Email", em),
                ("Phone", ph), ("Address", addr), ("Course Applied", course), ("City", c[0]), ("PIN Code", c[2])]
        y = 190
        for k, v in rows:
            P.t(100, y, f"{k}:", "sansb", 28); P.t(420, y, v, "sans", 28); P.line(415, y + 38, 1140, y + 38, 1, (150, 150, 150)); y += 70
        gx = f"[X] Male    [ ] Female" if gender == "Male" else "[ ] Male    [X] Female"
        P.t(100, y, "Gender:", "sansb", 28); P.t(420, y, gx, "mono", 28); y += 70
        P.t(100, y, "Declaration: I declare the above details are true.", "sans", 24); y += 80
        P.t(100, y, "Signature:", "sansb", 28); P.t(420, y, "________________", "sans", 28); y += 70
        P.t(100, y, "Date:", "sansb", 28); P.t(420, y, dmy(date(2026, r.randint(1, 11), r.randint(1, 28))), "sans", 28)
        kv = {"full_name": name, "fathers_name": father, "date_of_birth": dob.isoformat(), "email": em,
              "phone": "+91" + ph, "address": addr, "course_applied": course, "city": c[0], "pin_code": c[2]}
    else:
        title = "EMPLOYEE REGISTRATION FORM"
        P.t(620, 90, title, "serifb", 40, anchor="mm"); P.line(100, 130, 1140, 130, 3)
        dsg = r.choice(DESIG)
        left = [("Name", name), ("Email", em), ("Designation", dsg)]
        right = [("Mobile", ph), ("Joining Date", dmy(date(2026, r.randint(1, 11), r.randint(1, 28)))), ("Department", r.choice(DEPTS))]
        y = 200
        for (k, v), (k2, v2) in zip(left, right):
            P.t(100, y, f"{k}: {v}", "serif", 28); P.t(660, y, f"{k2}: {v2}", "serif", 28); y += 72
        P.t(100, y + 20, "Employment Type:", "serifb", 28)
        opts = ["Full-time", "Part-time", "Contract"]; pick = r.choice(opts)
        P.t(100, y + 80, "    ".join(f"[{'X' if o == pick else ' '}] {o}" for o in opts), "mono", 26)
        kv = {"name": name, "email": em, "designation": dsg, "mobile": "+91" + ph}
        kv["joining_date"] = date(*(int(x) for x in reversed(right[1][1].split("/")))).isoformat()
        kv["department"] = right[2][1]
    truth = {"form_title": title, "key_values": kv}
    if kind == 0:
        truth["checked"] = gender
    else:
        truth["checked"] = pick
    return P.im, truth


# ============================================================ INVOICES
def gen_invoice(r, idx):
    layout = idx % 2
    P = Pg(1240, 1754)
    seller, buyer = r.choice(COMPANIES), r.choice(COMPANIES)
    while buyer == seller: buyer = r.choice(COMPANIES)
    c = r.choice(CITIES)
    inv_no = f"INV-{r.randint(2023, 2025)}-{r.randint(100, 9999)}"
    idate = date(2025, r.randint(1, 12), r.randint(1, 28)); due = idate + timedelta(days=r.choice([15, 30, 45]))
    n = r.randint(3, 5); items = []
    for i in range(n):
        q, rate = r.randint(1, 20), r.randint(100, 5000); items.append((r.choice(["Consulting", "Hosting", "Support", "License", "Design", "Training", "Cable", "Router"]) + f" {i + 1}", q, rate))
    sub = sum(q * rt for _, q, rt in items)
    if layout == 0:                                           # Indian GST layout
        gs, gb = make_gstin(r), make_gstin(r)
        P.t(80, 70, seller, "sansb", 36)
        P.t(80, 120, f"{r.randint(1, 99)} {r.choice(STREETS)}, {c[0]}, {c[1]} - {c[2]}", "sans", 22)
        P.t(80, 152, f"GSTIN: {gs}", "sans", 22)
        P.t(80, 184, f"Phone: {phone(r)}   Email: accounts@{seller.split()[0].lower()}.com", "sans", 22)
        P.t(900, 80, "TAX INVOICE", "sansb", 34)
        P.line(80, 235, 1160, 235, 3)
        P.t(80, 260, f"Invoice No: {inv_no}", "sans", 26); P.t(660, 260, f"Invoice Date: {dmy(idate)}", "sans", 26)
        P.t(80, 305, f"PO No: PO-{r.randint(1000, 9999)}", "sans", 26); P.t(660, 305, f"Due Date: {dmy(due)}", "sans", 26)
        P.t(80, 380, "Bill To:", "sansb", 26); P.t(80, 420, buyer, "sans", 26); P.t(80, 456, f"GSTIN: {gb}", "sans", 24)
        y = 540
        P.rect(80, y, 1160, y + 44, fill=(235, 235, 235))
        for x, h in ((95, "Item"), (620, "Qty"), (760, "Rate"), (960, "Amount")): P.t(x, y + 8, h, "sansb", 24)
        y += 60
        for nm, q, rt in items:
            P.t(95, y, nm, "sans", 24); P.t(620, y, str(q), "sans", 24); P.t(760, y, f"{rt:,.2f}", "sans", 24); P.t(960, y, f"{q * rt:,.2f}", "sans", 24); y += 44
        y += 30; P.line(80, y, 1160, y, 2); y += 20
        tax = round(sub * 0.18, 2)
        for lab, val in (("Subtotal", sub), ("CGST @ 9%", round(sub * 0.09, 2)), ("SGST @ 9%", round(sub * 0.09, 2))):
            P.t(660, y, lab, "sans", 26); P.t(960, y, f"{val:,.2f}", "sans", 26); y += 44
        total = round(sub + round(sub * 0.09, 2) * 2, 2)
        P.t(660, y, "Grand Total", "sansb", 28); P.t(960, y, f"Rs. {total:,.2f}", "sansb", 28)
        truth = {"invoice_number": inv_no, "invoice_date": idate.isoformat(), "due_date": due.isoformat(), "vendor_name": seller,
                 "gstin": gs, "subtotal": float(sub), "tax": round(round(sub * 0.09, 2) * 2, 2), "total": total, "currency": "INR"}
    else:                                                     # US-style layout
        P.t(80, 70, seller.replace("Pvt Ltd", "Inc"), "libb", 40)
        P.t(80, 125, f"{r.randint(10, 999)} Market Street, San Jose, CA 95112", "lib", 22)
        P.t(80, 155, f"Email: billing@{seller.split()[0].lower()}.com   Tel: +1 408 555 {r.randint(1000, 9999)}", "lib", 22)
        P.t(900, 80, "INVOICE", "libb", 44)
        P.t(900, 140, f"Invoice # {inv_no}", "lib", 24); P.t(900, 175, f"Date: {idate.strftime('%b %d, %Y')}", "lib", 24)
        P.t(900, 210, f"Due Date: {due.strftime('%b %d, %Y')}", "lib", 24)
        P.t(80, 280, "BILL TO", "libb", 24); P.t(80, 320, buyer.replace("Pvt Ltd", "Inc"), "lib", 26)
        y = 450
        P.rect(80, y, 1160, y + 44, fill=(40, 60, 120), outline=(40, 60, 120))
        for x, h in ((95, "Description"), (620, "Qty"), (760, "Unit Price"), (960, "Total")): P.t(x, y + 8, h, "libb", 24, (255, 255, 255))
        y += 60
        for nm, q, rt in items:
            P.t(95, y, nm, "lib", 24); P.t(620, y, str(q), "lib", 24); P.t(760, y, f"${rt:,.2f}", "lib", 24); P.t(960, y, f"${q * rt:,.2f}", "lib", 24); y += 44
        y += 30; P.line(80, y, 1160, y, 2); y += 20
        tax = round(sub * 0.08, 2); total = round(sub + tax, 2)
        for lab, val in (("Subtotal", sub), ("Tax (8%)", tax)):
            P.t(700, y, lab, "lib", 26); P.t(960, y, f"${val:,.2f}", "lib", 26); y += 44
        P.t(700, y, "Total Due", "libb", 28); P.t(960, y, f"${total:,.2f}", "libb", 28)
        truth = {"invoice_number": inv_no, "invoice_date": idate.isoformat(), "due_date": due.isoformat(),
                 "vendor_name": seller.replace("Pvt Ltd", "Inc"), "subtotal": float(sub), "tax": tax, "total": total, "currency": "USD"}
    return P.im, truth


# ============================================================ RESUMES
def gen_resume(r, idx):
    layout = idx % 2
    P = Pg(1240, 1754)
    name = pick_name(r); em = email(name, r); ph = phone(r); c = r.choice(CITIES)
    skills = r.sample(SKILLS, 8)
    deg_full, deg_short = r.choice(DEGREES); col = r.choice(COLLEGES); gy = r.randint(2016, 2024)
    exp = [(r.choice(DESIG), r.choice(COMPANIES), r.randint(2016, 2020), r.randint(2021, 2024)) for _ in range(2)]
    truth = {"full_name": name, "email": em, "phone": ph, "skills": skills, "institution": col, "graduation_year": str(gy),
             "companies": [e[1] for e in exp]}

    def exp_block(P, x, y, w_size=22):
        for t, co, a, b in exp:
            P.t(x, y, f"{t} | {co}", "libb", 24); y += 34
            P.t(x, y, f"Jan {a} - Dec {b}", "lib", 22); y += 34
            P.t(x, y, "- Built and maintained production services", "lib", 22); y += 32
            P.t(x, y, "- Improved performance and reliability", "lib", 22); y += 50
        return y

    if layout == 0:
        P.t(620, 80, name.upper(), "libb", 46, anchor="mm")
        P.t(620, 130, f"{em}  |  +91 {ph}  |  {c[0]}, {c[1]}", "lib", 24, anchor="mm")
        y = 200
        for sec in ("SUMMARY", "EDUCATION", "EXPERIENCE", "SKILLS"):
            P.t(80, y, sec, "libb", 28); P.line(80, y + 38, 1160, y + 38, 2); y += 60
            if sec == "SUMMARY":
                P.t(80, y, "Motivated engineer with experience in building data and web applications.", "lib", 22); y += 70
            elif sec == "EDUCATION":
                P.t(80, y, deg_full, "libb", 24); y += 34
                P.t(80, y, f"{col}   {gy - 4} - {gy}", "lib", 22); y += 34
                P.t(80, y, "CGPA: 8.4/10", "lib", 22); y += 70
            elif sec == "EXPERIENCE":
                y = exp_block(P, 80, y)
            else:
                P.t(80, y, "Technical Skills: " + ", ".join(skills[:4]), "lib", 22); y += 36
                P.t(80, y, "Tools: " + ", ".join(skills[4:]), "lib", 22); y += 60
    else:                                                     # two columns, dark sidebar
        P.rect(0, 0, 420, 1754, fill=(30, 45, 80), outline=(30, 45, 80))
        P.t(40, 80, name, "libb", 34, (255, 255, 255))
        P.t(40, 200, "CONTACT", "libb", 24, (255, 255, 255))
        P.t(40, 245, f"+91 {ph}", "lib", 20, (255, 255, 255)); P.t(40, 280, em, "lib", 19, (255, 255, 255)); P.t(40, 315, f"{c[0]}, {c[1]}", "lib", 20, (255, 255, 255))
        P.t(40, 420, "SKILLS", "libb", 24, (255, 255, 255))
        yy = 465
        for s in skills:
            P.t(40, yy, s, "lib", 21, (255, 255, 255)); yy += 36
        P.t(480, 80, "EDUCATION", "libb", 28); P.line(480, 118, 1180, 118, 2)
        P.t(480, 140, deg_full, "libb", 23); P.t(480, 175, col, "lib", 22); P.t(480, 210, f"{gy - 4} - {gy}", "lib", 22)
        P.t(480, 330, "EXPERIENCE", "libb", 28); P.line(480, 368, 1180, 368, 2)
        exp_block(P, 480, 390)
    return P.im, truth


GENS = {"invoice": gen_invoice, "form": gen_form, "resume": gen_resume, "id_card": gen_id, "certificate": gen_cert}

if __name__ == "__main__":
    out = Path(sys.argv[1]); per = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    SEED = sys.argv[3] if len(sys.argv) > 3 else "dev"
    COUNTS = dict(zip(("clean", "mild", "hard"), (int(x) for x in sys.argv[4].split(",")))) if len(sys.argv) > 4 else None
    out.mkdir(parents=True, exist_ok=True)
    truth_all = {}
    for cls, fn in GENS.items():
        (out / cls).mkdir(exist_ok=True)
        i = 0
        for level in ("clean", "mild", "hard"):
            for k in range(COUNTS[level] if COUNTS else per):
                r = random.Random(f"{SEED}|{cls}|{level}|{k}")
                im, truth = fn(r, i)
                im2, ext = degrade(im, level, r)
                p = out / cls / f"{level}_{k:02d}.{ext}"
                if k % 5 == 4 and cls in ("invoice", "resume"):          # some as image-PDFs
                    p = p.with_suffix(".pdf"); im2.save(p, "PDF", resolution=150)
                elif ext == "jpg":
                    im2.save(p, quality=72 if level == "mild" else 45)
                else:
                    im2.save(p)
                truth_all[f"{cls}/{p.name}"] = {"class": cls, "level": level, "truth": truth}
                i += 1
    (out / "truth.json").write_text(json.dumps(truth_all, indent=1, default=str))
    print("generated", len(truth_all), "documents in", out)
