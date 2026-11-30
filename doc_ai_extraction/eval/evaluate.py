"""Run the full router over testdata/ and score every field against ground truth.
Usage: python evaluate.py testdata [--only id_card] [--save results.json]"""
import argparse, difflib, json, os, re, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_THREAD_LIMIT", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "extraction"))


def ratio(a, b):
    a, b = re.sub(r"[^a-z0-9]", "", str(a).lower()), re.sub(r"[^a-z0-9]", "", str(b).lower())
    return difflib.SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def digits(x): return re.sub(r"\D", "", str(x))[-10:]


def eq(kind, got, exp):
    if got is None: return False
    if kind == "exact": return str(got).strip().lower() == str(exp).strip().lower()
    if kind == "num":
        try: return abs(float(got) - float(exp)) <= 0.011
        except Exception: return False
    if kind == "phone": return digits(got) == digits(exp)
    if kind.startswith("fuzzy"): return ratio(got, exp) >= float(kind[5:] or .88)
    return False


SPEC = {
    "id_card": {"id_type": "exact", "name": "fuzzy.9", "id_number": "exact", "dob": "exact", "gender": "exact",
                "organization": "fuzzy.8", "designation_or_course": "fuzzy.85", "department": "fuzzy.85",
                "blood_group": "exact", "phone": "phone", "valid_until": "exact"},
    "certificate": {"certificate_type": "exact", "holder_name": "fuzzy.9", "father_name": "fuzzy.9", "mother_name": "fuzzy.9",
                    "institution_or_board": "fuzzy.85", "exam_or_degree": "fuzzy.85", "roll_number": "exact",
                    "registration_number": "exact", "year_of_passing": "exact", "marks_obtained": "num", "total_marks": "num",
                    "percentage": "num", "cgpa": "num", "result": "exact", "issue_date": "exact"},
    "invoice": {"invoice_number": "exact", "invoice_date": "exact", "due_date": "exact", "vendor_name": "fuzzy.85",
                "gstin": "exact", "subtotal": "num", "tax": "num", "total": "num", "currency": "exact"},
}


def score_doc(cls, fields, truth):
    res = {}
    if cls in SPEC:
        for k, kind in SPEC[cls].items():
            if k in truth and truth[k] is not None:
                res[k] = eq(kind, fields.get(k), truth[k])
        if cls == "certificate" and truth.get("subjects"):
            got = {(re.sub(r"\W", "", s["subject"].lower()), s["marks_obtained"]) for s in fields.get("subjects") or []}
            exp = {(re.sub(r"\W", "", s["subject"].lower()), s["marks_obtained"]) for s in truth["subjects"]}
            res["subjects"] = got == exp
            res["subjects_recall"] = len(got & exp) / len(exp)
    elif cls == "form":
        res["form_title"] = eq("fuzzy.9", fields.get("form_title"), truth["form_title"])
        have = {re.sub(r"[^a-z0-9]", "", p["key"]): p for p in fields.get("key_values") or []}
        for k, v in truth["key_values"].items():
            p = have.get(re.sub(r"[^a-z0-9]", "", k))
            ok = False
            if p and p["value"] is not None:
                n = p["normalized"]
                ok = (str(n).lower() == str(v).lower()) or (k in ("phone", "mobile") and digits(p["value"]) == digits(v)) \
                     or ratio(p["value"], v) >= 0.9
            res["kv:" + k] = ok
        res["checkbox"] = any(c["checked"] and ratio(c["label"], truth["checked"]) > .85 for c in fields.get("checkboxes") or [])
    elif cls == "resume":
        pi = fields.get("personal_information", {})
        res["full_name"] = eq("fuzzy.9", pi.get("full_name"), truth["full_name"])
        res["email"] = eq("exact", pi.get("email"), truth["email"])
        res["phone"] = eq("phone", pi.get("phone"), truth["phone"])
        edu = fields.get("education") or []
        res["institution"] = any(ratio(e.get("institution_name"), truth["institution"]) >= .85 for e in edu if e.get("institution_name"))
        res["graduation_year"] = any(str(e.get("graduation_year")) == truth["graduation_year"] for e in edu)
        sk = {s.lower() for v in (fields.get("skills") or {}).values() for s in v}
        rec = sum(1 for s in truth["skills"] if s.lower() in sk) / len(truth["skills"])
        res["skills_recall>=0.75"] = rec >= .75
        res["skills_recall"] = rec
        comp = [e.get("company_name") for e in fields.get("experience") or []]
        crec = sum(1 for c in set(truth["companies"]) if any(ratio(x, c) >= .8 for x in comp if x)) / len(set(truth["companies"]))
        res["companies_recall"] = crec
        res["companies"] = crec == 1.0
    return res


def run_one(args):
    key, root, meta = args
    from router import process_document
    t = time.time()
    try:
        out = process_document(str(Path(root) / key), predicted_class=meta["class"])
    except Exception as e:                                           # pragma: no cover
        out = {"extraction_status": "crashed", "fields": {}, "warnings": [repr(e)], "ocr_confidence": 0}
    sc = score_doc(meta["class"], out.get("fields", {}), meta["truth"])
    return key, out, sc, time.time() - t


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("root"); ap.add_argument("--only"); ap.add_argument("--save", default="results.json")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    truth = json.loads((Path(a.root) / "truth.json").read_text())
    jobs = [(k, a.root, m) for k, m in truth.items() if not a.only or m["class"] in a.only.split(",")]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        results = list(ex.map(run_one, jobs))
    print(f"processed {len(results)} docs in {time.time() - t0:.0f}s\n")

    ignore = {"subjects_recall", "skills_recall", "companies_recall"}
    by_cls = defaultdict(list)
    for key, out, sc, dt in results:
        by_cls[truth[key]["class"]].append((key, out, sc, truth[key]["level"]))
    summary = {}
    for cls, items in by_cls.items():
        print(f"=== {cls}  ({len(items)} docs) ===")
        fa = defaultdict(lambda: [0, 0])
        for _, _, sc, _ in items:
            for k, v in sc.items():
                if k in ignore: continue
                fa[k][0] += bool(v); fa[k][1] += 1
        tot_ok = sum(v[0] for v in fa.values()); tot_n = sum(v[1] for v in fa.values())
        for k, (ok, n) in sorted(fa.items(), key=lambda kv: kv[1][0] / kv[1][1]):
            print(f"  {k:28s} {ok:3d}/{n:<3d} {100 * ok / n:5.1f}%")
        doc_ok = lambda sc: all(v for k, v in sc.items() if k not in ignore)
        per_level = {}
        for lv in ("clean", "mild", "hard"):
            sub = [i for i in items if i[3] == lv]
            per_level[lv] = (sum(doc_ok(i[2]) for i in sub), len(sub))
        stat = Counter(i[1].get("extraction_status") for i in items)
        succ = [i for i in items if i[1].get("extraction_status") == "success"]
        false_succ = [i for i in succ if not doc_ok(i[2])]
        correct_total = sum(doc_ok(i[2]) for i in items)
        print(f"  FIELD accuracy: {100 * tot_ok / tot_n:.1f}%   DOC fully-correct: {correct_total}/{len(items)} = {100 * correct_total / len(items):.0f}%"
              f"   by level: " + ", ".join(f"{k} {a_}/{b_}" for k, (a_, b_) in per_level.items()))
        wrong = [i for i in items if not doc_ok(i[2])]
        caught = [i for i in wrong if i[1].get("extraction_status") != "success"]
        right = [i for i in items if doc_ok(i[2])]
        auto = [i for i in right if i[1].get("extraction_status") == "success"]
        print(f"  status: {dict(stat)}   false-success (marked success but wrong): {len(false_succ)}/{len(succ)}")
        print(f"  review quality: wrong docs sent to review {len(caught)}/{len(wrong)}   correct docs auto-accepted {len(auto)}/{len(right)}")
        summary[cls] = {"field_acc": tot_ok / tot_n, "doc_acc": correct_total / len(items), "per_level": per_level,
                        "status": dict(stat), "false_success": len(false_succ), "success": len(succ),
                        "wrong": len(wrong), "caught": len(caught), "right": len(right), "auto": len(auto)}
        print()
    Path(a.save).write_text(json.dumps({"summary": summary, "docs": {k: {"out": {kk: vv for kk, vv in o.items() if kk != "raw_text"},
                                                                          "raw_text": o.get("raw_text", ""), "score": sc} for k, o, sc, _ in results}},
                                       indent=1, default=str))
    tot_f = sum(1 for s in summary.values())
    print("overall field accuracy (mean of classes): %.1f%%" % (100 * sum(s["field_acc"] for s in summary.values()) / tot_f))
    print("overall doc fully-correct (mean of classes): %.1f%%" % (100 * sum(s["doc_acc"] for s in summary.values()) / tot_f))
