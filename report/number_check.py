"""Check every number in the report against results/numbers_ledger.csv.
A number matches if some ledger value, or a number in a ledger row's notes, rounds to it at the precision printed.
Settings, dates, years, counts of folds/seeds, section/table/figure numbers, file names and hashes are classed separately.
Writes report/number_check.csv; prints the unmatched ones.  python number_check.py"""
import os, re
import docx, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); WORK = os.path.dirname(HERE)
REPORT = os.environ.get("CAP_REPORT", "Capstone_Final_Report_Dec2026.docx")
doc = docx.Document(os.path.join(HERE, REPORT))
# Reference entries ("[1] Author, ...") carry page numbers and years that are not ledger figures.
texts = [p.text for p in doc.paragraphs if not re.match(r"^\[\d+\]\s", p.text.strip())]
for t in doc.tables:
    for r in t.rows:
        for c in r.cells:
            texts.append(c.text)
LED = pd.read_csv(os.path.join(WORK, "results", "numbers_ledger.csv"))
cands = set()
for v in LED["value"].dropna():
    cands.add(float(v))
for n in LED["notes"].dropna().astype(str):
    for m in re.findall(r"-?\d[\d,]*\.?\d*", n):
        try:
            cands.add(float(m.replace(",", "")))
        except ValueError:
            pass
cands = list(cands)

# settings and fixed design numbers (from results/04_frozen_setup.json and the methods text), not results
SETTINGS = {170, 0.041, 223, 19, 72, 21, 26, 2, 200, 20, 64, 5, 10, 730, 80, 30, 0.1, 0.9, 0.5, 1, 0, 42, 7, 3, 4, 12, 120, 208, 309,
            401, 1000, 1.0, 11, 31, 40, 553.792, 6, 8, 2.0, 15, 13, 16, 9, 14, 0.0433, 34, 180, 6940}


def matches(tok, val):
    nd = len(tok.split(".")[1]) if "." in tok else 0
    return any(round(c, nd) == round(val, nd) or round(abs(c), nd) == round(abs(val), nd) for c in cands)


rows = []
for t in texts:
    t2 = re.sub(r"\b[0-9a-f]{16,}\b", " ", t)                      # hashes
    t2 = re.sub(r"\b\w*[A-Za-z]\w*\d\w*\b|\b\d+\w*[A-Za-z]\w*\b", " ", t2)   # tokens mixing letters and digits (file names, L6, v2)
    t2 = re.sub(r"\b\d+\.\d+\.\d+\b", " ", t2)                      # versions
    for m in re.finditer(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?", t2):
        tok = m.group(0).replace(",", "")
        val = float(tok)
        ctx = t2[max(0, m.start() - 40): m.end() + 25].replace("\n", " ")
        if 2019 <= val <= 2027 and "." not in tok:
            kind = "year"
        elif matches(tok, val):
            kind = "ledger"
        elif abs(val) in SETTINGS:
            kind = "setting / design"
        else:
            kind = "UNMATCHED"
        rows.append({"number": m.group(0), "class": kind, "context": ctx})
R = pd.DataFrame(rows)
R.to_csv(os.path.join(HERE, "number_check.csv"), index=False)
print(R["class"].value_counts().to_string())
u = R[R["class"] == "UNMATCHED"].drop_duplicates(["number", "context"])
pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 90)
print(u.to_string(index=False))
