"""Builds report/Capstone_Final_Report_Nov2026.docx from the October write-up's styles (Capstone_Update.docx, never edited).
Every result number is read from results/numbers_ledger.csv by id (V/F below), so the number check can trace it.
Sections live in report/sections.py; run:  python build_report.py"""
import copy, os, re, sys
import docx
import pandas as pd
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt, Inches

HERE = os.path.dirname(os.path.abspath(__file__)); WORK = os.path.dirname(HERE)
TEMPLATE = os.environ.get("CAP_REPORT_TEMPLATE", os.path.join(os.path.dirname(WORK), "Capstone_Update.docx"))
OUT = os.path.join(HERE, "Capstone_Final_Report_Nov2026.docx")
LED = pd.read_csv(os.path.join(WORK, "results", "numbers_ledger.csv")).set_index("id")
USED = set()


def V(i):
    USED.add(i)
    return float(LED.loc[i, "value"])


def F(i, nd=1, pct=False, sign=False):
    v = V(i)
    s = f"{v:+,.{nd}f}" if sign else f"{v:,.{nd}f}"
    return s + ("%" if pct else "")


def NOTE(i, key):
    """A number from the ledger row's notes, e.g. NOTE(id, 'CI') -> (low, high)."""
    USED.add(i)
    n = str(LED.loc[i, "notes"])
    if key == "CI":
        m = re.search(r"CI (-?[\d.]+)(?: to |-)(-?[\d.]+)", n); return float(m.group(1)), float(m.group(2))
    m = re.search(re.escape(key) + r" (-?[\d.,]+)", n); return float(m.group(1).replace(",", ""))


def CI(i, nd=1):
    lo, hi = NOTE(i, "CI"); return f"95% CI {lo:.{nd}f}–{hi:.{nd}f}"


class Doc:
    def __init__(self):
        self.d = docx.Document(TEMPLATE)
        body = self.d.element.body
        for el in list(body):
            if not el.tag.endswith("sectPr"):
                body.remove(el)
        self.fig = 0; self.tab = 0

    def title(self, text, size=22):
        p = self.d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(text); r.bold = True; r.font.size = Pt(size); return p

    def center(self, lines, size=13, italic=False):
        p = self.d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        for k, l in enumerate(lines):
            r = p.add_run(l); r.font.size = Pt(size); r.italic = italic
            if k < len(lines) - 1:
                r.add_break()
        return p

    def h(self, text):
        return self.d.add_paragraph(text, style="Heading 1")

    def h2(self, text):
        return self.d.add_paragraph(text, style="Heading 2")

    def p(self, text, bold_lead=None):
        p = self.d.add_paragraph()
        if bold_lead:
            p.add_run(bold_lead).bold = True
        p.add_run(text); return p

    def bullets(self, items):
        for it in items:
            if isinstance(it, tuple):
                p = self.d.add_paragraph(style="List Bullet"); p.add_run(it[0]).bold = True; p.add_run(it[1])
            else:
                self.d.add_paragraph(it, style="List Bullet")

    def table(self, header, rows, widths, caption=None, size=8.5):
        self.tab += 1
        if caption:
            c = self.d.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.LEFT
            r = c.add_run(f"Table {self.tab}. {caption}"); r.bold = True; r.font.size = Pt(9)
        t = self.d.add_table(rows=1 + len(rows), cols=len(header)); t.style = "Table Grid"; t.autofit = False
        for j, w in enumerate(widths):
            t.columns[j].width = Inches(w)
        for j, (txt, w) in enumerate(zip(header, widths)):
            cell = t.rows[0].cells[j]; cell.width = Inches(w)
            run = cell.paragraphs[0].add_run(str(txt)); run.bold = True; run.font.size = Pt(size)
        for i, row in enumerate(rows, 1):
            for j, (txt, w) in enumerate(zip(row, widths)):
                cell = t.rows[i].cells[j]; cell.width = Inches(w)
                bold = isinstance(txt, tuple)
                run = cell.paragraphs[0].add_run(str(txt[0] if bold else txt)); run.font.size = Pt(size); run.bold = bold
        self.d.add_paragraph()
        return t

    def figure(self, name, caption, width=6.5):
        self.fig += 1
        p = self.d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(os.path.join(WORK, "figures", name), width=Inches(width))
        c = self.d.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = c.add_run(f"Figure {self.fig}. {caption}"); r.italic = True; r.font.size = Pt(9)

    def page_break(self):
        from docx.enum.text import WD_BREAK
        self.d.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def save(self, path=OUT):
        self.d.save(path)


if __name__ == "__main__":
    sys.path.insert(0, HERE)
    import sections
    D = Doc()
    upto = int(sys.argv[1]) if len(sys.argv) > 1 else 999
    for k, fn in enumerate(sections.SECTIONS):
        if k > upto:
            break
        fn(D)
    D.save()
    USED = sys.modules["build_report"].USED
    pd.Series(sorted(USED), name="ledger_id").to_csv(os.path.join(HERE, "ledger_ids_used.csv"), index=False)
    print(f"saved {OUT}: {len(sections.SECTIONS[:upto + 1])} sections, {D.tab} tables, {D.fig} figures, {len(USED)} ledger ids")
