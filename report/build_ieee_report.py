"""Build the final report in the two-column conference format the course samples use.

Reuses every section in sections.py — all the prose and all the ledger-traced numbers — but
regroups them under the ten headings the capstone rubric scores:

    1 Overview · 2 Goals · 3 Objectives · 4 Motivation · 5 Prior Art & Challenges
    6 Data Sources & Description · 7 Methods and Tools · 8 Results · 9 Discussion
    10 Contributions & Conclusions

The old numbered headings ("2. Data and Cohort") become lettered subsections inside whichever
rubric section they belong to, so nothing is rewritten and nothing is lost.

    python build_ieee_report.py
"""
import os
import sys

import docx
from docx.enum.section import WD_SECTION
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
from docx.shared import Inches, Pt, RGBColor

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import build_report as BR          # noqa: E402  (ledger + V/F/NOTE/CI)
import sections as S               # noqa: E402

OUT = os.path.join(HERE, "Capstone_Final_Report_Dec2026.docx")
SERIF = "Times New Roman"
T, H = S.T, S.H
F, V, NOTE, CI = BR.F, BR.V, BR.NOTE, BR.CI


def set_columns(section, num, space=0.26):
    sectPr = section._sectPr
    cols = sectPr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sectPr.append(cols)
    cols.set(qn("w:num"), str(num))
    cols.set(qn("w:space"), str(int(space * 1440)))
    cols.set(qn("w:equalWidth"), "1")


class Paper:
    """Two-column conference layout. The API matches build_report.Doc so sections.py runs unchanged."""

    def __init__(self):
        self.d = docx.Document()
        for s in self.d.sections:
            s.top_margin = Inches(0.8); s.bottom_margin = Inches(0.9)
            s.left_margin = Inches(0.7); s.right_margin = Inches(0.7)

        n = self.d.styles["Normal"]
        n.font.name = SERIF; n.font.size = Pt(9.5); n.font.color.rgb = RGBColor(0, 0, 0)
        n.paragraph_format.space_after = Pt(4)
        n.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        n.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

        for name, size in (("List Bullet", 9.5), ("List Paragraph", 9.5)):
            try:
                st = self.d.styles[name]
                st.font.name = SERIF; st.font.size = Pt(size)
                st.paragraph_format.space_after = Pt(3)
            except KeyError:
                pass

        self.fig = 0; self.tab = 0
        self.section_no = 0; self.sub = 0
        self.body_started = False

    # ---------------------------------------------------------------- front matter
    def title_block(self, title, authors, mentor, date):
        p = self.d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(10)
        r = p.add_run(title); r.bold = True; r.font.size = Pt(19)

        t = self.d.add_table(rows=1, cols=len(authors))
        t.autofit = True
        for j, (name, lines) in enumerate(authors):
            cell = t.rows[0].cells[j]
            cp = cell.paragraphs[0]; cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cp.paragraph_format.space_after = Pt(0)
            rr = cp.add_run(name); rr.bold = True; rr.font.size = Pt(10.5)
            for ln in lines:
                sp = cell.add_paragraph(); sp.alignment = WD_ALIGN_PARAGRAPH.CENTER
                sp.paragraph_format.space_after = Pt(0)
                sr = sp.add_run(ln); sr.italic = True; sr.font.size = Pt(9.5)

        for line, italic in ((mentor, True), (date, True)):
            p = self.d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(2)
            r = p.add_run(line); r.italic = italic; r.font.size = Pt(10)
        self.d.add_paragraph().paragraph_format.space_after = Pt(2)

    def begin_body(self):
        sec = self.d.add_section(WD_SECTION.CONTINUOUS)
        sec.top_margin = Inches(0.8); sec.bottom_margin = Inches(0.9)
        sec.left_margin = Inches(0.7); sec.right_margin = Inches(0.7)
        set_columns(sec, 2)
        self.body_started = True

    def abstract(self, text, keywords):
        p = self.d.add_paragraph(); p.paragraph_format.space_after = Pt(3)
        r = p.add_run("ABSTRACT"); r.bold = True; r.font.size = Pt(10)
        self.p(text)
        p = self.d.add_paragraph(); p.paragraph_format.space_before = Pt(4)
        r = p.add_run("Keywords: "); r.bold = True; r.font.size = Pt(9.5)
        r2 = p.add_run(keywords); r2.italic = True; r2.font.size = Pt(9.5)

    # ---------------------------------------------------------------- headings
    def section(self, name):
        """A top-level rubric section."""
        self.section_no += 1; self.sub = 0
        p = self.d.add_paragraph()
        p.paragraph_format.space_before = Pt(10); p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(f"{self.section_no}. {name.upper()}")
        r.bold = True; r.font.size = Pt(10.5)

    def h(self, text):
        """sections.py's top-level heading becomes a lettered subsection here."""
        import re
        text = re.sub(r"^\d+\.\s*", "", str(text)).strip()
        self.sub += 1
        p = self.d.add_paragraph()
        p.paragraph_format.space_before = Pt(7); p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(f"{chr(64 + self.sub)}. {text}")
        r.bold = True; r.italic = True; r.font.size = Pt(9.5)
        return p

    def h2(self, text):
        import re
        text = re.sub(r"^\d+\.\d+\s*", "", str(text)).strip()
        p = self.d.add_paragraph()
        p.paragraph_format.space_before = Pt(5); p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.keep_with_next = True
        r = p.add_run(text); r.italic = True; r.font.size = Pt(9.5)
        return p

    # ---------------------------------------------------------------- content
    def p(self, text, bold_lead=None):
        p = self.d.add_paragraph()
        p.paragraph_format.first_line_indent = Inches(0.14)
        if bold_lead:
            p.add_run(bold_lead).bold = True
        p.add_run(text)
        return p

    def bullets(self, items):
        for it in items:
            p = self.d.add_paragraph(style="List Bullet")
            if isinstance(it, tuple):
                p.add_run(it[0]).bold = True; p.add_run(it[1])
            else:
                p.add_run(it)

    def table(self, header, rows, widths, caption=None, size=7):
        self.tab += 1
        if caption:
            c = self.d.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.CENTER
            c.paragraph_format.space_before = Pt(6); c.paragraph_format.space_after = Pt(2)
            r = c.add_run(f"TABLE {self.tab}.  {caption.upper()}")
            r.bold = True; r.font.size = Pt(7.5)
        # Let the renderer size columns to content: forcing narrow widths breaks header words.
        t = self.d.add_table(rows=1 + len(rows), cols=len(header))
        t.style = "Table Grid"; t.autofit = True
        # Cap the table at one column width, or a wide table (the model card) runs off the page.
        tblPr = t._tbl.tblPr
        for tag in ("w:tblW", "w:tblLayout"):
            el = tblPr.find(qn(tag))
            if el is not None:
                tblPr.remove(el)
        tblW = OxmlElement("w:tblW"); tblW.set(qn("w:w"), str(int(3.25 * 1440)))
        tblW.set(qn("w:type"), "dxa"); tblPr.append(tblW)
        lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "autofit"); tblPr.append(lay)
        scale = 3.25 / max(sum(widths), 0.01)
        for j, (txt, w) in enumerate(zip(header, widths)):
            cell = t.rows[0].cells[j]
            cp = cell.paragraphs[0]; cp.paragraph_format.space_after = Pt(0)
            run = cp.add_run(str(txt)); run.bold = True; run.font.size = Pt(size)
        for i, row in enumerate(rows, 1):
            for j, (txt, w) in enumerate(zip(row, widths)):
                cell = t.rows[i].cells[j]
                cp = cell.paragraphs[0]; cp.paragraph_format.space_after = Pt(0)
                bold = isinstance(txt, tuple)
                run = cp.add_run(str(txt[0] if bold else txt))
                run.font.size = Pt(size); run.bold = bold
        self.d.add_paragraph().paragraph_format.space_after = Pt(2)
        return t

    def figure(self, name, caption, width=3.25):
        width = min(width, 3.25)        # never wider than one column
        self.fig += 1
        p = self.d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6); p.paragraph_format.space_after = Pt(1)
        p.add_run().add_picture(os.path.join(WORK, "figures", name), width=Inches(width))
        c = self.d.add_paragraph(); c.alignment = WD_ALIGN_PARAGRAPH.LEFT
        c.paragraph_format.space_after = Pt(5)
        r = c.add_run(f"Fig. {self.fig}.  {caption}"); r.font.size = Pt(7.5)

    def center(self, lines, size=13, italic=False):
        for ln in lines:
            p = self.d.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.space_after = Pt(1)
            r = p.add_run(ln); r.font.size = Pt(size); r.italic = italic

    def title(self, text, size=22):
        pass        # the front matter is built by title_block

    def page_break(self):
        pass        # column flow handles pagination

    def references(self, refs):
        self.section_no += 1; self.sub = 0
        p = self.d.add_paragraph()
        p.paragraph_format.space_before = Pt(10); p.paragraph_format.space_after = Pt(3)
        r = p.add_run("REFERENCES"); r.bold = True; r.font.size = Pt(10.5)
        for i, ref in enumerate(refs, 1):
            rp = self.d.add_paragraph()
            rp.paragraph_format.space_after = Pt(2)
            rp.paragraph_format.left_indent = Inches(0.22)
            rp.paragraph_format.first_line_indent = Inches(-0.22)
            run = rp.add_run(f"[{i}]  {ref}"); run.font.size = Pt(8.5)

    def save(self, path=OUT):
        self.d.save(path)


# ====================================================================== build
D = Paper()

D.title_block(
    "Predicting Application-to-Issuance Time for Miami-Dade County Building Permits",
    [("Andres Castellanos", ["Florida International University", "Miami, Florida"]),
     ("Mora Dominguez", ["Florida International University", "Miami, Florida"])],
    "Mentor: Dr. Samira Zad   ·   Instructor: Dr. Ananda Mondal",
    "IDC 6940 Capstone in Data Science   ·   December 2026")
D.begin_body()

lo, hi = NOTE(f"{T}.all.point.mae", "CI")
D.abstract(
    "Applicants for a Miami-Dade County building permit file and then wait, with no reliable "
    "estimate of whether the wait will be days or months. This project asks whether the time from "
    "application to issuance can be predicted from the application alone. Using the county's "
    f"issued-permit export ({F('P5.ctx.nov.rows', 0)} records), we train a LightGBM quantile model "
    "on log(1 + days) over structured application fields, a contractor track record built only from "
    "permits issued before each filing date, and short text from the comment and category-description "
    f"fields. On {F('P4.test.permits.nov', 0)} permits filed October–December 2025, scored once after the model "
    f"was frozen, mean absolute error is {F(f'{T}.all.point.mae')} days (95% CI {lo:.1f}–{hi:.1f}) against "
    f"{F(f'{T}.all.overall_median.mae')} days for a single overall median, a "
    f"{F(f'{T}.all.gain.point_vs_overall_median', 1, pct=True)} reduction. Against the strongest "
    "comparator we could build — a retrieval baseline taking the median of the 20 most similar past "
    f"permits — the advantage is {F(f'{T}.all.gain.point_vs_similar_emb', 1, pct=True)} "
    f"({CI(f'{T}.all.gain.point_vs_similar_emb')}), replicated at "
    f"{F(f'{H}.all.gain.point_vs_similar_emb', 1, pct=True)} on a never-scored holdout. An 80% "
    f"conformal prediction interval achieves {F('P4.test.nov.coverage.All', 1, pct=True)} measured coverage, and a "
    f"separate flag for processing beyond 30 business days reaches {F('P4.test.nov.all.risk.RF_classifier.ROC_AUC', 3)} ROC AUC. "
    "The central finding is that most of the predictable signal is precedent: retrieval over similar "
    "past applications alone captures roughly 90% of the model's total improvement.",
    "building permits, processing time prediction, gradient boosting, conformal prediction, "
    "temporal validation, interpretable machine learning, municipal open data")

# ---------------------------------------------------------------- 1 Overview
D.section("Overview")
D.p("Obtaining a building permit is a prerequisite for most construction work in Miami-Dade "
    "County, and the time between filing an application and receiving the permit is one of the "
    "least predictable parts of a project schedule. The county publishes a detailed record of "
    "issued permits, including the application date and the issue date of every permit, but it "
    "does not publish any estimate of how long a new application will take.")
D.p("This capstone asks a single question: can the processing time of a Miami-Dade County "
    "building permit, from application to issuance, be predicted from information available on "
    "the permit application itself? The answer we reach is a qualified yes — processing time is "
    "partly predictable, and the part that is predictable is largely explained by precedent.")
S.s01_problem(D)

# ---------------------------------------------------------------- 2 Goals
D.section("Goals")
D.p("The project set out to achieve four outcomes.")
D.bullets([
    ("Predict processing time from the application alone. ",
     "Using only information the county holds on the filing date, with every candidate field "
     "tested against the question of when its value becomes known."),
    ("Quantify the uncertainty honestly. ",
     "Produce a calibrated interval with measured coverage rather than an unqualified point "
     "estimate, because processing time is heavily right-skewed and a single number misleads."),
    ("Explain each individual prediction. ",
     "Provide a per-permit attribution an applicant could read, not only a global ranking of "
     "feature importance."),
    ("Establish how much of the signal is precedent. ",
     "Measure the model against retrieval over similar past permits rather than against a weak "
     "average, so that the reported improvement means something.")])

# ---------------------------------------------------------------- 3 Objectives
D.section("Objectives")
D.p("Six objectives were defined to reach those goals.")
D.bullets([
    ("Construct and defend a target. ",
     "The county publishes dates, not durations; the variable to be predicted had to be built and "
     "justified, and our original approval/denial target abandoned when it proved indefensible."),
    ("Repair the dataset. ",
     "Diagnose and correct the defects found during preparation, and audit every field for leakage."),
    ("Engineer features. ",
     "Structured application fields, a contractor track record, and a reduced text representation."),
    ("Validate temporally. ",
     "Expanding-window cross-validation with snapshot-matched follow-up, so no fold is scored "
     "against labels a model trained at that point in time could not have had."),
    ("Freeze, then test once. ",
     "Fix every choice before the test window is scored a single time, and keep a second window "
     "that is never scored until that run."),
    ("Calibrate and explain. ",
     "Conformalized quantile regression for intervals and SHAP for attribution, with coverage and "
     "agreement reported as measured rather than assumed.")])

# ---------------------------------------------------------------- 4 Motivation
D.section("Motivation")
D.p("Permit processing time is a real constraint on construction scheduling. A contractor "
    "sequencing trades across several jobs, an owner budgeting a renovation, and a county office "
    "trying to anticipate workload all benefit from knowing whether a given application is likely "
    "to clear in a week or run for several months.")
D.p("The information needed to make that estimate already exists in public data. Every issued "
    "permit in the county record is evidence about how long a similar permit took. Experienced "
    "permit expediters use this informally, pricing and scheduling from precedent they have "
    "accumulated over many filings. The practical motivation for this work is to make that "
    "knowledge explicit, measured, and available to applicants who do not have it.")
D.p(f"A range matters more than a point estimate here. Processing time is heavily right-skewed: the "
    f"median permit in our test window clears quickly while a small number take most of a year, so "
    f"the mean absolute error of {F(f'{T}.all.point.mae')} days overstates the error a typical "
    f"applicant would experience. Reporting a single "
    "number without an interval would misrepresent the model in both directions at once.")

# ---------------------------------------------------------------- 5 Prior art
D.section("Prior Art & Challenges")
D.h("Prior art")
D.p("The closest published work to this project is Francesconi et al. [1], who build an "
    "interpretable machine learning tool to screen municipal building permissions in Concepción, "
    "Chile. They use 42,350 municipal records from 2010 to 2025, train on 2010–2022, validate on "
    "2023 and test on 2024–2025, and construct features only from outcomes known before each "
    "application — a temporal discipline closely comparable to ours. Their target, however, is the "
    "administrative decision: they flag applications likely to be denied so that human reviewers "
    "can prioritise them. They do not predict how long an application will take, and they report no "
    "calibrated uncertainty around their predictions. The authors also note that their tool flags "
    "roughly two-thirds of applications without demonstrating a reduction in reviewer workload, "
    "that their data comes from a single municipality, and that their bootstrap intervals ignore "
    "repeated applications for the same property.")
D.p("Viewed methodologically rather than by domain, predicting the time remaining until a case "
    "completes is an instance of remaining-time prediction in business process monitoring. "
    "Verenich et al. [2] survey that literature and benchmark sixteen representative methods "
    "across sixteen real-life event logs using a common temporal train/test split and mean "
    "absolute error. Their conclusion is directly relevant to our design: although LSTM networks "
    "were most accurate on thirteen of sixteen datasets, simpler bucketing and encoding "
    "combinations did not differ significantly on average, so the simpler option is often "
    "preferable where performance is comparable. That finding, together with our own controlled "
    "comparison, is why this project uses gradient-boosted trees rather than the transformer "
    "pipeline our original proposal anticipated.")
D.p("We found no published model that predicts the processing time of an individual municipal "
    "building permit application. Municipal open-data work in this area is predominantly "
    "descriptive — dashboards reporting what has already happened — which means this project had "
    "no external benchmark to measure itself against.")
D.h("Challenges")
D.bullets([
    ("No benchmark, and therefore no safe baseline. ",
     "With nothing published to beat, a weak comparator would have made any model appear "
     "successful. We addressed this by building the strongest baseline we could — retrieval over "
     "the 20 most similar past permits — and adopting it as the primary comparison in advance."),
    ("The target did not exist and had to be defended. ",
     "Our proposal predicted approval outcomes; the export contains almost no denials, so that "
     "label would have been near-constant. Changing the target mid-project was the most "
     "consequential decision we made."),
    ("Undocumented data defects. ",
     "A timezone artifact silently removed the fastest permits from the working dataset, and the "
     "main free-text field proved to be truncated at source. Neither is documented anywhere."),
    ("A sampling frame correlated with the outcome. ",
     "The export is keyed on issue date, so slow permits enter the record late and permits never "
     "issued never enter at all."),
    ("Cross-platform reproducibility. ",
     "Three separate sources of nondeterminism produced different results on different machines, "
     "each of which had to be found and pinned before any number could be trusted.")])

# ---------------------------------------------------------------- 6 Data
D.section("Data Sources & Description")
S.s02_data(D)

# ---------------------------------------------------------------- 7 Methods
D.section("Methods and Tools")
S.s03_features(D)
S.s04_models(D)
S.s05_validation(D)
S.s06_development(D)

# ---------------------------------------------------------------- 8 Results
D.section("Results")
S.s07_results(D)
S.s08_ranges(D)
S.s09_risk(D)
S.s10_burden(D)
S.s11_shap(D)

# ---------------------------------------------------------------- 9 Discussion
D.section("Discussion")
D.h("What the results mean for permitting")
D.p("The dominant finding is that permit processing time is mostly precedent. A retrieval "
    "baseline that simply takes the median of the 20 most similar past applications captures "
    "approximately 90% of the total improvement our model achieves over a single county-wide "
    "median. Processing time is therefore not idiosyncratic: it is largely determined by what kind "
    "of work is being done and who is filing for it. This is a substantive statement about the "
    "domain rather than a shortcoming of the model, and it explains why experienced expediters can "
    "estimate permit timing by instinct.")
D.p("It follows that the county already holds everything required to publish an estimate of this "
    "quality. No new data collection, no inspector input and no change to the review process would "
    "be needed. The deployable artifact accompanying this report is a static page that runs the "
    "frozen model entirely in the browser, which a permit office could host from its own site.")
D.p(f"The practical value lies more in the interval than in the point estimate. A contractor "
    f"scheduling subcontractors needs the plausible worst case, not a single number. Our 80% "
    f"interval achieves {F('P4.test.nov.coverage.All', 1, pct=True)} measured coverage overall, which "
    "supports that kind of decision; but the same interval covers only "
    f"{F('P4.test.nov.coverage.Permits_the_July_file_missed', 0, pct=True)} of the slowest test permits, "
    "which is precisely where a reliable range would matter most. That gap is the clearest "
    "motivation for the group-conditional calibration proposed below.")
D.p("Finally, the error is not spread evenly. Alteration permits are roughly a third of the test "
    "window but carry close to half of all absolute error, and it is on alterations that our "
    "advantage over retrieval is smallest. What distinguishes a fast alteration from a slow one "
    "appears to be review cycles, resubmittals and holds — events the published export does not "
    "record. No modelling choice recovers information that is absent from the data; obtaining "
    "those event records would do more for accuracy than any change of algorithm.")
D.h("Label stability across three observation windows")
D.p("Because the export is keyed on issue date, a permit enters the record only once it has been "
    "issued, so any snapshot is missing the slowest applications in its most recent cohorts. "
    "Section 7 attributes the falling cross-validated error on recent folds to this effect. That "
    "attribution rested on a single comparison, so after the test run we obtained a third download "
    "of the same export and measured it directly across three observation windows: issue horizons "
    "of 2026-07-27, 2026-11-05 and 2026-11-18.")
D.p("Of the 139,595 permits common to the earliest and the latest file, exactly two had a revised "
    "issue date. The county does not rewrite history, so every difference between snapshots is a "
    "permit entering the cohort rather than a label being changed. Cohort growth then rises "
    "monotonically with how recently the application was filed, and the cohort mean rises with it.")
D.table(["Applications filed", "Cohort growth", "Shift in mean"],
        [["2024 Q3", "+0.2%", "+1.3 d"],
         ["2024 Q4", "+0.3%", "+1.6 d"],
         ["2025 Q1", "+0.3%", "+1.4 d"],
         ["2025 Q2", "+0.6%", "+2.5 d"],
         ["2025 Q3", "+0.8%", "+3.1 d"],
         [("2025 Q4 (test window)",), "+1.6%", "+4.4 d"],
         [("2026 Q1 (holdout)",), "+3.9%", "+6.6 d"],
         ["2026 Q2", "+11.6%", "+9.6 d"],
         ["2026 Q3", "+66.7%", "+14.2 d"]],
        [1.5, 0.9, 0.9],
        caption="Cohort growth and label shift between the July and November issue horizons")
D.p("The 256 permits that joined the test cohort between the two horizons have a mean processing "
    "time of 303 days against 27.6 days for permits already present, and every one of them exceeds "
    "180 days. The reported test error is therefore a lower bound, as is the mean bias, and the "
    "same applies with greater force to the holdout, whose follow-up is shorter. We did not "
    "re-score the frozen model against the later horizon: the test window was scored once by "
    "design, and this analysis bounds the reported numbers rather than replacing them.")

S.s12_limitations(D)

# ---------------------------------------------------------------- 10 Conclusions
D.section("Contributions & Conclusions")
D.h("Contributions")
D.bullets([
    ("A defensible target where none existed. ",
     "Processing time constructed from a published export, with the leakage audit and threshold "
     "tests that justify it, after an original target was abandoned as indefensible."),
    ("Two documented data defects. ",
     "A timezone artifact that silently deleted 23.7% of the working rows — all of them same-day "
     "permits, the fastest cases in the data — and a truncation in the principal text field that "
     "caps what any text method can extract from this source."),
    ("A measurement apparatus rather than a single model. ",
     "Time-ordered cross-validation, four label rules reported side by side, week-block bootstrap "
     "intervals, a documented freeze, a single test run, a never-scored holdout, and a ledger that "
     "traces every reported number in this report to its source."),
    ("A quantified answer to how much of permit timing is precedent. ",
     "Retrieval over similar permits captures about 90% of the achievable improvement, measured "
     "against an explicitly chosen strong baseline rather than a convenient weak one."),
    ("Reproducibility across architectures. ",
     "Three sources of cross-platform nondeterminism identified, corrected and hash-verified, and "
     "a deployable artifact demonstrated to reproduce the trained model to floating-point precision.")])
S.s13_conclusion(D)

# ---------------------------------------------------------------- references
D.references([
    "C. Francesconi, R. Valdebenito, C. Aguirre, and E. Forcael, “Screening municipal building "
    "permissions for sustainable urban renewal: an interpretable machine learning approach with "
    "temporal validation,” Buildings, vol. 16, no. 18, art. 3667, 2026. doi:10.3390/buildings16183667.",

    "I. Verenich, M. Dumas, M. La Rosa, F. M. Maggi, and I. Teinemaa, “Survey and cross-benchmark "
    "comparison of remaining time prediction methods in business process monitoring,” "
    "arXiv:1805.02896, 2018.",

    "G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye, and T.-Y. Liu, “LightGBM: a highly "
    "efficient gradient boosting decision tree,” in Advances in Neural Information Processing "
    "Systems 30 (NeurIPS), 2017, pp. 3146–3154.",

    "Y. Romano, E. Patterson, and E. Candès, “Conformalized quantile regression,” in Advances in "
    "Neural Information Processing Systems 32 (NeurIPS), 2019.",

    "S. M. Lundberg and S.-I. Lee, “A unified approach to interpreting model predictions,” in "
    "Advances in Neural Information Processing Systems 30 (NeurIPS), 2017, pp. 4765–4774.",

    "T. Akiba, S. Sano, T. Yanase, T. Ohta, and M. Koyama, “Optuna: a next-generation hyperparameter "
    "optimization framework,” in Proc. 25th ACM SIGKDD Int. Conf. on Knowledge Discovery and Data "
    "Mining, 2019, pp. 2623–2631.",

    "N. Duan, “Smearing estimate: a nonparametric retransformation method,” Journal of the "
    "American Statistical Association, vol. 78, no. 383, pp. 605–610, 1983.",

    "Miami-Dade County, “Building permits (issued),” county open-data export, November 2026 "
    "download, SHA-256 c4468b42…bac61224.",
])

# ---------------------------------------------------------------- appendix
D.section("Appendix")
S.s14_model_card(D)
S.s15_repro(D)

D.save()
print("wrote", OUT)
print(f"sections: {D.section_no} | tables: {D.tab} | figures: {D.fig}")
print(f"ledger ids used: {len(BR.USED)}")
