# Number check: report vs ledger (Nov 18, 2026)

`report/number_check.py` extracts every number from `Capstone_Final_Report_Nov2026.docx` (paragraphs and tables) and matches
it against `results/numbers_ledger.csv` (values and the numbers in each row's notes, e.g. CI bounds) at the precision printed.
Full list: `report/number_check.csv`. Ledger ids used by the builder: `report/ledger_ids_used.csv`.

How the numbers got into the report:
- Generated from the ledger by id (`build_report.py` V/F/NOTE/CI): every result number in the summary, tables and Sections 2–13
  and Appendix A. These match by construction.
- Typed into the text, each checked by hand against its ledger row:
  fold MAEs 27.9 → 18.4 and 18.2/16.6/15.7/15.8/16.0 (`P1.cv_mae.reported.RF depth 25`, `P1.cv_mae.asof.RF depth 25`, notes);
  old baselines 24.559 / 24.784 (`P4.knn_det.november.*`, notes); 2.59–3.93 (`P2c.gain.november.all`); 78.2–83.8% and 0.0433
  (`P4.cqr.fold5_forward`, `P4.cqr.correction_final`); 15,840 (`P5.ctx.test.july`); 0.053 (`P5.ctx.margin.p3`); 34 (`P5.ctx.text.comment_max`).
- Not results (classed separately): dates and years; model settings (170 trees, learning rate 0.041, 223 leaves, depth 20/21, 64 SVD
  components, 20 neighbours, 730 days, 200 trees); design facts (80% nominal level, 30 business days, follow-up of 208/219/309/401 days,
  seeds 42/7/2024, 12 largest types, 1,000-permit SHAP sample); package versions; hashes; section numbers; Fla. Stat. 553.792.

**Numbers that could not be matched: none.** The only automatic non-matches are "6.1" and "13.3", section numbers. Section 13.2 (post-freeze exploration, added Nov 19) types "about 0.05 days" and "near 33 days", which round from `P5.pf.char.*.alter` and their notes. (The data file size,
237,571,006 bytes, was added to the ledger as `P5.ctx.data.bytes` from `data/DATA_NOTE.md`.)

Derived in the text (simple arithmetic on ledger values, labelled as such): the 0.82-day MAE difference between the model and
the similar-permit baseline (22.478 − 21.658), and the CV gain of the frozen model over the deterministic embedding baseline
in Table 5, marked "(arithmetic)".
