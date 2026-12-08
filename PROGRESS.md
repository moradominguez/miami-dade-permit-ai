# PROGRESS: Capstone_Update_Nov

Handoff note. Newest part on top of the per-part log. Numbers point to `results/numbers_ledger.csv` by id.

## Schedule (Nov 17 – Nov 30, 2026; report only, the presentation is handled separately)

FIU is closed Nov 25–29 (Thanksgiving Nov 26), so the plan puts the test run before the break.
Hours per week were not given; this assumes each of you can give about 2–3 focused hours a day on weekdays.

| Dates | Part | Andres | Mora |
|---|---|---|---|
| Tue 17 – Wed 18 | **1. Setup and trustworthy evaluation** | Review 01_evaluation, accept or change the two decisions below, ask Dr. Zad to confirm the test-set policy | Read PROGRESS; start the wording fixes that need no new numbers (statute label, Ridge label, ±7/±30 wording, ALTER framing, two-dataset data flow) in a copy of the docx |
| Wed 18 – Sat 21 | **2. Model upgrades (CV only)** | Quantile boosting + calibrated ranges, application_month ablation, workload features, similar-permit baseline, 30-business-day risk from the quantile model | Review CV tables as they land |
| Thu 19 – Sat 21 | **3. Text (CV only)** | Review | Controlled text experiment (structured vs text vs both; TF-IDF + one sentence-embedding model; ALTER reported separately), term chart, keyword-flag check |
| **Sun 22** | **Model freeze** | Write the frozen choices into PROGRESS.md before anything touches the test set | Same: sign off the frozen list |
| Mon 23 – Tue 24 | **4. Test once + SHAP** | Single test evaluation (both label versions, 95% week-block CIs, range coverage); SHAP global + 3 permits drawn at random within type | Turn tables into report figures |
| Tue 24 – Sun 29 | **5. Report** | Results, methods, limitations, model card | Introduction, data, discussion, note to Dr. Zad; full read-through |
| **Mon 30** | **Report finished** | Final number check against the ledger | Final proofread, submit |

Slack: Sun 22 – Mon 23 can absorb one slipped day. If Part 2 runs late, cut workload features and the
similar-permit features first (keep the similar-permit *baseline*), then the sentence-embedding arm of Part 3.

## Part log

### Post-freeze exploration (CV only, Nov 19, 2026)

Run after the single test run, at Andres's request; **not part of the headline results.** The test window, the Jan–Mar 2026
holdout, the frozen model, its artifacts and every ledger value marked final are untouched (ledger: 7 new rows `P5.pf.*`,
all existing rows verified unchanged). Same folds, seeds (42, 7, 2024) and keep rule; margin 0.053 days overall and 0.040 for
ALTER (2 x seed SD of the frozen setup's ALTER CV MAE). Script `notebooks/05_postfreeze_cv.py` (+ `capstone_postfreeze.py`),
log `results/part5_postfreeze_log.txt`, about 20 min of compute; gate: the frozen text setup rebuilt in the script matches Part 3
fold 5 seed 42 to 3.6e-15.

| Idea | CV MAE change (November labels) | Folds better | Snapshot-matched | Keep rule |
|---|---|---|---|---|
| Char TF-IDF (char_wb 2–5) added to word comments, all permits | +0.005 | 2/5 | +0.006 | no |
| same, ALTER permits | −0.046 | 4/5 | −0.051 | passes (margin 0.040) |
| Char TF-IDF instead of word comments, all permits | −0.002 | 2/5 | −0.008 | no |
| same, ALTER permits | −0.053 | 4/5 | −0.051 | passes (margin 0.040) |
| Separate ALTER-only LightGBM vs global model on the same ALTER permits | +0.299 | 0/5 | +0.251 | no |
| Rich similar-permit lookup (embedding + value + category codes + folio municipality code) vs 24.550, all | +0.093 | 3/5 | +0.130 | no |
| same, ALTER permits | +0.149 | 2/5 | +0.174 | no |

Reading: char TF-IDF is a small ALTER-only candidate (about 0.05 days on ~33), found after the test among several comparisons
with a subgroup rule not set in advance, so it needs a new untouched window; the other two ideas are rejected. Jurisdiction:
the file has no jurisdiction field (`City` is ~98% MIAMI); the first two digits of `FolioNumber` (Miami-Dade municipality code;
30 = unincorporated, 84% of permits) were used. Report: new Section 13.2 "Post-freeze exploration (CV only)"; Conclusion and
Future work renumbered 13.3 and 13.4; headline numbers unchanged. Results: `results/05_postfreeze_*.csv`.

Decision note for Mora: `report/PostFreeze_Decision_for_Mora_Nov2026.docx` (two pages, `build_postfreeze_mora.py`); recommends keeping the report as is with Section 13.2 (option A).

### Part 5: final report (done, Nov 18, 2026)

Report: `report/Capstone_Final_Report_Nov2026.docx`, built by `report/build_report.py` from `report/sections.py` on the October
write-up's styles (the original `Capstone_Update.docx` is not edited). Every result number is read from the ledger by id;
`report/ledger_ids_used.csv` lists the ids used. Context numbers from the October write-up and data notes were added to the
ledger as `P5.ctx.*` (status "context").

Sections done (each saved to the work folder when finished):
- [x] Summary; 1 Problem; 2 Data and cohort
- [x] 3 Features; 4 Models; 5 Validation, truncation, test-set history, frozen setup (done)
- [x] 6 Development results and designed tests (null results)
- [x] 7 Test results; 8 Ranges; 9 Long-processing flag; 10 Error burden; 11 Explanations (SHAP)
- [x] 12 Limitations; 13 Conclusion and future work; Appendix A model card; Appendix B reproducibility
- [x] Number check against the ledger; note to Dr. Zad

**Deliverables in `report/`:** `Capstone_Final_Report_Nov2026.docx` (13 pages: summary, 13 sections, model card, reproducibility
appendix; 12 tables, 5 figures), `Note_to_Dr_Zad_Nov2026.docx` (one page), `number_check.csv` + `number_check_summary.md`
(every number vs the ledger: none unmatched except a section number), builders `build_report.py`, `sections.py`,
`build_note_zad.py`, `number_check.py`, and `ledger_ids_used.csv`. Rebuild: `cd report && python build_report.py && python
build_note_zad.py && python number_check.py` (needs ~/Downloads/Capstone_Update.docx as the style template, or set CAP_REPORT_TEMPLATE).

**Main finding as written (tested, not the draft):** partly predictable (test MAE 21.66 days, CI 20.93–22.34, vs 29.62 overall
median); beats every baseline, by 3.6% (CI 2.6–4.7) over similar permits on the test and 3.7% (CI 2.8–4.5) on the Jan–Mar 2026
holdout; the similar-permit lookup alone gets ~90% of the improvement; alterations are 32% of permits, 46% of error, and the
edge is smallest there (2.3%, CI 0.1–4.2); text-helps-alterations is stated as a CV result.

**Things worth a human read before submitting:** (1) Section 13.1, an exploratory observation noticed after the test run (the edge over the
random forest comes from alteration permits); per Andres (Nov 18, 15:47) it sits in the discussion only, labelled as not pre-planned, and does
not support a text-helps-alterations claim; Section 7 only states that the forest ties on non-alteration permits; (2) the three random SHAP examples are ordinary,
fast permits (0–17 days), which is honest but less illustrative; (3) the note's closing question to Dr. Zad about the test-set
disclosure. Mora's name is on the report as co-author; no tasks were planned for her.

`report/Overview_for_Mora_Nov2026.docx` (two pages, built by `build_overview_mora.py` from the ledger): high-level overview for Mora for the joint review (Nov 18).

`report/October_vs_Final_for_Mora_Nov2026.docx` (two pages, `build_then_vs_now_mora.py`): October work vs November changes, why, and why the committee should like it (Nov 18). October work is framed as joint; Andres to name Mora's specific parts.

**Next step:** read the report through, then submit by Nov 30. No further runs are needed. Copy the folder to Drive.

### Part 4: freeze, test once, explain (done Nov 18, 2026)

**Status: done.** The frozen setup (below, and `results/04_frozen_setup.json`) was scored once on Oct–Dec 2025 and on the
never-scored Jan–Mar 2026 holdout after Andres's "go" (Nov 18, 13:38). Notebook `notebooks/04_test_and_shap.ipynb`
(source `04_test_and_shap_src.py`; executed, 12.3 min). Ledger: every Part 4 test/holdout number has status `final (...)`.

**Run note (disclosed).** Execution 1 computed and saved every result, then stopped at the first figure because the
workspace copy had no `figures/` folder; nbconvert does not save a failed notebook. No result was looked at. The identical
notebook was executed again after creating the folder. All saved models and feature matrices are byte-identical between the
two executions; result files are identical except RF-reference predictions, which differ by at most 6e-13 days (parallel
tree averaging), invisible at any reported precision (ledger `P4.rerun.max_abs_diff`). Before the real run, the same code ran
twice in smoke mode (fold 5 standing in for the test window) and reproduced known CV numbers exactly (point model fold 5
20.4306 = Part 3; RF reference 20.6446 = Part 2; coverage 80.99% = check 2).

**Results (test = Oct–Dec 2025, November labels, 16,077 permits; 95% week-block CIs, 14 weeks)**

| Model | MAE (CI) | Median AE | R² | Bias | ALTER MAE |
|---|---|---|---|---|---|
| **LightGBM median (point model)** | **21.658 (20.927–22.344)** | 4.79 | 0.276 | −14.09 | 30.884 |
| RF reference (structured only) | 21.859 (21.143–22.547) | 5.02 | 0.272 | −13.86 | 31.358 |
| Similar permits, embedding (main baseline) | 22.478 (21.870–23.089) | 5.00 | 0.231 | −15.23 | 31.602 |
| Similar permits, TF-IDF (footnote) | 22.699 | 5.00 | 0.231 | −14.76 | 32.238 |
| Group median | 25.126 | 6.00 | 0.081 | −18.20 | 34.838 |
| Overall median | 29.615 | 7.00 | −0.191 | −24.60 | 41.483 |

- Gain over the strongest baseline (similar permits, embedding): **3.65% (CI 2.63–4.65)**; ALTER 2.27% (0.13–4.24); non-ALTER 4.78% (4.11–5.51).
  Over the group median 13.80% (12.48–15.16); over the overall median 26.87% (25.52–28.08); over the RF reference 0.92% (0.25–1.50).
- The similar-permit lookup alone achieves **89.7%** of the point model's MAE reduction from the overall median (holdout 89.2%).
- July labels (15,840 permits, continuity with October; same November-trained model): 18.580 (17.989–19.182); October RF was 18.719.
  Within 208 days (diagnostic): 16.594.
- **Jan–Mar 2026 holdout** (16,226 permits, minimum follow-up 219 days): 17.340 (16.498–18.220); gain over similar permits 3.68% (2.84–4.49).
- CV comparators (frozen recipe): 309-day snapshot rule 19.228 (test is ~2.4 days harder than CV under equal follow-up); 219-day 16.753.
- 80% ranges: test coverage **80.4%** (median width 28.9 d); by type 76.6% (NEW) to 86.4% (EXPEDIT CHANGE OUT); ALTER 77.1%;
  permits the July file missed (n = 237) 12.2%. Holdout 82.2%.
- Long-processing flag (> 30 business days): ROC AUC **0.873**, PR AUC 0.660, Brier 0.108 (group-rate baseline 0.802 / 0.493 / 0.129);
  July labels 0.869 / 0.635 / 0.106 (October: 0.869 / 0.634 / 0.106). Holdout 0.869 / 0.609 / 0.100.
- Error burden: ALTER types are 32.2% of test permits and **45.9% of absolute error** (ALTER - INTERIOR 25.6%, ALTER - EXTERIOR 20.3%).
- SHAP (point model): category text 41.3% of total |SHAP| (ALTER 47.2%, other 38.1%), has master permit 16.0%, contractor's past
  processing time 13.0%, comment text 4.2%. Classifier: has master permit 14.2%, category codes 12.8%, permit type 12.7%.
  Note: category text and category codes carry overlapping information; SHAP splits credit between correlated inputs.
- Examples (frozen rule): permits 2026001631 (ALTER - INTERIOR), 2026015185 (RE-ROOF/REPAIR), 2026010857 (NEW).

**What the test says about the draft main finding.** Holds: partly predictable; beats every baseline; most signal is in similar
past permits. Does not hold as written: "text helps most for alteration permits" was a CV result (Part 3); the test window was
not designed to re-measure text, and on the test the model's edge over similar permits is *smallest* for ALTER permits. The
report's main finding is reworded accordingly.

**Artifacts** (`models/04_frozen/`): LightGBM q0.1/q0.5/q0.9 as LightGBM text files; feature builder and RF classifier (joblib);
TF-IDF vocabularies with idf (CSV) and SVD components (NPY) for both text fields; feature column and field lists; CQR correction,
training medians and group medians (JSON); the transformed test and holdout matrices (`X_test.npy`, `X_holdout.npy`) so the saved
LightGBM models reproduce the predictions on any machine. RF reference not saved (size); its predictions are. Predictions:
`results/04_test_predictions.csv.gz`, `results/04_holdout_predictions.csv.gz`. Tables `results/04_*.csv`; figures `figures/fig04_*`.

**Files found / restored at the start.** `data/02_derived_features.pkl` and `data/03_knn_embedding.pkl` were not in `data/`
(the brief said they were). `03_knn_embedding.pkl` was in `~/Downloads/` and `~/Downloads/Claude outputs/` (SHA-256 `c66a7681…1371`,
matches README) and was copied in. `02_derived_features.pkl` was rebuilt with the original code on the Parts 1–3 platform
(Linux x86_64, Python 3.13.18, same pinned packages): value hash 14872143648709967402 and file SHA-256 `4917f6f2…bfda`,
**both identical to the verified copy**. So the verified caches are back, and Parts 2–3 numbers stand.

**Check 1: why the Mac rebuild changed 17.7% of similar-permit values, and the fix** (`notebooks/04a_knn_diagnose.py`,
`04b_knn_deterministic.py`, `04c_knn_baseline_change.py`, `capstone_part4_lib.py`; `results/04_knn_determinism_baseline_change.csv`,
`results/04_platform_check/`; ledger `P4.repro.*`, `P4.knn_det.*`)

The Mac "work VM" is Linux on Apple silicon (aarch64), Python 3.10.12. The rebuild differed from the verified copy in
17.69% of similar-permit medians, and the mean neighbour distance differed for 92% of permits, so the similarity space
itself differed, not only the choice among ties. Three platform-dependent steps, each confirmed by running the same code
on both machines with the same numpy/pandas/scikit-learn versions:
1. **Vocabulary.** `TfidfVectorizer(max_features=5000)` keeps the most frequent terms with an unstable sort; terms tied at
   the cutoff are kept differently on x86 and ARM. The two platforms' vocabularies differed in 76 terms.
2. **Randomized SVD.** The default `TruncatedSVD` solver is not converged; it amplified rounding differences (cosine
   similarities between the same permits differed by up to 0.88 across platforms; 0.08 with the ARPACK solver).
3. **Ties at the 20th neighbour.** Identical texts and fields give exactly equal distances: 15.0% of permits have a tie
   straddling the 20th place (11.1% with different days among the tied permits). `np.argpartition` picks among them
   in a CPU-dependent way, and float32 distances add near-ties.

**Fix (deterministic search):** vocabulary chosen by a stable sort on (document frequency, term); ARPACK SVD; float64
distances rounded to 1e-6 with ties broken by permit number; outputs rounded to 9 decimals. Result: **identical value hashes
on Linux x86_64 / Python 3.13.18 / scipy 1.18.1 and on the Mac VM aarch64 / Python 3.10.12 / scipy 1.15.3**, for both versions
(TF-IDF 17836719071817030812, embedding 2138283702576626178). Saved as `data/04_knn_det_tfidf.pkl`, `data/04_knn_det_embedding.pkl`.

**Effect on the baselines (CV MAE, days; keep margin 0.053): both well within the margin, so no stop was needed.**

| Baseline | Labels | Old | Deterministic | Change | Fold changes |
|---|---|---|---|---|---|
| Similar permits, embedding (main, D8) | November | 24.559 | 24.550 | −0.009 | −0.002 −0.019 −0.003 −0.017 −0.002 |
| Similar permits, embedding | Snapshot-matched | 17.198 | 17.188 | −0.010 | |
| Similar permits, TF-IDF (footnote) | November | 24.784 | 24.790 | +0.007 | +0.013 +0.044 −0.012 −0.020 +0.009 |
| Similar permits, TF-IDF | Snapshot-matched | 17.416 | 17.430 | +0.014 | |
ALTER: TF-IDF +0.023 (one fold +0.056), embedding −0.010. The deterministic versions are the frozen baselines.

`requirements.txt` (pinned) written; Python 3.13.18. The model itself (LightGBM + TF-IDF/SVD text) still uses the
randomized SVD from Part 3 and is frozen as is; it reproduces exactly on this platform (check 2 gate), so Part 4 must run here.

**Check 2: q0.1/q0.9 and the CQR-A correction recomputed with the text features** (`notebooks/04d_cqr_with_text.py`,
`notebooks/capstone_frozen.py`; `results/04_cqr_text_cv_coverage.csv`, `results/04_cqr_text_cv_summary.json`; ledger `P4.cqr.*`)
- Gate passed: the frozen code's q0.5 model reproduces Part 3's seed-42 folds for "LightGBM + both texts" (max difference 3.6e-15).
- **Correction: 0.0264 on log(1+days)** (pooled out-of-fold scores, folds 2–5), down from 0.0433 without text: the text-aware
  q0.1/q0.9 are already closer to 80% raw.
- Honest forward check (correction from folds 2–4, applied to fold 5): **81.2% coverage**, median width 27.2 days; the 12 largest
  types 78.2–83.8% (Part 2 without text: 81.65%, 77.0–85.0%); ALTER types 80.8%; raw quantiles 74.4%.
- Pooled folds 2–5 with the final correction: 80.0% overall (in-sample by construction); by type 77.5% (ALTER - EXTERIOR) to 83.1%;
  ALTER types 78.4%. Per fold: 67.7% in fold 1 (not used for calibration; slower period), 78.2–81.0% in folds 2–5.
- Permits the July file missed (fold 5, n = 116): 5.2% coverage. The ranges still do not cover the slow tail.
- Quantile crossing among q0.1/q0.5/q0.9: 2.3% of permits before sorting; q0.1 > q0.9 in 0.001%. Sorted per permit.

**Check 3: frozen setup** → `results/04_frozen_setup.json` (full detail). In plain words:
1. Data: November download; training = applications Jul 28, 2024 – Sep 30, 2025 with November labels (82,616 permits).
2. Features: October structured set minus application_month, plus TF-IDF → 64 SVD components of the comments and of the
   category descriptions, fitted on training rows only. No workload, similar-permit or regex features.
3. Point model: LightGBM median (q0.5) on log(1+days), Part 2 settings, seed 42. Reference: tuned RF (structured only).
4. 80% range: LightGBM q0.1/q0.9, sorted with the median, widened by 0.0264 on the log scale. No guarantee claimed.
5. Long-processing flag (> 30 business days; not the statutory clock): RF classifier, October settings, no application_month.
6. Baselines: overall median, group median, similar permits with embeddings (main), similar permits with TF-IDF (footnote).
7. Windows: Oct–Dec 2025 test, scored once; Jan–Mar 2026 never-scored holdout, same frozen models.
8. Label rules: November (primary), July (continuity, 15,840 permits), within 208 days (diagnostic); CV comparator under
   a 309-day snapshot rule (219-day for the holdout). All versions use the same models trained on November labels.
9. Metrics: MAE with 95% week-block CIs, median AE, R², mean bias, gain over each baseline with CI; range coverage overall,
   by type, ALTER, on permits the July file missed; ROC AUC, PR AUC, Brier; ALTER separately throughout; error-burden table.
10. SHAP example rule (fixed now): one random permit (numpy default_rng(42)) from each of ALTER - INTERIOR, RE-ROOF/REPAIR
    and NEW, in that order, among Oct–Dec 2025 test permits with a non-empty comment; no outcome or error is used.

**Next step: Part 5 (the final report), in a new chat with the same brief.** Everything it needs is in this folder:
- Main finding, reworded to match the test (draft for the report's summary; numbers are ledger ids):
  "Permit processing time is partly predictable from the application alone: on Oct–Dec 2025 applications the model's median
  error is 21.7 days (`P4.test.nov.all.point.mae`, CI 20.9–22.3) against 29.6 for a single overall median. It beats every simple
  baseline, including the strongest, the median time of the 20 most similar past permits, by 3.6% (`P4.test.nov.all.gain.point_vs_similar_emb`,
  CI 2.6–4.7), and by 3.7% on never-scored Jan–Mar 2026 applications (`P4.holdout.nov.all.gain.point_vs_similar_emb`). But that
  similar-permit lookup alone already achieves about 90% of the model's improvement over the overall median (`P4.test.nov.all.share_of_gain_from_similar`).
  Alteration permits remain the hardest: 32% of permits but 46% of the absolute error (`P4.test.burden.ALTER_types_combined`),
  and the model's edge over similar permits is smallest there (2.3%, CI 0.1–4.2). Text helped most for alterations in
  cross-validation (Part 3), but the test was not designed to re-measure it."
- Report build: copy `~/Downloads/Capstone_Update.docx` into `report/` as a template (Times New Roman; Heading 1 numbered
  sections; List Bullet; tables), replace the body with python-docx, keep authors Andres Castellanos and Mora Dominguez.
  Figures: fig01_slow_share_by_month, fig01_fold_mae_by_regime, fig02_range_coverage_by_type, fig03_terms_slower_faster,
  fig04_shap_global, fig04_shap_examples, fig04_coverage_and_error_burden.
- Tables: `results/04_test_accuracy.csv`, `04_test_gains_ci.csv`, `04_test_range_coverage.csv`, `04_test_risk.csv`,
  `04_error_burden.csv`, `04_test_set_history.csv`, `04_cv_comparator.csv`, `04_shap_global_*.csv`, `04_shap_examples.csv`;
  null results: `02_feature_verdicts.csv`, `02_model_family_summary.csv`, `03_text_summary.csv`, `03b_embedding_vs_tfidf.csv`.
- Wording fixes from the brief: the October Ridge 23.587 was text-included (TF-IDF in the linear preprocessor; structured-only
  Ridge 24.294); drop the "±30-day substantially better" claim; ALTER = the error burden; "long-processing flag", not the statutory
  clock (Fla. Stat. 553.792); 262,816 (ArcGIS file, 1982–2026) and 139,595 (issued-permits snapshot) are two datasets.
- Disclose in the report: the July-label rows use the November-trained model (Andres, Nov 18); the execution-1 stop (Run note above);
  refitting reproduces exactly only on Linux x86_64 / Python 3.13.18 with requirements.txt; saved artifacts check on any machine
  (`notebooks/04_check_from_artifacts.py`).

**Pre-test checks (Nov 18, before "go")**

**Platform check files.** `results/04_platform_check/` holds both machines' summaries (Mac: `summary_tfidf.json`, `summary_emb.json`, `components.npz`, `mac_run.py`; the earlier unrounded Mac `knn_det_tfidf` pickle is kept as `…_superseded.pkl`).


### Part 3: text, CV only (done, Nov 17, 2026; embedding arms run Nov 17 evening)

**Decisions from Andres after Part 2 (Nov 17, 16:11):** D5 accepted (LightGBM median model as the point prediction);
D7 accepted (RF classifier for the 30-business-day risk); CQR ranges adopted; **D3.4 accepted: the Jan–Mar 2026
holdout goes into the single Part 4 run, reported with its shorter follow-up.** PROGRESS.md and the ledger supersede the
numbers in the original brief.

**Pre-Part-3 check: is LightGBM's ~3.3% edge over the similar-permit baseline consistent?** (`notebooks/02c_lgbm_vs_similar_permits.ipynb`,
`results/02c_*.csv`, ledger `P2c.gain.*`; fold wins use 3-seed mean MAE, CIs resample whole weeks with seed-42 predictions)

| Labels | Scope | Folds LightGBM better | Gain | 95% CI |
|---|---|---|---|---|
| November | All permits | 4/5 | 3.26% | 2.59–3.93 |
| November | ALTER | 5/5 | 2.27% | 1.30–3.19 |
| Snapshot-matched | All permits | 5/5 | 5.60% | 4.81–6.66 |
| Snapshot-matched | ALTER | 5/5 | 3.48% | 2.25–5.01 |

**Consistent, but small, and it vanishes where labels are most complete.** In fold 1 (November labels, the window with
the longest follow-up) LightGBM and the baseline tie (29.379 vs 29.370). The edge is smallest for ALTER permits.

**Part 3 status: done.** `notebooks/03_text.ipynb` (executed with embeddings in 30.5 min on 2 CPUs), decision script
`notebooks/03b_embedding_vs_tfidf.py`, cache builders (see README), helpers `notebooks/capstone_text_flags.py`, tables `results/03_*.csv`
and `results/03b_embedding_vs_tfidf.csv`, figure `figures/fig03_terms_slower_faster`, log `results/part3_log.txt`, ledger `P3.*`, `P3b.*`.
Embeddings: `data/03_text_embeddings_minilm.npy`, all-MiniLM-L6-v2 (frozen), 61,667 × 384 float16, SHA-256 `ec25d211…11e7`,
made in Colab on a T4 GPU (sentence-transformers 5.7.0, torch 2.14.1+cu130; model commit not reported). The test set was not touched.
Keep margin this run: 2 × LightGBM seed SD = 0.053 days.

**Data facts that shape the text results.** The comment field is short (median 14 characters, maximum 34) and often cut
mid-word. "After the fact" is almost always written "LEGALIZE/LEGALIZATION" (2.6% of permits vs 0.01% that say "after the fact").
"REVISION" does not occur.

**1. Controlled experiment (CV MAE in days, November labels; LightGBM mean of 3 seeds; ALTER = 32.5% of permits)**

| Model / arm (TF-IDF) | MAE | vs structured (folds better) | vs similar-permit baseline | ALTER MAE (vs structured) | Snapshot-matched vs structured | Keep? |
|---|---|---|---|---|---|---|
| Baseline: group median | 27.698 | | −11.8% | 37.106 | | |
| Baseline: similar permits | 24.784 | | 0 | 34.147 | | |
| LightGBM structured only | 23.976 | | +3.26% | 33.371 | | |
| LightGBM + comments | 23.868 | −0.108 (5/5) | +3.69% | 33.052 (−0.32) | +0.038 | yes |
| LightGBM + category descriptions | 23.887 | −0.089 (4/5) | +3.62% | 33.235 (−0.14) | +0.015 | yes |
| **LightGBM + both texts** | **23.773** | **−0.203 (5/5)** | **+4.08% (CI 3.48–4.86)** | **32.893 (−0.48)** | −0.032 | **yes** |
| LightGBM + both texts + broadened flags | 23.762 | −0.010 vs both texts (4/5) | +4.12% | 32.843 | | no: within noise of both texts |
| LightGBM text only (both) | 25.088 | +1.11 (0/5) | −1.23% | 34.125 | | no |
| Ridge structured only | 25.695 | | −3.68% | 34.941 | | |
| Ridge + both texts | 24.993 | −0.702 (5/5) | −0.85% (CI −2.03 to 0.23) | 34.239 | −0.416 | helps Ridge, but Ridge stays behind both LightGBM and the similar-permit baseline |

What it means. Text helps, modestly and consistently, once it is in the tree model. It raises LightGBM's edge over the
similar-permit baseline from 3.3% to 4.1%, and the gain is largest for ALTER permits (−0.48 days; edge over the similar-permit
baseline 2.3% → 3.7%). Almost all of it shows on November labels and little snapshot-matched (−0.03), so text mainly
helps with the slow tail that fuller labels reveal (e.g. legalizations). Text alone never beats either baseline:
the free-text comments alone are 24% worse than the similar-permit baseline. Every arm vs both baselines, with
week-block CIs, overall and ALTER: `results/03_text_summary.csv`, `results/03_text_ci_vs_similar.csv`.

**1b. Sentence embeddings vs TF-IDF** (`results/03b_embedding_vs_tfidf.csv`, `results/03_knn_embedding_vs_tfidf.csv`; ledger `P3b.*`, `P3.knn_emb.*`)

| Arm (November labels) | TF-IDF MAE | Embedding MAE | Change | Folds better / by > margin | ALTER change | Snapshot-matched change |
|---|---|---|---|---|---|---|
| **LightGBM + both texts (the candidate)** | 23.773 | 23.755 | −0.017 | 1/5 / 1/5 | −0.015 | −0.035 |
| LightGBM + comments | 23.868 | 23.851 | −0.017 | 4/5 / 1/5 | −0.004 | −0.049 |
| LightGBM + category descriptions | 23.887 | 23.903 | +0.016 | 1/5 / 0/5 | +0.015 | −0.006 |
| LightGBM text only: comments | 30.729 | 30.354 | −0.375 | 5/5 / 5/5 | −0.337 | −0.277 |
| Ridge + both texts | 24.993 | 24.978 | −0.016 | 3/5 / 2/5 | −0.035 | −0.019 |

**Decision (rule fixed before the run: embeddings replace TF-IDF only if better by > 0.053 days in ≥ 4 of 5 folds): keep TF-IDF.**
In the candidate model the embeddings tie TF-IDF (−0.017 days; fold changes −0.25, +0.01, +0.10, +0.04, +0.01). Against the
similar-permit baseline both give +4.12% (seed 42; CIs 3.48–4.86 TF-IDF, 3.38–4.86 embedding). Embeddings only clearly win when the
free-text comments are used *alone* (−0.38 days, 5/5), i.e. they read the short comments better, but that arm is still 22% worse than
the similar-permit baseline, and the gain disappears once the structured fields are in. TF-IDF is also simpler to explain and needs no
Colab/GPU step at prediction time.

**Similar-permit baseline found with embeddings is better than the TF-IDF version:** 24.559 vs 24.784 days (+0.91%, 95% CI 0.39–1.47,
4/5 folds; ALTER +1.07%, 5/5; snapshot-matched +1.25%, 5/5). It is a baseline only (no model change). Against this stronger
baseline, LightGBM + both texts (23.773) is about 3.2% better (simple arithmetic on the two CV MAEs, not a separately bootstrapped figure).
See decision D8 below.

**2. Terms (associations, not causes):** `figures/fig03_terms_slower_faster.png`, `results/03_term_associations.csv`.
Slower, holding structured fields fixed: FIRE ALARM, SIGN, LEGAL/LEGALIZE/LEGALIZATION/LEG, FAMILY, DUPLEX,
CONSTRUCTION. Faster: SHUTTERS, AWNING, ACCORDION, SHED, ALUM TERRACE, TENT, EVENT. Overlapping pairs
(FIRE ALARM vs ALARM) are estimated jointly and must be read together.

**3. Regex flags vs 220 comments labelled by Claude** (`results/03_regex_agreement.csv`; the sample is stratified, so recall describes the sample):
- AFTER THE FACT as specified: precision 1.00, **recall 0.10**, κ 0.15, 0.01% of permits. Broadened (`AFTER THE FACT|ATF|LEGALIZ`): precision 1.00, recall 0.98, κ 0.99, 2.6% of permits.
- REVISION: no labelled positives in practice (1 uncertain case); the word does not occur. Drop.
- STRUCTURAL as specified: precision 1.00, recall 0.96, κ 0.98, but only 0.05% of permits. Broadened: recall 1.00 but precision 0.61. Keep the specified form if any.
- DEMO: precision 0.94, recall 0.78, κ 0.83; it misses "REMOVE …" wording and largely duplicates the DEMOLISH application type.
- In the model: the broadened flags help LightGBM on their own (−0.095, 5/5), the specified ones do not (−0.029). On top of both texts the
  broadened flags add −0.010, within noise, so the **flags are not needed once the text is in**. They remain useful as readable
  labels for the explanation and demo (e.g. "legalization / after-the-fact permit").

**Recommendation for the final model (confirmed by the embedding run).** Add **TF-IDF → 64-dimension SVD of the comments and of the
category descriptions, both fitted inside the training data**, to the LightGBM median model. No regex flags in the model; no Ridge.
Sentence embeddings were tested and did not beat this by the margin (1/5 folds), so TF-IDF stays.

**Consequence for the freeze.** Part 2's ranges (CQR correction 0.0433) and quantile risk were computed *without* text.
If text goes in, the 0.1/0.9 quantile models and the CQR correction must be recomputed on CV with the text features
before Part 4. That's a short CV step (about 10 min), to run at the start of Part 4 before anything touches the test set. The RF
classifier stays as decided (D7; text untested there).

**Decision for Andres (D8): which similar-permit baseline to report as "the" baseline.** Recommended: report the embedding
version (24.559) as the main similar-permit baseline, because the report should beat the strongest simple baseline it has, and keep the
TF-IDF version (24.784) in a footnote, since Part 2's numbers used it. This changes no model, only the comparison line. If you prefer
to keep the TF-IDF baseline, nothing needs rerunning.

**Run notes (Nov 17 evening).**
- `data/02_derived_features.pkl` was not in the work folder (it lived only in an earlier chat's workspace). It was rebuilt with the
  same code as `02_models` §2. A full rerun of `03_text` *without* embeddings then reproduced every earlier Part 3 number exactly
  (LightGBM structured only 23.976, + both texts 23.773; difference 0.000 in all 22 arms, per-seed folds, CIs, terms and regex tables).
  `capstone_models_lib.attach_derived()` now rebuilds this cache automatically if it is missing (tested: identical file).
- The first run with embeddings ran out of memory (8 GB) in section 4. `03_knn_embedding.pkl` was then built in a separate process
  (`notebooks/03_build_knn_embedding_cache.py`, same code) and the whole notebook rerun cleanly; sections 1–3 matched the crashed run.
- All caches are saved in `data/`; README lists each with its hashes. `xgboost` must be installed to load the project.
- **Platform caveat:** a test rebuild of `02_derived_features.pkl` on the Mac's work VM (Python 3.10) differed from the verified
  copy in 17.7% of similar-permit values. `attach_derived()` now checks the contents against the verified value hash and stops on a
  mismatch. Keep the verified files and run Part 4 in the same Linux / Python 3.13 environment as Parts 1–3.

**Next step: model freeze, then Part 4.** (1) Andres and Mora sign off the frozen list (LightGBM q0.5 + TF-IDF/SVD text features,
RF classifier for the 30-business-day risk, CQR ranges) and decide D8. (2) Start a new chat with the Part 4 brief. Part 4 first
recomputes the 0.1/0.9 quantile models and the CQR correction on CV *with* the text features (about 10 min), writes the frozen
setup to `results/`, and only then runs the single test evaluation (Oct–Dec 2025 plus the Jan–Mar 2026 holdout, D3.4).

### Part 2: model upgrades, CV only (done, Nov 17, 2026)

**Files:** `notebooks/02_models.ipynb` (executed, 29.8 min), `notebooks/02b_classifier_month.ipynb` (2.4 min),
`notebooks/capstone_models_lib.py`; tables `results/02_*.csv`, `results/02b_*.csv`; figures `fig02_range_coverage_by_type`,
`fig02_risk_reliability`; candidate setup `results/02_candidate_final_setup.json`; progress log `results/part2_log.txt`.
Labels: November (primary) plus the snapshot-matched check (Part 1, D2). **The test set was not touched.**

**How decisions were made.** The keep rule was fixed before any feature result: a change is kept only if, averaged
over 3 seeds on November labels, it lowers MAE in at least 4 of 5 folds, lowers the mean by more than 2 × the seed
SD, and does not lose more than that margin under the snapshot-matched rule. Seed SD of the mean CV MAE: 0.003–0.026
days (`P2.noise.*`), so margins are 0.01–0.03 days. The ~0.03-day noise in the brief was about right for the RF.

**Sweep (trimmed design, per Andres's Nov 17 instruction).** Up to 20 Optuna trials per model on folds 3–5; LightGBM
early stopping (100 rounds on the latest 15% of each training window); median pruning; best settings confirmed on all
5 folds. Time: 3.1 min (LightGBM), 12.2 min (RF). The first run (30 trials on all 5 folds, about 50 min of tuning) is
archived in `results/02_run1_30trials/`; it led to the same conclusions.

**Results (CV MAE in days, mean of folds; November labels / snapshot-matched)**

| Step | Result | Verdict |
|---|---|---|
| 1. Tuned LightGBM q0.5 vs RF | LightGBM 23.975 / 16.446; tuned RF 23.933 / 16.462; October RF 23.944 / 16.441 (October features) | **Tie.** Nothing beats noise. Tuning the RF moved it 0.011 days. |
| 3a. Drop application_month | +0.002 days (2/5 folds); snapshot-matched −0.024 | No signal: **dropped**, by the pre-set rule (a month learned from one year is a period effect). Same for the classifier (02b: ROC AUC 0.8816 either way). |
| 3b. Workload, filed in prior 7/30 d | +0.119 days, worse in 5/5 folds | **Rejected.** |
| 3b. Workload, issued in prior 7/30 d | +0.128 days, worse in 4/5 folds | **Rejected.** (Filed and issued counts correlate 0.998.) |
| 4. Similar-past-permit features | −0.019 days (1/5 folds better); snapshot-matched +0.026 | **Rejected** (no consistent gain). |
| 4. Baseline: median of 20 similar past permits | **24.784 / 17.416**, vs group median 27.698 / 19.034 | **New strongest baseline** (`P2.knnbase.*`). |
| Chosen features | October features minus application_month | LightGBM 23.976 / 16.423; tuned RF 23.934 / 16.444 (`P2.final_features.*`). |
| 2. 80% ranges (fold-5 forward check) | CQR-A (refit + pooled out-of-fold): 81.7%, 12 largest types 77.0–85.0%, median width 27.9 d. CQR-B (no refit): 78.9%, 76.4–80.9%, 27.1 d. October method: 79.7% but 68.9–87.8% by type, 21.8 d. Raw quantiles: 73.6%. Mondrian: 81.7%, spread 12.3 pts (no better than A). | **CQR-A for the final model.** |
| 2. Very slow permits | Of 116 fold-5 permits the July file missed, CQR ranges contain 4–5% | Ranges do **not** cover the slow tail; say so. |
| 5. Risk > 30 business days | RF classifier ROC AUC 0.881 vs 0.873 from the quantile grid (higher in 5/5 folds); PR AUC 0.656 vs 0.650; Brier 0.101 vs 0.100 | **Keep the RF classifier.** The quantile-based risk is well calibrated but ranks worse. |

**What changes in the story (important for the report).** Against the group median the models still gain about 13.4–13.7%
in every regime. But the new similar-permit baseline is much stronger, and against it the gain is only **3.3–3.4%**
on November labels and **5.6–5.7%** snapshot-matched (`P2.gain.*`). The honest headline is: *the model beats every
baseline, but most of the predictable signal is captured by looking up the 20 most similar permits that were already
issued.* That is a defensible, interesting finding; the "13% over the best baseline" sentence must not survive.

**The calibration question (fold 5 vs the final model), answered.** The October range, and CQR calibrated on fold 5,
calibrate one model (trained to Jul 21, 2025) and apply the correction to another (refit on all data). Two sound
protocols, checked forward with fold 5 as a pseudo-test:
- A: every fold's model is trained only on earlier data, so its scores on its own window are honest out-of-time scores.
  Pooling them (folds 2–4 for the check, folds 2–5 for the final) calibrates a procedure, "fit on everything before
  the window", rather than one fitted object. The refit final model is one more draw from that same procedure.
- B: calibrate a model and use that exact model, unrefit. Exact pairing, but it gives up the latest months of data.
Both land within about 2 points of 80% on fold 5 (A 81.7%, B 78.9%). A keeps all training data, errs on the safe side,
and its spread across types (8 pts) is under half the October method's (18.9 pts). So: A, with no coverage guarantee
claimed (time shift and truncation break exchangeability), and coverage reported as measured, overall and by type.

**Candidate final setup (to freeze on Sun Nov 22, after Part 3).** Saved in `results/02_candidate_final_setup.json`;
the point-model choice below overrides that file's automatic pick (see D5).
- Labels: November download. Training: applications Jul 28, 2024 – Sep 30, 2025.
- Features: the October set minus `application_month` (13 numeric, 6 categorical, the category codes). No workload or
  similar-permit features (Part 3 may add text).
- Point estimate: LightGBM q0.5 on log(1+days) (170 trees, learning rate 0.041, 223 leaves, min child 19, subsample 0.72,
  colsample 0.72, lambda 0.39). Tuned RF (depth 21, max_features 0.26, leaf 2) is reported alongside as the reference.
- 80% range: LightGBM q0.1/q0.9 refit on all training data, widened by the CQR-A correction 0.0433 on log(1+days)
  (pooled out-of-fold scores, folds 2–5).
- Long-processing flag (> 30 business days): RF classifier, October settings (depth 20), without application_month.
- Baselines in Part 4: overall median, group median, and the median of 20 similar past permits.

**Decisions**
- **D4. Drop application_month** from both the regression and the classifier: no measurable value, and it acts as a one-off period effect.
- **D5. Point model: LightGBM q0.5, not the RF**, although the RF is 0.04 days better on November labels (within
  noise; LightGBM is 0.02 better snapshot-matched). Reason: one model then gives the median, the range and the SHAP
  explanation, which fixes the review's "explanations describe a different model" problem. The median always sits inside
  its own range. *If you'd rather headline the RF, both are measured and it is a one-line change in Part 4.*
- **D6. No workload or similar-permit features.** They failed the keep rule.
- **D7. Keep the RF classifier** for the 30-business-day flag. It ranks better in every fold.

**Open issues**
- 53.9% of permits had at least one crossing among the 11 independently fitted quantiles. They are sorted per permit
  before use; 0.1/0.9 crossings would only matter if q0.1 > q0.9, which sorting removes. Mention in the model card.
- The ranges do not cover the slow tail (4–5% coverage on permits issued after July 27). Report it as a limitation.
- Copy the folder to the shared Drive (still no Drive access from here).
- D3.4 (Jan–Mar 2026 never-seen holdout) still needs a yes/no from you and Dr. Zad before Part 4.

**Next step: Part 3 (text, CV only).** Start a new chat with the Part 3 brief. Use the chosen features and the tuned
LightGBM q0.5 as the structured arm (23.976 November labels; 16.423 snapshot-matched), and the same keep rule and seeds.
Report ALTER types separately.

### Part 1: setup and trustworthy evaluation (done, Nov 17, 2026)

**Files checked**

| File | Where | Status |
|---|---|---|
| Data `miamidade_permit_data_9070608812524464777.csv` | Downloads | 237,571,006 bytes, SHA-256 `c4468b42…bac61224`. Matches. It is the November download. |
| `capstone_truncation_check/` (truncation_check.py, notebook copy, 3 check CSVs) | Downloads | Present; truncation_check.py SHA-256 `d688ddcb…` matches the audit. Its window logic and 208-day rule were reused. |
| `capstone_reproduction/` (Nov 8 audit rerun: scripts, logs, tables) | Downloads | Present; `make_july_cut.py` and `truncation_forest.py` were the starting point for 01_evaluation. |
| The review | Downloads `CAPSTONEREVIEWACTIONPLAN.md` (Nov 7) | Read. **Not in the Project:** the Project holds only the Nov 8 audit PDF (`Final_Independent Audit…pdf`), also read. |
| `CapstoneUpdated.ipynb` (43 cells, 27 code) | Downloads copy used | SHA-256 `2782cfaa…`, the hash the audit found for the Drive copy (byte-identical). Not modified. |
| `Capstone_Update.docx` | Downloads copy | Opens; not needed until Part 5. Not modified. |
| Shared Drive folder "Capstone " | — | **No Drive access from here.** Please drag `Capstone_Update_Nov` into the folder next to UPDATE. |

**Done**
- `notebooks/01_evaluation.ipynb` (executed, 5.3 min) with `notebooks/capstone_eval_lib.py`.
- Reproduction gate passed exactly on the rebuilt July cut (ledger `P1.repro.*`): RF depth 25 CV MAE **22.340**
  (folds 27.948, 23.102, 21.820, 20.468, 18.364), Ridge + TF-IDF 23.585, overall median 29.941, group median 25.902.
- Re-evaluation under four follow-up rules, each applied to training *and* validation labels (ledger `P1.cv_mae.*`).
- Per-fold tables: `results/01_cv_folds_{mae,median_ae,rmse,r2,bias,within7,within30}.csv`; sizes, ratios, summary.
- Figures: `figures/fig01_slow_share_by_month` (replaces the median-by-month figure) and `figures/fig01_fold_mae_by_regime`.
- Week-block bootstrap CI code (`week_block_bootstrap`, `by_fold=False` for the test window in Part 4), applied to CV:
  `results/01_cv_bootstrap_ci.csv`.
- The test set was not scored. 2026 applications were not touched.

**Key numbers (CV, mean of 5 folds; ledger ids in brackets)**

| Follow-up rule (train + validation labels) | RF MAE | Group-median MAE | RF gain (95% week-block CI) | RF folds 1→5 |
|---|---|---|---|---|
| July labels, as reported [`P1.cv_mae.reported.*`] | 22.340 | 25.902 | 13.8% (12.7–14.8) | 27.9, 23.1, 21.8, 20.5, 18.4 |
| November labels, fuller [`P1.cv_mae.november.*`] | 23.940 | 27.698 | 13.6% (12.6–14.6) | 29.2, 24.1, 23.0, 22.8, 20.7 |
| Snapshot-matched: window end + 208 d [`P1.cv_mae.asof.*`] | 16.448 | 19.034 | 13.6% (12.5–14.7) | 18.2, 16.6, 15.7, 15.8, 16.0 |
| Issued within 208 days, diagnostic [`P1.cv_mae.complete208.*`] | 15.206 | 17.509 | 13.2% (12.1–14.2) | 16.8, 15.1, 14.8, 14.6, 14.8 |

What they show:
1. **The falling fold MAE is mostly truncation.** Under the snapshot-matched rule every fold has the test window's
   own follow-up geometry, and RF fold MAE goes 18.2, 16.6, 15.7, 15.8, 16.0: folds 2–5 sit within 0.86 days of each
   other, and only fold 1 (Oct–Dec 2024 applications) stays about 2 days worse. The baselines behave the same way.
2. **Fold 1 is genuinely slower, not just better observed.** In the slow-share figure, at an equal 208-day horizon,
   6.3% of Dec 2024 applications took over 120 days against 3.9% for Jan 2025 (`P1.slow120.*`). The Jan 1, 2025
   permit-deadline reform falls in that gap, but this analysis does not test it as a cause.
3. **The RF's edge is stable.** RF/group-median MAE is 0.84–0.88 in every fold under every rule, and the gain's CI is
   about 12–15% in all four. The relative claim ("about 13–14% better than the best baseline") survives truncation;
   the absolute MAE depends heavily on which permits are counted.
4. **Test did not "beat" CV once truncation is equalized.** The October test MAE (18.7, July labels) came from a
   window with 208–299 days of follow-up, while the CV folds had 300–655. Under the snapshot-matched rule, CV MAE is
   16.4. The comparable earlier test score is 18.7 (`HIST.test.audit.rf.july`), so the test window looks about 2
   days harder, not easier. Both numbers already existed; no new test scoring was done.
5. **Bias.** RF mean bias is −13.1 days (July labels) and −14.5 (November labels): it underpredicts more as more slow
   permits become visible. Part 2's quantile models should address this.

**Decisions**

- **D1. Report the rebuilt July cut, not the October numbers.** The original July snapshot is not in Downloads or
  Drive. The issue-date cut rebuilds the same cohort, folds and counts, and the July cohort's features and outcomes
  are identical to the November file's. But the county revised some records after July (codes 31–40 renamed; at least 2
  test permits changed type), so the October 22.338 becomes 22.340. Every new number is compared with 22.340, and
  the report says why the October numbers differ slightly. Never mix the two.

- **D2. Primary estimand: full, with the fullest labels available (the "November labels" rule).**
  It means MAE over *every issued permit* in the window, with training and evaluation labels from the November
  download (issued by 2026-11-05).
  *Why:* it is closest to the error an applicant would actually face. It keeps the slow permits that are the whole
  reason to predict timelines. And it gives the model fuller training labels. The 208-day rule drops fully observed slow
  permits and so measures an easier population (15.2 vs 23.9 days for the same forest); it stays a labelled diagnostic.
  The snapshot-matched rule is the right *comparability check*: it puts folds and test on the same follow-up
  footing, so it is reported beside the primary number, never instead of it.
  *How it applies:* Parts 2–3 select on November-label CV MAE (baseline to beat: RF 23.940). A change is kept only
  if it wins in every fold or nearly so, by more than the run-to-run noise, *and* does not lose under the
  snapshot-matched rule.
  *Caveat for the report:* November labels are still incomplete. CV windows have at least 401 days of follow-up,
  the test window at least 309 (Dec 31, 2025 + 309 d = Nov 5, 2026). So the test number stays slightly optimistic,
  and in Part 4 the CV comparator should use the same 309-day snapshot rule. Every metric is conditional on the permit
  having been issued (withdrawn, denied and pending applications are not in the file).

- **D3. Test-set policy.** The review contradicts itself. Its line 55 says to rescore the trained forest on the fuller
  test set now, while lines 13 and 135 say to freeze Nov 22 and score once. The Nov 8 audit then did the rescoring
  (21.868).
  1. **Oct–Dec 2025 stays the test set, and the report discloses that it has been seen.** It was scored in 5 cells of
     the October notebook (RF 18.719); its error analysis chose the text experiment; and the Nov 8 audit rescored the
     same forest (18.728 rebuilt cut; 21.868 November labels; 16.674 within 208 days). All of these sit in the
     ledger as `HIST.test.*` and go into a "test-set history" table in the report.
  2. **No further test scoring until Part 4.** Not even the "fuller test set now": that rescoring already exists, and
     another look informs no decision.
  3. **Part 4 scores the frozen model once**, in a single run that produces every version: November labels
     (primary, 16,077 permits), July labels (continuity with October), within-208-days (diagnostic), the two
     baselines, 95% week-block CIs and range coverage (overall, by type, and on the permits July missed).
  4. **Proposed, needs your and Dr. Zad's yes/no: a never-seen secondary holdout.** Applications filed Jan–Mar 2026,
     labelled from the November download, have never been scored by anyone; their minimum follow-up is 219 days. I
     recommend adding them to the single Part 4 run as the one truly untouched check. Nothing in Part 1 looked at
     them.

**Corrections to the brief** (the files win)
- "Rebuilds our cohort exactly": the counts and folds match exactly, but the records differ slightly (D1), so CV is 22.340, not 22.338.
- "True test MAE estimated near 22 days" is superseded: the audit measured 21.868 on November labels (`HIST.test.audit.rf.nov`).
- "Fold-to-fold noise ~0.03 days" is a lower bound from one column-order rerun. The audit saw up to 0.045, and seed noise was never measured. Part 2 measures it (3 seeds) before using it as a threshold.
- "Under one 208-day horizon the baseline's decline disappears after fold 1": confirmed, for the RF too. But that rule changes the population; the snapshot-matched rule shows the same flattening without dropping slow permits from the training data.
- The review is in Downloads as `CAPSTONEREVIEWACTIONPLAN.md`; the Project holds the Nov 8 audit PDF, not a `Capstone_Review_…md`.
- 262,816 → 139,595 is two datasets (the abandoned ArcGIS file and the issued-permits snapshot), not one flow.

**Open issues**
- Copy this folder to the shared Drive folder (no Drive access from here).
- D3.4 (Jan–Mar 2026 holdout) needs a yes/no before Part 4.
- Hours per week were not given; the schedule assumes about 2–3 hours a day each.

**Next step: Part 2 (model upgrades, CV only).** Start a new chat with the Part 2 brief. First measure run-to-run
noise (RF over 3 seeds, November-label CV) to set the keep/drop threshold. Then: tuned quantile boosting (0.1/0.5/0.9)
with an equal tuning budget for the RF; calibrated per-permit ranges (calibrate on pooled out-of-fold residuals
from folds 2–5, report coverage by type, no guarantee claimed); application_month ablation; workload from permits
*issued* in the prior 30 days; the similar-past-permits baseline (neighbours issued before the filing date); and
30-business-day risk read off the quantile model vs the classifier. Baseline to beat: RF 23.940 (November labels),
16.448 (snapshot-matched).
