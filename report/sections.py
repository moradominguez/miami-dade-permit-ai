"""Report sections, in order. Each function adds one section to the Doc. Numbers come from the ledger via V/F/NOTE/CI."""
from build_report import V, F, NOTE, CI

T = "P4.test.nov"       # test window, November labels
H = "P4.holdout.nov"


def s00_title_summary(D):
    D.title("Miami-Dade Building Permit AI")
    D.center(["Predicting application-to-issuance time for Miami-Dade County building permits:",
              "final report (frozen model, single test run, explanations)"], size=13)
    D.center(["Andres Castellanos & Mora Dominguez", "Mentor: Dr. Samira Zad", "Instructor: Dr. Ananda Mondal",
              "Florida International University | November 2026"], size=11)
    D.h("Summary")
    D.p("Can the processing time of a Miami-Dade County building permit, from application to issuance, be predicted from "
        "what is on the application? We use the county's issued-permits data (a November 2026 download of "
        f"{F('P5.ctx.nov.rows', 0)} permits) train on applications filed July 28, 2024 – September 30, 2025, "
        f"then test on the {F('P4.test.permits.nov', 0)} permits filed October – December 2025. The method is a LightGBM median (quantile) model on log(1 + days) "
        "using the structured application fields, the contractor's track record, and short text from the comment and "
        "category-description fields, with an 80% range from conformal calibration and a separate flag for long processing "
        "(more than 30 business days). Every choice was fixed by time-ordered cross-validation and frozen before the test "
        "window was scored once.", bold_lead="Question, data and method. ")
    lo, hi = NOTE(f"{T}.all.point.mae", "CI")
    D.p(f"Permit processing time is partly predictable from the application alone. On Oct–Dec 2025 applications the model's "
        f"mean absolute error is {F(f'{T}.all.point.mae')} days (95% CI {lo:.1f}–{hi:.1f}) against {F(f'{T}.all.overall_median.mae')} "
        "days for a single overall median. It beats every baseline we built, including the strongest — a retrieval baseline taking the median time of the "
        f"20 most similar past permits, by {F(f'{T}.all.gain.point_vs_similar_emb', pct=True)} ({CI(f'{T}.all.gain.point_vs_similar_emb')}), "
        f"and by {F(f'{H}.all.gain.point_vs_similar_emb', pct=True)} ({CI(f'{H}.all.gain.point_vs_similar_emb')}) on Jan–Mar 2026 "
        "applications that no one had scored before. But that similar-permit lookup alone already achieves about "
        f"{F(f'{T}.all.share_of_gain_from_similar', 0, pct=True)} of the model's improvement over the overall median: most of the "
        "predictable signal is how long similar past permits took. Alteration permits remain the hardest: they are "
        f"{NOTE('P4.test.burden.ALTER_types_combined', 'share of permits'):.0f}% of test permits but "
        f"{F('P4.test.burden.ALTER_types_combined', 0, pct=True)} of the absolute error, and the model's edge over similar permits is "
        f"smallest there ({F(f'{T}.alter.gain.point_vs_similar_emb', pct=True)}, {CI(f'{T}.alter.gain.point_vs_similar_emb')}). "
        "Text helped most for alterations in cross-validation, but the test was not designed to re-measure that.",
        bold_lead="Main result. ")
    D.p("The data list only permits that were eventually issued, so every number is conditional on issuance, and permits "
        "that take longest are the ones most likely to be missing from recent windows (truncation). We caught this during the "
        "November review and changed the evaluation to handle it (Section 5). The test window had been scored before this "
        "report (disclosed in the test-set history table, Section 5), and the 80% ranges cover only "
        f"{F('P4.test.nov.coverage.Permits_the_July_file_missed', 0, pct=True)} of the slowest permits.",
        bold_lead="Main limitation. ")


def s01_problem(D):
    D.h("1. From the Original Proposal to the Final Question")
    D.p("We originally proposed an AI Building Permit Prediction & Explanation System that would predict whether a "
        "Miami-Dade building permit would be approved or rejected and explain the prediction. The original source was the "
        f"ArcGIS BuildingPermit file: {F('P5.ctx.arcgis.rows', 0)} records and {F('P5.ctx.arcgis.cols', 0)} columns spanning 1982–2026. "
        "Its status values describe administrative permit states, not a verified approval or rejection decision, so an "
        "approved/rejected target could not be defended. We did not want to manufacture a label whose meaning could not be "
        "validated, and changed the project.")
    D.p("The final question is: can machine-learning models predict the application-to-issuance processing time of "
        "Miami-Dade County building permits using information available on the permit application? The primary target is "
        "the number of calendar days from application to issuance (same day = 0). A secondary target is a long-processing "
        "flag: whether application-to-issuance exceeds 30 business days (NumPy business-day count with U.S. federal holidays). "
        "The flag is a duration threshold chosen for this study. It is not the statutory permit-review clock under Florida "
        "Statute 553.792, which runs on different start and stop events that the data do not record.")
    D.p("The product idea behind the question is a tool that, at filing time, tells an applicant how long a permit like "
        "theirs typically takes, how wide the plausible range is, the chance of a long wait, and which application details "
        "drive that estimate.")


def s02_data(D):
    D.h("2. Data and Cohort")
    D.p("Two datasets appear in this project's history, and they are separate datasets, not stages of one pipeline:")
    D.bullets([("ArcGIS BuildingPermit file (abandoned). ", f"{F('P5.ctx.arcgis.rows', 0)} records, all statuses, 1982–2026; "
                "used only for the original proposal (Section 1)."),
               ("County issued-permits data (used). ", "a rolling two-year window of permits issued. The October analysis used a "
                f"July 2026 snapshot ({F('P5.ctx.july.rows', 0)} rows, {F('P5.ctx.july.cols', 0)} columns). This report uses the "
                f"November 2026 download ({F('P5.ctx.nov.rows', 0)} permits issued January 1, 2020 – November 5, 2026), which "
                "contains every July record plus four more months of issuances.")])
    D.p("The July snapshot itself is no longer available, so we rebuilt it from the November download by keeping every "
        f"permit issued July 28, 2024 – July 27, 2026 ({F('P1.cut.rows', 0)} rows; the three extra rows fall outside the cohort). "
        "The rebuild reproduces the October cohort, folds and counts exactly. The county revised some records after July (for "
        "example, application codes 31–40 were renamed), so the October random forest's cross-validated MAE moves from "
        f"{F('P5.ctx.oct.rf_cv', 3)} to {F('P1.repro.RF depth 25', 3)} days on the rebuilt file; every comparison in this report "
        "uses the rebuilt file.")
    D.table(["Set", "Applications filed", "Permits (July labels)", "Permits (November labels)", "Use"],
            [["Modeling cohort", "Jul 28, 2024 – Dec 31, 2025", F("P5.ctx.cohort", 0), F("P5.ctx.cohort.nov", 0), "Training + test"],
             ["Training window", "Jul 28, 2024 – Sep 30, 2025", F("P5.ctx.train.july", 0), F("P5.ctx.train.nov", 0), "Cross-validation, final fit"],
             ["Test window", "Oct 1 – Dec 31, 2025", F("P5.ctx.test.july", 0), F("P4.test.permits.nov", 0), "Scored once (Section 7)"],
             ["Secondary holdout", "Jan 1 – Mar 31, 2026", "not in the July file", F("P4.holdout.permits", 0), "Never scored before"]],
            [1.3, 1.6, 1.2, 1.3, 1.5], caption="Cohort. 'November labels' = every permit issued by November 5, 2026.")
    D.p("Dates are normalized to midnight before subtraction (an earlier version turned same-day permits into negative "
        f"durations; the fix restored {F('P5.ctx.sameday.oct', 0)} same-day permits). Values of EstimatedValue or SquareFootage "
        "of 1 or less are treated as missing with indicator flags; implausible unit and floor counts are set to missing. "
        "Fields recorded after application (issue date, inspections, fees, certificate dates) are excluded to prevent leakage.")


def s03_features(D):
    D.h("3. Features")
    D.p("Every feature is available on the day of application. The final model uses the October structured set minus "
        "application month (Section 6), plus text:")
    D.table(["Group", "Fields", "Encoding"],
            [["Size and value", "Estimated value, square footage, units, floors, number of categories, description length, "
              "comment missing, filed under a master permit", "log(1 + x) for value, square footage and units; missing flags; median imputation"],
             ["Contractor track record", "Average log processing time and number of the contractor's earlier permits issued "
              "before this application; new-contractor flag", "Leak-free: only permits issued before the filing date; shrunk toward the overall average"],
             ["Categories", "Permit type (trade), residential/commercial, application type, proposed use, primary category, "
              "filing weekday", "One-hot, rare levels pooled (fewer than 20)"],
             ["Category codes", "All category codes on the permit (up to ten)", "Binary bag of codes"],
             ["Comment text", "DetailDescriptionComments (cleaned, upper case)", "TF-IDF (1–2 word terms) → 64 SVD components"],
             ["Category text", "The joined category descriptions", "TF-IDF (1–2 word terms) → 64 SVD components"]],
            [1.4, 3.1, 2.4], caption="Model inputs. All encoders, TF-IDF vocabularies and SVD components are fitted on training rows only.")
    D.p(f"The comment field is short: median {F('P5.ctx.text.comment_median', 0)} characters and never more than "
        f"{F('P5.ctx.text.comment_max', 0)}, so it is often cut off mid-word. After-the-fact work is almost always written "
        f"'LEGALIZE' or 'LEGALIZATION' ({F('P5.ctx.text.legalize', 1, pct=True)} of permits) rather than 'after the fact' "
        f"({F('P5.ctx.text.atf', 2, pct=True)}).")


def s04_models(D):
    D.h("4. Models and Baselines")
    D.bullets([
        ("Point prediction: LightGBM median model. ", "Gradient-boosted trees fitted with the quantile (pinball) loss at the "
         "median, on log(1 + days); the prediction is converted back to days. Settings were tuned on cross-validation "
         "(170 trees, learning rate 0.041, 223 leaves, at least 19 permits per leaf, 72% row and column sampling). A median "
         "model was chosen over the random forest, which tied it in cross-validation, because one model family then gives "
         "the median, the range and the explanations."),
        ("Reference: tuned random forest. ", "On the structured fields only (depth 21, 26% of fields per split, at least 2 "
         "permits per leaf). Reported alongside, not as the headline."),
        ("80% range. ", "LightGBM 10th and 90th percentile models with the same inputs, widened by a conformal correction "
         "(CQR) estimated on out-of-fold scores (Section 5). No coverage guarantee is claimed: time shift and truncation break "
         "the exchangeability conformal guarantees rely on."),
        ("Long-processing flag. ", "Random forest classifier (200 trees, depth 20) for more than 30 business days, on the "
         "structured fields without application month."),
    ])
    D.p("Baselines, from the simplest to the strongest:")
    D.bullets([
        ("Overall median ", "of the training window."),
        ("Group median ", "by permit type × application type."),
        ("Similar permits (main baseline). ", "The median processing time of the 20 permits most similar to the application "
         "among those already issued before its filing week, filed in the previous two years, with the same permit type and "
         "application type. Similarity combines a sentence embedding of the comment and category text (all-MiniLM-L6-v2, "
         "computed once) with the size and value fields. This is what an experienced permit expediter does by hand."),
        ("Similar permits, TF-IDF version ", "(same rule, TF-IDF text space); reported in footnotes because Part 2 used it."),
    ])
    D.p("The similar-permit search was made deterministic before the test (Appendix B). This changed the two baselines' "
        f"cross-validated MAE by {F('P4.knn_det.november.emb.all', 3)} vs 24.559 and {F('P4.knn_det.november.tfidf.all', 3)} vs 24.784 "
        "days, well inside the 0.053-day keep margin.")


def s05_validation(D):
    D.h("5. Validation Design, Truncation, and the Single Test Run")
    D.h2("5.1 Time-ordered cross-validation")
    D.p("Five expanding time-ordered folds inside the training window: each fold trains on earlier applications and "
        "validates on the next ten weeks. Every modeling decision used only these folds.")
    rows = []
    for k, (tr, va) in enumerate([("Jul 28 – Oct 9, 2024", "Oct 10 – Dec 20, 2024"), ("through Dec 20, 2024", "Dec 21, 2024 – Mar 3, 2025"),
                                  ("through Mar 3, 2025", "Mar 4 – May 12, 2025"), ("through May 12, 2025", "May 13 – Jul 21, 2025"),
                                  ("through Jul 21, 2025", "Jul 22 – Sep 30, 2025")], 1):
        rows.append([str(k), tr, F(f"P5.ctx.fold{k}.train.nov", 0), va, F(f"P5.ctx.fold{k}.valid.nov", 0)])
    D.table(["Fold", "Training applications", "Training permits", "Validation applications", "Validation permits"], rows,
            [0.5, 1.7, 1.1, 2.1, 1.1], caption="Folds (November labels).")
    D.p("A change was kept only if, averaged over three seeds, it lowered November-label MAE in at least four of five folds, "
        "lowered the mean by more than twice the seed-to-seed standard deviation, and did not lose more than that margin "
        "under the snapshot-matched check below. The rule was fixed before any feature result was seen.")

    D.h2("5.2 Truncation: what it is, how we found it, how we handled it")
    D.p("The county file lists a permit only once it is issued. A permit filed in December 2025 that is still under review "
        "is simply absent. The slowest permits from the most recent windows are therefore missing, and the later the window, "
        "the more of them are missing. A model scored on such a window looks better than it is, and models trained on it "
        "learn that permits are faster than they are.")
    D.p("The November review noticed that cross-validated error fell steadily from fold 1 to fold 5 and that the test window "
        "scored better than every fold. Rebuilding the folds under equal follow-up showed why. With the July file's labels, "
        f"the October random forest's fold MAEs fall from 27.9 to 18.4 days. When each fold is cut so that it has the test "
        "window's own follow-up (permits issued within 208 days of the window's end), they become 18.2, 16.6, 15.7, 15.8 and 16.0: "
        "folds 2–5 are flat, and most of the apparent improvement was truncation. Fold 1 stays slower for a real reason: at an "
        f"equal 208-day horizon, {F('P1.slow120.2024-12', 1, pct=True)} of December 2024 applications took over 120 days, against "
        f"{F('P1.slow120.2025-01', 1, pct=True)} in January 2025.")
    D.figure("fig01_fold_mae_by_regime.png", "Cross-validated MAE by fold under the four follow-up rules (October random forest).", 6.2)
    D.p("How it is handled in this report:")
    D.bullets([
        ("Primary estimate: November labels. ", "Every issued permit, with labels from the November download, for both "
         "training and evaluation. It is the closest an issued-only file gets to the error an applicant faces, and it keeps "
         "the slow permits that are the reason to predict at all. Test permits have at least 309 days of follow-up, training "
         "permits at least 401."),
        ("Comparability check: snapshot-matched labels. ", "Each fold cut to the test window's follow-up. For the test "
         "comparison, the cross-validation comparator uses the same 309-day rule."),
        ("Diagnostic only: issued within 208 days. ", "Drops slow permits that are fully observed, so it measures an easier "
         f"population (the October forest: {F('P1.cv_mae.complete208.RF depth 25', 1)} vs {F('P1.cv_mae.november.RF depth 25', 1)} days)."),
        ("Continuity: July labels. ", "The October test set (15,840 permits), scored with the same November-trained model."),
    ])

    D.h2("5.3 Test-set history and the single test run")
    D.p("The Oct–Dec 2025 test window was not untouched when this work began. It was scored in the October notebook, its "
        "error analysis motivated the text experiment, and the November 8 audit rescored the October forest on it. We kept it "
        "as the test window and disclose every look below. All model choices were then frozen in writing "
        "(results/04_frozen_setup.json, including the rule for choosing the explanation examples) before it was scored once more. "
        "Applications filed January – March 2026 were never scored by anyone and form a secondary holdout, scored in the same "
        f"run with the same frozen models (minimum follow-up {F('P4.holdout.followup_days', 0)} days).")
    D.table(["When", "Model", "Labels", "Test MAE (days)", "Note"],
            [["Oct 2026 notebook", "Random forest, depth 25", "July snapshot (original file)", F("HIST.test.oct.rf", 3), "Group median " + F("HIST.test.oct.group", 3)],
             ["Nov 8, 2026 audit", "Same forest", "Rebuilt July cut", F("HIST.test.audit.rf.july", 3), ""],
             ["Nov 8, 2026 audit", "Same forest", "November labels", F("HIST.test.audit.rf.nov", 3), "Group median " + F("HIST.test.audit.group.nov", 3) + "; range coverage " + F("HIST.test.audit.cov.nov", 1, pct=True)],
             ["Nov 8, 2026 audit", "Same forest", "Issued within 208 days", F("HIST.test.audit.rf.208", 3), "Diagnostic"],
             ["Nov 18, 2026, execution 1", "Frozen LightGBM median model", "All rules", "(identical to execution 2)",
              "Computed and saved every result, then stopped at the first figure because the figures folder was missing; nothing was viewed"],
             [("Nov 18, 2026, execution 2"), "Frozen LightGBM median model", "November labels", (F("P4.test.nov.all.point.mae", 3),),
              f"Same notebook rerun; saved models byte-identical; largest result difference {V('P4.rerun.max_abs_diff'):.0e} days (random-forest averaging)"],
             ["", "", "July labels", F("P4.test.july.all.point.mae", 3), "Same frozen model"],
             ["", "", "Issued within 208 days", F("P4.test.208.all.point.mae", 3), "Diagnostic"]],
            [1.3, 1.5, 1.4, 1.0, 1.8], caption="Test-set history: every time Oct–Dec 2025 was scored.", size=8)


def s06_development(D):
    D.h("6. Development Results (Cross-Validation Only)")
    D.p("All results in this section are cross-validated MAE in days on the training window (November labels; snapshot-"
        "matched in brackets), mean of five folds, three seeds for LightGBM. None of them used the test window.")
    D.table(["Model", "CV MAE", "Gain over similar permits (embedding)"],
            [["Overall median", F("P1.cv_mae.november.Overall median", 3), ""],
             ["Group median (permit type × application type)", f"{F('P1.cv_mae.november.Group median', 3)} [{F('P1.cv_mae.asof.Group median', 3)}]", ""],
             ["Similar permits, TF-IDF (footnote baseline)", f"{F('P4.knn_det.november.tfidf.all', 3)} [{F('P4.knn_det.asof.tfidf.all', 3)}]", ""],
             ["Similar permits, embedding (main baseline)", f"{F('P4.knn_det.november.emb.all', 3)} [{F('P4.knn_det.asof.emb.all', 3)}]", "0"],
             ["October random forest (October features)", F("P1.cv_mae.november.RF depth 25", 3), ""],
             ["Tuned random forest (structured)", f"{F('P2.final_features.november.RF (tuned)', 3)} [{F('P2.final_features.asof.RF (tuned)', 3)}]", ""],
             ["LightGBM median, structured only", f"{F('P3.LightGBM.none.Structured_only', 3)} [{F('P2.final_features.asof.LightGBM q0.5 (tuned)', 3)}]", ""],
             [("LightGBM median + comment and category text (frozen)",), (f"{F('P3.LightGBM.TF-IDF.Structured_+_both_texts', 3)} [{NOTE('P3.LightGBM.TF-IDF.Structured_+_both_texts', 'snapshot-matched'):.3f}]",),
              (f"{100 * (V('P4.knn_det.november.emb.all') - V('P3.LightGBM.TF-IDF.Structured_+_both_texts')) / V('P4.knn_det.november.emb.all'):.1f}% (arithmetic)",)]],
            [3.2, 1.7, 2.0], caption="Cross-validated MAE (days), November labels [snapshot-matched].")
    D.p("Two things stand out. The similar-permit baseline is far stronger than the group median, and every model's edge "
        f"over it is small. Before text, LightGBM's edge was {F('P2c.gain.november.all', 2, pct=True)} (95% CI 2.59–3.93, better in 4 of 5 "
        "folds; computed against the TF-IDF version), and in fold 1, the window with the longest follow-up, the two tied.")

    D.h2("6.1 Designed tests with a pre-set keep rule")
    D.p("Each idea below was tested as a designed experiment against the keep rule of Section 5.1, written down before the "
        "result was seen. Most failed it. These are results, not failures: they show which plausible ideas carry no signal "
        "that survives time-ordered validation, and they kept the final model simple.")
    D.table(["Test", "Change in CV MAE (days)", "Folds better", "Decision"],
            [["Tuned LightGBM median vs tuned random forest", f"{V('P2.family.november.LightGBM q0.5 (tuned)') - V('P2.family.november.RF (tuned)'):+.3f}", "", "Tie (within noise); LightGBM kept for one-model ranges and explanations"],
             ["Drop application month", F("P2.feat.F1_vs_F0", 3, sign=True), f"{NOTE('P2.feat.F1_vs_F0', 'folds better'):.0f}/5", "Dropped: no value, and a month learned from one year is a period effect"],
             ["Add workload: permits filed in prior 7/30 days", F("P2.feat.F2_vs_F1", 3, sign=True), "0/5", "Rejected"],
             ["Add workload: permits issued in prior 7/30 days", F("P2.feat.F3_vs_F1", 3, sign=True), "1/5", "Rejected"],
             ["Add similar-permit features to the model", F("P2.feat.F4_vs_F1", 3, sign=True), "1/5", "Rejected (no consistent gain)"],
             ["Add comment + category text (TF-IDF → SVD)", f"{V('P3.LightGBM.TF-IDF.Structured_+_both_texts') - V('P3.LightGBM.none.Structured_only'):+.3f}", "5/5", "Kept"],
             ["Sentence embeddings instead of TF-IDF inside the model", F("P3b.emb_vs_tfidf.LightGBM.Structured_+_both_texts", 3, sign=True), "1/5 by > margin", "Rejected (needed ≥ 4/5)"],
             ["Add regex keyword flags on top of text", f"{V('P3.LightGBM.TF-IDF_+_flags.Structured_+_both_texts_+_broadened_flags') - V('P3.LightGBM.TF-IDF.Structured_+_both_texts'):+.3f}", "4/5", "Rejected (within noise)"],
             ["Application month in the risk classifier (ROC AUC)", f"{V('P2b.clf_auc.October features') - V('P2b.clf_auc.minus application_month'):+.4f}", "", "Dropped"]],
            [2.6, 1.2, 0.9, 2.2], caption=f"Designed tests. Margin: {F('P5.ctx.margin.p2', 3)} days (Part 2) and {F('P5.ctx.margin.p3', 3)} days (Part 3), twice the seed-to-seed standard deviation.", size=8)

    D.h2("6.2 What the text adds")
    D.p("We compared structured-only, text-only and structured + text with the same folds and seeds. Text helps once it is "
        f"inside the tree model, modestly and consistently: {V('P3.LightGBM.TF-IDF.Structured_+_both_texts') - V('P3.LightGBM.none.Structured_only'):+.2f} days "
        f"overall and {NOTE('P3.LightGBM.TF-IDF.Structured_+_both_texts', 'ALTER') - NOTE('P3.LightGBM.none.Structured_only', 'ALTER'):+.2f} days for "
        "alteration permits, the largest gain of any group. Almost all of it shows on November labels and little under the "
        "snapshot-matched check, so text mainly helps with the slow tail that fuller labels reveal (for example, legalizations). "
        f"Text alone never beats the baselines: the comments alone are {abs(NOTE('P3.LightGBM.TF-IDF.Text_only:_comments', 'vs similar-permit')):.0f}% "
        "worse than the TF-IDF similar-permit baseline.")
    D.p(f"A correction to the October write-up: its Ridge regression result ({F('P5.ctx.oct.ridge_text', 3)} days) included TF-IDF "
        "text, because the linear preprocessing added PermitText, while the forests did not. On structured inputs only, the same "
        f"Ridge scored {F('P5.ctx.oct.ridge_struct', 3)}. The two are not comparable, and the October comparison of Ridge with the "
        "random forest should be read with that in mind.")
    D.figure("fig03_terms_slower_faster.png", "Comment terms associated with slower and faster processing, structured fields held "
             "fixed (associations in 2024–25 records, not causes).", 5.0)
    D.p(f"Keyword flags were checked against {F('P5.ctx.regex.n', 0)} comments labelled by Claude, an AI assistant, not by a "
        f"person. The specified 'after the fact' pattern finds only {F('P3.regex.AFTER_THE_FACT.specified', 2)} of the labelled cases "
        f"(recall); broadened to include LEGALIZE and ATF it finds {F('P3.regex.AFTER_THE_FACT.broadened', 2)}. The word "
        "'revision' does not occur. The flags add nothing once the text is in the model; they remain useful as readable labels.")

    D.h2("6.3 Ranges and the risk flag in cross-validation")
    D.p("Ranges were calibrated by conformalized quantile regression: the 10th and 90th percentile models are widened by the "
        "80th percentile of out-of-fold conformity scores, pooled over folds 2–5. With the text features the correction is "
        f"{F('P4.cqr.correction_final', 4)} on log(1 + days) (it was 0.0433 without text). Checked forward (correction from folds 2–4, "
        f"applied to fold 5): {F('P4.cqr.fold5_forward', 1, pct=True)} coverage, every one of the 12 largest application types between "
        f"78.2% and 83.8%; the October method's coverage spread across the same types was "
        f"{NOTE('P2.cov5.October method', 'spread'):.1f} points. For the long-processing flag the random-forest classifier "
        f"ranked better than a flag read off the quantile models (ROC AUC {F('P2.risk.RF classifier', 3)} vs "
        f"{F('P2.risk.Quantile model', 3)}, higher in all five folds) and was kept.")


MT = [("point", "LightGBM median + text (frozen model)"), ("rf_ref", "Tuned random forest (reference)"),
      ("similar_emb", "Similar permits, embedding (main baseline)"), ("similar_tfidf", "Similar permits, TF-IDF"),
      ("group_median", "Group median"), ("overall_median", "Overall median")]


def acc_rows(prefix, scope="all"):
    rows = []
    for key, name in MT:
        i = f"{prefix}.{scope}.{key}.mae"
        lo, hi = NOTE(i, "CI")
        cells = [name, F(i, 2), f"{lo:.2f}–{hi:.2f}", f"{NOTE(i, 'median AE'):.2f}", f"{NOTE(i, 'R2'):.3f}", f"{NOTE(i, 'bias'):+.1f}"]
        rows.append([(c,) for c in cells] if key == "point" else cells)
    return rows


def gain(prefix, scope, against):
    i = f"{prefix}.{scope}.gain.point_vs_{against}"
    lo, hi = NOTE(i, "CI")
    return f"{F(i, 1)}% ({lo:.1f} to {hi:.1f})"


def s07_results(D):
    D.h("7. Test Results: Point Prediction")
    D.p(f"Lead result. On the {F('P4.test.permits.nov', 0)} permits filed October – December 2025, with November labels, the frozen "
        f"model's MAE is {F(f'{T}.all.point.mae', 2)} days ({CI(f'{T}.all.point.mae', 2)}). It is "
        f"{F(f'{T}.all.gain.point_vs_similar_emb', 1, pct=True)} better than the strongest baseline we built, a retrieval model over the median time of the "
        f"20 most similar past permits ({CI(f'{T}.all.gain.point_vs_similar_emb')}, resampling whole application weeks), a "
        f"difference of {abs(NOTE(f'{T}.all.similar_emb.mae', 'median AE') * 0 + V(f'{T}.all.similar_emb.mae') - V(f'{T}.all.point.mae')):.2f} days per permit.")
    D.table(["Model", "MAE", "95% CI", "Median AE", "R²", "Mean bias"], acc_rows(T),
            [2.6, 0.7, 1.0, 0.8, 0.6, 0.8], caption="Test window, all permits, November labels (days; bias = prediction − actual).")
    D.table(["Against", "Test, all permits", "Test, ALTER", "Test, other permits", "Jan–Mar 2026 holdout"],
            [[n, gain(T, "all", k), gain(T, "alter", k), gain(T, "nonalter", k), gain(H, "all", k)]
             for k, n in [("similar_emb", "Similar permits, embedding"), ("similar_tfidf", "Similar permits, TF-IDF"),
                          ("group_median", "Group median"), ("overall_median", "Overall median"), ("rf_ref", "Tuned random forest")]],
            [1.7, 1.3, 1.3, 1.3, 1.3], caption="Percent MAE gain of the frozen model over each comparator (95% week-block CI).")
    D.p(f"The similar-permit lookup does most of the work. Going from the overall median ({F(f'{T}.all.overall_median.mae', 1)} days) "
        f"to the frozen model ({F(f'{T}.all.point.mae', 1)}), the lookup alone ({F(f'{T}.all.similar_emb.mae', 1)}) already achieves "
        f"{F(f'{T}.all.share_of_gain_from_similar', 0, pct=True)} of the improvement ({F(f'{H}.all.share_of_gain_from_similar', 0, pct=True)} on the holdout). "
        "The model adds a small, consistent improvement on top: every interval in the gains table lies above zero except one, "
        f"against the tuned random forest on non-alteration permits ({gain(T, 'nonalter', 'rf_ref')}).")
    D.p(f"Alteration permits are where the edge is smallest: {gain(T, 'alter', 'similar_emb')} against similar permits, compared with "
        f"{gain(T, 'nonalter', 'similar_emb')} for other permits. Their MAE is {F(f'{T}.alter.point.mae', 1)} days against "
        f"{F(f'{T}.nonalter.point.mae', 1)} for other permits.")
    D.p("Other label rules and windows (same frozen model):", bold_lead="")
    D.bullets([
        ("July labels (continuity with October): ", f"{F('P4.test.july.all.point.mae', 2)} days on the October test set of "
         f"{F('P5.ctx.test.july', 0)} permits; the October random forest scored {F('HIST.test.oct.rf', 3)} on the original July file. "
         f"Gain over similar permits {gain('P4.test.july', 'all', 'similar_emb')}."),
        ("Issued within 208 days (diagnostic, easier population): ", f"{F('P4.test.208.all.point.mae', 2)} days."),
        ("Jan–Mar 2026 holdout (never scored before): ", f"{F(f'{H}.all.point.mae', 2)} days ({CI(f'{H}.all.point.mae', 2)}) on "
         f"{F('P4.holdout.permits', 0)} permits; similar permits {F(f'{H}.all.similar_emb.mae', 2)}. Its labels have at least "
         f"{F('P4.holdout.followup_days', 0)} days of follow-up, so it is more truncated than the test window and its MAE is lower for that reason."),
        ("Cross-validation comparators: ", f"the frozen recipe under a 309-day snapshot rule scores {F('P4.cvcomp309.point', 2)} "
         f"(similar permits {F('P4.cvcomp309.similar_emb', 2)}); the test window, at {F(f'{T}.all.point.mae', 2)}, is about two days "
         f"harder than cross-validation under equal follow-up. Under a 219-day rule, {F('P4.cvcomp219.point', 2)} against the holdout's "
         f"{F(f'{H}.all.point.mae', 2)}."),
    ])
    D.p("All models underpredict on average (negative bias), the baselines more than the model: the slowest permits are rare, "
        "long and hard to anticipate from the application. The October write-up's statement that the forest was "
        "'substantially better' within ±30 days is withdrawn: on this test the share within 30 days is "
        f"{NOTE(f'{T}.all.point.mae', 'within 30 d'):.1f}% for the model against {NOTE(f'{T}.all.similar_emb.mae', 'within 30 d'):.1f}% for "
        "similar permits, a small difference.")


def s08_ranges(D):
    D.h("8. Test Results: 80% Ranges")
    c = lambda g: F(f"P4.test.nov.coverage.{g}", 1, pct=True)
    w = lambda g: NOTE(f"P4.test.nov.coverage.{g}", "median width")
    D.p(f"The 80% ranges contain the actual processing time for {c('All')} of test permits (median width {w('All'):.1f} days), "
        f"{F('P4.holdout.nov.coverage.All', 1, pct=True)} on the holdout, and {F('P4.test.july.coverage.All', 1, pct=True)} on the "
        f"October test set (October method: {F('P5.ctx.oct.cov', 1, pct=True)}, median width {F('P5.ctx.oct.width', 1)} days). The wider "
        "ranges are the price of calibrating on fuller labels.")
    groups = ["ALTER_-_INTERIOR", "ALTER_-_EXTERIOR", "NEW", "EXPEDIT_CHANGE_OUT", "RE-ROOF/REPAIR", "ADDITION_-_DETACHED", "REPAIR",
              "FENCE_NOMASONRY", "ADDITION_-_ATTACHED", "RESIDENTIAL_HARDENIN", "ENT_REPLACEMENT", "DEMOLISH",
              "ALTER_types_(all)", "Non-ALTER_types", "Permits_the_July_file_missed"]
    D.table(["Group", "Permits", "Coverage", "Median width (days)"],
            [[g.replace("_", " ").replace("(all)", "combined"), f"{NOTE(f'P4.test.nov.coverage.{g}', 'n'):,.0f}", c(g), f"{w(g):.1f}"] for g in groups],
            [2.6, 1.0, 1.0, 1.4], caption="80% range coverage, test window, November labels.", size=8)
    D.p(f"By type, coverage runs from {c('NEW')} (NEW) to {c('EXPEDIT_CHANGE_OUT')} (EXPEDIT CHANGE OUT). Alteration permits are "
        f"under-covered ({c('ALTER_types_(all)')}), with the widest ranges. The ranges miss the slow tail: of the "
        f"{NOTE('P4.test.nov.coverage.Permits_the_July_file_missed', 'n'):,.0f} test permits issued after July 27, 2026 (the ones the "
        f"July file missed), only {c('Permits_the_July_file_missed')} fall inside their range. A user should read the range as "
        "'typical outcomes for permits like this', not as a bound.")


def s09_risk(D):
    D.h("9. Test Results: Long-Processing Flag")
    r = lambda w, s, m, k: F(f"P4.{w}.{s}.risk.{m}.{k}", 3)
    D.table(["Window, labels, scope", "Model", "ROC AUC", "PR AUC", "Brier"],
            [["Test, November, all", "Random forest classifier", r("test.nov", "all", "RF_classifier", "ROC_AUC"), r("test.nov", "all", "RF_classifier", "PR_AUC"), r("test.nov", "all", "RF_classifier", "Brier")],
             ["", "Group rate baseline", r("test.nov", "all", "group_rate_baseline", "ROC_AUC"), r("test.nov", "all", "group_rate_baseline", "PR_AUC"), r("test.nov", "all", "group_rate_baseline", "Brier")],
             ["Test, November, ALTER", "Random forest classifier", r("test.nov", "alter", "RF_classifier", "ROC_AUC"), r("test.nov", "alter", "RF_classifier", "PR_AUC"), r("test.nov", "alter", "RF_classifier", "Brier")],
             ["Test, July labels, all", "Random forest classifier", r("test.july", "all", "RF_classifier", "ROC_AUC"), r("test.july", "all", "RF_classifier", "PR_AUC"), r("test.july", "all", "RF_classifier", "Brier")],
             ["October report (July file)", "Random forest classifier", F("P5.ctx.oct.clf.roc", 3), F("P5.ctx.oct.clf.pr", 3), F("P5.ctx.oct.clf.brier", 3)],
             ["Holdout, November, all", "Random forest classifier", r("holdout.nov", "all", "RF_classifier", "ROC_AUC"), r("holdout.nov", "all", "RF_classifier", "PR_AUC"), r("holdout.nov", "all", "RF_classifier", "Brier")]],
            [1.9, 1.7, 0.9, 0.9, 0.9], caption="Long-processing flag (more than 30 business days).")
    D.p(f"The flag ranks permits well (ROC AUC {r('test.nov', 'all', 'RF_classifier', 'ROC_AUC')} against "
        f"{r('test.nov', 'all', 'group_rate_baseline', 'ROC_AUC')} for the historical rate of the permit's group) and is well calibrated "
        f"on average: {NOTE('P4.test.nov.all.risk.RF_classifier.ROC_AUC', 'mean predicted'):.1f}% predicted against "
        f"{NOTE('P4.test.nov.all.risk.RF_classifier.ROC_AUC', 'observed'):.1f}% observed. It is weaker for alteration permits. Removing "
        "application month left the July-label result essentially where the October report had it. The flag is a duration "
        "threshold, not a finding about statutory compliance.")


def s10_burden(D):
    D.h("10. Where the Error Is: Alteration Permits")
    types = ["ALTER_-_INTERIOR", "ALTER_-_EXTERIOR", "NEW", "FENCE_NOMASONRY", "ADDITION_-_DETACHED", "EXPEDIT_CHANGE_OUT",
             "ADDITION_-_ATTACHED", "REPAIR", "RE-ROOF/REPAIR", "Other_types_(each_<_1%)"]
    rows = [[t.replace("_", " "), f"{NOTE(f'P4.test.burden.{t}', 'n'):,.0f}", f"{NOTE(f'P4.test.burden.{t}', 'share of permits'):.1f}%",
             F(f"P4.test.burden.{t}", 1, pct=True), f"{NOTE(f'P4.test.burden.{t}', 'MAE'):.1f}"] for t in types]
    t = "ALTER_types_combined"
    rows.append([("ALTER types combined",), (f"{NOTE(f'P4.test.burden.{t}', 'n'):,.0f}",), (f"{NOTE(f'P4.test.burden.{t}', 'share of permits'):.1f}%",),
                 (F(f"P4.test.burden.{t}", 1, pct=True),), (f"{NOTE(f'P4.test.burden.{t}', 'MAE'):.1f}",)])
    D.table(["Application type", "Permits", "Share of permits", "Share of absolute error", "MAE (days)"], rows,
            [2.4, 0.9, 1.1, 1.4, 0.9], caption="Error burden, test window, November labels (largest types; the rest are listed in results/04_error_burden.csv).", size=8)
    D.p(f"Alteration permits are the error burden: {NOTE('P4.test.burden.ALTER_types_combined', 'share of permits'):.0f}% of permits "
        f"and {F('P4.test.burden.ALTER_types_combined', 0, pct=True)} of the absolute error, about the same as the "
        f"{F('P5.ctx.oct.burden.alter', 0, pct=True)} the October report found for the two largest ALTER types. Permits with the "
        "same broad alteration label describe very different scopes of work, which a 34-character comment captures only partly.")
    D.figure("fig04_coverage_and_error_burden.png", "Left: 80% range coverage by application type (dashed line = 80% target). "
             "Right: share of test permits vs share of absolute error.", 6.5)


def s11_shap(D):
    D.h("11. Explanations")
    D.p("We explain the frozen median model with SHAP (TreeExplainer), on the log(1 + days) scale, for all test permits; and the "
        "risk classifier for a random sample of 1,000 test permits. One-hot columns are summed back into their field, the "
        "category codes into one field, and the 64 text components of each text field into 'comment text' and 'category text'. "
        "SHAP describes what the model uses, not what causes delay, and it splits credit between inputs that carry the same "
        "information (category text and category codes overlap).")
    sh = lambda f, k="all": F(f"P4.test.shap.lgbm.{f}", 1, pct=True) if k == "all" else f"{NOTE(f'P4.test.shap.lgbm.{f}', k):.1f}%"
    D.p(f"For processing time, category text carries the most weight ({sh('category_text')} of total |SHAP|; "
        f"{sh('category_text', 'ALTER')} for alteration permits and {sh('category_text', 'non-ALTER')} for others), followed by "
        f"whether the permit is filed under a master permit ({sh('has_master_permit')}) and the contractor's past processing time "
        f"({sh('contractor_mean_log_days')}). Comment text adds {sh('comment_text')}, again more for alterations "
        f"({sh('comment_text', 'ALTER')}). For the long-processing flag the leading fields are the master-permit flag "
        f"({F('P4.test.shap.clf.has_master_permit', 1, pct=True)}), the category codes ({F('P4.test.shap.clf.Category_codes', 1, pct=True)}) "
        f"and the permit type ({F('P4.test.shap.clf.PermitType', 1, pct=True)}).")
    D.figure("fig04_shap_global.png", "Share of total |SHAP| by application field. Left: processing time, alteration vs other "
             "permits. Right: long-processing flag.", 6.5)
    e = lambda t, k, nd=0: F(f"P4.test.example.{t}.{k}", nd)
    D.p("Three example permits were drawn by a rule fixed before the test run: one permit at random (seed 42) from each of "
        "ALTER - INTERIOR, RE-ROOF/REPAIR and NEW, among test permits with a comment. Being random, they show typical permits, not "
        "showcase ones:")
    D.bullets([
        ("ALTER - INTERIOR (a mechanical ventilation permit): ", f"issued in {e('alter_interior', 'actual')} days; predicted "
         f"{e('alter_interior', 'predicted')} days, range {e('alter_interior', 'range_low')}–{e('alter_interior', 'range_high')}; "
         f"P(long) {e('alter_interior', 'p_long', 2)}. The mechanical-ventilation category text, the master permit and a contractor "
         "whose permits usually clear in about two days all point to a fast permit."),
        ("RE-ROOF/REPAIR (a commercial re-roof): ", f"issued in {e('reroof', 'actual')} days; predicted {e('reroof', 'predicted')}, range "
         f"{e('reroof', 'range_low')}–{e('reroof', 'range_high')}; P(long) {e('reroof', 'p_long', 2)}. A contractor whose permits "
         "typically take about ten days, no master permit and commercial use push the estimate up."),
        ("NEW (an A/C and ventilation permit): ", f"issued in {e('new', 'actual')} day; predicted {e('new', 'predicted')}, range "
         f"{e('new', 'range_low')}–{e('new', 'range_high')}; P(long) {e('new', 'p_long', 2)}. Same pattern as the first example."),
    ])
    D.figure("fig04_shap_examples.png", "The three example permits: each field's contribution to log(1 + days), labelled with "
             "the permit's actual value (dark: slower; light: faster).", 5.6)


def s12_limitations(D):
    D.h("12. Limitations")
    D.bullets([
        ("Issued permits only. ", "Withdrawn, denied and still-pending applications are not in the county file, so every result "
         "is conditional on the permit being issued. The model says nothing about the chance of issuance."),
        ("Not the statutory clock. ", "The target runs from application to issuance in calendar days, and the flag uses 30 business "
         "days. Neither measures the review periods under Fla. Stat. 553.792, which pause and restart on events the data do not record."),
        ("Associations, not causes. ", "Feature effects, term charts and SHAP values describe patterns in 2024–25 records. They do "
         "not show that changing a field would change processing time."),
        ("Ranges miss the slowest permits. ", f"Overall coverage is close to 80%, but only {F('P4.test.nov.coverage.Permits_the_July_file_missed', 0, pct=True)} "
         "of the slowest test permits fall inside their range, and alteration permits are under-covered. No coverage guarantee is claimed."),
        ("Labels are still incomplete. ", "Even November labels miss permits from the test window that were still pending on "
         "November 5, 2026; the holdout, with shorter follow-up, misses more. Both results are somewhat optimistic for that reason."),
        ("The test window was seen before. ", "It was scored in October, its error analysis motivated the text experiment, and the "
         "November audit rescored it (Table 4). It is therefore not a pristine test; the never-scored Jan–Mar 2026 holdout, which agrees "
         "with it, is the cleaner check."),
        ("Regex labels made by an AI. ", f"The {F('P5.ctx.regex.n', 0)} comments used to check the keyword flags were labelled by Claude, "
         "not by a person, and the sample was stratified, so the recall figures describe that sample."),
        ("Short comments. ", f"Across the full export, 99% of comment values are 19 characters or fewer and the longest is {F('P5.ctx.text.comment_max', 0)}; the field is truncated at source, so the ceiling on text features is set by the export rather than by the method."),
        ("Quantile crossing. ", f"Separately fitted quantile models can cross; {F('P4.cqr.crossing', 1, pct=True)} of permits had some crossing "
         "among the three final quantiles (sorted per permit before use).")])


def s13_conclusion(D):
    D.h("13. Discussion, Conclusion and Future Work")
    D.h2("13.1 An exploratory observation (not a pre-planned test)")
    D.p("After the single test run, while checking the gains table, we noticed that the frozen model's edge over the tuned random "
        f"forest comes from alteration permits ({gain(T, 'alter', 'rf_ref')}); for other permits the two tie "
        f"({gain(T, 'nonalter', 'rf_ref')}). This comparison was not planned as a test of anything, and we did not act on it. One "
        "reading is that the text features, which only the frozen model uses, help with alterations. But the two models also differ "
        "in algorithm, the subgroup split was chosen after seeing the results, and the test does not compare the model with and "
        "without text. It therefore does not support the claim that text helps alterations most, and the main finding does not make "
        "that claim: on the test, alterations are where the model's edge over similar permits is smallest. The text question for "
        "alterations stays a cross-validation result (Section 6.2) and a candidate for a planned test on new data.")
    D.h2("13.2 Post-freeze exploration (CV only)")
    pf = lambda i: f"{F(i, 3, sign=True)} days"
    fb = lambda i: f"{NOTE(i, 'folds better'):.0f} of 5 folds"
    D.p("After the single test run we tried three more ideas, in cross-validation only, with the same folds, seeds and keep rule. "
        "They were run after the test, are not part of the headline results, and did not touch the frozen model, the test window or "
        "the Jan–Mar 2026 holdout. Any winner would need a new, untouched test window to be confirmed.")
    D.bullets([
        ("Character-level TF-IDF of the comments ", "(2–5-character pieces within words, which can read the truncated, abbreviated "
         f"comment text). Overall it changed nothing: {pf('P5.pf.char.added.all')} added to the word features, {pf('P5.pf.char.instead.all')} "
         f"instead of them. For alteration permits it was slightly better: {pf('P5.pf.char.added.alter')} added and "
         f"{pf('P5.pf.char.instead.alter')} instead ({fb('P5.pf.char.instead.alter')}), which passes the keep rule for that subgroup "
         "by a small margin. The gain is about 0.05 days on an alteration MAE near 33 days, it is one of several comparisons run "
         "after the test, and the subgroup rule was not set in advance; we treat it as a candidate, not a finding."),
        ("A separate model for alteration permits ", f"was worse than the global model on the same permits ({pf('P5.pf.alter_model')}, "
         f"worse in all five folds): alteration permits gain from sharing what the model learns on other permits."),
        ("A richer similar-permit lookup ", "(description embedding plus estimated value, category codes and the municipality "
         f"code from the folio number, weights fixed in advance) was worse than the frozen embedding baseline ({pf('P5.pf.rich_knn.all')}; "
         f"{fb('P5.pf.rich_knn.all')} better), so the baseline in the results stays as it is."),
    ])
    D.h2("13.3 Conclusion")
    D.p("Permit processing time is partly predictable from the application alone. The frozen model beats every baseline we built, retrieval included, on "
        f"a test window scored once and on a holdout no one had scored, by {F(f'{T}.all.gain.point_vs_similar_emb', 1, pct=True)} and "
        f"{F(f'{H}.all.gain.point_vs_similar_emb', 1, pct=True)} over the strongest. Most of the predictable signal, though, is what an "
        "experienced expediter already uses: how long similar past permits took. Alteration permits carry nearly half of the error, and "
        "that is where the model's edge is smallest.")
    D.h2("13.4 Future work")
    D.p("We are not adding experiments to this report. Each direction below follows from a measured "
        "result above rather than from an untried idea.")
    D.bullets([
        ("Group-conditional calibration of the ranges. ",
         "The conformal correction is a single pooled constant, so it delivers coverage averaged over "
         "the population and promises nothing conditional on the individual permit. The coverage table "
         "shows the consequence directly, from 86.4% on expedited change-outs to 77.0% on exterior "
         "alterations and 12.2% on the slowest permits. A Mondrian (group-conditional) procedure "
         "computes a separate correction within each application type, needs no change to the fitted "
         "models, and would make coverage by group the primary calibration result."),
        ("Censoring-aware modelling. ",
         "Processing time under right-censoring is a survival problem, and the present model discards "
         "the censored observations by conditioning on issuance. An accelerated failure time model "
         "(XGBoost's survival:aft objective, or the gradient-boosted estimators in scikit-survival) "
         "would use them. The three snapshots make the censoring times recoverable: a permit absent "
         "from the July file but present in the November one was censored at a known duration."),
        ("A retraining cadence that survives truncation. ",
         "A deployed model would be retrained as permits are issued, and the naive form of that is "
         "unsafe: permits that resolve quickly resolve first, so retraining on everything issued to "
         "date learns from a sample biased toward fast permits, and the measured error falls while "
         "real accuracy degrades. A safe cadence retrains on a rolling window subject to a minimum "
         "follow-up period and monitors the slow-share-by-month series as the drift signal."),
        ("Richer application text. ",
         "The comment field is truncated at source, so the ceiling on text features is imposed by the "
         "export rather than by the method. Ingesting the submitted application documents directly "
         "would lift it; the practical caveat is that much of what is scanned is drawing rather than "
         "prose, so the yield would come from forms and correspondence."),
        ("Review-cycle events. ",
         "Error is concentrated in alteration permits, and what separates a fast alteration from a slow "
         "one appears to be resubmittals, holds and review cycles that the published export does not "
         "record. A data request for those events would do more for accuracy than any change of "
         "algorithm."),
        ("Deployment changes the problem. ",
         "Every result here rests on observational data in which the predictions influenced nothing. If "
         "the county acts on them by prioritising flagged applications, the outcome of a prioritised "
         "permit is observed only under the routing the model caused, and subsequent training data is "
         "confounded by the model's own influence. Evaluation would then require a randomised rollout "
         "or explicit adjustment for the routing policy. This is a precondition for deployment rather "
         "than a limitation of the present results.")])


def s14_model_card(D):
    D.page_break()
    D.h("Appendix A. Model Card")
    D.table(["Item", "Description"],
            [["Model", "LightGBM median (quantile 0.5) regression on log(1 + days), with 0.1/0.9 quantile models for the 80% range and a random-forest classifier for the long-processing flag. Frozen November 18, 2026 (results/04_frozen_setup.json)."],
             ["Intended use", "At filing time, give an applicant or permit expediter a typical processing time for a Miami-Dade County permit like theirs, a range of typical outcomes, the chance of more than 30 business days, and the application details behind the estimate. Decision support, not a promise."],
             ["Not intended for", "Judging statutory compliance; ranking or penalizing contractors or applicants; predicting whether a permit will be issued; permits outside Miami-Dade County or far from the 2024–25 period."],
             ["Training data", f"County issued-permits data, November 2026 download; applications July 28, 2024 – September 30, 2025 ({F('P5.ctx.train.nov', 0)} issued permits). Issued permits only."],
             ["Inputs", "Structured application fields, the contractor's earlier track record, category codes, and TF-IDF/SVD summaries of the comment and category-description text. No fields recorded after application."],
             ["Test performance", f"Oct–Dec 2025: MAE {F(f'{T}.all.point.mae', 1)} days ({CI(f'{T}.all.point.mae')}); {F(f'{T}.all.gain.point_vs_similar_emb', 1, pct=True)} better than similar permits. Jan–Mar 2026 holdout: MAE {F(f'{H}.all.point.mae', 1)} days. Ranges: {F('P4.test.nov.coverage.All', 1, pct=True)} coverage. Flag: ROC AUC {F('P4.test.nov.all.risk.RF_classifier.ROC_AUC', 3)}."],
             ["Subgroups", f"Alteration permits: MAE {F(f'{T}.alter.point.mae', 1)} days, range coverage {F('P4.test.nov.coverage.ALTER_types_(all)', 1, pct=True)}, flag ROC AUC {F('P4.test.nov.alter.risk.RF_classifier.ROC_AUC', 3)}. Other permits: MAE {F(f'{T}.nonalter.point.mae', 1)} days."],
             ["Known failure modes", f"Underpredicts slow permits (mean bias {NOTE(f'{T}.all.point.mae', 'bias'):+.1f} days); ranges contain only {F('P4.test.nov.coverage.Permits_the_July_file_missed', 0, pct=True)} of the slowest permits; weaker for alterations; the comment field is truncated at {F('P5.ctx.text.comment_max', 0)} characters."],
             ["Explanations", "SHAP on the frozen models, grouped by application field; associations, not causes."],
             ["Ethics and fairness", "No personal attributes are used. Contractor track record is a predictor, not a judgment of the contractor. Outputs should not be used to deprioritize applicants."],
             ["Maintenance", "Retrain and recalibrate as labels mature; re-score each new window once and add it to the test-set history."]],
            [1.4, 5.4], size=8)


def s15_repro(D):
    D.h("Appendix B. Reproducibility")
    D.bullets([
        ("Data. ", "miamidade_permit_data_9070608812524464777.csv (November 2026 download, 237,571,006 bytes, SHA-256 "
         "c4468b42bf9b10437ae8768b56ad1cf36a28588d6ec8c563e2e39c20bac61224). July labels = permits issued on or before "
         "July 27, 2026 (data/july_cut.csv, SHA-256 70f925130e1945ac2f57dde81dabe6f696dd16698b175fba6973481e9f402197)."),
        ("Seeds. ", "42 for every model, split and bootstrap; seeds 7 and 2024 added for the three-seed noise estimates."),
        ("Environment. ", "Python 3.13.18 on Linux x86_64; numpy 2.1.3, pandas 2.2.3, scikit-learn 1.6.1, scipy 1.18.1, "
         "lightgbm 4.6.0, xgboost 3.4.1 (imported by the October notebook only), optuna 5.1.0, shap 0.54.1, matplotlib 3.11.2 "
         "(requirements.txt). Sentence embeddings were computed once in Colab (sentence-transformers 5.7.0, all-MiniLM-L6-v2) and are "
         "stored in data/03_text_embeddings_minilm.npy."),
        ("Run order. ", "notebooks/01_evaluation → 02_models → 02b_classifier_month → 02c_lgbm_vs_similar_permits → 03_text → "
         "03b_embedding_vs_tfidf.py → 04a_knn_diagnose.py → 04b_knn_deterministic.py → 04c_knn_baseline_change.py → "
         "04d_cqr_with_text.py → 04_test_and_shap (once, after the freeze)."),
        ("Exactness. ", "Refitting from scratch reproduces these numbers exactly only on Linux x86_64 with Python 3.13.18 and "
         "requirements.txt. The similar-permit search was made deterministic (stable vocabulary, exact SVD, ties broken by permit "
         "number) and gives identical results on x86_64 and ARM; the model's own text features still use a randomized SVD."),
        ("Checking without refitting. ", "models/04_frozen/ holds the fitted LightGBM models (text files), the feature builder and "
         "risk classifier, the TF-IDF vocabularies and SVD components, the range correction and training medians, and the test and "
         "holdout feature matrices. notebooks/04_check_from_artifacts.py rebuilds the test predictions and headline numbers from "
         "these files on any machine."),
        ("Numbers. ", "Every number in this report is in results/numbers_ledger.csv with its source; report/number_check.csv lists the check."),
        ("Test run record. ", "The test notebook was executed twice on November 18, 2026 (Table 4): the first execution stopped at "
         "figure saving; the second, identical, execution is the record. Saved models were byte-identical between them.")])


SECTIONS = [s00_title_summary, s01_problem, s02_data, s03_features, s04_models, s05_validation, s06_development,
            s07_results, s08_ranges, s09_risk, s10_burden, s11_shap, s12_limitations, s13_conclusion, s14_model_card, s15_repro]
