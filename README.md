# Miami-Dade Building Permit AI

**Predicting application-to-issuance time for Miami-Dade County building permits.**

Andres Castellanos & Mora Dominguez · Mentor: Dr. Samira Zad · Instructor: Dr. Ananda Mondal
Florida International University, Knight Foundation School of Computing and Information Sciences

---

## The question

Can the processing time of a Miami-Dade County building permit — from application to issuance —
be predicted from what is on the application alone?

## The result

On 16,077 permits filed October–December 2025, scored **once** after the model was frozen:

| Compared against | Its error | Model | Improvement |
|---|---|---|---|
| A single median for every permit | 29.6 d | **21.7 d** | 26.9% (CI 25.5–28.1) |
| Median for that permit type | 25.1 d | **21.7 d** | 13.8% (CI 12.5–15.2) |
| Median of the 20 most similar past permits | 22.5 d | **21.7 d** | 3.6% (CI 2.6–4.7) |

Replicated on a never-scored Jan–Mar 2026 holdout: 3.68% (CI 2.8–4.5).

Alongside the point estimate the model produces an **80% prediction interval** that was measured at
80.4% coverage, and a **long-processing flag** for permits exceeding 30 business days at
ROC AUC 0.873 against 0.802 for the group rate.

**The honest reading.** Most of the predictable signal in permit timing is precedent: a
nearest-neighbour retrieval over similar past applications already captures about 90% of the
model's total improvement. The finding is less "we built an accurate predictor" than
"permit timing is largely explained by what similar permits did, and here is how much."

## Method discipline

The protocol is the part of this project we would defend hardest.

- **Expanding-window temporal cross-validation.** No random splits; a time-indexed problem gets
  time-ordered validation.
- **The model was frozen before the test window was ever scored**, and scored exactly once.
  `results/04_frozen_setup.json` records the configuration as of the freeze.
- **A second, never-scored holdout** (Jan–Mar 2026) was kept back and scored in the same run.
- **Every headline number traces to `results/numbers_ledger.csv` by id**, with its source and
  status. `report/number_check.py` verifies the report against it.
- **Cross-platform determinism was tested and fixed.** An unstable sort in `TfidfVectorizer`,
  an unconverged randomized SVD and CPU-dependent tie-breaking in `np.argpartition` each made
  results differ between machines; all three are pinned and hash-verified.
- **The strongest available baseline was chosen deliberately**, not the one that flattered the
  result most.

## What is in here

```
notebooks/      the analysis, in run order, plus the shared libraries
results/        every table as CSV, and numbers_ledger.csv (641 rows, each number with its source)
figures/        every figure used in the report
models/04_frozen/   the frozen models and the files needed to run them elsewhere
web/            a browser demo that runs the frozen model client-side
tools/          a PDF ingester for future work (not part of the analysis)
report/         the report as code: sections.py plus the builder and the number check
```

Two compiled notebooks sit at the top level:

- **`Capstone_Nov2026_All_Parts_Combined.ipynb`** — a read-only compilation of the whole analysis
  with every output preserved. *Do not run it:* Part 4 would score an already-scored test window.
- **`Recover_Frozen_Models.ipynb`** — refits the frozen models from the recorded configuration,
  without touching the test set. Used to recover the artifacts after they were lost.

## Reproducing

```bash
pip install -r requirements.txt
```

Run the notebooks in order: `01_evaluation` → `02_models` → `02b` → `02c` → `03_text` →
the `04a`–`04d` pre-test checks → `04_test_and_shap` → `06_label_stability.py`.

Parts 1–3 are cross-validation only. **Part 4 is the single test run.** They depend on caches each
other writes, so they cannot run out of order, and a full pass takes roughly 70 minutes plus a GPU
step for the sentence embeddings.

`notebooks/04_check_from_artifacts.py` re-derives the test predictions from the saved models on any
platform without refitting — the fastest way to confirm an environment reproduces the results.

Data: the Miami-Dade County permit export, November 2026 download, SHA-256 `c4468b42…bac61224`.
It is not committed here. The November labelling horizon is reproducible from any later download by
filtering `PermitIssuedDate <= 2026-11-05`; the cohort sizes that confirm a correct reconstruction
are 82,616 / 16,077 / 16,226.

## The browser demo

`web/` is a single page that runs the frozen model client-side — no server, no API key. The three
gradient-boosted models and the text pipeline were exported from the trained artifacts and verified
against them:

| Check | Agreement |
|---|---|
| Hand-written tree walker vs LightGBM | 8.9 × 10⁻¹⁶ over 1,500 predictions |
| TF-IDF + SVD vs scikit-learn | 1.1 × 10⁻¹⁶ |
| JavaScript vs Python | exact |

```bash
cd web && python -m http.server 8000     # then open http://localhost:8000
```

## Limitations

- **R² is 0.276.** About a quarter of the variation is explained; most of what makes one permit
  slower than another is not on the application form.
- **Mean bias is −14.1 days.** The model targets the conditional median of a heavily right-skewed
  variable, so it systematically under-predicts. Correcting the bias would raise the reported MAE;
  we optimised the metric we report.
- **Interval coverage is marginal, not conditional.** 80.4% overall, but 77.1% on alterations and
  12.2% on the slowest permits. Group-conditional conformal prediction is the fix.
- **The sample selects on the outcome.** The county export contains only issued permits — zero rows
  have an application date and no issue date — so withdrawn, denied and pending applications are
  invisible and every number is conditional on issuance.
- **Labels are right-censored.** 256 permits entered the test cohort between two data snapshots,
  averaging 303 days against 27.6 for the rest. The reported error is a lower bound.

## Licence

Academic coursework, Florida International University, Fall 2026.
