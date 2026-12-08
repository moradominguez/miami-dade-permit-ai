# permit-ingest

Read Miami-Dade building permit PDFs into a modelling table.

Companion to the permit delay capstone. **Not part of the frozen analysis** — this was written
after the model was frozen and touches none of the reported results. It exists to make future-work
item 5 concrete: the model's text features are limited by the county export, not by the method, so
reading the submitted documents directly is the way past that ceiling.

## Why text layers only

A born-digital PDF carries its text. Extraction is then exact — no OCR, no model, no system
binaries, no error. A scanned PDF carries none, and recovering it is a project of its own
(rasterise, deskew, denoise, OCR, then constrained decoding for short coded fields).

This package handles the first case and **refuses to guess at the second**. A scan comes back
with `needs_ocr` set rather than as an empty row that would join as nulls and quietly degrade a
feature. Silent empties are how a document pipeline produces a model that looks fine and is not.

Before building anything else, open one real permit PDF and try to select the text with the
cursor. If it highlights, there is a text layer and this package is all you need.

## Install

```bash
pip install -r requirements.txt
```

## Use

```python
from permit_ingest import read_pdf, read_folder

doc = read_pdf("permit.pdf")
doc["fields"]          # {"PERMIT NUMBER": "2026015185", "APPLICATION TYPE": "RE-ROOF/REPAIR", ...}
doc["needs_ocr"]       # True for a scan, and then fields is empty

df = read_folder("permits/")        # one row per document, one column per field label
df[~df["needs_ocr"]]                # the documents that were actually read
```

From the command line:

```bash
python permit_ingest.py permits/          # a folder -> table
python permit_ingest.py permit.pdf        # one file -> fields
```

## Verified

`make_fixtures.py` builds a synthetic Miami-Dade permit form from the real record 2026015185, in
two forms. `test_permit_ingest.py` checks both:

| Input | Text layer | Characters | Fields recovered |
|---|---|---|---|
| Born-digital PDF | yes | 453 | 14 / 14 exact |
| Image-only PDF | no | 0 | flagged `needs_ocr` |

```bash
python make_fixtures.py && python test_permit_ingest.py
```

## Known limits

- **The text-layer threshold is a guess.** `MIN_CHARS_PER_PAGE = 50` separates "has a text layer"
  from "is a scan". A sparse cover page would trip it. Tune it against real documents.
- **A clean synthetic form is the easy case.** Real permit paperwork carries stamps, handwriting
  and multi-column tables; field recall will be lower.
- **The field regex is conservative by design.** It reads `LABEL: value` lines and leaves anything
  else to a document-specific parser, so it under-collects rather than inventing pairs.
- **Short coded fields are the fragile ones.** `ResidentialCommercial` is a single `R` or `C` and
  `PermitType` is a four-letter code. If an OCR stage is ever added, those need constrained
  decoding — snap to the nearest allowed value — not free-text recognition.

## If you need this in the browser

The Python side is for batch ingestion into training data. A web page cannot run it: an artifact
page has no Python. For a live "drop a PDF here" demo, the same text-layer extraction runs
client-side with **pdf.js**, which reads the embedded text without a server.

Keep the two implementations honest by sharing the *contract*, not the code: the same field
pattern, the same characters-per-page threshold, and the same refusal to guess at a scan. See
`FIELD_LINE` and `MIN_CHARS_PER_PAGE` in `permit_ingest.py` — those two constants are the spec.
