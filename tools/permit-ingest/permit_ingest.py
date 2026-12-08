"""
permit_ingest.py — read permit PDFs into a modelling table.

    from permit_ingest import read_pdf, read_folder

    doc = read_pdf("permit.pdf")        # one document
    df  = read_folder("permits/")       # a folder -> DataFrame, one row per document

Text layers only. A born-digital PDF carries its text, so extraction is exact and needs no OCR,
no model and no system binaries. A scanned PDF has no text layer; this module does not guess at
it, it flags the file in `needs_ocr` so those documents can be handled separately instead of
entering the pipeline as empty rows.

Dependency: pdfplumber (plus pandas for read_folder).
"""
from __future__ import annotations

import re
from pathlib import Path

import pdfplumber

# A scanned PDF often still carries a few characters — a header stamp, a page number — so
# "does it contain any text" is the wrong test. Require a real density of characters per page.
MIN_CHARS_PER_PAGE = 50

# Matches the "LABEL: value" lines that make up most of a permit form. Deliberately strict about
# the label (upper case, short) so that prose sentences containing a colon are not mistaken for
# fields. The first occurrence of a label wins.
FIELD_LINE = re.compile(r"^\s*([A-Z][A-Z0-9 /&'().\-]{2,40}?)\s*[:#]\s*(.+?)\s*$")


def extract_fields(text: str) -> dict[str, str]:
    """Pick up 'LABEL: value' pairs from form text."""
    found: dict[str, str] = {}
    for line in text.splitlines():
        match = FIELD_LINE.match(line)
        if match:
            key, value = match.group(1).strip(), match.group(2).strip()
            if value and key not in found:
                found[key] = value
    return found


def read_pdf(path: str | Path, *, tables: bool = False) -> dict:
    """Read one PDF.

    Returns a dict with:
        text            the whole document
        pages           list of per-page text
        n_pages, chars
        fields          {LABEL: value} found on form lines
        tables          list of row-lists, only when tables=True
        has_text_layer  False for a scan
        needs_ocr       True when the file carries no usable text and was not read

    Never raises on a scanned file: it returns a result with needs_ocr set, so a batch run
    completes and tells you which documents it could not read.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    page_texts: list[str] = []
    found_tables: list[list[list]] = []
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            page_texts.append(page.extract_text() or "")
            if tables:
                found_tables.extend(page.extract_tables() or [])

    text = "\n".join(page_texts)
    usable = bool(page_texts) and (
        sum(len(p.strip()) for p in page_texts) / len(page_texts) >= MIN_CHARS_PER_PAGE
    )

    return {
        "source": str(path),
        "name": path.name,
        "pages": page_texts,
        "n_pages": len(page_texts),
        "text": text if usable else "",
        "chars": len(text) if usable else 0,
        "fields": extract_fields(text) if usable else {},
        "tables": found_tables,
        "has_text_layer": usable,
        "needs_ocr": not usable,
    }


def read_folder(folder: str | Path, *, pattern: str = "*.pdf", tables: bool = False):
    """Read every PDF in a folder into a DataFrame, one row per document.

    Columns: name, n_pages, chars, needs_ocr, then one column per field label discovered
    anywhere in the batch. Documents needing OCR appear as rows with empty fields and
    needs_ocr True, so nothing disappears silently.
    """
    import pandas as pd

    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(folder)

    rows = []
    for pdf_path in sorted(folder.glob(pattern)):
        doc = read_pdf(pdf_path, tables=tables)
        row = {"name": doc["name"], "n_pages": doc["n_pages"],
               "chars": doc["chars"], "needs_ocr": doc["needs_ocr"]}
        row.update(doc["fields"])
        rows.append(row)

    if not rows:
        return pd.DataFrame(columns=["name", "n_pages", "chars", "needs_ocr"])

    df = pd.DataFrame(rows)
    lead = ["name", "n_pages", "chars", "needs_ocr"]
    return df[lead + [c for c in df.columns if c not in lead]]


if __name__ == "__main__":
    import sys

    targets = sys.argv[1:] or ["."]
    for target in targets:
        target_path = Path(target)
        if target_path.is_dir():
            df = read_folder(target_path)
            print(df.to_string(index=False))
            unread = int(df["needs_ocr"].sum()) if len(df) else 0
            print(f"\n{len(df)} documents, {unread} need OCR")
        else:
            doc = read_pdf(target_path)
            status = "no text layer - needs OCR" if doc["needs_ocr"] else "text layer"
            print(f"{doc['name']:28s} pages={doc['n_pages']} chars={doc['chars']:6,d}  {status}")
            for key, value in doc["fields"].items():
                print(f"    {key:26s} {value}")
