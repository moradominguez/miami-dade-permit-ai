"""Checks for permit_ingest. Run make_fixtures.py first, then: python test_permit_ingest.py

Plain asserts so it runs with or without pytest.
"""
from pathlib import Path

from make_fixtures import RECORD
from permit_ingest import extract_fields, read_folder, read_pdf

FIXTURES = Path(__file__).parent / "fixtures"
TRUTH = dict(RECORD)


def test_digital_pdf_is_read_exactly():
    doc = read_pdf(FIXTURES / "permit_digital.pdf")
    assert doc["has_text_layer"] is True
    assert doc["needs_ocr"] is False
    assert doc["n_pages"] == 1
    missing = {k: v for k, v in TRUTH.items() if doc["fields"].get(k) != v}
    assert not missing, f"fields not recovered exactly: {missing}"


def test_scan_is_flagged_not_guessed():
    """The important one: a scan must not come back as an empty row that joins as nulls."""
    doc = read_pdf(FIXTURES / "permit_scanned.pdf")
    assert doc["has_text_layer"] is False
    assert doc["needs_ocr"] is True
    assert doc["fields"] == {}
    assert doc["chars"] == 0


def test_folder_keeps_unreadable_documents():
    df = read_folder(FIXTURES)
    assert len(df) == 2
    assert set(df["name"]) == {"permit_digital.pdf", "permit_scanned.pdf"}
    assert int(df["needs_ocr"].sum()) == 1
    for column in ("name", "n_pages", "chars", "needs_ocr"):
        assert column in df.columns
    assert df.loc[df["name"] == "permit_digital.pdf", "PERMIT NUMBER"].iloc[0] == "2026015185"


def test_field_regex_does_not_invent_pairs():
    """Prose with a colon is not a field; an upper-case label with a value is."""
    assert extract_fields("PERMIT TYPE: BLDG") == {"PERMIT TYPE": "BLDG"}
    assert extract_fields("Note: the applicant was advised to resubmit") == {}
    assert extract_fields("PERMIT TYPE:") == {}                      # label with no value
    assert extract_fields("PERMIT TYPE: A\nPERMIT TYPE: B") == {"PERMIT TYPE": "A"}  # first wins


def test_missing_file_raises():
    try:
        read_pdf(FIXTURES / "does_not_exist.pdf")
    except FileNotFoundError:
        return
    raise AssertionError("expected FileNotFoundError")


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failures = 0
    for test in tests:
        try:
            test()
            print(f"  PASS  {test.__name__}")
        except AssertionError as exc:
            failures += 1
            print(f"  FAIL  {test.__name__}: {exc}")
    print(f"\n{len(tests) - failures}/{len(tests)} passed")
    raise SystemExit(1 if failures else 0)
