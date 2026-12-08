"""Build the test documents, from one real permit record (2026015185).

    python make_fixtures.py

Writes into ./fixtures:
    permit_digital.pdf   born-digital, carries a text layer
    permit_photo.png     the same page as a handheld photo: tilted, unevenly lit, noisy
    permit_scanned.pdf   that photo wrapped in a PDF, so it has no text layer

The photo and the scanned PDF both exist so the "is this a scan?" check has something real to
fail on. Only RECORD and the paths are importable; generation needs reportlab, opencv and numpy,
which are dev dependencies and are imported inside build() so that importing this module stays
cheap.
"""
from pathlib import Path

OUT = Path(__file__).parent / "fixtures"

# The ground truth every test compares against. Real values from permit 2026015185.
RECORD = [
    ("PERMIT NUMBER", "2026015185"),
    ("PROCESS NUMBER", "B2025204411"),
    ("APPLICATION DATE", "12/04/2025"),
    ("PERMIT TYPE", "BLDG"),
    ("APPLICATION TYPE", "RE-ROOF/REPAIR"),
    ("RESIDENTIAL COMMERCIAL", "C"),
    ("PROPOSED USE", "WAREHOUSE/STORAGE"),
    ("ESTIMATED VALUE", "200000.00"),
    ("SQUARE FOOTAGE", "25900"),
    ("STRUCTURE FLOORS", "1"),
    ("CATEGORY", "GRAVEL, SBS, SINGLE PLY, ETC."),
    ("COMMENTS", "RE ROOF"),
    ("PROPERTY ADDRESS", "9601 NW 112 AVE"),
    ("CITY", "MIAMI"),
]


def build() -> None:
    import subprocess

    import cv2
    import numpy as np
    from reportlab.lib.pagesizes import LETTER
    from reportlab.lib.units import inch
    from reportlab.pdfgen import canvas

    OUT.mkdir(exist_ok=True)

    # ------------------------------------------------------------ 1. digital pdf
    digital = OUT / "permit_digital.pdf"
    pdf = canvas.Canvas(str(digital), pagesize=LETTER)
    width, height = LETTER
    pdf.setFont("Helvetica-Bold", 15)
    pdf.drawString(1 * inch, height - 1 * inch, "MIAMI-DADE COUNTY")
    pdf.setFont("Helvetica-Bold", 12)
    pdf.drawString(1 * inch, height - 1.28 * inch, "BUILDING PERMIT APPLICATION")
    pdf.setLineWidth(1)
    pdf.line(1 * inch, height - 1.45 * inch, width - 1 * inch, height - 1.45 * inch)
    y = height - 1.9 * inch
    for label, value in RECORD:
        pdf.setFont("Helvetica", 11)
        pdf.drawString(1 * inch, y, f"{label}:")
        pdf.setFont("Helvetica-Bold", 11)
        pdf.drawString(3.6 * inch, y, value)
        y -= 0.32 * inch
    pdf.setFont("Helvetica", 9)
    pdf.drawString(1 * inch, 1 * inch, "This document is a synthetic test fixture.")
    pdf.save()
    print("wrote", digital.name)

    # ------------------------------------------------------------ 2. handheld photo
    subprocess.run(["pdftoppm", "-r", "200", "-png", str(digital), str(OUT / "clean")],
                   check=True, capture_output=True)
    clean = sorted(OUT.glob("clean*.png"))[0]
    image = cv2.imread(str(clean), cv2.IMREAD_GRAYSCALE)

    rows, cols = image.shape
    rotation = cv2.getRotationMatrix2D((cols / 2, rows / 2), -2.3, 1.0)      # handheld tilt
    image = cv2.warpAffine(image, rotation, (cols, rows), borderValue=245)

    yy, xx = np.mgrid[0:rows, 0:cols]                                        # lamp to one side
    image = np.clip(image.astype(np.float32) * (1.0 - 0.33 * (xx / cols) - 0.12 * (yy / rows)),
                    0, 255)
    rng = np.random.default_rng(42)                                          # sensor noise
    image = np.clip(image + rng.normal(0, 9, image.shape), 0, 255).astype(np.uint8)
    image = cv2.GaussianBlur(image, (3, 3), 0)                               # slight focus miss

    photo = OUT / "permit_photo.png"
    cv2.imwrite(str(photo), image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    print("wrote", photo.name, f"({image.shape[1]}x{image.shape[0]})")

    # ------------------------------------------------------------ 3. scanned pdf
    scanned = OUT / "permit_scanned.pdf"
    page = canvas.Canvas(str(scanned), pagesize=LETTER)
    page.drawImage(str(photo), 0, 0, width=width, height=height)             # image only
    page.save()
    print("wrote", scanned.name)

    for leftover in OUT.glob("clean*.png"):
        leftover.unlink()


if __name__ == "__main__":
    build()
