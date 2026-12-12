"""TAX-13087: a scan stored sideways and shown upright through /Rotate is masked.

OCR reads the page as it is shown, so its word boxes are in shown (rotated)
points; the black boxes and the client-fill detector work in unrotated page
points. Synthetic pages only: area 9xx SSNs and the 123-45-6789 specimen are
never issued, and every name is made up.
"""

from __future__ import annotations

import io
import re

import fitz
import pytest

from app.services import identifier_redaction as ir
from app.services.client_hidden_regions import LIKELY_HIDDEN_SCORE

ROTATIONS = (0, 90, 180, 270)
SHAPES = ("form", "image")
SSN = "912-34-5678"


def _rotated_page(rotation: int, image: bytes, shape: str = "form") -> bytes:
    """A page whose content is stored turned against ``rotation``, shown upright.

    ``form``: the upright page placed turned as a form (a PDF tool's rotate);
    ``image``: the picture itself placed turned on the page, as a scanner
    writes a sideways scan.
    """
    if shape == "image":
        doc = fitz.open()
        sideways = rotation in (90, 270)
        page = doc.new_page(width=792 if sideways else 612, height=612 if sideways else 792)
        page.insert_image(page.rect, stream=image, rotate=rotation)
        page.set_rotation(rotation)
        return doc.tobytes()
    src = fitz.open()
    upright = src.new_page(width=612, height=792)
    upright.insert_image(upright.rect, stream=image)
    if not rotation:
        return src.tobytes()
    doc = fitz.open()
    sideways = rotation in (90, 270)
    page = doc.new_page(width=792 if sideways else 612, height=612 if sideways else 792)
    page.show_pdf_page(page.rect, src, 0, rotate=rotation)
    page.set_rotation(rotation)
    return doc.tobytes()


def _blank_png() -> bytes:
    return fitz.open().new_page(width=612, height=792).get_pixmap(dpi=72).tobytes("png")


def _gray_png() -> bytes:
    """Uniform gray paper: pixels the redaction blanks turn white."""
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("L", (612, 792), 128).save(buffer, format="PNG")
    return buffer.getvalue()


# ---------------------------------------------------------------------------
# Unit: hand-built OCR words in the shown frame
# ---------------------------------------------------------------------------


def _shown_words() -> list[ir.Word]:
    """One labelled SSN line, in the points of the page as it is shown."""
    return [
        ir.Word("SSN", fitz.Rect(72, 100, 100, 112)),
        ir.Word(SSN, fitz.Rect(110, 100, 190, 112)),
    ]


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("rotation", ROTATIONS)
def test_the_black_box_lands_on_the_word_in_unrotated_points(rotation, shape, monkeypatch):
    pdf = _rotated_page(rotation, _blank_png(), shape)
    page = fitz.open(stream=pdf, filetype="pdf")[0]
    assert page.rotation == rotation
    shown = _shown_words()
    ssn_shown = shown[1].rect
    drawn: list[tuple[int, fitz.Rect]] = []
    original = fitz.Page.add_redact_annot

    def spy(self, quad, *args, **kwargs):
        drawn.append((self.rotation, fitz.Rect(quad)))
        return original(self, quad, *args, **kwargs)

    monkeypatch.setattr(fitz.Page, "add_redact_annot", spy)
    # The blank page has no print, so the check pass reads nothing back.
    calls = iter([{0: shown}, {0: []}])
    result = ir.redact_identifiers(pdf, ocr=lambda *_: next(calls))

    assert [(r["kind"], r["last4"], r["source"]) for r in result["redactions"]] == [
        ("ssn", "5678", "ocr")
    ]
    assert len(drawn) == 1
    assert drawn[0][0] == rotation
    box = drawn[0][1]
    # The word, in unrotated points, is what the box covers.
    ssn_unrotated = ssn_shown * page.derotation_matrix
    assert box.intersects(ssn_unrotated)
    # Shown again, the box starts on the SSN's left edge (the prefix side) and
    # covers its whole height, the kept last four to its right.
    seen = box * page.rotation_matrix
    assert seen.x0 <= ssn_shown.x0 < seen.x1 < ssn_shown.x1
    assert seen.y0 <= ssn_shown.y0 and seen.y1 >= ssn_shown.y1
    # The label next to it stays clear.
    assert not seen.intersects(shown[0].rect)


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("rotation", ROTATIONS)
def test_the_scan_pixels_under_the_ssn_are_removed_not_covered(rotation, shape):
    """The image itself loses the prefix: the box is not only drawn over it."""
    import numpy as np

    pdf = _rotated_page(rotation, _gray_png(), shape)
    shown = _shown_words()
    calls = iter([{0: shown}, {0: []}])
    result = ir.redact_identifiers(pdf, ocr=lambda *_: next(calls))

    out = fitz.open(stream=result["pdf_bytes"], filetype="pdf")
    page = out[0]
    ((xref, *_),) = page.get_images(full=True)
    pix = fitz.Pixmap(out, xref)
    samples = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
    ys, xs = np.nonzero(samples[:, :, 0] != 128)
    assert len(xs), "no image pixel was removed"
    # Removed pixels, mapped image -> page -> as shown.
    (_, to_page), = page.get_image_rects(xref, transform=True)
    corners = [
        fitz.Point(x / pix.width, y / pix.height) * to_page * page.rotation_matrix
        for x, y in ((xs.min(), ys.min()), (xs.max() + 1, ys.max() + 1))
    ]
    removed = fitz.Rect(corners[0], corners[1])
    removed.normalize()
    ssn = shown[1].rect
    assert removed.x0 <= ssn.x0 < removed.x1 < ssn.x1
    assert removed.y0 <= ssn.y0 and removed.y1 >= ssn.y1
    assert not removed.intersects(shown[0].rect)


def test_an_upright_page_keeps_its_box_exactly(monkeypatch):
    """Regression: on a page with no /Rotate the box is the one drawn before TAX-13087."""
    pdf = _rotated_page(0, _blank_png())
    drawn: list[fitz.Rect] = []
    original = fitz.Page.add_redact_annot

    def spy(self, quad, *args, **kwargs):
        drawn.append(fitz.Rect(quad))
        return original(self, quad, *args, **kwargs)

    monkeypatch.setattr(fitz.Page, "add_redact_annot", spy)
    shown = _shown_words()
    calls = iter([{0: shown}, {0: []}])
    ir.redact_identifiers(pdf, ocr=lambda *_: next(calls))

    (hit,) = ir.find_identifiers(0, shown, "ocr", fitz.open(stream=pdf, filetype="pdf")[0])
    assert drawn == [r + (0, -2, 0, 2) for r in hit.rects]


@pytest.mark.parametrize("rotation", (90, 180, 270))
def test_the_check_pass_knows_our_boxes_where_it_reads_them(rotation, monkeypatch):
    """Our own fills reach the unread-print test in the frame it renders, as shown."""
    pdf = _rotated_page(rotation, _blank_png())
    shown = _shown_words()
    seen_fills: list[list[fitz.Rect]] = []

    def check(*_):
        seen_fills.append(list(ir._OWN_FILLS.get().get(0, [])))
        return {0: []}

    calls = iter([lambda *_: {0: shown}, check])
    ir.redact_identifiers(pdf, ocr=lambda *a: next(calls)(*a))

    (fills,) = seen_fills
    assert len(fills) == 1
    assert fills[0].intersects(shown[1].rect)


@pytest.mark.parametrize("rotation", ROTATIONS)
def test_ocr_words_name_the_label_of_a_client_fill_on_a_rotated_scan(rotation):
    """The detector gets the scan's OCR words in unrotated points and turns them once."""
    from PIL import Image, ImageDraw

    image = Image.new("L", (612, 792), 255)
    ImageDraw.Draw(image).rectangle((300, 98, 420, 114), fill=0)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    pdf = _rotated_page(rotation, buffer.getvalue())
    label = [
        ir.Word(text, fitz.Rect(72 + 40 * n, 100, 72 + 40 * n + 36, 112))
        for n, text in enumerate("a Employee's social security number".split())
    ]

    result = ir.redact_identifiers(pdf, ocr=lambda *_: {0: label})

    likely = [r for r in result["client_hidden_regions"]
              if r["score"] >= LIKELY_HIDDEN_SCORE]
    assert [r["near_label"] for r in likely] == ["ssn"]
    page = fitz.open(stream=pdf, filetype="pdf")[0]
    fill_unrotated = fitz.Rect(300, 98, 420, 114) * page.derotation_matrix
    assert fitz.Rect(likely[0]["bbox"]).intersects(fill_unrotated)


# ---------------------------------------------------------------------------
# Real OCR: a fictional W-2 scan read by RapidOCR
# ---------------------------------------------------------------------------


def _rapid_models_provisioned() -> bool:
    from app.services import rapid_ocr

    try:
        rapid_ocr.validate_runtime()
    except Exception:
        return False
    return True


real_ocr = pytest.mark.skipif(
    not _rapid_models_provisioned(), reason="RapidOCR models not provisioned"
)

# A made-up employer and the SSA's published specimen number.
SPECIMEN_SSN = "123-45-6789"
SSN_BOX = (380, 92, 560, 132)  # image pixels at 72 DPI = page points


def _w2_scan_png(hide_ssn: bool) -> bytes:
    """A W-2 as a picture only: no text layer. ``hide_ssn`` blacks the number out."""
    from PIL import Image, ImageDraw, ImageFont

    scale = 3  # 216 DPI
    image = Image.new("L", (612 * scale, 792 * scale), 255)
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=11 * scale)
    rows = [
        ("a Employee's social security number", SPECIMEN_SSN),
        ("c Employer's name", "Bluefinch Paper Co"),
        ("1 Wages, tips, other compensation", "48210.00"),
        ("e Employee's first name", "Jordan Q Sample"),
    ]
    for n, (label, value) in enumerate(rows):
        y = (100 + 40 * n) * scale
        draw.text((72 * scale, y), label, fill=0, font=font)
        draw.text((390 * scale, y), value, fill=0, font=font)
    if hide_ssn:
        x0, y0, x1, y1 = SSN_BOX
        draw.rectangle((x0 * scale, (y0 + 4) * scale, x1 * scale, (y1 - 18) * scale), fill=0)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", dpi=(216, 216))
    return buffer.getvalue()


@pytest.mark.real_ocr
@real_ocr
@pytest.mark.parametrize(
    ("rotation", "shape"),
    [(0, "form"), (90, "form"), (270, "form"), (90, "image"), (270, "image")],
)
def test_real_ocr_masks_a_rotated_w2_scan_without_fallback(rotation, shape):
    pdf = _rotated_page(rotation, _w2_scan_png(hide_ssn=False), shape)
    assert not fitz.open(stream=pdf, filetype="pdf")[0].get_text().strip()

    result = ir.redact_identifiers(pdf)  # raises RedactionIncompleteError on failure

    assert result["ocr_pages"] == [0]
    assert [(r["kind"], r["last4"]) for r in result["redactions"]] == [("ssn", "6789")]
    after = ir.rapid_ocr_words(result["pdf_bytes"], [0])[0]
    digits = re.sub(r"\D", "", " ".join(w.text for w in after))
    assert "123456789" not in digits and "12345" not in digits
    assert "48210" in digits  # amounts stay readable


@pytest.mark.real_ocr
@real_ocr
@pytest.mark.parametrize("rotation", (0, 90, 270))
def test_real_ocr_names_a_client_blacked_out_ssn_on_a_rotated_scan(rotation):
    pdf = _rotated_page(rotation, _w2_scan_png(hide_ssn=True))

    result = ir.redact_identifiers(pdf)

    assert result["redactions"] == []
    likely = [r for r in result["client_hidden_regions"]
              if r["score"] >= LIKELY_HIDDEN_SCORE]
    assert [r["near_label"] for r in likely] == ["ssn"]
