"""A photo turned by a few degrees is levelled before OCR (TAX-13795).

No OCR here: these pin what the levelling may and may not change. The real
reading of turned photos is in tests/golden.
"""

import fitz
import numpy as np
import pytest

from app.services import identifier_redaction as ir
from tests.golden.documents import _phone_photo, _w2

DESK = (150, 140, 125)
PAPER = (250, 248, 244)


def _sheet(desk=DESK) -> np.ndarray:
    rgb = np.full((900, 700, 3), desk, np.uint8)
    rgb[60:840, 60:640] = PAPER
    return rgb


def _gray(pdf: bytes) -> np.ndarray:
    pix = fitz.open(stream=pdf, filetype="pdf")[0].get_pixmap(
        matrix=fitz.Matrix(3, 3), colorspace=fitz.csGRAY)
    return np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width)


@pytest.mark.parametrize("degrees", [3.0, 7.0, -5.0])
def test_turned_photo_is_levelled_and_print_still_refuses_unread(degrees):
    pdf = ir._as_pdf(_phone_photo(_w2, seed=2, degrees=degrees), "image/jpeg")

    assert ir._skew_angle(_gray(pdf)) is None, "the page is not level"
    # OCR read nothing: the print on the levelled sheet must still refuse.
    assert ir.unread_text(pdf, 0, 216, [])["text_like"]


def test_level_photo_keeps_its_angle():
    assert ir._skew_angle(_gray(ir._as_pdf(_phone_photo(_w2, 2, 0.0), "image/jpeg"))) is None


def test_blank_page_is_not_turned():
    assert ir._skew_angle(np.full((800, 600), 250, np.uint8)) is None


def test_pdf_input_is_not_rewritten():
    doc = fitz.open()
    doc.new_page()
    data = doc.tobytes()
    assert ir._as_pdf(data, "application/pdf") is data


def test_plain_desk_becomes_paper_and_the_sheet_is_untouched():
    rgb = _sheet()
    rgb[400:430, 200:400] = 20  # print on the sheet
    out = ir._without_plain_desk(rgb)

    assert np.abs(out[:40].astype(int) - PAPER).max() <= 2
    inside = (slice(70, 830), slice(70, 630))
    assert np.array_equal(out[inside], rgb[inside])


def test_desk_with_print_on_it_is_left_alone():
    rgb = _sheet()
    rgb[15:40, 200:204] = 20  # a digit-sized stroke beside the sheet
    assert ir._without_plain_desk(rgb) is rgb


def test_page_without_a_desk_is_left_alone():
    rgb = np.full((900, 700, 3), PAPER, np.uint8)
    rgb[:80] = DESK  # a shaded band on one side of a scan
    assert ir._without_plain_desk(rgb) is rgb


def _print(rgb, top, left, contrast):
    """Six digit-sized strokes, darker than what they stand on."""
    for i in range(6):
        stroke = rgb[top:top + 22, left + i * 16:left + i * 16 + 5]
        stroke[:] = np.clip(stroke.astype(int) - contrast, 0, 255)


def test_faint_print_in_a_shadow_as_dark_as_the_desk_is_kept():
    rgb = _sheet()
    rgb[600:840, 60:640] = DESK  # the sheet's lower part, in shadow
    _print(rgb, 700, 200, contrast=12)
    assert ir._without_plain_desk(rgb) is rgb


def test_shadow_with_its_own_tone_is_kept():
    rgb = _sheet()
    rgb[600:840, 60:640] = (185, 178, 168)
    out = ir._without_plain_desk(rgb)
    assert np.array_equal(out[610:830, 70:630], rgb[610:830, 70:630])


def test_shading_that_fades_into_the_desk_tone_is_kept():
    rgb = _sheet()
    ys, xs = np.mgrid[0:900, 0:700]
    depth = np.minimum(np.minimum(ys - 60, 839 - ys), np.minimum(xs - 60, 639 - xs))
    lit = np.clip(depth / 150, 0, 1)[..., None]  # no step anywhere on the sheet
    rgb[:] = (np.array(DESK) + (np.array(PAPER) - np.array(DESK)) * lit).astype(np.uint8)
    out = ir._without_plain_desk(rgb)
    assert np.array_equal(out[100:800, 100:600], rgb[100:800, 100:600])


def test_dark_print_at_the_sheet_edge_is_kept():
    rgb = _sheet()
    rgb[400:422, 62:68] = 20  # a stroke two pixels from the sheet's edge
    assert ir._without_plain_desk(rgb) is rgb


def test_client_patch_at_the_sheet_edge_is_kept():
    import cv2

    rgb = _sheet()
    cv2.circle(rgb, (640, 320), 40, DESK, -1)  # covered in the desk's own tone
    assert ir._without_plain_desk(rgb) is rgb


def test_desk_as_dark_as_a_black_box_is_left_alone():
    # A box the client drew across the sheet's end would be one with this desk.
    rgb = _sheet(desk=(40, 40, 40))
    assert ir._without_plain_desk(rgb) is rgb


def test_failed_straightening_leaves_the_page_as_it_was(monkeypatch):
    def fails(_gray):
        raise MemoryError

    photo = _phone_photo(_w2, seed=2, degrees=3.0)
    monkeypatch.setattr(ir, "_skew_angle", fails)
    pdf = ir._as_pdf(photo, "image/jpeg")
    monkeypatch.setattr(ir, "_straighten_image_pages", lambda p: p)
    assert np.array_equal(_gray(pdf), _gray(ir._as_pdf(photo, "image/jpeg")))


def test_turned_photo_that_ocr_did_not_read_is_refused(monkeypatch):
    from app.services import rapid_ocr

    monkeypatch.setattr(rapid_ocr, "ocr_pages", lambda pdf, pages, **_: {
        "pages": [{"page_index": i, "words": []} for i in pages]})
    photo = _phone_photo(_w2, seed=2, degrees=3.0)
    with pytest.raises(ir.RedactionIncompleteError, match="OCR did not read"):
        ir.redact_identifiers(photo, "image/jpeg")


def test_form_number_above_a_box_number_is_masked_as_a_wrapped_tin():
    """The extra masked number of the 1099-INT photos (OMB_WRAP in tests/golden),
    from the words alone: the wrapped-number rule, not the levelling."""
    omb = ir.Word("OMB No. 1545-0112", fitz.Rect(400, 42, 480, 52), "line")
    box = ir.Word("1 Interest income", fitz.Rect(410, 58, 490, 68), "line")
    amount = ir.Word("$ 1,234.56", fitz.Rect(410, 72, 470, 82), "line")

    found = ir.find_identifiers(0, [omb, box, amount], "ocr")
    assert [(f.kind, f.last4) for f in found] == [("tin", "1121")]
    assert not any(r.intersects(amount.rect) for f in found for r in f.rects)

    box.rect.y0, box.rect.y1 = 78, 88  # further down than a wrapped line
    assert ir.find_identifiers(0, [omb, box], "ocr") == []


def test_photos_are_levelled_one_at_a_time(monkeypatch):
    import threading

    together = threading.Barrier(2)
    seen = []

    def levelling(pdf):
        try:
            together.wait(timeout=2)  # passes only when two calls are inside
            seen.append("two at once")
        except threading.BrokenBarrierError:
            seen.append("alone")
        return pdf

    monkeypatch.setattr(ir, "_straighten_image_pages", levelling)
    photo = _phone_photo(_w2, seed=2, degrees=0.0)
    threads = [threading.Thread(target=ir._as_pdf, args=(photo, "image/jpeg")) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert seen == ["alone", "alone"]
