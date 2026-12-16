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
