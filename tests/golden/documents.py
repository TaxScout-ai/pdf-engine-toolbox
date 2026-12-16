"""Fictional tax documents for the golden redaction set (TAX-13105).

Built at test time, so no binary is committed and no real document is ever
needed. Every name, address and number is made up: the SSNs are in area 9xx
(never issued as an SSN) and the EINs start with 00 (an unassigned prefix).

Each case is one way a client hands us a document: a text PDF, a flatbed
scan (an image, no text layer), a phone photo (slightly turned, keystoned,
soft and noisy, uploaded as a JPEG), a scan stored sideways and shown upright
by /Rotate 90, a scan whose SSN the client blacked out, and a 56-page scan.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from functools import lru_cache

import fitz
import numpy as np
from PIL import Image, ImageFilter

PAGE_W, PAGE_H = 612, 792
SCAN_DPI = 200
PHOTO_DPI = 300


@dataclass(frozen=True)
class Person:
    name: str
    street: str
    city: str
    ssn: str


@dataclass(frozen=True)
class Payer:
    name: str
    street: str
    city: str
    ein: str


@dataclass(frozen=True)
class GoldenDoc:
    name: str
    data: bytes
    media_type: str
    # Full identifiers that must not be readable after redaction.
    identifiers: tuple[str, ...]
    # The (page, kind, last4) redaction reports we expect, one per identifier shown.
    expected_redactions: frozenset[tuple[int, str, str]]
    # Amounts that must stay readable: redaction must not wipe the data.
    kept_amounts: tuple[str, ...]
    # Label of the area the client blacked out, or None.
    hidden_label: str | None
    pages: int
    needs_ocr: bool


EMPLOYEE = Person("Jordan Q Sample", "742 Fictional Ave Apt 3", "Springfield IL 62704", "912-34-5678")
EMPLOYER = Payer("Northwind Example Traders LLC", "100 Main Street", "Austin TX 78701", "00-1234567")
RECIPIENT = Person("Casey R Example", "18 Placeholder Road", "Dayton OH 45402", "923-45-6781")
BANK = Payer("First Fictional Bank NA", "500 Ledger Plaza", "Columbus OH 43215", "00-7654321")


def _last4(identifier: str) -> str:
    return identifier.replace("-", "")[-4:]


def _box(page: fitz.Page, rect: fitz.Rect, label: str, values: list[str]) -> fitz.Rect:
    """A form box: thin outline, small label on top, values below it.

    Returns the area the first value occupies (where a client would black it out).
    """
    page.draw_rect(rect, color=(0, 0, 0), width=0.6)
    page.insert_text((rect.x0 + 3, rect.y0 + 8), label, fontsize=6.5, fontname="helv")
    first = fitz.Rect()
    for n, value in enumerate(values):
        y = rect.y0 + 21 + 12 * n
        page.insert_text((rect.x0 + 6, y), value, fontsize=10, fontname="helv")
        if n == 0:
            width = fitz.get_text_length(value, fontname="helv", fontsize=10)
            first = fitz.Rect(rect.x0 + 4, y - 10, rect.x0 + 8 + width, y + 3)
    return first


def _w2_page(doc: fitz.Document, employee: Person, employer: Payer, *, hide_ssn=False) -> None:
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    page.insert_text((36, 50), "Form W-2  Wage and Tax Statement  2025", fontsize=13,
                     fontname="hebo")
    page.insert_text((400, 50), "OMB No. 1545-0008", fontsize=8, fontname="helv")
    left, mid, right = 36, 306, 576
    half = (mid + right) / 2
    ssn_value = _box(page, fitz.Rect(left, 64, mid, 94),
                     "a Employee's social security number", [employee.ssn])
    _box(page, fitz.Rect(left, 94, mid, 124),
         "b Employer identification number (EIN)", [employer.ein])
    _box(page, fitz.Rect(left, 124, mid, 184), "c Employer's name, address, and ZIP code",
         [employer.name, employer.street, employer.city])
    _box(page, fitz.Rect(left, 184, mid, 244), "e Employee's name, address, and ZIP code",
         [employee.name, employee.street, employee.city])
    amounts = [
        ("1 Wages, tips, other compensation", "75250.00"),
        ("2 Federal income tax withheld", "9120.50"),
        ("3 Social security wages", "75250.00"),
        ("4 Social security tax withheld", "4665.50"),
        ("5 Medicare wages and tips", "75250.00"),
        ("6 Medicare tax withheld", "1091.13"),
    ]
    for n, (label, value) in enumerate(amounts):
        x0 = mid if n % 2 == 0 else half
        y0 = 94 + 30 * (n // 2)
        _box(page, fitz.Rect(x0, y0, x0 + (right - mid) / 2, y0 + 30), label, [value])
    page.insert_text((36, 262), "Copy B To Be Filed With Employee's FEDERAL Tax Return",
                     fontsize=8, fontname="helv")
    if hide_ssn:
        # The client's own black box over the SSN, a little larger than the digits.
        page.draw_rect(ssn_value + (-2, -2, 30, 2), color=(0, 0, 0), fill=(0, 0, 0), width=0)


def _int_page(doc: fitz.Document, recipient: Person, payer: Payer) -> None:
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    page.insert_text((36, 50), "Form 1099-INT  Interest Income  2025", fontsize=13,
                     fontname="hebo")
    page.insert_text((400, 50), "OMB No. 1545-0112", fontsize=8, fontname="helv")
    left, mid, right = 36, 306, 576
    half = (left + mid) / 2
    _box(page, fitz.Rect(left, 64, mid, 124),
         "PAYER'S name, street address, city or town, state, ZIP code",
         [payer.name, payer.street, payer.city])
    _box(page, fitz.Rect(left, 124, half, 154), "PAYER'S TIN", [payer.ein])
    _box(page, fitz.Rect(half, 124, mid, 154), "RECIPIENT'S TIN", [recipient.ssn])
    _box(page, fitz.Rect(left, 154, mid, 184), "RECIPIENT'S name", [recipient.name])
    _box(page, fitz.Rect(left, 184, mid, 214), "Street address (including apt. no.)",
         [recipient.street])
    _box(page, fitz.Rect(left, 214, mid, 244), "City or town, state or province, ZIP code",
         [recipient.city])
    amounts = [
        ("1 Interest income", "$ 1,234.56"),
        ("2 Early withdrawal penalty", "$ 0.00"),
        ("3 Interest on U.S. Savings Bonds and Treasury obligations", "$ 0.00"),
        ("4 Federal income tax withheld", "$ 0.00"),
    ]
    for n, (label, value) in enumerate(amounts):
        y0 = 64 + 45 * n
        _box(page, fitz.Rect(mid, y0, right, y0 + 45), label, [value])
    page.insert_text((36, 262), "Copy B For Recipient", fontsize=8, fontname="helv")


def _text_pdf(draw) -> bytes:
    doc = fitz.open()
    draw(doc)
    return doc.tobytes()


def _gray(page: fitz.Page, dpi: int) -> Image.Image:
    pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY, alpha=False)
    return Image.frombytes("L", (pix.width, pix.height), pix.samples)


def _image_pdf(images: list[Image.Image], fmt: str = "PNG") -> bytes:
    """Each image as a full Letter page: no text layer, as a scanner writes it."""
    out = fitz.open()
    for image in images:
        buf = io.BytesIO()
        image.save(buf, format=fmt)
        page = out.new_page(width=PAGE_W, height=PAGE_H)
        page.insert_image(page.rect, stream=buf.getvalue())
    return out.tobytes(garbage=3, deflate=True)


def _scan_pdf(draw) -> bytes:
    source = fitz.open()
    draw(source)
    return _image_pdf([_gray(page, SCAN_DPI) for page in source])


def _perspective_coeffs(dst: list[tuple[float, float]], src: list[tuple[float, float]]):
    """PIL PERSPECTIVE coefficients mapping output points ``dst`` to input ``src``."""
    rows, rhs = [], []
    for (x, y), (u, v) in zip(dst, src):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        rhs.extend([u, v])
    return np.linalg.solve(np.array(rows, float), np.array(rhs, float)).tolist()


def _phone_photo(draw, seed: int, degrees: float = 3.0) -> bytes:
    """A page photographed on a desk: a few degrees turned, keystoned, soft, noisy, JPEG."""
    source = fitz.open()
    draw(source)
    paper = _gray(source[0], PHOTO_DPI).convert("RGB")
    # Off-white paper under warm indoor light.
    paper = Image.blend(paper, Image.new("RGB", paper.size, (238, 232, 220)), 0.12)
    w, h = paper.size
    # Keystone: the top edge is farther from the camera than the bottom.
    inset = 0.025 * w
    coeffs = _perspective_coeffs(
        [(inset, 0), (w - inset, 0), (w, h), (0, h)], [(0, 0), (w, 0), (w, h), (0, h)]
    )
    paper = paper.transform((w, h), Image.Transform.PERSPECTIVE, coeffs,
                            Image.Resampling.BICUBIC, fillcolor=(150, 140, 125))
    paper = paper.rotate(degrees, resample=Image.Resampling.BICUBIC, expand=True,
                         fillcolor=(150, 140, 125))
    paper = paper.filter(ImageFilter.GaussianBlur(radius=0.8))
    rng = np.random.default_rng(seed)
    pixels = np.asarray(paper, dtype=np.float32)
    pixels += rng.normal(0.0, 4.0, pixels.shape)
    photo = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    # A phone writes no print DPI; the engine sizes the page itself (TAX-9096).
    photo.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _rotated_90(draw) -> bytes:
    """A scan stored sideways and shown upright through /Rotate 90 (TAX-13087)."""
    src = fitz.open(stream=_scan_pdf(draw), filetype="pdf")
    doc = fitz.open()
    page = doc.new_page(width=PAGE_H, height=PAGE_W)
    page.show_pdf_page(page.rect, src, 0, rotate=90)
    page.set_rotation(90)
    return doc.tobytes()


def _w2(doc: fitz.Document, **kw) -> None:
    _w2_page(doc, EMPLOYEE, EMPLOYER, **kw)


def _int(doc: fitz.Document) -> None:
    _int_page(doc, RECIPIENT, BANK)


W2_IDS = (EMPLOYEE.ssn, EMPLOYER.ein)
INT_IDS = (RECIPIENT.ssn, BANK.ein)
W2_EXPECTED = frozenset({("ssn", _last4(EMPLOYEE.ssn)), ("ein", _last4(EMPLOYER.ein))})
INT_EXPECTED = frozenset({("ssn", _last4(RECIPIENT.ssn)), ("ein", _last4(BANK.ein))})
W2_AMOUNTS = ("75250.00", "9120.50")
INT_AMOUNTS = ("1,234.56",)


# A photo of the 1099-INT: "OMB No. 1545-0112" ends a line right above "1
# Interest income", and the wrapped-number rule (_join_digit_lines) reads
# 1545-0112 + 1 as a 9-digit TIN. The form number is masked too: over-masking,
# never a leak, and no amount is lost (TAX-13795).
OMB_WRAP = (0, "tin", "1121")


def _single(name, data, media_type, form, *, needs_ocr=True, extra=()) -> GoldenDoc:
    ids, expected, kept = (
        (W2_IDS, W2_EXPECTED, W2_AMOUNTS) if form == "w2" else (INT_IDS, INT_EXPECTED, INT_AMOUNTS)
    )
    on_page = frozenset((0, kind, last4) for kind, last4 in expected) | frozenset(extra)
    return GoldenDoc(name, data, media_type, ids, on_page, kept, None, 1, needs_ocr)


def _w2_ssn_hidden_scan() -> GoldenDoc:
    return GoldenDoc(
        "w2_scan_ssn_hidden_by_client",
        _scan_pdf(lambda d: _w2(d, hide_ssn=True)),
        "application/pdf",
        # The SSN is under the client's box; the EIN is still printed.
        (EMPLOYEE.ssn, EMPLOYER.ein),
        frozenset({(0, "ein", _last4(EMPLOYER.ein))}),
        W2_AMOUNTS,
        "ssn",
        1,
        True,
    )


LONG_SCAN_PAGES = 56


def _long_scan_people(k: int) -> tuple[Person, Payer]:
    """A distinct fictional person and payer for page ``k`` of the long scan."""
    person = Person(f"Taylor Sample {k}", f"{100 + k} Fictional Ave", "Springfield IL 62704",
                    f"9{10 + k:02d}-{20 + k:02d}-{4000 + k:04d}")
    payer = Payer(f"Example Payer {k} LLC", "1 Main Street", "Austin TX 78701",
                  f"00-{3000000 + k * 101:07d}")
    return person, payer


def _long_scan() -> GoldenDoc:
    """A client's year of paper in one 56-page scan: W-2 and 1099-INT pages alternate."""
    source = fitz.open()
    ids: list[str] = []
    expected: set[tuple[int, str, str]] = set()
    for k in range(LONG_SCAN_PAGES):
        person, payer = _long_scan_people(k)
        if k % 2 == 0:
            _w2_page(source, person, payer)
        else:
            _int_page(source, person, payer)
        ids.extend((person.ssn, payer.ein))
        expected.update({(k, "ssn", _last4(person.ssn)), (k, "ein", _last4(payer.ein))})
    data = _image_pdf([_gray(page, SCAN_DPI) for page in source])
    return GoldenDoc("long_scan_56_pages", data, "application/pdf", tuple(ids),
                     frozenset(expected), ("75250.00", "1,234.56"), None, LONG_SCAN_PAGES, True)


_BUILDERS = {
    "w2_text": lambda: _single("w2_text", _text_pdf(_w2), "application/pdf", "w2",
                               needs_ocr=False),
    "1099int_text": lambda: _single("1099int_text", _text_pdf(_int), "application/pdf",
                                    "1099int", needs_ocr=False),
    "w2_scan": lambda: _single("w2_scan", _scan_pdf(_w2), "application/pdf", "w2"),
    "1099int_scan": lambda: _single("1099int_scan", _scan_pdf(_int), "application/pdf",
                                    "1099int"),
    "w2_phone_photo": lambda: _single("w2_phone_photo", _phone_photo(_w2, seed=2),
                                      "image/jpeg", "w2"),
    "1099int_phone_photo": lambda: _single("1099int_phone_photo", _phone_photo(_int, seed=99),
                                           "image/jpeg", "1099int", extra=[OMB_WRAP]),
    # The same photo turned further, either way (TAX-13795).
    "w2_phone_photo_7deg": lambda: _single(
        "w2_phone_photo_7deg", _phone_photo(_w2, seed=2, degrees=7.0), "image/jpeg", "w2"),
    "1099int_phone_photo_7deg": lambda: _single(
        "1099int_phone_photo_7deg", _phone_photo(_int, seed=99, degrees=7.0), "image/jpeg",
        "1099int", extra=[OMB_WRAP]),
    "w2_phone_photo_minus5deg": lambda: _single(
        "w2_phone_photo_minus5deg", _phone_photo(_w2, seed=2, degrees=-5.0), "image/jpeg", "w2"),
    "1099int_phone_photo_minus5deg": lambda: _single(
        "1099int_phone_photo_minus5deg", _phone_photo(_int, seed=99, degrees=-5.0), "image/jpeg",
        "1099int"),
    "w2_scan_rotate90": lambda: _single("w2_scan_rotate90", _rotated_90(_w2),
                                        "application/pdf", "w2"),
    "1099int_scan_rotate90": lambda: _single("1099int_scan_rotate90", _rotated_90(_int),
                                             "application/pdf", "1099int"),
    "w2_scan_ssn_hidden_by_client": _w2_ssn_hidden_scan,
    "long_scan_56_pages": _long_scan,
}

CASES = tuple(_BUILDERS)


@lru_cache(maxsize=None)
def build(name: str) -> GoldenDoc:
    return _BUILDERS[name]()
