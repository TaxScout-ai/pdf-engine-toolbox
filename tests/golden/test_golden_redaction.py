"""Golden set: fictional documents through the real redaction (TAX-13105).

Unit tests elsewhere hand-build OCR words, so they never see what RapidOCR
really reads (it turns "social security number" into "social securitynumber",
TAX-13063). Here each document goes through ``redact_identifiers``, the
function the /redact/identifiers endpoint runs, with the real OCR, and the
redacted output is read again to prove no identifier is left.
"""

import re

import fitz
import pytest

from app.services import identifier_redaction as ir
from app.services.client_hidden_regions import LIKELY_HIDDEN_SCORE
from tests.golden.documents import CASES, GoldenDoc, build


def _marks(name: str) -> list:
    doc_needs_ocr = name not in ("w2_text", "1099int_text")
    marks = [pytest.mark.real_ocr] if doc_needs_ocr else []
    # OCR misses the "PAYER'S TIN" label on this photo, so the page refuses:
    # the right answer for print nobody read. strict: the day OCR reads it,
    # CI says so and the mark goes (TAX-13795).
    if name == "1099int_phone_photo_minus5deg":
        marks.append(pytest.mark.xfail(
            reason="TAX-13795: OCR misses a label", strict=True,
            raises=pytest.fail.Exception))
    if name.startswith("long_scan"):
        marks.append(pytest.mark.slow)
    return marks


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def _read_back(doc: GoldenDoc, pdf: bytes) -> dict[int, str]:
    """What a reader of the redacted PDF sees per page: its text layer, plus
    what the real OCR reads off the page images for a document that needed OCR."""
    out = fitz.open(stream=pdf, filetype="pdf")
    text = {i: page.get_text() for i, page in enumerate(out)}
    if doc.needs_ocr:
        words = ir.rapid_ocr_words(pdf, list(range(len(out))))
        for i, page_words in words.items():
            text[i] += " " + " ".join(w.text for w in page_words)
    return text


@pytest.mark.parametrize("name", [pytest.param(n, marks=_marks(n)) for n in CASES])
def test_golden_document_is_redacted(name: str):
    doc = build(name)

    try:
        result = ir.redact_identifiers(doc.data, doc.media_type)
    except ir.RedactionIncompleteError as e:
        # The endpoint would answer with the masked-text fallback (TAX-9543).
        pytest.fail(f"{name}: redaction refused, the text fallback would run: {e}")

    reported = {(r["page"], r["kind"], r["last4"]) for r in result["redactions"]}
    assert reported == doc.expected_redactions, result["redactions"]
    source = "ocr" if doc.needs_ocr else "text_layer"
    assert {r["source"] for r in result["redactions"]} == {source}
    assert result["ocr_pages"] == (list(range(doc.pages)) if doc.needs_ocr else [])

    likely = [r for r in result["client_hidden_regions"] if r["score"] >= LIKELY_HIDDEN_SCORE]
    assert [r["near_label"] for r in likely] == ([doc.hidden_label] if doc.hidden_label else [])
    assert result["client_hidden_page_count"] == doc.pages

    pages = _read_back(doc, result["pdf_bytes"])
    assert len(pages) == doc.pages
    for i, text in pages.items():
        for identifier in doc.identifiers:
            assert _digits(identifier) not in _digits(text), f"page {i}: {identifier} readable"
    everything = _digits(" ".join(pages.values()))
    for amount in doc.kept_amounts:
        assert _digits(amount) in everything, f"{amount} no longer readable"
