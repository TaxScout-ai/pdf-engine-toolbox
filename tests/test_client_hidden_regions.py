"""TAX-12809: areas the client blacked out themselves are reported before we mask.

Synthetic pages only, drawn in the test (area 9xx SSNs are never issued).
"""

from __future__ import annotations

import asyncio
import base64
import re
import time

import fitz
import pytest
from fastapi import BackgroundTasks
from structlog.testing import capture_logs

from app.models.requests import RedactIdentifiersRequest
from app.services import cache_service
from app.services import client_hidden_regions as chr_
from app.services import identifier_redaction as ir
from app.services.client_hidden_regions import (
    LIKELY_HIDDEN_SCORE,
    detect_client_hidden_regions,
)

SSN_LABEL = "a Employee's social security number"


def _page() -> tuple[fitz.Document, fitz.Page]:
    doc = fitz.open()
    return doc, doc.new_page(width=612, height=792)


def _label(page: fitz.Page, text: str, at: tuple[float, float] = (72, 100)) -> fitz.Rect:
    page.insert_text(at, text, fontsize=10, fontname="helv")
    words = [fitz.Rect(w[:4]) for w in page.get_text("words")]
    return fitz.Rect(words[0]).include_rect(words[-1]) if words else fitz.Rect()


def _fill(page: fitz.Page, rect: fitz.Rect) -> None:
    page.draw_rect(rect, color=(0, 0, 0), fill=(0, 0, 0), width=0)


def _likely(regions: list[dict]) -> list[dict]:
    return [r for r in regions if r["score"] >= LIKELY_HIDDEN_SCORE]


def test_a_black_box_right_of_an_ssn_label_is_likely_hidden_by_the_client():
    doc, page = _page()
    label = _label(page, SSN_LABEL)
    box = fitz.Rect(label.x1 + 10, label.y0 - 2, label.x1 + 110, label.y1 + 2)
    _fill(page, box)

    regions = detect_client_hidden_regions(doc)

    assert len(regions) == 1
    region = regions[0]
    assert region["page"] == 0
    assert region["score"] >= LIKELY_HIDDEN_SCORE
    assert region["near_label"] == "ssn"
    assert fitz.Rect(region["bbox"]).intersects(box)
    # Only the label category leaves the module: no words, no digits.
    assert set(region) == {"page", "bbox", "score", "near_label"}


def test_a_black_box_under_a_name_label_is_likely_hidden_by_the_client():
    doc, page = _page()
    label = _label(page, "e Employee's first name and initial")
    _fill(page, fitz.Rect(label.x0, label.y1 + 6, label.x0 + 140, label.y1 + 20))

    regions = _likely(detect_client_hidden_regions(doc))

    assert [r["near_label"] for r in regions] == ["name"]


def test_a_clean_w2_with_a_printed_truncated_number_has_no_hidden_region():
    doc, page = _page()
    _label(page, SSN_LABEL)
    page.insert_text((72, 118), "XXX-XX-1234", fontsize=10, fontname="helv")
    _label(page, "b Employer identification number (EIN) 00-1234567", at=(72, 150))
    page.draw_rect(fitz.Rect(60, 85, 400, 125), color=(0, 0, 0), width=0.8)  # box outline

    assert _likely(detect_client_hidden_regions(doc)) == []


def test_a_logo_far_from_any_label_is_not_likely_hidden():
    doc, page = _page()
    _label(page, SSN_LABEL, at=(72, 400))
    _fill(page, fitz.Rect(470, 30, 580, 60))  # a dark bar in the corner
    _fill(page, fitz.Rect(30, 30, 70, 70))  # a square logo
    page.draw_circle((540, 740), 25, color=(0, 0, 0), fill=(0, 0, 0))  # a round logo

    regions = detect_client_hidden_regions(doc)

    assert _likely(regions) == []
    # The bar is still reported as a solid shape, without a label.
    assert all(r["near_label"] is None and r["score"] <= 0.5 for r in regions)


def test_a_thin_table_rule_next_to_a_label_is_not_a_region():
    doc, page = _page()
    label = _label(page, SSN_LABEL)
    _fill(page, fitz.Rect(label.x1 + 10, label.y1 - 3, label.x1 + 300, label.y1))  # 3 pt

    assert detect_client_hidden_regions(doc) == []


def test_a_large_dark_area_is_not_a_field():
    doc, page = _page()
    label = _label(page, SSN_LABEL)
    _fill(page, fitz.Rect(label.x1 + 10, label.y0, label.x1 + 150, label.y0 + 80))  # too tall

    assert detect_client_hidden_regions(doc) == []


def test_ocr_words_supply_the_label_on_a_page_without_text():
    doc, page = _page()
    _fill(page, fitz.Rect(250, 95, 360, 110))
    words = {0: [ir.Word("SSN", fitz.Rect(200, 96, 230, 108))]}

    assert detect_client_hidden_regions(doc)[0]["near_label"] is None
    regions = detect_client_hidden_regions(doc, words)
    assert [(r["near_label"], r["score"] >= LIKELY_HIDDEN_SCORE) for r in regions] == [
        ("ssn", True)
    ]


@pytest.mark.parametrize(
    ("words", "label"),
    [
        # RapidOCR on a scanned W-2 (TAX-13063): the space before "number" is
        # lost, and "nameAlex" runs a label into its value.
        (["a", "Employee's", "social", "securitynumber"], "ssn"),
        (["a", "Employee's", "socialsecurity", "number"], "ssn"),
        (["b", "Employer", "identificationnumber", "(EIN)"], "ein"),
        (["PAYER'S", "TINnumber"], "tin"),
        (["RECIPIENT'S", "identificationnumber"], "tin"),
        (["e", "Employee's", "nameAlex"], "name"),
    ],
)
def test_ocr_labels_with_a_lost_space_still_name_the_field(words, label):
    doc, page = _page()
    _fill(page, fitz.Rect(53, 101, 249, 125))
    x, row = 51.0, []
    for text in words:
        row.append(ir.Word(text, fitz.Rect(x, 82, x + 8 * len(text), 97)))
        x += 8 * len(text) + 4

    regions = detect_client_hidden_regions(doc, {0: row})

    assert [(r["near_label"], r["score"] >= LIKELY_HIDDEN_SCORE) for r in regions] == [
        (label, True)
    ]


@pytest.mark.parametrize(
    "text",
    ["Named insured", "nameplate", "Social securityville", "Identification numeral"],
)
def test_words_that_only_start_like_a_label_are_not_one(text):
    doc, page = _page()
    _fill(page, fitz.Rect(53, 101, 249, 125))
    row = [ir.Word(text, fitz.Rect(51, 82, 51 + 8 * len(text), 97))]

    assert [r["near_label"] for r in detect_client_hidden_regions(doc, {0: row})] == [None]


def test_a_scan_turned_upright_by_rotate_is_read_as_shown():
    # A page stored sideways and shown upright through /Rotate 90.
    src, upright = _page()
    label = _label(upright, SSN_LABEL)
    box = fitz.Rect(label.x1 + 10, label.y0 - 2, label.x1 + 110, label.y1 + 2)
    _fill(upright, box)
    doc = fitz.open()
    page = doc.new_page(width=792, height=612)
    page.show_pdf_page(page.rect, src, 0, rotate=90)
    page.set_rotation(90)

    regions = detect_client_hidden_regions(doc)

    assert [r["near_label"] for r in regions] == ["ssn"]
    assert regions[0]["score"] >= LIKELY_HIDDEN_SCORE
    # Reported in unrotated points, the frame of the text layer.
    assert fitz.Rect(regions[0]["bbox"]).intersects(box * page.derotation_matrix)


def test_redaction_does_not_count_its_own_boxes():
    doc, page = _page()
    _label(page, f"{SSN_LABEL} 912-34-5678")
    _label(page, "c Employer's name Northwind Traders", at=(72, 130))

    result = ir.redact_identifiers(doc.tobytes(), ocr=lambda *_: {})

    assert [r["kind"] for r in result["redactions"]] == ["ssn"]
    assert result["client_hidden_regions"] == []
    # Our box is in the output; run on it, the detector would see it.
    redacted = fitz.open(stream=result["pdf_bytes"], filetype="pdf")
    assert _likely(detect_client_hidden_regions(redacted)) != []


def test_redaction_reports_a_client_fill_and_passes_ocr_words():
    doc, page = _page()
    label = _label(page, SSN_LABEL)
    _fill(page, fitz.Rect(label.x1 + 10, label.y0 - 2, label.x1 + 110, label.y1 + 2))
    page.insert_text((72, 160), "Wages tips other compensation 75250.00 Austin TX",
                     fontsize=10, fontname="helv")

    result = ir.redact_identifiers(doc.tobytes(), ocr=lambda *_: {})

    assert result["redactions"] == []
    assert [r["near_label"] for r in _likely(result["client_hidden_regions"])] == ["ssn"]


def test_a_detector_failure_never_fails_the_redaction(monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError("render failed")

    monkeypatch.setattr(chr_, "detect_client_hidden", boom)
    doc, page = _page()
    _label(page, f"{SSN_LABEL} 912-34-5678")

    result = ir.redact_identifiers(doc.tobytes(), ocr=lambda *_: {})

    assert result["client_hidden_regions"] == []
    assert result["client_hidden_pages_checked"] == 0
    assert result["client_hidden_page_count"] == 1
    assert [r["kind"] for r in result["redactions"]] == ["ssn"]


def test_the_payloads_carry_the_regions(monkeypatch):
    from app.routes import redact as route

    region = {"page": 0, "bbox": [1.0, 2.0, 3.0, 4.0], "score": 1.0, "near_label": "ssn"}
    payload = route._redaction_payload({
        "pdf_bytes": b"%PDF", "redactions": [], "ocr_pages": [],
        "client_hidden_regions": [region],
        "client_hidden_pages_checked": 30, "client_hidden_page_count": 31,
    })
    assert payload["client_hidden_regions"] == [region]
    assert payload["client_hidden_pages_checked"] == 30
    assert payload["client_hidden_page_count"] == 31
    # A result cached before TAX-12809 has no key; the payload still does.
    old = route._redaction_payload({"pdf_bytes": b"%PDF", "redactions": [], "ocr_pages": []})
    assert old["client_hidden_regions"] == []
    assert old["client_hidden_pages_checked"] == 0

    doc, page = _page()
    label = _label(page, SSN_LABEL)
    _fill(page, fitz.Rect(label.x1 + 10, label.y0 - 2, label.x1 + 110, label.y1 + 2))
    monkeypatch.setattr(route.identifier_redaction, "masked_text_pages", lambda *_: [])
    fallback = route._text_fallback_payload(doc.tobytes(), "application/pdf", "refused")
    assert [r["near_label"] for r in fallback["client_hidden_regions"]] == ["ssn"]
    assert fallback["client_hidden_pages_checked"] == 1
    assert fallback["client_hidden_page_count"] == 1
    broken = route._text_fallback_payload(b"not a pdf", "application/pdf", "x")
    assert broken["client_hidden_regions"] == []
    assert broken["client_hidden_pages_checked"] == 0


# TAX-12976: the detector reports how much of the document it read.


def _blank_doc(pages: int) -> fitz.Document:
    doc = fitz.open()
    for _ in range(pages):
        doc.new_page(width=612, height=792)
    return doc


def _skips(logs: list[dict]) -> list[dict]:
    return [e for e in logs if e["event"] == "client_hidden_regions_pages_skipped"]


def test_a_document_past_the_page_cap_reports_the_pages_it_read(monkeypatch):
    monkeypatch.setattr(chr_, "_BUDGET_S", 600.0)  # the cap, not the clock
    doc = _blank_doc(chr_._MAX_PAGES + 1)

    with capture_logs() as logs:
        report = chr_.detect_client_hidden(doc)

    assert report["pages_checked"] == 30
    assert report["page_count"] == 31
    [skip] = _skips(logs)
    # Counts only, never text from the pages.
    assert {k: v for k, v in skip.items() if k != "log_level"} == {
        "event": "client_hidden_regions_pages_skipped", "pages_checked": 30, "page_count": 31,
    }


def test_a_short_document_is_read_whole_and_logs_no_skip():
    doc, page = _page()
    label = _label(page, SSN_LABEL)
    _fill(page, fitz.Rect(label.x1 + 10, label.y0 - 2, label.x1 + 110, label.y1 + 2))
    doc.new_page(width=612, height=792)

    with capture_logs() as logs:
        report = chr_.detect_client_hidden(doc)

    assert report["pages_checked"] == report["page_count"] == 2
    assert [r["near_label"] for r in report["regions"]] == ["ssn"]
    assert _skips(logs) == []
    # The list form is the same regions.
    assert detect_client_hidden_regions(doc) == report["regions"]


def test_a_spent_time_budget_reports_the_pages_it_read(monkeypatch):
    monkeypatch.setattr(chr_, "_BUDGET_S", -1.0)
    doc = _blank_doc(3)

    with capture_logs() as logs:
        report = chr_.detect_client_hidden(doc)

    assert (report["pages_checked"], report["page_count"]) == (0, 3)
    assert len(_skips(logs)) == 1


# One /ID element: a hex string <…> or a literal string (…). MuPDF writes the
# second, random element as a literal about once in a hundred saves, which
# made the byte compare below flaky (TAX-14396).
_ID_PART = rb"(?:<[0-9A-Fa-f]*>|\((?:\\.|[^\\)])*\))"


def _without_id(pdf: bytes) -> bytes:
    """The PDF bytes without the trailer /ID, which is new on every save."""
    return re.sub(rb"/ID\s*\[\s*" + _ID_PART + rb"\s*" + _ID_PART + rb"\s*\]", b"", pdf)


def test_without_id_takes_both_forms_mupdf_writes():
    hex_id = b"/ID[<C38E><1B00A6>]"
    literal_id = b"/ID[<C38E>({C\\2169@Z\\306Bd\\)kx/Z)]"
    assert _without_id(b"<<" + hex_id + b">>") == _without_id(b"<<" + literal_id + b">>") == b"<<>>"


def _no_detection(monkeypatch) -> None:
    def called(*_a, **_k):
        raise AssertionError("the detector ran with detect_client_hidden=False")

    monkeypatch.setattr(chr_, "detect_client_hidden", called)
    monkeypatch.setattr(chr_, "_solid_boxes", called)


def test_redaction_without_detection_runs_no_detector_and_masks_the_same(monkeypatch):
    doc, page = _page()
    label = _label(page, f"{SSN_LABEL} 912-34-5678")
    _fill(page, fitz.Rect(label.x1 + 10, label.y0 - 2, label.x1 + 110, label.y1 + 2))
    data = doc.tobytes()
    detected = ir.redact_identifiers(data, ocr=lambda *_: {})
    _no_detection(monkeypatch)

    skipped = ir.redact_identifiers(data, ocr=lambda *_: {}, detect_client_hidden=False)

    assert skipped["client_hidden_regions"] == []
    assert skipped["client_hidden_pages_checked"] == 0
    assert skipped["client_hidden_page_count"] == 1
    assert detected["client_hidden_pages_checked"] == 1
    # The redaction itself does not change.
    assert _without_id(skipped["pdf_bytes"]) == _without_id(detected["pdf_bytes"])
    for key in ("redactions", "masked_references", "ocr_pages"):
        assert skipped[key] == detected[key]


def test_the_text_fallback_without_detection_runs_no_detector(monkeypatch):
    from app.routes import redact as route

    _no_detection(monkeypatch)
    monkeypatch.setattr(route.identifier_redaction, "masked_text_pages", lambda *_: [])
    doc, page = _page()
    label = _label(page, SSN_LABEL)
    _fill(page, fitz.Rect(label.x1 + 10, label.y0 - 2, label.x1 + 110, label.y1 + 2))

    fallback = route._text_fallback_payload(doc.tobytes(), "application/pdf", "refused", False)

    assert fallback["client_hidden_regions"] == []
    assert fallback["client_hidden_pages_checked"] == 0
    assert fallback["client_hidden_page_count"] == 1


def _sync_post(data: bytes, **fields) -> dict:
    from app.routes import redact as route

    request = RedactIdentifiersRequest(content_base64=base64.b64encode(data).decode(), **fields)
    return asyncio.run(route.redact_identifiers(request, BackgroundTasks()))


@pytest.fixture
def memory_cache(monkeypatch):
    store: dict[str, dict] = {}

    def get(source_hash, operation, params=None):
        return store.get(cache_service._cache_key(source_hash, operation, params))

    def put(source_hash, operation, payload, params=None, ttl=None):
        store[cache_service._cache_key(source_hash, operation, params)] = payload

    monkeypatch.setattr(cache_service, "get_cached", get)
    monkeypatch.setattr(cache_service, "put_cached", put)
    return store


def test_a_cached_result_never_crosses_the_detection_flag(monkeypatch, memory_cache):
    doc, page = _page()
    label = _label(page, SSN_LABEL)
    _fill(page, fitz.Rect(label.x1 + 10, label.y0 - 2, label.x1 + 110, label.y1 + 2))
    page.insert_text((72, 160), "Wages tips other compensation 75250.00 Austin TX",
                     fontsize=10, fontname="helv")
    data = doc.tobytes()

    # The default request: detection on, under the cache key it always had.
    detected = _sync_post(data)["data"]
    assert [r["near_label"] for r in _likely(detected["client_hidden_regions"])] == ["ssn"]
    assert detected["client_hidden_pages_checked"] == detected["client_hidden_page_count"] == 1
    source_hash = cache_service.content_hash(data)
    assert list(memory_cache) == [cache_service._cache_key(
        source_hash, "redact_identifiers", {"media_type": "application/pdf"}
    )]

    # Without detection: not served the cached detected result, detector not run.
    _no_detection(monkeypatch)
    skipped = _sync_post(data, detect_client_hidden=False)
    assert skipped["data"]["client_hidden_regions"] == []
    assert skipped["data"]["client_hidden_pages_checked"] == 0
    assert _without_id(base64.b64decode(skipped["data"]["pdf_base64"])) == _without_id(
        base64.b64decode(detected["pdf_base64"])
    )
    assert skipped["data"]["redactions"] == detected["redactions"]
    assert len(memory_cache) == 2

    # Each flag is now answered from its own entry.
    assert _sync_post(data)["data"] == detected
    assert _sync_post(data, detect_client_hidden=False)["data"] == skipped["data"]


@pytest.mark.parametrize("pages", [5])
def test_detection_is_cheap_per_page(pages):
    doc = fitz.open()
    for _ in range(pages):
        page = doc.new_page(width=612, height=792)
        for n in range(30):
            page.insert_text((72, 60 + 22 * n), f"{SSN_LABEL} line {n} wages and tips",
                             fontsize=10, fontname="helv")
        _fill(page, fitz.Rect(300, 50, 400, 64))
    detect_client_hidden_regions(doc)  # warm-up
    start = time.perf_counter()
    detect_client_hidden_regions(doc)
    per_page_ms = (time.perf_counter() - start) * 1000 / pages
    print(f"client_hidden_regions: {per_page_ms:.1f} ms per page")
    assert per_page_ms < 50


def test_a_page_of_many_solid_marks_is_bounded():
    """AppSec review of #44: a crafted page of hundreds of field-shaped boxes
    next to labels yields at most _MAX_REGIONS regions, quickly."""
    import time

    from app.services import client_hidden_regions as chr_mod

    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    for row in range(40):
        y = 20 + row * 19
        page.insert_text((20, y + 10), "SSN", fontsize=8)
        for col in range(5):
            x = 60 + col * 105
            page.draw_rect(fitz.Rect(x, y, x + 90, y + 12), color=(0, 0, 0), fill=(0, 0, 0))
    started = time.monotonic()
    regions = chr_mod.detect_client_hidden_regions(doc)
    assert len(regions) <= chr_mod._MAX_REGIONS
    assert time.monotonic() - started < chr_mod._BUDGET_S + 2
    scores = [r["score"] for r in regions]
    assert scores == sorted(scores, reverse=True)
