"""TAX-4858: identifiers are blacked out before a document reaches a model."""

import re

import fitz
import pytest

from app.services import identifier_redaction as ir

# Synthetic identifiers only: SSA never issues area 9xx as SSNs; EIN prefix 00 is unassigned.
SSN = "912-34-5678"
EIN = "00-1234567"
IDENTIFIERS = (SSN, EIN, "923456789")


def _w2_page(doc: fitz.Document) -> fitz.Page:
    page = doc.new_page(width=612, height=792)
    lines = [
        f"a Employee's social security number {SSN}",
        f"b Employer identification number (EIN) {EIN}",
        "c Employer's name Northwind Traders, Austin TX 78701-1234",
        "1 Wages, tips, other compensation 75250.00",
        "Phone 512-555-0100 Routing 021000021",
        "RECIPIENT'S TIN 923456789",
    ]
    for n, line in enumerate(lines):
        page.insert_text((72, 100 + 30 * n), line, fontsize=11, fontname="helv")
    return page


def _digital_w2() -> bytes:
    doc = fitz.open()
    _w2_page(doc)
    return doc.tobytes()


def _scanned_w2() -> tuple[bytes, dict[str, fitz.Rect]]:
    """A page that is only an image of the W-2, plus where each word sits."""
    source = fitz.open()
    page = _w2_page(source)
    positions = {w[4]: fitz.Rect(w[:4]) for w in page.get_text("words")}
    words = [(w[4], fitz.Rect(w[:4])) for w in page.get_text("words")]
    pix = page.get_pixmap(dpi=150)
    scan = fitz.open()
    scan_page = scan.new_page(width=612, height=792)
    scan_page.insert_image(scan_page.rect, stream=pix.tobytes("png"))
    return scan.tobytes(), positions | {"__words__": words}


def _pixel_reading_ocr(words: list[tuple[str, fitz.Rect]]):
    """A stand-in for PaddleOCR that reads, character by character, what is not blacked out.

    Glyph ink is dark too, so a character counts as blacked out only when its
    whole cell, sampled across the line's height band, is black. A page turned
    a half turn is read as the same words, each where it then stands.
    """

    def ocr(pdf_bytes: bytes, pages: list[int]) -> dict[int, list[ir.Word]]:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        out: dict[int, list[ir.Word]] = {}
        for i in pages:
            pix = doc[i].get_pixmap(dpi=144)
            scale = 2
            readable = []
            turned = doc[i].rotation == 180
            if turned:
                doc[i].set_rotation(0)
                pix = doc[i].get_pixmap(dpi=144)
            for text, rect in words:
                cell = rect.width / len(text)
                visible = ""
                for n, ch in enumerate(text):
                    x0 = int((rect.x0 + cell * n) * scale) + 1
                    x1 = int((rect.x0 + cell * (n + 1)) * scale) - 1
                    y = int((rect.y0 + rect.y1) / 2 * scale)
                    xs = range(x0, max(x0 + 1, x1))
                    black = all(
                        max(pix.pixel(min(x, pix.width - 1), min(y, pix.height - 1))[:3]) < 20
                        for x in xs
                    )
                    if not black:
                        visible += ch
                if visible:
                    readable.append(ir.Word(
                        visible, ir._half_turned(rect, doc[i]) if turned else rect))
            out[i] = readable
        return out

    return ocr


def test_digital_pdf_loses_every_identifier_and_keeps_other_numbers():
    result = ir.redact_identifiers(
        _digital_w2(), ocr=lambda *_: pytest.fail("no OCR for a text page")
    )
    text = fitz.open(stream=result["pdf_bytes"], filetype="pdf")[0].get_text()
    assert SSN not in text and EIN not in text and "923456789" not in text
    # Everything but the last four digits is gone; the last four stay for the model.
    assert "912-34" not in text and "00-123" not in text and "92345" not in text
    assert "5678" in text and "4567" in text and "6789" in text
    assert "78701-1234" in text and "512-555-0100" in text and "021000021" in text
    assert "75250.00" in text
    assert sorted((r["kind"], r["last4"], r["source"]) for r in result["redactions"]) == [
        ("ein", "4567", "text_layer"),
        ("ssn", "5678", "text_layer"),
        ("tin", "6789", "text_layer"),
    ]
    assert result["ocr_pages"] == []


def test_identifier_split_across_words_is_found():
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 100), "SSN", fontsize=11)
    page.insert_text((110, 100), "912", fontsize=11)
    page.insert_text((140, 100), "34", fontsize=11)
    page.insert_text((165, 100), "5678", fontsize=11)
    page.insert_text((72, 140), "filler text for a usable text layer, " * 3, fontsize=8)
    result = ir.redact_identifiers(doc.tobytes(), ocr=lambda *_: {})
    words = [
        w[4] for w in fitz.open(stream=result["pdf_bytes"], filetype="pdf")[0].get_text("words")
    ]
    assert words[0] == "SSN"
    assert "912" not in words and "34" not in words and "5678" in words


def test_scanned_page_is_redacted_from_ocr_boxes_and_checked_by_ocr():
    scan, positions = _scanned_w2()
    ocr = _pixel_reading_ocr(positions["__words__"])
    result = ir.redact_identifiers(scan, ocr=ocr)
    assert result["ocr_pages"] == [0]
    # TAX-6876: on OCR'd pages any nine-digit run is identifier-shaped (an SSN
    # read without its label or dashes looks the same), so the routing number
    # loses its first five digits too. Text layers keep it (test above).
    assert {r["last4"] for r in result["redactions"]} == {"5678", "4567", "6789", "0021"}
    assert all(r["source"] == "ocr" for r in result["redactions"])
    # The same reader now sees no identifier on the outgoing page.
    after = ocr(result["pdf_bytes"], [0])[0]
    seen = " ".join(w.text for w in after)
    assert not any(identifier in seen for identifier in IDENTIFIERS), seen
    assert "912-34" not in seen and "00-123" not in seen
    assert "021000021" not in seen
    assert "75250.00" in [w.text for w in after]  # amounts stay readable
    assert "78701-1234" in seen and "512-555-0100" in seen  # ZIP+4 and phone too


def test_a_photo_is_converted_and_redacted():
    scan, positions = _scanned_w2()
    png = fitz.open(stream=scan, filetype="pdf")[0].get_pixmap(dpi=72).tobytes("png")
    result = ir.redact_identifiers(png, "image/png", ocr=_pixel_reading_ocr(positions["__words__"]))
    assert fitz.open(stream=result["pdf_bytes"], filetype="pdf").page_count == 1
    assert {r["last4"] for r in result["redactions"]} == {"5678", "4567", "6789", "0021"}


def test_fails_closed_when_an_identifier_survives(monkeypatch):
    """Deliberate breakage: redaction that removes nothing must raise, never return."""
    monkeypatch.setattr(fitz.Page, "apply_redactions", lambda self, **_: None)
    with pytest.raises(ir.RedactionIncompleteError):
        ir.redact_identifiers(_digital_w2(), ocr=lambda *_: {})
    scan, positions = _scanned_w2()
    with pytest.raises(ir.RedactionIncompleteError):
        ir.redact_identifiers(scan, ocr=_pixel_reading_ocr(positions["__words__"]))


def _rapid_models_present() -> bool:
    from pathlib import Path

    from app.config import settings
    from app.services.rapid_ocr_models import MODEL_HASHES, valid_model

    root = Path(settings.rapidocr_model_dir)
    return all(valid_model(root / name, digest) for name, digest in MODEL_HASHES.items())


@pytest.mark.skipif(not _rapid_models_present(), reason="RapidOCR models not provisioned")
def test_real_rapid_ocr_reads_no_identifier_on_the_redacted_scan():
    scan, _ = _scanned_w2()
    result = ir.redact_identifiers(scan)
    after = ir.rapid_ocr_words(result["pdf_bytes"], [0])[0]
    joined = " ".join(w.text for w in after)
    digits = re.sub(r"\D", "", joined)
    for identifier in IDENTIFIERS:
        assert re.sub(r"\D", "", identifier) not in digits, joined
    assert "75250" in joined
    # The last four digits stay readable for the model.
    assert "5678" in digits and "4567" in digits


def _rapid_models_provisioned() -> bool:
    from app.services import rapid_ocr

    try:
        rapid_ocr.validate_runtime()
    except Exception:
        return False
    return True


@pytest.mark.skipif(not _rapid_models_provisioned(), reason="RapidOCR models not provisioned")
def test_real_rapid_ocr_reads_no_identifier_on_the_redacted_scan():
    """The default backend: Rapid word boxes drive the redaction and its check."""
    scan, _ = _scanned_w2()
    result = ir.redact_identifiers(scan)
    assert {r["source"] for r in result["redactions"]} == {"ocr"}
    after = ir.rapid_ocr_words(result["pdf_bytes"], [0])[0]
    joined = " ".join(w.text for w in after)
    digits = re.sub(r"\D", "", joined)
    for identifier in IDENTIFIERS:
        assert re.sub(r"\D", "", identifier) not in digits, joined
    assert "75250" in joined
    assert "5678" in digits and "4567" in digits


def test_image_heavy_page_with_a_text_layer_is_still_ocred():
    """A scanner app's text layer over a photo: the photo may show what the text omits."""
    scan, _ = _scanned_w2()
    doc = fitz.open(stream=scan, filetype="pdf")
    doc[0].insert_text(
        (72, 760), "Scanned with a phone app; text layer without the identifiers " * 2, fontsize=6
    )
    assert ir.has_usable_text_layer(doc[0])
    assert ir.needs_ocr(doc[0])
    assert not ir.needs_ocr(fitz.open(stream=_digital_w2(), filetype="pdf")[0])


def test_route_redacts_a_digital_pdf_synchronously(client, auth_headers):
    import base64
    import json

    body = json.dumps(
        {
            "content_base64": base64.b64encode(_digital_w2()).decode(),
            "media_type": "application/pdf",
        }
    )
    response = client.post(
        "/redact/identifiers",
        content=body,
        headers=auth_headers("POST", "/redact/identifiers", body),
    )
    assert response.status_code == 200, response.text
    data = response.json()["data"]
    out = fitz.open(stream=base64.b64decode(data["pdf_base64"]), filetype="pdf")[0].get_text()
    assert SSN not in out and EIN not in out
    assert {r["last4"] for r in data["redactions"]} == {"5678", "4567", "6789"}


def test_route_queues_a_scan_as_a_task(client, auth_headers, monkeypatch):
    import base64
    import json

    from app.routes import redact as route

    queued = []
    monkeypatch.setattr(route, "_run_identifier_redaction", lambda *args: queued.append(args))
    scan, _ = _scanned_w2()
    body = json.dumps(
        {"content_base64": base64.b64encode(scan).decode(), "media_type": "application/pdf"}
    )
    response = client.post(
        "/redact/identifiers",
        content=body,
        headers=auth_headers("POST", "/redact/identifiers", body),
    )
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "pending"
    assert len(queued) == 1


def test_route_refuses_invalid_base64(client, auth_headers):
    import json

    body = json.dumps({"content_base64": "not base64!!", "media_type": "application/pdf"})
    response = client.post(
        "/redact/identifiers",
        content=body,
        headers=auth_headers("POST", "/redact/identifiers", body),
    )
    assert response.status_code == 400


def test_route_text_layer_only_declines_a_scan_without_starting_ocr(
    client, auth_headers, monkeypatch
):
    """TAX-4858 C: a caller that redacts text-layer documents only gets an
    immediate answer for a scan, and no minutes-long OCR task is queued."""
    import base64
    import json

    from app.routes import redact as route

    queued = []
    monkeypatch.setattr(route, "_run_identifier_redaction", lambda *args: queued.append(args))
    scan, _ = _scanned_w2()
    body = json.dumps(
        {
            "content_base64": base64.b64encode(scan).decode(),
            "media_type": "application/pdf",
            "text_layer_only": True,
        }
    )
    response = client.post(
        "/redact/identifiers",
        content=body,
        headers=auth_headers("POST", "/redact/identifiers", body),
    )
    assert response.status_code == 200, response.text
    assert response.json()["status"] == "needs_ocr"
    assert "data" not in response.json()
    assert queued == []


def test_route_text_layer_only_still_redacts_a_digital_pdf(client, auth_headers):
    import base64
    import json

    body = json.dumps(
        {
            "content_base64": base64.b64encode(_digital_w2()).decode(),
            "media_type": "application/pdf",
            "text_layer_only": True,
        }
    )
    response = client.post(
        "/redact/identifiers",
        content=body,
        headers=auth_headers("POST", "/redact/identifiers", body),
    )
    assert response.status_code == 200, response.text
    data = response.json()["data"]
    out = fitz.open(stream=base64.b64decode(data["pdf_base64"]), filetype="pdf")[0].get_text()
    assert SSN not in out and EIN not in out
    assert "5678" in out


def test_check_pass_reocrs_only_the_pages_it_blacked_out():
    """TAX-11691: a scanned page with nothing to black out is not OCR'd twice."""
    scan, positions = _scanned_w2()
    doc = fitz.open(stream=scan, filetype="pdf")
    blank = fitz.open()
    blank_page = blank.new_page(width=612, height=792)
    blank_page.insert_text((72, 100), "Wages statement continued", fontsize=11)
    pix = blank_page.get_pixmap(dpi=150)
    page = doc.new_page(width=612, height=792)
    page.insert_image(page.rect, stream=pix.tobytes("png"))
    two_pages = doc.tobytes()

    reader = _pixel_reading_ocr(positions["__words__"])
    calls: list[list[int]] = []

    def ocr(pdf_bytes: bytes, pages: list[int]) -> dict[int, list[ir.Word]]:
        calls.append(list(pages))
        read = reader(pdf_bytes, [p for p in pages if p == 0])
        return read | {p: [] for p in pages if p != 0}

    result = ir.redact_identifiers(two_pages, ocr=ocr)
    assert result["ocr_pages"] == [0, 1]
    assert calls == [[0, 1], [0]]
    assert {r["last4"] for r in result["redactions"]} == {"5678", "4567", "6789", "0021"}


def test_check_pass_still_fails_closed_on_a_boxed_page(monkeypatch):
    monkeypatch.setattr(fitz.Page, "apply_redactions", lambda self, **_: None)
    scan, positions = _scanned_w2()
    calls: list[list[int]] = []
    reader = _pixel_reading_ocr(positions["__words__"])

    def ocr(pdf_bytes: bytes, pages: list[int]) -> dict[int, list[ir.Word]]:
        calls.append(list(pages))
        return reader(pdf_bytes, pages)

    with pytest.raises(ir.RedactionIncompleteError):
        ir.redact_identifiers(scan, ocr=ocr)
    assert calls == [[0], [0]]


# --- mask_account_numbers (TAX-15142) ----------------------------------------
# Invented numbers only.


def _page_of(*lines) -> bytes:
    """A digital page: each line is a string, or (x, text) cells of one row."""
    doc = fitz.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 60), "Statement of accounts for the test household", fontsize=11)
    for n, line in enumerate(lines):
        for x, text in [(72, line)] if isinstance(line, str) else line:
            page.insert_text((x, 100 + 30 * n), text, fontsize=11)
    return doc.tobytes()


def _scan_of(*lines) -> tuple[bytes, list[tuple[str, fitz.Rect]]]:
    page = fitz.open(stream=_page_of(*lines), filetype="pdf")[0]
    scan = fitz.open()
    scan_page = scan.new_page(width=612, height=792)
    scan_page.insert_image(scan_page.rect, stream=page.get_pixmap(dpi=150).tobytes("png"))
    return scan.tobytes(), [(w[4], fitz.Rect(w[:4])) for w in page.get_text("words")]


def _masked(data: bytes) -> tuple[str, dict]:
    """The text left in the output PDF, spaces as one, and the result."""
    result = ir.redact_identifiers(data, ocr=lambda *_: {}, mask_account_numbers=True)
    text = fitz.open(stream=result["pdf_bytes"], filetype="pdf")[0].get_text()
    return " ".join(text.split()), result


@pytest.mark.parametrize(
    ("line", "left"),
    [
        ("Account number: 4417200935 Routing 021000021", "Account number: Routing"),
        ("Deposit slip 733104928865 end", "Deposit slip end"),
        ("Card 0001 2345 6789 end", "Card end"),
        ("Loan 12-3456-7890 end", "Loan end"),
        ("Loan 1234 - 5678 end", "Loan - end"),
        ("Savings XXXX1234567 end", "Savings XXXX end"),
        ("Micr :021000021: 4417200< 0101", "Micr : : < 0101"),
        # Shapes the identifier search skips, but an account number may have.
        ("Ref 12345-6789 end", "Ref end"),
        ("Ref 12/34/5678 end", "Ref end"),
        ("Ref 021-000-0210 end", "Ref end"),
        ("Ref 0001-234-567-8901 end", "Ref end"),
        ("Ref 512-555-0100-1234 end", "Ref end"),
        ("Ref 0012345.67 end", "Ref end"),
        ("Ref 123456789012.01 end", "Ref end"),
        ("Ref 1234567,890 end", "Ref end"),
    ],
)
def test_account_numbers_are_masked_whole_in_a_text_layer(line, left):
    text, result = _masked(_page_of(line))
    assert text.removeprefix("Statement of accounts for the test household ") == left
    assert {(r["kind"], r["last4"]) for r in result["redactions"]} == {("account", "")}


@pytest.mark.parametrize(
    "line",
    [
        "Total $1,234,567.89 fee 75250.00 paid 1234567.89 net (12,345,678)",
        "Withdrawal 1,250,000.00- balance $ 9,876,543 cash $1234567",
        "On 01/05 posted 12/31/2025 or 2025-12-31 or 12-31-2025 closed 12/2025",
        "Period 01/01/2025-12/31/2025 and 01/01/25 - 12/31/25",
        "Call (512) 555-0100 or 512-555-0100 or 512.555.0100 or 1-800-555-0100",
        "Northwind Traders, Austin TX 78701-1234",
        "Years 2023 2024 2025 and 2024-2025, 2025 Form 1099 2024 1040",
        "Box 12 code 345 check 9921 last four XXXX-XXXX-1234",
    ],
)
def test_other_numbers_stay_readable_with_account_masking(line):
    text, result = _masked(_page_of(line))
    assert text.endswith(line)
    assert result["redactions"] == []


def test_a_value_under_its_label_and_in_a_table_column_is_masked():
    text, _ = _masked(_page_of(
        [(72, "Date"), (150, "Account"), (260, "Amount"), (360, "Qty"), (420, "Year")],
        [(72, "01/05/2025"), (150, "4417200935"), (260, "1,250.00"), (360, "12345"),
         (420, "2025")],
        [(72, "01/06/2025"), (150, "88120046"), (260, "310.75"), (360, "678"), (420, "2024")],
    ))
    assert text.endswith(
        "Date Account Amount Qty Year 01/05/2025 1,250.00 12345 2025 01/06/2025 310.75 678 2024"
    )


def test_an_amount_one_space_from_an_account_number_is_not_swallowed():
    text, _ = _masked(_page_of("Paid 01/05/2025 4417200935 1,250.00 0001 2345 6789 310.75 end"))
    assert text.endswith("Paid 01/05/2025 1,250.00 310.75 end")


def test_a_number_wrapped_after_a_dash_is_masked():
    doc = fitz.open(stream=_page_of("Ends"), filetype="pdf")
    doc[0].insert_text((72, 200), "Account 4417-2009-", fontsize=11)
    doc[0].insert_text((72, 217), "35 is open", fontsize=11)
    text, _ = _masked(doc.tobytes())
    assert text.endswith("Account is open")


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
@pytest.mark.parametrize("print_turn", [0, 90])
def test_a_spaced_number_is_masked_however_the_page_is_turned(rotation, print_turn):
    doc = fitz.open(stream=_page_of("Ends"), filetype="pdf")
    doc[0].insert_text((300, 400), "Acct 0001 2345 6789 open", fontsize=11, rotate=print_turn)
    doc[0].set_rotation(rotation)
    text, _ = _masked(doc.tobytes())
    assert "Acct" in text and "open" in text
    assert not re.search(r"\d", text)


def test_identifiers_keep_their_last_four_beside_masked_accounts():
    text, result = _masked(_page_of(
        f"SSN {SSN} account 4417200935",
        f"EIN {EIN} 4417200935",
        # The kept last four stand next to other digits in the check pass.
        f"Row 2024 12 {SSN} 2025 34",
        f"{SSN} 912-34-5672 12345",
    ))
    assert "SSN 5678 account EIN 4567 Row 2024 12 5678 2025 34 5678 5672 12345" in text
    assert [r["kind"] for r in result["redactions"]].count("account") == 2
    assert {r["last4"] for r in result["redactions"] if r["kind"] == "ssn"} == {"5678", "5672"}


def test_short_numbers_around_a_masked_account_do_not_refuse():
    """"123 [box] 45 6789" must not read as an SSN once the number between is gone."""
    text, _ = _masked(_page_of([(72, "123"), (120, "4417200935"), (210, "45 6789 end")]))
    assert text.endswith("123 45 6789 end")


OUTSIDE_PRINT = [
    "field", "field_never_drawn", "free_text", "sticky_note", "metadata", "embedded_file",
    "file_note", "link", "toc", "page_label", "script", "image_metadata", "layer_name",
    "hidden_layer", "cropped", "off_page",
]


def _page_with(place: str, number: str) -> bytes:
    """A digital page that carries ``number`` somewhere else than in its print."""
    doc = fitz.open(stream=_page_of("Ends"), filetype="pdf")
    page = doc[0]
    if place.startswith("field"):
        widget = fitz.Widget()
        widget.field_name, widget.field_type = "acct", fitz.PDF_WIDGET_TYPE_TEXT
        widget.rect, widget.field_value = fitz.Rect(72, 200, 300, 220), number
        page.add_widget(widget)
        if place == "field_never_drawn":
            doc.xref_set_key(next(page.widgets()).xref, "AP", "null")
    elif place == "free_text":
        page.add_freetext_annot(fitz.Rect(72, 200, 300, 220), f"Acct {number}")
    elif place == "sticky_note":
        page.add_text_annot((72, 200), f"Acct {number}")
    elif place == "metadata":
        doc.set_metadata({"title": f"Statement {number}"})
        doc.set_xml_metadata(f"<x>{number}</x>")
    elif place == "embedded_file":
        doc.embfile_add(f"{number}.txt", number.encode())
    elif place == "file_note":
        page.add_file_annot((72, 200), number.encode(), f"{number}.txt")
    elif place == "link":
        page.insert_link({"kind": fitz.LINK_URI, "from": fitz.Rect(72, 50, 90, 60),
                          "uri": f"https://bank.test/{number}"})
    elif place == "toc":
        doc.set_toc([[1, f"Acct {number}", 1]])
    elif place == "page_label":
        doc.set_page_labels([{"startpage": 0, "prefix": number, "style": "D"}])
    elif place == "script":
        doc.xref_set_key(doc.pdf_catalog(), "OpenAction", f"<</S/JavaScript/JS({number})>>")
    elif place == "image_metadata":
        pixels = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 20, 20))
        pixels.clear_with(200)
        page.insert_image(fitz.Rect(72, 200, 92, 220), pixmap=pixels)
        xref = doc.get_new_xref()
        doc.update_object(xref, "<</Type/Metadata>>")
        doc.update_stream(xref, number.encode(), new=True)
        doc.xref_set_key(page.get_images()[0][0], "Metadata", f"{xref} 0 R")
    elif place == "layer_name":
        page.insert_text((72, 200), "Layer", oc=doc.add_ocg(f"Acct {number}"))
    elif place == "hidden_layer":
        page.insert_text((72, 200), f"Acct {number}", oc=doc.add_ocg("Layer", on=False))
    elif place == "cropped":
        page.insert_text((72, 700), f"Acct {number}")
        page.set_cropbox(fitz.Rect(20, 20, 600, 400))
    elif place == "off_page":
        page.insert_text((72, 1000), f"Acct {number}")
    return doc.tobytes()


def _everything_in(pdf: bytes) -> str:
    """Every object and stream of the file, and the text wherever it lies."""
    doc = fitz.open(stream=pdf, filetype="pdf")
    parts = [doc.xref_object(-1)]
    for xref in range(1, doc.xref_length()):
        parts.append(doc.xref_object(xref))
        if doc.xref_is_stream(xref):
            parts.append(doc.xref_stream(xref).decode("latin-1"))
    for page in doc:
        page.set_cropbox(page.mediabox)
        parts += [w[4] for w in page.get_text("words", clip=fitz.INFINITE_RECT())]
    return "\n".join(parts)


@pytest.mark.parametrize("number", ["4417200935", SSN])
@pytest.mark.parametrize("place", OUTSIDE_PRINT)
def test_no_number_is_left_outside_the_page_print(place, number):
    data = _page_with(place, number)
    # insert_text writes its strings in hex.
    written = (number, number.encode().hex())
    assert any(n in _everything_in(data) for n in written)

    text, result = _masked(data)
    left = _everything_in(result["pdf_bytes"])
    assert not any(n in left for n in written)
    assert "Statement of accounts for the test household Ends" in text


def test_a_locked_document_is_never_answered_as_a_clean_copy():
    doc = fitz.open(stream=_page_of("Account 4417200935 open"), filetype="pdf")
    aes = fitz.PDF_ENCRYPT_AES_256
    # Opens without a password, only its editing is locked: masked as usual.
    text, _ = _masked(doc.tobytes(encryption=aes, owner_pw="owner", user_pw=""))
    assert text.endswith("Account open")
    with pytest.raises(ValueError, match="encrypted"):
        _masked(doc.tobytes(encryption=aes, owner_pw="owner", user_pw="user"))


def test_the_text_layer_under_a_scan_is_kept_with_the_flag():
    scan, words = _scan_of("Account 4417200935 open")
    doc = fitz.open(stream=scan, filetype="pdf")
    for y, line in ((60, "Statement of accounts"), (100, "Account 4417200935 open")):
        doc[0].insert_text((72, y), line, fontsize=11, render_mode=3)
    result = ir.redact_identifiers(
        doc.tobytes(), ocr=_pixel_reading_ocr(words), mask_account_numbers=True)
    text = fitz.open(stream=result["pdf_bytes"], filetype="pdf")[0].get_text()
    assert "Statement of accounts" in text
    assert not re.search(r"\d", text)


def test_without_the_flag_a_text_layer_is_redacted_as_before():
    data = _page_of("Account 4417200935 Routing 021000021", f"SSN {SSN}")
    result = ir.redact_identifiers(data, ocr=lambda *_: {})
    text = fitz.open(stream=result["pdf_bytes"], filetype="pdf")[0].get_text()
    assert "4417200935" in text and "021000021" in text
    assert [r["kind"] for r in result["redactions"]] == ["ssn"]


SCANNED = (
    "Account 4417200935 open",
    "Card 0001 2345 6789 open",
    f"SSN {SSN} 912-34-5672 2025",
    [(72, "Row 1234"), (150, "733104928865"), (250, "56789 end")],
    "Paid 01/05/2025 1,250.00 call 512-555-0100",
)


def test_a_scan_with_a_ten_digit_account_is_masked_only_with_the_flag():
    scan, words = _scan_of(*SCANNED)
    ocr = _pixel_reading_ocr(words)
    with pytest.raises(ir.RedactionIncompleteError, match="misread identifier"):
        ir.redact_identifiers(scan, ocr=ocr)

    result = ir.redact_identifiers(scan, ocr=ocr, mask_account_numbers=True)
    seen = " ".join(w.text for w in ocr(result["pdf_bytes"], [0])[0])
    for part in ("4417", "0935", "0001", "2345 6789", "7331", "8865", "912-"):
        assert part not in seen, seen
    for part in ("5678", "5672 2025", "Row 1234", "56789 end", "01/05/2025 1,250.00",
                 "512-555-0100"):
        assert part in seen, seen
    assert [r["kind"] for r in result["redactions"]].count("account") == 3


def test_a_number_read_only_as_a_line_is_masked_and_listed_once():
    scan, words = _scan_of("Card 0001 2345 6789 open")
    line = fitz.Rect(words[-5][1])
    for _, rect in words[-5:]:
        line |= rect
    calls = []

    def ocr(pdf_bytes, pages):
        calls.append(1)
        text = "Card 0001 2345 6789 open" if len(calls) == 1 else "Card open"
        return {0: [ir.Word("C", fitz.Rect(line.x0, line.y0, line.x0 + 6, line.y1)),
                    ir.Word(text, line, "line")]}

    result = ir.redact_identifiers(scan, ocr=ocr, mask_account_numbers=True)
    assert [(r["kind"], r["last4"]) for r in result["redactions"]] == [("account", "")]
    pix = fitz.open(stream=result["pdf_bytes"], filetype="pdf")[0].get_pixmap(dpi=144)
    number = words[-4][1] | words[-2][1]
    y = int((number.y0 + number.y1) / 2 * 2)
    assert all(max(pix.pixel(x, y)[:3]) < 20
               for x in range(int(number.x0 * 2) + 2, int(number.x1 * 2) - 2))

    # The same line still read whole in the check pass: refused.
    def unmasked(pdf_bytes, pages):
        return {0: [ir.Word("Card 0001 2345 6789 open", line, "line")]}

    with pytest.raises(ir.RedactionIncompleteError, match="still readable"):
        ir.redact_identifiers(scan, ocr=unmasked, mask_account_numbers=True)


def test_a_comb_field_read_box_by_box_still_refuses_with_the_flag():
    scan, words = _scan_of("Account 1 2 3 4 5 6 7 8")
    with pytest.raises(ir.RedactionIncompleteError, match="misread identifier"):
        ir.redact_identifiers(scan, ocr=_pixel_reading_ocr(words), mask_account_numbers=True)


@pytest.mark.parametrize("line", ["Account 4417200935", "Card 0001 2345 6789"])
def test_the_check_refuses_when_an_account_number_survives(monkeypatch, line):
    monkeypatch.setattr(fitz.Page, "apply_redactions", lambda self, **_: None)
    scan, words = _scan_of(line)
    for data, ocr in ((_page_of(line), lambda *_: {}), (scan, _pixel_reading_ocr(words))):
        with pytest.raises(ir.RedactionIncompleteError, match="still readable") as refused:
            ir.redact_identifiers(data, ocr=ocr, mask_account_numbers=True)
        # Counts and page numbers only, never the number.
        assert not re.search(r"\d{3}", str(refused.value))


def test_route_keeps_results_with_and_without_account_numbers_apart(
    client, auth_headers, monkeypatch
):
    import base64
    import json

    from app.services import cache_service

    store: dict[str, dict] = {}
    monkeypatch.setattr(cache_service, "get_cached",
                        lambda *a: store.get(cache_service._cache_key(*a)))
    monkeypatch.setattr(cache_service, "put_cached",
                        lambda h, op, payload, params: store.__setitem__(
                            cache_service._cache_key(h, op, params), payload))
    data = _page_of("Account 4417200935 open")

    def post(**fields) -> str:
        body = json.dumps({"content_base64": base64.b64encode(data).decode(), **fields})
        response = client.post("/redact/identifiers", content=body,
                               headers=auth_headers("POST", "/redact/identifiers", body))
        assert response.status_code == 200, response.text
        pdf = base64.b64decode(response.json()["data"]["pdf_base64"])
        return fitz.open(stream=pdf, filetype="pdf")[0].get_text()

    assert "4417200935" in post()
    # The key a request without the flag always had.
    plain = cache_service._cache_key(cache_service.content_hash(data), "redact_identifiers",
                                     {"media_type": "application/pdf"})
    assert list(store) == [plain]
    assert "4417200935" not in post(mask_account_numbers=True)
    assert len(store) == 2
    # Both now answer from the cache, each its own.
    assert "4417200935" in post(mask_account_numbers=False)
    assert "4417200935" not in post(mask_account_numbers=True)


def _statement_with_check_picture(stamp: bool = False) -> tuple[bytes, list]:
    """A digital statement with a picture of a check, 4% of the page."""
    check = fitz.open()
    paper = check.new_page(width=230, height=90)
    paper.insert_text((10, 70), "021000021 4417200935", fontsize=14)
    picture = paper.get_pixmap(dpi=300).tobytes("png")
    doc = fitz.open(stream=_page_of("Checks paid this month"), filetype="pdf")
    where = fitz.Rect(72, 300, 302, 390)
    if stamp:
        doc[0].add_stamp_annot(where, stamp=picture)
    else:
        doc[0].insert_image(where, stream=picture)
    words = [(w[4], fitz.Rect(w[:4]) + (72, 300, 72, 300)) for w in paper.get_text("words")]
    return doc.tobytes(), words


@pytest.mark.parametrize("stamp", [False, True])
def test_a_check_picture_on_a_digital_statement_is_read_and_masked(stamp):
    data, words = _statement_with_check_picture(stamp)
    assert not any(ir.needs_ocr(p) for p in fitz.open(stream=data, filetype="pdf"))
    assert ir.account_copy_needs_ocr(data)
    ocr = _pixel_reading_ocr(words)
    result = ir.redact_identifiers(data, ocr=ocr, mask_account_numbers=True)
    assert result["ocr_pages"] == [0]
    assert {(r["kind"], r["last4"]) for r in result["redactions"]} == {("account", "")}
    seen = " ".join(w.text for w in ocr(result["pdf_bytes"], [0])[0])
    assert not re.search(r"\d", seen), seen


def test_a_digital_page_without_a_picture_needs_no_ocr_with_the_flag():
    assert not ir.account_copy_needs_ocr(_page_of("Account 4417200935"))


def test_print_outside_the_pictures_is_left_to_the_text_layer():
    """OCR reads the whole page; a comb it sees in digital print must not refuse."""
    data, _ = _statement_with_check_picture()
    comb = [ir.Word(str(n), fitz.Rect(72 + 12 * n, 150, 80 + 12 * n, 162)) for n in range(8)]
    result = ir.redact_identifiers(data, ocr=lambda *_: {0: comb}, mask_account_numbers=True)
    assert result["redactions"] == []


def test_the_route_queues_a_statement_with_a_check_picture(client, auth_headers, monkeypatch):
    import base64
    import json

    from app.routes import redact as route

    started = []
    monkeypatch.setattr(route, "_run_identifier_redaction", lambda *a, **k: started.append(k))
    data, _ = _statement_with_check_picture(stamp=True)
    body = json.dumps({
        "content_base64": base64.b64encode(data).decode(), "mask_account_numbers": True,
    })
    response = client.post("/redact/identifiers", content=body,
                           headers=auth_headers("POST", "/redact/identifiers", body))
    assert response.json()["status"] == "pending"
    assert started == [{"mask_account_numbers": True}]


def test_nine_unlabelled_digits_on_a_scan_are_masked_whole():
    scan, words = _scan_of("Routing 021000021 end", "SSN 912345678 end")
    ocr = _pixel_reading_ocr(words)
    result = ir.redact_identifiers(scan, ocr=ocr, mask_account_numbers=True)
    assert {(r["kind"], r["last4"]) for r in result["redactions"]} == {
        ("account", ""), ("ssn", "5678"),
    }
    seen = " ".join(w.text for w in ocr(result["pdf_bytes"], [0])[0])
    assert "0021" not in seen


def test_a_masked_number_leaves_the_lines_around_it_whole():
    doc = fitz.open()
    page = doc.new_page()
    lines = ["Beginning balance and deposits", "Account 4417200935 checking",
             f"Payer Northwind {SSN} Traders", "Withdrawals and fees by type"]
    for n, line in enumerate(lines):
        page.insert_text((72, 100 + 12 * n), line, fontsize=11)
    text, _ = _masked(doc.tobytes())
    assert text == ("Beginning balance and deposits Account checking "
                    "Payer Northwind 5678 Traders Withdrawals and fees by type")


@pytest.mark.parametrize("angle", [10, 25, 35, 45, 60])
def test_a_slanted_number_is_masked_or_refused(angle):
    doc = fitz.open(stream=_page_of("Ends"), filetype="pdf")
    at = fitz.Point(200, 500)
    doc[0].insert_text(at, "12345678901234567890", fontsize=14,
                       morph=(at, fitz.Matrix(angle)))
    try:
        text, _ = _masked(doc.tobytes())
    except ir.RedactionIncompleteError:
        return
    assert not re.search(r"\d", text)


@pytest.mark.parametrize("small", [False, True])
@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_a_number_only_readable_the_other_way_up_is_masked(small, rotation):
    """OCR reads the number line of an upside-down check as letters."""
    if small:
        data, words = _statement_with_check_picture()
        number = next(r for t, r in words if t == "4417200935")
    else:
        data, words = _scan_of("Account 4417200935 open")
        number = next(r for t, r in words if t == "4417200935")
    doc = fitz.open(stream=data, filetype="pdf")
    doc[0].set_rotation(rotation)
    data = doc.tobytes()
    calls = []

    def ocr(pdf_bytes, pages):
        page = fitz.open(stream=pdf_bytes, filetype="pdf")[0]
        calls.append(page.rotation)
        rect = number * page.rotation_matrix
        middle = (number.tl + number.br) / 2
        page.set_rotation(0)
        black = max(page.get_pixmap(dpi=72).pixel(int(middle.x), int(middle.y))[:3]) < 20
        text = "5E6002LT" if calls[-1] == rotation else "4417200935"
        return {0: [] if black else [ir.Word(text, rect)]}

    result = ir.redact_identifiers(data, ocr=ocr, mask_account_numbers=True)
    other = (rotation + 180) % 360
    # Read once each way up; only the reading that boxed something is repeated.
    assert calls == [rotation, other, other]
    assert [(r["kind"], r["last4"]) for r in result["redactions"]] == [("account", "")]
    out = fitz.open(stream=result["pdf_bytes"], filetype="pdf")[0]
    assert out.rotation == rotation
    out.set_rotation(0)
    pix = out.get_pixmap(dpi=144)
    y = int(number.y0 + number.y1)
    assert all(max(pix.pixel(x, y)[:3]) < 20
               for x in range(int(number.x0 * 2) + 2, int(number.x1 * 2) - 2))


def test_a_number_the_other_way_up_that_survives_its_box_refuses():
    scan, words = _scan_of("Account 4417200935 open")
    number = next(r for t, r in words if t == "4417200935")

    def ocr(pdf_bytes, pages):
        turned = fitz.open(stream=pdf_bytes, filetype="pdf")[0].rotation == 180
        return {0: [ir.Word("4417200935", number)] if turned else []}

    with pytest.raises(ir.RedactionIncompleteError, match="still readable"):
        ir.redact_identifiers(scan, ocr=ocr, mask_account_numbers=True)


def test_a_box_clear_of_the_pictures_does_not_repeat_the_ocr():
    data, _ = _statement_with_check_picture()
    doc = fitz.open(stream=data, filetype="pdf")
    doc[0].insert_text((72, 600), "Account 4417200935 open", fontsize=11)
    calls = []
    result = ir.redact_identifiers(
        doc.tobytes(), ocr=lambda *_: calls.append(1) or {0: []}, mask_account_numbers=True)
    assert [r["source"] for r in result["redactions"]] == ["text_layer"]
    assert len(calls) == 2  # once each way up, no check of an untouched picture


# Nine digits without dashes under the label of their box (TAX-15650): an IRS
# form keeps an SSN this way, one digit per comb cell.
BARE = "912345678"


def _form_page(*prints: tuple[float, float, str], fields=()) -> bytes:
    """A page with ``prints`` at (x, y) and comb fields (x, y, value)."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 700), "Filler print for a usable text layer of the page. " * 2,
                     fontsize=8)
    for x, y, text in prints:
        page.insert_text((x, y), text, fontsize=9)
    for n, (x, y, value) in enumerate(fields):
        widget = fitz.Widget()
        widget.field_name, widget.field_type = f"f{n}", fitz.PDF_WIDGET_TYPE_TEXT
        widget.rect, widget.field_value = fitz.Rect(x, y, x + 108, y + 14), value
        widget.text_maxlen, widget.field_flags = 9, fitz.PDF_TX_FIELD_IS_COMB
        page.add_widget(widget)
    return doc.tobytes()


def _digits_left(result: dict) -> str:
    doc = fitz.open(stream=result["pdf_bytes"], filetype="pdf")
    return "\n".join(re.sub(r"[ \n]", "", page.get_text()) for page in doc)


def _redact(data: bytes) -> dict:
    return ir.redact_identifiers(data, ocr=lambda *_: pytest.fail("no OCR for a text page"))


@pytest.mark.parametrize("label", [
    "Your social security number", "Spouse's SSN", "Soc. sec. no.", "RECIPIENT'S TIN",
    "Employer identification number (EIN)", "Taxpayer ID", "Identifying number",
])
def test_bare_digits_under_a_label_are_masked(label):
    result = _redact(_form_page((300, 100, label), (302, 113, BARE)))
    assert "91234" not in _digits_left(result) and "5678" in _digits_left(result)
    assert [r["last4"] for r in result["redactions"]] == ["5678"]


def test_a_comb_field_is_masked_in_print_and_in_the_file():
    result = _redact(_form_page(
        (400, 100, "Your social security number"), (72, 113, "Smith"),
        fields=[(400, 104, BARE)]))
    assert "91234" not in _digits_left(result) and "5678" in _digits_left(result)
    out = fitz.open(stream=result["pdf_bytes"], filetype="pdf")
    assert not out.is_form_pdf
    assert not any(BARE in out.xref_object(x) or BARE.encode() in (out.xref_stream(x) or b"")
                   for x in range(1, out.xref_length()))


def test_a_hole_in_the_object_table_stops_nothing():
    data = _form_page((300, 100, f"SSN {SSN}"))
    size = fitz.open(stream=data, filetype="pdf").xref_length()
    root = re.search(rb"/Root \d+ 0 R", data).group(0)
    previous = re.search(rb"startxref\s+(\d+)", data).group(1)
    first = data.index(b"\n1 0 obj") + 1
    data += b"\n"
    data += (
        b"xref\n%d 1\n%010d 00000 n \ntrailer\n<</Size %d%s/Prev %s>>\n"
        b"startxref\n%d\n%%%%EOF"
    ) % (size + 3, first, size + 4, root, previous, len(data))
    with pytest.raises(fitz.mupdf.FzErrorBase):
        fitz.open(stream=data, filetype="pdf").xref_get_keys(size)
    assert ir._fields_as_print(data) == data


def test_every_row_under_a_table_heading_is_masked():
    rows = [(f"Kid{n} Sample", f"91234567{n}") for n in range(4)]
    prints = [(150, 90, "Dependent's"), (150, 101, "social security number"), (72, 101, "Name")]
    for n, (name, number) in enumerate(rows):
        # The name ends right before the number, as on a full row.
        prints += [(96, 116 + 12 * n, name), (152, 116 + 12 * n, number)]
    result = _redact(_form_page(*prints))
    assert "91234" not in _digits_left(result)
    assert len(result["redactions"]) == 4


def test_a_label_under_a_signature_line_names_the_number():
    result = _redact(_form_page((300, 100, BARE), (300, 112, "Social security number")))
    assert "91234" not in _digits_left(result)


def test_a_repeat_with_no_label_is_masked_on_every_page():
    doc = fitz.open(stream=_form_page((300, 100, "SSN 912-34-5678")), filetype="pdf")
    doc.insert_pdf(fitz.open(stream=_form_page((72, 60, f"Sample A {BARE}")), filetype="pdf"))
    result = _redact(doc.tobytes())
    assert "91234" not in _digits_left(result)
    assert [r["page"] for r in result["redactions"]] == [0, 1]


@pytest.mark.parametrize("prints", [
    [(300, 100, "Routing number"), (300, 113, "021000021")],
    [(300, 88, "Your social security number"), (300, 113, "Routing number 021000021")],
    [(300, 80, "Social security number"), (300, 100, "Account number"), (300, 113, "021000021")],
    [(300, 100, "Total assets"), (300, 113, "021000021")],
])
def test_other_nine_digit_numbers_stay_readable(prints):
    result = _redact(_form_page(*prints))
    assert "021000021" in _digits_left(result) and result["redactions"] == []


@pytest.mark.parametrize("text", [
    "SSN 912\u201134\u20115678", "SSN 912\u201334\u20135678", "SSN 912 - 34 - 5678",
])
def test_an_ssn_with_other_dashes_is_masked(text):
    doc = fitz.open(stream=_form_page(), filetype="pdf")
    doc[0].insert_htmlbox(fitz.Rect(72, 90, 400, 120), text)
    result = _redact(doc.tobytes())
    assert [r["last4"] for r in result["redactions"]] == ["5678"]
    assert "912" not in _digits_left(result)
