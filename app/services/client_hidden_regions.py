"""Areas the client blacked out themselves, found before we mask (TAX-12809).

A client often hides an SSN or a name with a solid black box before uploading.
Our redaction then finds no identifier there, and the app could not tell
"hidden by the client" from "we failed to mask". This module reports solid dark
rectangles of a field's shape, and whether a field label (SSN, EIN, TIN, name)
sits next to them, so the app can say which one it is.

Limits, on purpose:
  * only solid fills are detected; a blurred, pixelated or scribbled-over area
    is not (blur detection is out of scope);
  * the signal is "likely", not proof: a dark bar near a label may be part of
    the form. The app treats ``score >= LIKELY_HIDDEN_SCORE`` (a solid fill
    AND a label next to it) as "likely hidden by the client".

Nothing read from the page leaves this module except the label category
("ssn" | "ein" | "tin" | "name"): no words, no digits.
"""

from __future__ import annotations

import re
import time

import cv2
import fitz
import numpy as np
import structlog

from app.services.identifier_redaction import Word, _lines, text_layer_words

log = structlog.get_logger()

# Solid fill next to a field label.
LIKELY_HIDDEN_SCORE = 0.75
# Below this a region is not reported at all.
_MIN_SCORE = 0.3

# Render at 72 dpi (1 px = 1 pt): enough for boxes of 6 pt and up, and a
# page costs a few milliseconds. A huge page (a photo page) is scaled down.
_SCALE = 1.0
_MAX_SIDE_PX = 1700
_MAX_PAGES = 30
# Bounds for a crafted or pathological PDF (AppSec review of #44): at most
# this many boxes and label words per page, regions per document, and
# seconds of wall clock for the whole detection.
_MAX_BOXES_PER_PAGE = 50
_MAX_WORDS_PER_PAGE = 5000
_MAX_REGIONS = 50
_BUDGET_S = 3.0

_DARK = 60  # gray level under which a pixel counts as fill
_MIN_FILL = 0.9  # dark share of the component's bounding box
_MAX_INNER_STD = 40.0  # gray spread inside: a box with text in it is not solid
_MIN_H_PT, _MAX_H_PT = 6.0, 40.0  # a table rule is thinner, a photo larger
_MIN_W_PT = 25.0
_MIN_ASPECT = 2.0  # a field is wide; a square or round logo is not
_MAX_PAGE_SHARE = 0.25  # a scanned dark background is not a field
_BORDER_PX = 2  # a dark scan edge touching the page border is not a field

# Label next to the box: to the left on the same row, or just above it.
_LEFT_REACH_PT = 200.0
_ABOVE_REACH_PT = 40.0
_ABOVE_SLACK_PT = 20.0

_APOS = r"['’]?s?"
# OCR of a scan drops spaces (TAX-13063): RapidOCR reads a W-2's "social
# security number" as "social securitynumber" and "name Alex" as "nameAlex".
# So a label may run into "number"/"no"/"#", and "name" into a capitalised
# value; "securityville" or "nameplate" still do not count.
_END = r"(?=\b|number|no\b|#)"
# In priority order: an "employer identification number" is an EIN, not the
# generic "identification number" TIN.
_LABELS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ssn", re.compile(r"\b(?:SSN|ITIN|social\s*security)" + _END, re.IGNORECASE)),
    ("ein", re.compile(
        r"\b(?:F?EIN|employer" + _APOS + r"\s*(?:identification|id))" + _END, re.IGNORECASE,
    )),
    ("tin", re.compile(
        r"\b(?:TIN|(?:taxpayer|recipient|payer|borrower|student)" + _APOS
        + r"\s*(?:identification|id|tin)" + _END + r"|identification\s*(?:number|no)\b)",
        re.IGNORECASE,
    )),
    ("name", re.compile(r"\bname(?=\b|(?-i:[A-Z]))", re.IGNORECASE)),
)
_PRIORITY = {category: n for n, (category, _) in enumerate(_LABELS)}


def detect_client_hidden_regions(
    doc: fitz.Document,
    words_by_page: dict[int, list[Word]] | None = None,
) -> list[dict]:
    """Solid dark field-shaped boxes per page, scored 0..1.

    Returns ``[{"page", "bbox": [x0, y0, x1, y1], "score", "near_label"}]``,
    bbox in unrotated page points (the frame of the text layer and of our
    redaction boxes). Run it on the document BEFORE our own boxes are added,
    or they are counted. ``words_by_page`` adds OCR words for pages without a
    usable text layer, in unrotated page points like the text layer (they are
    turned to the shown frame here; TAX-13087); the text layer is always read
    too.
    """
    return detect_client_hidden(doc, words_by_page)["regions"]


def detect_client_hidden(
    doc: fitz.Document,
    words_by_page: dict[int, list[Word]] | None = None,
) -> dict:
    """The regions of ``detect_client_hidden_regions`` and how much was read.

    Returns ``{"regions", "pages_checked", "page_count"}``. TAX-12976: past
    ``_MAX_PAGES`` or the time budget the rest of the document is not read, so
    "no region" on a long document only covers ``pages_checked`` pages; the
    app needs both counts to say so.
    """
    regions: list[dict] = []
    page_count = len(doc)
    pages_checked = 0
    deadline = time.monotonic() + _BUDGET_S
    for i in range(min(page_count, _MAX_PAGES)):
        if time.monotonic() > deadline:
            log.warning("client_hidden_regions_budget", pages_read=i)
            break
        pages_checked = i + 1
        page = doc[i]
        boxes = _solid_boxes(page)
        if not boxes:
            continue
        words = (text_layer_words(page) + list((words_by_page or {}).get(i, [])))[
            :_MAX_WORDS_PER_PAGE
        ]
        # Shapes and "left of / above" are judged as the page is shown: a scan
        # turned upright by /Rotate reads sideways in unrotated points.
        if page.rotation:
            shown = page.rotation_matrix
            words = [Word(w.text, w.rect * shown, w.kind) for w in words]
        labels = _labels(words)
        for rect, quality in boxes:
            near = _nearest_label(rect, labels)
            rect = rect * page.derotation_matrix
            # Shape alone gives 0.25..0.5; a label next to it adds 0.5.
            score = 0.25 + 0.25 * quality + (0.5 if near else 0.0)
            if score < _MIN_SCORE:
                continue
            regions.append({
                "page": i,
                "bbox": [round(v, 1) for v in (rect.x0, rect.y0, rect.x1, rect.y1)],
                "score": round(score, 2),
                "near_label": near,
            })
    if pages_checked < page_count:
        # Counts only: nothing read from the pages goes to the log.
        log.info("client_hidden_regions_pages_skipped",
                 pages_checked=pages_checked, page_count=page_count)
    # The strongest first; a document with more is not a few hidden fields.
    regions.sort(key=lambda r: -r["score"])
    return {
        "regions": regions[:_MAX_REGIONS],
        "pages_checked": pages_checked,
        "page_count": page_count,
    }


def _solid_boxes(page: fitz.Page) -> list[tuple[fitz.Rect, float]]:
    """Solid dark field-shaped components, as (shown rect, quality 0..1)."""
    longest = max(page.rect.width, page.rect.height)
    if longest <= 0:
        return []
    scale = min(_SCALE, _MAX_SIDE_PX / longest)
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), colorspace=fitz.csGRAY, alpha=False)
    gray = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.stride)[:, : pix.width]
    height, width = gray.shape
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        (gray < _DARK).astype(np.uint8), connectivity=8
    )
    # Every glyph is a component (thousands a page): the shape filters run on
    # the whole stats table at once, the Python loop only on what is left.
    x, y, w, h, area = (stats[1:, k].astype(np.int64) for k in range(5))
    fill = area / np.maximum(w * h, 1)
    keep = (
        (h >= _MIN_H_PT * scale) & (h <= _MAX_H_PT * scale)
        & (w >= _MIN_W_PT * scale) & (w >= _MIN_ASPECT * h)
        & (w * h <= _MAX_PAGE_SHARE * width * height)
        & (x >= _BORDER_PX) & (y >= _BORDER_PX)
        & (x + w <= width - _BORDER_PX) & (y + h <= height - _BORDER_PX)
        & (fill >= _MIN_FILL)
    )
    out: list[tuple[fitz.Rect, float]] = []
    for n in np.flatnonzero(keep):
        x0, y0, bw, bh, ratio = int(x[n]), int(y[n]), int(w[n]), int(h[n]), float(fill[n])
        # The inside, without the anti-aliased rim, must be one tone.
        inner = gray[y0 + 1 : y0 + bh - 1, x0 + 1 : x0 + bw - 1]
        spread = float(inner.std()) if inner.size else 0.0
        if spread > _MAX_INNER_STD:
            continue
        quality = (min(1.0, (ratio - _MIN_FILL) / 0.05) + (1.0 - spread / _MAX_INNER_STD)) / 2
        rect = fitz.Rect(x0, y0, x0 + bw, y0 + bh) / scale
        out.append((rect, quality))
    # The largest boxes first: hidden fields are field-sized, and a page of
    # thousands of small solid marks must not cost thousands of label scans.
    out.sort(key=lambda b: -b[0].get_area())
    return out[:_MAX_BOXES_PER_PAGE]


def _labels(words: list[Word]) -> list[tuple[str, fitz.Rect]]:
    """Field labels on the page: (category, box of the words that carry it)."""
    found: list[tuple[str, fitz.Rect]] = []
    for line in _lines(words):
        text = ""
        spans: list[tuple[int, int, fitz.Rect]] = []
        for w in line:
            if text:
                text += " "
            spans.append((len(text), len(text) + len(w.text), w.rect))
            text += w.text
        taken: list[tuple[int, int]] = []
        for category, pattern in _LABELS:
            for m in pattern.finditer(text):
                if any(m.start() < hi and lo < m.end() for lo, hi in taken):
                    continue
                taken.append((m.start(), m.end()))
                rect = fitz.Rect()
                for lo, hi, box in spans:
                    if lo < m.end() and m.start() < hi:
                        rect |= box
                found.append((category, rect))
    return found


def _nearest_label(rect: fitz.Rect, labels: list[tuple[str, fitz.Rect]]) -> str | None:
    best: tuple[float, int, str] | None = None
    for category, label in labels:
        distance = _distance(rect, label)
        if distance is None:
            continue
        key = (distance, _PRIORITY[category], category)
        if best is None or key < best:
            best = key
    return best[2] if best else None


def _distance(rect: fitz.Rect, label: fitz.Rect) -> float | None:
    """How far the label is from the box, when it reads as the box's label."""
    distances = []
    # To the left on the same row: the rows overlap and the label ends before
    # the box starts (a few points of overlap allowed for tight forms).
    same_row = min(rect.y1, label.y1) - max(rect.y0, label.y0) > 0
    gap_left = rect.x0 - label.x1
    if same_row and -5.0 <= gap_left <= _LEFT_REACH_PT:
        distances.append(max(0.0, gap_left))
    # Just above, and horizontally over or beside the box.
    gap_above = rect.y0 - label.y1
    beside = (label.x0 <= rect.x1 + _ABOVE_SLACK_PT and label.x1 >= rect.x0 - _ABOVE_SLACK_PT)
    if -2.0 <= gap_above <= _ABOVE_REACH_PT and beside:
        distances.append(max(0.0, gap_above))
    return min(distances) if distances else None
