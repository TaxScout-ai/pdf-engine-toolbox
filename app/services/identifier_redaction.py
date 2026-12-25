"""Black out SSNs, ITINs and EINs in a document before it is sent to a model.

TAX-4858 (option A). The redaction is real: PyMuPDF removes the glyphs under
each box and blanks the image pixels there, so neither the text layer nor the
rendered page carries the number afterwards.

Only the digits before the last four are removed — the form IRS truncated
TINs take. The model still reads `XXX-XX-6789`, so the extraction keeps an
identifier field to fill, and the full number is restored locally from the
document's own text layer or OCR by those last four digits.

Where the numbers are found:
  * a page with a usable text layer — its words (digital PDFs and PDFs that
    already carry an OCR text layer). Form fields are turned into print first,
    and nine digits without dashes are named by the label over them, the way
    the IRS forms hold an SSN (TAX-15650);
  * a page without one (a scan or a photo) — RapidOCR words, read on the
    shared OCR workers (TAX-6876). Paddle left the engine in TAX-6995.

Before anything is returned the result is checked: every page's text layer
is searched again, and every page that needed OCR is OCRed again. If an
identifier is still readable anywhere, the redaction fails — a partial result
is never returned.

``mask_account_numbers`` (TAX-15142) also hides every number of seven or more
digits, whole: a copy for a person who only has to see what the paper is.
"""

from __future__ import annotations

import math
import re
import threading
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Callable, Iterable

import fitz
import structlog

log = structlog.get_logger()

# 123-45-6789 / 123 45 6789: an SSN or ITIN. ZIP+4 (12345-6789) is 5-4.
# No digit right before it. A dash before it may follow a label ("ID-",
# "(SSN)-", "W2-"; TAX-9096) as well as a longer number; an identifier shape
# inside a longer dashed number is masked too — over-masking, never a leak.
_NOT_AFTER_NUMBER = r"(?<!\d)"
_SSN = re.compile(_NOT_AFTER_NUMBER + r"(\d{3})( - |[- ])(\d{2})\2(\d{4})(?![\d-])")
# 12-3456789: an EIN.
_EIN = re.compile(_NOT_AFTER_NUMBER + r"(\d{2})(?:-| - )(\d{7})(?![\d-])")
# Dashes and spaces a program prints in place of the typed ones.
_PLAIN = str.maketrans({**dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212", "-"),
                        "\u00a0": " ", "\u202f": " "})
# Nine bare digits shortly after a label naming an identifier. Unlabeled runs
# (routing and account numbers) are not identifiers and stay readable, unless the
# caller asks for ``mask_account_numbers`` (``find_accounts``).
_LABELED_BARE = re.compile(
    r"\b(?:SSN|TIN|EIN|FEIN|ITIN|social\s+security(?:\s+number)?|"
    r"(?:taxpayer|employer|payer'?s?|recipient'?s?|borrower'?s?|student'?s?)\s+"
    r"(?:identification|id)(?:\s+(?:number|no\.?))?|identification\s+number)(?![A-Za-z])"
    r"[^\d\n]{0,40}(\d{9})(?!\d)",
    re.IGNORECASE,
)
_SSN_LABEL = re.compile(r"\b(SSN|ITIN|social\s+security)\b", re.IGNORECASE)
# The label of an identifier's box on a form, which stands over the number and
# not before it (TAX-15650). Used only for nine digits in a row, so a wide net
# costs nothing: "Social security wages" never has such a number under it.
_BOX_LABEL = re.compile(
    r"\b(?:SSN|S\.\s?S\.\s?N|SS\s?(?:#|no\b)|I?TIN|F?EIN|soc(?:ial|\.)?\s+sec(?:urity|\.)?|"
    r"(?:taxpayer|employer|payer|recipient|borrower|student|filer|federal)(?:['\u2019]?s)?\s+"
    r"(?:identification|identifying|id)\b|identif(?:ication|ying)\s+(?:number|no\b))",
    re.IGNORECASE,
)
# Words that name another kind of number when they stand right before it.
_OTHER_LABEL = re.compile(
    r"\b(?:routing|rout\.|RTN|ABA|account|acct\.?|control|document|reference|confirmation|"
    r"phone|tel\.?|fax|invoice|policy|check)(?:\s+(?:transit|number|no\.?|num\.?|id))*[\s:#.]*$",
    re.IGNORECASE,
)
# Nine digits in a row, or one by one as a form's comb field prints them.
_NINE_DIGITS = re.compile(r"(?<!\d)\d{9}(?!\d)|(?<!\d)(?<!\d )\d(?: ?\d){8}(?! ?\d)")
_EIN_LABEL = re.compile(r"\b(EIN|FEIN|employer)\b", re.IGNORECASE)

# A text layer counts as usable when it has some length and real words;
# scans often carry garbage glyphs whose "words" average under 3 characters
# (the same idea as the text-layer quality check before OCR).
_MIN_TEXT_CHARS = 50
_MIN_AVG_TOKEN_LEN = 3.0
# A page whose images cover this share of it may show an identifier that its
# text layer does not carry (a scanner app's text layer over a photo), so it is
# OCRed too.
_IMAGE_COVERAGE_FOR_OCR = 0.5
# With ``mask_account_numbers`` a page with a smaller picture is read as well: a
# bank statement prints its checks, account and routing numbers included, as
# pictures of about 3% of the page each (TAX-15142). Under 1% is a logo.
_IMAGE_COVERAGE_FOR_ACCOUNTS = 0.01


# The black boxes this module drew, per page, while the check pass reads the
# redacted document (TAX-9096), in shown page points: the frame
# ``unread_text`` renders in (TAX-13087). Set only around that call.
_OWN_FILLS: ContextVar[dict[int, list[fitz.Rect]]] = ContextVar("own_fills", default={})


class RedactionIncompleteError(Exception):
    """An identifier is still readable after redaction."""


@dataclass(frozen=True)
class Word:
    text: str
    rect: fitz.Rect
    # "word", or "line" for a whole recognized OCR line (searched on its own).
    kind: str = "word"


@dataclass(frozen=True)
class Found:
    page: int
    kind: str  # "ssn" | "ein" | "tin" | "reference" | "account"
    last4: str
    source: str  # "text_layer" | "ocr"
    # The boxes to black out: everything of the identifier but its last four
    # digits, in the frame of the words they came from: unrotated page points
    # for the text layer, shown points for OCR (TAX-13087). ``_drawn_box``
    # turns one into the box drawn on the page.
    rects: tuple[fitz.Rect, ...]
    # The whole number, for the check pass of ``mask_account_numbers`` only:
    # never returned, logged or printed.
    digits: str = field(default="", repr=False, compare=False)
    # Text-layer print with no picture under it: a low box is enough, since the
    # characters it touches are removed from the page, not only covered.
    slim: bool = field(default=False, compare=False)


def _drawn_box(found: Found, rect: fitz.Rect, page: fitz.Page) -> fitz.Rect:
    """One of ``found.rects`` as the black box drawn: unrotated page points.

    Vertical margin as the words read: OCR boxes hug the glyph ink. OCR reads
    the page as shown, so on a scan turned upright by /Rotate its boxes are
    turned back into the unrotated frame ``add_redact_annot`` draws in
    (TAX-13087: drawn as read, the box missed the SSN and the page fell back
    to text). A page with no /Rotate keeps its box exactly: a transform,
    even the identity, rounds the corners to single precision.
    """
    if found.slim and rect.width >= rect.height:
        # Print under a taller box loses the letters of the lines above and below.
        return rect + (0, 0.25 * rect.height, 0, -0.25 * rect.height)
    box = rect + (0, -2, 0, 2)
    if found.source == "ocr" and page.rotation:
        return box * page.derotation_matrix
    return box


# OCR confusions read as digits inside numeric-looking tokens (TAX-6876).
_CONFUSIONS = str.maketrans({
    "I": "1", "l": "1", "|": "1", "O": "0", "o": "0", "D": "0", "S": "5", "s": "5",
    "B": "8", "Z": "2", "G": "6", "q": "9",
})
_CONFUSABLE = set("Il|OoDSsBZGq")
# Letters that stand for digits on their own beside a number ("D" is left out:
# "ID 12-3456789" must keep its EIN).
_STANDALONE = set("Il|OoSsBZGq")
# Number shapes that are not identifiers; masked before digit runs are read.
_NOT_IDENTIFIER = re.compile(
    r"\$?\d{1,3}(?:,\d{3})+(?:\.\d{2})?(?!\d)"   # 1,234 / 75,250.00
    r"|\$?\d+\.\d{2}(?!\d)"                       # 75250.00
    r"|(?<!\d)\d{1,2}/\d{1,2}/\d{2,4}(?!\d)"        # dates
    r"|(?<!\d)\d{5}-\d{4}(?!\d)"                    # ZIP+4
    r"|\(\d{3}\)\s?\d{3}[-.]\d{4}(?!\d)"             # (555) 123-4567
    r"|(?<!\d)\d{3}[-.]\d{3}[-.]\d{4}(?!\d)"          # 555-123-4567
)
# A digit run: digits joined by at most two separator characters at a time,
# or by a dot/dash leader ("123 ....... 45").
_DIGIT_RUN = re.compile(
    r"\d(?:(?:[-\u2010-\u2015./_:\u00b7\u2022 ]{0,2}|[-.\u2026\u00b7_ ]{3,16})\d)*"
)
# A run of this many digits that is not an identifier may be a misread one.
_SUSPECT_DIGITS = 7


def normalize_confusions(text: str) -> str:
    """Map OCR letter/digit confusions to digits inside numeric-looking tokens.

    Character-for-character, so positions are kept. A token (between spaces)
    is numeric when it holds a digit and digits plus confusable letters make up
    at least half of its letters and digits ("I23-45-678S" -> "123-45-6785"),
    or when it is one to three confusable letters next to a numeric token (a
    comb field read box by box as "B 0 Z 9", a group read as "ZG"), or one
    of four or more such tokens in a row ("B G G O Z").
    "ID", "SSN" and "Box" stay words.
    """
    parts = re.split(r"(\s+)", text)
    tokens = list(range(0, len(parts), 2))  # even indexes are tokens

    def numeric(token: str) -> bool:
        alnum = [c for c in token if c.isalnum() or c == "|"]
        count = sum(c.isdigit() or c in _CONFUSABLE for c in alnum)
        return any(c.isdigit() for c in token) and bool(alnum) and count * 2 >= len(alnum)

    is_numeric = {i: numeric(parts[i]) for i in tokens}
    changed = True
    while changed:
        changed = False
        for n, i in enumerate(tokens):
            token = parts[i]
            if is_numeric[i] or not 1 <= len(token) <= 3 or not set(token) <= _STANDALONE:
                continue
            neighbours = [tokens[m] for m in (n - 1, n + 1) if 0 <= m < len(tokens)]
            if any(is_numeric[j] for j in neighbours):
                is_numeric[i] = changed = True
    # Four or more short confusable tokens in a row with no digit at all: a
    # comb field whose every box was misread ("B G G O Z").
    def short(i):
        return 1 <= len(parts[i]) <= 3 and set(parts[i]) <= _STANDALONE

    streak: list[int] = []
    for i in [*tokens, None]:
        if i is not None and short(i):
            streak.append(i)
            continue
        if len(streak) >= 4:
            for j in streak:
                is_numeric[j] = True
        streak = []
    for i in tokens:
        if is_numeric[i]:
            parts[i] = parts[i].translate(_CONFUSIONS)
    return "".join(parts)


def _digit_runs(text: str) -> Iterable[tuple[int, int, str]]:
    """(start, end, digits) of digit runs, non-identifier number shapes masked."""
    masked = _NOT_IDENTIFIER.sub(lambda m: "x" * len(m.group(0)), text)
    for m in _DIGIT_RUN.finditer(masked):
        yield m.start(), m.end(), re.sub(r"\D", "", m.group(0))


def _run_kind(text: str, start: int, end: int) -> str:
    groups = [len(g) for g in re.findall(r"\d+", text[start:end])]
    if groups == [3, 2, 4]:
        return "ssn"
    if groups == [2, 7]:
        return "ein"
    label = text[max(0, start - 60):start]
    return "ssn" if _SSN_LABEL.search(label) else "ein" if _EIN_LABEL.search(label) else "tin"


# Group shapes of an identifier read with its separators, or with the SSN's
# second separator lost, or as one block. (5,4) is left out: it is ZIP+4, and
# the (4,4) of form and reference numbers sits next to it.
_ID_GROUPS = ((3, 2, 4), (2, 7), (3, 6), (9,))


def suspect_runs(text: str) -> list[str]:
    """Digit runs that may be a misread identifier: one or two digits dropped
    or added (7-11 digits, not 9) in an identifier's group shape.

    "123-45-678" (3,2,3) or "12-345678" (2,6) or an unseparated 8 or 10 digit
    block qualify, as do 4+ groups of one or two digits (a comb field read box
    by box, however many boxes were missed); "OMB No. 1545-0029" (4,4),
    "2025-0417" or a 12-digit account number do not.
    """
    return [digits for _, _, digits in _suspect_spans(normalize_confusions(text))]


def _suspect_spans(normalized: str) -> list[tuple[int, int, str]]:
    """(start, end, digits) of the suspect runs in confusion-normalized text."""
    suspects = []
    for start, end, digits in _digit_runs(normalized):
        groups = tuple(len(g) for g in re.findall(r"\d+", normalized[start:end]))
        if len(groups) >= 4 and max(groups) <= 2 and len(digits) != 9:
            # A comb field read digit by digit, some boxes missed or misread.
            suspects.append((start, end, digits))
            continue
        if not _SUSPECT_DIGITS <= len(digits) <= 11 or len(digits) == 9:
            continue
        if any(
            len(groups) == len(shape) and sum(abs(a - b) for a, b in zip(groups, shape)) <= 2
            for shape in _ID_GROUPS
        ):
            suspects.append((start, end, digits))
    return suspects


# A reference number's lettered prefix, joined to its digits in one token:
# "NW-2025-004417" (a W-2 control number), "CA-POL-2025-…", "INV/…". Labels that
# name an identifier never make a reference ("SSN-123-45-678" still refuses).
# Each part starts with a letter: confusion normalization may have turned an
# "O" inside it into "0" ("CA-POL-" reads "CA-P0L-").
_REFERENCE_PREFIX = re.compile(
    r"(?:^|\s)([A-Za-z][A-Za-z0-9]+(?:[-/][A-Za-z][A-Za-z0-9]+)*)[-/]$"
)
_IDENTIFIER_LABELS = frozenset({
    "SSN", "SS", "SSA", "TIN", "EIN", "FEIN", "ITIN", "ATIN", "PTIN", "ID", "NO", "NUM",
    "NBR", "NUMBER", "TAXID", "TAX", "SOC", "SEC",
})


_DIGIT_AS_LETTER = str.maketrans("105826", "IOSBZG")
_DIGIT_AS_LETTER_D = str.maketrans("105826", "IDSBZG")


def _is_reference(normalized: str, start: int) -> bool:
    """A suspect run that is the digits of a lettered reference number.

    The prefix must be printed letters, at least one of them not an OCR
    confusion of a digit (normalization already turned those into digits in a
    numeric token), and no part of it an identifier label.
    """
    m = _REFERENCE_PREFIX.search(normalized[:start])
    if not m:
        return False
    # Labels are compared as printed: normalization may have read "TIN" as
    # "T1N", and "0" stands for "O" or "D" ("TAXID" reads "TAX10").
    for table in (_DIGIT_AS_LETTER, _DIGIT_AS_LETTER_D):
        parts = re.split(r"[-/]", m.group(1).translate(table).upper())
        if any(p in _IDENTIFIER_LABELS or p.endswith("ID") for p in parts):
            return False
    return any(c.isalpha() and c not in _CONFUSABLE for c in m.group(1))


def _is_comb(digits_text: str) -> bool:
    """Four or more groups of one or two digits: a field read box by box."""
    groups = re.findall(r"\d+", digits_text)
    return len(groups) >= 4 and max(len(g) for g in groups) <= 2


def reference_runs(
    words: list[Word], page_index: int, page: fitz.Page | None, accounts: bool = False
) -> list[Found]:
    """Suspect runs that belong to a lettered reference number, as boxes to black
    out WHOLE — last four digits included (TAX-9096).

    Before TAX-9096 such a run refused the page like any other near-identifier
    run, and every scanned W-2 with a control number such as "NW-2025-004417"
    was refused. A reference number is almost never an identifier, but as an
    OCR reading it cannot be proven not to be one, so none of its digits
    reach the model: the run is masked, not trusted. Bare suspect runs
    ("123-45-678") still refuse.

    With ``accounts`` (TAX-15142) a bare suspect run is masked whole the same
    way, as an account number. A comb field still refuses: a box OCR missed has
    no word to cover.
    """
    found: list[Found] = []
    for line in _search_groups(words, True):
        text, spans = "", []
        for w in line:
            if text:
                text += " "
            start = len(text)
            text += w.text
            spans.append((start, len(text), w))
        normalized = normalize_confusions(text)
        for start, end, digits in _suspect_spans(normalized):
            reference = _is_reference(normalized, start)
            if not reference and (not accounts or _is_comb(normalized[start:end])):
                continue
            rects = []
            for s, e, w in spans:
                lo, hi = max(start, s), min(end, e)
                if lo >= hi:
                    continue
                if w.rect.height > 1.5 * w.rect.width and len(w.text) >= 4:
                    rects.append(fitz.Rect(w.rect) + (-2, -2, 2, 2))
                    continue
                rect = _part_rect(w, lo - s, hi - s, page, "ocr")
                pad = max(1.5, 0.3 * rect.height)
                rise = 0.15 * rect.height
                rects.append(fitz.Rect(rect.x0 - pad, rect.y0 - rise,
                                       rect.x1 + pad, rect.y1 + rise))
            if rects:
                found.append(Found(page_index, "reference" if reference else "account", "",
                                   "ocr", tuple(rects), digits))
    return found


def _suspect_touches(words: list[Word], boxes: list[fitz.Rect]) -> bool:
    """A near-identifier run whose words overlap one of the boxes."""
    for group in _search_groups(words, True):
        text, spans = "", []
        for w in group:
            if text:
                text += " "
            spans.append((len(text), len(text) + len(w.text), w))
            text += w.text
        for start, end, _ in _suspect_spans(normalize_confusions(text)):
            if any(s < end and start < e and any(w.rect.intersects(b) for b in boxes)
                   for s, e, w in spans):
                return True
    return False


def bare_suspect_runs(words: list[Word], accounts: bool = False) -> list[str]:
    """Suspect runs on a page that are not part of a lettered reference number.

    With ``accounts`` only those ``reference_runs`` cannot mask: comb fields.
    """
    out = []
    for group in _search_groups(words, True):
        normalized = normalize_confusions(" ".join(w.text for w in group))
        out.extend(d for s, e, d in _suspect_spans(normalized)
                   if not _is_reference(normalized, s)
                   and (not accounts or _is_comb(normalized[s:e])))
    return out


def _matches(
    line: str, ocr: bool = False, exact: bool = False
) -> Iterable[tuple[int, int, str, str]]:
    """(start, end, kind, digits) for every identifier in one line of text.

    OCR text (``ocr``) is matched after confusion normalization, and any run of
    exactly nine digits, whatever its separators, is an identifier: a misread
    "I23-45-678S" or "123 45  6789" is still an SSN.
    """
    if ocr:
        normalized = normalize_confusions(line)
        for start, end, digits in _digit_runs(normalized):
            if len(digits) == 9:
                yield start, end, _run_kind(normalized, start, end), digits
            elif len(digits) > 9:
                yield from _embedded_identifiers(normalized, start, end, exact)
        return
    line = line.translate(_PLAIN)
    for m in _SSN.finditer(line):
        yield m.start(), m.end(), "ssn", m.group(1) + m.group(3) + m.group(4)
    for m in _EIN.finditer(line):
        yield m.start(), m.end(), "ein", m.group(1) + m.group(2)
    for m in _LABELED_BARE.finditer(line):
        # A TIN box may hold either kind; only the label can tell.
        label = m.group(0)
        kind = "ssn" if _SSN_LABEL.search(label) else "ein" if _EIN_LABEL.search(label) else "tin"
        yield m.start(1), m.end(1), kind, m.group(1)


def _embedded_identifiers(text: str, start: int, end: int, exact: bool = False):
    """Identifiers in exact SSN (3-2-4), EIN (2-7) or bare (9) group shape
    inside a longer digit run (TAX-9096).

    A label read with confusions joins the number: "TaxID-123-45-6789" reads
    "Tax10-123-45-6789", one 11-digit run that is neither an identifier nor
    a near-identifier, and the whole SSN was sent. Any run of groups in an
    identifier's exact shape inside a longer run is an identifier.
    """
    groups = [(m.start() + start, m.end() + start)
              for m in re.finditer(r"\d+", text[start:end])]
    for shape, kind in (((3, 2, 4), "ssn"), ((2, 7), "ein"), ((9,), "tin")):
        n = len(shape)
        for i in range(len(groups) - n + 1):
            window = groups[i:i + n]
            lengths = tuple(e - s for s, e in window)
            # The first group may be longer: a label read as digits joined to
            # it with no separator ("Tax10" + "123-45-6789"). Its own digits
            # are the last of that group. A lone 9-digit group must be exact.
            if lengths[1:] != shape[1:] or not (
                lengths[0] == shape[0] or (not exact and n > 1 and lengths[0] > shape[0])
            ):
                continue
            s0 = window[0][1] - shape[0]
            e0 = window[-1][1]
            yield s0, e0, kind, re.sub(r"\D", "", text[s0:e0])


def _lines(words: list[Word]) -> list[list[Word]]:
    """Group words into reading lines by vertical overlap, left to right."""
    lines: list[list[Word]] = []
    for w in sorted(words, key=lambda w: (round(w.rect.y0, 0), w.rect.x0)):
        mid = (w.rect.y0 + w.rect.y1) / 2
        for line in lines:
            ref = line[0].rect
            if ref.y0 - 1 <= mid <= ref.y1 + 1:
                line.append(w)
                break
        else:
            lines.append([w])
    return [sorted(line, key=lambda w: w.rect.x0) for line in lines]


def _prefix_end(text: str, start: int, end: int) -> int:
    """Index in `text` where the identifier's last four digits begin."""
    seen = 0
    for i in range(end - 1, start - 1, -1):
        if text[i].isdigit():
            seen += 1
            if seen == 4:
                return i
    return start


def _glyph_columns(page: fitz.Page, rect: fitz.Rect) -> list[tuple[float, float]]:
    """Left/right page x of each inked glyph in a line box, by vertical ink projection."""
    zoom = 4.0
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), clip=rect, colorspace=fitz.csGRAY)
    width, height, samples = pix.width, pix.height, pix.samples
    inked = [any(samples[y * width + x] < 128 for y in range(height)) for x in range(width)]
    glyphs: list[tuple[float, float]] = []
    start = None
    for x, ink in enumerate(inked + [False]):
        if ink and start is None:
            start = x
        elif not ink and start is not None:
            glyphs.append((rect.x0 + start / zoom, rect.x0 + x / zoom))
            start = None
    return glyphs


def _part_rect(word: Word, lo: int, hi: int, page: fitz.Page | None, source: str) -> fitz.Rect:
    """The box of characters [lo, hi) of one word.

    From the text layer the characters are located exactly. OCR may return a
    whole text line as one "word", so its characters are located on the page
    image: glyphs are separated by the ink gaps between them and matched to the
    line's non-space characters in order. When the counts disagree the line is
    split by approximate glyph widths instead.
    """
    if lo <= 0 and hi >= len(word.text):
        return fitz.Rect(word.rect)
    if page is not None and source == "text_layer":
        hits = page.search_for(word.text[lo:hi], clip=word.rect + (-1, -1, 1, 1))
        if hits:
            ordered = sorted(hits, key=lambda r: r.x0)
            return ordered[0] if lo == 0 else ordered[-1]
    if page is not None and source == "ocr":
        glyphs = _glyph_columns(page, word.rect)
        visible = [i for i, ch in enumerate(word.text) if not ch.isspace()]
        if len(glyphs) == len(visible):
            wanted = [n for n, i in enumerate(visible) if lo <= i < hi]
            if wanted:
                x0 = glyphs[wanted[0]][0]
                x1 = glyphs[wanted[-1]][1]
                # Up to halfway into the gap on each side, never onto a neighbour.
                if wanted[0] > 0:
                    x0 = (glyphs[wanted[0] - 1][1] + x0) / 2
                if wanted[-1] + 1 < len(glyphs):
                    x1 = (x1 + glyphs[wanted[-1] + 1][0]) / 2
                return fitz.Rect(x0, word.rect.y0, x1, word.rect.y1)

    # Approximate glyph widths (Helvetica-like): narrow separators and
    # lowercase, wide capitals.
    def weight(ch: str) -> float:
        if ch in "-. /,()'":
            return 0.3
        if ch.islower():
            return 0.5
        if ch.isupper():
            return 0.68
        return 0.56

    weights = [weight(ch) for ch in word.text]
    unit = word.rect.width / max(sum(weights), 1e-6)
    x0 = word.rect.x0 + unit * sum(weights[:lo])
    x1 = word.rect.x0 + unit * sum(weights[:hi])
    # Outward on the redacted side only: the kept last four digits stay whole.
    left = x0 - unit * 0.3
    # Proportional widths are estimates: when the cut is inside the word, run a
    # little into the first kept digit rather than leave a hidden one showing.
    right = x1 + unit * 0.3 if hi >= len(word.text) else x1 + unit * 0.25
    return fitz.Rect(left, word.rect.y0, right, word.rect.y1)


def _segments(line: list[Word]) -> list[tuple[str, fitz.Rect]]:
    """A reading line cut where the gap is wider than the print is high: the
    texts of neighbouring boxes of a form."""
    parts: list[tuple[str, fitz.Rect]] = []
    for w in line:
        if parts and w.rect.x0 - parts[-1][1].x1 <= max(w.rect.height, parts[-1][1].height):
            text, rect = parts[-1]
            parts[-1] = (f"{text} {w.text}", rect | w.rect)
        else:
            parts.append((w.text, fitz.Rect(w.rect)))
    return parts


def _box_label(rect: fitz.Rect, before: str, lines: list[list[Word]]) -> str:
    """The identifier label a bare number at ``rect`` belongs to, or "".

    ``before`` is the text in front of it on its own line. Otherwise the label
    is the nearest print over the number, in its column: other numbers are
    passed (the rows of a table), and the first words found decide. A label may
    be broken over a few lines. A number under no words at all may have its
    label right below, as signature lines do.
    """
    named = None
    for named in _BOX_LABEL.finditer(before):
        pass
    if named and not re.search(r"[^\W\d_]{4}", before[named.end():]):
        return named.group(0)
    if _OTHER_LABEL.search(before):
        return ""

    def column(line: list[Word]) -> tuple[str, fitz.Rect] | None:
        # The words themselves must stand over the number: in a table row the
        # name beside the number above is not its heading.
        if not any(w.rect.x0 < rect.x1 and w.rect.x1 > rect.x0
                   and re.search(r"[^\W\d_]{2}", w.text) for w in line):
            return None
        parts = [(t, r) for t, r in _segments(line) if r.x0 < rect.x1 and r.x1 > rect.x0]
        box = fitz.Rect(parts[0][1])
        for _, r in parts[1:]:
            box |= r
        return " ".join(t for t, _ in parts), box

    text, top = "", None
    over = [line for line in lines if line[0].rect.y1 <= rect.y0 + 0.5 * rect.height]
    for line in sorted(over, key=lambda line: -line[0].rect.y1):
        part = column(line)
        if part is None:
            continue
        if top is not None and top.y0 - part[1].y1 > 0.5 * top.height:
            break  # the print over the label, not a line of it
        text, top = f"{part[0]} {text}", part[1]
        if label := _BOX_LABEL.search(text):
            return label.group(0)
        if text.count(" ") > 12 or _OTHER_LABEL.search(part[0]):
            return ""
    if top is not None:
        return ""
    under = [line for line in lines if 0 <= line[0].rect.y0 - rect.y1 + 2 <= rect.height + 2]
    for line in sorted(under, key=lambda line: line[0].rect.y0):
        if (part := column(line)) and (label := _BOX_LABEL.search(part[0])):
            return label.group(0)
    return ""


def _boxed_identifiers(
    text: str, spans: list[tuple[int, int, Word]], lines: list[list[Word]],
    known: frozenset[str],
) -> Iterable[tuple[int, int, str, str]]:
    """Nine bare digits that only the form's layout names an identifier
    (TAX-15650): the IRS forms hold an SSN without dashes, under its label.

    Also every repeat of a number the document names an identifier elsewhere.
    """
    apart = list(text)
    for (_, end, a), (start, _, b) in zip(spans, spans[1:]):
        if b.rect.x0 - a.rect.x1 > 2 * max(a.rect.height, b.rect.height):
            apart[end:start] = "\n" * (start - end)
    for m in _NINE_DIGITS.finditer("".join(apart)):
        digits = m.group(0).replace(" ", "")
        rect = fitz.Rect()
        for s, e, w in spans:
            if s < m.end() and e > m.start():
                rect |= w.rect
        label = _box_label(rect, text[max(0, m.start() - 60):m.start()], lines)
        if label or digits in known:
            kind = "ssn" if re.match(r"S|ITIN", label, re.IGNORECASE) else (
                "ein" if _EIN_LABEL.search(label) else "tin")
            yield m.start(), m.end(), kind, digits


def find_identifiers(
    page_index: int, words: list[Word], source: str, page: fitz.Page | None = None,
    exact: bool = False, accounts: bool = False, known: frozenset[str] = frozenset(),
) -> list[Found]:
    """Locate identifiers in a page's words, spanning word boundaries.

    `page` lets the boxes to redact be located exactly (text layer) or on the
    page image (OCR lines). With ``accounts`` nine digits OCR read in a row with
    neither an identifier's dashes nor its label are hidden whole: a routing
    number looks the same (TAX-15142). ``known`` numbers are identifiers wherever
    they stand in the text layer.
    """
    found: list[Found] = []
    ocr = source == "ocr"
    groups = _search_groups(words, ocr)
    for line in groups:
        text = ""
        spans: list[tuple[int, int, Word]] = []
        for w in line:
            if text:
                text += " "
            start = len(text)
            text += w.text
            spans.append((start, len(text), w))
        matches = list(_matches(text, ocr, exact))
        if not ocr:
            matches += [
                m for m in _boxed_identifiers(text, spans, groups, known)
                if not any(m[0] < end and start < m[1] for start, end, _, _ in matches)
            ]
        for start, end, kind, digits in matches:
            whole = accounts and ocr and kind == "tin"
            cut = end if whole else _prefix_end(
                normalize_confusions(text) if ocr else text, start, end)
            rects = []
            for s, e, w in spans:
                lo, hi = max(start, s), min(cut, e)
                if lo >= hi:
                    continue
                if ocr and w.rect.height > 1.5 * w.rect.width and len(w.text) >= 4:
                    # Rotated print: which end holds the last four is unknown,
                    # so the whole box goes, last four included.
                    rects.append(fitz.Rect(w.rect) + (-2, -2, 2, 2))
                    continue
                rect = _part_rect(w, lo - s, hi - s, page, source)
                if ocr:
                    # OCR boxes are estimates: widen toward the hidden side, and
                    # at the far end only when the word ends there too.
                    pad = max(1.5, 0.3 * rect.height)
                    rise = 0.15 * rect.height
                    rect = fitz.Rect(rect.x0 - pad, rect.y0 - rise,
                                     rect.x1 + (pad if hi - s >= len(w.text) else 0),
                                     rect.y1 + rise)
                rects.append(rect)
            if rects:
                found.append(Found(page_index, "account" if whole else kind,
                                   "" if whole else digits[-4:], source, tuple(rects), digits))
    return found


def _search_groups(words: list[Word], ocr: bool) -> list[list[Word]]:
    """Reading lines of words, each recognized line on its own (never joined to
    its words), and for OCR also lines joined across a wrapped digit group."""
    groups = _lines([w for w in words if w.kind == "word"])
    groups += [[w] for w in words if w.kind == "line"]
    return _join_digit_lines(groups) if ocr else groups


def _join_digit_lines(groups: list[list[Word]]) -> list[list[Word]]:
    """Join a line that ends in a digit group to the next line, when that one
    starts with digits right below it: an SSN wrapped as "123-45-" / "6789".

    Lines are kept as well; the joined copy is an extra search line.
    """
    numeric_end = re.compile(r"[\dIlOoSsBZGq|][-\u2010-\u2015./ ]*$")
    numeric_start = re.compile(r"^[\dIlOoSsBZGq|]")
    joined = []
    for upper in groups:
        if not upper or not numeric_end.search(normalize_confusions(upper[-1].text)):
            continue
        last = upper[-1].rect
        for lower in groups:
            if lower is upper or not lower or not numeric_start.search(lower[0].text):
                continue
            first = lower[0].rect
            gap = first.y0 - last.y1
            if (-0.2 * last.height <= gap <= 1.5 * last.height
                    and first.x0 <= last.x1 + 2 * last.height
                    and first.x1 >= upper[0].rect.x0 - 2 * last.height):
                joined.append(upper + lower)
    return groups + joined


# ---------------------------------------------------------------------------
# Account and routing numbers (TAX-15142)
# ---------------------------------------------------------------------------

_ACCOUNT_DIGITS = 7
# Digit groups joined by one separator, or by a dash with a space on either
# side. Leaders and double separators do not join, unlike ``_DIGIT_RUN``.
_ACCOUNT_RUN = re.compile(
    r"\d(?:(?:[ \u00a0]?[-\u2010-\u2015\u2212][ \u00a0]?|[ \u00a0./_,\u00b7\u2022])?\d)*"
)
_DASH_END = re.compile(r"[-\u2010-\u2015\u2212]$")
_DAY = r"(?:0?[1-9]|[12]\d|3[01])"
_YEAR = r"(?:19|20)\d{2}"
_DATE = (
    rf"(?:{_DAY}/{_DAY}(?:/(?:{_YEAR}|\d\d))?|{_DAY}/{_YEAR}|{_DAY}-{_DAY}-{_YEAR}"
    rf"|{_DAY}\.{_DAY}\.{_YEAR}|{_YEAR}-{_DAY}-{_DAY}|{_YEAR}/{_DAY}/{_DAY})"
)
# What stays readable. ``_NOT_IDENTIFIER`` is not used here because it also
# exempts parts of account numbers: any 5-4 group as a ZIP+4, "12/34/5678" as a
# date, "021-000-0210" as a phone, and a shape cut out of a longer number
# ("0001-234-567-8901"). Here a shape must stand alone, and be a real date, a
# phone with a valid area code and exchange, a ZIP+4 after its state, or an
# amount with no leading zero and at most eight digits when it has no thousands
# separators. "ID" is left out of the states: it is a label far more often.
_NOT_ACCOUNT = re.compile(
    r"(?<!\d)(?<!\d[-./,])(?:"
    r"(?:\$ ?)?[1-9]\d{0,2}(?:,\d{3})+(?:\.\d{1,4})?"
    r"|\$ ?(?:0|[1-9]\d{0,7})(?:\.\d{2})?"
    r"|(?:0|[1-9]\d{0,7})\.\d{2}"
    rf"|{_DATE}(?: ?[-\u2013\u2014] ?{_DATE})?"
    r"|(?:\+?1[-. ])?(?:\([2-9]\d{2}\) ?[2-9]\d{2}[-.]\d{4}"
    r"|[2-9]\d{2}-[2-9]\d{2}-\d{4}|[2-9]\d{2}\.[2-9]\d{2}\.\d{4})"
    r"|\b(?:A[AEKLPRSZ]|C[AOT]|D[CE]|FL|G[AU]|HI|I[ALN]|K[SY]|LA|M[ADEINOPST]|N[CDEHJMVY]"
    r"|O[HKR]|P[AR]|RI|S[CD]|T[NX]|UT|V[AIT]|W[AIVY])[ ,.]{1,2}\d{5}-\d{4}"
    r")(?![-./,]?\d)"
)
# Years and the numbers of common tax forms: a run made only of these
# ("2024 2025", "2025 1099") says what the paper is.
_YEAR_OR_FORM = re.compile(r"19[5-9]\d|20[0-4]\d|10(?:40|41|65|95|98|99)|1120|5498")
# An identifier with its dashes and no digit joined to it but by a space.
_DASHED_ID = re.compile(r"(?<!\d)(?<!\d[-./_,])\d+(?:-\d+)+(?![-./_,]?\d)")


def _account_spans(text: str) -> Iterable[tuple[int, int, str]]:
    """(start, end, digits) of the numbers of seven or more digits in a line.

    Labelled or not: a label rule misses check MICR lines, table columns and
    values printed under their label. When in doubt the number is masked; the
    shapes of ``_NOT_ACCOUNT`` stay.
    """
    shown = _NOT_ACCOUNT.sub(lambda m: "x" * len(m.group(0)), text)
    for m in _ACCOUNT_RUN.finditer(shown):
        groups = re.findall(r"\d+", m.group(0))
        digits = "".join(groups)
        if len(digits) >= _ACCOUNT_DIGITS and not all(map(_YEAR_OR_FORM.fullmatch, groups)):
            yield m.start(), m.end(), digits


def _line_text(line: list[Word]) -> tuple[str, list[tuple[int, int, Word]]]:
    """A line's text and each word's place in it, with table columns kept apart.

    A gap wider than the line is high separates two cells: it is written as a
    line break, which joins no digits. So is the step to the next line of a
    wrapped pair, unless the first line ends in a dash.
    """
    text, spans = "", []
    for n, w in enumerate(line):
        if n:
            last = line[n - 1]
            if (w.rect.y0 + w.rect.y1) / 2 > last.rect.y1:
                joined = _DASH_END.search(last.text)
            else:
                joined = w.rect.x0 - last.rect.x1 <= max(w.rect.height, last.rect.height)
            text += " " if joined else "\n"
        spans.append((len(text), len(text) + len(w.text), w))
        text += w.text
    return text, spans


def find_accounts(
    page_index: int, words: list[Word], source: str, page: fitz.Page | None,
    identifiers: Iterable[Found] = (),
) -> list[Found]:
    """Numbers of seven or more digits, as boxes to black out whole (TAX-15142).

    ``identifiers`` (those found in the same words) keep their last four
    digits; digits joined to one of them are hidden.
    """
    ocr = source == "ocr"
    # Lines are read as shown: the text layer of a page with /Rotate, and print
    # running up or down the page, are turned first, or every group of a
    # spaced number would be a line of its own.
    turn = page.rotation_matrix if page is not None and page.rotation and not ocr else None
    level: list[Word] = []
    upright: list[Word] = []
    origin: dict[int, tuple[Word, bool]] = {}
    for w in words:
        r = w.rect if turn is None else w.rect * turn
        tall = len(w.text) >= 3 and r.height > 1.1 * r.width
        view = Word(w.text, fitz.Rect(r.y0, r.x0, r.y1, r.x1) if tall else r, w.kind)
        (upright if tall else level).append(view)
        origin[id(view)] = (w, tall)

    found: list[Found] = []
    for line in [*_search_groups(level, True), *_search_groups(upright, True)]:
        printed, spans = _line_text(line)
        text = normalize_confusions(printed) if ocr else printed

        def boxes(start: int, end: int) -> list[fitz.Rect]:
            rects = []
            for s, e, view in spans:
                lo, hi = max(start, s), min(end, e)
                if lo >= hi or not any(c.isdigit() for c in text[lo:hi]):
                    continue
                w, tall = origin[id(view)]
                rect = fitz.Rect(w.rect) if tall else _part_rect(w, lo - s, hi - s, page, source)
                if ocr:
                    # OCR boxes are estimates: widen all around, as for a reference.
                    pad, rise = max(1.5, 0.3 * rect.height), 0.15 * rect.height
                    rect = rect + (-pad, -rise, pad, rise)
                rects.append(rect)
            return rects

        kept = []
        for start, end, _, digits in _matches(printed.replace("\n", " "), ocr):
            # Only one that was really found: its own boxes hide its prefix.
            here = [origin[id(v)][0].rect for s, e, v in spans if s < end and start < e]
            if any(f.last4 == digits[-4:] and any(r.intersects(h) for r in f.rects for h in here)
                   for f in identifiers):
                kept.append((start, end))
        searched = text
        for start, end in kept:
            dashed = _DASHED_ID.match(text, start)
            if dashed and dashed.end() == end:
                searched = searched[:start] + "x" * (end - start) + searched[end:]
        for start, end, digits in _account_spans(searched):
            rects, at = [], start
            for s, e in sorted(kept):
                if s < end and at < e:
                    rects += boxes(at, s)
                    at = max(at, e)
            rects += boxes(at, end)
            if rects:
                found.append(Found(page_index, "account", "", source, tuple(rects), digits))
    return _merged(found)


def _merged(hits: list[Found]) -> list[Found]:
    """One entry for a number read as a word, in its line and in a wrapped pair."""
    out: list[Found] = []
    for hit in hits:
        for n, f in enumerate(out):
            if (hit.digits in f.digits or f.digits in hit.digits) and any(
                a.intersects(b) for a in f.rects for b in hit.rects
            ):
                out[n] = replace(f, rects=f.rects + hit.rects,
                                 digits=max(f.digits, hit.digits, key=len))
                break
        else:
            out.append(hit)
    return out


def _around_boxes(words: list[Word], boxes: list[fitz.Rect]) -> list[Word]:
    """The words of a redacted page with our black boxes put back between them.

    What stood on both sides of a box must not read as one number. A box no
    digits are left under becomes a mark; a recognized line that runs into a
    box is broken at its spaces, since one of them may be the box.
    """
    def empty(box: fitz.Rect) -> bool:
        return not any(
            any(c.isdigit() for c in w.text)
            and box.contains(fitz.Point((w.rect.x0 + w.rect.x1) / 2, (w.rect.y0 + w.rect.y1) / 2))
            for w in words if w.kind == "word"
        )

    out = [
        replace(w, text=re.sub(r"\s", "\n", w.text))
        if w.kind == "line" and any(w.rect.intersects(b) for b in boxes) else w
        for w in words
    ]
    return out + [Word("\u25a0", fitz.Rect(b)) for b in boxes if empty(b)]


def _accounts_left(
    page_index: int, words: list[Word], source: str, page: fitz.Page, found: list[Found]
) -> list[Found]:
    """Numbers still readable on a redacted page; ``found`` is what was masked there.

    Two searches: any number of seven or more digits, and the digits of every
    masked number anywhere on a line, however they are spaced.
    """
    kept = [(f.last4, r) for f in found if f.last4 for r in f.rects]

    def is_kept(w: Word) -> bool:
        # The last four digits we left, or what the box edge left of them.
        digits = re.sub(r"\D", "", w.text)
        reach = min(w.rect.width, w.rect.height)
        return bool(digits) and any(
            last4.endswith(digits) and w.rect.intersects(r + (-reach, -reach, reach, reach))
            for last4, r in kept
        )

    others = [Word(re.sub(r"\d", "x", w.text), w.rect, w.kind) if is_kept(w) else w for w in words]
    boxes = [r for f in found for r in f.rects]
    left = find_accounts(page_index, _around_boxes(others, boxes), source, page)
    for line in _search_groups(words, True):
        text = " ".join(w.text for w in line)
        if source == "ocr":
            text = normalize_confusions(text)
        digits = re.sub(r"\D", "", _NOT_ACCOUNT.sub("", text))
        left += [f for f in found if f.digits and f.digits in digits]
    return left


def text_layer_words(page: fitz.Page, outside: bool = False) -> list[Word]:
    """The page's words; ``outside`` adds those past its visible edge, which a
    viewer does not show but the file still holds (a cropped page)."""
    whole = {
        "clip": fitz.INFINITE_RECT(),
        "flags": fitz.TEXTFLAGS_WORDS & ~fitz.TEXT_MEDIABOX_CLIP,
    } if outside else {}
    return [Word(w[4], fitz.Rect(w[:4])) for w in page.get_text("words", **whole)]


def has_usable_text_layer(page: fitz.Page) -> bool:
    text = page.get_text().strip()
    if len(text) < _MIN_TEXT_CHARS:
        return False
    tokens = text.split()
    return bool(tokens) and sum(len(t) for t in tokens) / len(tokens) >= _MIN_AVG_TOKEN_LEN


def needs_ocr(page: fitz.Page) -> bool:
    if not has_usable_text_layer(page):
        return True
    area = abs(page.rect)
    if area == 0:
        return False
    covered = 0.0
    for info in page.get_image_info():
        covered += abs(fitz.Rect(info["bbox"]) & page.rect)
    return covered / area >= _IMAGE_COVERAGE_FOR_OCR


def _image_rects(page: fitz.Page) -> list[fitz.Rect]:
    """The visible part of every picture on the page, in shown points."""
    rects = [fitz.Rect(i["bbox"]) * page.rotation_matrix & page.rect
             for i in page.get_image_info()]
    return [r for r in rects if not r.is_empty]


def _has_picture(page: fitz.Page) -> bool:
    """A picture large enough to print a number the text layer does not carry."""
    covered = sum(abs(r) for r in _image_rects(page))
    return covered >= _IMAGE_COVERAGE_FOR_ACCOUNTS * abs(page.rect)


def account_copy_needs_ocr(pdf_bytes: bytes) -> bool:
    """Whether a copy without account numbers needs OCR: judged on the pages as
    ``redact_identifiers`` will read them, a picture in a stamp included."""
    doc = fitz.open(stream=_print_only(pdf_bytes), filetype="pdf")
    return any(needs_ocr(page) or _has_picture(page) for page in doc)


OcrWords = Callable[[bytes, list[int]], dict[int, list[Word]]]
"""(pdf bytes, page indices) → words per page, boxes in shown page points.

Shown points are the page as rendered, /Rotate applied (``page.rect``), the
frame RapidOCR reads in: reading lines run left to right there, and
``unread_text`` renders the same way. Boxes go to the unrotated frame only
where they are drawn (``_drawn_box``) and for the client-fill detector
(``client_hidden_report``); TAX-13087.
"""


def ocr_words(pdf_bytes: bytes, pages: list[int]) -> dict[int, list[Word]]:
    """Words of the page images, read by RapidOCR."""
    return rapid_ocr_words(pdf_bytes, pages)


def rapid_ocr_words(pdf_bytes: bytes, pages: list[int]) -> dict[int, list[Word]]:
    """RapidOCR words through the shared OCR workers; no search layer is built."""
    from app.services import rapid_ocr

    result = rapid_ocr.ocr_pages(
        pdf_bytes, pages, force_ocr=True, with_pdf=False, low_confidence=True
    )
    return _words(result, pdf_bytes)


# Every page OCR read is checked for print that OCR did not turn into words.
# A false refusal costs a manual review; a false pass leaks an identifier, so
# any single test below refuses.
#
# Marks. The page is rendered at the OCR DPI in grayscale and compared with
# its own background, a 31x31 median filter (robust to print, which never fills
# half a window, and to paper tone and shading). A pixel is a mark when it is
# more than _MARK_CONTRAST levels darker. 6 levels catches light-gray print up
# to gray 246 on white at 4 pt and stays above sigma-4 sensor noise. Solid
# black areas (redaction boxes, black bars) carry no readable print and are
# removed first: their interior survives a 9x9 opening, strokes do not.
#
# Components. Connected marks with a side of at least 5 px and 6 px of area. A
# *speck* (both sides <= 10 px, area <= 80) is dust or a noise cluster. *Line
# art* — rules (thinner than 4 px, longer than 30 px) and box grids (longer
# than 150 px, under 15% filled) — is form structure, not print.
#
# Coverage. A component is read when at least half of its pixels fall inside
# OCR word boxes widened by max(4 px, 30% of the box height). Of the components
# that are not read and not line art, the page refuses when:
# (a) one is a merged word or line: at least 2.5x longer than wide, either
#     orientation, no size cap (blur merges a whole SSN into one blob);
# (b) two glyph-sized ones (side 5-150 px) sit next to each other on one line,
#     horizontally or vertically (rotated print): centers within half a glyph
#     across the line, gap at most 1.5 glyph sizes along it;
# (c) together, outside specks, they cover more than 0.01% of the page (~440
#     px on Letter at 216 DPI).
#
# Measured on 216-DPI renders of 200-DPI scans: "123-45-6789" at 4-10 pt and
# grays 0-246, blurred (sigma 1-3) or rotated 90/270 degrees, refuses when OCR
# missed it; a blank page, sigma-4 noise and up to 200 dust specks pass.
_MARK_CONTRAST = 6
_BACKGROUND_WINDOW = 31
_SOLID_BLACK, _SOLID_KERNEL = 40, 9
_MIN_SIDE, _MIN_AREA = 5, 6
_GLYPH_MAX_SIDE = 150
_SPECK_MAX_SIDE, _SPECK_MAX_AREA = 10, 80
_ID_MIN_RUN = 4
_ID_MIN_DIGITS = 9
_DIGIT_MIN_SIZE, _DIGIT_MAX_SIZE = 10, 60
_DIGIT_MIN_CONTRAST = 18
_DARK_REGION = 200
_SHAPE_TONE = 0.35
_SHAPE_RING = 0.25
_READ_FRACTION = 0.5


def _identifier_run(components, along: int) -> bool:
    """A run of print along one line that could hold an identifier.

    along=0 is a horizontal line, 1 a vertical one (rotated print). Marks that
    are flat across the line (at most 4 px: dot leaders, dashes, rules) are not
    print here. Neighbours: centers within half a glyph size across the line,
    gap at most 1.5 glyph sizes along it. A mark holds about
    length / (0.6 x size) digits, so a merged blob counts as several. True when
    a run has _ID_MIN_RUN marks or _ID_MIN_DIGITS digit-equivalents.
    """
    across = 1 - along
    marks = sorted(
        (c for c in components if 4 < c[2 + across] <= _GLYPH_MAX_SIDE),
        key=lambda c: c[along],
    )
    parent = list(range(len(marks)))
    count = [1] * len(marks)
    # Thin bars (under 7 px across) are not merged digits, however long.
    digits = [
        max(1, round(c[2 + along] / (0.6 * c[2 + across]))) if c[2 + across] >= 7 else 1
        for c in marks
    ]
    if any(d >= _ID_MIN_DIGITS for d in digits):
        return True

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for index, first in enumerate(marks):
        for offset in range(index + 1, len(marks)):
            second = marks[offset]
            gap = second[along] - (first[along] + first[2 + along])
            if gap > 1.5 * _GLYPH_MAX_SIDE:
                break  # sorted along the line: every later mark is farther
            size = max(first[2 + across], second[2 + across])
            if gap > 1.5 * size:
                continue
            first_center = first[across] + first[2 + across] / 2
            second_center = second[across] + second[2 + across] / 2
            if abs(first_center - second_center) >= 0.5 * size:
                continue
            a, b = root(index), root(offset)
            if a == b:
                continue
            parent[b] = a
            count[a] += count[b]
            digits[a] += digits[b]
            if count[a] >= _ID_MIN_RUN or digits[a] >= _ID_MIN_DIGITS:
                return True
    return False


def _part_of_larger_shape(gray, background, labels, i, x, y, w, h) -> bool:
    """A mark that continues, at the same tone, into unmarked surroundings.

    The 31-px median background absorbs most of a large filled shape (a logo,
    a shaded box), leaving only its corners as marks. Such a corner has the
    tone of a good part (_SHAPE_RING) of the pixels around it; print — dark
    on paper, dark inside a shaded box, light on a dark fill — differs from
    nearly all of its surroundings.
    """
    import cv2
    import numpy as np

    pad = 3
    y0, y1 = max(0, y - pad), min(gray.shape[0], y + h + pad)
    x0, x1 = max(0, x - pad), min(gray.shape[1], x + w + pad)
    own = (labels[y0:y1, x0:x1] == i).astype(np.uint8)
    ring = (cv2.dilate(own, np.ones((2 * pad + 1, 2 * pad + 1), np.uint8)) > 0) & (own == 0)
    region = gray[y0:y1, x0:x1].astype(np.int16)
    if not ring.any():
        return False
    mark = float(np.median(region[own > 0]))
    base = float(np.median(background[y0:y1, x0:x1][own > 0]))
    # Print stands out from all its surroundings; a shape's corner continues,
    # at its own tone, into the unmarked rest of the shape.
    if abs(mark - base) < 12:
        return False  # faint print; a shape this light never counts as digits
    tolerance = max(4.0, _SHAPE_TONE * abs(mark - base))
    same = np.abs(region[ring] - mark) < tolerance
    return float(same.mean()) >= _SHAPE_RING


def _digit_budget(unread) -> int:
    """Digit-equivalents in digit-sized unread marks, upright or rotated.

    A mark is digit-sized when its height across the line is 10-60 px (a digit
    of about 5-28 pt at 216 DPI; dust specks stay under 10 px) and it is
    printed, not noise: at its darkest it differs from the background by at
    least _DIGIT_MIN_CONTRAST levels (gray 237 on white; sensor noise stays
    below). A mark holds about length / (0.6 x height) digits. The larger of
    the upright and the rotated reading counts.
    """
    def digits(c, along):
        across = 1 - along
        length, size = c[2 + along], c[2 + across]
        if not _DIGIT_MIN_SIZE <= size <= _DIGIT_MAX_SIZE or c[5] < _DIGIT_MIN_CONTRAST:
            return 0
        # A small round filled blob is dust: a single digit is taller than
        # wide, and merged digits are larger.
        if (max(c[2], c[3]) <= 14 and 0.75 <= c[2] / c[3] <= 1.33
                and c[4] >= 0.6 * c[2] * c[3]):
            return 0
        return 1 if length <= 0.9 * size else max(1, round(length / (0.6 * size)))

    return max(sum(digits(c, 0) for c in unread), sum(digits(c, 1) for c in unread))


def _is_box_outline(component) -> bool:
    """An empty rectangular frame: nearly all its pixels lie on its bounding box.

    A checkbox or field frame qualifies; a glyph does not — even "0" or "O"
    touches its box only at four points, and a filled square is not hollow.
    """
    import numpy as np

    h, w = component.shape
    if min(w, h) < 12 or not 0.7 <= w / h <= 1.43 and min(w, h) < 24:
        return False
    border = np.zeros_like(component)
    band = max(2, round(min(w, h) * 0.12))
    border[:band, :] = border[-band:, :] = border[:, :band] = border[:, -band:] = True
    pixels = component.sum()
    on_border = (component & border).sum()
    hollow = pixels < 0.6 * w * h
    return bool(hollow and on_border >= 0.9 * pixels)


def unread_text(
    pdf_bytes: bytes, page_index: int, dpi: float, words: list[Word] | None = None
) -> dict:
    """Print on the page that OCR word boxes do not cover; see the notes above.

    ``text_like`` is True when the page must be refused.
    """
    import cv2
    import numpy as np

    from app.services import rapid_ocr
    from app.services.pdf_service import _open_pdf

    zoom = dpi / 72
    with rapid_ocr.FITZ_LOCK:
        with _open_pdf(pdf_bytes) as doc:
            page = doc[page_index]
            pix = page.get_pixmap(
                matrix=fitz.Matrix(zoom, zoom), colorspace=fitz.csGRAY, alpha=False
            )
            gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
            gray = gray.copy()
            sx, sy = pix.width / page.rect.width, pix.height / page.rect.height
    # Our own black boxes do not darken the background (TAX-9096); they stay
    # black in `gray`, so the solid-area removal below still drops them.
    paper = gray.copy()
    _erase_own_fills(paper, _OWN_FILLS.get().get(page_index, []), sx, sy)
    background = cv2.medianBlur(paper, _BACKGROUND_WINDOW)
    contrast = np.abs(background.astype(np.int16) - gray)
    marks = ((background.astype(np.int16) - gray) > _MARK_CONTRAST).astype(np.uint8)
    kernel = np.ones((_SOLID_KERNEL, _SOLID_KERNEL), np.uint8)
    solid = cv2.morphologyEx((gray <= _SOLID_BLACK).astype(np.uint8), cv2.MORPH_OPEN, kernel)
    marks[cv2.dilate(solid, np.ones((7, 7), np.uint8)) > 0] = 0
    # Inverted print: inside dark regions (black or gray fills, a redaction box
    # included) light marks are print too — white on black, white on gray.
    # The region is eroded so the paper just outside a dark area is not print.
    dark = cv2.erode((background < _DARK_REGION).astype(np.uint8), np.ones((11, 11), np.uint8))
    light = (gray.astype(np.int16) - background) > _MARK_CONTRAST
    marks[(dark > 0) & light] = 1
    # Faint print breaks into stroke fragments; a 3x3 closing rejoins them.
    marks = cv2.morphologyEx(marks, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    read = np.zeros_like(marks)
    for word in words or []:
        height = word.rect.height * sy
        margin = max(4.0, 0.3 * height)
        x0 = int(max(0, word.rect.x0 * sx - margin))
        y0 = int(max(0, word.rect.y0 * sy - margin))
        x1 = int(min(read.shape[1], word.rect.x1 * sx + margin + 1))
        y1 = int(min(read.shape[0], word.rect.y1 * sy + margin + 1))
        read[y0:y1, x0:x1] = 1

    count, labels, stats, _ = cv2.connectedComponentsWithStats(marks, 8)
    height_px, width_px = marks.shape
    if count > 1:
        inside = np.bincount(labels[read > 0].ravel(), minlength=count)
    else:
        inside = np.zeros(1, dtype=np.int64)
    unread = []
    for i in range(1, count):
        x, y, w, h, area = (int(v) for v in stats[i][:5])
        if max(w, h) < _MIN_SIDE or area < _MIN_AREA:
            continue
        if min(w, h) <= 4 and max(w, h) >= 8 * min(w, h):
            continue  # a rule
        if max(w, h) > _GLYPH_MAX_SIDE and area < 0.15 * w * h:
            continue  # a box grid
        if _is_box_outline(labels[y:y + h, x:x + w] == i):
            continue  # a checkbox or field frame
        if max(w, h) <= 15 and (x == 0 or y == 0 or x + w >= width_px or y + h >= height_px):
            continue  # a small mark cut by the page edge: a scan border artifact
        if inside[i] >= _READ_FRACTION * area:
            continue
        own = labels[y:y + h, x:x + w] == i
        if _part_of_larger_shape(gray, background, labels, i, x, y, w, h):
            continue  # a corner of a large filled shape (logo, shaded box)
        peak = int(contrast[y:y + h, x:x + w][own].max())
        unread.append((x, y, w, h, area, peak))

    def speck(c):
        return max(c[2], c[3]) <= _SPECK_MAX_SIDE and c[4] <= _SPECK_MAX_AREA

    reasons = []
    # Identifier-shaped unread print: a run of at least _ID_MIN_RUN marks, or
    # any run (a merged blob included) long enough for about nine digits.
    if _identifier_run(unread, 0) or _identifier_run(unread, 1):
        reasons.append("identifier_shaped")
    # Page budget: digit-sized unread marks anywhere on the page, whatever the
    # gaps, dot leaders, boxes or line breaks between them.
    budget = _digit_budget(unread)
    if budget >= _ID_MIN_DIGITS:
        reasons.append("digit_budget")
    ink = sum(c[4] for c in unread if not speck(c)) / marks.size
    return {
        "unread_digits": budget,
        "unread_components": len(unread),
        "unread_ink_fraction": ink,
        "regions": [
            [round(c[0] / sx, 1), round(c[1] / sy, 1), round(c[2] / sx, 1), round(c[3] / sy, 1)]
            for c in unread if not speck(c)
        ][:20],
        "reasons": reasons,
        "text_like": bool(reasons),
    }


def _erase_own_fills(gray, rects, sx: float, sy: float) -> None:
    """Paint this module's own black boxes, in place, in the paper tone around them.

    Used for the background estimate only. A box carries no print: its pixels
    and the image under it were blanked. Counted in the background, two boxes
    on neighbouring table rows make the median background between them dark,
    and the paper strip and rule between them read as light print on a dark
    fill — an "unread identifier" of our own making (TAX-9096: 1095-A
    covered-individual rows at 200 and 300 DPI). Marks are still taken from
    the page as rendered, so print beside a box is tested as before, and a
    dark fill that is not ours keeps its light-print test.
    """
    import cv2
    import numpy as np

    if not rects:
        return
    height, width = gray.shape
    mask = np.zeros_like(gray, dtype=np.uint8)
    boxes = []
    for r in rects:
        # Two pixels outward: the box edge is anti-aliased, and the image
        # pixels blanked under it follow the scan's own (coarser) grid.
        x0, y0 = max(0, int(r.x0 * sx) - 2), max(0, int(r.y0 * sy) - 2)
        x1, y1 = min(width, int(r.x1 * sx) + 3), min(height, int(r.y1 * sy) + 3)
        if x1 > x0 and y1 > y0:
            mask[y0:y1, x0:x1] = 1
            boxes.append((x0, y0, x1, y1))
    ring_kernel = np.ones((9, 9), np.uint8)
    fills = []
    for x0, y0, x1, y1 in boxes:
        own = np.zeros_like(mask)
        own[y0:y1, x0:x1] = 1
        ring = (cv2.dilate(own, ring_kernel) > 0) & (mask == 0)
        fills.append(int(np.median(gray[ring])) if ring.any() else 255)
    for (x0, y0, x1, y1), tone in zip(boxes, fills):
        gray[y0:y1, x0:x1] = tone


def text_like_marks(pdf_bytes: bytes, page_index: int, dpi: float) -> dict:
    """The unread-print test for a page OCR read no word from."""
    return unread_text(pdf_bytes, page_index, dpi, [])


def _words(result: dict, pdf_bytes: bytes) -> dict[int, list[Word]]:
    """Words per page; refuses any page OCR could not be trusted to have read.

    A ``failed`` page always refuses. Every other page refuses when it shows
    print that no OCR word covers (``unread_text``): words OCR found elsewhere
    on the page are no evidence about the line it missed.
    """
    failed = sorted(p["page_index"] for p in result["pages"] if p.get("status") == "failed")
    if failed:
        raise RedactionIncompleteError(
            f"OCR failed on page(s) {failed}; identifiers there cannot be ruled out"
        )
    dpi = (result.get("provenance") or {}).get("render_dpi") or 216
    def word(w, kind="word"):
        box = w["bbox"]
        return Word(w["text"], fitz.Rect(box["x"], box["y"], box["x"] + box["w"],
                                         box["y"] + box["h"]), kind)

    out: dict[int, list[Word]] = {}
    for page in result["pages"]:
        # Words below the review threshold, and whole recognized lines
        # (RapidOCR may split a read line into fragments), are searched and
        # count as read print: an uncertain reading of an SSN is redacted.
        out[page["page_index"]] = [
            *(word(w) for w in page["words"]),
            *(word(w) for w in page.get("_low_confidence_words", [])),
            *(word(w, "line") for w in page.get("_lines", [])),
        ]
    unread = []
    for index, words in out.items():
        check = unread_text(pdf_bytes, index, dpi, words)
        if check["text_like"]:
            log.warning("redaction_unread_text", page_index=index, reasons=check["reasons"],
                        regions=check["regions"])
            unread.append(index)
    if unread:
        raise RedactionIncompleteError(
            f"page(s) {sorted(unread)} contain text OCR did not read; "
            "identifiers there cannot be ruled out"
        )
    return out


def _as_pdf(data: bytes, media_type: str) -> bytes:
    if media_type == "application/pdf":
        return data
    image = fitz.open(stream=data, filetype=media_type.split("/")[-1])
    pdf = image.convert_to_pdf()
    pdf = _fit_image_pages(pdf)
    try:
        with _LEVELLING:
            return _straighten_image_pages(pdf)
    except Exception as e:  # the page as it was is judged as before
        log.warning("redaction_straighten_failed", error_type=type(e).__name__)
        return pdf


# A photo turned by a few degrees (TAX-13795): its form rules and its sheet
# edge break into slivers that the unread-print check reads as digits, and
# the page refused. An image page turned by _SKEW_MIN_DEG to _SKEW_MAX_DEG is
# turned back before OCR. The angle is the one whose row profile of the print
# is sharpest (text lines and rules line up with the rows); it must beat the
# page as it is by _SKEW_MIN_GAIN, or the page stays as it was.
_SKEW_MIN_DEG, _SKEW_MAX_DEG = 0.5, 10.0
_SKEW_MIN_GAIN = 1.15
_SKEW_PROBE_SIDE = 1200
# Perspective leaves the sides of a levelled sheet a degree or so off, so the
# edge against the desk still breaks into slivers. The desk around the sheet is
# painted in the tone of the paper next to it, with _DESK_EDGE_PX of the sheet's
# edge. It is painted in the page itself: what the checks no longer see is not
# sent either. So only what is surely desk is painted, and any other surround
# stays, with the page judged as before. A plain desk:
# - is most of the image frame and at least _DESK_MIN_STEP levels darker than
#   the paper, but lighter than _DESK_MIN_TONE: on a darker desk a black box
#   the client drew up to the sheet's edge would pass for desk;
# - is one even tone, _DESK_TONE_SPREAD at most from its median: a shadowed
#   part of the sheet has its own tone;
# - has no digit-sized mark on it, faint ones included: _DESK_MARK_CONTRAST is
#   taken after a blur that brings sensor noise below it;
# - does not bite into the sheet: a photographed sheet has straight sides;
# - has no print as dark as itself in the strip of the sheet painted with it.
_DESK_MIN_STEP = 40
_DESK_MIN_TONE = 80
_DESK_TONE_SPREAD = 16
_DESK_MARK_CONTRAST = 4
_DESK_EDGE_PX = 6
# One page at a time. Levelling a 12 MP phone photo holds about 0.85 GB for
# five seconds, the photos of one upload arrive together, and each is masked in
# its own thread: five at once would take the whole 4 GB engine host.
_LEVELLING = threading.Lock()


def _skew_angle(gray) -> float | None:
    """Degrees to turn the image counterclockwise so its lines run level, or
    None when it is level already or the evidence is weak."""
    import cv2
    import numpy as np

    scale = min(1.0, _SKEW_PROBE_SIDE / max(gray.shape))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    # Print: darker than its neighbourhood. A flat desk or paper tone is not.
    ink = cv2.adaptiveThreshold(small, 1, cv2.ADAPTIVE_THRESH_MEAN_C,
                                cv2.THRESH_BINARY_INV, 25, 15)
    if ink.sum() < 0.002 * ink.size:
        return None
    h, w = ink.shape
    center = (w / 2, h / 2)

    def sharpness(angle: float) -> float:
        turn = cv2.getRotationMatrix2D(center, angle, 1.0)
        rows = cv2.warpAffine(ink, turn, (w, h), flags=cv2.INTER_NEAREST).sum(axis=1)
        return float(np.square(np.diff(rows.astype(np.float64))).sum())

    coarse = np.arange(-_SKEW_MAX_DEG, _SKEW_MAX_DEG + 1e-9, 0.25)
    best = max(coarse, key=sharpness)
    fine = np.arange(best - 0.25, best + 0.25 + 1e-9, 0.05)
    best = float(max(fine, key=sharpness))
    if abs(best) < _SKEW_MIN_DEG or sharpness(best) < _SKEW_MIN_GAIN * sharpness(0.0):
        return None
    return best


def _without_plain_desk(rgb):
    """The image with a plain desk around the sheet painted as paper, or the
    image as it is when there is no such desk."""
    import cv2
    import numpy as np

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    tone = cv2.medianBlur(gray, _BACKGROUND_WINDOW)
    frame = np.concatenate([tone[0], tone[-1], tone[:, 0], tone[:, -1]])
    desk_tone, paper_tone = float(np.median(frame)), float(np.percentile(tone, 90))
    if paper_tone - desk_tone < _DESK_MIN_STEP or desk_tone < _DESK_MIN_TONE:
        return rgb
    alike = (np.abs(tone - desk_tone) <= _DESK_TONE_SPREAD).astype(np.uint8)
    _, labels = cv2.connectedComponents(alike, connectivity=8)
    edge = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    desk = (np.isin(labels, np.unique(edge[edge > 0]))).astype(np.uint8)
    edge_kernel = np.ones((2 * _DESK_EDGE_PX + 1,) * 2, np.uint8)

    # Print or texture on the desk, or print on a part of the sheet taken for it.
    soft = cv2.GaussianBlur(gray, (0, 0), 2).astype(np.int16)
    marks = ((np.abs(soft - tone) > _DESK_MARK_CONTRAST)
             & (cv2.erode(desk, edge_kernel) > 0)).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(marks, 8)
    if count > 1 and int(stats[1:, 2:4].max()) >= _DIGIT_MIN_SIZE:
        return rgb

    # A bite out of the sheet's outline is part of the sheet, not desk.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(1 - desk, 8)
    if count < 2:
        return rgb
    sheet = (labels == 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())).astype(np.uint8)
    outline, _ = cv2.findContours(sheet, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = np.zeros_like(sheet)
    cv2.fillConvexPoly(hull, cv2.convexHull(outline[0]), 1)
    if cv2.morphologyEx(hull & desk, cv2.MORPH_OPEN, edge_kernel).any():
        return rgb

    # Print in the strip of the sheet's edge that is painted with the desk. Its
    # first two pixels are the edge itself, as dark as the desk on any photo.
    painted = cv2.dilate(desk, edge_kernel)
    strip = painted & (1 - cv2.dilate(desk, np.ones((5, 5), np.uint8)))
    ink = ((gray <= desk_tone + _DESK_TONE_SPREAD) & (strip > 0)).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    if count > 1 and int(stats[1:, 2:4].max()) >= _DESK_EDGE_PX // 2:
        return rgb

    desk = painted
    if desk.all():
        return rgb
    # Each desk pixel takes the tone of the nearest paper, so no edge is left.
    _, nearest = cv2.distanceTransformWithLabels(
        desk, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
    )
    paper = desk == 0
    tones = np.zeros((int(nearest.max()) + 1, 3), np.uint8)
    tones[nearest[paper]] = cv2.medianBlur(rgb, _BACKGROUND_WINDOW)[paper]
    return np.where(paper[..., None], rgb, tones[nearest])


def _straighten_image_pages(pdf: bytes) -> bytes:
    """Turn each turned image page level (see _skew_angle); others unchanged.

    The new page is the old one rendered at the OCR DPI and turned, one image
    pixel per render pixel, on a canvas large enough to keep every corner; the
    uncovered corners take the tone of the image frame, so they add no edge.
    """
    import cv2
    import numpy as np

    from app.services.rapid_ocr import MAX_DPI, MAX_RENDER_PIXELS

    zoom = MAX_DPI / 72
    doc = fitz.open(stream=pdf, filetype="pdf")
    out = fitz.open()
    changed = False
    for page in doc:
        if len(page.get_image_info()) != 1 or page.get_text().strip():
            out.insert_pdf(doc, from_page=page.number, to_page=page.number)
            continue
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), colorspace=fitz.csRGB, alpha=False)
        rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
        angle = _skew_angle(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        if angle is None:
            out.insert_pdf(doc, from_page=page.number, to_page=page.number)
            continue
        h, w = rgb.shape[:2]
        rad = math.radians(abs(angle))
        new_w = int(math.ceil(w * math.cos(rad) + h * math.sin(rad)))
        new_h = int(math.ceil(h * math.cos(rad) + w * math.sin(rad)))
        fit = min(1.0, math.sqrt(MAX_RENDER_PIXELS / (new_w * new_h * 1.01)))
        turn = cv2.getRotationMatrix2D((w / 2, h / 2), angle, fit)
        new_w, new_h = int(new_w * fit), int(new_h * fit)
        turn[0, 2] += new_w / 2 - w / 2
        turn[1, 2] += new_h / 2 - h / 2
        frame = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
        fill = tuple(int(v) for v in np.median(frame, axis=0))
        level = cv2.warpAffine(rgb, turn, (new_w, new_h), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
        level = _without_plain_desk(level)
        ok, png = cv2.imencode(".png", cv2.cvtColor(level, cv2.COLOR_RGB2BGR))
        if not ok:
            raise ValueError("PNG encoding failed")
        target = out.new_page(width=new_w / zoom, height=new_h / zoom)
        target.insert_image(target.rect, stream=png.tobytes())
        log.info("redaction_image_straightened", page_index=page.number,
                 degrees=round(angle, 2))
        changed = True
    return out.tobytes() if changed else pdf


def _fit_image_pages(pdf: bytes) -> bytes:
    """Size each image page so OCR can render it (TAX-9096).

    A page takes its size from the image's DPI. A photo or a scan saved with
    no DPI, or with 72 DPI, becomes a page of several feet; rendered at the
    OCR DPI it passed the render pixel limit, OCR "failed" and the image was
    refused — every phone photo among them. Such a page is replaced by a
    page whose image is the original page RENDERED at the image's own pixel
    size, or smaller when that is over the limit: transparency is flattened
    on white and the photo's orientation kept, as the original page shows
    them. The new page is exactly what OCR reads at the OCR DPI (one image
    pixel per render pixel), so the model is never sent detail that the
    checks did not see. An image whose page renders within the limit keeps
    its page, so its reading does not change.
    """
    from app.services.rapid_ocr import MAX_DPI, MAX_RENDER_PIXELS

    zoom = MAX_DPI / 72

    def fits(rect: fitz.Rect) -> bool:
        return math.ceil(rect.width * zoom) * math.ceil(rect.height * zoom) <= MAX_RENDER_PIXELS

    doc = fitz.open(stream=pdf, filetype="pdf")
    if all(fits(p.rect) for p in doc):
        return pdf
    out = fitz.open()
    for page in doc:
        if fits(page.rect):
            out.insert_pdf(doc, from_page=page.number, to_page=page.number)
            continue
        infos = page.get_image_info()
        if len(infos) != 1:
            raise RedactionIncompleteError("an image page could not be prepared for OCR")
        info = infos[0]
        box = fitz.Rect(info["bbox"])
        # The image's own resolution on this page, whatever its orientation.
        native = max(info["width"], info["height"]) / max(box.width, box.height, 1e-6)
        # Render pixels at native resolution, capped one pixel short of the limit.
        pixels = page.rect.width * native * page.rect.height * native
        scale = native * min(1.0, math.sqrt(MAX_RENDER_PIXELS / (pixels * 1.01)))
        pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        target = out.new_page(width=pix.width / zoom, height=pix.height / zoom)
        target.insert_image(target.rect, pixmap=pix)
    return out.tobytes()


def _print_only(pdf_bytes: bytes) -> bytes:
    """The same pages with nothing in the file but what is printed on them.

    A number also lives in a form field, a sticky note, the metadata, an
    attachment, a link, a bookmark or a script, where no box reaches it
    (TAX-15142). Fields and annotations become print, searched like the rest;
    then only the pages' own content is copied to a new document, so whatever
    else the document carries stays behind without being listed here. Notes in
    a page's own drawing code (alternate text of a figure) are not print and
    are copied with it. A layer that was off is print here, and searched.
    """
    source = fitz.open(stream=pdf_bytes, filetype="pdf")
    if source.is_encrypted:
        # Copying would answer with unreadable pages as if they were clean.
        raise ValueError("document closed or encrypted")
    source.bake()
    doc = fitz.open()
    doc.insert_pdf(source, links=False, annots=False, widgets=False)
    # Images and drawings bring their own metadata along with the page, and
    # layers their names.
    for xref in range(1, doc.xref_length()):
        if doc.xref_get_key(xref, "Type")[1] == "/OCG":
            doc.xref_set_key(xref, "Name", "()")
        for key in ("Metadata", "PieceInfo"):
            if doc.xref_get_key(xref, key)[0] != "null":
                doc.xref_set_key(xref, key, "null")
    return doc.tobytes(garbage=4, deflate=True)


def _known_numbers(found: Iterable[Found]) -> frozenset[str]:
    """The numbers a document's text layer names identifiers."""
    return frozenset(
        f.digits for f in found
        if f.source == "text_layer" and f.kind in ("ssn", "ein", "tin") and len(f.digits) == 9
    )


def _fields_as_print(pdf_bytes: bytes) -> bytes:
    """The document with its form fields turned into print (TAX-15650).

    A box drawn over a live field leaves the number in the field.
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    changed = bool(doc.is_form_pdf)
    if changed:
        doc.bake(annots=False)
    # The structure tree of a tagged form still points at its fields, which
    # keeps them, values included, in the file; also in one flattened before.
    for xref in range(1, doc.xref_length()):
        try:
            keys = set(doc.xref_get_keys(xref))
        except fitz.mupdf.FzErrorBase:
            continue  # a number the file lists with no object behind it
        if keys & {"FT", "T"}:
            for key in keys & {"V", "DV", "RV", "AP"}:
                doc.xref_set_key(xref, key, "null")
                changed = True
    return doc.tobytes(garbage=3, deflate=True) if changed else pdf_bytes


def _scan(
    doc: fitz.Document, pdf_bytes: bytes, ocr: OcrWords, accounts: bool = False
) -> tuple[list[Found], list[int]]:
    found: list[Found] = []
    ocr_pages: list[int] = []
    layers = [text_layer_words(page, outside=accounts) for page in doc]
    named = [find_identifiers(i, layers[i], "text_layer", page) for i, page in enumerate(doc)]
    known = _known_numbers(f for hits in named for f in hits)
    for i, page in enumerate(doc):
        words, identifiers = layers[i], named[i]
        if known and any(n in "".join(w.text for w in words) for n in known):
            identifiers = find_identifiers(i, words, "text_layer", page, known=known)
        found.extend(identifiers)
        if accounts:
            found.extend(find_accounts(i, words, "text_layer", page, identifiers))
        if needs_ocr(page) or (accounts and _has_picture(page)):
            ocr_pages.append(i)
    if ocr_pages:
        suspect: dict[int, list[str]] = {}
        for i, words in ocr(pdf_bytes, ocr_pages).items():
            if bare := bare_suspect_runs(words, accounts):
                suspect.setdefault(i, []).extend(bare)
            masked = reference_runs(words, i, doc[i], accounts)
            identifiers = find_identifiers(i, words, "ocr", doc[i], accounts=accounts)
            if accounts:
                masked = _merged(masked + find_accounts(i, words, "ocr", doc[i], identifiers))
            found.extend(masked)
            for hit in identifiers:
                # A word and its recognized line can both carry the identifier;
                # both boxes are redacted, reported once.
                twin = next(
                    (f for f in found
                     if (f.page, f.kind, f.last4, f.source) == (hit.page, hit.kind,
                                                                 hit.last4, hit.source)
                     and any(a.intersects(b) for a in f.rects for b in hit.rects)),
                    None,
                )
                if twin is None:
                    found.append(hit)
                else:
                    found[found.index(twin)] = replace(twin, rects=twin.rects + hit.rects)
        if suspect:
            # Seven or more digits read in a row that are not an identifier
            # may be a misread one; the model must not see it either way.
            raise RedactionIncompleteError(
                f"page(s) {sorted(suspect)} contain digit runs that may be a misread "
                "identifier; identifiers there cannot be ruled out"
            )
    return found, ocr_pages


def _half_turned(rect: fitz.Rect, page: fitz.Page) -> fitz.Rect:
    """A shown box on the same page shown the other way up; its own inverse."""
    w, h = page.rect.width, page.rect.height
    return fitz.Rect(w - rect.x1, h - rect.y1, w - rect.x0, h - rect.y0)


def _mask_upside_down(
    pdf_bytes: bytes, pages: list[int], small: set[int], found: list[Found], ocr: OcrWords
) -> tuple[bytes, list[Found]]:
    """The masked copy read again the other way up, and what that added.

    OCR turns an upside-down line itself, but in a font it does not know, such
    as the number line of a check, it guesses wrong and reads letters: a check
    picture on a page shown upside down kept its account number (TAX-15142).
    ``found`` is what is masked already, ``small`` the pages searched only in
    their pictures. The last reading must find nothing, so a page that needs
    no box is read once and one that does is read again as the check.
    """
    added: list[Found] = []
    for _ in range(2):
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        turned = fitz.open(stream=pdf_bytes, filetype="pdf")
        for page in turned:
            page.set_rotation((page.rotation + 180) % 360)
        # Every box drawn so far, in the frame of the page as turned.
        masked: dict[int, list[Found]] = {}
        fills: dict[int, list[fitz.Rect]] = {}
        for f in found + added:
            page = doc[f.page]
            shown = f.rects if f.source == "ocr" else [r * page.rotation_matrix for r in f.rects]
            masked.setdefault(f.page, []).append(
                replace(f, rects=tuple(_half_turned(r, page) for r in shown)))
            fills.setdefault(f.page, []).extend(
                _half_turned(_drawn_box(f, r, page) * page.rotation_matrix, page)
                for r in f.rects)
        token = _OWN_FILLS.set(fills)
        try:
            read = ocr(turned.tobytes(), pages)
        finally:
            _OWN_FILLS.reset(token)

        hits: list[Found] = []
        for i, words in read.items():
            page = turned[i]
            if i in small:
                pictures = _image_rects(page)
                words = [w for w in words if any(w.rect.intersects(r) for r in pictures)]
            here = masked.get(i, [])
            around = _around_boxes(words, [r for f in here for r in f.rects])
            if bare_suspect_runs(around, accounts=True):
                raise RedactionIncompleteError(
                    f"page(s) [{i}] contain digit runs that may be a misread "
                    "identifier; identifiers there cannot be ruled out"
                )
            hits += _accounts_left(i, words, "ocr", page, here)
            hits += find_identifiers(i, around, "ocr", page, exact=True, accounts=True)
        if not hits:
            return pdf_bytes, added
        if added:
            break
        added = [
            replace(f, rects=tuple(_half_turned(r, turned[f.page]) for r in f.rects))
            for f in hits
        ]
        for f in added:
            for rect in f.rects:
                doc[f.page].add_redact_annot(_drawn_box(f, rect, doc[f.page]), fill=(0, 0, 0))
        for i in {f.page for f in added}:
            doc[i].apply_redactions(images=fitz.PDF_REDACT_IMAGE_PIXELS)
        pdf_bytes = doc.tobytes(garbage=4, deflate=True)
    raise RedactionIncompleteError(
        f"{len(hits)} identifier(s) still readable after redaction on page(s) "
        f"{sorted({f.page for f in hits})}"
    )


def redact_identifiers(
    data: bytes,
    media_type: str = "application/pdf",
    ocr: OcrWords = ocr_words,
    detect_client_hidden: bool = True,
    mask_account_numbers: bool = False,
) -> dict:
    """Redact every identifier and prove none is left.

    Returns {"pdf_bytes", "redactions": [{page, kind, last4, source}],
    "masked_references", "ocr_pages", "client_hidden_regions",
    "client_hidden_pages_checked", "client_hidden_page_count"}; the last three
    list areas the client blacked out before upload and how many pages were
    read for them (TAX-12809, TAX-12976, see client_hidden_regions.py).
    ``detect_client_hidden=False`` skips that detection (TAX-12976).
    ``mask_account_numbers`` also hides every number of seven or more digits
    (kind "account", no last four), and proves that too; the copy then holds
    page print only, no fields, notes, links, attachments or metadata (TAX-15142).
    Raises RedactionIncompleteError when the check finds an identifier after redaction.
    """
    pdf_bytes = _as_pdf(data, media_type)
    if mask_account_numbers:
        pdf_bytes = _print_only(pdf_bytes)
    else:
        pdf_bytes = _fields_as_print(pdf_bytes)
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    read: dict[int, list[Word]] = {}
    # Pages read only for their small pictures: the print around those is in the
    # text layer and is searched there.
    pictures = {
        i: _image_rects(page) for i, page in enumerate(doc) if not needs_ocr(page)
    } if mask_account_numbers else {}

    def in_pictures(words: dict[int, list[Word]]) -> dict[int, list[Word]]:
        return {
            i: [w for w in ws if any(w.rect.intersects(r) for r in pictures[i])]
            if i in pictures else ws
            for i, ws in words.items()
        }

    def ocr_and_keep(pdf: bytes, pages: list[int]) -> dict[int, list[Word]]:
        # The scan's own OCR words also serve the client-fill labels: no
        # second OCR pass.
        words = ocr(pdf, pages)
        read.update(words)
        return in_pictures(words)

    found, ocr_pages = _scan(doc, pdf_bytes, ocr_and_keep, mask_account_numbers)
    # Before any box of ours is drawn, so our own fills are never counted.
    hidden = client_hidden_report(doc, read, detect=detect_client_hidden)

    found = [
        replace(f, slim=True)
        if f.source == "text_layer" and f.page in pictures and not any(
            (r * doc[f.page].rotation_matrix).intersects(p)
            for r in f.rects for p in pictures[f.page]
        ) else f
        for f in found
    ]
    for f in found:
        for rect in f.rects:
            doc[f.page].add_redact_annot(_drawn_box(f, rect, doc[f.page]), fill=(0, 0, 0))
    for i in {f.page for f in found}:
        doc[i].apply_redactions(images=fitz.PDF_REDACT_IMAGE_PIXELS)
    redacted = doc.tobytes(garbage=4, deflate=True)

    # The check: search the redacted document the same way, OCR included for
    # every page that needed it the first time and was changed. A page with no
    # black box is the page the scan already read and cleared (any identifier
    # or suspect run there raised or was boxed), so OCR'ing it again only
    # repeats that reading and doubled the time of a long scan (TAX-11691).
    # The text layer of every page is still searched.
    check_doc = fitz.open(stream=redacted, filetype="pdf")
    remaining: list[Found] = []
    known = _known_numbers(found)
    suspect_left: list[int] = []

    def without_accounts(i: int, words: list[Word], source: str) -> list[Word]:
        # Any account number left is added to ``remaining``. The words that go
        # on to the identifier search are kept apart where one was masked: two
        # short numbers beside it must not add up to an identifier.
        if not mask_account_numbers:
            return words
        here = [f for f in found if (f.page, f.source) == (i, source)]
        remaining.extend(_accounts_left(i, words, source, check_doc[i], here))
        return _around_boxes(words, [r for f in here if f.kind == "account" for r in f.rects])

    for i, page in enumerate(check_doc):
        words = text_layer_words(page, outside=mask_account_numbers)
        # A low box on slanted print may miss its first or last digits.
        slim = [r for f in found if f.slim and f.page == i for r in f.rects]
        remaining.extend(
            Found(i, "account", "", "text_layer", (w.rect,)) for w in words
            if any(c.isdigit() for c in w.text)
            and any(r.contains((w.rect.tl + w.rect.br) / 2) for r in slim)
        )
        words = without_accounts(i, words, "text_layer")
        remaining.extend(find_identifiers(i, words, "text_layer", page, known=known))
    # On a page read only for its pictures, a box clear of them changed nothing
    # that was read.
    boxed = {
        f.page for f in found if f.page not in pictures or any(
            (_drawn_box(f, r, doc[f.page]) * doc[f.page].rotation_matrix).intersects(p)
            for r in f.rects for p in pictures[f.page]
        )
    }
    check_pages = [i for i in ocr_pages if i in boxed]
    if check_pages:
        # The unread-print test of the check pass knows our own black boxes
        # (TAX-9096): they carry no print, and two boxes on neighbouring table
        # rows must not turn the paper strip between them into "light print on
        # a dark fill".
        fills = {}
        for f in found:
            # The boxes as drawn, turned to the shown frame the test renders in.
            page = check_doc[f.page]
            drawn = [_drawn_box(f, r, page) for r in f.rects]
            if page.rotation:
                drawn = [r * page.rotation_matrix for r in drawn]
            fills.setdefault(f.page, []).extend(drawn)
        token = _OWN_FILLS.set(fills)
        try:
            check = in_pictures(ocr(redacted, check_pages))
        finally:
            _OWN_FILLS.reset(token)
        for i, words in check.items():
            # Exact shapes only: once a prefix is masked, the kept last four
            # sit next to whatever was left of it, and a longer first group
            # there ("2024 12" + last four) is not a readable identifier.
            remaining.extend(
                find_identifiers(i, without_accounts(i, words, "ocr"), "ocr", exact=True)
            )
            # A reference number masked whole must not be readable in the
            # output: no near-identifier run may touch one of its boxes. (Other
            # print was judged on the first reading; a second reading of an
            # untouched "OMB No. 1545-0008" as "545 0008" is not a new risk.)
            masked = [r for f in found if f.page == i and f.kind == "reference" for r in f.rects]
            if masked and _suspect_touches(words, masked):
                suspect_left.append(i)
    if suspect_left:
        raise RedactionIncompleteError(
            f"page(s) {sorted(set(suspect_left))} still show digit runs that may be a "
            "misread identifier after redaction"
        )
    if remaining:
        pages = sorted({f.page for f in remaining})
        raise RedactionIncompleteError(
            f"{len(remaining)} identifier(s) still readable after redaction on page(s) {pages}"
        )
    if mask_account_numbers and ocr_pages:
        redacted, more = _mask_upside_down(redacted, ocr_pages, set(pictures), found, ocr)
        found += more

    return {
        "pdf_bytes": redacted,
        "redactions": [
            {"page": f.page, "kind": f.kind, "last4": f.last4, "source": f.source}
            for f in found if f.kind != "reference"
        ],
        "masked_references": sum(f.kind == "reference" for f in found),
        "ocr_pages": ocr_pages,
        "client_hidden_regions": hidden["regions"],
        "client_hidden_pages_checked": hidden["pages_checked"],
        "client_hidden_page_count": hidden["page_count"],
    }


def client_hidden_report(
    doc: fitz.Document,
    words_by_page: dict[int, list[Word]] | None = None,
    detect: bool = True,
) -> dict:
    """Areas the client hid themselves (TAX-12809) and the pages read for them.

    ``{"regions", "pages_checked", "page_count"}``. It is a hint for the app,
    so it must never fail a redaction: a failure, or ``detect=False``
    (TAX-12976), reads no page and reports none.
    """
    none_read = {"regions": [], "pages_checked": 0, "page_count": len(doc)}
    if not detect:
        return none_read
    from app.services.client_hidden_regions import detect_client_hidden

    try:
        return detect_client_hidden(doc, _unrotated_words(doc, words_by_page))
    except Exception as e:
        log.warning("client_hidden_regions_failed", error=type(e).__name__)
        return none_read


def _unrotated_words(
    doc: fitz.Document, words_by_page: dict[int, list[Word]] | None
) -> dict[int, list[Word]] | None:
    """OCR words (shown points) in unrotated page points, the detector's frame.

    The detector turns every word to the shown frame itself, text-layer words
    included; OCR words passed as read were turned twice and no label was
    found next to a client fill on a rotated scan (TAX-13087).
    """
    if not words_by_page:
        return words_by_page
    out: dict[int, list[Word]] = {}
    for i, words in words_by_page.items():
        page = doc[i]
        if page.rotation:
            back = page.derotation_matrix
            words = [Word(w.text, w.rect * back, w.kind) for w in words]
        out[i] = words
    return out


def client_hidden_report_of(
    data: bytes, media_type: str = "application/pdf", detect: bool = True
) -> dict:
    """The same hint for the text fallback, read from the text layer only.

    No OCR words there (the fallback OCR returns text, not boxes), so a scan's
    client fills are reported without a label (score at most 0.5).
    """
    try:
        doc = fitz.open(stream=_as_pdf(data, media_type), filetype="pdf")
    except Exception as e:
        log.warning("client_hidden_regions_failed", error=type(e).__name__)
        return {"regions": [], "pages_checked": 0, "page_count": 0}
    try:
        return client_hidden_report(doc, detect=detect)
    finally:
        doc.close()


# ---------------------------------------------------------------------------
# Text fallback (TAX-9543)
# ---------------------------------------------------------------------------

_MASK = "X"


# What stays readable in fallback text (TAX-9543): amounts written as money
# (a "$", thousands separators or cents), dates, and years. Everything else
# that is a digit is masked.
_FALLBACK_MONEY = re.compile(
    r"\$\s?\d{1,3}(?:,\d{3})*(?:\.\d{2})?(?![\d.,\-/])"
    r"|(?<![\d.,\-/])\d{1,3}(?:,\d{3})+(?:\.\d{2})?(?![\d.,\-/])"
    r"|(?<![\d.,\-/])\d+\.\d{2}(?![\d.,\-/])"
)
_FALLBACK_DATE_YEAR = re.compile(
    r"(?<![\d.,\-/])\d{1,2}/\d{1,2}/(?:\d{4}|\d{2})(?![\d.,\-/])"
    r"|(?<![\d.,\-/])(?:19[5-9]\d|20[0-4]\d)(?![\d.,\-/]|\s?\d)"
)
# What may follow an amount with no letter in between: another amount (a
# table row), or a row number that starts the next row ("120.00 02 May").
_FALLBACK_GAP = re.compile(r"[^A-Za-z0-9]*")
_FALLBACK_ROW_NUMBER = re.compile(r"\d{1,2} ?[A-Za-z]")
# An SSN or EIN in exact shape, any separators: its last four stay readable
# so the full number restored from OCR can be matched to it.
_FALLBACK_ID = re.compile(
    r"(?<!\d)\d{3}[-. ]?\d{2}[-. ]?\d{4}(?!\d)|(?<!\d)\d{2}[-. ]?\d{7}(?!\d)"
)


def _digit_count(text: str) -> int:
    return sum(c.isdigit() for c in text)


def _money_chains(normalized: str) -> list[list[re.Match]]:
    """Amounts that stay readable, as chains of amounts joined by no letter.

    An SSN read with a dot or comma looks like an amount ("912.34"), and its
    other groups follow it across spaces, dashes or symbols ("912.34 - 5678",
    "912.34 56.78", "9.12 3.45 6.78"). So an amount stays readable only when
    every digit group after it, up to the next letter, is an amount too or a
    row number, and no run of joined amounts holds nine digits (or an amount
    holds nine digits before its cents) — the size of an SSN or EIN.
    """
    chains: list[list[re.Match]] = []
    chain: list[re.Match] = []
    matches = list(_FALLBACK_MONEY.finditer(normalized))
    for n, m in enumerate(matches):
        gap = _FALLBACK_GAP.match(normalized, m.end()).end()
        nxt = matches[n + 1] if n + 1 < len(matches) else None
        joined_next = nxt is not None and nxt.start() <= gap
        chain.append(m)
        if joined_next:
            continue
        ok = (
            gap >= len(normalized)
            or not normalized[gap].isdigit()
            or _FALLBACK_ROW_NUMBER.match(normalized, gap) is not None
        )
        if ok:
            chains.append(chain)
        chain = []
    safe: list[list[re.Match]] = []
    for chain in chains:
        whole = [_digit_count(m.group().split(".")[0]) >= 9 for m in chain]
        sizes = [_digit_count(m.group()) for m in chain]
        bad = set(i for i, w in enumerate(whole) if w)
        for i in range(len(chain)):
            total = 0
            for j in range(i, len(chain)):
                total += sizes[j]
                if total == 9:
                    bad.update(range(i, j + 1))
                if total >= 9:
                    break
        safe.append([m for i, m in enumerate(chain) if i not in bad])
    return safe


def mask_text_for_model(text: str) -> str:
    """The text with every digit masked except money, dates and years
    (TAX-9543).

    The model reads this in place of a page image that could not be masked.
    Recognizing identifiers in OCR text is not safe enough here: OCR splits
    an SSN into boxes, rows and columns, puts words between its groups, and
    drops or swaps its separators. So nothing is recognized: every digit is
    masked, except
      * amounts written as money ($, thousands separators or cents) with no
        further digit group joined to them, dates, and 4-digit years;
      * the last four digits of an exact SSN or EIN shape, so the extraction
        still has a last four to match the full number restored from OCR.
    Confusable letters in numeric tokens ("I23-45-678S") count as digits.
    Box numbers, ZIP codes, phone and account numbers are masked too: the
    document is in Needs review, and the CPA reads them on the page.
    """
    normalized = normalize_confusions(re.sub(r"[\r\n]", " ", text))
    out = list(text)
    kept = [False] * len(text)
    for m in _FALLBACK_DATE_YEAR.finditer(normalized):
        for i in range(m.start(), m.end()):
            kept[i] = True
    for chain in _money_chains(normalized):
        for m in chain:
            for i in range(m.start(), m.end()):
                kept[i] = True
    for m in _FALLBACK_ID.finditer(normalized):
        digits = [i for i in range(m.start(), m.end()) if normalized[i].isdigit()]
        for i in digits:
            kept[i] = False
        for i in digits[-4:]:
            kept[i] = True
    for i, ch in enumerate(normalized):
        if ch.isdigit():
            out[i] = normalized[i] if kept[i] else _MASK
    return "".join(out)


def page_text_from_ocr(page_result: dict) -> str:
    """Reading rows of an OCR page: recognized lines grouped into rows by
    vertical overlap (as the redaction search groups words), left to right,
    rows top to bottom. Fragments of one printed row are one text row."""
    items = page_result.get("_lines") or []
    if not items:
        return page_result.get("full_text") or ""
    words = [
        Word(item["text"], fitz.Rect(item["bbox"]["x"], item["bbox"]["y"],
                                     item["bbox"]["x"] + item["bbox"]["w"],
                                     item["bbox"]["y"] + item["bbox"]["h"]))
        for item in items
    ]
    rows = _lines(words)
    rows.sort(key=lambda row: min(w.rect.y0 for w in row))
    return "\n".join(" ".join(w.text for w in row) for row in rows)


def ocr_text_pages(pdf_bytes: bytes, pages: list[int]) -> dict[int, str]:
    """What OCR reads on the pages, as reading rows; no unread-print check.

    Used only for the text fallback: the text is masked before it leaves, and
    print OCR did not read is not in it, so no check on it is needed.
    """
    from app.services import rapid_ocr

    result = rapid_ocr.ocr_pages(
        pdf_bytes, pages, force_ocr=True, with_pdf=False, low_confidence=True
    )
    return {page["page_index"]: page_text_from_ocr(page) for page in result["pages"]}


def masked_text_pages(
    data: bytes,
    media_type: str = "application/pdf",
    ocr_text: Callable[[bytes, list[int]], dict[int, str]] = ocr_text_pages,
) -> list[dict]:
    """The document as masked text, page by page (TAX-9543).

    When the page image cannot be sent with every identifier hidden, the model
    reads this instead: the text layer where a page has one, OCR elsewhere,
    with `mask_text_for_model` applied. Only text leaves; no image.
    """
    pdf_bytes = _as_pdf(data, media_type)
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    pages: dict[int, str] = {}
    ocr_needed = []
    for i, page in enumerate(doc):
        if needs_ocr(page):
            ocr_needed.append(i)
        else:
            pages[i] = page.get_text()
    if ocr_needed:
        pages.update(ocr_text(pdf_bytes, ocr_needed))
    return [
        {"page_index": i, "text": mask_text_for_model(pages.get(i, ""))}
        for i in range(len(doc))
    ]
