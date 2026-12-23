"""TAX-12419: a POST for bytes whose redaction is still running reuses that task.

Synthetic page text only; no identifier is involved.
"""
from __future__ import annotations

import asyncio
import base64

import fitz
import pytest
from fastapi import BackgroundTasks

from app.models.requests import RedactIdentifiersRequest
from app.routes import redact as route
from app.services import cache_service, task_service


def _scan_bytes(words: str) -> bytes:
    doc = fitz.open()
    doc.new_page().insert_text((72, 100), words, fontsize=11)
    return doc.tobytes()


def _post(
    data: bytes, text_fallback: bool = False, **fields
) -> tuple[dict, BackgroundTasks]:
    request = RedactIdentifiersRequest(
        content_base64=base64.b64encode(data).decode(), text_fallback=text_fallback, **fields
    )
    background = BackgroundTasks()
    answer = asyncio.run(route.redact_identifiers(request, background))
    return answer, background


def _run(background: BackgroundTasks) -> None:
    for task in background.tasks:
        task.func(*task.args, **task.kwargs)


@pytest.fixture(autouse=True)
def _scan_needs_ocr(monkeypatch):
    monkeypatch.setattr(route.identifier_redaction, "needs_ocr", lambda page: True)
    monkeypatch.setattr(cache_service, "get_cached", lambda *a, **k: None)
    monkeypatch.setattr(cache_service, "put_cached", lambda *a, **k: None)
    route._inflight.clear()
    yield
    route._inflight.clear()


def test_a_second_post_for_running_bytes_gets_the_same_task_and_starts_nothing():
    data = _scan_bytes("a reused scan page")
    first, first_bg = _post(data)
    second, second_bg = _post(data)
    assert first["status"] == "pending"
    assert second == {"success": True, "task_id": first["task_id"], "status": "pending"}
    assert len(first_bg.tasks) == 1
    assert second_bg.tasks == []


def test_a_finished_task_is_not_reused(monkeypatch):
    monkeypatch.setattr(
        route.identifier_redaction,
        "redact_identifiers",
        lambda data, media_type, **_k: {
            "pdf_bytes": b"%PDF-masked", "redactions": [], "ocr_pages": [],
        },
    )
    data = _scan_bytes("a scan read once")
    first, first_bg = _post(data)
    _run(first_bg)
    assert task_service.get_task(first["task_id"]).status == task_service.TaskStatus.COMPLETED
    assert route._inflight == {}
    again, again_bg = _post(data)
    assert again["task_id"] != first["task_id"]
    assert len(again_bg.tasks) == 1


def test_a_failed_task_is_released_so_the_next_post_tries_again(monkeypatch):
    def boom(data, media_type, **_k):
        raise RuntimeError("OCR did not finish")

    monkeypatch.setattr(route.identifier_redaction, "redact_identifiers", boom)
    data = _scan_bytes("a scan that failed")
    first, first_bg = _post(data)
    _run(first_bg)
    assert task_service.get_task(first["task_id"]).status == task_service.TaskStatus.FAILED
    assert route._inflight == {}
    again, again_bg = _post(data)
    assert again["task_id"] != first["task_id"]
    assert len(again_bg.tasks) == 1


def test_a_text_fallback_post_never_shares_a_task_with_a_plain_one():
    data = _scan_bytes("one scan, two answer kinds")
    plain, _ = _post(data, text_fallback=False)
    fallback, fallback_bg = _post(data, text_fallback=True)
    assert fallback["task_id"] != plain["task_id"]
    assert len(fallback_bg.tasks) == 1


def test_a_post_without_detection_never_shares_a_task_with_one_with_it():
    """TAX-12976: a result computed without the client-fill detection must not
    answer a POST that asked for it, nor the reverse."""
    data = _scan_bytes("one scan, detection on and off")
    detected, detected_bg = _post(data)
    skipped, skipped_bg = _post(data, detect_client_hidden=False)
    assert skipped["task_id"] != detected["task_id"]
    assert len(skipped_bg.tasks) == 1
    # The flag reaches the worker, and so its result and cache key.
    assert detected_bg.tasks[0].args[-1] is True
    assert skipped_bg.tasks[0].args[-1] is False
    again, again_bg = _post(data, detect_client_hidden=False)
    assert again["task_id"] == skipped["task_id"]
    assert again_bg.tasks == []


def test_the_worker_redacts_and_caches_with_the_flag(monkeypatch):
    calls, cached = [], []
    monkeypatch.setattr(
        route.identifier_redaction,
        "redact_identifiers",
        lambda data, media_type, **k: calls.append(k) or {
            "pdf_bytes": b"%PDF-masked", "redactions": [], "ocr_pages": [],
        },
    )
    monkeypatch.setattr(cache_service, "put_cached", lambda *a, **k: cached.append(a[3]))
    data = _scan_bytes("a scan read without detection")
    first, first_bg = _post(data, detect_client_hidden=False)
    _run(first_bg)
    assert calls == [{"detect_client_hidden": False}]
    assert cached == [{"media_type": "application/pdf", "detect_client_hidden": False}]
    assert route._inflight == {}
    result = task_service.get_task(first["task_id"]).result
    assert result["client_hidden_regions"] == []
    assert result["client_hidden_pages_checked"] == 0


def test_a_post_that_hides_account_numbers_never_shares_a_task_with_a_plain_one(monkeypatch):
    """TAX-15142: a copy that still shows account numbers must not answer a POST
    that asked for them hidden, in flight or from the cache."""
    calls, cached = [], []
    monkeypatch.setattr(
        route.identifier_redaction,
        "redact_identifiers",
        lambda data, media_type, **k: calls.append(k) or {
            "pdf_bytes": b"%PDF-masked", "redactions": [], "ocr_pages": [],
        },
    )
    monkeypatch.setattr(cache_service, "put_cached", lambda *a, **k: cached.append(a[3]))
    data = _scan_bytes("one scan, account numbers shown and hidden")
    plain, plain_bg = _post(data)
    assert list(route._inflight) == [
        (cache_service.content_hash(data), "application/pdf", False, True)
    ]
    hidden, hidden_bg = _post(data, mask_account_numbers=True)
    assert hidden["task_id"] != plain["task_id"]
    again, again_bg = _post(data, mask_account_numbers=True)
    assert again["task_id"] == hidden["task_id"]
    assert again_bg.tasks == []
    _run(plain_bg)
    _run(hidden_bg)
    assert calls == [
        {"detect_client_hidden": True},
        {"detect_client_hidden": True, "mask_account_numbers": True},
    ]
    assert cached == [
        {"media_type": "application/pdf"},
        {"media_type": "application/pdf", "mask_account_numbers": True},
    ]
    assert route._inflight == {}


def test_different_bytes_get_their_own_task():
    first, _ = _post(_scan_bytes("first scan"))
    second, second_bg = _post(_scan_bytes("second scan"))
    assert second["task_id"] != first["task_id"]
    assert len(second_bg.tasks) == 1
