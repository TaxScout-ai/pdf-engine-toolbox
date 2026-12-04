"""Redaction endpoints."""

import base64
import binascii
import threading
import time

import structlog

from fastapi import APIRouter, BackgroundTasks, Depends, Response
from fastapi.responses import JSONResponse

from app.dependencies import require_auth
from app.models.requests import DetectPiiRequest, RedactIdentifiersRequest, RedactRequest
from app.models.responses import (
    DetectPiiData,
    DetectPiiResponse,
    PiiDetection,
)
from app.services import (
    cache_service,
    download_service,
    identifier_redaction,
    pdf_service,
    task_service,
)

log = structlog.get_logger()
router = APIRouter(prefix="/redact")


@router.post("", dependencies=[Depends(require_auth)])
async def apply_redactions(request: RedactRequest):
    """Apply true redactions - permanently remove content."""
    pdf_bytes = await download_service.download_pdf(request.source_url)
    redactions = [r.model_dump() for r in request.redactions]
    result = pdf_service.redact_content(pdf_bytes, redactions)
    return Response(content=result, media_type="application/pdf")


@router.post("/detect-pii", response_model=DetectPiiResponse, dependencies=[Depends(require_auth)])
async def detect_pii(request: DetectPiiRequest):
    """Detect PII patterns (SSN, EIN, phone, email) in PDF text."""
    start = time.monotonic()

    pdf_bytes = await download_service.download_pdf(request.source_url)
    detections = pdf_service.detect_pii(pdf_bytes, request.patterns)

    elapsed = (time.monotonic() - start) * 1000

    return DetectPiiResponse(
        success=True,
        data=DetectPiiData(
            detections=[PiiDetection(**d) for d in detections],
        ),
        processing_time_ms=round(elapsed, 2),
    )


_OPERATION = "redact_identifiers"


def _redaction_payload(result: dict) -> dict:
    return {
        "pdf_base64": base64.b64encode(result["pdf_bytes"]).decode("ascii"),
        "redactions": result["redactions"],
        "ocr_pages": result["ocr_pages"],
        # TAX-12809: areas the client blacked out before upload, so the app
        # can tell them from a mask of ours that failed.
        "client_hidden_regions": result.get("client_hidden_regions", []),
    }


def _text_fallback_payload(data: bytes, media_type: str, reason: str) -> dict:
    """TAX-9543: the document as masked text, for when its image cannot be
    sent with every identifier hidden. Never an image."""
    return {
        "text_only": True,
        "reason": f"redaction_incomplete: {reason}",
        "pages": identifier_redaction.masked_text_pages(data, media_type),
        "client_hidden_regions": identifier_redaction.client_hidden_regions_of(data, media_type),
    }


# TAX-12419: a redaction that needs OCR runs for minutes, and its result is
# cached only when it finishes. A caller that gave up waiting for the answer
# to its POST (the SaaS aborts after 120 s) sent the same bytes again, and
# each POST started another OCR of the same scan: on 2026-12-01 about 18
# files reached this route 5-28 times each in two hours, the OCR queue waited
# ~15 min per unit, and every POST timed out in turn. While a task for the
# same bytes and the same answer kind is still pending or processing, a POST
# gets that task's id and starts nothing.
_inflight_lock = threading.Lock()
_inflight: dict[tuple[str, str, bool], str] = {}


def _inflight_key(source_hash: str, media_type: str, text_fallback: bool) -> tuple[str, str, bool]:
    # The answer kind is part of the key: a caller that did not ask for the
    # masked-text fallback must never receive it in place of a refusal.
    return (source_hash, media_type, bool(text_fallback))


def _running_task_for(key: tuple[str, str, bool]) -> str | None:
    """The id of a still-running task for ``key``, or None (stale entry dropped)."""
    with _inflight_lock:
        task_id = _inflight.get(key)
        if task_id is None:
            return None
        task = task_service.get_task(task_id)
        if task is not None and task.status in (
            task_service.TaskStatus.PENDING,
            task_service.TaskStatus.PROCESSING,
        ):
            return task_id
        _inflight.pop(key, None)
        return None


def _release_inflight(key: tuple[str, str, bool], task_id: str) -> None:
    with _inflight_lock:
        if _inflight.get(key) == task_id:
            del _inflight[key]


def _run_identifier_redaction(
    task_id: str, data: bytes, media_type: str, source_hash: str, text_fallback: bool = False
):
    """Background worker: OCR is CPU-bound for minutes, so plain ``def``."""
    try:
        _redact_in_background(task_id, data, media_type, source_hash, text_fallback)
    finally:
        _release_inflight(_inflight_key(source_hash, media_type, text_fallback), task_id)


def _redact_in_background(
    task_id: str, data: bytes, media_type: str, source_hash: str, text_fallback: bool
):
    task_service.set_processing(task_id)
    try:
        payload = _redaction_payload(identifier_redaction.redact_identifiers(data, media_type))
        cache_service.put_cached(source_hash, _OPERATION, payload, {"media_type": media_type})
        task_service.complete_task(task_id, payload)
    except identifier_redaction.RedactionIncompleteError as e:
        if text_fallback:
            try:
                task_service.complete_task(
                    task_id, _text_fallback_payload(data, media_type, str(e))
                )
                return
            except Exception as fallback_error:  # the refusal stands
                log.warning("redaction_text_fallback_failed",
                            error_type=type(fallback_error).__name__)
        task_service.fail_task(task_id, f"redaction_incomplete: {e}")
    except Exception as e:
        task_service.fail_task(task_id, str(e))


@router.post("/identifiers", dependencies=[Depends(require_auth)])
async def redact_identifiers(request: RedactIdentifiersRequest, background_tasks: BackgroundTasks):
    """Black out SSNs, ITINs and EINs and prove none is left (TAX-4858).

    Digital documents answer at once. A document with any page that needs OCR
    (a scan or a photo) is processed as a background task: poll /tasks/{id}.
    Results are cached by content hash, so the same bytes are redacted once.
    A document whose identifiers cannot all be removed is refused (422), never
    returned partially redacted.
    """
    try:
        data = base64.b64decode(request.content_base64, validate=True)
    except (binascii.Error, ValueError):
        return JSONResponse(
            status_code=400,
            content={
                "success": False,
                "error": {
                    "code": "INVALID_BASE64",
                    "message": "content_base64 is not valid base64",
                },
            },
        )
    source_hash = cache_service.content_hash(data)
    params = {"media_type": request.media_type}
    cached = cache_service.get_cached(source_hash, _OPERATION, params)
    if isinstance(cached, dict):
        return {"success": True, "data": cached, "processing_time_ms": 0.0}

    needs_ocr = request.media_type != "application/pdf" or any(
        identifier_redaction.needs_ocr(page) for page in pdf_service._open_pdf(data)
    )
    if needs_ocr and request.text_layer_only:
        # The caller redacts text-layer documents only and sends the rest as
        # before; minutes of OCR it will not use are not started (TAX-4858 C).
        return {"success": True, "status": "needs_ocr"}
    if needs_ocr:
        key = _inflight_key(source_hash, request.media_type, request.text_fallback)
        running = _running_task_for(key)
        if running is not None:
            log.info("redaction_task_reused", task_id=running)
            return {"success": True, "task_id": running, "status": "pending"}
        task = task_service.create_task(_OPERATION)
        with _inflight_lock:
            _inflight[key] = task.id
        background_tasks.add_task(
            _run_identifier_redaction, task.id, data, request.media_type, source_hash,
            request.text_fallback,
        )
        return {"success": True, "task_id": task.id, "status": "pending"}

    start = time.monotonic()
    try:
        result = identifier_redaction.redact_identifiers(
            data, request.media_type, ocr=lambda *_: {}
        )
    except identifier_redaction.RedactionIncompleteError as e:
        if request.text_fallback:
            return {
                "success": True,
                "data": _text_fallback_payload(data, request.media_type, str(e)),
                "processing_time_ms": round((time.monotonic() - start) * 1000, 2),
            }
        return JSONResponse(
            status_code=422,
            content={
                "success": False,
                "error": {"code": "REDACTION_INCOMPLETE", "message": str(e)},
            },
        )
    payload = _redaction_payload(result)
    cache_service.put_cached(source_hash, _OPERATION, payload, params)
    return {
        "success": True,
        "data": payload,
        "processing_time_ms": round((time.monotonic() - start) * 1000, 2),
    }
