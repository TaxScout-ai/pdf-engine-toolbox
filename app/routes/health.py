"""Health check endpoint."""

import fitz
from fastapi import APIRouter

from app.build_identity import (
    LICENSE_IDENTIFIER,
    PROJECT_LICENSE_IDENTIFIER,
    corresponding_source_url,
    read_build_commit,
)
from app.models.responses import HealthResponse

router = APIRouter()


def capabilities() -> list[str]:
    """What this engine instance actually does, for callers that gate on it.

    * ``ocr-queue:persistent`` — /text/ocr jobs live in the persistent queue:
      they survive a restart, and a full queue answers 429 with Retry-After
      (seconds) instead of failing a task as busy.
    * ``identifier-redaction:rapid-ocr`` — /redact/identifiers reads page
      images with RapidOCR.
    * ``identifier-redaction:text-fallback`` — /redact/identifiers takes
      ``text_fallback`` and answers a refused document with its masked text
      (TAX-9543).
    * ``identifier-redaction:account-numbers`` — /redact/identifiers takes
      ``mask_account_numbers`` and also hides every number of seven or more
      digits (TAX-15142). An engine without it ignores the field.
    * ``orientation:rapid-ocr`` — /transform/orientation judges pages from
      RapidOCR text lines (TAX-6995), not the PaddleX classifier.
    * ``tables:rapid-table`` — /text/tables reads page images with RapidTable
      (ruled tables only), not PP-StructureV3.
    """
    return [
        "ocr-queue:persistent",
        "identifier-redaction:rapid-ocr",
        "identifier-redaction:text-fallback",
        "identifier-redaction:account-numbers",
        "orientation:rapid-ocr",
        "tables:rapid-table",
    ]


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check - no authentication required."""
    build_commit = read_build_commit()
    return HealthResponse(
        status="ok",
        version="1.0.0",
        build_commit=build_commit,
        pymupdf_version=fitz.version[0],
        license=LICENSE_IDENTIFIER,
        project_license=PROJECT_LICENSE_IDENTIFIER,
        source_code_url=corresponding_source_url(build_commit),
        capabilities=capabilities(),
    )
