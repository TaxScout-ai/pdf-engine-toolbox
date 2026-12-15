"""Real-OCR golden cases skip when the RapidOCR models are not provisioned.

A developer laptop usually has no models, so those cases skip there. CI sets
REQUIRE_REAL_OCR=1: the engine image carries the models, and a case that
skipped there would be a check that silently stopped running.
"""

import os

import pytest


def _models_provisioned() -> bool:
    from app.services import rapid_ocr

    try:
        rapid_ocr.validate_runtime()
    except Exception:
        return False
    return True


def pytest_runtest_setup(item: pytest.Item) -> None:
    if item.get_closest_marker("real_ocr") is None or _models_provisioned():
        return
    if os.environ.get("REQUIRE_REAL_OCR") == "1":
        pytest.fail("REQUIRE_REAL_OCR=1 but the RapidOCR models are not provisioned")
    pytest.skip("RapidOCR models not provisioned")
