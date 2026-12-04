"""TAX-12976: FastAPI's native telemetry calls opentelemetry._logs.get_logger
positionally on every request once a logger provider is configured. An
opentelemetry-api that refuses that call (1.46.0) turned every request,
/health included, into a 500 in production on 2026-12-04."""
from opentelemetry import _logs


def test_get_logger_accepts_the_call_fastapi_makes():
    logger = _logs.get_logger("fastapi", "0.149.0", None, schema_url="https://opentelemetry.io/schemas/1.11.0")
    assert logger is not None
