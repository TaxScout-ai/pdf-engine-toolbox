"""Test background task polling endpoint."""

from app.services import task_service


def test_get_task_requires_authentication(client):
    """Task results can contain full PDFs and must never be public."""
    response = client.get("/tasks/nonexistent-id")
    assert response.status_code == 401


def test_get_task_not_found(client, auth_headers):
    """Requesting a non-existent task should return an error."""
    path = "/tasks/nonexistent-id"
    response = client.get(path, headers=auth_headers("GET", path, ""))
    data = response.json()
    assert data["success"] is False


def test_task_lifecycle(client, auth_headers):
    """Create, process, and complete a task."""
    task = task_service.create_task("test_op")
    assert task.status == task_service.TaskStatus.PENDING
    path = f"/tasks/{task.id}"
    headers = auth_headers("GET", path, "")

    # Poll - should show pending
    response = client.get(path, headers=headers)
    data = response.json()
    assert data["success"] is True
    assert data["data"]["status"] == "pending"

    # Mark processing
    task_service.set_processing(task.id)
    response = client.get(path, headers=headers)
    assert response.json()["data"]["status"] == "processing"

    # Complete
    task_service.complete_task(task.id, {"pages_processed": 10})
    response = client.get(path, headers=headers)
    data = response.json()["data"]
    assert data["status"] == "completed"
    assert data["result"]["pages_processed"] == 10


def test_task_failure(client, auth_headers):
    """Failed tasks should report the error."""
    task = task_service.create_task("failing_op")
    task_service.fail_task(task.id, "Something went wrong")
    path = f"/tasks/{task.id}"

    response = client.get(path, headers=auth_headers("GET", path, ""))
    data = response.json()["data"]
    assert data["status"] == "failed"
    assert "Something went wrong" in data["error"]


def test_failure_reason_is_never_empty():
    """TAX-15204: an exception with no text still says what it was."""
    assert task_service.failure_reason(ValueError("bad page")) == "bad page"
    assert task_service.failure_reason(MemoryError()) == "the engine task failed (MemoryError)"
    assert task_service.failure_reason(ValueError(" ")) == "the engine task failed (ValueError)"


def test_redaction_task_reports_an_exception_without_text(client, auth_headers, monkeypatch):
    """TAX-15204: what the CPA app polls after such a failure."""
    from app.routes import redact as route

    def out_of_memory(*args, **kwargs):
        raise MemoryError

    monkeypatch.setattr(route.identifier_redaction, "redact_identifiers", out_of_memory)
    task = task_service.create_task("redact_identifiers")
    route._run_identifier_redaction(task.id, b"%PDF-1.4", "application/pdf", "synthetic-hash")

    path = f"/tasks/{task.id}"
    data = client.get(path, headers=auth_headers("GET", path, "")).json()["data"]
    assert data["status"] == "failed"
    assert data["error"] == "the engine task failed (MemoryError)"
