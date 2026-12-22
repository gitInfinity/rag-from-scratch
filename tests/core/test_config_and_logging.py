import json
import logging

import pytest

from app.core.config import Settings
from app.core.logging import JsonFormatter, RequestIdFilter, request_id_var


def test_settings_reject_impossible_combinations():
    with pytest.raises(ValueError, match="cannot be larger than retrieve_k"):
        Settings(top_n=50, retrieve_k=20)
    with pytest.raises(ValueError, match="must be smaller than chunk_size"):
        Settings(chunk_overlap=1000, chunk_size=1000)


def test_settings_read_from_env(monkeypatch):
    monkeypatch.setenv("RAG_TOP_N", "3")
    monkeypatch.setenv("RAG_LOG_JSON", "true")
    settings = Settings.from_env()
    assert settings.top_n == 3 and settings.log_json is True


def test_json_log_line_includes_request_id():
    record = logging.LogRecord("app.test", logging.INFO, __file__, 1, "stage %s done", ("embed",), None)
    token = request_id_var.set("req-123")
    try:
        RequestIdFilter().filter(record)
    finally:
        request_id_var.reset(token)
    line = json.loads(JsonFormatter().format(record))
    assert line["request_id"] == "req-123"
    assert line["message"] == "stage embed done"
