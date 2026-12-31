import json
import logging
import sys

import pytest

from app.core.config import Settings
from app.core.logging import JsonFormatter, RequestIdFilter, configure_logging, request_id_var
from app.main import create_app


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


def test_json_log_line_includes_the_stack_trace():
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        record = logging.LogRecord("app.test", logging.ERROR, __file__, 1, "failed", (), sys.exc_info())
    assert "RuntimeError: boom" in json.loads(JsonFormatter().format(record))["exception"]


@pytest.fixture
def app_logger():
    """Puts the app logger back afterwards, so other tests can still capture its output."""
    logger = logging.getLogger("app")
    before = logger.handlers, logger.level, logger.propagate
    yield logger
    logger.handlers, logger.level, logger.propagate = before


def test_configure_logging_writes_text_lines_at_the_chosen_level(app_logger, capsys):
    configure_logging("warning")
    logging.getLogger("app.test").info("hidden")
    logging.getLogger("app.test").warning("shown")
    output = capsys.readouterr().err
    assert "WARNING [-] app.test: shown" in output and "hidden" not in output


def test_create_app_sets_up_logging_from_settings(app_logger, capsys):
    create_app(None, Settings(log_level="INFO", log_json=True))
    create_app(None, Settings(log_level="INFO", log_json=True))  # a second call must not duplicate lines
    logging.getLogger("app.test").info("hello")
    [line] = capsys.readouterr().err.splitlines()
    assert json.loads(line)["message"] == "hello"
