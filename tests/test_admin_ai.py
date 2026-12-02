from unittest.mock import MagicMock
import pytest
from app.routers import admin
from app.routers import knowledge
from app.common.config import settings


def test_knowledge_connection_supports_transaction_poolers(monkeypatch):
    connection = MagicMock()

    def pooled_connect(url, **kwargs):
        # Neon/PgBouncer rejects session options in the startup packet.
        assert "options" not in kwargs
        assert kwargs["connect_timeout"] == 3
        return connection

    monkeypatch.setattr("psycopg2.connect", pooled_connect)
    with knowledge.connection() as opened:
        assert opened is connection
        connection.cursor.return_value.__enter__.return_value.execute.assert_called_once_with(
            "SET LOCAL statement_timeout = 5000"
        )
    connection.close.assert_called_once()


def test_status_does_not_load_models_or_expose_secrets(client, monkeypatch):
    monkeypatch.setattr(settings, "AI_API_KEY", "never-expose-this-key")
    data = client.get("/health/status")
    assert data.status_code == 200
    assert data.json()["context_window"] > 0
    assert data.json()["embedding_model"] == settings.EMBEDDING_MODEL_NAME
    assert "never-expose-this-key" not in data.text


def test_inference_runs_actual_client_with_bounded_output(client, monkeypatch):
    model = MagicMock()
    model.is_local = True
    model.model = "fixture-model"
    model.generate.return_value = " An index speeds up lookups. "
    monkeypatch.setattr(admin, "api_llm_client", model)
    response = client.post("/admin/test", json={"prompt": " Explain an index "})
    assert response.status_code == 200
    assert response.json()["response"] == "An index speeds up lookups."
    assert response.json()["duration_ms"] >= 0
    model.generate.assert_called_once_with("Explain an index", temperature=0.0, max_tokens=192)


@pytest.mark.parametrize("prompt", ["", "   ", "x" * 1001])
def test_invalid_inference_does_not_call_model(client, monkeypatch, prompt):
    model = MagicMock()
    monkeypatch.setattr(admin, "api_llm_client", model)
    assert client.post("/admin/test", json={"prompt": prompt}).status_code == 422
    model.generate.assert_not_called()


@pytest.mark.parametrize("output", ["", "   ", RuntimeError("secret upstream key")])
def test_failed_or_empty_inference_is_not_reported_as_success(client, monkeypatch, output):
    model = MagicMock()
    if isinstance(output, Exception):
        model.generate.side_effect = output
    else:
        model.generate.return_value = output
    monkeypatch.setattr(admin, "api_llm_client", model)
    response = client.post("/admin/test", json={"prompt": "Explain an index"})
    assert response.status_code == 503
    assert "secret upstream key" not in response.text
    assert not admin._test_lock.locked()


def test_concurrent_inference_is_rejected(client):
    with admin._test_lock:
        assert client.post("/admin/test", json={"prompt": "Explain an index"}).status_code == 429


@pytest.mark.parametrize("method,path,payload", [
    ("get", "/admin/knowledge", None), ("post", "/admin/test", {"prompt": "test"}),
    ("post", "/admin/knowledge", {"content": "test"}),
    ("put", "/admin/knowledge/1", {"content": "test", "version": "a" * 64}),
    ("delete", "/admin/knowledge/1?version=" + "a" * 64, None),
])
def test_admin_ai_routes_require_internal_authentication(client, method, path, payload):
    client.headers.pop("X-Internal-Api-Key", None)
    assert client.request(method.upper(), path, **({"json": payload} if payload is not None else {})).status_code == 401
