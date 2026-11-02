from types import SimpleNamespace
import pytest
from app.common.deployment import validate_deployment
from app.common.ml.vector_store import VectorStoreManager
from app.common.config import settings


def configuration(**overrides):
    values = dict(ENVIRONMENT="production", INTERNAL_API_KEY="x" * 40, CORS_ALLOWED_ORIGINS="https://app.example.test",
                  LLM_PROVIDER="cloud", AI_API_KEY="test-only", AI_API_URL="https://provider.example.test/v1/chat/completions", AI_MODEL="fixture-model",
                  DATABASE_URL="postgresql://runtime:test@db/review", VECTOR_SCHEMA_AUTOCREATE=False)
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.parametrize("change", [dict(INTERNAL_API_KEY=""), dict(CORS_ALLOWED_ORIGINS="*"), dict(AI_API_KEY=""), dict(AI_MODEL=""),
                                    dict(DATABASE_URL="postgresql://postgres:password@db/review"), dict(VECTOR_SCHEMA_AUTOCREATE=True)])
def test_production_rejects_missing_or_unsafe_configuration(change):
    with pytest.raises(RuntimeError):
        validate_deployment(configuration(**change))


def test_configured_production_passes_without_calling_an_inference_provider():
    validate_deployment(configuration())


def test_runtime_vector_connection_never_creates_schema_when_migrations_manage_it(monkeypatch):
    monkeypatch.setattr(settings, "VECTOR_SCHEMA_AUTOCREATE", False)
    store = VectorStoreManager("unused")
    monkeypatch.setattr(store, "get_connection", lambda: pytest.fail("runtime must not attempt schema creation"))
    store.initialize_db()


def test_service_status_is_internal_and_does_not_expose_api_keys(client, monkeypatch):
    monkeypatch.setattr(settings, "AI_API_KEY", "private-key-should-not-appear")
    response = client.get("/health/status")
    assert response.status_code == 200
    assert response.json()["inference_tested"] is False
    assert "private-key-should-not-appear" not in response.text
    client.headers.pop("X-Internal-Api-Key", None)
    assert client.get("/health/status").status_code == 401
