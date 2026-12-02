"""Default tests are isolated from models, databases and external LLM providers."""
import pytest
import httpx
from app.common.config import settings

MODEL_TESTS = {"test_scenario_a.py", "test_scenario_b.py", "test_nli.py", "test_comprehensive_eval.py"}

def pytest_addoption(parser):
    parser.addoption("--run-model-integration", action="store_true", default=False,
                     help="Run tests requiring installed ML models, database and configured inference providers")

def pytest_configure(config):
    config.addinivalue_line("markers", "model_integration: requires real models or inference providers")

def pytest_collection_modifyitems(config, items):
    for item in items:
        if item.path.name in MODEL_TESTS:
            item.add_marker(pytest.mark.model_integration)
            if not config.getoption("--run-model-integration"):
                item.add_marker(pytest.mark.skip(reason="Use --run-model-integration with the documented model environment"))

@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch, request):
    if request.node.get_closest_marker("model_integration"):
        return
    monkeypatch.setattr(settings, "INTERNAL_API_KEY", "unit-test-service-key-with-more-than-32-characters")
    monkeypatch.setattr(settings, "LLM_PROVIDER", "local")
    # Media policy is tested separately; other unit tests do not contact the Java service.
    from unittest.mock import AsyncMock
    monkeypatch.setattr("app.common.access.require_media_access", AsyncMock(return_value=None))
    def no_network(*args, **kwargs):
        raise AssertionError("Unit tests must mock external HTTP inference")
    async def no_async_network(*args, **kwargs):
        raise AssertionError("Unit tests must mock external HTTP inference")
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", no_network)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", no_async_network)

@pytest.fixture
def client():
    from fastapi.testclient import TestClient
    from app.main import app
    with TestClient(app, headers={"X-Internal-Api-Key": settings.INTERNAL_API_KEY}) as client:
        yield client
