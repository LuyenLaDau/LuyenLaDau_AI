from urllib.parse import urlparse


def validate_deployment(settings):
    """Fail before serving production requests when essential configuration is missing."""
    if settings.ENVIRONMENT not in {"prod", "production"}:
        return
    if len(settings.INTERNAL_API_KEY) < 32:
        raise RuntimeError("Production INTERNAL_API_KEY must contain at least 32 characters")
    origins = [origin.strip() for origin in settings.CORS_ALLOWED_ORIGINS.split(",") if origin.strip()]
    if not origins or any(not origin.startswith("https://") or "*" in origin for origin in origins):
        raise RuntimeError("Production CORS must list exact HTTPS origins")
    if settings.LLM_PROVIDER == "cloud":
        endpoint = urlparse(settings.AI_API_URL)
        if not settings.AI_API_KEY.strip() or not settings.AI_MODEL.strip() or endpoint.scheme != "https" or not endpoint.hostname:
            raise RuntimeError("Configure the production cloud API key, HTTPS URL and model")
    elif settings.LLM_PROVIDER == "local":
        if not settings.OLLAMA_MODEL_NAME.strip() or not urlparse(settings.OLLAMA_HOST).hostname:
            raise RuntimeError("Configure the production Ollama endpoint and model")
    else:
        raise RuntimeError("Unknown production LLM provider")
    database = urlparse(settings.DATABASE_URL)
    if database.username in {None, "postgres"} or not database.password:
        raise RuntimeError("Use a dedicated vector database runtime account")
    if settings.VECTOR_SCHEMA_AUTOCREATE:
        raise RuntimeError("Production vector schema must be managed through migrations")
