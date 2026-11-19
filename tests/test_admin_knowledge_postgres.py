"""Real pgvector CRUD; the launcher supplies a marked, disposable database."""
import os
from unittest.mock import MagicMock
import numpy as np
import psycopg2
import pytest
from app.common.config import settings
from app.routers import knowledge
from app.common.ml.vector_store import VectorStoreManager

pytestmark = pytest.mark.skipif(not os.getenv("LLD_KNOWLEDGE_TEST_DATABASE_URL"), reason="Use scripts/check-knowledge-postgres.py")


@pytest.fixture(autouse=True)
def database(monkeypatch):
    url = os.environ["LLD_KNOWLEDGE_TEST_DATABASE_URL"]
    conn = psycopg2.connect(url)
    try:
        with conn, conn.cursor() as cur:
            cur.execute("SELECT current_setting('lld.disposable', true)")
            assert cur.fetchone()[0] == "admin-ai-review", "Refusing to use an unmarked database"
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute("CREATE TABLE IF NOT EXISTS document_embeddings(id bigserial PRIMARY KEY, content text NOT NULL, metadata jsonb, embedding vector(384))")
            cur.execute("TRUNCATE document_embeddings RESTART IDENTITY")
        monkeypatch.setattr(settings, "DATABASE_URL", url)
        monkeypatch.setattr(knowledge.embedding_engine, "encode", MagicMock(return_value=np.ones((1, 384))))
        yield conn
    finally:
        conn.close()


def create(client, content="Transaction indexes", metadata=None):
    response = client.post("/admin/knowledge", json={"content": content, "metadata": metadata or {"doc_type": "qa", "custom": {"keep": True}}})
    assert response.status_code == 200, response.text
    return response.json()


def test_crud_preserves_metadata_and_updates_the_retrieved_embedding(client, database, monkeypatch):
    original = create(client)
    assert len(original["version"]) == 64
    monkeypatch.setattr(knowledge.embedding_engine, "encode", MagicMock(return_value=np.full((1, 384), 2.0)))
    edited = client.put(f"/admin/knowledge/{original['id']}", json={**original, "content": "Updated transactions"})
    assert edited.status_code == 200
    assert edited.json()["version"] != original["version"]
    assert edited.json()["metadata"]["custom"] == {"keep": True}
    with database.cursor() as cur:
        cur.execute("SELECT content, embedding::text FROM document_embeddings WHERE id = %s", (original["id"],))
        content, vector = cur.fetchone()
        assert content == "Updated transactions"
        assert vector == "[" + ",".join(["2"] * 384) + "]"
    retrieved = VectorStoreManager(settings.DATABASE_URL).similarity_search([1.0] * 384, top_k=1)
    assert retrieved[0]["content"] == "Updated transactions"
    assert retrieved[0]["metadata"]["custom"] == {"keep": True}
    current = edited.json()
    assert client.delete(f"/admin/knowledge/{current['id']}", params={"version": current["version"]}).status_code == 200
    assert client.get("/admin/knowledge").json()["totalElements"] == 0


def test_stale_edit_and_stale_delete_do_not_overwrite_new_content(client):
    original = create(client)
    updated = client.put(f"/admin/knowledge/{original['id']}", json={**original, "content": "Newer content"})
    assert updated.status_code == 200
    assert client.put(f"/admin/knowledge/{original['id']}", json={**original, "content": "Stale content"}).status_code == 409
    assert client.delete(f"/admin/knowledge/{original['id']}", params={"version": original["version"]}).status_code == 409
    assert client.get("/admin/knowledge").json()["content"][0]["content"] == "Newer content"


def test_search_is_literal_paginated_and_includes_metadata(client):
    for index in range(14):
        create(client, f"Record {index}")
    create(client, "Literal 100%_value", {"source_file": "unique-source"})
    result = client.get("/admin/knowledge", params={"page": 1, "size": 12}).json()
    assert result["totalElements"] == 15 and result["totalPages"] == 2
    assert len(result["content"]) == 3
    for term in ["100%_", "unique-source", "%_"]:
        assert client.get("/admin/knowledge", params={"keyword": term}).json()["totalElements"] == 1
    assert client.get("/admin/knowledge", params={"keyword": "' OR 1=1 --"}).json()["totalElements"] == 0


def test_embedding_failure_does_not_create_or_modify_documents(client, monkeypatch):
    original = create(client)
    monkeypatch.setattr(knowledge.embedding_engine, "encode", MagicMock(side_effect=RuntimeError("secret provider detail")))
    assert client.post("/admin/knowledge", json={"content": "New"}).status_code == 503
    response = client.put(f"/admin/knowledge/{original['id']}", json={**original, "content": "Changed"})
    assert response.status_code == 503 and "secret provider detail" not in response.text
    result = client.get("/admin/knowledge").json()
    assert result["totalElements"] == 1 and result["content"][0]["version"] == original["version"]


@pytest.mark.parametrize("payload", [{"content": "   "}, {"content": "x" * 4001}, {"content": "Valid", "metadata": {"huge": "x" * 17000}}])
def test_invalid_documents_are_rejected(client, payload):
    assert client.post("/admin/knowledge", json=payload).status_code == 422
    assert client.get("/admin/knowledge").json()["totalElements"] == 0


def test_missing_documents_and_invalid_pagination(client):
    assert client.delete("/admin/knowledge/999", params={"version": "a" * 64}).status_code == 404
    for params in [{"page": -1}, {"size": 49}, {"keyword": "x" * 201}]:
        assert client.get("/admin/knowledge", params=params).status_code == 422
