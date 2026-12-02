"""Manage the same pgvector documents consumed by interview retrieval."""
from contextlib import contextmanager
from hashlib import sha256
import json
import math
from typing import Any, Annotated

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field, StringConstraints, field_validator

from app.common.config import settings
from app.common.ml.embeddings import embedding_engine

router = APIRouter(prefix="/admin/knowledge", tags=["Internal knowledge management"])
Version = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class DocumentRequest(BaseModel):
    content: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("metadata")
    @classmethod
    def bounded_metadata(cls, value):
        if len(json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")) > 16384:
            raise ValueError("Metadata must not exceed 16 KB")
        return value


class DocumentUpdate(DocumentRequest):
    version: Version


@contextmanager
def connection():
    import psycopg2
    conn = None
    try:
        conn = psycopg2.connect(settings.DATABASE_URL, connect_timeout=3)
        with conn:
            # Transaction poolers reject statement_timeout in startup options.
            # SET LOCAL keeps the limit scoped to this transaction and pool-safe.
            with conn.cursor() as cur:
                cur.execute("SET LOCAL statement_timeout = 5000")
            yield conn
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(503, "Knowledge store is unavailable") from None
    finally:
        if conn is not None:
            conn.close()


def document(row):
    identifier, content, metadata = row
    metadata = metadata or {}
    version = sha256(json.dumps([content, metadata], sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    return {"id": identifier, "content": content, "metadata": metadata, "version": version}


def embed(content):
    try:
        vector = embedding_engine.encode([content], convert_to_tensor=False)[0].tolist()
        if len(vector) != 384 or not all(math.isfinite(value) for value in vector):
            raise ValueError("Unexpected embedding dimensions")
        return vector
    except Exception:
        raise HTTPException(503, "Could not generate document embedding") from None


def locked_document(cur, identifier, version):
    cur.execute("SELECT id, content, metadata FROM document_embeddings WHERE id = %s FOR UPDATE", (identifier,))
    row = cur.fetchone()
    if row is None:
        raise HTTPException(404, "Knowledge document not found")
    if document(row)["version"] != version:
        raise HTTPException(409, "Knowledge document was changed; reload before saving")


@router.get("")
def list_documents(page: int = Query(0, ge=0, le=1000000), size: int = Query(12, ge=1, le=48),
                   keyword: str = Query("", max_length=200)):
    keyword = keyword.strip()
    # Literal substring search: wildcard input must not broaden the filter.
    pattern = "%" + keyword.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
    where = "WHERE content ILIKE %s OR metadata::text ILIKE %s" if keyword else ""
    params = (pattern, pattern) if keyword else ()
    with connection() as conn, conn.cursor() as cur:
        cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
        cur.execute(f"SELECT count(*) FROM document_embeddings {where}", params)
        total = cur.fetchone()[0]
        cur.execute(f"SELECT id, content, metadata FROM document_embeddings {where} ORDER BY id DESC LIMIT %s OFFSET %s",
                    params + (size, page * size))
        return {"content": [document(row) for row in cur.fetchall()], "totalElements": total,
                "totalPages": (total + size - 1) // size, "currentPage": page, "pageSize": size}


@router.post("")
def create_document(request: DocumentRequest):
    from psycopg2.extras import Json
    vector = embed(request.content)
    with connection() as conn, conn.cursor() as cur:
        cur.execute("INSERT INTO document_embeddings(content, metadata, embedding) VALUES (%s, %s, %s::vector) RETURNING id, content, metadata",
                    (request.content, Json(request.metadata), vector))
        return document(cur.fetchone())


@router.put("/{identifier}")
def update_document(identifier: int, request: DocumentUpdate):
    from psycopg2.extras import Json
    if identifier < 1:
        raise HTTPException(422, "Invalid document ID")
    vector = embed(request.content)
    with connection() as conn, conn.cursor() as cur:
        locked_document(cur, identifier, request.version)
        cur.execute("UPDATE document_embeddings SET content = %s, metadata = %s, embedding = %s::vector WHERE id = %s RETURNING id, content, metadata",
                    (request.content, Json(request.metadata), vector, identifier))
        return document(cur.fetchone())


@router.delete("/{identifier}")
def delete_document(identifier: int, version: Version):
    if identifier < 1:
        raise HTTPException(422, "Invalid document ID")
    with connection() as conn, conn.cursor() as cur:
        locked_document(cur, identifier, version)
        cur.execute("DELETE FROM document_embeddings WHERE id = %s", (identifier,))
    return {"deleted": True}
