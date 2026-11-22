import psycopg2
import psycopg2.extras
import logging
from pgvector.psycopg2 import register_vector
from typing import List, Dict, Any
from app.common.config import settings

logger = logging.getLogger(__name__)

class VectorStoreManager:
    """
    Manager for PostgreSQL pgvector extension (Supabase / Railway / NeonDB).
    Manages connection pooling, embedding indexing, and vector similarity search.
    """
    def __init__(self, connection_url: str = settings.DATABASE_URL):
        self.connection_url = connection_url

    def get_connection(self):
        import psycopg2
        from pgvector.psycopg2 import register_vector
        try:
            conn = psycopg2.connect(self.connection_url, connect_timeout=2)
            try:
                register_vector(conn)
            except Exception:
                pass
            return conn
        except Exception as e:
            logger.warning("Cannot connect to pgvector: %s", type(e).__name__)
            return None

    def initialize_db(self):
        if not settings.VECTOR_SCHEMA_AUTOCREATE:
            return
        from pgvector.psycopg2 import register_vector
        conn = self.get_connection()
        if not conn:
            return
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            conn.commit()
            try:
                register_vector(conn)
            except Exception:
                pass
            cur.execute("""
                CREATE TABLE IF NOT EXISTS document_embeddings (
                    id SERIAL PRIMARY KEY,
                    content TEXT NOT NULL,
                    metadata JSONB,
                    embedding vector(384) -- 384 dimensions for paraphrase-multilingual-MiniLM-L12-v2
                );
            """)
            conn.commit()
            # Create HNSW index for high-speed cosine vector search
            try:
                cur.execute("""
                    CREATE INDEX IF NOT EXISTS idx_doc_embeddings_hnsw
                    ON document_embeddings USING hnsw (embedding vector_cosine_ops);
                """)
                conn.commit()
            except Exception as e:
                logger.warning("HNSW index creation skipped: %s", type(e).__name__)
        conn.close()

    def insert_documents(self, contents: List[str], embeddings: List[List[float]], metadatas: List[Dict[str, Any]] = None, batch_size: int = 200):
        """
        Fast batch insertion using psycopg2.extras.execute_values for high throughput.
        """
        import psycopg2.extras
        conn = self.get_connection()
        if not conn:
            return
        if metadatas is None:
            metadatas = [{} for _ in contents]

        data_tuples = [
            (content, psycopg2.extras.Json(meta), emb)
            for content, emb, meta in zip(contents, embeddings, metadatas)
        ]

        query = "INSERT INTO document_embeddings (content, metadata, embedding) VALUES %s;"
        with conn.cursor() as cur:
            for i in range(0, len(data_tuples), batch_size):
                batch = data_tuples[i:i + batch_size]
                psycopg2.extras.execute_values(cur, query, batch, template="(%s, %s, %s::vector)")
                conn.commit()
        conn.close()

    def similarity_search(
        self,
        query_embedding: List[float],
        top_k: int = 3,
        doc_type: str = None,
        role: str = None,
        level: str = None
    ) -> List[Dict[str, Any]]:
        """
        Cosine similarity search with structured citation extraction and optional metadata filtering.
        """
        conn = self.get_connection()
        if not conn:
            return []

        results = []
        try:
            with conn.cursor() as cur:
                where_clauses = []
                params = [query_embedding]

                if doc_type:
                    where_clauses.append("metadata->>'doc_type' = %s")
                    params.append(doc_type)
                if role:
                    where_clauses.append("metadata->>'role' ILIKE %s")
                    params.append(f"%{role}%")
                if level:
                    where_clauses.append("metadata->>'level' ILIKE %s")
                    params.append(f"%{level}%")

                where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
                params.extend([query_embedding, max(1, min(int(top_k), 20))])

                sql = f"""
                    SELECT content, metadata, 1 - (embedding <=> %s::vector) AS similarity
                    FROM document_embeddings
                    {where_sql}
                    ORDER BY embedding <=> %s::vector ASC
                    LIMIT %s;
                """

                cur.execute(sql, tuple(params))
                rows = cur.fetchall()
                for row in rows:
                    content = row[0]
                    metadata = row[1] or {}
                    similarity = round(float(row[2]), 4)
                    citation = metadata.get("citation", f"[{metadata.get('source_file', 'unknown')}]")

                    results.append({
                        "content": content,
                        "metadata": metadata,
                        "citation": citation,
                        "similarity": similarity
                    })
        except Exception as e:
            logger.error("Vector search failed: %s", type(e).__name__)
        finally:
            conn.close()

        return results


vector_store = VectorStoreManager()
