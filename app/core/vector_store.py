import psycopg2
import psycopg2.extras
from pgvector.psycopg2 import register_vector
from typing import List, Dict, Any
from app.core.config import settings

class VectorStoreManager:
    """
    Manager for PostgreSQL pgvector extension (Supabase / Railway / NeonDB).
    Manages connection pooling, embedding indexing, and vector similarity search.
    """
    def __init__(self, connection_url: str = settings.DATABASE_URL):
        self.connection_url = connection_url

    def get_connection(self):
        try:
            conn = psycopg2.connect(self.connection_url)
            try:
                register_vector(conn)
            except Exception:
                pass
            return conn
        except Exception as e:
            print(f"[VectorStore Connection Warning] Unable to connect to PostgreSQL pgvector: {e}")
            return None

    def initialize_db(self):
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
                    embedding vector(384) -- 384 dimensions for all-MiniLM-L6-v2
                );
            """)
            conn.commit()
        conn.close()

    def insert_documents(self, contents: List[str], embeddings: List[List[float]], metadatas: List[Dict[str, Any]] = None):
        conn = self.get_connection()
        if not conn:
            return
        if metadatas is None:
            metadatas = [{} for _ in contents]

        with conn.cursor() as cur:
            for content, emb, meta in zip(contents, embeddings, metadatas):
                cur.execute(
                    "INSERT INTO document_embeddings (content, metadata, embedding) VALUES (%s, %s, %s);",
                    (content, psycopg2.extras.Json(meta), emb)
                )
            conn.commit()
        conn.close()

    def similarity_search(self, query_embedding: List[float], top_k: int = 3) -> List[Dict[str, Any]]:
        conn = self.get_connection()
        if not conn:
            return []
        
        results = []
        try:
            with conn.cursor() as cur:
                # Cosine distance operator (<=>) in pgvector
                cur.execute(
                    """
                    SELECT content, metadata, 1 - (embedding <=> %s::vector) AS similarity
                    FROM document_embeddings
                    ORDER BY embedding <=> %s::vector ASC
                    LIMIT %s;
                    """,
                    (query_embedding, query_embedding, top_k)
                )
                rows = cur.fetchall()
                for row in rows:
                    results.append({
                        "content": row[0],
                        "metadata": row[1],
                        "similarity": round(float(row[2]), 4)
                    })
        except Exception as e:
            print(f"[VectorStore Query Error] {e}")
        finally:
            conn.close()

        return results

vector_store = VectorStoreManager()
