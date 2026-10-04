"""
Backward-compatibility proxy for app.common.ml.embeddings.
"""
from app.common.ml.embeddings import EmbeddingEngine, embedding_engine

__all__ = ["EmbeddingEngine", "embedding_engine"]
