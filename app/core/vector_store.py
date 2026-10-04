"""
Backward-compatibility proxy for app.common.ml.vector_store.
"""
from app.common.ml.vector_store import VectorStoreManager, vector_store

__all__ = ["VectorStoreManager", "vector_store"]
