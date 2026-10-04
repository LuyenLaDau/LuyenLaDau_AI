import sys
import os
import json
try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.common.ml.embeddings import embedding_engine
from app.common.ml.vector_store import vector_store

queries = [
    "Tiêu chí đánh giá cấp Senior cho vị trí Backend Engineer là gì?",
    "REST API là gì và phân biệt functional với non-functional requirements?"
]

for q in queries:
    print("=" * 60)
    print(f"QUERY: {q}")
    vec = embedding_engine.encode([q])[0].cpu().tolist()
    results = vector_store.similarity_search(vec, top_k=2)
    for idx, r in enumerate(results):
        print(f"--- Top {idx + 1} (Score: {r['similarity']}) ---")
        print(f"Citation: {r['citation']}")
        print(f"Source: {r['metadata'].get('source_file')}")
        print(f"Doc Type: {r['metadata'].get('doc_type')}")
        print(f"Role: {r['metadata'].get('role')} | Level: {r['metadata'].get('level')}")
        print(f"Content preview: {r['content'][:150]}...\n")
