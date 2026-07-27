"""
Script nạp/refresh kiến thức tài liệu từ data/ vào PostgreSQL pgvector (Supabase/Railway/NeonDB).
Lệnh chạy:
    python scripts/build_vector_db.py --data_file data/knowledge_base.json
"""

import sys
import os
import json
import argparse

# Tự động thêm thư mục gốc dự án vào PYTHONPATH
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.core.embeddings import embedding_engine
from app.core.vector_store import vector_store

def build_vector_database(data_file: str):
    if not os.path.exists(data_file):
        print(f"[Warning] File tài liệu không tồn tại: {data_file}. Đang khởi tạo bảng trống...")
        vector_store.initialize_db()
        return

    print("1. Khởi tạo Bảng PostgreSQL pgvector...")
    vector_store.initialize_db()

    print(f"2. Đọc file tài liệu {data_file}...")
    with open(data_file, "r", encoding="utf-8") as f:
        docs = json.load(f)

    contents = [d.get("content", str(d)) for d in docs]
    metadatas = [d.get("metadata", {}) for d in docs]

    print(f"3. Đang tạo Embeddings véc-tơ cho {len(contents)} đoạn văn bản...")
    embeddings = embedding_engine.encode(contents).cpu().numpy().tolist()

    print("4. Lưu thông tin vào Database...")
    vector_store.insert_documents(contents, embeddings, metadatas)
    print("Hoàn thành Refresh Vector Database!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_file", type=str, default="data/knowledge_base.json")
    args = parser.parse_args()

    build_vector_database(args.data_file)
