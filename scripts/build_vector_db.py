"""
Pipeline Tái tạo & Nạp dữ liệu Vector Store Chuẩn Hóa cho Agentic RAG:
Luồng: Chunking -> Flat Citation Metadata -> Batch Embedding (paraphrase-multilingual-MiniLM-L12-v2) -> PostgreSQL pgvector.

Dữ liệu nguồn chuẩn hóa:
1. data/job_role_benchmarks.json (Khung năng lực & tiêu chí đánh giá vị trí, cấp bậc)
2. data/interview_qa_bank.json (Ngân hàng câu hỏi & đáp án phỏng vấn chuẩn hóa)

Lệnh chạy:
    python scripts/build_vector_db.py
"""

import sys
import os
import json
import time
import argparse
from typing import List, Dict, Any, Tuple

# Reconfigure stdout & stderr for UTF-8 console output on Windows
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

# Tự động thêm thư mục gốc dự án vào PYTHONPATH
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from app.common.ml.embeddings import embedding_engine
from app.common.ml.vector_store import vector_store

DATA_DIR = os.path.join(PROJECT_ROOT, "data")
JOBS_PATH = os.path.join(DATA_DIR, "job_role_benchmarks.json")
JOBS_LEGACY_PATH = os.path.join(DATA_DIR, "synthetic_kb_jobs.json")
QA_PATH = os.path.join(DATA_DIR, "interview_qa_bank.json")
QA_LEGACY_PATH = os.path.join(DATA_DIR, "knowledge_base.json")


def chunk_job_benchmarks(jobs_file: str) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Semantic Section-based Chunking cho Job Role Benchmarks.
    Mỗi role tạo:
      - 1 Overview Chunk (Tổng quan vai trò + Core stack)
      - 5 Level Chunks (Intern, Junior, Middle, Senior, Lead / Architect kèm Header Injection)
    """
    contents = []
    metadatas = []

    if not os.path.exists(jobs_file):
        print(f"[Warning] File jobs không tồn tại: {jobs_file}")
        return contents, metadatas

    with open(jobs_file, "r", encoding="utf-8") as f:
        jobs = json.load(f)

    for item in jobs:
        role_name = item.get("target_role_name", "").strip()
        overall_skills = item.get("overall_skills", [])
        level_reqs = item.get("level_requirements", {})
        skills_str = ", ".join(overall_skills[:8])

        # 1. Chunk Overview
        overview_text = (
            f"[Chuẩn Khung Năng Lực Vị Trí: {role_name}]\n"
            f"Vị trí: {role_name}\n"
            f"Ngăn xếp kỹ năng cốt lõi: {skills_str}\n"
            f"Các cấp bậc áp dụng: Intern, Junior, Middle, Senior, Lead / Architect\n"
            f"Mô tả định hướng: Ứng viên cho vị trí {role_name} được đánh giá toàn diện qua "
            f"khả năng ứng dụng kỹ thuật thực tế ({skills_str}), tư duy giải quyết vấn đề và năng lực theo từng cấp bậc."
        )
        overview_meta = {
            "source_file": "job_role_benchmarks.json",
            "doc_type": "job_overview",
            "role": role_name,
            "level": "All",
            "citation": f"[Job Benchmark | {role_name} - Tổng Quan]",
            "skills": overall_skills[:6]
        }
        contents.append(overview_text)
        metadatas.append(overview_meta)

        # 2. Level Benchmark Chunks (Header Injection)
        for lvl_name, lvl_info in level_reqs.items():
            exp_years = lvl_info.get("experience_years", "")
            req_skills = lvl_info.get("required_skills", [])
            responsibilities = lvl_info.get("responsibilities", [])
            rubric = lvl_info.get("cv_rating_rubric", "")

            req_skills_str = "; ".join(req_skills)
            resp_str = "; ".join(responsibilities)

            level_text = (
                f"[Khung Năng Lực & Tiêu Chí Đánh Giá: {role_name} - Cấp bậc {lvl_name}]\n"
                f"Vị trí: {role_name} | Cấp bậc: {lvl_name} ({exp_years})\n"
                f"Kỹ năng yêu cầu: {req_skills_str}\n"
                f"Trách nhiệm công việc chính: {resp_str}\n"
                f"Tiêu chí chấm điểm (Rubric): {rubric}"
            )
            level_meta = {
                "source_file": "job_role_benchmarks.json",
                "doc_type": "job_benchmark",
                "role": role_name,
                "level": lvl_name,
                "citation": f"[Job Benchmark | {role_name} - {lvl_name}]",
                "skills": req_skills[:6]
            }
            contents.append(level_text)
            metadatas.append(level_meta)

    return contents, metadatas


def chunk_interview_qa(qa_file: str) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Semantic Atomic Chunking cho Interview Q&A Bank.
    Mỗi record là 1 đơn vị nguyên tử (~150-250 tokens), không cắt xén làm gãy câu hỏi/đáp án.
    """
    contents = []
    metadatas = []

    if not os.path.exists(qa_file):
        print(f"[Warning] File Q&A không tồn tại: {qa_file}")
        return contents, metadatas

    with open(qa_file, "r", encoding="utf-8") as f:
        qa_items = json.load(f)

    for item in qa_items:
        qa_id = item.get("id", "N/A")
        q = item.get("question", "").strip()
        a = item.get("answer", "").strip()
        category = item.get("category", "Kỹ thuật")
        domain = item.get("domain", "")
        level = item.get("level", "Junior")
        target_roles = item.get("target_roles", [])
        skills = item.get("skills", [])
        rubric = item.get("cv_rating_rubric", "")

        roles_str = ", ".join(target_roles[:3]) if target_roles else "Software Engineer"
        skills_str = ", ".join(skills[:5]) if skills else "Chung"

        content_text = (
            f"[Ngân Hàng Câu Hỏi & Đáp Án Phỏng Vấn: #{qa_id}]\n"
            f"Vị trí áp dụng: {roles_str}\n"
            f"Cấp độ: {level} | Danh mục: {category} ({domain})\n"
            f"Kỹ năng đánh giá: {skills_str}\n"
            f"Câu hỏi: {q}\n"
            f"Đáp án chuẩn: {a}\n"
            f"Tiêu chí chấm điểm: {rubric}"
        )

        citation_str = f"[Interview Q&A #{qa_id} | {roles_str} - {level}]"
        meta = {
            "source_file": "interview_qa_bank.json",
            "doc_type": "interview_qa",
            "qa_id": qa_id,
            "role": roles_str,
            "level": level,
            "category": category,
            "citation": citation_str,
            "skills": skills[:5]
        }
        contents.append(content_text)
        metadatas.append(meta)

    return contents, metadatas


def run_pipeline(batch_size: int = 64):
    start_time = time.time()
    print("================================================================================")
    print("🚀 BẮT ĐẦU PIPELINE NẠP DỮ LIỆU VECTOR STORE CHO AGENTIC RAG")
    print(f"Mô hình Embedding: paraphrase-multilingual-MiniLM-L12-v2 (384-d, đa ngữ)")
    print("================================================================================")

    # 1. Khởi tạo Bảng pgvector & HNSW index
    print("\n[Bước 1/4] Khởi tạo Bảng PostgreSQL pgvector & HNSW Index...")
    vector_store.initialize_db()

    # 2. Thực hiện Chunking dữ liệu kèm Citations
    print("\n[Bước 2/4] Tiến hành Semantic Chunking & Gán nhãn Flat Citations...")
    jobs_src = JOBS_PATH if os.path.exists(JOBS_PATH) else JOBS_LEGACY_PATH
    qa_src = QA_PATH if os.path.exists(QA_PATH) else QA_LEGACY_PATH

    print(f" -> Đang xử lý file Chuẩn Khung Năng Lực: {jobs_src}...")
    job_contents, job_metadatas = chunk_job_benchmarks(jobs_src)
    print(f"    ✓ Đã tạo {len(job_contents)} chunks từ Job Benchmarks.")

    print(f" -> Đang xử lý file Ngân Hàng Câu Hỏi Q&A: {qa_src}...")
    qa_contents, qa_metadatas = chunk_interview_qa(qa_src)
    print(f"    ✓ Đã tạo {len(qa_contents)} atomic chunks từ Interview Q&A Bank.")

    all_contents = job_contents + qa_contents
    all_metadatas = job_metadatas + qa_metadatas
    total_docs = len(all_contents)
    print(f"\n📊 TỔNG CỘNG: {total_docs} chunks sẵn sàng mã hóa và nạp vào Vector DB.")

    if total_docs == 0:
        print("[Lỗi] Không có dữ liệu để nạp. Vui lòng kiểm tra lại đường dẫn thư mục data/.")
        return

    # 3. Mã hóa Batch Embedding & Lưu vào DB
    print(f"\n[Bước 3/4] Đang tính toán Embeddings theo Batch (Batch Size = {batch_size})...")
    
    total_inserted = 0
    num_batches = (total_docs + batch_size - 1) // batch_size

    for b_idx in range(num_batches):
        b_start = b_idx * batch_size
        b_end = min(b_start + batch_size, total_docs)
        
        batch_text = all_contents[b_start:b_end]
        batch_meta = all_metadatas[b_start:b_end]

        # Encode bằng SentenceTransformers
        embeddings_tensor = embedding_engine.encode(batch_text, convert_to_tensor=True)
        embeddings_list = embeddings_tensor.cpu().numpy().tolist()

        # Lưu thẳng batch vào PostgreSQL
        vector_store.insert_documents(batch_text, embeddings_list, batch_meta, batch_size=batch_size)
        total_inserted += len(batch_text)

        percent = (total_inserted / total_docs) * 100
        print(f" -> Đã nạp: {total_inserted}/{total_docs} chunks ({percent:.1f}%) [Batch {b_idx + 1}/{num_batches}]")

    elapsed = time.time() - start_time
    print("\n================================================================================")
    print(f"✅ HOÀN TẤT THÀNH CÔNG!")
    print(f" - Tổng số vector chunks đã nạp: {total_inserted}")
    print(f"   + Job Role Benchmark Chunks: {len(job_contents)}")
    print(f"   + Interview Q&A Bank Chunks: {len(qa_contents)}")
    print(f" - Thời gian thực thi: {elapsed:.2f} giây")
    print(f" - Bảng dữ liệu: PostgreSQL pgvector 'document_embeddings'")
    print(f" - Mô hình thống nhất: paraphrase-multilingual-MiniLM-L12-v2")
    print("================================================================================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build and Populate Vector Database for Agentic RAG")
    parser.add_argument("--batch_size", type=int, default=64, help="Embedding batch size")
    args = parser.parse_args()

    run_pipeline(batch_size=args.batch_size)
