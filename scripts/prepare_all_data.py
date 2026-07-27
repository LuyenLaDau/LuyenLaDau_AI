"""
Master Data Pipeline Script:
1. Xử lý & Hợp nhất 3 bộ RAG -> data/knowledge_base.json
2. Xử lý bộ dữ liệu Fine-tune -> data/cleaned_sft.json & data/cleaned_dpo.json

Lệnh chạy:
    python scripts/prepare_all_data.py
"""

import sys
import os
import json
import ast
import re

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

def safe_load_json(filename, max_items=None):
    filepath = os.path.join(DATA_DIR, filename)
    if not os.path.exists(filepath):
        print(f"[Warning] File không tồn tại: {filepath}")
        return []
    print(f"Đang nạp file {filename}...")
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
        if max_items and len(data) > max_items:
            print(f"  -> Lấy mẫu {max_items} mục từ {len(data)} mục...")
            return data[:max_items]
        return data

def parse_python_dict_str(raw_str):
    if not raw_str:
        return None, None
    try:
        data = ast.literal_eval(raw_str)
        if isinstance(data, dict):
            return data.get("question", "").strip(), data.get("answer", "").strip()
    except Exception:
        pass
    
    q_match = re.search(r"'question':\s*'(.*?)',\s*'answer':", raw_str)
    a_match = re.search(r"'answer':\s*'(.*?)'}", raw_str)
    if q_match and a_match:
        return q_match.group(1).strip(), a_match.group(1).strip()
    return None, None

def process_rag_datasets():
    print("=== 1. XỬ LÝ DỮ LIỆU RAG (KNOWLEDGE BASE) ===")
    knowledge_records = []
    seen_questions = set()

    imesh_data = safe_load_json("rag_imeshthana.json")
    if not imesh_data:
        imesh_data = safe_load_json("dataset1.json")
        
    for item in imesh_data:
        domain = item.get("input", "Software Engineering")
        q, a = parse_python_dict_str(str(item.get("question_answer", "")))
        if q and a and len(q) > 8 and q not in seen_questions:
            seen_questions.add(q)
            knowledge_records.append({
                "source": "ImeshThana/interview_questions",
                "category": "Technical",
                "domain": domain,
                "question": q,
                "answer": a,
                "content": f"Lĩnh vực: {domain}\nCâu hỏi: {q}\nĐáp án chuẩn: {a}"
            })

    shlok_data = safe_load_json("rag_shlok307.json")
    for item in shlok_data:
        q = item.get("question", item.get("Question", "")).strip()
        a = item.get("answer", item.get("Answer", "")).strip()
        topic = item.get("topic", item.get("category", "General Tech")).strip()
        if q and a and len(q) > 8 and q not in seen_questions:
            seen_questions.add(q)
            knowledge_records.append({
                "source": "Shlok307/Interview_questions",
                "category": "Technical",
                "domain": topic,
                "question": q,
                "answer": a,
                "content": f"Lĩnh vực: {topic}\nCâu hỏi: {q}\nĐáp án chuẩn: {a}"
            })

    ankshi_data = safe_load_json("rag_ankshi.json", max_items=10000)
    for item in ankshi_data:
        q = item.get("question", item.get("Question", item.get("prompt", ""))).strip()
        a = item.get("answer", item.get("Answer", item.get("response", item.get("chosen", "")))).strip()
        category = item.get("category", "HR / Behavioral").strip()
        if q and a and len(q) > 8 and q not in seen_questions:
            seen_questions.add(q)
            knowledge_records.append({
                "source": "Ankshi/hr-interview-dataset",
                "category": "HR",
                "domain": category,
                "question": q,
                "answer": a,
                "content": f"Lĩnh vực: HR & Văn hóa Công ty ({category})\nCâu hỏi: {q}\nĐáp án gợi ý: {a}"
            })

    output_kb_path = os.path.join(DATA_DIR, "knowledge_base.json")
    with open(output_kb_path, "w", encoding="utf-8") as f:
        json.dump(knowledge_records, f, ensure_ascii=False, indent=2)

    print(f"Tổng hợp thành công {len(knowledge_records)} tri thức RAG vào: {output_kb_path}")

def process_finetune_dataset():
    print("\n=== 2. XỬ LÝ DỮ LIỆU FINE-TUNE (SFT & DPO) ===")
    ft_data = safe_load_json("finetune_dinhxuanhuy.json")
    
    sft_records = []
    dpo_records = []

    for idx, item in enumerate(ft_data):
        q = item.get("instruction", item.get("question", item.get("prompt", ""))).strip()
        ans_chosen = item.get("answer", item.get("chosen", item.get("output", ""))).strip()
        ans_rejected = item.get("rejected", "").strip()

        if not q or not ans_chosen:
            continue

        formatted_sft_text = (
            f"<|im_start|>system\nBạn là Chuyên gia Đánh giá Kỹ thuật AI cho hệ thống Luyện Là Đậu.<|im_end|>\n"
            f"<|im_start|>user\nCâu hỏi phỏng vấn: {q}\nCâu trả lời ứng viên: {ans_chosen}<|im_end|>\n"
            f"<|im_start|>assistant\nĐánh giá: Câu trả lời chính xác, bao phủ đủ ý cốt lõi và đi thẳng vào trọng tâm.<|im_end|>"
        )
        sft_records.append({
            "id": idx + 1,
            "instruction": q,
            "answer": ans_chosen,
            "text": formatted_sft_text
        })

        if ans_rejected:
            dpo_records.append({
                "prompt": f"Đánh giá câu trả lời của ứng viên cho câu hỏi: {q}",
                "chosen": f"Câu trả lời ứng viên: {ans_chosen}. Đánh giá: Đúng trọng tâm và chính xác.",
                "rejected": f"Câu trả lời ứng viên: {ans_rejected}. Đánh giá: Chưa đúng trọng tâm hoặc bịa đặt."
            })
        else:
            dpo_records.append({
                "prompt": f"Đánh giá câu trả lời của ứng viên cho câu hỏi: {q}",
                "chosen": f"Câu trả lời ứng viên: {ans_chosen}. Đánh giá: Đúng trọng tâm và chính xác.",
                "rejected": f"Câu trả lời ứng viên: Tôi không rõ vấn đề này. Đánh giá: Chưa đáp ứng yêu cầu phỏng vấn."
            })

    output_sft_path = os.path.join(DATA_DIR, "cleaned_sft.json")
    output_dpo_path = os.path.join(DATA_DIR, "cleaned_dpo.json")

    with open(output_sft_path, "w", encoding="utf-8") as f:
        json.dump(sft_records, f, ensure_ascii=False, indent=2)

    with open(output_dpo_path, "w", encoding="utf-8") as f:
        json.dump(dpo_records, f, ensure_ascii=False, indent=2)

    print(f"Xử lý thành công {len(sft_records)} mẫu SFT vào: {output_sft_path}")
    print(f"Xử lý thành công {len(dpo_records)} mẫu DPO vào: {output_dpo_path}")

if __name__ == "__main__":
    process_rag_datasets()
    process_finetune_dataset()
