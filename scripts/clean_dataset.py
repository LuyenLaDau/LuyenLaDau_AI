"""
Script làm sạch và chuẩn hóa Dataset (Ankshi / QA pairs / ImeshThana interview questions)
Loại bỏ câu ngắn, bóc tách chuỗi Python dict trong 'question_answer', và format chuẩn ChatML cho SFT.

Lệnh chạy:
    python scripts/clean_dataset.py --input_file data/dataset1.json --output_file data/cleaned_sft.json
"""

import json
import argparse
import os
import ast
import re

def parse_question_answer(qa_raw: str):
    if not qa_raw:
        return None, None
    try:
        # Try evaluating python literal string
        data = ast.literal_eval(qa_raw)
        if isinstance(data, dict):
            return data.get("question", "").strip(), data.get("answer", "").strip()
    except Exception:
        pass

    # Regex fallback
    q_match = re.search(r"'question':\s*'(.*?)',\s*'answer':", qa_raw)
    a_match = re.search(r"'answer':\s*'(.*?)'}", qa_raw)
    if q_match and a_match:
        return q_match.group(1).strip(), a_match.group(1).strip()

    return None, None

def clean_and_format_dataset(input_file: str, output_file: str, min_length: int = 10):
    if not os.path.exists(input_file):
        print(f"[Error] File đầu vào không tồn tại: {input_file}")
        return

    print(f"Đang đọc và xử lý dữ liệu từ {input_file}...")
    with open(input_file, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    cleaned_samples = []
    skipped_count = 0

    for item in raw_data:
        question, answer = None, None

        # Format A: Normal dict with 'question' & 'answer'
        if "question" in item and "answer" in item:
            question = str(item["question"]).strip()
            answer = str(item["answer"]).strip()
        # Format B: ImeshThana format with 'question_answer' string
        elif "question_answer" in item:
            question, answer = parse_question_answer(str(item["question_answer"]))

        if not question or not answer or len(question) < min_length or len(answer) < min_length:
            skipped_count += 1
            continue

        domain = item.get("input", "general_tech")

        # Format ChatML cho Llama 3.2 SFT
        formatted_text = (
            f"<|im_start|>system\nBạn là Chuyên gia Đánh giá Kỹ thuật AI cho hệ thống Luyện Là Đậu. Lĩnh vực: {domain}.<|im_end|>\n"
            f"<|im_start|>user\nCâu hỏi: {question}\nCâu trả lời ứng viên: {answer}<|im_end|>\n"
            f"<|im_start|>assistant\nĐánh giá: Câu trả lời chính xác, bao phủ đủ các ý cốt lõi.<|im_end|>"
        )

        cleaned_samples.append({
            "domain": domain,
            "question": question,
            "answer": answer,
            "text": formatted_text
        })

    print(f"Hoàn thành! Đã xử lý {len(cleaned_samples)} mẫu dữ liệu hợp lệ (bỏ qua {skipped_count} mẫu yếu/lỗi).")

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(cleaned_samples, f, ensure_ascii=False, indent=2)

    print(f"Đã lưu file dữ liệu sạch vào: {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=str, default="data/dataset1.json")
    parser.add_argument("--output_file", type=str, default="data/cleaned_sft.json")
    parser.add_argument("--min_length", type=int, default=10)
    args = parser.parse_args()

    clean_and_format_dataset(args.input_file, args.output_file, args.min_length)
