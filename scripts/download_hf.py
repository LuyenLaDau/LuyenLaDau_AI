"""
Script hỗ trợ tải dataset từ Hugging Face về thư mục data/
Chạy lệnh:
    python scripts/download_hf.py --dataset_name <tên_dataset_hf> --output_filename dataset1.json
"""

import argparse
import os
import json
from datasets import load_dataset

def download_and_save(dataset_name: str, output_filename: str):
    root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(root_dir, "data")
    output_path = os.path.join(data_dir, output_filename)
    
    print(f"Đang tải dataset '{dataset_name}' từ Hugging Face...")
    ds = load_dataset(dataset_name)
    
    print(f"Đang lưu dữ liệu vào {output_path}...")
    
    # Get dataset split (train split or first available split)
    split_name = "train" if "train" in ds else list(ds.keys())[0]
    data_list = ds[split_name].to_list()

    # Save to JSON file cleanly
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data_list, f, ensure_ascii=False, indent=2)
        
    print(f" Tải và lưu thành công {len(data_list)} mẫu dữ liệu vào {output_path}!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, required=True, help="Ví dụ: ImeshThana/interview_questions")
    parser.add_argument("--output_filename", type=str, default="dataset1.json", help="Tên file json lưu vào folder data/")
    args = parser.parse_args()
    
    download_and_save(args.dataset_name, args.output_filename)
