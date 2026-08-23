import os
import sys
import argparse
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from app.core.config import settings as Config

def merge_adapter(adapter_path: str, output_dir: str):
    base_model_name = "unsloth/Llama-3.2-3B-Instruct"
    print(f"Loading Base Model: {base_model_name}")
    hf_token = Config.HF_TOKEN if Config.HF_TOKEN else os.getenv("HF_TOKEN")
    
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        token=hf_token
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, token=hf_token)
    
    print(f"Loading LoRA Adapter from: {adapter_path}")
    model = PeftModel.from_pretrained(base_model, adapter_path)
    
    print("Merging adapter weights with base model...")
    merged_model = model.merge_and_unload()
    
    print(f"Saving merged model to: {output_dir}")
    merged_model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("[Success] Merged model created successfully!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=str, default="d:/KLTN/Code/models/dpo_adapter")
    parser.add_argument("--output", type=str, default="d:/KLTN/Code/models/merged_dpo")
    args = parser.parse_args()
    merge_adapter(args.adapter, args.output)
