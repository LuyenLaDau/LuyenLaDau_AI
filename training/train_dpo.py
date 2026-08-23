"""
Direct Preference Optimization (DPO) Script for Llama 3.2 3B
Aligns model preferences with expected output (y_w) vs undesirable output (y_l).
Usage:
    python training/train_dpo.py --dataset_path path/to/dpo_data.json
"""

import sys
import os
import argparse
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainingArguments
from peft import LoraConfig
from trl import DPOTrainer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from app.core.config import settings as Config

def train_dpo(dataset_path: str, output_dir: str = "models/dpo_adapter"):
    print(f"Loading Base Model for DPO: {Config.BASE_MODEL_NAME}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )

    hf_token = Config.HF_TOKEN if Config.HF_TOKEN else os.getenv("HF_TOKEN")

    model = AutoModelForCausalLM.from_pretrained(
        Config.BASE_MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        token=hf_token
    )
    tokenizer = AutoTokenizer.from_pretrained(Config.BASE_MODEL_NAME, token=hf_token)
    tokenizer.pad_token = tokenizer.eos_token

    peft_config = LoraConfig(
        r=Config.LORA_R,
        lora_alpha=Config.LORA_ALPHA,
        lora_dropout=Config.LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "v_proj"]
    )

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        learning_rate=5e-7,
        logging_steps=10,
        num_train_epochs=2,
        fp16=True,
        optim="paged_adamw_8bit"
    )

    dataset = load_dataset("json", data_files=dataset_path)

    dpo_trainer = DPOTrainer(
        model=model,
        ref_model=None, # TRL automatically handles implicit reference model for Peft
        args=training_args,
        beta=Config.DPO_BETA,
        train_dataset=dataset["train"],
        tokenizer=tokenizer,
        peft_config=peft_config,
        max_length=1024,
        max_prompt_length=512,
    )

    print("Starting DPO Training...")
    dpo_trainer.train()
    print(f"Saving DPO Adapter to {output_dir}")
    dpo_trainer.model.save_pretrained(output_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", type=str, default="data/sample_dpo.json")
    parser.add_argument("--output_dir", type=str, default="models/dpo_adapter")
    args = parser.parse_args()
    train_dpo(args.dataset_path, args.output_dir)
