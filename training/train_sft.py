"""
Supervised Fine-Tuning (SFT) Script for Llama 3.2 3B with QLoRA
Usage:
    python training/train_sft.py --dataset_path path/to/dataset.json
"""

import sys
import os
import argparse
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments
)
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from app.core.config import settings as Config

def train_sft(dataset_path: str, output_dir: str = "./models/sft_llama3_2"):
    print(f"Loading Base Model: {Config.BASE_MODEL_NAME}")
    
    # 4-bit Quantization Configuration (NF4)
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    hf_token = Config.HF_TOKEN if Config.HF_TOKEN else os.getenv("HF_TOKEN")

    # Load Base Model
    model = AutoModelForCausalLM.from_pretrained(
        Config.BASE_MODEL_NAME,
        quantization_config=bnb_config,
        device_map="auto",
        token=hf_token
    )
    tokenizer = AutoTokenizer.from_pretrained(Config.BASE_MODEL_NAME, token=hf_token)
    tokenizer.pad_token = tokenizer.eos_token

    model = prepare_model_for_kbit_training(model)

    # LoRA Adapter Config
    peft_config = LoraConfig(
        r=Config.LORA_R,
        lora_alpha=Config.LORA_ALPHA,
        lora_dropout=Config.LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )

    # Training Arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=3,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        logging_steps=10,
        fp16=True,
        save_strategy="epoch",
        optim="paged_adamw_8bit"
    )

    # Load Dataset
    dataset = load_dataset("json", data_files=dataset_path)

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset["train"],
        peft_config=peft_config,
        dataset_text_field="text",
        max_seq_length=1024,
        tokenizer=tokenizer,
        args=training_args,
    )

    print("Starting SFT Training...")
    trainer.train()
    print(f"Saving Fine-tuned Adapter to {output_dir}")
    trainer.model.save_pretrained(output_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_path", type=str, default="data/sample_sft.json")
    parser.add_argument("--output_dir", type=str, default="models/sft_adapter")
    args = parser.parse_args()
    train_sft(args.dataset_path, args.output_dir)
