import sys
import os
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from app.core.config import settings as Config




def create_modelfile(adapter_path: str, model_name: str, base_model: str):
    """
    Creates an Ollama Modelfile for packaging fine-tuned LoRA adapters with base model.
    """
    modelfile_content = f"""FROM {base_model}
ADAPTER {adapter_path}

PARAMETER temperature 0.1
PARAMETER top_p 0.9

SYSTEM \"\"\"
Bạn là trợ lý AI đóng vai giám khảo phỏng vấn cho ứng dụng Luyện Là Đậu. 
Nhiệm vụ của bạn là đánh giá chuyên sâu, công bằng và mang tính xây dựng cho câu trả lời của ứng viên.
\"\"\"
"""
    output_path = "Modelfile.luyenladau"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(modelfile_content)
    
    print(f"[Success] Generated {output_path}")
    print(f"To create the Ollama model, run:")
    print(f"  ollama create {model_name} -f {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create Ollama Modelfile with LoRA Adapter")
    parser.add_argument("--adapter", type=str, default=Config.SFT_ADAPTER_PATH, help="Path to LoRA adapter")
    parser.add_argument("--name", type=str, default="llama3.2-luyenladau:latest", help="Ollama model name")
    parser.add_argument("--base", type=str, default="llama3.2:3b", help="Base Ollama model name")
    args = parser.parse_args()

    create_modelfile(args.adapter, args.name, args.base)
