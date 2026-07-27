import json
import httpx
from typing import List, Optional
from configs.config import Config

class OllamaClient:
    """
    Client wrapper for interacting with local Ollama Llama 3.2 3B instance.
    """
    def __init__(self, host: str = Config.OLLAMA_HOST, model: str = Config.OLLAMA_MODEL_NAME):
        self.host = host
        self.model = model
        self.generate_url = f"{self.host}/api/generate"

    def generate(self, prompt: str, temperature: float = 0.0, max_tokens: int = 512) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens
            }
        }
        try:
            response = httpx.post(self.generate_url, json=payload, timeout=60.0)
            if response.status_code == 200:
                return response.json().get("response", "").strip()
            else:
                raise Exception(f"Ollama returned status code {response.status_code}: {response.text}")
        except Exception as e:
            print(f"[OllamaClient Error] {e}")
            return ""

    def generate_hypothetical_questions(self, candidate_answer: str) -> List[str]:
        prompt = (
            f"Dựa trên câu trả lời sau đây của ứng viên, hãy tạo ra 3 câu hỏi ngắn gọn mà câu trả lời này hướng tới trả lời.\n"
            f"Trả lời dưới dạng danh sách JSON chỉ chứa 3 chuỗi câu hỏi.\n\n"
            f"Câu trả lời ứng viên: \"{candidate_answer}\"\n\n"
            f"JSON Output (chỉ xuất JSON array [\"Câu hỏi 1\", \"Câu hỏi 2\", \"Câu hỏi 3\"]):"
        )
        raw_output = self.generate(prompt, temperature=0.0)
        try:
            start_idx = raw_output.find("[")
            end_idx = raw_output.rfind("]") + 1
            if start_idx != -1 and end_idx > start_idx:
                questions = json.loads(raw_output[start_idx:end_idx])
                return [str(q).strip() for q in questions[:3]]
        except Exception as e:
            print(f"[Parsing Error] Could not parse hypothetical questions: {e}")

        # Fallback
        return [candidate_answer]

    def rag_generate(self, question: str, contexts: List[str]) -> str:
        context_str = "\n---\n".join(contexts)
        prompt = (
            f"Bạn là trợ lý AI chuyên nghiệp. Hãy trả lời câu hỏi dựa trên các tài liệu tham khảo dưới đây.\n\n"
            f"Tài liệu tham khảo:\n{context_str}\n\n"
            f"Câu hỏi: {question}\n\n"
            f"Câu trả lời:"
        )
        return self.generate(prompt, temperature=0.2)

ollama_client = OllamaClient()
