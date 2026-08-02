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

    def generate(self, prompt: str, temperature: float = 0.0, max_tokens: int = 512, format_json: bool = False) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens
            }
        }
        if format_json:
            payload["format"] = "json"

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
        raw_output = self.generate(prompt, temperature=0.0, format_json=True)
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

    def evaluate_candidate_llm_judge(
        self,
        question: str,
        candidate_answer: str,
        reference_answer: Optional[str] = None,
        persona_prompt: Optional[str] = None
    ) -> dict:
        ref_text = f"Đáp án tham khảo: \"{reference_answer}\"\n" if reference_answer else ""
        persona_context = f"Phong thái đóng vai: {persona_prompt}\n" if persona_prompt else ""
        
        prompt = (
            f"Bạn là giám khảo phỏng vấn kỹ thuật AI.\n"
            f"{persona_context}"
            f"Câu hỏi phỏng vấn: \"{question}\"\n"
            f"Câu trả lời của ứng viên: \"{candidate_answer}\"\n"
            f"{ref_text}\n"
            f"Hãy đánh giá câu trả lời trên và xuất kết quả dưới dạng duy nhất một JSON object có các field: reasoning_score (float 0-100), strengths (list str), improvements (list str), persona_comment (str).\n"
            f"Ví dụ format JSON:\n"
            f"{{\n"
            f'  "reasoning_score": 85.0,\n'
            f'  "strengths": ["Điểm mạnh 1", "Điểm mạnh 2"],\n'
            f'  "improvements": ["Điểm cần cải thiện 1"],\n'
            f'  "persona_comment": "Nhận xét tổng quan theo đúng phong thái giám khảo."\n'
            f"}}\n"
        )
        raw_output = self.generate(prompt, temperature=0.1, max_tokens=768, format_json=True)
        try:
            start_idx = raw_output.find("{")
            end_idx = raw_output.rfind("}") + 1
            if start_idx != -1 and end_idx > start_idx:
                json_str = raw_output[start_idx:end_idx]
                parsed = json.loads(json_str)
                return {
                    "reasoning_score": float(parsed.get("reasoning_score", 70.0)),
                    "strengths": list(parsed.get("strengths", [])),
                    "improvements": list(parsed.get("improvements", [])),
                    "persona_comment": str(parsed.get("persona_comment", "Câu trả lời khá ổn nhưng cần trau dồi thêm."))
                }
        except Exception as e:
            print(f"[LLM Judge Parsing Error] {e}")

        # Fallback if parsing fails
        return {
            "reasoning_score": 70.0,
            "strengths": ["Ứng viên đã nỗ lực trả lời câu hỏi."],
            "improvements": ["Cần làm rõ hơn kiến thức chuyên môn và cấu trúc câu trả lời."],
            "persona_comment": "Câu trả lời tạm ổn nhưng chưa thực sự ấn tượng."
        }

    def generate_interview_start(
        self,
        persona_prompt: str,
        target_role: str,
        seniority_level: str = "junior",
        job_description: Optional[str] = None,
        cv_summary: Optional[str] = None
    ) -> dict:
        jd_text = f"Mô tả công việc (JD): {job_description}\n" if job_description else ""
        cv_text = f"Tóm tắt CV ứng viên: {cv_summary}\n" if cv_summary else ""

        prompt = (
            f"{persona_prompt}\n\n"
            f"Bạn đang bắt đầu buổi phỏng vấn thử cho vị trí: {target_role} (Cấp độ/Trình độ: {seniority_level.upper()}).\n"
            f"{jd_text}"
            f"{cv_text}\n"
            f"Nhiệm vụ: Hãy đưa ra lời chào mở đầu đúng phong thái Persona (tự xưng danh bằng chức danh Persona của bạn, tuyệt đối không dùng placeholder như [Tên của bạn]).\n"
            f"Sau đó đặt câu hỏi phỏng vấn mở đầu phù hợp với vị trí {target_role} và cấp độ {seniority_level.upper()}.\n"
            f"Xuất kết quả duy nhất dưới dạng JSON Object:\n"
            f"{{\n"
            f'  "greeting": "Lời chào mở đầu...",\n'
            f'  "first_question": "Câu hỏi phỏng vấn mở đầu..."\n'
            f"}}\n"
        )
        raw = self.generate(prompt, temperature=0.3, max_tokens=512, format_json=True)
        try:
            start_idx = raw.find("{")
            end_idx = raw.rfind("}") + 1
            if start_idx != -1 and end_idx > start_idx:
                parsed = json.loads(raw[start_idx:end_idx])
                return {
                    "greeting": str(parsed.get("greeting", "Chào bạn, hoan nghênh bạn đến với buổi phỏng vấn.")),
                    "first_question": str(parsed.get("first_question", f"Hãy giới thiệu bản thân và kinh nghiệm liên quan đến vị trí {target_role} cấp độ {seniority_level.upper()}."))
                }
        except Exception as e:
            print(f"[Interview Start Parsing Error] {e}")

        return {
            "greeting": "Chào bạn, hoan nghênh bạn tham gia buổi phỏng vấn hôm nay.",
            "first_question": f"Hãy giới thiệu bản thân và lý do bạn muốn ứng tuyển vị trí {target_role} ({seniority_level.upper()})."
        }

    def generate_interview_turn(
        self,
        persona_prompt: str,
        target_role: str,
        seniority_level: str = "junior",
        history_text: str = "",
        candidate_answer: str = "",
        context_docs: Optional[List[str]] = None
    ) -> str:
        ref_docs = "\n---\n".join(context_docs) if context_docs else ""
        doc_prompt = f"Tài liệu tham khảo chuyên môn:\n{ref_docs}\n\n" if ref_docs else ""

        prompt = (
            f"{persona_prompt}\n\n"
            f"Buổi phỏng vấn vị trí: {target_role} (Cấp độ kỳ vọng: {seniority_level.upper()})\n"
            f"{doc_prompt}"
            f"Nhật ký phỏng vấn trước đó:\n{history_text}\n\n"
            f"Câu trả lời mới nhất của ứng viên: \"{candidate_answer}\"\n\n"
            f"Nhiệm vụ:\n"
            f"1. Đánh giá câu trả lời mới nhất của ứng viên dựa trên kỳ vọng cấp độ {seniority_level.upper()}.\n"
            f"2. Nhận xét ngắn gọn, chỉ rõ điểm trúng hoặc thiếu sót kỹ thuật.\n"
            f"3. Đặt câu hỏi phỏng vấn tiếp theo chuẩn chuẩn mực cho cấp độ {seniority_level.upper()} (dựa trên Tài liệu tham khảo nếu có).\n"
            f"Phong thái: Đóng đúng vai Persona, xưng hô phù hợp, tuyệt đối không dùng placeholder.\n"
            f"Trả lời:"
        )
        res = self.generate(prompt, temperature=0.3, max_tokens=512)
        if res and res.strip():
            return res.strip()
        
        return f"Cảm ơn câu trả lời của bạn. Bạn có thể giải thích chi tiết hơn hoặc đưa ra ví dụ thực tế liên quan đến vị trí {target_role} ({seniority_level.upper()}) không?"

    def generate_interview_finalize(
        self,
        persona_prompt: str,
        target_role: str,
        seniority_level: str = "junior",
        history_text: str = ""
    ) -> dict:
        prompt = (
            f"{persona_prompt}\n\n"
            f"Buổi phỏng vấn thử cho vị trí {target_role} (Cấp độ kỳ vọng: {seniority_level.upper()}) đã kết thúc.\n"
            f"Dưới đây là toàn bộ nhật ký trao đổi:\n{history_text}\n\n"
            f"Hãy đánh giá tổng quan toàn bộ buổi phỏng vấn dựa trên tiêu chuẩn năng lực của cấp độ {seniority_level.upper()} và xuất dưới dạng JSON Object duy nhất có các trường:\n"
            f"- overall_score: float từ 0 đến 100\n"
            f"- strengths: danh sách chuỗi các điểm mạnh\n"
            f"- weaknesses: danh sách chuỗi các điểm yếu\n"
            f"- recommendations: danh sách chuỗi các lời khuyên cải thiện\n"
            f"- summary_comment: chuỗi nhận xét tổng kết theo đúng phong thái Persona\n\n"
            f"Ví dụ JSON:\n"
            f"{{\n"
            f'  "overall_score": 82.5,\n'
            f'  "strengths": ["Nắm chắc lý thuyết cốt lõi", "Diễn đạt rõ ràng"],\n'
            f'  "weaknesses": ["Thiếu kinh nghiệm xử lý corner cases"],\n'
            f'  "recommendations": ["Tìm hiểu thêm về Distributed Locking", "Thực hành tối ưu SQL"],\n'
            f'  "summary_comment": "Nhận xét tổng kết..."\n'
            f"}}\n"
        )
        raw = self.generate(prompt, temperature=0.2, max_tokens=768, format_json=True)
        try:
            start_idx = raw.find("{")
            end_idx = raw.rfind("}") + 1
            if start_idx != -1 and end_idx > start_idx:
                parsed = json.loads(raw[start_idx:end_idx])
                return {
                    "overall_score": float(parsed.get("overall_score", 75.0)),
                    "strengths": list(parsed.get("strengths", [])),
                    "weaknesses": list(parsed.get("weaknesses", [])),
                    "recommendations": list(parsed.get("recommendations", [])),
                    "summary_comment": str(parsed.get("summary_comment", "Buổi phỏng vấn hoàn thành ở mức tạm ổn."))
                }
        except Exception as e:
            print(f"[Interview Finalize Parsing Error] {e}")

        return {
            "overall_score": 70.0,
            "strengths": ["Ứng viên thể hiện thái độ tốt trong suốt buổi phỏng vấn."],
            "weaknesses": ["Cần bổ sung kiến thức thực chiến và cấu trúc câu trả lời mạch lạc hơn."],
            "recommendations": ["Ôn tập lại kiến thức chuyên môn cốt lõi."],
            "summary_comment": "Buổi phỏng vấn hoàn thành. Hãy rèn luyện thêm để đạt kết quả cao hơn."
        }

ollama_client = OllamaClient()


