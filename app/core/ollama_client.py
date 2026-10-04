"""
Backward-compatibility proxy for app.common.llm and interview generation methods.
"""
from typing import List, Optional, Dict, Any
from app.common.llm.client import OllamaClient as BaseOllamaClient, ollama_client as base_ollama_client
from app.common.llm.json_parser import extract_json_payload
from app.domains.interview.service import interview_service
from app.common.constants import (
    TEMP_DETERMINISTIC,
    TEMP_JUDGE,
    TEMP_FINALIZE,
    TEMP_START,
    TEMP_CHAT,
    REPEAT_PENALTY_DEFAULT,
    REPEAT_PENALTY_CHAT
)

class OllamaClient(BaseOllamaClient):
    """
    Backward-compatible client combining HTTP LLM execution and interview dialogue generation.
    """
    def generate_hypothetical_questions(self, candidate_answer: str) -> List[str]:
        return interview_service.generate_hypothetical_questions(candidate_answer, llm_client=self)

    def evaluate_candidate_llm_judge(
        self,
        question: str,
        candidate_answer: str,
        reference_answer: Optional[str] = None,
        persona_prompt: Optional[str] = None
    ) -> Dict[str, Any]:
        return interview_service.evaluate_candidate_llm_judge(
            question=question,
            candidate_answer=candidate_answer,
            reference_answer=reference_answer,
            persona_prompt=persona_prompt,
            llm_client=self
        )

    def generate_interview_start(
        self,
        persona_prompt: str,
        target_role: str,
        seniority_level: str = "junior",
        job_description: Optional[str] = None,
        cv_summary: Optional[str] = None
    ) -> Dict[str, str]:
        return interview_service.generate_interview_start(
            persona_prompt=persona_prompt,
            target_role=target_role,
            seniority_level=seniority_level,
            job_description=job_description,
            cv_summary=cv_summary,
            llm_client=self
        )

    def generate_interview_turn(
        self,
        persona_prompt: str,
        target_role: str,
        seniority_level: str = "junior",
        history_text: str = "",
        candidate_answer: str = "",
        job_description: Optional[str] = None,
        context_docs: Optional[List[str]] = None
    ) -> str:
        return interview_service.generate_interview_turn(
            persona_prompt=persona_prompt,
            target_role=target_role,
            seniority_level=seniority_level,
            history_text=history_text,
            candidate_answer=candidate_answer,
            job_description=job_description,
            context_docs=context_docs,
            llm_client=self
        )

    def generate_interview_finalize(
        self,
        persona_prompt: str,
        target_role: str,
        seniority_level: str = "junior",
        history_text: str = ""
    ) -> Dict[str, Any]:
        return interview_service.generate_interview_finalize(
            persona_prompt=persona_prompt,
            target_role=target_role,
            seniority_level=seniority_level,
            history_text=history_text,
            llm_client=self
        )


ollama_client = OllamaClient()

__all__ = [
    "OllamaClient",
    "ollama_client",
    "extract_json_payload",
    "TEMP_DETERMINISTIC",
    "TEMP_JUDGE",
    "TEMP_FINALIZE",
    "TEMP_START",
    "TEMP_CHAT",
    "REPEAT_PENALTY_DEFAULT",
    "REPEAT_PENALTY_CHAT"
]
