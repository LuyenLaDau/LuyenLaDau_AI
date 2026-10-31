from app.common.scoring import checked_score
import re
from typing import Dict, Any, List
from app.common.config import Config
from app.common.constants import (
    TOXIC_KEYWORDS,
    PENALTY_TOXIC,
    PENALTY_SHORT_ANSWER,
    MIN_ANSWER_WORDS,
    MIN_REFERENCE_ANSWER_LENGTH,
    NLI_CONTRADICTION_LOW_THRESHOLD,
    NLI_CONTRADICTION_HIGH_THRESHOLD
)
from app.common.rating import resolve_rating
from app.common.ml.embeddings import embedding_engine
from app.common.ml.nli import nli_engine
from app.domains.interview.service import interview_service
from app.domains.interview.context import resolve_request_context
from app.domains.interview.schemas import ComprehensiveEvalRequest

class CompositeEvaluator:
    """
    Unified Candidate Evaluation Engine combining:
    - 60% Cloud LLM Judge (API-based evaluation)
    - 25% MiniLM Concept Coverage F1-Score
    - 15% MiniLM Answer Relevance Cosine Similarity
    - DeBERTa NLI Hallucination Gating Multiplier (1.0, 0.85, 0.50)
    - Rule-based Penalties
    """
    def evaluate(self, req: ComprehensiveEvalRequest) -> Dict[str, Any]:
        candidate_text = req.candidate_answer.strip()
        words = candidate_text.split()
        word_count = len(words)

        # 1. Rule-based Pre-checks & Penalties
        penalty_deductions = 0.0
        penalty_reasons: List[str] = []

        toxic_patterns = [re.compile(rf'\b{re.escape(kw)}\b', re.IGNORECASE) for kw in TOXIC_KEYWORDS]
        is_toxic = any(pattern.search(candidate_text) for pattern in toxic_patterns)
        if is_toxic:
            penalty_deductions += PENALTY_TOXIC
            penalty_reasons.append("Phát hiện ngôn từ thô tục / từ chối phỏng vấn nghiêm trọng.")

        if word_count < MIN_ANSWER_WORDS:
            penalty_deductions += PENALTY_SHORT_ANSWER
            penalty_reasons.append("Câu trả lời quá ngắn (< 15 từ), thiếu độ sâu lập luận.")

        # 2. LLM Judge Evaluation
        context = resolve_request_context(
            persona=req.persona,
            target_role=getattr(req, 'target_role', None),
            seniority_level=getattr(req, 'seniority_level', None)
        )
        persona_prompt = context.persona_prompt
        llm_res = interview_service.evaluate_candidate_llm_judge(
            question=req.original_question,
            candidate_answer=candidate_text,
            reference_answer=req.reference_answer,
            persona_prompt=persona_prompt
        )

        llm_score = checked_score(llm_res["reasoning_score"])
        strengths = llm_res.get("strengths", [])
        improvements = llm_res.get("improvements", [])
        persona_comment = llm_res.get("persona_comment", "")

        if is_toxic:
            llm_score = 0.0
            strengths = []
            improvements = ["Cần giữ thái độ lịch sự và chuyên nghiệp khi tham gia phỏng vấn."]
            persona_comment = "Ứng viên có thái độ không nghiêm túc, sử dụng ngôn từ không phù hợp trong môi trường phỏng vấn."

        # 3. MiniLM Concept Coverage (F1)
        if req.reference_answer and len(req.reference_answer.strip()) > MIN_REFERENCE_ANSWER_LENGTH:
            a_res = embedding_engine.evaluate_scenario_a(candidate_text, req.reference_answer)
            concept_coverage_f1 = a_res["f1_score"] * 100.0
        else:
            concept_coverage_f1 = llm_score

        # 4. MiniLM Answer Relevance
        hypo_questions = interview_service.generate_hypothetical_questions(candidate_text)
        b_res = embedding_engine.evaluate_answer_relevance(req.original_question, hypo_questions)
        answer_relevance_score = b_res["answer_relevance_score"] * 100.0

        # 5. DeBERTa NLI Hallucination Check (Adaptive Premise & Guardrail)
        # Nếu ứng viên chọn hướng tiếp cận khác (concept_f1 thấp) nhưng trả lời bám sát câu hỏi (relevance >= 65%),
        # hoặc LLM Judge chấm tốt (>= 75.0), dùng original_question làm premise để tránh phạt oan giải pháp thay thế.
        is_alternative_approach = (
            req.reference_answer
            and answer_relevance_score >= 65.0
            and llm_score >= 70.0
            and concept_coverage_f1 < 60.0
        )

        if is_alternative_approach or not req.reference_answer:
            premise = req.original_question
        else:
            premise = req.reference_answer

        nli_res = nli_engine.evaluate_hallucination(premise, candidate_text)
        contradiction_prob = float(nli_res.get("contradiction", 0.0))
        nli_trustability = max(0.0, min(100.0, round((1.0 - contradiction_prob) * 100.0, 2)))

        if contradiction_prob <= NLI_CONTRADICTION_LOW_THRESHOLD:
            nli_multiplier = 1.0
        elif NLI_CONTRADICTION_LOW_THRESHOLD < contradiction_prob <= NLI_CONTRADICTION_HIGH_THRESHOLD:
            nli_multiplier = 0.85
        else:
            # Chỉ phạt nặng 0.50 nếu LLM Judge cũng đánh giá thấp (< 60 điểm) để tránh trừ oan giải pháp thay thế
            if llm_score < 60.0:
                nli_multiplier = 0.50
                penalty_reasons.append("Phát hiện mâu thuẫn/ảo tưởng kỹ thuật nghiêm trọng từ NLI model.")
            else:
                nli_multiplier = 0.85
                penalty_reasons.append("Có sự khác biệt đáng kể so với tài liệu tham khảo nhưng giải pháp có cơ sở lập luận.")

        # 6. Composite Score Calculation
        base_score = (
            (Config.WEIGHT_LLM_JUDGE * llm_score) +
            (Config.WEIGHT_CONCEPT_COVERAGE * concept_coverage_f1) +
            (Config.WEIGHT_ANSWER_RELEVANCE * answer_relevance_score)
        )

        final_score = max(0.0, min(100.0, round((base_score * nli_multiplier) - penalty_deductions, 2)))

        overall_rating = resolve_rating(final_score, Config.COMPREHENSIVE_RATING)

        return {
            "status": "success",
            "data": {
                "overall_score": final_score,
                "overall_rating": overall_rating,
                "model_version": Config.MODEL_VERSION,
                "sub_scores": {
                    "llm_reasoning_score": round(llm_score, 2),
                    "concept_coverage_f1": round(concept_coverage_f1, 2),
                    "answer_relevance_score": round(answer_relevance_score, 2),
                    "nli_trustability_score": nli_trustability
                },
                "gating_factors": {
                    "nli_contradiction_probability": round(contradiction_prob, 4),
                    "nli_multiplier_applied": nli_multiplier,
                    "rule_penalties_deducted": penalty_deductions,
                    "penalty_reasons": penalty_reasons
                },
                "qualitative_feedback": {
                    "persona_used": context.persona_val,
                    "strengths": strengths,
                    "improvements": improvements,
                    "persona_comment": persona_comment
                }
            }
        }


composite_evaluator = CompositeEvaluator()
