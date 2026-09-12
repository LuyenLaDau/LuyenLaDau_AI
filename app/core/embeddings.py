from sentence_transformers import SentenceTransformer, util
import torch
import numpy as np
from typing import List, Dict, Any
from app.core.config import Config
from app.core.rating import resolve_rating_floor_based

class EmbeddingEngine:
    """
    Embedding service using all-MiniLM-L6-v2 for:
    - F1-Score / Recall / Precision BERT (Scenario A)
    - Answer Relevance Cosine Similarity (Scenario B)
    - Vector retrieval matching for RAG
    """
    def __init__(self, model_name: str = Config.EMBEDDING_MODEL_NAME):
        print(f"Loading Embedding Model: {model_name}...")
        self.model = SentenceTransformer(model_name)

    def encode(self, sentences: List[str]):
        return self.model.encode(sentences, convert_to_tensor=True)

    def compute_cosine_similarity(self, text1: str, text2: str) -> float:
        emb1 = self.encode([text1])
        emb2 = self.encode([text2])
        sim = util.cos_sim(emb1, emb2)[0][0].item()
        return max(0.0, min(1.0, float(sim)))

    def evaluate_scenario_a(self, candidate_answer: str, reference_answer: str) -> Dict[str, Any]:
        cand_sentences = [s.strip() for s in candidate_answer.split('.') if len(s.strip()) > 3] or [candidate_answer]
        ref_sentences = [s.strip() for s in reference_answer.split('.') if len(s.strip()) > 3] or [reference_answer]

        cand_emb = self.encode(cand_sentences)
        ref_emb = self.encode(ref_sentences)

        sim_matrix = util.cos_sim(ref_emb, cand_emb)

        # Recall BERT: How well candidate covers reference points
        recall_per_ref = torch.max(sim_matrix, dim=1).values
        recall = max(0.0, min(1.0, float(torch.mean(recall_per_ref).item())))

        # Precision BERT: How focused candidate answer is
        precision_per_cand = torch.max(sim_matrix, dim=0).values
        precision = max(0.0, min(1.0, float(torch.mean(precision_per_cand).item())))

        # F1 Score
        if precision + recall > 0:
            f1_score = 2 * (precision * recall) / (precision + recall)
        else:
            f1_score = 0.0

        # Convert f1_score (0-1) to rating using floor-based table
        rating = resolve_rating_floor_based(f1_score, Config.SCENARIO_A_RATING)

        return {
            "recall_coverage": round(recall, 4),
            "precision_focus": round(precision, 4),
            "f1_score": round(f1_score, 4),
            "rating": rating
        }

    def evaluate_answer_relevance(self, original_question: str, hypothetical_questions: List[str]) -> Dict[str, Any]:
        orig_emb = self.encode([original_question])
        hypo_embs = self.encode(hypothetical_questions)

        sims = util.cos_sim(orig_emb, hypo_embs)[0].cpu().tolist()
        ar_score = max(0.0, min(1.0, float(np.mean(sims))))

        # Convert ar_score (0-1) to rating using floor-based table
        rating = resolve_rating_floor_based(ar_score, Config.SCENARIO_B_RATING)

        return {
            "answer_relevance_score": round(ar_score, 4),
            "similarities": [round(s, 4) for s in sims],
            "rating": rating
        }

embedding_engine = EmbeddingEngine()
