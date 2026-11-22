from typing import List, Dict, Any
import threading
from app.common.config import Config

class EmbeddingEngine:
    """
    Unified Embedding Service using paraphrase-multilingual-MiniLM-L12-v2 for:
    - Multilingual text vector encoding (Vietnamese & English, 384 dimensions)
    - Semantic similarity computation
    - Scenario A (Concept Coverage) & Scenario B (Answer Relevance) evaluation
    - Agentic RAG dense retrieval
    """
    def __init__(self, model_name: str = Config.EMBEDDING_MODEL_NAME):
        self.model_name = model_name
        self._model = None
        self._load_lock = threading.Lock()

    @property
    def model(self):
        from sentence_transformers import SentenceTransformer
        if self._model is None:
            with self._load_lock:
                if self._model is None:
                    print(f"Loading Embedding Model: {self.model_name}...")
                    model = SentenceTransformer(self.model_name, revision=Config.EMBEDDING_MODEL_REVISION)
                    model.max_seq_length = 384
                    self._model = model
        return self._model

    def encode(self, sentences: List[str], convert_to_tensor: bool = True):
        return self.model.encode(sentences, convert_to_tensor=convert_to_tensor)

    def compute_cosine_similarity(self, text1: str, text2: str) -> float:
        from sentence_transformers import util
        emb1 = self.encode([text1])
        emb2 = self.encode([text2])
        sim = util.cos_sim(emb1, emb2)[0][0].item()
        return max(0.0, min(1.0, float(sim)))

    def evaluate_scenario_a(self, candidate_answer: str, reference_answer: str) -> Dict[str, Any]:
        from sentence_transformers import util
        import torch
        """Scenario A: F1 / Recall / Precision semantic evaluation."""
        from app.common.rating import resolve_rating_floor_based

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

        rating = resolve_rating_floor_based(f1_score, Config.SCENARIO_A_RATING)

        return {
            "recall_coverage": round(recall, 4),
            "precision_focus": round(precision, 4),
            "f1_score": round(f1_score, 4),
            "rating": rating
        }

    def evaluate_answer_relevance(self, original_question: str, hypothetical_questions: List[str]) -> Dict[str, Any]:
        from sentence_transformers import util
        """Scenario B: Cosine Similarity between original question and hypothetical questions."""
        import numpy as np
        from app.common.rating import resolve_rating_floor_based

        if not hypothetical_questions:
            return {
                "answer_relevance_score": 0.0,
                "similarities": [],
                "rating": resolve_rating_floor_based(0.0, Config.SCENARIO_B_RATING)
            }

        orig_emb = self.encode([original_question])
        hypo_embs = self.encode(hypothetical_questions)

        sims = util.cos_sim(orig_emb, hypo_embs)[0].cpu().tolist()
        ar_score = max(0.0, min(1.0, float(np.mean(sims))))

        rating = resolve_rating_floor_based(ar_score, Config.SCENARIO_B_RATING)

        return {
            "answer_relevance_score": round(ar_score, 4),
            "similarities": [round(s, 4) for s in sims],
            "rating": rating
        }

    def compute_bipartite_skill_coverage(self, jd_skills: List[str], cv_skills: List[str]) -> Dict[str, Any]:
        """
        Bipartite max cosine similarity coverage between JD skills and CV skills.
        Delegated to cv domain matcher for clean architecture.
        """
        from app.domains.cv.matcher import compute_bipartite_skill_coverage
        return compute_bipartite_skill_coverage(jd_skills, cv_skills, embedding_engine=self)


embedding_engine = EmbeddingEngine()
