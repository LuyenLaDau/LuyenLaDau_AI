from typing import List, Dict, Any, Optional

def compute_bipartite_skill_coverage(
    jd_skills: List[str],
    cv_skills: List[str],
    embedding_engine: Optional[Any] = None
) -> Dict[str, Any]:
    import torch
    import numpy as np
    from sentence_transformers import util
    """
    Computes bipartite max cosine similarity coverage between JD skills and CV skills.
    Returns:
        - hard_skill_score (0-100)
        - matches: List[Dict] with jd_skill, best_cv_skill, similarity
    """
    if embedding_engine is None:
        from app.common.ml.embeddings import embedding_engine

    if not jd_skills:
        return {"hard_skill_score": 100.0, "matches": []}
    if not cv_skills:
        return {
            "hard_skill_score": 0.0,
            "matches": [{"jd_skill": s, "best_cv_skill": None, "similarity": 0.0} for s in jd_skills]
        }

    clean_jd = [s.strip() for s in jd_skills if s and s.strip()]
    clean_cv = [s.strip() for s in cv_skills if s and s.strip()]

    if not clean_jd:
        return {"hard_skill_score": 100.0, "matches": []}
    if not clean_cv:
        return {
            "hard_skill_score": 0.0,
            "matches": [{"jd_skill": s, "best_cv_skill": None, "similarity": 0.0} for s in clean_jd]
        }

    jd_embs = embedding_engine.encode(clean_jd)
    cv_embs = embedding_engine.encode(clean_cv)
    sim_matrix = util.cos_sim(jd_embs, cv_embs)

    matches = []
    scores = []
    for i, jd_skill in enumerate(clean_jd):
        best_idx = torch.argmax(sim_matrix[i]).item()
        best_sim = float(sim_matrix[i][best_idx].item())
        best_sim_clamped = max(0.0, min(1.0, best_sim))
        scores.append(best_sim_clamped)
        matches.append({
            "jd_skill": jd_skill,
            "best_cv_skill": clean_cv[best_idx],
            "similarity": round(best_sim_clamped, 4)
        })

    avg_score = float(np.mean(scores)) if scores else 0.0
    hard_skill_score = round(avg_score * 100.0, 1)

    return {
        "hard_skill_score": hard_skill_score,
        "matches": matches
    }
