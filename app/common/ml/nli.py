from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
from typing import Dict, Any
from app.common.config import Config
from app.common.rating import resolve_rating_floor_based

class NLIEngine:
    """
    Natural Language Inference (NLI) Engine using DeBERTa Cross-Encoder.
    Calculates Entailment, Neutral, Contradiction probabilities for hallucination detection.
    """
    def __init__(self, model_name: str = Config.NLI_MODEL_NAME_EN):
        self.model_name = model_name
        self._tokenizer = None
        self._model = None

    @property
    def tokenizer(self):
        if self._tokenizer is None:
            self._load_models()
        return self._tokenizer

    @property
    def model(self):
        if self._model is None:
            self._load_models()
        return self._model

    def _load_models(self):
        print("Loading NLI model...")
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, revision=Config.NLI_MODEL_REVISION)
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name, revision=Config.NLI_MODEL_REVISION, use_safetensors=True,
        )
        self._model.eval()

    def evaluate_hallucination(self, premise: str, hypothesis: str) -> Dict[str, Any]:
        inputs = self.tokenizer(premise, hypothesis, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.softmax(outputs.logits, dim=-1)[0].tolist()

        id2label = self.model.config.id2label
        label_probs = {id2label[i].lower(): round(probs[i], 4) for i in range(len(probs))}

        entailment = label_probs.get("entailment", label_probs.get("label_0", 0.0))
        neutral = label_probs.get("neutral", label_probs.get("label_1", 0.0))
        contradiction = label_probs.get("contradiction", label_probs.get("label_2", 0.0))

        hallucination_score = max(0.0, min(1.0, contradiction + 0.5 * neutral))

        risk_level = resolve_rating_floor_based(hallucination_score, list(reversed(Config.HALLUCINATION_LEVEL)))

        return {
            "entailment": entailment,
            "neutral": neutral,
            "contradiction": contradiction,
            "hallucination_score": round(hallucination_score, 4),
            "risk_level": risk_level
        }


nli_engine = NLIEngine()
