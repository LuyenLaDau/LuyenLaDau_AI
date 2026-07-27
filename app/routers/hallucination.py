from fastapi import APIRouter, HTTPException
from app.schemas import HallucinationRequest, HallucinationResponse
from app.core.nli import nli_engine

router = APIRouter(prefix="/api/v1/hallucination", tags=["Hallucination Control (NLI)"])

@router.post("/check", response_model=HallucinationResponse)
def check_hallucination(req: HallucinationRequest):
    """
    Kiểm soát đầu ra (Output Evaluation): Dùng Natural Language Inference (NLI) DeBERTa
    để phát hiện thông tin ảo tưởng/bịa đặt (Hallucination) so với tài liệu tham khảo.
    """
    try:
        res = nli_engine.evaluate_hallucination(req.premise_context, req.ai_hypothesis)
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Lỗi kiểm tra ảo tưởng NLI: {str(e)}")
