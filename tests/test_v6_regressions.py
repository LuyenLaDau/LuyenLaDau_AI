import pytest
from app.common.scoring import checked_score

@pytest.mark.parametrize('maximum',[0,-1,float('inf'),float('nan')])
def test_invalid_score_denominator_is_rejected(maximum):
    with pytest.raises(ValueError): checked_score(0,maximum)

def test_default_stt_pins_whisper_as_requested():
    from app.common.config import Settings
    assert Settings.model_fields['STT_MODEL'].default=='openai/whisper-small'
    assert len(Settings.model_fields['STT_MODEL_REVISION'].default)==40

def test_legacy_cv_import_delegates_to_real_grader():
    from app.core.cv_grader import cv_grader as legacy
    from app.domains.cv.grader import cv_grader
    assert legacy is cv_grader

def test_legacy_cv_route_propagates_failure_instead_of_demo_score(client,monkeypatch):
    from app.domains.cv.router import cv_grader
    def fail(**kwargs): raise RuntimeError('inference failed')
    monkeypatch.setattr(cv_grader,'rate_cv',fail)
    response=client.post('/cv/rate',files={'file':('cv.pdf',b'%PDF-invalid','application/pdf')})
    assert response.status_code==503
    assert 'total_score' not in response.text
