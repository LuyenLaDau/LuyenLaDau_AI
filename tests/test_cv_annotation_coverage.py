import json
import re

from app.domains.cv import grader as grader_module


def test_detailed_annotations_cover_all_bullets_without_a_four_comment_limit(monkeypatch):
    bullets = {f"exp-0-b-{index}": f"Built feature {index} with measurable impact" for index in range(23)}
    batches = []

    def fake_generate(prompt, **kwargs):
        ids = re.findall(r"\[(exp-0-b-\d+)\]", prompt)
        batches.append(ids)
        assert kwargs["max_tokens"] == 3072
        return json.dumps({"annotations": [
            {
                "target_bullet_id": bullet_id,
                "target_phrase": f"feature {bullet_id.rsplit('-', 1)[1]}",
                "annotation_type": "underline",
                "sentiment": "good",
                "comment": "Specific achievement worth highlighting",
            }
            for bullet_id in ids
        ] + [{
            "target_bullet_id": ids[0],
            "target_phrase": "phrase absent from the CV",
            "comment": "This must not be shown",
        }]})

    monkeypatch.setattr(grader_module.api_llm_client, "generate", fake_generate)
    result = grader_module.CvGrader()._generate_detailed_annotations(bullets, "Engineer", "Build services")

    assert [len(batch) for batch in batches] == [10, 10, 3]
    assert len(result) == len(bullets)
    assert {annotation.target_bullet_id for annotation in result} == set(bullets)
