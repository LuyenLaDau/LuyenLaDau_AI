"""Data integrity, geometry, and external-evaluator contract tests."""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from benchmarks.face.run_fddb import (load_dataset, operating_metrics, parse_roc,
    prediction_text, safe_name, detect, write_inputs, evaluate)
from app.domains.proctor.engine import FaceProctorEngine
from app.domains.proctor.schemas import ProctorConfigModel


def make_dataset(root):
    (root/'FDDB-folds').mkdir()
    for fold in range(1, 11):
        name = f'2002/test/{fold}'
        prefix = root/'FDDB-folds'/f'FDDB-fold-{fold:02d}'
        prefix.with_suffix('.txt').write_text(name+'\n')
        Path(str(prefix)+'-ellipseList.txt').write_text(name+'\n1\n10 8 0 15 15 1\n')
        image = root/'originalPics'/(name+'.jpg')
        image.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(image), np.zeros((32, 32, 3), np.uint8))


def test_dataset_rejects_incomplete_benchmark_and_preserves_folds(tmp_path):
    make_dataset(tmp_path)
    with pytest.raises(ValueError, match='2845'):
        load_dataset(tmp_path)
    records, hashes = load_dataset(tmp_path, allow_subset=True)
    assert len(records) == 10 and len(hashes) == 20
    assert [r['fold'] for r in records] == list(range(1, 11))


def test_dataset_rejects_duplicate_names(tmp_path):
    make_dataset(tmp_path)
    prefix = tmp_path/'FDDB-folds/FDDB-fold-02'
    prefix.with_suffix('.txt').write_text('2002/test/1\n')
    Path(str(prefix)+'-ellipseList.txt').write_text('2002/test/1\n1\n10 8 0 15 15 1\n')
    with pytest.raises(ValueError, match='Duplicate'):
        load_dataset(tmp_path, allow_subset=True)


def test_dataset_rejects_missing_image(tmp_path):
    make_dataset(tmp_path)
    (tmp_path/'originalPics/2002/test/3.jpg').unlink()
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path, allow_subset=True)


@pytest.mark.parametrize('name', ['../outside', '/absolute', 'C:/other', 'a\\b'])
def test_image_names_stay_in_dataset(name):
    with pytest.raises(ValueError):
        safe_name(name)


def test_predictions_include_zero_detections_and_keep_score_precision(tmp_path):
    assert prediction_text('image', []) == 'image\n0\n'
    text = prediction_text('image', [[1, 2, 3, 4, 0.650123456789]])
    assert float(text.splitlines()[2].split()[-1]) == 0.650123456789
    records = [{'name':'image', 'ellipses':[[10,8,0,15,15,1]]}]
    write_inputs(records, {'image':[]}, tmp_path/'input')
    assert (tmp_path/'input/detections.txt').read_text() == 'image\n0\n'
    for filename in ('list.txt', 'annotations.txt', 'detections.txt'):
        assert b'\r' not in (tmp_path/'input'/filename).read_bytes()


def test_evaluator_recovers_crlf_inputs_without_changing_originals(tmp_path, monkeypatch):
    from types import SimpleNamespace
    directory = tmp_path/'all'
    directory.mkdir()
    originals = {'list.txt':b'image\r\n', 'annotations.txt':b'image\r\n1\r\n10 8 0 15 15 1\r\n',
                 'detections.txt':b'image\r\n0\r\n'}
    for filename, data in originals.items():
        (directory/filename).write_bytes(data)
    def fake_run(command, **kwargs):
        for flag in ('-a', '-d', '-l'):
            path = Path(command[command.index(flag)+1])
            assert path.parent.name == 'lf-inputs'
            assert b'\r' not in path.read_bytes()
        prefix = command[command.index('-r')+1]
        Path(prefix+'DiscROC.txt').write_text('0 0 1e20\n')
        Path(prefix+'ContROC.txt').write_text('0 0\n')
    monkeypatch.setattr('benchmarks.face.run_fddb.subprocess.run', fake_run)
    args = SimpleNamespace(evaluator=tmp_path/'evaluate.exe', evaluator_image=None, dataset=tmp_path)
    assert evaluate(args, directory, 'A')['discrete'][0]['recall'] == 0
    for filename, data in originals.items():
        assert (directory/filename).read_bytes() == data


def test_official_roc_recall_fp_threshold_column_order(tmp_path):
    path = tmp_path/'roc.txt'
    path.write_text('0.9 10 0.65\n0.8 5 0.8\n')
    rows = parse_roc(path)
    metrics = operating_metrics(rows, 100, 100)
    assert metrics == {'tp':90, 'fp':10, 'fn':10, 'precision':.9, 'recall':.9, 'f1':.9}
    with pytest.raises(ValueError, match='count mismatch'):
        operating_metrics(rows, 100, 99)
    path.write_text('0.7 10\n')
    assert parse_roc(path, continuous=True)[0]['recall'] == .7


def test_zero_predictions_and_invalid_roc(tmp_path):
    rows = [{'recall':0, 'false_positives':0, 'threshold':1e20}]
    assert operating_metrics(rows, 5, 0)['fn'] == 5
    assert operating_metrics(rows, 5, 0)['f1'] == 0
    path = tmp_path/'bad.txt'
    for value in ('', 'nan 0 0.65', '1.4 -1 .65'):
        path.write_text(value)
        with pytest.raises(ValueError):
            parse_roc(path)


def test_detection_uses_application_resize_mapping_and_does_not_round_score():
    class Detector:
        def setInputSize(self, value):
            self.size = value
        def detect(self, image):
            assert image.shape[:2] == (360, 640)
            return 1, np.array([[100,50,80,100] + [0]*10 + [.6501234]], dtype=np.float32)
    engine = object.__new__(FaceProctorEngine)
    engine.config = ProctorConfigModel()
    engine.detector = Detector()
    faces, timing = detect(engine, np.zeros((720,1280,3), np.uint8))
    assert faces[0][:4] == [200,100,160,200]
    assert faces[0][4] != round(faces[0][4], 3)
    assert engine.detector.size == (640,360)
    assert timing['pipeline_ms'] >= timing['detect_ms'] >= 0


def test_actual_model_smoke():
    model = Path(__file__).parents[1]/'models/face_detection_yunet_2023mar.onnx'
    if not model.exists():
        pytest.skip('Local model not present')
    engine = FaceProctorEngine(model_path=str(model))
    faces, _ = detect(engine, np.zeros((320,320,3), np.uint8))
    assert faces == []
