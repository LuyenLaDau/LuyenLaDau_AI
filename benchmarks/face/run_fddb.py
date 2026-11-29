"""YuNet/FDDB runner. Uses the application's preprocessing and an external FDDB evaluator.

No approximate ellipse-to-box scoring is substituted when the evaluator is unavailable.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import statistics
import subprocess
import sys
import time

import cv2
import numpy as np

from app.domains.proctor.engine import FaceProctorEngine
from app.domains.proctor.schemas import ProctorConfigModel


def sha256(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def prediction_manifest(output):
    paths = []
    for label in ('A', 'B'):
        root = output/'predictions'/label
        paths.extend(root.glob('*.json'))
        for name in ('list.txt', 'annotations.txt', 'detections.txt'):
            paths.extend(root.glob(f'*/{name}'))
    return {p.relative_to(output).as_posix():sha256(p) for p in sorted(paths)}


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def safe_name(value):
    path = PurePosixPath(value)
    if path.is_absolute() or '..' in path.parts or '\\' in value or ':' in value:
        raise ValueError(f'Unsafe dataset image name: {value}')
    return value


def load_dataset(root, allow_subset=False):
    records, seen, source_hashes = [], set(), {}
    for fold in range(1, 11):
        prefix = root / 'FDDB-folds' / f'FDDB-fold-{fold:02d}'
        listing = prefix.with_suffix('.txt')
        labels = Path(str(prefix) + '-ellipseList.txt')
        names = [safe_name(x.strip()) for x in listing.read_text().splitlines() if x.strip()]
        lines = iter(labels.read_text().splitlines())
        annotated = []
        for line in lines:
            if not line.strip():
                raise ValueError(f'Unexpected blank annotation line: {labels}')
            name = safe_name(line.strip())
            count = int(next(lines))
            if count < 0:
                raise ValueError('Negative annotation count')
            ellipses = []
            for _ in range(count):
                ellipse = list(map(float, next(lines).split()))
                if len(ellipse) != 6 or not all(math.isfinite(x) for x in ellipse) or min(ellipse[:2]) <= 0:
                    raise ValueError(f'Invalid ellipse: {name}')
                ellipses.append(ellipse)
            if name in seen:
                raise ValueError(f'Duplicate image across folds: {name}')
            seen.add(name)
            annotated.append(name)
            image = root / 'originalPics' / (name + '.jpg')
            if not image.is_file():
                raise FileNotFoundError(image)
            records.append({'name': name, 'fold': fold, 'ellipses': ellipses, 'image': image})
        if annotated != names:
            raise ValueError(f'Image ordering/count differs from annotations: fold {fold}')
        source_hashes[listing.name] = sha256(listing)
        source_hashes[labels.name] = sha256(labels)
    faces = sum(len(r['ellipses']) for r in records)
    if not allow_subset and (len(records), faces) != (2845, 5171):
        raise ValueError(f'Expected 2845 images/5171 labels, got {len(records)}/{faces}')
    return records, source_hashes


def read_image(record):
    image = cv2.imread(str(record['image']), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Unreadable image (never skipped): {record["image"]}')
    return image


def detect(engine, image):
    start = time.perf_counter_ns()
    scaled, scale, (width, height) = engine.preprocess_and_downscale(image)
    engine.detector.setInputSize((width, height))
    before_detect = time.perf_counter_ns()
    _, faces = engine.detector.detect(scaled)
    after_detect = time.perf_counter_ns()
    predictions = []
    if faces is not None:
        for row in faces:
            predictions.append([*[int(round(float(x / scale))) for x in row[:4]], float(row[14])])
    predictions.sort(key=lambda face: face[2] * face[3], reverse=True)
    end = time.perf_counter_ns()
    return predictions, {'detect_ms': (after_detect-before_detect)/1e6, 'pipeline_ms': (end-start)/1e6}


def prediction_text(name, predictions):
    rows = [name, str(len(predictions))]
    rows.extend(' '.join(str(x) for x in face[:4]) + f' {face[4]:.17g}' for face in predictions)
    return '\n'.join(rows) + '\n'


def annotation_text(record):
    return '\n'.join([record['name'], str(len(record['ellipses'])),
                      *(' '.join(map(str, e)) for e in record['ellipses'])]) + '\n'


def write_inputs(records, predictions, directory):
    directory.mkdir(parents=True, exist_ok=True)
    (directory/'list.txt').write_text(''.join(r['name']+'\n' for r in records), encoding='utf-8', newline='\n')
    (directory/'annotations.txt').write_text(''.join(annotation_text(r) for r in records), encoding='utf-8', newline='\n')
    (directory/'detections.txt').write_text(''.join(prediction_text(r['name'], predictions[r['name']]) for r in records), encoding='utf-8', newline='\n')


def infer_pass(engine, records, output, label, examples=0):
    directory = output / 'predictions' / label
    directory.mkdir(parents=True, exist_ok=True)
    predictions, timings = {}, []
    sample_dir = output / 'examples'
    sample_dir.mkdir(exist_ok=True)
    for index, record in enumerate(records):
        start = time.perf_counter_ns()
        image = read_image(record)
        faces, timing = detect(engine, image)
        predictions[record['name']] = faces
        # Includes image reading, detector pipeline and JSON serialization/file write.
        cache = directory / f'{index:04d}.json'
        write_json(cache, {'image': record['name'], 'fold': record['fold'], 'faces': faces})
        timing['io_pipeline_write_ms'] = (time.perf_counter_ns()-start)/1e6
        timings.append({'image': record['name'], 'fold': record['fold'], 'labels': len(record['ellipses']),
                        'detections': len(faces), **timing})
        if index < examples:
            canvas = image.copy()
            for a, b, angle, cx, cy, _ in record['ellipses']:
                cv2.ellipse(canvas, (round(cx), round(cy)), (round(a), round(b)),
                            math.degrees(angle), 0, 360, (0, 0, 255), 1)
            for x, y, w, h, score in faces:
                cv2.rectangle(canvas, (x, y), (x+w, y+h), (0, 255, 0), 1)
                cv2.putText(canvas, f'{score:.3f}', (x, max(12, y)), cv2.FONT_HERSHEY_SIMPLEX, .35, (0, 255, 0), 1)
            if not cv2.imwrite(str(sample_dir/f'{label}-{index:04d}.jpg'), canvas):
                raise OSError('Could not write visualization')
        if (index+1) % 100 == 0:
            print(f'{label}: {index+1}/{len(records)} images', flush=True)
    with (output / f'per_image_{label}.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(timings[0]))
        writer.writeheader()
        writer.writerows(timings)
    write_inputs(records, predictions, directory / 'all')
    for fold in sorted({r['fold'] for r in records}):
        write_inputs([r for r in records if r['fold'] == fold], predictions, directory/f'fold-{fold:02d}')
    return predictions, timings


def speed_summary(timings):
    result = {}
    for key in ('detect_ms', 'pipeline_ms', 'io_pipeline_write_ms'):
        values = [r[key] for r in timings]
        result[key] = {'mean_ms': statistics.mean(values), 'p95_ms': float(np.percentile(values, 95)),
                       'throughput_fps': 1000*len(values)/sum(values)}
    return result


def parse_roc(path, continuous=False):
    result = []
    for line in Path(path).read_text().splitlines():
        fields = list(map(float, line.split()))
        if len(fields) != (2 if continuous else 3) or not all(math.isfinite(x) for x in fields):
            raise ValueError(f'Invalid evaluator output: {path}')
        if not 0 <= fields[0] <= 1.000001 or fields[1] < 0:
            raise ValueError(f'Invalid ROC values: {fields}')
        result.append({'recall': fields[0], 'false_positives': fields[1],
                       **({} if continuous else {'threshold': fields[2]})})
    if not result:
        raise ValueError(f'Empty evaluator output: {path}')
    return result


def operating_metrics(rows, faces, detections):
    # The official evaluator writes thresholds in ascending order; the minimum
    # threshold includes every prediction supplied in the fixed-threshold file.
    row = min(rows, key=lambda r: r['threshold'])
    tp = round(row['recall'] * faces)
    fp = round(row['false_positives'])
    if tp+fp != detections:
        raise ValueError(f'Evaluator count mismatch: {tp}+{fp} != {detections}')
    fn = faces-tp
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': tp/(tp+fp) if tp+fp else 0.0,
            'recall': tp/faces if faces else 0.0, 'f1': 2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0}


def evaluate(args, directory, name):
    started = time.perf_counter()
    print(f'[evaluate] Starting {name}; log: {directory / "evaluation.log"}', flush=True)
    prefix = directory / 'result-'
    # The Linux C++ evaluator uses getline without stripping CR. Keep old run
    # inputs and their integrity manifest intact; normalize separate copies so
    # --evaluate-only can recover Windows CRLF runs without repeating inference.
    normalized = directory / 'lf-inputs'
    normalized.mkdir(exist_ok=True)
    for filename in ('list.txt', 'annotations.txt', 'detections.txt'):
        (normalized/filename).write_text((directory/filename).read_text(encoding='utf-8'),
                                         encoding='utf-8', newline='\n')
    if args.evaluator:
        command = [str(args.evaluator.resolve()), '-a', str((normalized/'annotations.txt').resolve()),
                   '-d', str((normalized/'detections.txt').resolve()), '-f', '0', '-i', str((args.dataset/'originalPics').resolve())+os.sep,
                   '-l', str((normalized/'list.txt').resolve()), '-r', str(prefix.resolve())]
    elif args.evaluator_image:
        command = ['docker', 'run', '--rm', '--network', 'none',
                   '-v', f'{directory.resolve().as_posix()}:/input',
                   '-v', f'{(args.dataset/"originalPics").resolve().as_posix()}:/images:ro',
                   args.evaluator_image, '-a', '/input/lf-inputs/annotations.txt', '-d', '/input/lf-inputs/detections.txt',
                   '-f', '0', '-i', '/images/', '-l', '/input/lf-inputs/list.txt', '-r', '/input/result-']
    else:
        raise ValueError('An official FDDB evaluator executable or container is required')
    # Preserve the exact command and log; no shell interpolation.
    write_json(directory/'evaluation-command.json', command)
    with (directory/'evaluation.log').open('w', encoding='utf-8') as log:
        try:
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f'FDDB evaluator failed for {name} (exit {exc.returncode}). '
                               f'See {directory / "evaluation.log"}; existing predictions are preserved. '
                               'Retry with --evaluate-only after fixing the evaluator.') from exc
    curves = {'discrete': parse_roc(str(prefix)+'DiscROC.txt'),
              'continuous': parse_roc(str(prefix)+'ContROC.txt', continuous=True)}
    print(f'[evaluate] Completed {name} in {time.perf_counter()-started:.1f}s', flush=True)
    return curves


def plot_rocs(curves, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for kind in ('discrete', 'continuous'):
        rows = sorted(curves[kind], key=lambda r: r['false_positives'])
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot([r['false_positives'] for r in rows], [r['recall'] for r in rows])
        ax.set(xlabel='False positives (count)', ylabel='Recall' if kind == 'discrete' else 'Continuous overlap score / ground truth count',
               title=f'YuNet / FDDB - {kind} ROC (confidence floor 0.05)', ylim=(0, 1))
        ax.grid(alpha=.25)
        fig.tight_layout()
        fig.savefig(output/f'roc_{kind}.png', dpi=160)
        plt.close(fig)


def write_report(output, config, timings, metrics=None):
    speed = speed_summary(timings)
    text = ['# Báo cáo thực nghiệm YuNet trên FDDB', '',
            f"Thời điểm UTC: {config['created_utc']}",
            f"Phạm vi: {config['images']} ảnh, {config['faces']} khuôn mặt có nhãn.",
            'Đây là đánh giá vị trí khuôn mặt; không đánh giá danh tính hay tính trung thực.', '',
            '## Cấu hình', '',
            'YuNet 2023mar; confidence=0,65; NMS=0,30; top_k=5.000; cạnh dài tối đa=640 pixel; giữ nguyên trọng số.',
            'Confidence là điểm tự tin của model, không phải phần trăm chính xác đã kiểm chứng.',
            f"SHA-256 model: `{config['model_sha256']}`", '', '## Kết quả', '']
    if metrics is None:
        text += ['**Chưa có kết quả độ chính xác: chưa chạy thành công evaluator FDDB.**',
                 'Các file prediction đã sẵn sàng để chấm; không thay nhãn ellipse bằng khung chữ nhật.']
    else:
        op = metrics['operating_point']
        text += [f"Tại confidence 0,65: TP={op['tp']}, FP={op['fp']}, FN={op['fn']}.",
                 f"Precision={op['precision']:.2%}; Recall={op['recall']:.2%}; F1={op['f1']:.2%}.",
                 'Precision: tỉ lệ báo đúng trong những dự đoán. Recall: tỉ lệ mặt thật được tìm thấy.',
                 'F1 cân bằng Precision và Recall; không tự đặt trọng số cộng tốc độ với độ chính xác.']
        if not metrics['low_floor_consistency']:
            text += ['**Có khác biệt giữa lượt A và lượt B lọc lại tại 0,65; xem consistency.json trước khi diễn giải ROC.**']
    text += ['', '## Tốc độ của lượt A', '',
             '| Phạm vi | Trung bình (ms/ảnh) | p95 (ms/ảnh) | FPS thông lượng |', '|---|---:|---:|---:|']
    for label, key in [('Chỉ detect', 'detect_ms'), ('Tiền xử lý + setInputSize + detect + đổi tọa độ', 'pipeline_ms'),
                       ('Đọc ảnh + pipeline + ghi JSON', 'io_pipeline_write_ms')]:
        s = speed[key]
        text.append(f"| {label} | {s['mean_ms']:.3f} | {s['p95_ms']:.3f} | {s['throughput_fps']:.2f} |")
    text += ['', '## Cách hiểu và giới hạn', '',
             'Ảnh thu nhỏ theo s=min(1,640/max(W,H)); tọa độ dự đoán chia lại cho s.',
             'Discrete FDDB dùng ghép một-một, độ giao/hợp >0,5; continuous ghi nhận mức khớp.',
             'Precision=TP/(TP+FP); Recall=TP/(TP+FN); F1=2TP/(2TP+FP+FN).',
             'Ngưỡng 0,65 lấy từ cấu hình ứng dụng trước thực nghiệm, không tối ưu trên nhãn test.',
             'ROC lượt B chỉ bao phủ các ứng viên confidence từ 0,05; không ngoại suy bên dưới.',
             'Dữ liệu tĩnh không chứng minh hiệu quả cảnh báo theo thời gian hoặc hiệu quả trên camera thực tế.',
             'Tốc độ không gồm mạng, giải mã WebSocket hay toàn bộ chức năng giám sát.',
             'Nguồn và hash dữ liệu được ghi trong config.json. Ảnh minh họa: đỏ=nhãn, xanh=dự đoán.',
             '', 'Tham khảo: https://people.cs.umass.edu/~elm/papers/fddb.pdf',
             'https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet', '']
    (output/'REPORT_NON_TECH_VI.md').write_text('\n'.join(text), encoding='utf-8')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('data/fddb'))
    parser.add_argument('--model', type=Path, default=Path('models/face_detection_yunet_2023mar.onnx'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, help='Smoke-test subset, not a full FDDB result')
    parser.add_argument('--evaluator', type=Path)
    parser.add_argument('--evaluator-image', help='Docker image with official evaluator as entrypoint')
    parser.add_argument('--timing-repeats', type=int, default=3)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--examples', type=int, default=10)
    parser.add_argument('--evaluate-only', action='store_true', help='Score an existing completed inference directory without rerunning YuNet')
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit <= 0 or args.warmup < 0 or args.timing_repeats < 0 or args.examples < 0:
        parser.error('Invalid negative/zero run size')
    if args.evaluator and args.evaluator_image:
        parser.error('Choose one evaluator')
    if args.evaluate_only and not (args.evaluator or args.evaluator_image):
        parser.error('--evaluate-only requires an evaluator')
    print('[prepare] Checking dataset files and annotations...', flush=True)
    records, annotation_hashes = load_dataset(args.dataset.resolve())
    # Round-robin folds gives smoke/timing samples across all ten folds.
    if args.limit:
        groups = [[r for r in records if r['fold']==fold] for fold in range(1, 11)]
        records = [group[i] for i in range(max(map(len, groups))) for group in groups if i < len(group)][:args.limit]
    if args.evaluate_only:
        print('[prepare] Verifying saved predictions; YuNet will not be rerun...', flush=True)
        config = json.loads((args.output/'config.json').read_text(encoding='utf-8'))
        if config.get('status') not in ('inference_complete_evaluation_pending', 'complete'):
            raise ValueError('Inference is incomplete; do not score a partial run')
        if config.get('prediction_sha256') != prediction_manifest(args.output):
            raise ValueError('Prediction files changed or integrity manifest is missing')
        if config['model_sha256'] != sha256(args.model) or config['annotation_sha256'] != annotation_hashes or config['selected_images'] != [r['name'] for r in records]:
            raise ValueError('Existing run/model/dataset selection mismatch')
        predictions = {}
        for label in ('A', 'B'):
            predictions[label] = {}
            for index, record in enumerate(records):
                cached = json.loads((args.output/'predictions'/label/f'{index:04d}.json').read_text())
                if cached['image'] != record['name']:
                    raise ValueError('Prediction cache ordering mismatch')
                predictions[label][record['name']] = cached['faces']
        with (args.output/'per_image_A.csv').open(encoding='utf-8') as stream:
            timings = [{**r, **{key:float(r[key]) for key in ('detect_ms','pipeline_ms','io_pipeline_write_ms')}} for r in csv.DictReader(stream)]
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        benchmark_config = ProctorConfigModel(score_threshold=0.65)
        config = {'status':'running', 'created_utc':datetime.now(timezone.utc).isoformat(),
                  'images':len(records), 'faces':sum(len(r['ellipses']) for r in records),
                  'full_fddb':len(records)==2845, 'selected_images':[r['name'] for r in records],
                  'model':str(args.model.resolve()), 'model_sha256':sha256(args.model),
                  'annotation_sha256':annotation_hashes, 'python':sys.version, 'platform':platform.platform(),
                  'processor':platform.processor(), 'opencv':cv2.__version__, 'numpy':np.__version__,
                  'opencv_threads':cv2.getNumThreads(), 'opencv_engine_env':os.environ.get('OPENCV_FORCE_DNN_ENGINE'),
                  'detector_backend':'application defaults (not forced by benchmark)',
                  'application_config':benchmark_config.model_dump(), 'roc_floor':0.05,
                  'warmup':args.warmup, 'timing_repeats':args.timing_repeats,
                  'provenance':[json.loads(p.read_text()) for p in args.dataset.glob('*.provenance.json')]}
        write_json(args.output/'config.json', config)
        (args.output/'opencv-build.txt').write_text(cv2.getBuildInformation(), encoding='utf-8')
        with (args.output/'environment.lock.txt').open('w') as environment:
            subprocess.run([sys.executable, '-m', 'pip', 'freeze'], stdout=environment, check=True)
        engine = FaceProctorEngine(config=benchmark_config, model_path=str(args.model))
        if (engine.config.score_threshold, engine.config.nms_threshold, engine.config.max_edge_yunet) != (0.65, 0.3, 640):
            raise ValueError('The fixed FDDB benchmark protocol changed')
        initial = read_image(records[0])
        for _ in range(args.warmup):
            detect(engine, initial)
        a, timings = infer_pass(engine, records, args.output, 'A', args.examples)
        engine.detector.setScoreThreshold(0.05)
        b, _ = infer_pass(engine, records, args.output, 'B')
        predictions = {'A':a, 'B':b}
        repeated = []
        engine.detector.setScoreThreshold(0.65)
        for repeat in range(args.timing_repeats):
            _, timed = infer_pass(engine, records, args.output, f'timing-{repeat+1}')
            repeated.append(speed_summary(timed))
        write_json(args.output/'timing.json', {'A':speed_summary(timings), 'repeats':repeated,
            'median_pipeline_mean_ms': statistics.median(r['pipeline_ms']['mean_ms'] for r in repeated) if repeated else None,
            'range_pipeline_mean_ms': [min(r['pipeline_ms']['mean_ms'] for r in repeated), max(r['pipeline_ms']['mean_ms'] for r in repeated)] if repeated else None})
        config['status'] = 'inference_complete_evaluation_pending'
        config['prediction_sha256'] = prediction_manifest(args.output)
        write_json(args.output/'config.json', config)
    mismatches = [r['name'] for r in records if predictions['A'][r['name']] != [f for f in predictions['B'][r['name']] if f[4] >= 0.65]]
    write_json(args.output/'consistency.json', {'threshold':0.65, 'mismatch_images':mismatches, 'matches':not mismatches})
    write_report(args.output, config, timings)
    if not args.evaluator and not args.evaluator_image:
        print('Predictions complete. Accuracy PENDING: supply --evaluate-only and an official evaluator.', flush=True)
        return
    config['evaluator'] = {'executable':str(args.evaluator.resolve()), 'sha256':sha256(args.evaluator)} if args.evaluator else {
        'image':args.evaluator_image,
        'image_inspect':json.loads(subprocess.check_output(['docker', 'image', 'inspect', args.evaluator_image], text=True)),
        'source_mirror_revision':'7051c776b21da2aaf0d6b9e96407dc651e5006a8'}
    write_json(args.output/'config.json', config)
    print('[evaluate] Scoring A and B on all selected images, then A on each selected fold.', flush=True)
    curves_a = evaluate(args, args.output/'predictions/A/all', 'A')
    curves_b = evaluate(args, args.output/'predictions/B/all', 'B')
    op = operating_metrics(curves_a['discrete'], config['faces'], sum(map(len, predictions['A'].values())))
    budgets = {str(budget): max((row['recall'] for row in curves_b['discrete'] if row['false_positives'] <= budget), default=None)
               for budget in (100, 500)}
    metrics = {'protocol':'FDDB C++ evaluator (pinned source mirror), rectangle predictions / original ellipse labels',
               'operating_point':op, 'recall_at_fp_budget':budgets, 'low_floor_consistency':not mismatches, 'per_fold':{}}
    for fold in sorted({r['fold'] for r in records}):
        selected = [r for r in records if r['fold']==fold]
        curves = evaluate(args, args.output/f'predictions/A/fold-{fold:02d}', f'fold-{fold:02d}')
        metrics['per_fold'][str(fold)] = operating_metrics(curves['discrete'], sum(len(r['ellipses']) for r in selected),
                                                         sum(len(predictions['A'][r['name']]) for r in selected))
    write_json(args.output/'metrics.json', metrics)
    with (args.output/'summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(op))
        writer.writeheader()
        writer.writerow(op)
    print('[report] Saving metrics, ROC plots and Vietnamese report...', flush=True)
    plot_rocs(curves_b, args.output)
    config['status'] = 'complete'
    write_json(args.output/'config.json', config)
    write_report(args.output, config, timings, metrics)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()
