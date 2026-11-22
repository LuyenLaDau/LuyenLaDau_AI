"""Build a Vietnamese thesis report from saved FDDB evidence, without inference."""
from __future__ import annotations
import argparse
import base64
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import html
import json
from pathlib import Path
import re
import shutil
import statistics

import numpy as np
from .run_fddb import prediction_manifest, parse_roc


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def number(value, digits=2):
    return f'{value:,.{digits}f}'.replace(',', '_').replace('.', ',').replace('_', '.')


def pct(value):
    return number(100*value)+'%'


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |',
                      *('| '+' | '.join(map(str,row))+' |' for row in rows)])


def export_word(text, path, base):
    from docx import Document
    from docx.shared import Inches, Pt
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.opc.constants import RELATIONSHIP_TYPE
    doc = Document()
    doc.styles['Normal'].font.name = 'Times New Roman'
    doc.styles['Normal'].font.size = Pt(12)
    doc.styles['Normal'].paragraph_format.space_after = Pt(6)
    def inline(paragraph, value):
        cursor = 0
        pattern = r'\[([^\]]+)\]\(([^)]+)\)|\*\*(.+?)\*\*|`([^`]+)`'
        for match in re.finditer(pattern, value):
            paragraph.add_run(value[cursor:match.start()])
            label, url, bold, code = match.groups()
            if url:
                link = OxmlElement('w:hyperlink')
                link.set(qn('r:id'), paragraph.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True))
                run = OxmlElement('w:r')
                props = OxmlElement('w:rPr')
                color = OxmlElement('w:color'); color.set(qn('w:val'), '176B9B'); props.append(color)
                run.append(props)
                content = OxmlElement('w:t'); content.text = label; run.append(content)
                link.append(run); paragraph._p.append(link)
            else:
                run = paragraph.add_run(bold or code)
                run.bold = bool(bold)
            cursor = match.end()
        paragraph.add_run(value[cursor:])
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith('| '):
            rows = []
            while index < len(lines) and lines[index].startswith('| '):
                cells = [cell.strip() for cell in lines[index].strip('|').split('|')]
                if not all(re.fullmatch(r':?-+:?', cell) for cell in cells):
                    rows.append(cells)
                index += 1
            grid = doc.add_table(rows=0, cols=len(rows[0]))
            grid.style = 'Table Grid'
            for row_index, cells in enumerate(rows):
                row = grid.add_row()
                for cell, value in zip(row.cells, cells):
                    inline(cell.paragraphs[0], value)
                    if row_index == 0:
                        for run in cell.paragraphs[0].runs: run.bold = True
            continue
        image = re.fullmatch(r'!\[(.*?)\]\((.*?)\)', line)
        if image:
            doc.add_picture(str(base/image[2]), width=Inches(6))
            doc.add_paragraph(image[1], style='Caption')
        elif line.startswith('#'):
            count = len(line)-len(line.lstrip('#'))
            doc.add_heading(line[count:].strip(), level=min(count, 3))
        elif line.strip():
            if line.startswith('- '):
                inline(doc.add_paragraph(style='List Bullet'), line[2:])
            elif line.startswith('> '):
                inline(doc.add_paragraph(style='Quote'), line[2:])
            else:
                inline(doc.add_paragraph(), line)
        index += 1
    doc.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True, help='Report basename, without extension')
    args = parser.parse_args()
    run, output = args.run.resolve(), args.output.resolve()
    config, metrics, timing = [read_json(run/name) for name in ('config.json','metrics.json','timing.json')]
    consistency = read_json(run/'consistency.json')
    assert config['status']=='complete' and config['full_fddb'] and config['images']==2845 and config['faces']==5171
    assert config['prediction_sha256']==prediction_manifest(run), 'Prediction integrity mismatch'
    op = metrics['operating_point']
    assert op['tp']+op['fn']==config['faces']
    folds = metrics['per_fold']
    assert len(folds)==10
    for key in ('tp','fp','fn'):
        assert sum(f[key] for f in folds.values())==op[key]
    for key, value in {'precision':op['tp']/(op['tp']+op['fp']), 'recall':op['tp']/config['faces'],
                       'f1':2*op['tp']/(2*op['tp']+op['fp']+op['fn'])}.items():
        assert abs(op[key]-value)<1e-12
    counts = {}
    for label, expected in [('A',timing['A']), *[(f'timing-{i+1}',r) for i,r in enumerate(timing['repeats'])]]:
        with (run/f'per_image_{label}.csv').open(encoding='utf-8') as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows)==config['images'] and sum(int(r['labels']) for r in rows)==config['faces']
        if label=='A':
            assert sum(int(r['detections']) for r in rows)==op['tp']+op['fp']
            counts = {str(f):sum(int(r['fold'])==f for r in rows) for f in range(1,11)}
        for key in ('detect_ms','pipeline_ms','io_pipeline_write_ms'):
            values = [float(r[key]) for r in rows]
            assert abs(statistics.mean(values)-expected[key]['mean_ms'])<1e-9
            assert abs(float(np.percentile(values,95))-expected[key]['p95_ms'])<1e-9
    assert consistency['matches'] and metrics['low_floor_consistency']
    discrete = parse_roc(run/'predictions/B/all/result-DiscROC.txt')
    continuous_a = parse_roc(run/'predictions/A/all/result-ContROC.txt', continuous=True)[0]['recall']
    budgets = []
    for budget in (100,500):
        row = max((r for r in discrete if r['false_positives']<=budget), key=lambda r:(r['recall'],-r['false_positives']))
        assert abs(row['recall']-metrics['recall_at_fp_budget'][str(budget)])<1e-12
        budgets.append((budget,row))
    assets = output.parent/(output.name+'_assets')
    assets.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10})
    fig, ax = plt.subplots(figsize=(7.5,4))
    bars = ax.bar(['Precision','Recall','F1'], [100*op[k] for k in ('precision','recall','f1')], color=['#176B9B','#12805C','#8157A6'])
    ax.bar_label(bars, labels=[pct(op[k]) for k in ('precision','recall','f1')], padding=4)
    ax.set(ylim=(0,105),ylabel='Percent (%)',title='YuNet / FDDB — confidence 0.65; 2,845 images')
    fig.tight_layout(); fig.savefig(assets/'metrics.png',dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,4))
    for key in ('precision','recall','f1'):
        ax.plot(range(1,11),[100*folds[str(i)][key] for i in range(1,11)], marker='o',label=key)
    ax.set(xticks=range(1,11),ylim=(0,100),xlabel='Fold',ylabel='Percent (%)',title='Same pretrained model evaluated on 10 fixed groups')
    ax.legend(); ax.grid(alpha=.2);fig.tight_layout();fig.savefig(assets/'folds.png',dpi=180);plt.close(fig)
    for name in ('roc_discrete.png','roc_continuous.png'):
        shutil.copyfile(run/name, assets/name)
    def image(name, caption):
        return f'![{caption}]({assets.name}/{name})'
    operating = table(['Chỉ số','Kết quả thực đo','Cách hiểu'],[
        ['TP',str(op['tp']),'Số khuôn mặt được ghép đúng với nhãn'],
        ['FP',str(op['fp']),'Dự đoán không được ghi nhận đúng theo protocol'],
        ['FN',str(op['fn']),'Số khuôn mặt có nhãn nhưng chưa tìm đúng'],
        ['Precision',pct(op['precision']),'Mức báo đúng trong các dự đoán'],
        ['Recall',pct(op['recall']),'Mức tìm được trong các khuôn mặt có nhãn'],
        ['F1-score',pct(op['f1']),'Cân bằng Precision và Recall']])
    fold_table = table(['Fold','Ảnh','Mặt thật','TP','FP','FN','Precision','Recall','F1'],[
        [i,counts[str(i)],folds[str(i)]['tp']+folds[str(i)]['fn'],*[folds[str(i)][k] for k in ('tp','fp','fn')],
         *[pct(folds[str(i)][k]) for k in ('precision','recall','f1')]] for i in range(1,11)])
    speed_rows = []
    for index, row in enumerate(timing['repeats'],1):
        speed_rows.append([index,number(row['detect_ms']['mean_ms'],3),number(row['pipeline_ms']['mean_ms'],3),
                           number(row['pipeline_ms']['p95_ms'],3),number(row['pipeline_ms']['throughput_fps']),
                           number(row['io_pipeline_write_ms']['mean_ms'],3)])
    speed_table = table(['Lượt','Detect ms/ảnh','Pipeline ms/ảnh','p95 pipeline ms','FPS pipeline','Đọc + xử lý + ghi ms/ảnh'],speed_rows)
    budget_table = table(['Ngân sách FP toàn tập','FP tại điểm chọn','Recall quan sát','Ngưỡng tại điểm chọn (xấp xỉ)'],[
        [b,int(row['false_positives']),pct(row['recall']),number(row['threshold'],6)] for b,row in budgets])
    median_ms = statistics.median(r['pipeline_ms']['mean_ms'] for r in timing['repeats'])
    median_io = statistics.median(r['io_pipeline_write_ms']['mean_ms'] for r in timing['repeats'])
    f1_values = [f['f1'] for f in folds.values()]
    local_start = datetime.fromisoformat(config['created_utc']).astimezone(timezone(timedelta(hours=7)))
    model_hash = config['model_sha256']
    text = f'''# BÁO CÁO THỰC NGHIỆM PHÁT HIỆN KHUÔN MẶT YUNET TRÊN FDDB

**Đề tài:** Hệ thống Luyện Là Đậu — đánh giá thành phần phát hiện khuôn mặt.

**Lần chạy:** `{run.name}`. Bắt đầu {local_start:%H:%M:%S ngày %d/%m/%Y}, giờ Việt Nam. Tài liệu lập ngày 10/11/2026.

**Cơ sở:** [kế hoạch thực nghiệm](YUNET_FDDB_EXPERIMENT_PLAN_VI.md), dữ liệu kết quả đã hoàn tất, không chạy lại mô hình để viết báo cáo.

## 1. Kết quả chính dành cho người đọc không chuyên

Tại ngưỡng confidence 0,65, YuNet đạt **Precision {pct(op['precision'])}, Recall {pct(op['recall'])} và F1 {pct(op['f1'])}** trên toàn bộ 2.845 ảnh FDDB. Có {op['tp']} khuôn mặt được tìm đúng trong 5.171 khuôn mặt có nhãn; còn {op['fn']} mặt bị bỏ sót và {op['fp']} dự đoán không khớp nhãn theo cách chấm này.

Diễn giải gần đúng: trong 100 khuôn mặt có nhãn, mô hình tìm đúng khoảng {number(op['recall']*100,1)}; trong 100 khung mà mô hình báo là khuôn mặt, khoảng {number(op['precision']*100,1)} khung được ghi nhận đúng. Hai câu này có mẫu số khác nhau, không cộng hoặc thay thế cho nhau.

Thời gian pipeline trung vị qua ba lượt đo là **{number(median_ms,3)} ms/ảnh**, tương đương khoảng **{number(1000/median_ms)} ảnh/giây** trong điều kiện benchmark này. Đây chưa phải tốc độ của toàn bộ ứng dụng camera.

Kết quả cho thấy cấu hình hiện tại có khả năng phát hiện khuôn mặt với mức bao phủ và mức báo đúng cao trên FDDB. Chưa có ngưỡng nghiệm thu được chốt trước hoặc model đối chứng, nên chưa kết luận “tốt nhất” hay “đạt mọi yêu cầu triển khai”.

## 2. Mục tiêu và câu hỏi nghiên cứu

Thực nghiệm trả lời ba câu hỏi: cấu hình đang dùng tìm đúng bao nhiêu mặt, còn bao nhiêu báo thừa/bỏ sót, và cần bao nhiêu thời gian xử lý. Đơn vị đánh giá độ chính xác là vùng khuôn mặt; thời gian đo theo ảnh.

Phạm vi là face detection — tìm vị trí khuôn mặt. Không đánh giá nhận diện danh tính, phát hiện gian lận, che mặt, góc đầu, chất lượng cảnh báo theo thời gian hoặc điểm trung thực của ứng dụng.

## 3. Cơ sở lựa chọn mô hình và dữ liệu

YuNet được Wu, Peng và Yu đề xuất như detector nhẹ, hướng tới đánh đổi giữa chi phí tính toán và chất lượng phát hiện. [Bài báo YuNet, 2023 — tài liệu 1](https://doi.org/10.1007/s11633-023-1423-y).

Trong đề tài, lý do trực tiếp chọn YuNet là ứng dụng đã tích hợp model này. Thực nghiệm giữ nguyên trọng số để đánh giá thành phần đang sử dụng, không huấn luyện lại hoặc fine-tune trên FDDB.

FDDB có 2.845 ảnh, 5.171 khuôn mặt gán nhãn ellipse, dùng hai cách chấm discrete và continuous. [Báo cáo kỹ thuật FDDB — tài liệu 2](https://people.cs.umass.edu/~elm/papers/fddb.pdf).

Dữ liệu được tải từ mirror có revision cố định do nguồn gốc không phân giải DNS trong lúc setup. Mirror và hash được công khai ở phụ lục; đây không phải một bộ ảnh tự gán nhãn của đề tài. Mười fold được dùng để phân tích các nhóm dữ liệu; không thực hiện huấn luyện chéo 10 lần và không gọi kết quả này là 10-fold cross-validation.

## 4. Cấu hình thực nghiệm và lý do

{table(['Thành phần','Giá trị đã dùng','Lý do / cách hiểu'],[
    ['Model','face_detection_yunet_2023mar.onnx','Giữ model ứng dụng; không đổi trọng số'],
    ['Confidence lượt A','0,65','Ngưỡng đã có trước khi đo; không tối ưu trên nhãn FDDB'],
    ['Confidence sàn lượt B','0,05','Giữ thêm ứng viên để khảo sát đường cong ROC'],
    ['NMS','0,30','Giảm khung trùng; giữ nguyên cấu hình ứng dụng'],
    ['top_k','5.000','Giới hạn ứng viên trước NMS'],
    ['Cạnh ảnh tối đa','640 pixel','Giữ tỉ lệ và giảm kích thước ảnh lớn'],
    ['Warm-up','20 lần','Nạp và làm nóng trước phép đo chính'],
    ['Đo tốc độ lặp','3 lượt × 2.845 ảnh','Mô tả mức dao động trên cùng dữ liệu']])}

Trong API OpenCV, confidence lọc dự đoán theo điểm, NMS loại khung chồng lấp và top_k giới hạn ứng viên trước NMS; setInputSize cập nhật kích thước đầu vào. [Tài liệu FaceDetectorYN — tài liệu 3](https://docs.opencv.org/4.8.0/df/d20/classcv_1_1FaceDetectorYN.html). Đây là tài liệu API 4.8; môi trường thực chạy được ghi riêng là OpenCV {config['opencv']}.

Cách thu nhỏ ảnh trong mã ứng dụng: `s = min(1, 640/max(W,H))`; `W' = int(W*s)`, `H' = int(H*s)`. Dự đoán trên ảnh nhỏ được chia tọa độ cho s và làm tròn về ảnh gốc. Ví dụ 1280×720 thành 640×360; khung (100,50,80,100) trở thành (200,100,160,200).

Trọng số mô hình là các giá trị đã học nằm trong file ONNX. Các số 0,65, 0,30 và 640 là tham số vận hành, không phải trọng số học. Confidence 0,65 không tương đương độ chính xác 65%. Thực nghiệm không gán trọng số tùy ý để cộng độ chính xác và tốc độ.

Môi trường ghi nhận: Windows 11; Python 3.14.7; OpenCV {config['opencv']}; NumPy {config['numpy']}; OpenCV báo {config['opencv_threads']} luồng. CPU được log là `{config['processor']}`. Cấu hình dùng backend mặc định của ứng dụng; không cưỡng ép accelerator. Log chưa đủ để xác nhận tên CPU thương mại, RAM hoặc toàn bộ đường thực thi phần cứng, vì vậy không suy diễn đây là benchmark GPU hay so tốc độ trực tiếp với máy trong bài báo.

## 5. Quy trình và công thức

Lượt A xuất tất cả khuôn mặt ở confidence 0,65. Lượt B chạy ở sàn 0,05, giữ điểm confidence gốc, dùng cho ROC. Ba lượt timing dùng lại ngưỡng 0,65. Tổng cộng 14.225 lần suy luận ảnh và 20 warm-up; chỉ có 2.845 ảnh độc lập. Không chạy tracker giám sát trên chuỗi ảnh không liên quan.

Evaluator C++ từ mirror có phiên bản cố định nhận khung chữ nhật dự đoán và nhãn ellipse gốc. Không đổi ellipse thành khung bao. Nhãn và dự đoán được ghép một–một; discrete ghi nhận đúng nếu độ giao/hợp lớn hơn 0,5; continuous tích lũy mức giao/hợp. [FDDB, mục 6 — tài liệu 2](https://people.cs.umass.edu/~elm/papers/fddb.pdf).

- `IoU = diện tích giao / diện tích hợp`.
- `Precision = TP/(TP+FP)`.
- `Recall = TP/(TP+FN)`.
- `F1 = 2TP/(2TP+FP+FN)`; tương ứng F-beta với beta=1, cân bằng Precision và Recall. [Định nghĩa F1 — tài liệu 4](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html).
- `Latency trung bình = tổng thời gian / số ảnh`; `FPS thông lượng = số ảnh / tổng thời gian (giây)`.

Đề tài không định nghĩa tập vùng nền âm tính để đếm TN, nên không báo accuracy=(TP+TN)/(TP+TN+FP+FN). F1 94,59% không được đổi tên thành “accuracy 94,59%”. Các kết quả chính được gộp số đếm toàn tập rồi mới tính, không lấy trung bình đơn giản các fold.

## 6. Kết quả phát hiện tại cấu hình ứng dụng

{operating}

Tổng dự đoán giữ lại là **{op['tp']+op['fp']}**, bằng TP+FP. Tổng nhãn là **{op['tp']+op['fn']}**, bằng TP+FN. Tỷ lệ bỏ sót là {pct(op['fn']/config['faces'])}; tỷ lệ dự đoán không được ghi nhận đúng là {pct(op['fp']/(op['tp']+op['fp']))}. Có trung bình {number(op['fp']/config['images'],3)} FP/ảnh; đây không phải xác suất một ảnh có báo nhầm.

Một FP có thể là báo nhầm vùng nền, khung trùng hoặc khung không khớp đủ tốt với nhãn. Số liệu tổng hợp chưa phân loại nguyên nhân; không thể khẳng định mọi FP là “nhìn nhầm vật thành mặt”.

{image('metrics.png','Hình 1. Precision, Recall và F1 tại confidence 0,65; nguồn: metrics.json.')}

Thay số: `Precision=4909/5208=94,26%`; `Recall=4909/5171=94,93%`; `F1=9818/10379=94,59%`.

## 7. Kết quả theo mười fold

{fold_table}

F1 thấp nhất ở fold 8 ({pct(folds['8']['f1'])}), cao nhất ở fold 10 ({pct(folds['10']['f1'])}); biên độ {number(100*(max(f1_values)-min(f1_values)))} điểm phần trăm. Fold 8 có recall {pct(folds['8']['recall'])}, còn fold 7 có precision {pct(folds['7']['precision'])}. Đây là các nhóm nên ưu tiên xem lỗi, nhưng chưa có nhãn thuộc tính để kết luận do góc mặt, ánh sáng hay che khuất.

Tổng TP, FP, FN của mười fold khớp kết quả toàn tập. Không diễn giải mười fold này thành mười lần huấn luyện độc lập hoặc dùng độ dao động fold làm khoảng tin cậy thống kê.

{image('folds.png','Hình 2. Chỉ số theo từng fold; cùng một mô hình, không huấn luyện lại.')}

## 8. Đánh đổi giữa bỏ sót và báo thừa

{budget_table}

Các điểm trên là recall lớn nhất quan sát được khi số FP không vượt ngân sách tương ứng trong lượt B; không phải ngưỡng triển khai mới được kiểm chứng trên tập độc lập. Ngưỡng chỉ có độ chính xác xuất file của evaluator. Cấu hình ứng dụng vẫn giữ 0,65, nơi có {op['fp']} FP và recall {pct(op['recall'])}.

ROC FDDB dùng số FP toàn tập làm trục ngang. Đường cong chỉ bao phủ các dự đoán thu được từ sàn confidence 0,05, không suy ra vùng dưới sàn. [Protocol FDDB — tài liệu 2](https://people.cs.umass.edu/~elm/papers/fddb.pdf).

{image('roc_discrete.png','Hình 3. Discrete ROC; nguồn: đầu ra evaluator lượt B.')}

{image('roc_continuous.png','Hình 4. Continuous ROC; nguồn: đầu ra evaluator lượt B.')}

Ở lượt A, continuous score chuẩn hóa là **{number(100*continuous_a,4)}%**, trong khi discrete recall là {pct(op['recall'])}. Đây là tổng mức khớp chia cho số nhãn; không phải IoU trung bình chỉ trên các TP và không thay thế F1. Chênh lệch cho thấy tiêu chí “phát hiện được” và tiêu chí “khớp vị trí chặt” cho thông tin khác nhau; chưa đủ để quy toàn bộ chênh lệch cho lỗi của model vì hai loại vùng có hình dạng khác nhau.

## 9. Kết quả thời gian xử lý

{speed_table}

Chỉ số chính theo kế hoạch: trung vị của thời gian pipeline trung bình qua ba lượt là **{number(median_ms,3)} ms/ảnh**; khoảng dao động **{number(timing['range_pipeline_mean_ms'][0],3)}–{number(timing['range_pipeline_mean_ms'][1],3)} ms/ảnh**. Thông lượng tương ứng khoảng **{number(1000/median_ms)} FPS**. Đây là trung vị của ba giá trị trung bình, không phải trung vị mọi ảnh.

Pipeline gồm resize nếu cần, setInputSize, detect và đổi tọa độ; detect_ms chỉ bao gồm lời gọi detect, trong đó có hậu xử lý do API thực hiện. p95 mỗi lượt có nghĩa 95% ảnh trong lượt đó được xử lý không chậm hơn giá trị tương ứng.

Khi tính thêm đọc ảnh và ghi JSON, trung vị của ba thời gian trung bình là **{number(median_io,3)} ms/ảnh**, tương đương **{number(1000/median_io)} ảnh/giây**. Lượt A ban đầu có tổng đọc/xử lý/ghi trung bình {number(timing['A']['io_pipeline_write_ms']['mean_ms'],3)} ms/ảnh, cao hơn các lượt lặp; có thể chịu ảnh hưởng cache/ổ đĩa hoặc tải hệ thống, nhưng chưa có phép đo riêng để xác nhận nguyên nhân.

Thời gian không bao gồm tải dataset, load model, warm-up, chấm điểm Docker, vẽ biểu đồ, camera, truyền mạng, WebSocket hoặc các luật giám sát. Tổng các khoảng thời gian từng ảnh không phải tổng wall-clock của toàn bộ chương trình. Số FPS này cho thấy thành phần phát hiện có dư địa xử lý nhanh trên máy đo; chưa chứng minh toàn bộ ứng dụng đạt mức FPS đó.

## 10. Đối chiếu với kế hoạch và bằng chứng

{table(['Hạng mục kế hoạch','Kết quả / giới hạn đã ghi nhận'],[
    ['Toàn bộ FDDB','Đã hoàn tất; full_fddb=true, status=complete'],
    ['Cấu hình chính cố định','0,65 / 0,30 / 640; giữ model'],
    ['Lượt B đối chiếu tại 0,65','Khớp lượt A trên 2.845 ảnh; mismatch_images=[]'],
    ['Lưu nguyên điểm và mọi khuôn mặt','Đã lưu prediction; không chỉ lấy primary_face'],
    ['Chấm đúng hình học FDDB','C++ evaluator từ mirror; rectangle vs ellipse'],
    ['Tốc độ ba lượt sau warm-up','Có CSV từng ảnh và timing.json'],
    ['Nguồn và tính toàn vẹn','Có provenance, hash model/nhãn/prediction'],
    ['Tên máy và RAM đầy đủ','Log chưa ghi đủ; không bổ sung bằng suy đoán'],
    ['Pilot 100 ảnh','Không có artifact pilot-100 trong lần bàn giao; không xác nhận bước này đã hoàn tất'],
    ['Phân tích ảnh lỗi','Có ảnh đối chiếu đầu tập; chưa có nhãn phân loại nguyên nhân lỗi']])}

Trong quá trình triển khai có lỗi xuống dòng CRLF khiến evaluator Linux dừng trước khi chấm ảnh đầu tiên. Đã sửa bằng cách tạo bản đầu vào LF riêng và chấm lại từ prediction cũ; không huấn luyện hoặc chỉnh ngưỡng dựa trên lỗi này. Bản gốc và manifest được giữ nguyên. Docker là môi trường chạy evaluator, không phải môi trường đo tốc độ YuNet.

Các file bằng chứng trong `{run.name}`: metrics.json, summary.csv, timing.json, consistency.json, config.json, per_image_A.csv, ba CSV timing, result-DiscROC.txt và result-ContROC.txt theo lượt/fold. Báo cáo này kiểm tra lại công thức, số đếm fold, thời gian từ CSV và hash prediction trước khi xuất; không chạy lại detector hoặc evaluator.

## 11. Giới hạn và hướng thực nghiệm tiếp theo

- Một benchmark ảnh tĩnh chưa đại diện đầy đủ cho webcam phỏng vấn thực tế; chưa có kết quả riêng cho người dùng Việt Nam hoặc các nhóm nhân khẩu học.
- Chưa kiểm tra đầy đủ sự trùng lặp giữa dữ liệu huấn luyện model có sẵn và FDDB. Điều xác nhận được là đề tài không huấn luyện thêm hoặc chọn ngưỡng bằng nhãn FDDB trong lần này.
- Chưa có model đối chứng, thử nhiều mức resize/NMS hoặc khoảng tin cậy; không suy ra cải tiến có ý nghĩa thống kê hay tối ưu toàn cục.
- Chưa báo mAP/AP hoặc accuracy vì đó không phải các số đã xuất trong phép đo này. Không so trực tiếp F1 FDDB với AP WIDER FACE hay tốc độ trong bài báo chạy trên phần cứng/kích thước khác.
- Tốc độ phụ thuộc phần cứng, phiên bản thư viện, số luồng và cache; config/build information được lưu để tái lập trong phạm vi có thể.
- Nếu tiếp tục: kiểm tra lỗi fold 7/8; thu một tập webcam độc lập có nhãn; chỉ chỉnh tham số trên tập phát triển rồi đánh giá trên tập giữ lại. Các luật không thấy mặt, nhiều mặt và cảnh báo thời gian cần kịch bản video riêng.

## 12. Đoạn có thể trình bày với giáo viên hướng dẫn

> Em đánh giá model YuNet đang dùng trong hệ thống trên toàn bộ FDDB, gồm 2.845 ảnh với 5.171 khuôn mặt có nhãn. Em giữ nguyên trọng số và cấu hình ứng dụng: confidence 0,65, NMS 0,30, cạnh dài ảnh tối đa 640 pixel. Kết quả là 4.909 khuôn mặt được phát hiện đúng, 262 mặt bị bỏ sót và 299 dự đoán không được ghi nhận đúng theo protocol FDDB; tương ứng Precision 94,26%, Recall 94,93% và F1 94,59%. Thời gian pipeline trung vị qua ba lượt đo là {number(median_ms,3)} ms/ảnh. Kết quả đánh giá thành phần phát hiện khuôn mặt trên benchmark, chưa đại diện cho độ chính xác phát hiện gian lận hoặc toàn bộ hệ thống camera.

## 13. Tài liệu tham khảo

- **[1] Bài báo mô hình:** W. Wu, H. Peng và S. Yu, “YuNet: A Tiny Millisecond-level Face Detector,” Machine Intelligence Research, tập 20, tr. 656–665, 2023. DOI: [10.1007/s11633-023-1423-y](https://doi.org/10.1007/s11633-023-1423-y). Dùng để dẫn cơ sở mô hình; không dùng số liệu bài báo thay số thực nghiệm.
- **[2] Nguồn dataset và protocol:** V. Jain và E. Learned-Miller, “FDDB: A Benchmark for Face Detection in Unconstrained Settings,” Technical Report UM-CS-2010-009, University of Massachusetts Amherst, 2010. [Bản gốc do tác giả lưu trữ](https://people.cs.umass.edu/~elm/papers/fddb.pdf). Đây là báo cáo kỹ thuật, không gán nhãn nhầm thành bài tạp chí.
- **[3] Tài liệu thư viện:** OpenCV, “cv::FaceDetectorYN Class Reference,” tài liệu API 4.8. [Tài liệu chính thức](https://docs.opencv.org/4.8.0/df/d20/classcv_1_1FaceDetectorYN.html). Dẫn ý nghĩa tham số; phiên bản thực chạy ghi ở mục 4.
- **[4] Tài liệu chỉ số:** scikit-learn, “f1_score.” [Tài liệu chính thức](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html). Dẫn định nghĩa trung bình điều hòa và công thức F1; không dùng thư viện này thay evaluator FDDB.
- **[5] Nguồn triển khai model:** OpenCV Zoo, “face_detection_yunet.” [Kho chính thức](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet). Hash bản model thực dùng ghi ở phụ lục.
- **[6] Nguồn evaluator thực dùng, không phải bài báo:** [imistyrain/fddb, revision 7051c776](https://github.com/imistyrain/fddb/tree/7051c776b21da2aaf0d6b9e96407dc651e5006a8/evaluation). Dockerfile bỏ duy nhất include mropencv.h không sử dụng; không thay matching hoặc hình học.
- **[7] Nguồn tải archive thực dùng, không phải bài báo:** [tahirishaq10/fddb_dataset, revision cố định](https://huggingface.co/datasets/tahirishaq10/fddb_dataset/tree/039e32dbad66518f2d33603eb7a54c9ff9f8ff44). Đã kiểm tra hash hai archive.

Các nguồn trực tuyến được tra cứu ngày 10/11/2026. Nguồn [1]–[4] hỗ trợ phương pháp/định nghĩa; các tỷ lệ và thời gian trong báo cáo là kết quả cục bộ, không lấy từ các bài báo. Danh mục BibTeX đi kèm tài liệu.

## Phụ lục A. Nhận diện artifact

- SHA-256 model: `{model_hash}`.
- SHA-256 archive ảnh: `db1ba0de162bcbcaa2ac4eddd8befcd6201298c11a456e31a90ed37bf307bd5b`.
- SHA-256 archive nhãn: `4f5a2ea975cfa9d47a988c2ad5149fd1c696eb9eaea39f5d4b52572596ca80e6`.
- Image evaluator: `{config['evaluator']['image']}`; source revision `{config['evaluator']['source_mirror_revision']}`. Cấu hình image đầy đủ được lưu trong config.json, kể cả khi image Docker đã được xóa.

## Phụ lục B. Câu hỏi thường gặp

**Có thể nói độ chính xác khoảng 95% không?** Nên nói chính xác “Precision 94,26%; Recall 94,93%; F1 94,59% trên FDDB tại confidence 0,65”, tránh một số accuracy không được định nghĩa.

**Có cần huấn luyện lại không?** Lần thực nghiệm này không huấn luyện lại; mục tiêu là đánh giá model tích hợp. Có cần fine-tune hay không phải dựa trên lỗi và dữ liệu ứng dụng độc lập.

**Đạt F1 này có nghĩa phát hiện gian lận chính xác không?** Không. Cần nhãn hành vi, chuỗi thời gian và protocol riêng để đánh giá cảnh báo giám sát.

**Xóa Docker có mất bằng chứng không?** Kết quả ở ổ D: và được lưu độc lập; Docker chỉ dùng chấm điểm. Giữ thư mục lần chạy và báo cáo để đối chiếu.
'''
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix('.md').write_text(text,encoding='utf-8')
    import markdown
    body = markdown.markdown(text,extensions=['tables'])
    def embed(match):
        target = output.parent / html.unescape(match[1])
        return 'src="data:image/png;base64,'+base64.b64encode(target.read_bytes()).decode()+'"'
    body = re.sub(r'src="([^"]+\.png)"',embed,body)
    page = '<!doctype html><html lang="vi"><meta charset="utf-8"><title>Báo cáo YuNet–FDDB</title><style>body{font:16px/1.65 Georgia,serif;max-width:1040px;margin:40px auto;padding:0 24px;color:#172536}h1,h2,h3{font-family:Arial,sans-serif;color:#184667}table{border-collapse:collapse;width:100%;font:13px/1.5 Arial;margin:20px 0}th,td{border:1px solid #c9d3dc;padding:7px;text-align:left}th{background:#edf4fa}img{max-width:100%}code{overflow-wrap:anywhere;font-size:12px}a{color:#176b9b}blockquote{border-left:4px solid #176b9b;padding-left:16px}@media print{body{margin:0;max-width:none}h2,h3{break-after:avoid}tr,img{break-inside:avoid}}</style>'+body+'</html>'
    output.with_suffix('.html').write_text(page,encoding='utf-8')
    export_word(text,output.with_suffix('.docx'),output.parent)
    bib = '''@article{wu2023yunet,
  author = {Wu, Wei and Peng, Hanyang and Yu, Shiqi},
  title = {YuNet: A Tiny Millisecond-level Face Detector},
  journal = {Machine Intelligence Research}, year = {2023}, volume = {20}, pages = {656--665},
  doi = {10.1007/s11633-023-1423-y}
}
@techreport{jain2010fddb,
  author = {Jain, Vidit and Learned-Miller, Erik},
  title = {FDDB: A Benchmark for Face Detection in Unconstrained Settings},
  institution = {University of Massachusetts Amherst}, number = {UM-CS-2010-009}, year = {2010},
  url = {https://people.cs.umass.edu/~elm/papers/fddb.pdf}
}
@misc{opencv_facedetectoryn,
  author = {{OpenCV}}, title = {cv::FaceDetectorYN Class Reference, API 4.8},
  url = {https://docs.opencv.org/4.8.0/df/d20/classcv_1_1FaceDetectorYN.html}, note = {Accessed 2026-11-10}
}
@misc{sklearn_f1,
  author = {{scikit-learn developers}}, title = {f1_score},
  url = {https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html}, note = {Accessed 2026-11-10}
}
'''
    output.with_suffix('.bib').write_text(bib,encoding='utf-8')
    audit = {'run':str(run),'status':config['status'],'images':config['images'],'faces':config['faces'],
             'checks':{'prediction_manifest':True,'fold_counts':True,'metric_formulas':True,'timing_from_csv':True,'A_B_consistency':True},
             'operating_point':op,'continuous_A':continuous_a,'roc_budget_points':budgets,
             'source_files':{name:hashlib.sha256((run/name).read_bytes()).hexdigest() for name in ('config.json','metrics.json','timing.json','consistency.json')},
             'documents':{suffix:hashlib.sha256(output.with_suffix(suffix).read_bytes()).hexdigest() for suffix in ('.md','.docx','.html','.bib')}}
    output.with_suffix('.audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'report':str(output),'metrics':op,'median_pipeline_ms':median_ms,'formats':['md','docx','html','bib','audit.json']},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
