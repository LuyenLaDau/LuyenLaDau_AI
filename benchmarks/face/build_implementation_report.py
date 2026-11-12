"""Render the implementation daily report; does not run the application/model."""
import base64
import hashlib
import html
import json
from pathlib import Path
import re

from .build_report import export_word


def main():
    project = Path(__file__).resolve().parents[2]
    workspace = project.parent
    base = workspace/'reports'
    report = base/'YUNET_IMPLEMENTATION_DAILY_REPORT_VI'
    assets = base/(report.name+'_assets')
    assets.mkdir(exist_ok=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, Ellipse, Rectangle

    fig, ax = plt.subplots(figsize=(9,8))
    ax.set(xlim=(0,10),ylim=(0,10)); ax.axis('off')
    labels = [
        '1. Camera trình duyệt\nƯu tiên 640×480; xin quyền',
        '2. Frontend crop + resize\n320×240; JPEG quality 0,65',
        '3. WebSocket → FastAPI\nGiải mã ảnh; chọn tracker phiên',
        '4. YuNet detector\nCap 640; box + 5 mốc + score',
        '5. Logic trên từng frame\nĐếm mặt, pose, chất lượng, che khuất',
        '6. Tracker theo thời gian\nNORMAL → WARNING → PENALTY',
        '7. JSON → giao diện\nTrạng thái, nhắc nhở, điểm quy tắc',
        '8. Kết thúc phiên strict-mode\nBackend lấy audit → lưu feedback',
    ]
    positions = [(2.5,8.8),(7.5,8.8),(7.5,6.5),(2.5,6.5),(2.5,4.2),(7.5,4.2),(7.5,1.9),(2.5,1.9)]
    for index, ((x,y), label) in enumerate(zip(positions,labels)):
        ax.add_patch(FancyBboxPatch((x-2.12,y-.65),4.24,1.3,boxstyle='round,pad=0.08',
                                   facecolor='#edf4fa' if index%2==0 else '#eaf5ef',edgecolor='#176b9b'))
        ax.text(x,y,label,ha='center',va='center',fontsize=10)
        if index:
            px,py=positions[index-1]
            if py==y:
                direction=1 if x>px else -1
                start=(px+direction*2.2,py); end=(x-direction*2.2,y)
            else:
                start=(px,py-.73); end=(x,y+.73)
            ax.annotate('',xy=end,xytext=start,arrowprops={'arrowstyle':'->','lw':1.6,'color':'#176b9b'})
    ax.text(5,.35,'Sơ đồ phản ánh luồng code; các bước chưa được kiểm chứng đầu cuối ghi ở mục 18.',ha='center',fontsize=9)
    fig.tight_layout();fig.savefig(assets/'pipeline.png',dpi=180);plt.close(fig)

    fig,ax=plt.subplots(figsize=(8,5))
    ax.set(xlim=(0,340),ylim=(240,0),aspect='equal',xlabel='x (pixel)',ylabel='y (pixel)')
    ax.add_patch(Rectangle((90,35),140,175,fill=False,edgecolor='#176b9b',linewidth=2))
    ax.add_patch(Ellipse((160,123),115,160,facecolor='#f2e5d6',edgecolor='#96785d'))
    points=[(135,95),(185,95),(160,125),(142,157),(178,157)]
    ax.scatter(*zip(*points),color='#b84646',s=35,zorder=4)
    ax.annotate('(x,y)',(90,35),(35,25),arrowprops={'arrowstyle':'->'},fontsize=10)
    ax.annotate('w = 140 px',(230,35),(238,22),fontsize=10)
    ax.annotate('h = 175 px',(230,200),(238,195),fontsize=10)
    ax.annotate('Hai mắt',(185,95),(248,90),arrowprops={'arrowstyle':'->'},fontsize=10)
    ax.annotate('Mũi',(160,125),(15,125),arrowprops={'arrowstyle':'->'},fontsize=10)
    ax.annotate('Hai khóe miệng',(178,157),(238,150),arrowprops={'arrowstyle':'->'},fontsize=10)
    ax.set_title('Minh họa đầu ra: [x,y,w,h] + 5 landmarks + score\nKhông phải ảnh detection thực tế',fontsize=12)
    fig.tight_layout();fig.savefig(assets/'bounding_face.png',dpi=180);plt.close(fig)

    fig,ax=plt.subplots(figsize=(9,3.8))
    for y,label,warn in [(2,'Luật thông thường',5),(1,'Không thấy mặt',3),(0,'Nghi che khuất',2.5)]:
        ax.barh(y,warn,color='#c8e7d4',height=.6)
        ax.barh(y,10-warn,left=warn,color='#f6dea0',height=.6)
        ax.barh(y,10,left=10,color='#edb7b7',height=.6)
        ax.text(.2,y,'Chưa nhắc',va='center',fontsize=9)
        ax.text(warn+.2,y,f'Nhắc từ {str(warn).replace(".",",")}s',va='center',fontsize=9)
        ax.text(10.25,y,'Phạt từ 10s; lặp ≥5s',va='center',fontsize=9)
    ax.set(yticks=[0,1,2],yticklabels=['Nghi che khuất','Không thấy mặt','Luật thông thường'],xticks=[0,5,10,15,20],
           xlim=(0,20),xlabel='Thời gian duy trì điều kiện (giây)',title='Mốc xử lý hiện tại — sơ đồ, không phải số liệu kiểm thử')
    fig.tight_layout();fig.savefig(assets/'timeline.png',dpi=180);plt.close(fig)

    text=report.with_suffix('.md').read_text(encoding='utf-8')
    import markdown
    body=markdown.markdown(text,extensions=['tables'])
    def embed(match):
        image=base/html.unescape(match[1])
        return 'src="data:image/png;base64,'+base64.b64encode(image.read_bytes()).decode()+'"'
    body=re.sub(r'src="([^"]+\.png)"',embed,body)
    page='<!doctype html><html lang="vi"><meta charset="utf-8"><title>Daily report — hiện thực YuNet</title><style>body{font:16px/1.65 Georgia,serif;max-width:1050px;margin:40px auto;padding:0 24px;color:#172536}h1,h2,h3{font-family:Arial,sans-serif;color:#184667}table{border-collapse:collapse;width:100%;font:13px/1.5 Arial;margin:20px 0}th,td{border:1px solid #c9d3dc;padding:7px;text-align:left}th{background:#edf4fa}img{display:block;max-width:100%;margin:auto}code{overflow-wrap:anywhere;font-size:12px}a{color:#176b9b}blockquote{border-left:4px solid #176b9b;padding-left:16px}@media print{body{margin:0;max-width:none}h2,h3{break-after:avoid}tr,img{break-inside:avoid}}</style>'+body+'</html>'
    report.with_suffix('.html').write_text(page,encoding='utf-8')
    export_word(text,report.with_suffix('.docx'),base)
    source_files=[
        'LuyenLaDau_AI/app/domains/proctor/engine.py',
        'LuyenLaDau_AI/app/domains/proctor/schemas.py',
        'LuyenLaDau_AI/app/domains/proctor/tracker.py',
        'LuyenLaDau_AI/app/domains/proctor/router.py',
        'LuyenLaDau_FrontEnd/src/services/proctorService.ts',
        'LuyenLaDau_FrontEnd/src/components/proctor/ProctorCameraBox.tsx',
        'LuyenLaDau_FrontEnd/src/components/proctor/CameraCalibrationModal.tsx',
        'LuyenLaDau_FrontEnd/src/components/proctor/IntegrityAuditCard.tsx',
        'LuyenLaDau_Backend/src/main/java/com/luyenladau/domain/interview/controller/InterviewController.java',
        'LuyenLaDau_Backend/src/main/java/com/luyenladau/domain/interview/service/InterviewService.java',
        'LuyenLaDau_Backend/src/main/java/com/luyenladau/domain/interview/entity/SessionFeedback.java',
    ]
    record={'review_date':'2026-11-10','method':'source inspection; no runtime integration test claimed',
            'sha256':{name:hashlib.sha256((workspace/name).read_bytes()).hexdigest() for name in source_files}}
    report.with_suffix('.sources.json').write_text(json.dumps(record,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Created:',report.with_suffix('.docx'))
    print('Created:',report.with_suffix('.html'))
    print('Source snapshot:',report.with_suffix('.sources.json'))


if __name__=='__main__':
    main()
