from pathlib import Path
import json,csv,statistics
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
root=Path(__file__).parent
records=[]
for code in ['yo640','rf320','rf384','rf448']:
    rows=[json.loads(line) for line in (root/(code+'.jsonl')).read_text().splitlines()]
    assert len(rows)==len(set(r['id'] for r in rows))==600
    keys=[(r['id'],r['truth'],r['label']) for r in rows]
    if records: assert keys==reference
    else: reference=keys
    assert all(r['pred']==len(r['boxes'])==len(r['scores']) and all(p>=0.25 for p in r['scores']) for r in rows)
    ms=statistics.mean(r['ms'] for r in rows)
    exact=sum(r['pred']==r['truth'] for r in rows)
    records.append(['YOLO26n' if code[:2]=='yo' else 'RF-DETR Nano',code[2:],600,exact,ms,1000/ms,exact/6,sum(r['pred']==0 for r in rows),statistics.median(r['ms'] for r in rows)])
with (root/'speed.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['model','pixels','n','correct','mean_ms','fps','accuracy_pct','zeros','median_ms'])
    w.writerows(records)
for r in records:print(r)
for key,f in [('A','arial.ttf'),('B','arialbd.ttf')]:
    pdfmetrics.registerFont(TTFont(key,str(Path('C:/Windows/Fonts')/f)))
c=canvas.Canvas(str(root/'speed.pdf'),pagesize=(250,136),invariant=True)
c.setTitle('Подсчёт предметов с разных ракурсов | Скорость и точность подсчёта')
ink='#192735'; rf='#005779'; yo='#aa4900'
def label(x,y,t,col=ink,side='center',face='A',size=8):
    c.setFillColor(HexColor(col));c.setFont(face,size)
    {'center':c.drawCentredString,'left':c.drawString,'right':c.drawRightString}[side](x,y,t)
def line(a,b,col,w=.45):
    c.setStrokeColor(HexColor(col));c.setLineWidth(w);c.line(*a,*b)
X=lambda f:20+f*17.3
Y=lambda a:26+a*1.52
label(0,127,'Доля точных ответов, %',side='left',face='B')
label(132,1,'Скорость обработки, кадр/с',face='B')
for i in [0,20,40,60]:
    line((20,Y(i)),(245,Y(i)),'#c9d4db');label(16,Y(i)-2.5,str(i),side='right')
for i in range(0,13,2):
    line((X(i),23),(X(i),26),ink);label(X(i),13,str(i))
line((20,26),(245,26),ink);line((20,26),(20,Y(60)),ink)
pts=[(X(f),Y(a)) for _,_,_,_,_,f,a,*_ in records]
for j in [1,2]:line(pts[j],pts[j+1],rf,1.05)
for j,(x,y) in enumerate(pts):
    c.setFillColor(HexColor(rf if j else yo));c.setStrokeColor(HexColor('#ffffff'));c.setLineWidth(.6)
    if j:c.circle(x,y,3.0,fill=1)
    else:c.rect(x-3,y-3,6,6,fill=1)
x,y=pts[0];label(x-6,y-2.5,'Одностадийный · 640',yo,'right','B')
x,y=pts[2];label(x+6,y-2.5,'Трансформерный · 384',rf,'left','B')
x,y=pts[1];label(x+6,y-2.5,'320',rf,'left','B')
x,y=pts[3];label(x-5,max(y-2.5,28),'448',rf,'right','B')
c.save()

