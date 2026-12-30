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

# Рисунок 6. Для каждого допустимого времени T знаменатель равен 600.
# Неверные и опоздавшие ответы остаются в знаменателе.
from bisect import bisect_right
from math import ceil

curves = {}
for code in ('yo640', 'rf384'):
    rows = [json.loads(line) for line in (root/(code+'.jsonl')).read_text().splitlines()]
    correct_ms = sorted(r['ms'] for r in rows if r['pred'] == r['truth'])
    assert all(r['ms'] >= 0 for r in rows)
    curves[code] = correct_ms
    print(code, 'верных ответов в срок из 600',
          {ms: bisect_right(correct_ms, ms) for ms in (200, 400)})

# Соответствие точек порогам времени определяется без округления.
limit = 100 * ceil(max(max(times) for times in curves.values())/100)
n = len(reference)
for key, f in [('A','arial.ttf'),('B','arialbd.ttf')]:
    pdfmetrics.registerFont(TTFont(key,str(Path('C:/Windows/Fonts')/f)))
c = canvas.Canvas(str(root/'speed.pdf'),pagesize=(260,147),invariant=True)
c.setTitle('Доля правильных ответов за отведённое время на центральном процессоре')
ink, rf, yo = '#192735', '#005779', '#a94204'
def label(x,y,t,col=ink,side='center',face='A',size=8):
    c.setFillColor(HexColor(col))
    c.setFont(face,size)
    {'center':c.drawCentredString,'left':c.drawString,'right':c.drawRightString}[side](x,y,t)
def line(a,b,col,w=.45):
    c.setStrokeColor(HexColor(col))
    c.setLineWidth(w)
    c.line(*a,*b)
def X(ms):
    return 17+232*ms/limit
def Y(pct):
    return 25+102*pct/60
label(0,137,'Верно и вовремя, % от всех кадров',side='left',face='B',size=8.5)
label(133,2.5,'Допустимое время на кадр, мс',face='B',size=8.5)
for i in range(0,61,10):
    line((17,Y(i)),(249,Y(i)),'#c8d4df')
    label(13,Y(i)-2.55,str(i),side='right')
for t in range(0,limit+1,100):
    line((X(t),22),(X(t),25),ink)
    label(X(t),14,str(t))
for t in (200,400):
    c.setDash(1.5,1.5)
    line((X(t),25),(X(t),127),'#94a3b1',.65)
    c.setDash()
line((17,25),(249,25),ink)
line((17,25),(17,127),ink)
for code,col in [('yo640',yo),('rf384',rf)]:
    times = curves[code]
    path = c.beginPath()
    path.moveTo(X(0),Y(0))
    for i,t in enumerate(times):
        path.lineTo(X(t),Y(100*i/n))
        path.lineTo(X(t),Y(100*(i+1)/n))
    path.lineTo(X(limit),Y(100*len(times)/n))
    c.setStrokeColor(HexColor(col))
    c.setLineWidth(1.4)
    c.setLineJoin(1)
    c.drawPath(path)
    for ms in (200,400):
        x,y=X(ms),Y(100*bisect_right(times,ms)/n)
        c.setFillColor(HexColor(col))
        c.setStrokeColor(HexColor('#ffffff'))
        c.setLineWidth(.55)
        if code=='yo640':
            c.rect(x-2.4,y-2.4,4.8,4.8,stroke=1,fill=1)
        else:
            c.circle(x,y,2.65,stroke=1,fill=1)
label(248,104,'Трансформерный',rf,'right','B')
label(248,85,'Одностадийный',yo,'right','B')
c.save()

