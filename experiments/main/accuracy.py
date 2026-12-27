# Рисунок 3. Разность точностей «сверху − спереди».
from pathlib import Path
import csv
import re
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor

root = Path(__file__).resolve().parent
with (root / 'intervals.csv').open(encoding='utf-8-sig', newline='') as f:
    data = next(r for r in csv.DictReader(f) if r['contrast'] == 'Сверху − Спереди')
targets = [
    ('yolo26n', 'Одностадийный', 'детектор'),
    ('rf_detr_nano', 'Трансформерный', 'детектор'),
    ('qwen3_vl_2b', 'Зрительно-языковая', 'сеть'),
]
for name, font in [('Regular', 'arial.ttf'), ('Bold', 'arialbd.ttf')]:
    pdfmetrics.registerFont(TTFont(name, str(Path('C:/Windows/Fonts') / font)))
c = canvas.Canvas(str(root.parents[1] / 'figures/accuracy.pdf'), pagesize=(250, 108), invariant=True)
c.setTitle('Разность долей точных ответов при съёмке сверху и спереди')
ink = HexColor('#192735')
main = HexColor('#005779')
def x(value):
    return 87 + value * 4.35
for value in range(0, 31, 5):
    c.setStrokeColor(ink if value == 0 else HexColor('#c9d4db'))
    c.setLineWidth(.55)
    c.line(x(value), 16, x(value), 105)
    c.setFillColor(ink)
    c.setFont('Regular', 8)
    c.drawCentredString(x(value), 4, str(value))
for (key, top, bottom), y in zip(targets, (90, 60, 30)):
    estimate, lo, hi = map(float, re.findall(r'[+-]?\d+\.\d+', data[key]))
    assert 0 < lo < estimate < hi <= 30
    c.setFillColor(ink)
    c.setFont('Regular', 7.7)
    c.drawRightString(81, y + 1, top)
    c.drawRightString(81, y - 8, bottom)
    c.setStrokeColor(main)
    c.setLineWidth(1.15)
    c.line(x(lo), y, x(hi), y)
    for end in (lo, hi):
        c.line(x(end), y - 3.3, x(end), y + 3.3)
    c.setFillColor(main)
    c.circle(x(estimate), y, 2.5, stroke=0, fill=1)
    c.setFont('Bold', 8)
    c.drawRightString(249, y - 2.6, f'{estimate:+.1f}'.replace('.', ','))
c.save()
