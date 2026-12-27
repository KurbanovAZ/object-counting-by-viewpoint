"""Проверка итоговых результатов по опубликованным прогнозам. Python 3.9+."""
import csv
from collections import defaultdict, Counter
from pathlib import Path
from statistics import mean
from math import sqrt

data = Path(__file__).resolve().parent / "experiments" / "main"
def read(name):
    with (data/name).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

pred = read("predictions.csv")
meta = read("metadata.csv")
index = {r["image_id"]: r for r in meta}
assert len(index) == len(meta) == len(pred) == len({r["image_id"] for r in pred}) == 600
views = ("side", "angled", "top")
models = ("yolo26n", "rf_detr_nano", "qwen3_vl_2b")
scenes = defaultdict(dict)
for r in pred:
    assert all(r[k] == v for k,v in index[r["image_id"]].items())
    assert r["view_type"] in views and r["view_type"] not in scenes[r["scene_id"]]
    scenes[r["scene_id"]][r["view_type"]] = r
assert Counter(map(len, scenes.values())) == {1:420, 3:60}
matched = [s for s in scenes.values() if len(s)==3]
assert all(len({(r["count"], r["target_label"]) for r in s.values()})==1 for s in matched)
print("Все 600 кадров. Порядок ракурсов: спереди, под углом, сверху.")
for m in models:
    errors = [int(r[m])-int(r["count"]) for r in pred]
    byview = [sum(r[m]==r["count"] for r in pred if r["view_type"]==v) for v in views]
    print(f"{m:16} {errors.count(0)}/600 ({errors.count(0)/6:.2f}%), "
          f"MAE {mean(map(abs, errors)):.3f}, RMSE {sqrt(mean(e*e for e in errors)):.3f}, "
          f"точных ответов по ракурсам {byview}")
print("Проверка устойчивости на 60 полных тройках. Число точных ответов из 60.")
for m in models:
    right = [[int(s[v][m])==int(s[v]["count"]) for v in views] for s in matched]
    print(m,[sum(col) for col in zip(*right)],"ошибка спереди и верно сверху",
          sum(not x[0] and x[2] for x in right), "верно спереди и ошибка сверху",
          sum(x[0] and not x[2] for x in right))

# В таблице III сравнивается одна и та же последовательность прогнозов.
audit = read("audit.csv")
previous = {row["image_id"]: row["count_v1"] for row in audit}
assert len(audit) == len(previous) == 30
assert all(index[row["image_id"]]["count"] == row["count_v11"] for row in audit)
changed = sum(row["count_v1"] != row["count_v11"] for row in audit)
assert changed == 5
print(f"Проверено {len(audit)} кадров. Исправлено {changed}. "
      f"Предел изменения точности {100 * changed / len(pred):.2f} п. п.")
for m in models:
    before = sum(r[m] == previous.get(r["image_id"], r["count"]) for r in pred)
    after = sum(r[m] == r["count"] for r in pred)
    assert abs(after - before) <= changed
    print(f"{m:16} {before} -> {after}, изменение {100 * (after-before) / len(pred):+.2f} п. п.")

# Для сравнения скоростей в таблице VI используются значения до округления.
fps = {int(row["pixels"]): float(row["fps"]) for row in read("../cpu/speed.csv")
       if row["model"] == "RF-DETR Nano"}
print(f"Скорость RF-DETR Nano при переходе от 320 к 384 пикселям "
      f"изменилась на {100 * (fps[384]/fps[320] - 1):+.2f} %.")
