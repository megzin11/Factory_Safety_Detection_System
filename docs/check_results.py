"""Recompute the public tables from numeric exports using only Python's standard library."""
import csv
from collections import Counter
from pathlib import Path
from statistics import mean

def read(name):
    with Path(__file__).with_name(name).open(encoding="utf-8") as file:
        return list(csv.DictReader(file))

def auc(rows, key):
    return sum((float(b["fraction"]) - float(a["fraction"])) *
               (float(a[key]) + float(b[key])) / 2 for a, b in zip(rows, rows[1:]))

v2 = read("v2.csv")
assert len(v2) == len({(r["video"], r["frame"], r["method"]) for r in v2}) == 192
valid = {}
for method in ("gradcam_layer15", "gradcam_layer18", "gradcam_layer21", "gradcam_auto"):
    rows = [r for r in v2 if r["method"] == method]
    assert len(rows) == 32
    valid[method] = {(r["video"], r["frame"]): float(r["insertion_auc"]) - float(r["deletion_auc"])
                     for r in rows if r["status"] == "ok"}
    print(method, dict(Counter(r["status"] for r in rows)), f"{len(valid[method])/32:.1%}")
common = set.intersection(*(set(d) for d in valid.values()))
print("All four valid", len(common))
for method, scores in valid.items():
    print(method, round(mean(scores[k] for k in common), 4))

example = read("example.csv")
for key in ("fixed", "dynamic"):
    curves = [[r for r in example if r["kind"] == kind] for kind in ("insertion", "deletion")]
    assert all(len(c) == 21 for c in curves)
    score = auc(curves[0], key) - auc(curves[1], key)
    print("Video 4 frame 30", key, round(score, 4))
    assert abs(score - (0.1731 if key == "fixed" else 0.5835)) < 0.0001
print("Alternative index at interior steps", sum(float(r["switched"]) for c in curves for r in c[1:-1]), "/ 38")
for r in read("diagnostics.csv"):
    if r["method"] == "gradcam_auto" and r["baseline"] == "gray":
        print(r["video"], r["frame"], r["status"], r["fixed"], r["dynamic"], r["check"])
