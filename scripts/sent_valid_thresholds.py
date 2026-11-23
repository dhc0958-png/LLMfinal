"""문장 단위 검증 데이터(data/train_sent/classifier_valid.jsonl)로 라벨별 임계값을 F1 과 F0.5(정밀도 중시)로 다시 고른다.
시험 데이터(668·340건)는 보지 않는다.  python scripts/sent_valid_thresholds.py outputs/classifier_v4"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cushion import jsonl
from cushion.train_classifier import Classifier

clf = Classifier(sys.argv[1], device="cpu")
rows = list(jsonl.read("data/train_sent/classifier_valid.jsonl"))
probs = []
for i in range(0, len(rows), 64):
    probs += clf.scores([r["text"] for r in rows[i:i + 64]])
names = rows[0]["label_names"]
out = {}
for k, n in enumerate(names):
    pairs = [(p[n], r["labels"][k]) for p, r in zip(probs, rows) if r["mask"][k]]
    npos = sum(y for _, y in pairs)
    if npos < 8:
        continue
    res = {}
    for beta in (1.0, 0.5):
        best = (-1, 0.5, 0, 0)
        for t in [x / 100 for x in range(5, 96, 5)]:
            tp = sum(1 for p, y in pairs if p >= t and y); fp = sum(1 for p, y in pairs if p >= t and not y)
            fn = sum(1 for p, y in pairs if p < t and y)
            prec = tp / (tp + fp) if tp + fp else 0; rec = tp / (tp + fn) if tp + fn else 0
            f = (1 + beta ** 2) * prec * rec / (beta ** 2 * prec + rec) if prec + rec else 0
            if f > best[0]:
                best = (f, t, prec, rec)
        res[f"F{beta}"] = {"t": best[1], "P": round(best[2], 3), "R": round(best[3], 3)}
    out[n] = {"pos": npos, "current": clf.thresholds.get(n), **res}
print(json.dumps(out, ensure_ascii=False, indent=1))
