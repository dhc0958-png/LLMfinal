"""성별 혐오 사전 시험(data/gender/classifier_test.jsonl)을 종류별로 잰다. 문장은 출력하지 않는다.

  python scripts/eval_gender.py classifier:0.7 classifier_v7mix:0.75 classifier_v8
  (이름:기준값 — 기준값을 빼면 모델에 저장된 값)
"""
import os
import sys
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
from cushion import config, jsonl  # noqa: E402
from cushion.train_classifier import Classifier  # noqa: E402

D = config.classifier_labels().index("DISCRIMINATION")
rows = list(jsonl.read(config.DATA_DIR / "gender" / "classifier_test.jsonl"))
for arg in sys.argv[1:]:
    name, _, th = arg.partition(":")
    c = Classifier(ROOT / "outputs" / name)
    t = float(th) if th else c.thresholds["DISCRIMINATION"]
    s = [x["DISCRIMINATION"] for i in range(0, len(rows), 64) for x in c.scores([r["text"] for r in rows[i:i + 64]])]
    by = defaultdict(list)
    for r, p in zip(rows, s):
        by[r["source"]].append(p >= t)
    pos = [p >= t for r, p in zip(rows, s) if r["labels"][D]]
    neg = [p >= t for r, p in zip(rows, s) if not r["labels"][D]]
    print(f"== {name} (기준값 {t})  차별 찾음 {sum(pos)}/{len(pos)} = {sum(pos) / len(pos):.0%}   "
          f"차별 아닌데 잡음 {sum(neg)}/{len(neg)} = {sum(neg) / len(neg):.0%}")
    print("   ", "  ".join(f"{k.replace('gender_', '')} {sum(v)}/{len(v)}" for k, v in sorted(by.items())))
