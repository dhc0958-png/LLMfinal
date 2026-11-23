"""데모 예시 민원을 지금 분류기(CUSHION_CLASSIFIER_DIR)로 처리한 결과를 JSON 으로 남긴다 (미리 만든 정화 결과 사용, 모델 서버 불필요)."""
import json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cushion.analyzer import Analyzer, load_examples
an = Analyzer("auto")
res = []
for ex in load_examples():
    r = an.analyze(ex["text"], backend="cushion")
    res.append({"id": ex["id"], "title": ex["title"], "backend": r["backend"], "cached": r["cached"], "cleaned": r["cleaned"],
                "removed": r["guard_removed"], "labels": [l["id"] for l in r["labels"]], "intensity": r["intensity"],
                "toxicity": [(t["id"], round(t.get("before", 0), 2), round(t.get("after", 0), 2)) for t in r["toxicity"]],
                "requests": [q.get("target") for q in r["requirements"].get("requests", [])]})
Path(sys.argv[1]).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
print("ok", len(res), sys.argv[1])
