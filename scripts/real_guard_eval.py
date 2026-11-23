"""실제 발언 시험 결과(정화문)에 지금 분류기(CUSHION_CLASSIFIER_DIR)의 안전장치를 다시 걸어 본다 (모델 재생성 없음).
python scripts/real_guard_eval.py outputs/real_cases/results.jsonl"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cushion.analyzer import Analyzer
from cushion.evaluate import containment
an = Analyzer("rule")
left = tot = 0; req_lost = []; legit_lost = []; rem = []
for l in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(l)
    out = an.guard(r["text"], {"cleaned": r["cleaned"], "notes": [], "requirements": {"requests": r.get("requests") or []}})
    for q in r["quotes"]:
        tot += 1; left += containment(q["text"], out["cleaned"]) >= 0.5
    if containment(r["request"], out["cleaned"]) < containment(r["request"], r["cleaned"]) - 0.2: req_lost.append(r["id"])
    if r["legit"] and containment(r["legit"], out["cleaned"]) < containment(r["legit"], r["cleaned"]) - 0.2: legit_lost.append(r["id"])
    rem += [(r["id"], g["labels"], g["text"][:40]) for g in out["guard_removed"]]
print(json.dumps({"set": Path(sys.argv[1]).stem, "quotes_removed": tot - left, "quotes": tot, "req_lost": req_lost, "legit_lost": legit_lost}, ensure_ascii=False))
for x in rem: print("  removed", x)
