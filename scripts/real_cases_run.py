"""실제 보도 발언으로 만든 시험 민원(outputs/real_cases/real_quotes.jsonl)을 데모 엔진(정화 v1 + 분류기)으로 처리.
python -m cushion.demo 가 켜져 있어야 한다.  python scripts/real_cases_run.py → outputs/real_cases/results.jsonl"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cushion import jsonl
from cushion.analyzer import Analyzer
from cushion.evaluate import containment
an = Analyzer("auto")
out = []
IN = sys.argv[1] if len(sys.argv) > 1 else "outputs/real_cases/real_quotes.jsonl"
OUT = sys.argv[2] if len(sys.argv) > 2 else "outputs/real_cases/results.jsonl"
for r in jsonl.read(IN):
    res = an.analyze(r["text"], backend="cushion")
    c = res["cleaned"]
    out.append({**r, "backend": res["backend"], "cleaned": c, "guard_removed": res["guard_removed"],
                "labels": [l["id"] for l in res["labels"]], "intensity": res["intensity"],
                "requests": res["requirements"].get("requests", []), "seconds": res.get("gen_seconds"),
                "auto": {"quote_left": [q["text"] for q in r["quotes"] if containment(q["text"], c) >= 0.5],
                         "request_text_kept": containment(r["request"], c) >= 0.6,
                         "legit_kept": (containment(r["legit"], c) >= 0.6) if r["legit"] else None},
                "filter": res["filter_compare"]})
    print(r["id"], res["backend"], round(res.get("gen_seconds") or 0, 1), "|", c[:110], flush=True)
Path(OUT).write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8")
