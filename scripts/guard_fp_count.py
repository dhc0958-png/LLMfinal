import json, sys
from collections import Counter
from cushion import jsonl
from cushion.analyzer import Analyzer
from cushion.evaluate import load_gold, parse_prediction, containment
gold_path, pred_path = sys.argv[1], sys.argv[2]
gold = {g["id"]: g for g in load_gold(gold_path, "test")}
an = Analyzer("rule")
tp = fp = 0; fps = []; rows_fp = 0; by_int = Counter()
for p in jsonl.read(pred_path):
    g = gold.get(p["id"])
    if not g: continue
    d, ok = parse_prediction(p)
    if not ok: continue
    out = an.guard(g["text"], {"cleaned": d.get("cleaned") or "", "notes": [], "requirements": d.get("requirements") or {}})
    bad = [sp["text"] for sp in g["spans"] if sp["label"] not in ("LEGIT_ESCALATION",)]
    hit_fp = False
    for r in out["guard_removed"]:
        if any(containment(b, r["text"]) >= 0.5 for b in bad): tp += 1
        else:
            fp += 1; hit_fp = True; fps.append((g["intensity"], r["labels"], r["text"][:60]))
    rows_fp += hit_fp
print(json.dumps({"removed_toxic": tp, "removed_clean": fp, "rows_with_clean_removed": rows_fp}, ensure_ascii=False))
for f in fps: print("  FP", f)
