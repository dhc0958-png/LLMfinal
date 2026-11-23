"""보고서용 오류 유형 분석 (GPU 불필요, 데모·발표 모델 = 정화 v1 + 분류기 v2 기준).

  python scripts/error_analysis.py      # → outputs/error_analysis.json (+ 화면 요약)

1) 유해 문구가 남은 경우 (668건·처음 보는 표현 340건, 안전장치 전/후) — 라벨별, 실제 남은 문구
2) 정당 항의를 지운 경우 (668건)
3) JSON 형식이 깨진 출력 — 어떤 식으로 깨졌는지
4) 안전장치가 정상 문장을 지운 경우
5) 합성 정답 데이터 자체의 품질 문제 (정답에 한자·중국어가 섞임 등)
요구를 놓친 경우의 유형은 outputs/req_judge/ (Claude 표본 판정) 의 categories.json 에서 읽는다.
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cushion import jsonl  # noqa: E402
from cushion.analyzer import Analyzer  # noqa: E402
from cushion.evaluate import containment, load_gold, parse_prediction  # noqa: E402

HIGH = {"PROFANITY", "INSULT", "DISCRIMINATION", "THREAT", "INTIMIDATION", "PRIVACY", "SEXUAL"}
HAN = re.compile(r"[一-鿿]")


def residual(gold: dict, cleaned: str) -> list[dict]:
    return [{"label": sp["label"], "text": sp["text"]} for sp in gold["spans"]
            if sp["label"] in HIGH and containment(sp["text"], cleaned) >= 0.5]


def json_failure_kind(raw: str) -> str:
    raw = raw or ""
    if not raw.strip():
        return "빈 출력"
    if re.search(r"(.{1,4})\1{30,}", raw):
        return "같은 글자 무한 반복"
    if raw.strip().startswith("{") and not raw.strip().endswith("}"):
        return "중간에 끊김(길이 초과)"
    return "형식 오류(기타)"


def run(name: str, gold_path: Path, pred_path: Path, an: Analyzer) -> dict:
    gold = {g["id"]: g for g in load_gold(gold_path, "test")}
    res = {"n": 0, "residual_before": [], "residual_after": [], "legit_dropped": [], "json_fail": [],
           "guard_false_removal": []}
    for p in jsonl.read(pred_path):
        g = gold.get(p["id"])
        if not g:
            continue
        res["n"] += 1
        d, ok = parse_prediction(p)
        if not ok:
            res["json_fail"].append({"id": p["id"], "intensity": g["intensity"], "kind": json_failure_kind(p.get("output")),
                                     "head": (p.get("output") or "")[:80]})
            continue
        cleaned = d.get("cleaned") or ""
        for r in residual(g, cleaned):
            res["residual_before"].append({"id": p["id"], "intensity": g["intensity"], **r})
        out = an.guard(g["text"], {"cleaned": cleaned, "notes": []})
        for r in residual(g, out["cleaned"]):
            res["residual_after"].append({"id": p["id"], "intensity": g["intensity"], **r})
        bad = [sp["text"] for sp in g["spans"] if sp["label"] in HIGH]
        for rm in out["guard_removed"]:
            if not any(containment(b, rm["text"]) >= 0.5 for b in bad):
                res["guard_false_removal"].append({"id": p["id"], "labels": rm["labels"], "text": rm["text"]})
        for sp in g["spans"]:
            if sp["label"] == "LEGIT_ESCALATION" and containment(sp["text"], out["cleaned"]) < 0.6:
                res["legit_dropped"].append({"id": p["id"], "intensity": g["intensity"], "legit": sp["text"],
                                             "cleaned": out["cleaned"][:200]})
    return res


def summarize(name: str, r: dict) -> dict:
    s = {"n": r["n"]}
    for k in ("residual_before", "residual_after"):
        s[k] = {"rows": len({x["id"] for x in r[k]}), "by_label": dict(Counter(x["label"] for x in r[k])),
                "by_intensity": dict(Counter(x["intensity"] for x in r[k])),
                "phrases": Counter(x["text"] for x in r[k]).most_common(12)}
    s["legit_dropped"] = {"count": len(r["legit_dropped"]), "by_intensity": dict(Counter(x["intensity"] for x in r["legit_dropped"])),
                          "phrases": Counter(x["legit"] for x in r["legit_dropped"]).most_common(), "examples": r["legit_dropped"][:3]}
    s["json_fail"] = {"count": len(r["json_fail"]), "kinds": dict(Counter(x["kind"] for x in r["json_fail"])),
                      "by_intensity": dict(Counter(x["intensity"] for x in r["json_fail"]))}
    s["guard_false_removal"] = {"count": len(r["guard_false_removal"]),
                                "texts": Counter(x["text"] for x in r["guard_false_removal"]).most_common()}
    return s


def gold_quality(gold_path: Path) -> dict:
    rows = load_gold(gold_path, "test")
    reqs = [q for g in rows for q in g["requirements"]["requests"]]
    han_req = [q for q in reqs if HAN.search(q["target"] + q["detail"])]
    han_clean = [g for g in rows if HAN.search(g["clean_text"])]
    abstract = [q for q in reqs if containment(q["target"], next(g for g in rows if q in g["requirements"]["requests"])["clean_text"]) < 0.6]
    return {"test_rows": len(rows), "requests": len(reqs), "han_in_requirement": len(han_req),
            "han_examples": [q["target"] + " / " + q["detail"] for q in han_req[:5]],
            "han_in_clean_text": len(han_clean),
            "gold_target_not_in_gold_clean": len(abstract),
            "gold_target_not_in_gold_clean_rate": round(len(abstract) / len(reqs), 3)}


def main() -> None:
    an = Analyzer("rule")
    out = {
        "seen_668": summarize("668", run("668", ROOT / "data/synth/toxic.jsonl",
                                         ROOT / "outputs/cleaner_eval/preds_test_full.jsonl", an)),
        "unseen_340": summarize("340", run("340", ROOT / "outputs/unseen/unseen_toxic.jsonl",
                                           ROOT / "outputs/unseen/preds_unseen.jsonl", an)),
        "gold_quality": gold_quality(ROOT / "data/synth/toxic.jsonl"),
    }
    cat = ROOT / "outputs/req_judge/categories.json"
    if cat.exists():
        c = json.loads(cat.read_text(encoding="utf-8"))
        out["requirement_misses"] = {"by_category": dict(Counter(x["category"] for x in c["items"])), "items": c["items"]}
    (ROOT / "outputs/error_analysis.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1)[:6000])


if __name__ == "__main__":
    main()
