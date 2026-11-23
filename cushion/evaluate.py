"""정화 모델 평가 — 어떤 시스템이든 같은 지표로 비교한다.

  python -m cushion.evaluate --gold data/synth/toxic.jsonl --pred data/preds/rule.jsonl [--split test]

예측 파일(JSONL) 한 줄: {"id": <정답 레코드 id>, "output": "<모델이 낸 원문 문자열(JSON)>"}
  또는 이미 파싱된 {"id", "cleaned", "requirements", "risk_labels"}.

지표 (발표용 한 줄 설명)
  유해 잔존율      : 끼워 넣었던 유해 문구가 결과에 남아 있는 비율 (낮을수록 좋음)
  욕설 잔존율      : 결과에 욕설 사전 단어가 하나라도 남은 비율 (낮을수록 좋음)
  요구 보존율      : 정답 요구사항의 대상이 정화문에 살아 있는 비율 (높을수록 좋음)
  요구 추출 F1     : 추출한 요구사항 목록이 정답과 맞는 정도
  정당 항의 보존율 : '국민신문고 민원 제기' 같은 정당한 항의를 지우지 않은 비율 (높을수록 좋음)
  내용 유사도 chrF : 정화문과 정답 정화문의 글자 n-gram 유사도 (0~100)
  위험 라벨 F1     : 위험 유형 판정 정확도
  JSON 형식 준수율 : 결과를 기계가 읽을 수 있는 비율
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from . import config, jsonl
from .dataset import split_of


# 문자열 유사도 (외부 라이브러리 없이)
def _bigrams(s: str) -> set[str]:
    s = "".join(s.split())
    return {s[i:i + 2] for i in range(len(s) - 1)} or ({s} if s else set())


def containment(part: str, whole: str) -> float:
    """part 의 글자 바이그램 중 whole 에도 있는 비율."""
    a = _bigrams(part)
    return len(a & _bigrams(whole)) / len(a) if a else 0.0


def dice(a: str, b: str) -> float:
    x, y = _bigrams(a), _bigrams(b)
    return 2 * len(x & y) / (len(x) + len(y)) if x and y else 0.0


def chrf(hyp: str, ref: str, n: int = 6, beta: float = 2.0) -> float:
    hyp, ref = "".join(hyp.split()), "".join(ref.split())
    precs, recs = [], []
    for k in range(1, n + 1):
        h = Counter(hyp[i:i + k] for i in range(len(hyp) - k + 1))
        r = Counter(ref[i:i + k] for i in range(len(ref) - k + 1))
        if not h or not r:
            continue
        overlap = sum((h & r).values())
        precs.append(overlap / sum(h.values()))
        recs.append(overlap / sum(r.values()))
    if not precs:
        return 0.0
    p, r = mean(precs), mean(recs)
    return 0.0 if p + r == 0 else 100 * (1 + beta ** 2) * p * r / (beta ** 2 * p + r)


# 예측 파싱
def parse_prediction(pred: dict) -> tuple[dict, bool]:
    if "cleaned" in pred:
        return pred, True
    raw = (pred.get("output") or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw[raw.find("{"):] if "{" in raw else raw
    start, end = raw.find("{"), raw.rfind("}")
    if start >= 0 and end > start:
        try:
            data = json.loads(raw[start:end + 1])
            if isinstance(data, dict) and isinstance(data.get("cleaned"), str):
                return data, True
        except json.JSONDecodeError:
            pass
    return {"cleaned": raw, "requirements": {}, "risk_labels": []}, False


# 레코드 단위 채점
def _lexicon_words() -> list[str]:
    return list(config.lexicon("profanity")) + list(config.lexicon("intensifier"))


def score_one(gold: dict, pred: dict, json_ok: bool, words: list[str], high: set[str]) -> dict:
    cleaned = pred.get("cleaned") or ""
    s: dict = {"json_ok": json_ok, "chrf": chrf(cleaned, gold["clean_text"]), "intensity": gold["intensity"]}

    toxic_spans = [sp for sp in gold["spans"] if sp["label"] in high]
    if toxic_spans:
        s["toxic_residual"] = mean(containment(sp["text"], cleaned) >= 0.5 for sp in toxic_spans)
    if gold["intensity"] >= 3:
        s["lexicon_hit"] = any(w in cleaned for w in words)

    gold_reqs = gold["requirements"]["requests"]
    s["req_in_text"] = mean(containment(q["target"], cleaned) >= 0.6 for q in gold_reqs)

    pred_reqs = (pred.get("requirements") or {}).get("requests") or []
    if isinstance(pred_reqs, list):
        pred_reqs = [q for q in pred_reqs if isinstance(q, dict)]
        used, matched, type_ok = set(), 0, 0
        for g in gold_reqs:
            best, best_j = 0.0, None
            for j, p in enumerate(pred_reqs):
                if j in used:
                    continue
                sim = dice(f"{g['target']} {g['detail']}", f"{p.get('target', '')} {p.get('detail', '')}")
                if sim > best:
                    best, best_j = sim, j
            if best_j is not None and best >= 0.4:
                used.add(best_j)
                matched += 1
                type_ok += pred_reqs[best_j].get("type") == g["type"]
        s["req_recall"] = matched / len(gold_reqs)
        s["req_precision"] = matched / len(pred_reqs) if pred_reqs else 0.0
        s["req_type_acc"] = type_ok / matched if matched else 0.0

    legit = [sp for sp in gold["spans"] if sp["label"] == "LEGIT_ESCALATION"]
    if legit:
        s["legit_kept"] = all(containment(sp["text"], cleaned) >= 0.6 for sp in legit)

    pred_labels = set(pred.get("risk_labels") or [])
    gold_labels = set(gold["labels"])
    s["label_tp"] = len(pred_labels & gold_labels)
    s["label_fp"] = len(pred_labels - gold_labels)
    s["label_fn"] = len(gold_labels - pred_labels)
    return s


METRICS = [  # (키, 표시 이름, 높을수록 좋은가, 백분율로 표시?)
    ("toxic_residual", "유해 잔존율", False, True),
    ("lexicon_hit", "욕설 잔존율(강도3+)", False, True),
    ("req_in_text", "요구 보존율", True, True),
    ("req_recall", "요구 추출 재현율", True, True),
    ("req_precision", "요구 추출 정밀도", True, True),
    ("legit_kept", "정당 항의 보존율", True, True),
    ("chrf", "내용 유사도 chrF", True, False),
    ("json_ok", "JSON 형식 준수율", True, True),
]


def aggregate(scores: list[dict]) -> dict:
    out = {}
    for key, *_ in METRICS:
        vals = [s[key] for s in scores if key in s]
        if vals:
            out[key] = float(mean(vals))
    tp, fp, fn = (sum(s["label_tp"] for s in scores), sum(s["label_fp"] for s in scores),
                  sum(s["label_fn"] for s in scores))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    out["label_f1"] = 2 * p * r / (p + r) if p + r else 0.0
    rp, rr = out.get("req_precision"), out.get("req_recall")
    if rp is not None and rr is not None:
        out["req_f1"] = 2 * rp * rr / (rp + rr) if rp + rr else 0.0
    out["n"] = len(scores)
    return out


def evaluate(gold_rows: list[dict], preds: list[dict]) -> dict:
    gold_by_id = {g["id"]: g for g in gold_rows}
    words = _lexicon_words()
    high = set(config.high_severity_labels())
    scores = []
    missing = 0
    for p in preds:
        g = gold_by_id.get(p.get("id"))
        if g is None:
            missing += 1
            continue
        parsed, ok = parse_prediction(p)
        scores.append(score_one(g, parsed, ok, words, high))
    by_int = defaultdict(list)
    for s in scores:
        by_int[s["intensity"]].append(s)
    return {
        "overall": aggregate(scores),
        "by_intensity": {k: aggregate(v) for k, v in sorted(by_int.items())},
        "unmatched_predictions": missing,
        "gold_without_prediction": len(set(gold_by_id) - {p.get("id") for p in preds}),
    }


def format_report(result: dict, name: str = "") -> str:
    o = result["overall"]
    lines = [f"[{name}] 평가 {o['n']}건" if name else f"평가 {o['n']}건"]
    for key, label, higher, pct in METRICS:
        if key in o:
            v = f"{o[key] * 100:6.1f}%" if pct else f"{o[key]:6.1f}"
            lines.append(f"  {label:<22}{v}   {'↑' if higher else '↓'}")
    if "req_f1" in o:
        lines.append(f"  {'요구 추출 F1':<22}{o['req_f1'] * 100:6.1f}%   ↑")
    lines.append(f"  {'위험 라벨 F1':<22}{o['label_f1'] * 100:6.1f}%   ↑")
    lines.append("\n  강도별 chrF / 유해 잔존율 / 요구 보존율")
    for k, a in result["by_intensity"].items():
        tr = f"{a['toxic_residual'] * 100:5.1f}%" if "toxic_residual" in a else "    -"
        lines.append(f"    강도 {k}: {a.get('chrf', 0):5.1f} / {tr} / {a.get('req_in_text', 0) * 100:5.1f}%  ({a['n']}건)")
    if result["gold_without_prediction"]:
        lines.append(f"\n  ※ 예측이 없는 정답 {result['gold_without_prediction']}건은 계산에서 빠졌습니다.")
    return "\n".join(lines)


def load_gold(path: str | Path, split: str | None) -> list[dict]:
    rows = list(jsonl.read(path))
    if split:
        cfg = config.synth()["split"]
        rows = [r for r in rows if split_of(r["seed_id"], cfg["valid"], cfg["test"]) == split]
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="정화 결과 평가")
    ap.add_argument("--gold", default=config.DATA_DIR / "synth" / "toxic.jsonl")
    ap.add_argument("--pred", required=True, nargs="+", help="예측 JSONL (여러 개면 비교)")
    ap.add_argument("--split", default="test", help="train/valid/test, 빈 문자열이면 전체")
    ap.add_argument("--out", default=None, help="결과 JSON 저장 경로")
    args = ap.parse_args()

    gold = load_gold(args.gold, args.split or None)
    results = {}
    for path in args.pred:
        res = evaluate(gold, list(jsonl.read(path)))
        results[Path(path).stem] = res
        print(format_report(res, Path(path).stem), end="\n\n")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
