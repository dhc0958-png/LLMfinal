"""데모 안전장치(분류기 재검사 + 반말 고치기 + 원문 대조)의 효과를 test 예측 전체로 잰다 (GPU 불필요).

  python scripts/guard_eval.py --pred outputs/cleaner_eval/preds_test_full.jsonl

같은 예측에 안전장치를 적용하기 전/후를 같은 지표로 채점하고, 안전장치가 무엇을 바꿨는지 센다.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cushion import jsonl  # noqa: E402
from cushion.analyzer import Analyzer  # noqa: E402
from cushion.eval_sft import analyze  # noqa: E402
from cushion.evaluate import evaluate, load_gold, parse_prediction  # noqa: E402

KEYS = [("toxic_residual", "유해 잔존율", True), ("req_in_text", "요구 보존율", True),
        ("legit_kept", "정당 항의 보존율", True), ("chrf", "내용 유사도 chrF", False), ("label_f1", "위험 라벨 F1", True)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default="data/synth/toxic.jsonl")
    ap.add_argument("--pred", default="outputs/cleaner_eval/preds_test_full.jsonl")
    ap.add_argument("--out", default="outputs/cleaner_eval/guard_eval.json")
    a = ap.parse_args()

    gold = load_gold(a.gold, "test")
    by_id = {g["id"]: g for g in gold}
    preds = [p for p in jsonl.read(a.pred) if p.get("id") in by_id]
    an = Analyzer("rule")
    if not an.overlay:
        raise SystemExit("outputs/classifier 에 학습한 분류기가 있어야 합니다.")

    guarded, removed_labels, n_removed, n_soft, n_unv_rows, n_unv, n_sent = [], Counter(), 0, 0, 0, 0, 0
    removed_examples = []
    for p in preds:
        d, ok = parse_prediction(p)
        if not ok:
            guarded.append(p)            # JSON 이 깨진 출력은 그대로 (안전장치도 손댈 수 없음)
            continue
        g = by_id[p["id"]]
        out = an.guard(g["text"], {"cleaned": d.get("cleaned") or "", "notes": [], "requirements": d.get("requirements") or {}})
        n_removed += len(out["guard_removed"])
        n_soft += out["softened"]
        n_unv += len(out["unverified"])
        n_unv_rows += bool(out["unverified"])
        n_sent += len(out["cleaned"].split(". ")) if out["cleaned"] else 0
        for r in out["guard_removed"]:
            removed_labels.update(r["labels"])
            if len(removed_examples) < 5:
                removed_examples.append({"id": p["id"], "intensity": g["intensity"], **r})
        guarded.append({"id": p["id"], "output": json.dumps({**d, "cleaned": out["cleaned"]}, ensure_ascii=False)})

    before, after = evaluate(gold, preds), evaluate(gold, guarded)
    print(f"test {len(preds)}건: 안전장치 적용 전 → 후")
    for k, name, pct in KEYS:
        b, f = before["overall"].get(k), after["overall"].get(k)
        fmt = (lambda v: f"{v * 100:5.1f}%") if pct else (lambda v: f"{v:5.1f}")
        print(f"  {name:<14}{fmt(b)} → {fmt(f)}")
    print("  강도별 유해 잔존율 (전 → 후): " + ", ".join(
        f"강도 {k} {before['by_intensity'][k]['toxic_residual'] * 100:.1f}→{after['by_intensity'][k]['toxic_residual'] * 100:.1f}%"
        for k in before["by_intensity"] if "toxic_residual" in before["by_intensity"][k]))
    print(f"  안전장치가 뺀 위험 문장 {n_removed}개 {dict(removed_labels)}, 존댓말로 고친 문장 {n_soft}개")
    print(f"  '원문에서 확인되지 않음' 표시: {n_unv}문장 ({n_unv_rows}건, {n_unv_rows / len(preds) * 100:.1f}%)")
    for e in removed_examples:
        print(f"    - (강도 {e['intensity']}, {e['labels']}) {e['text'][:90]}")
    an_b, an_a = analyze(gold, preds), analyze(gold, guarded)
    print(f"  정당 항의 삭제: {an_b['legit']['dropped']} → {an_a['legit']['dropped']} / {an_b['legit']['total']}개")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"before": before, "after": after, "removed": n_removed,
                                       "removed_labels": dict(removed_labels), "softened": n_soft,
                                       "unverified_sentences": n_unv, "unverified_rows": n_unv_rows,
                                       "examples": removed_examples}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {a.out}")


if __name__ == "__main__":
    main()
