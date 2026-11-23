"""어려운 오답 찾기 (hard negative mining): 학습용 합성 민원의 '정상 문장'을 분류기로 검사해, 위험하다고 잘못 본 문장을 모은다.

  CUSHION_CLASSIFIER_DIR=outputs/classifier_v5 python scripts/mine_hard_neg.py   → data/phrases/hard_neg_mined.json

- 대상: train·valid split 민원만 (test 668건·처음 보는 표현·실제 발언 시험은 보지 않는다)
  1) 정답 정화문(clean_text)의 문장 — 사람이 보기에 공격이 없는 문장 (정당한 항의 포함)
  2) 원문(text) 중 유해 구간이 하나도 없는 문장 — 단, 말투 라벨(RUDE)만 있는 문장은 제외
- 분류기가 안전장치에서 지우는 라벨(INSULT·DISCRIMINATION·THREAT·INTIMIDATION·PRIVACY·SEXUAL·PROFANITY)을 붙이면 '어려운 오답'
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cushion import config, jsonl  # noqa: E402
from cushion.analyzer import CLASSIFIER_DIR, _sentences  # noqa: E402
from cushion.dataset import split_of  # noqa: E402
from cushion.train_classifier import Classifier  # noqa: E402

DROP = {"INSULT", "DISCRIMINATION", "THREAT", "INTIMIDATION", "PRIVACY", "SEXUAL", "PROFANITY"}


def main() -> None:
    cfg = config.synth()["split"]
    sents: set[str] = set()
    for src in ("toxic.jsonl", "toxic_v3.jsonl", "toxic_v2.jsonl"):
        p = ROOT / "data" / "synth" / src
        if not p.exists():
            continue
        for r in jsonl.read(p):
            if split_of(r["seed_id"], cfg["valid"], cfg["test"]) == "test":
                continue
            for a, b in _sentences(r["clean_text"]):
                s = r["clean_text"][a:b].strip()
                if len(s) >= 8:
                    sents.add(s)
            for a, b in _sentences(r["text"]):
                s = r["text"][a:b].strip()
                if len(s) >= 8 and not any(a <= sp["start"] < b for sp in r["spans"] if sp["label"] != "LEGIT_ESCALATION"):
                    sents.add(s)
    sents = sorted(sents)
    clf = Classifier(CLASSIFIER_DIR, device="cpu")
    mined, by = [], Counter()
    for i in range(0, len(sents), 64):
        batch = sents[i:i + 64]
        for s, ls in zip(batch, clf.labels(batch)):
            bad = set(ls) & DROP
            if bad:
                mined.append({"text": s, "false_labels": sorted(bad)})
                by.update(bad)
        if i % 3200 == 0:
            print(f"  {i}/{len(sents)}  찾은 것 {len(mined)}", flush=True)
    out = ROOT / "data" / "phrases" / "hard_neg_mined.json"
    out.write_text(json.dumps(mined, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"정상 문장 {len(sents)}개 중 잘못 본 것 {len(mined)}개 ({len(mined) / len(sents) * 100:.1f}%) 라벨별 {dict(by)} → {out}")
    for m in mined[:15]:
        print("  ", m["false_labels"], m["text"][:70])


if __name__ == "__main__":
    main()
