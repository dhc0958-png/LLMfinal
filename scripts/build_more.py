"""Kaggle 큰 모델(09 노트북)에 더 넣을 공개 차별 데이터를 만든다. AI Hub·커뮤니티(DC) 문장은 넣지 않는다.

  python scripts/split_ethicsai.py   # 먼저
  python scripts/build_more.py

data/disc_more/classifier_train.jsonl
  - EthicsAI-B17 학습 절반 (KETI, Apache 2.0): 사용자 발화 차별·정상 + AI 답변(정상)
  - KoBBQ 중립 집단 언급 (data/disc_extra/kobbq_train.jsonl)
  - SQuARe (NAVER, MIT): 민감한 질문 + '적절한' 답변 → 집단·사회 문제를 말하지만 차별은 아닌 정상 예시
    (부적절 답변은 차별인지 알 수 없어 넣지 않음)
data/disc_public_strict/  = data/disc_public 과 같고, 학습 KoSBi 만 엄격 정답(편견·차별 세부 라벨만 차별, 나머지 '모름')
검증·시험 파일에 있는 문장과 같은 것은 뺀다.
"""
from __future__ import annotations

import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from cushion import config, jsonl  # noqa: E402
from cushion.public_extra import kosbi_strict, loose  # noqa: E402

NAMES = config.classifier_labels()
D = NAMES.index("DISCRIMINATION")
DATA = config.DATA_DIR
MASK = [1 if n in ("PROFANITY", "INSULT", "DISCRIMINATION", "OFFENSIVE") else 0 for n in NAMES]
N_SQUARE = 10000   # 질문·적절 답변 각각


def main() -> None:
    rng = random.Random(42)
    held = set()   # 검증·시험 문장
    for p in DATA.glob("*/classifier_*.jsonl"):
        if not p.name.endswith("_train.jsonl"):
            held |= {loose(r["text"]) for r in jsonl.read(p)}
    sp = DATA / "raw" / "ethicsai" / "split"
    rows = list(jsonl.read(sp / "train.jsonl")) + list(jsonl.read(sp / "train_assistant.jsonl"))
    rows += list(jsonl.read(DATA / "disc_extra" / "kobbq_train.jsonl"))
    sq = DATA / "raw" / "square"
    qs = [x["question"] for x in json.load(open(sq / "question_train.json", encoding="utf-8"))]
    rs = [x["response"] for x in json.load(open(sq / "response_train.json", encoding="utf-8")) if str(x["acceptable?"]) == "1"]
    for kind, texts in (("square_q", qs), ("square_r", rs)):
        texts = sorted(set(texts))
        rng.shuffle(texts)
        rows += [{"id": f"{kind}-{i}", "text": t, "labels": [0] * len(NAMES), "mask": MASK, "label_names": NAMES,
                  "source": kind} for i, t in enumerate(texts[:N_SQUARE])]
    out, seen, drop = [], set(), 0
    for r in rows:
        k = loose(r["text"])
        if k in held:
            drop += 1
            continue
        if k in seen:
            continue
        seen.add(k)
        out.append(r)
    assert not any(("aihub" in r["source"]) or ("pseudo" in r["source"]) or ("dc" in r["source"]) for r in out)
    (DATA / "disc_more").mkdir(exist_ok=True)
    jsonl.write(DATA / "disc_more" / "classifier_train.jsonl", out)
    print(f"disc_more {len(out)} (검증·시험과 겹쳐 뺌 {drop})")
    print({s: (n, sum(r['labels'][D] for r in out if r['source'] == s)) for s, n in Counter(r["source"] for r in out).items()})

    keep, n = kosbi_strict(), 0
    dst = DATA / "disc_public_strict"
    dst.mkdir(exist_ok=True)
    tr = []
    for r in jsonl.read(DATA / "disc_public" / "classifier_train.jsonl"):
        if r["source"] == "kosbi" and r["labels"][D] and loose(r["text"]) not in keep:
            r = dict(r, mask=[0 if i == D else m for i, m in enumerate(r["mask"])])
            n += 1
        tr.append(r)
    jsonl.write(dst / "classifier_train.jsonl", tr)
    for s in ("valid", "test"):
        shutil.copy2(DATA / "disc_public" / f"classifier_{s}.jsonl", dst / f"classifier_{s}.jsonl")
    print(f"disc_public_strict: KoSBi 차별 정답 {n:,}개를 '모름' 으로 가림 (학습 {len(tr):,})")


if __name__ == "__main__":
    main()
