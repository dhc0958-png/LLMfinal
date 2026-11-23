"""분류기 v4 용 '문장 단위' 합성 학습 데이터 만들기 (train·valid 만, test 는 건드리지 않음).

  python scripts/build_sent_data.py     # → data/train_sent/classifier_{train,valid}.jsonl

왜: 분류기는 민원 '전체'로 학습했지만 안전장치·탐지율 시험은 '문장 하나'에 쓴다. 문장 하나에 든 새 표현은
민원 전체 학습에서 신호가 약해(합성 5천 줄 vs 공개 32만 줄) 놓쳤다(v3 분류기 시도에서 확인).
그래서 합성 민원(v2 템플릿 문구판 + v3 문구 풀판)을 문장으로 잘라, 문장마다 그 안에 시작하는 유해 구간의 라벨을 붙인다.
  - 깨끗한 문장, 정당한 항의(국민신문고·감사 청구 등) 문장은 음성 → 정당 항의를 압박으로 잘못 잡지 않게 하는 반례
  - RUDE(말투)는 문장 단위로 알 수 없으니 mask 0, 구간 위치 없이 민원 라벨만 있는 경우도 그 라벨은 mask 0
  - OFFENSIVE = 문장에 고위험 라벨이 하나라도 있으면 1
  - train/valid 는 원래 민원 split 이 아니라 '문장 글자' 해시로 나눈다(약 80/20) → 같은 문장이 양쪽에 들어가지 않아,
    valid 로 고르는 임계값이 '처음 보는 문장' 기준이 된다
"""
from __future__ import annotations

import sys
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cushion import config, jsonl  # noqa: E402
from cushion.analyzer import _sentences  # noqa: E402
from cushion.dataset import split_of  # noqa: E402

SOURCES = [ROOT / "data" / "synth" / n for n in ("toxic.jsonl", "toxic_v3.jsonl", "toxic_v2.jsonl")
           if (ROOT / "data" / "synth" / n).exists()]
OUT = ROOT / "data" / "train_sent"


def main() -> None:
    split_cfg = config.synth()["split"]
    labels = config.toxicity_labels()          # 8개 (RUDE 포함)
    cls_labels = config.classifier_labels()    # 8개 + OFFENSIVE
    high = set(config.high_severity_labels())
    rows: dict[str, dict[str, dict]] = {"train": {}, "valid": {}}
    conflicts = Counter()
    for src in SOURCES:
        for r in jsonl.read(src):
            if split_of(r["seed_id"], split_cfg["valid"], split_cfg["test"]) == "test":
                continue
            spans = [s for s in r["spans"] if s["label"] in labels]
            located = {s["label"] for s in spans}
            for a, b in _sentences(r["text"]):
                text = r["text"][a:b].strip()
                if len(text) < 4:
                    continue
                here = {s["label"] for s in spans if a <= s["start"] < b}
                split = "valid" if int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16) % 5 == 0 else "train"
                lab, mask = [], []
                for l in labels:
                    if l == "RUDE" or (l in r["labels"] and l not in located):
                        lab.append(0); mask.append(0)        # 문장 단위로는 모름
                    else:
                        lab.append(int(l in here)); mask.append(1)
                off_known = all(m for l, m in zip(labels, mask) if l in high)
                lab.append(int(bool(high & here)))
                mask.append(1 if (high & here or off_known) else 0)
                prev = rows[split].get(text)
                if prev is not None:
                    if prev["labels"] != lab:
                        conflicts[split] += 1
                        # 두 판 라벨이 다르면 둘 다 아는 칸만 남기고, 값이 다른 칸은 mask 0
                        prev["mask"] = [int(pm and m and pl == nl) for pm, m, pl, nl in
                                        zip(prev["mask"], mask, prev["labels"], lab)]
                    continue
                rows[split][text] = {"id": f"{r['id']}-s{a}", "text": text, "labels": lab, "mask": mask,
                                     "label_names": cls_labels, "source": "synthetic", "granularity": "sentence",
                                     "intensity": r["intensity"]}
    # v4: 위험해 보이는 단어가 든 정당한 요청 문장 (분류기 음성 예시, data/phrases/hard_neg_v4.json)
    hn = ROOT / "data" / "phrases" / "hard_neg_v4.json"
    if hn.exists():
        for text in json.loads(hn.read_text(encoding="utf-8")):
            split = "valid" if int(hashlib.md5(text.encode("utf-8")).hexdigest(), 16) % 5 == 0 else "train"
            lab = [0] * len(cls_labels)
            mask = [0 if l == "RUDE" else 1 for l in labels] + [1]
            rows[split].setdefault(text, {"id": f"hardneg-{hashlib.md5(text.encode('utf-8')).hexdigest()[:8]}", "text": text,
                                          "labels": lab, "mask": mask, "label_names": cls_labels, "source": "synthetic",
                                          "granularity": "sentence", "intensity": 0})
    OUT.mkdir(parents=True, exist_ok=True)
    for split, d in rows.items():
        n = jsonl.write(OUT / f"classifier_{split}.jsonl", d.values())
        pos = Counter(cls_labels[i] for r in d.values() for i, v in enumerate(r["labels"]) if v and r["mask"][i])
        neg = sum(1 for r in d.values() if not any(v for v in r["labels"]))
        print(f"{split}: 문장 {n}개 (라벨 없음 {neg}, 판끼리 라벨 다름 {conflicts[split]}) 양성 {dict(pos)}")


if __name__ == "__main__":
    main()
