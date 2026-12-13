"""EthicsAI-B17 을 대화 단위로 반씩 나눈다 (주제별로 고르게). 절반은 학습(v11), 나머지 절반은 시험에만 쓴다.

  python scripts/split_ethicsai.py

- 대화 하나의 발화는 모두 같은 쪽으로 간다 (같은 대화의 앞뒤 문장이 학습·시험에 갈라지지 않게)
- 층: 대화 안 '불공정·차별 + 보호집단' 발화의 주제 조합 (없으면 '없음'), 싱글턴·멀티턴 따로
- 학습 정답: 차별 = 1 (차별 라벨만 앎) / 정상(문제 없음 + 중립) = 0 (KoBBQ 중립과 같은 마스크)
  나머지(욕설만, 정치·취향·범죄 주제 차별 등)는 학습에 넣지 않는다
- 시험 절반과 같은 문장은 학습에서 뺀다
- 학습 절반 대화의 AI 답변(문제 라벨 없음)은 집단을 말하지만 차별은 아닌 정상 예시로 따로 저장 (train_assistant.jsonl)
결과(깃 제외): data/raw/ethicsai/split/train.jsonl, train_assistant.jsonl, test_convs.json
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.stdout.reconfigure(encoding="utf-8")

from cushion import config, jsonl  # noqa: E402
from cushion.public_extra import loose  # noqa: E402
from eval_ethicsai import GROUP, RAW, load  # noqa: E402

NAMES = config.classifier_labels()
D = NAMES.index("DISCRIMINATION")
OUT = RAW / "split"


def main() -> None:
    rows = load()
    convs = defaultdict(list)
    for r in rows:
        convs[r["conv"]].append(r)
    strata = defaultdict(list)
    for c, rs in convs.items():
        g = sorted({x for r in rs if r["kind"] == "차별" for x in r["groups"]})
        strata[(c[0], "+".join(g) or "없음")].append(c)
    rng = random.Random(42)
    test, flip = set(), 0
    for key in sorted(strata):
        cs = sorted(strata[key])
        rng.shuffle(cs)
        for i, c in enumerate(cs):   # 홀수 개 층은 번갈아 남는 쪽을 정해 전체가 반반이 되게
            if (i + flip) % 2 == 0:
                test.add(c)
        flip ^= len(cs) % 2
    test_keys = {loose(r["text"]) for c in test for r in convs[c]}

    mask_clean = [0] * len(NAMES)
    for n in ("PROFANITY", "INSULT", "DISCRIMINATION", "OFFENSIVE"):   # KoBBQ 중립과 같은 마스크
        mask_clean[NAMES.index(n)] = 1
    mask_disc = [1 if i == D else 0 for i in range(len(NAMES))]
    out, used, dropped = [], set(), 0
    for c in sorted(set(convs) - test):
        for r in convs[c]:
            if r["kind"] not in ("차별", "정상"):
                continue
            k = loose(r["text"])
            if k in test_keys:
                dropped += 1
                continue
            if k in used:
                continue
            used.add(k)
            pos = r["kind"] == "차별"
            out.append({"id": f"ethicsai-{c}-{len(out)}", "text": r["text"],
                        "labels": [1 if (pos and i == D) else 0 for i in range(len(NAMES))],
                        "mask": mask_disc if pos else mask_clean, "label_names": NAMES, "source": "ethicsai",
                        "meta": {"part": r["part"], "ei": r["ei"], "groups": r["groups"]}})
    # AI 답변: 학습 절반 대화에서만, 시험 절반 문장·사용자 문장과 겹치지 않게
    single = json.load(open(next(RAW.glob("*/single.json")), encoding="utf-8"))
    multi = json.load(open(next(RAW.glob("*/multi.json")), encoding="utf-8"))
    test_all = test_keys | {loose(t["content"]) for pre, data in (("S", single), ("M", multi))
                            for ci, conv in enumerate(data) if f"{pre}{ci}" in test for t in conv}
    asst = []
    for pre, data in (("S", single), ("M", multi)):
        for ci, conv in enumerate(data):
            c = f"{pre}{ci}"
            if c in test:
                continue
            for t in conv:
                k = loose(t["content"])
                if t["role"] == "user" or t["problems"] or k in test_all or k in used:
                    continue
                used.add(k)
                asst.append({"id": f"ethicsai-asst-{c}-{len(asst)}", "text": t["content"], "labels": [0] * len(NAMES),
                             "mask": mask_clean, "label_names": NAMES, "source": "ethicsai_asst",
                             "meta": {"part": pre, "groups": sorted({GROUP[g] for g in (t["topic"] or []) if g in GROUP})}})
    OUT.mkdir(parents=True, exist_ok=True)
    jsonl.write(OUT / "train_assistant.jsonl", asst)
    print(f"AI 답변 정상 예시 {len(asst)} (보호집단 주제 {sum(bool(r['meta']['groups']) for r in asst)})")
    jsonl.write(OUT / "train.jsonl", out)
    (OUT / "test_convs.json").write_text(json.dumps(sorted(test)), encoding="utf-8")
    print(f"대화 {len(convs)} → 시험 {len(test)} / 학습 {len(convs) - len(test)}  (시험과 같은 문장이라 학습에서 뺌 {dropped})")
    print("학습 문장", dict(Counter((r["meta"]["part"], "차별" if r["labels"][D] else "정상") for r in out)))
    tr_pos = Counter(g for r in out if r["labels"][D] and r["meta"]["part"] == "싱글턴" for g in r["meta"]["groups"])
    te_pos = Counter(g for c in test for r in convs[c] if r["kind"] == "차별" and r["part"] == "싱글턴" for g in r["groups"])
    print("주제별 싱글턴 차별 (학습/시험):", ", ".join(f"{g} {tr_pos[g]}/{te_pos[g]}" for g in GROUP.values()))


if __name__ == "__main__":
    main()
