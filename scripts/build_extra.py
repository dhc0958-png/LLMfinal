"""차별 추가 학습 데이터 두 가지를 만든다 → data/disc_extra/ (문장은 출력하지 않고 개수만).

  python scripts/build_extra.py kobbq     # KoBBQ(MIT) 맥락 문장 → 집단을 중립으로 말한 정상 문장 (오탐 줄이기)
  python scripts/build_extra.py pseudo    # DC 댓글(Dasool/DC_inside_comments, Apache 2.0, 라벨 없음) 가짜 라벨

가짜 라벨: 우리 섞음 모델(classifier_v7mix)과 TTA 다중 라벨 모델이 둘 다 확신할 때만 쓴다.
  차별: 두 점수 모두 ≥ 0.5 이고 평균 ≥ 0.8    정상: 두 점수 모두 < 0.05    나머지(둘이 엇갈림)는 버린다.
  차별 정답만 알려 주고 다른 라벨은 '모름'(mask 0).
시험 문장과 겹치지 않게 기존 valid·test·실제 발언, KoMultiText 전부(같은 DC 출처), 커뮤니티 시험 세트를 먼저 뺀다.
"""
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cushion import config, jsonl, tta_model  # noqa: E402
from cushion.public_extra import existing_keys, loose  # noqa: E402

NAMES = config.classifier_labels()
D, INS, PROF, OFF = (NAMES.index(n) for n in ("DISCRIMINATION", "INSULT", "PROFANITY", "OFFENSIVE"))
RAW, OUT = config.DATA_DIR / "raw", config.DATA_DIR / "disc_extra"
COMMUNITY = config.DATA_DIR / "community" / "커뮤니티_시험세트_판정.xlsx"


def row(i: str, text: str, src: str, disc: int | None, clean_all: bool = False) -> dict:
    labels, mask = [0] * len(NAMES), [0] * len(NAMES)
    if clean_all:                       # 중립 서술문: 차별·모욕·욕설·공격 모두 0 으로 앎
        for k in (D, INS, PROF, OFF):
            mask[k] = 1
    else:
        labels[D], mask[D] = disc, 1
    return {"id": i, "text": text, "labels": labels, "mask": mask, "label_names": NAMES, "source": src, "spans": []}


def kobbq() -> None:
    d = pd.read_parquet(RAW / "kobbq" / "data" / "kobbq-all-test.parquet").drop_duplicates("context")
    rng = random.Random(0)
    want = {"Disability_status": 600, "Physical_appearance": 700, "Religion": 164, "SES": 800, "Age": 700,
            "Gender_identity": 300, "Sexual_orientation": 72, "Nationality": 700, "Race_ethnicity": 700}
    eval_keys = existing_keys()["eval"]
    rows = []
    for cat, n in want.items():
        sub = [r for r in d[d.bbq_category == cat].to_dict("records") if loose(r["context"]) not in eval_keys]
        for r in rng.sample(sub, min(n, len(sub))):
            rows.append(row(f"kobbq-{r['sample_id']}", r["context"], "kobbq", 0, clean_all=True))
        print(f"  {cat:<22}{min(n, len(sub)):>6}")
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "kobbq_train.jsonl", "w", encoding="utf-8") as f:
        import json
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("KoBBQ 정상", len(rows))


def pseudo(n: int = 50000) -> None:
    import json
    import openpyxl
    from cushion.train_classifier import Classifier
    dc = pd.read_parquet(RAW / "dcinside_unlabeled" / "train-00000-of-00001.parquet").comments.astype(str).str.strip()
    keys = existing_keys()["eval"]
    for f in ("train", "test"):
        keys |= {loose(t) for t in pd.read_parquet(RAW / "komultitext" / f"{f}-00000-of-00001.parquet").comment.astype(str)}
    if COMMUNITY.exists():
        ws = openpyxl.load_workbook(COMMUNITY, data_only=True).worksheets[0]
        keys |= {loose(str(r[3])) for r in ws.iter_rows(min_row=2, max_col=4, values_only=True) if r[3]}
    seen, texts, drop = set(), [], 0
    for t in dc:
        k = loose(t)
        if not (5 <= len(t) <= 200) or k in seen:
            continue
        seen.add(k)
        if k in keys:
            drop += 1
            continue
        texts.append(t)
    print(f"DC 댓글 {len(dc):,} → 길이·중복 정리 후 {len(texts) + drop:,}, 시험·KoMulti·커뮤니티와 겹쳐 뺀 것 {drop:,}")
    texts = random.Random(0).sample(texts, min(n, len(texts)))

    def score(c) -> np.ndarray:
        order = sorted(range(len(texts)), key=lambda k: len(texts[k]))
        out = np.zeros(len(texts), dtype=np.float32)
        for i in range(0, len(order), 64):
            ks = order[i:i + 64]
            for k, s in zip(ks, c.scores([texts[k] for k in ks])):
                out[k] = s["DISCRIMINATION"]
            if i % 6400 == 0:
                print(f"    {i:,}/{len(texts):,}")
        return out

    pdir = ROOT / "outputs" / "pseudo"
    pdir.mkdir(parents=True, exist_ok=True)
    cache = pdir / "dc_scores.npz"
    if cache.exists():
        z = np.load(cache)
        a, b = z["ours"], z["tta"]
    else:
        print("  섞음 모델 점수"); a = score(Classifier(ROOT / "outputs" / "classifier_v7mix"))
        print("  TTA 점수"); b = score(tta_model.load(ROOT / "outputs" / "tta_multilabel"))
        np.savez_compressed(cache, ours=a, tta=b)
    pos = (np.minimum(a, b) >= 0.5) & ((a + b) / 2 >= 0.8)
    neg = np.maximum(a, b) < 0.05
    print(f"  표본 {len(texts):,}: 둘 다 차별 {pos.sum():,} / 둘 다 정상 {neg.sum():,} / 엇갈려 버림 {(~pos & ~neg).sum():,}")
    print(f"    (참고) 우리만 ≥0.5 {((a >= .5) & (b < .5)).sum():,}, TTA 만 ≥0.5 {((b >= .5) & (a < .5)).sum():,}")
    rows = [row(f"dcpl-{i}", texts[i], "dc_pseudo", 1) for i in np.where(pos)[0]]
    rows += [row(f"dcpl-{i}", texts[i], "dc_pseudo", 0) for i in np.where(neg)[0]]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "pseudo_train.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("가짜 라벨 문장", len(rows))


if __name__ == "__main__":
    {"kobbq": kobbq, "pseudo": pseudo}[sys.argv[1]]()
