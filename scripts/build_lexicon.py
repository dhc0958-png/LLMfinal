"""공개 혐오표현 데이터에서 '욕설 후보 단어'를 통계적으로 뽑는다 → data/lexicon/profanity_candidates.tsv

  python scripts/build_lexicon.py

방법: 욕설 문장과 깨끗한 문장에 나오는 어절의 문서 빈도를 비교해,
욕설 쪽에 유난히 많이 나오는 어절을 가중 로그 오즈비 z점수(Monroe et al., 2008)로 순위를 매긴다.
  - 욕설 문장  : K-MHaS 'profanity' 라벨, UnSmile '악플/욕설' 라벨, KOLD 대상 없는(untargeted) 공격 표현 구간
  - 깨끗한 문장: K-MHaS 'not_hate_speech', UnSmile 'clean', KOLD 공격적이지 않은 댓글

후보에는 정치인 이름 같은 고유명사나 집단 비하어도 섞이므로, 사람이 검토해서
쓰임새별로 configs/lexicon/ 의 profanity.txt(감탄사)·intensifier.txt(강조 부사)·insult.txt(모욕 명사)에
옮겨 적는다(합성 파이프라인은 이 파일들만 읽는다). 후보 파일 자체는 GitHub에 올리지 않는다.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "lexicon" / "profanity_candidates.tsv"

KMHAS_PROFANITY, KMHAS_CLEAN = 3, 8  # 라벨 번호 (K-MHaS 로딩 스크립트의 클래스 순서)

_EDGE = re.compile(r"^[^\w]+|[^\w]+$")
_TAIL = re.compile(r"[ㅋㅎㅠㅜㄷ]+$")  # 끝에 붙은 웃음·울음 표시


def tokens(text: str) -> set[str]:
    out = set()
    for raw in text.split():
        t = _TAIL.sub("", _EDGE.sub("", raw))
        if 1 <= len(t) <= 8 and not t.isdigit():
            out.add(t)
    return out


def load_kmhas() -> tuple[list[str], list[str]]:
    pos, neg = [], []
    for split in ("train", "valid", "test"):
        path = RAW / "kmhas" / "data" / f"kmhas_{split}.txt"
        with open(path, encoding="utf-8") as f:
            next(f)  # 헤더
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 2:
                    continue
                try:
                    labels = {int(x) for x in parts[1].split(",")}
                except ValueError:
                    continue
                if KMHAS_PROFANITY in labels:
                    pos.append(parts[0])
                elif labels == {KMHAS_CLEAN}:
                    neg.append(parts[0])
    return pos, neg


def load_unsmile() -> tuple[list[str], list[str]]:
    pos, neg = [], []
    for split in ("train", "valid"):
        path = RAW / "unsmile" / f"unsmile_{split}_v1.0.tsv"
        with open(path, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                if row.get("악플/욕설") == "1":
                    pos.append(row["문장"])
                elif row.get("clean") == "1":
                    neg.append(row["문장"])
    return pos, neg


def load_kold() -> tuple[list[str], list[str], Counter]:
    rows = json.loads((RAW / "kold" / "data" / "kold_v1.json").read_text(encoding="utf-8"))
    pos, neg = [], []
    targets = Counter()
    for r in rows:
        targets[str(r.get("TGT"))] += 1
        if r.get("OFF") and r.get("TGT") == "untargeted" and r.get("OFF_span"):
            pos.append(r["OFF_span"])
        elif r.get("OFF") is False:
            neg.append(r["comment"])
    return pos, neg, targets


def weighted_log_odds(pos: Counter, neg: Counter, alpha: float = 0.01) -> dict[str, float]:
    vocab = set(pos) | set(neg)
    n_pos, n_neg = sum(pos.values()), sum(neg.values())
    a0 = alpha * len(vocab)
    z = {}
    for w in vocab:
        yi, yj = pos[w], neg[w]
        li = math.log((yi + alpha) / (n_pos + a0 - yi - alpha))
        lj = math.log((yj + alpha) / (n_neg + a0 - yj - alpha))
        z[w] = (li - lj) / math.sqrt(1 / (yi + alpha) + 1 / (yj + alpha))
    return z


def main(top: int, min_df: int) -> None:
    pos_docs, neg_docs = [], []
    for name, (p, n) in {"K-MHaS": load_kmhas(), "UnSmile": load_unsmile()}.items():
        print(f"{name:8s} 욕설 {len(p):>6}  깨끗 {len(n):>6}")
        pos_docs += p
        neg_docs += n
    kp, kn, targets = load_kold()
    print(f"{'KOLD':8s} 욕설 {len(kp):>6}  깨끗 {len(kn):>6}   (TGT 분포 {dict(targets)})")
    pos_docs += kp
    neg_docs += kn

    pos, neg = Counter(), Counter()
    for d in pos_docs:
        pos.update(tokens(d))
    for d in neg_docs:
        neg.update(tokens(d))
    z = weighted_log_odds(pos, neg)

    ranked = sorted((w for w in z if pos[w] >= min_df), key=lambda w: -z[w])[:top]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["token", "z", "profane_docs", "clean_docs"])
        for t in ranked:
            w.writerow([t, f"{z[t]:.2f}", pos[t], neg[t]])
    print(f"\n후보 {len(ranked)}개 → {OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=400)
    ap.add_argument("--min-df", type=int, default=10)
    args = ap.parse_args()
    main(args.top, args.min_df)
