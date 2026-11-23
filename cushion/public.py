"""공개 데이터셋을 우리 라벨 체계로 통합한다.

  python -m cushion.public                # → data/public/classifier_*.jsonl, detox_*.jsonl
  python -m cushion.public --include-kda  # K/DA 사용 신청 폼을 낸 뒤에만

[분류기용] 데이터셋마다 표시한 라벨이 달라서, 행마다 mask 로 '이 라벨은 정답을 안다/모른다'를 기록한다.
  학습 때 mask=0 인 라벨은 손실 계산에서 빼므로, 모르는 라벨을 0(무해)으로 잘못 가르치지 않는다.
[정화 보조용] 유해 ↔ 중립 문장 쌍(KOTOX, K/DA)과 반말·말투 → 존댓말 쌍(SmileStyle)을 SFT 보조 과제로 만든다.

라벨 매핑 근거는 각 loader 의 주석 참고. RUDE(무례)는 공개 데이터에 없어서 합성 데이터로만 배운다.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from . import config, jsonl
from .dataset import split_of

RAW = config.DATA_DIR / "raw"
OUT = config.DATA_DIR / "public"

OFF, PROF, INS, DISC, SEX = "OFFENSIVE", "PROFANITY", "INSULT", "DISCRIMINATION", "SEXUAL"
SPLITS = ("train", "valid", "test")
SPLIT_RANK = {"test": 0, "valid": 1, "train": 2}  # 같은 문장이 여러 split 에 있으면 평가 쪽을 남긴다

csv.field_size_limit(10**8)


def all_toxic() -> set[str]:
    """RUDE 를 뺀 모든 라벨. 깨끗한 문장은 이 라벨들이 전부 0 이라고 '안다'."""
    return set(config.high_severity_labels()) | {OFF}


@dataclass
class Row:
    text: str
    source: str
    split: str
    pos: set[str] = field(default_factory=set)
    known: set[str] = field(default_factory=set)
    spans: list[dict] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def to_record(self, idx: int) -> dict:
        names = config.classifier_labels()
        known = self.known | self.pos
        return {
            "id": f"{self.source}-{idx}",
            "text": self.text,
            "labels": [int(l in self.pos) for l in names],
            "mask": [int(l in known) for l in names],
            "label_names": names,
            "source": self.source,
            "spans": self.spans,
            **({"meta": self.meta} if self.meta else {}),
        }


def clean(text: str, source: str, split: str) -> Row:
    return Row(text, source, split, set(), all_toxic())


def toxic(text: str, source: str, split: str, pos: set[str], extra_known: set[str] = frozenset(), **kw) -> Row:
    pos = set(pos) | {OFF}
    return Row(text, source, split, pos, pos | set(extra_known), **kw)


def hsplit(source: str, text: str, valid: float = 0.1, test: float = 0.1) -> str:
    return split_of(f"{source}:{text}", valid, test)


# 분류기용 loader
KMHAS_GROUP = {0, 1, 4, 5, 6, 7}  # origin, physical, age, gender, race, religion → 차별


def load_kmhas() -> Iterator[Row]:
    """K-MHaS: 3=profanity → 욕설, 출신·외모·나이·성별·인종·종교 → 차별, 2=politics 는 OFFENSIVE 만 (차별 여부 모름)."""
    for split, name in (("train", "train"), ("valid", "valid"), ("test", "test")):
        with open(RAW / "kmhas" / "data" / f"kmhas_{name}.txt", encoding="utf-8") as f:
            next(f)
            for line in f:
                parts = line.rstrip("\n").split("\t")
                try:
                    labels = {int(x) for x in parts[1].split(",")}
                except (IndexError, ValueError):
                    continue
                text = parts[0].strip()
                if labels == {8}:
                    yield clean(text, "kmhas", split)
                    continue
                pos, known = set(), {PROF}
                if 3 in labels:
                    pos.add(PROF)
                if labels & KMHAS_GROUP:
                    pos.add(DISC)
                elif 2 not in labels:
                    known.add(DISC)
                yield toxic(text, "kmhas", split, pos, known)


UNSMILE_GROUP = ["여성/가족", "남성", "성소수자", "인종/국적", "연령", "지역", "종교", "기타 혐오"]


def load_unsmile() -> Iterator[Row]:
    """UnSmile: 집단 혐오 열 → 차별, 악플/욕설 → OFFENSIVE, 악플이면서 개인지칭 → 모욕. valid 는 test 로 쓴다."""
    for name in ("train", "valid"):
        with open(RAW / "unsmile" / f"unsmile_{name}_v1.0.tsv", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                text = (r.get("문장") or "").strip()
                split = "test" if name == "valid" else hsplit("unsmile", text, valid=0.1, test=0.0)
                if r.get("clean") == "1":
                    yield clean(text, "unsmile", split)
                    continue
                pos = set()
                if any(r.get(c) == "1" for c in UNSMILE_GROUP):
                    pos.add(DISC)
                if r.get("악플/욕설") == "1" and r.get("개인지칭") == "1":
                    pos.add(INS)
                yield toxic(text, "unsmile", split, pos, {DISC})


def load_kold() -> Iterator[Row]:
    """KOLD: 대상이 개인 → 모욕, 집단 → 차별, 대상 없음 → 욕설. 공격 표현 위치(OFF_span)를 span 으로 남긴다."""
    rows = json.loads((RAW / "kold" / "data" / "kold_v1.json").read_text(encoding="utf-8"))
    tgt_map = {"individual": INS, "group": DISC, "untargeted": PROF}
    for r in rows:
        text = (r.get("comment") or "").strip()
        split = hsplit("kold", text)
        if r.get("OFF") is False:
            yield clean(text, "kold", split)
            continue
        if not r.get("OFF"):
            continue
        pos = {tgt_map[r["TGT"]]} if r.get("TGT") in tgt_map else set()
        spans = []
        span_text = (r.get("OFF_span") or "").strip()
        if span_text and (start := text.find(span_text)) >= 0:
            spans.append({"start": start, "end": start + len(span_text), "label": OFF})
        yield toxic(text, "kold", split, pos, spans=spans)


KHATERS_PROTECTED = {"gender", "age", "region_race", "religion", "disabled"}
DOMAIN_JOBS = {"public_official", "educator"}  # 우리 도메인(공무원·교사)과 직접 관련


def load_khaters() -> Iterator[Row]:
    """K-HATERS: offensive/L1/L2 → OFFENSIVE. 대상이 개인·직업 → 모욕, 보호 집단 + hate → 차별.
    'offensive' 등급은 정의상 보호 집단 혐오가 아니므로 차별=0 을 안다. 공격 근거 span 을 남긴다."""
    for split, name in (("train", "train_v2"), ("valid", "val_v2"), ("test", "test_v2")):
        with open(RAW / "khaters_hf" / f"{name}.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                text = r["text"]  # 근거 span 위치가 원문 기준이라 strip 하지 않는다
                if r["label"] == "normal":
                    yield clean(text, "khaters", split)
                    continue
                targets = set(r.get("target_label") or [])
                pos, known = set(), set()
                if targets & {"individual", "job"}:
                    pos.add(INS)
                if r["label"] in ("L1_hate", "L2_hate") and targets & KHATERS_PROTECTED:
                    pos.add(DISC)
                if r["label"] == "offensive":
                    known.add(DISC)
                spans = [{"start": s, "end": e, "label": OFF} for s, e in (r.get("offensiveness_rationale") or [])
                         if 0 <= s < e <= len(text)]
                jobs = {t.get("fine") for t in (r.get("target") or []) if t.get("category") == "job"}
                meta = {"domain_job": sorted(jobs & DOMAIN_JOBS)} if jobs & DOMAIN_JOBS else {}
                yield toxic(text, "khaters", split, pos, known, spans=spans, meta=meta)


def load_beep() -> Iterator[Row]:
    """BEEP!: offensive/hate → OFFENSIVE, 성별·기타 편향 → 차별. dev 는 test 로 쓴다."""
    for name in ("train", "dev"):
        with open(RAW / "beep" / "labeled" / f"{name}.tsv", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                text = (r.get("comments") or "").strip()
                split = "test" if name == "dev" else hsplit("beep", text, valid=0.1, test=0.0)
                if r.get("hate") == "none":
                    yield clean(text, "beep", split)
                    continue
                pos = {DISC} if r.get("bias") in ("gender", "others") else set()
                yield toxic(text, "beep", split, pos, {DISC})


def load_apeach() -> Iterator[Row]:
    """APEACH: 평가용으로 만든 데이터라 전부 test. Spoiled + 성희롱 주제 → 성희롱, 그 외 주제 → 차별."""
    with open(RAW / "apeach" / "APEACH" / "test.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            text = (r.get("text") or "").strip()
            if r.get("class") == "Default":
                yield clean(text, "apeach", "test")
                continue
            topic = r.get("text_topic_eng", "")
            yield toxic(text, "apeach", "test", {SEX} if topic == "Sexual harassment" else {DISC},
                        meta={"topic": topic})


def load_curse() -> Iterator[Row]:
    """욕설 감지 데이터: 1 → OFFENSIVE (욕설 외 비하도 섞여 있어 세부 라벨은 모름)."""
    with open(RAW / "curse" / "dataset.txt", encoding="utf-8") as f:
        for line in f:
            text, _, label = line.rstrip("\n").rpartition("|")
            text = text.strip()
            if label not in ("0", "1") or not text:
                continue
            split = hsplit("curse", text)
            yield clean(text, "curse", split) if label == "0" else toxic(text, "curse", split, set())


def load_malicious() -> Iterator[Row]:
    """악성댓글 데이터: 라벨이 거꾸로(0 = 악성, 1 = 정상). BEEP!·욕설 데이터와 겹치는 문장은 중복 제거에서 빠진다."""
    with open(RAW / "malicious" / "Dataset.csv", encoding="utf-8-sig") as f:
        next(f)
        for line in f:
            text, _, label = line.rstrip("\n").rpartition("\t")
            label = label.strip().strip('"')
            text = text.strip().strip('"').strip()
            if label not in ("0", "1") or not text:
                continue
            split = hsplit("malicious", text)
            yield toxic(text, "malicious", split, set()) if label == "0" else clean(text, "malicious", split)


def load_kotox_cls() -> Iterator[Row]:
    """KOTOX 분류: 'ㅅ.ㅂ' 처럼 일부러 비튼(난독화) 표현. 탐지기가 우회 표현에 속지 않게 하는 용도."""
    for split, name in (("train", "train"), ("valid", "valid"), ("test", "test")):
        with open(RAW / "kotox_cls_hf" / "data" / "total" / f"{name}.csv", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                text = (r.get("text") or "").strip()
                if r.get("label") == "1":
                    yield toxic(text, "kotox", split, set())
                elif r.get("label") == "0":
                    yield clean(text, "kotox", split)


LOADERS = {
    "kmhas": load_kmhas, "unsmile": load_unsmile, "kold": load_kold, "khaters": load_khaters,
    "beep": load_beep, "apeach": load_apeach, "curse": load_curse, "malicious": load_malicious,
    "kotox": load_kotox_cls,
}


# 정화 보조 과제(SFT)용 문장 쌍
DETOX_SYSTEM = "다음 문장에서 욕설·비하·공격적 표현을 걷어내고, 뜻은 그대로 둔 채 중립적인 문장으로 다시 쓰세요."
POLITE_SYSTEM = "다음 문장을 뜻은 그대로 두고 정중한 존댓말로 다시 쓰세요."
SMILE_STYLES = ["informal", "chat", "choding", "joongding", "azae", "halbae", "halmae"]


def _pair(system: str, src: str, tgt: str, source: str, split: str) -> dict:
    return {
        "source": source, "split": split,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": src},
                     {"role": "assistant", "content": tgt}],
    }


def load_kotox_pairs() -> Iterator[dict]:
    """KOTOX: 유해 → 중립, 난독화된 유해 → 중립."""
    for split, name in (("train", "train"), ("valid", "valid"), ("test", "test")):
        with open(RAW / "kotox_hf" / "data" / "total" / f"{name}.csv", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                neutral = (r.get("neutral") or "").strip()
                for col in ("toxic", "toxic_obfuscated_texts"):
                    src = (r.get(col) or "").strip()
                    if src and neutral and src != neutral:
                        yield _pair(DETOX_SYSTEM, src, neutral, "kotox", split)


def load_smilestyle_pairs(rng: random.Random) -> Iterator[dict]:
    """SmileStyle: 반말 + 무작위 말투 하나 → 존댓말 (행마다 2쌍, 문체만 다른 같은 내용이라 순화 연습용)."""
    with open(RAW / "smilestyle" / "smilestyle_dataset.tsv", encoding="utf-8", newline="") as f:
        for i, r in enumerate(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)):
            formal = (r.get("formal") or "").strip()
            if not formal:
                continue
            split = split_of(f"smilestyle:{i}", 0.1, 0.1)
            for style in ("informal", rng.choice(SMILE_STYLES[1:])):
                src = (r.get(style) or "").strip()
                if src and src != formal:
                    yield _pair(POLITE_SYSTEM, src, formal, f"smilestyle-{style}", split)


def load_kda_pairs() -> Iterator[dict]:
    """K/DA: 암시적 유해 → 중립. 저자들의 사용 신청 폼을 낸 뒤에만 --include-kda 로 쓴다."""
    with open(RAW / "kda" / "dataset" / "kda_ko.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            neutral, implicit = (r.get("neutral") or "").strip(), (r.get("implicit") or "").strip()
            if neutral and implicit:
                yield _pair(DETOX_SYSTEM, implicit, neutral, "kda", split_of(f"kda:{neutral}", 0.1, 0.1))


# 통합
_WS = re.compile(r"\s+")


def norm(text: str) -> str:
    return _WS.sub(" ", text).strip()


def dedupe(rows: list[Row]) -> tuple[list[Row], int]:
    """같은 문장은 하나만 남긴다. 여러 split 에 걸치면 test > valid > train 순으로 남겨 평가 유출을 막는다."""
    best: dict[str, Row] = {}
    for r in rows:
        key = norm(r.text)
        if len(key) < 2:
            continue
        cur = best.get(key)
        if cur is None or SPLIT_RANK[r.split] < SPLIT_RANK[cur.split]:
            best[key] = r
    return list(best.values()), len(rows) - len(best)


def build(include_kda: bool = False, sources: list[str] | None = None) -> dict:
    rows: list[Row] = []
    per_source = Counter()
    for name in sources or LOADERS:
        got = list(LOADERS[name]())
        per_source[name] = len(got)
        rows += got
    rows, n_dup = dedupe(rows)

    names = config.classifier_labels()
    by_split: dict[str, list[dict]] = defaultdict(list)
    stats = {s: Counter() for s in SPLITS}
    for i, r in enumerate(sorted(rows, key=lambda r: (r.source, r.split, norm(r.text)))):
        rec = r.to_record(i)
        by_split[r.split].append(rec)
        st = stats[r.split]
        st["rows"] += 1
        for n, y, m in zip(names, rec["labels"], rec["mask"]):
            st[f"{n}+"] += y
            st[f"{n}?"] += 1 - m
        st["domain_job"] += bool(rec.get("meta", {}).get("domain_job"))
        st["with_spans"] += bool(rec["spans"])
    for s in SPLITS:
        rng = random.Random(s)
        rng.shuffle(by_split[s])
        jsonl.write(OUT / f"classifier_{s}.jsonl", by_split[s])

    pairs = list(load_kotox_pairs()) + list(load_smilestyle_pairs(random.Random(0)))
    if include_kda:
        pairs += list(load_kda_pairs())
    pair_counts = Counter()
    for s in SPLITS:
        chunk = [p for p in pairs if p["split"] == s]
        random.Random(s).shuffle(chunk)
        jsonl.write(OUT / f"detox_{s}.jsonl", chunk)
        for p in chunk:
            pair_counts[(s, p["source"].split("-")[0])] += 1
    return {"per_source": per_source, "duplicates": n_dup, "stats": stats, "pairs": pair_counts}


def report(result: dict) -> str:
    names = config.classifier_labels()
    lines = ["[원본 행 수]"]
    lines += [f"  {k:<10} {v:>8,}" for k, v in result["per_source"].most_common()]
    lines.append(f"  중복 제거 {result['duplicates']:,}건")
    lines.append("\n[분류기 데이터] 양성 수 (라벨을 모르는 행 수)")
    lines.append("  " + f"{'':<16}" + "".join(f"{s:>20}" for s in SPLITS))
    lines.append("  " + f"{'전체 행':<16}" + "".join(f"{result['stats'][s]['rows']:>20,}" for s in SPLITS))
    for n in names:
        cells = "".join(f"{st[n + '+']:>9,} ({st[n + '?']:>7,})" for st in (result["stats"][s] for s in SPLITS))
        lines.append(f"  {n:<16}{cells}")
    lines.append("  " + f"{'공무원·교사 대상':<14}" + "".join(f"{result['stats'][s]['domain_job']:>20,}" for s in SPLITS))
    lines.append("  " + f"{'위치(span) 있음':<14}" + "".join(f"{result['stats'][s]['with_spans']:>20,}" for s in SPLITS))
    lines.append("\n[정화 보조 문장 쌍]")
    for (s, src), n in sorted(result["pairs"].items()):
        lines.append(f"  {s:<6} {src:<12} {n:>7,}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="공개 데이터셋 통합")
    ap.add_argument("--include-kda", action="store_true", help="K/DA 사용 신청 폼을 낸 경우에만")
    args = ap.parse_args()
    result = build(include_kda=args.include_kda)
    print(report(result))
    print(f"\n→ {OUT}")


if __name__ == "__main__":
    main()
