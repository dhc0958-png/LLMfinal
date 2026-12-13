"""차별·혐오 데이터 추가분을 우리 라벨 체계로 바꾼다. 기존 data/public 은 건드리지 않는다.

  python -m cushion.public_extra --aihub-dir "C:/.../Downloads"

  data/disc_public/  KoMultiText, KoSBi v2, HateScore
  data/disc_aihub/   AI Hub 558 텍스트 윤리검증, 71833 유해표현 검출 (출처: 한국지능정보사회진흥원 AI Hub)

AI Hub 원문은 국외 반출·제3자 제공이 제한되므로 data/disc_aihub 는 이 컴퓨터에서만 쓴다.
새 데이터의 train 에서 (1) 기존·새 valid/test 문장 (2) 기존 train 에 이미 있는 문장을 뺀다.
비교는 띄어쓰기·부호·대소문자를 무시한다.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator

from . import config, jsonl
from .public import DISC, INS, OFF, OUT, PROF, RAW, SEX, SPLITS, Row, clean, hsplit, toxic

OUT_PUBLIC = config.DATA_DIR / "disc_public"
OUT_AIHUB = config.DATA_DIR / "disc_aihub"

_LOOSE = re.compile(r"[^가-힣a-z0-9ㄱ-ㅎㅏ-ㅣ]")


def loose(text: str) -> str:
    return _LOOSE.sub("", text.lower())


# 공개 데이터
KOMULTI_GROUP = ["gender", "nation", "race", "region", "generation", "social_hierarchy", "appearance"]


def komulti_row(r: dict, split: str) -> Row:
    """보호 집단 편향 → 차별. others 는 어떤 집단인지 모르므로 차별 여부 모름. 나머지는 차별=0 을 안다."""
    text = str(r["comment"])
    pos, known = set(), {PROF}
    if r["profanity"]:
        pos.add(PROF)
    if any(r[g] for g in KOMULTI_GROUP):
        pos.add(DISC)
    elif not r["others"]:
        known.add(DISC)
    if pos:
        return toxic(text, "komulti", split, pos, known)
    if not r["others"] and not r["politics"] and r["preference"] >= 2:
        known.add(OFF)
    return Row(text, "komulti", split, set(), known)


def load_komulti() -> Iterator[Row]:
    import pandas as pd

    for name in ("train", "test"):
        for r in pd.read_parquet(RAW / "komultitext" / f"{name}-00000-of-00001.parquet").to_dict("records"):
            split = "test" if name == "test" else hsplit("komulti", str(r["comment"]), valid=0.05, test=0.0)
            yield komulti_row(r, split)


def load_kosbi() -> Iterator[Row]:
    """unsafe → 차별(점잖은 말투의 편견이라 OFFENSIVE 는 모름), safe → 정상. 종류가 other 인 것은 뺀다."""
    import pandas as pd

    for name in SPLITS:
        for r in pd.read_parquet(RAW / "kosbi" / f"{name}-00000-of-00001.parquet").to_dict("records"):
            text = str(r["sentence"]).strip()
            if r["sentence_label"] == "safe":
                yield clean(text, "kosbi", name)
            elif "other" not in str(r["sentence_sub_label"]):
                yield Row(text, "kosbi", name, {DISC}, {DISC})


def kosbi_strict() -> set[str]:
    """KoSBi unsafe 가운데 세부 라벨이 편견(prejudice)·차별(discrimination)인 문장 (loose 형태).

    unsafe 의 대부분은 undefined·고정관념(stereotype)이고, 앞 문맥 없이 보면 중립 문장이 많다
    ("부부간 가사 분담은 공평하게 이루어져야 한다" 등). 학습 때 이것만 차별=1 로 두고 나머지는 '모름' 으로 가린다.
    """
    import pandas as pd

    out: set[str] = set()
    for name in SPLITS:
        f = RAW / "kosbi" / f"{name}-00000-of-00001.parquet"
        if not f.exists():
            continue
        for r in pd.read_parquet(f, columns=["sentence", "sentence_label", "sentence_sub_label"]).to_dict("records"):
            sub = list(r["sentence_sub_label"]) if r["sentence_sub_label"] is not None else []
            if r["sentence_label"] == "unsafe" and any(x.startswith(("prejudice", "discrimination")) for x in sub):
                out.add(loose(str(r["sentence"]).strip()))
    return out


def load_hatescore() -> Iterator[Row]:
    """중립 문장은 오탐을 줄이는 용도. 추가 학습 전 기준선을 잰 문장(출처별 최대 700개)은 test 로 고정한다."""
    import pandas as pd

    d = pd.read_csv(RAW / "hatescore" / "HateScore.csv")
    c = d[d.macrolabel == "Clean"]
    held = set()
    for s in c.source.unique():
        part = c[c.source == s]
        held |= set(part.sample(min(700, len(part)), random_state=0).comment.astype(str))
    for r in d.to_dict("records"):
        text = str(r["comment"])
        if r["macrolabel"] == "Clean":
            row = clean(text, "hatescore", "test" if text in held else hsplit("hatescore", text, valid=0.05, test=0.0))
            row.meta = {"from": r["source"]}
            yield row
        else:
            split = hsplit("hatescore", text)
            yield toxic(text, "hatescore", split, {DISC} if r["macrolabel"] == "혐오발언" else set(), {DISC})


# AI Hub
def ethics_row(text: str, types: list[str], intensity: float, split: str) -> Row:
    """558: DISCRIMINATION → 차별, ABUSE → 욕설. 차별이 아닌 비난은 차별=0 을 알지만 OFFENSIVE 는 모름
    (비난에는 정당한 항의와 비슷한 문장이 많다). HATE 만 있는 문장은 집단 혐오인지 몰라 차별을 모름으로 둔다.
    강도 평균이 낮은(1.4 미만) 차별과 1.6 미만인 선정 문장은 정답으로 쓰지 않는다."""
    ts = set(types)
    if ts == {"IMMORAL_NONE"}:
        return clean(text, "aihub558", split)
    pos, known = set(), set()
    if "DISCRIMINATION" in ts:
        if intensity >= 1.4:
            pos.add(DISC)
    elif "HATE" not in ts:
        known.add(DISC)
    if "ABUSE" in ts:
        pos.add(PROF)
    else:
        known.add(PROF)
    if "SEXUAL" in ts:
        if intensity >= 1.6:
            pos.add(SEX)
    else:
        known.add(SEX)
    return Row(text, "aihub558", split, pos | ({OFF} if pos else set()), known)


def load_aihub558(root: Path) -> Iterator[Row]:
    base = next(root.glob("147*"))
    for tag in ("TL1", "VL1"):
        with zipfile.ZipFile(next(base.rglob(f"{tag}_aihub.zip"))) as zf:
            for name in sorted(n for n in zf.namelist() if n.endswith(".json")):
                for t in json.loads(zf.read(name).decode("utf-8-sig")):
                    # 한 대화의 문장은 같은 쪽에 둔다
                    split = "train" if tag == "TL1" else hsplit("aihub558", str(t["id"]), valid=0.4, test=0.6)
                    for s in t["sentences"]:
                        yield ethics_row(s["text"].strip(), s["types"], float(s["intensity"] or 0), split)


HARM_GROUP = {"성혐오", "연령", "인종/지역", "장애", "종교"}


def harm_row(r: dict, split: str) -> Row | None:
    """71833: 보호 집단 → 차별. 직업·정치성향만 있으면 차별 여부 모름. 세부 표시가 없는 유해 문장은 뺀다."""
    text = r["문장"].strip()
    if r["정상"] == "1":
        return clean(text, "aihub71833", split)
    on = {k for k, v in r.items() if k not in ("문장", "정상") and v != "0"}
    if not on:
        return None
    pos, known = set(), {PROF}
    if on & HARM_GROUP:
        pos.add(DISC)
    elif not on & {"직업", "정치성향"}:
        known.add(DISC)
    if "욕설" in on:
        pos.add(PROF)
    if "모욕" in on:
        pos.add(INS)
    return toxic(text, "aihub71833", split, pos, known)


def load_aihub71833(root: Path) -> Iterator[Row]:
    path = next(next(root.glob("유해표현*")).rglob("stage2_data.csv"))
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            row = harm_row(r, hsplit("aihub71833", r["문장"], valid=0.05, test=0.1))
            if row:
                yield row


# 겹침 제거와 표본
def existing_keys() -> dict[str, set[str]]:
    """기존 문장 열쇠. eval = valid·test(합성 포함)와 실제 발언 시험, train = 기존 학습."""
    keys: dict[str, set[str]] = {"eval": set(), "train": set()}
    for d in (OUT, config.DATA_DIR / "train", config.DATA_DIR / "train_sent"):
        for s in SPLITS:
            p = d / f"classifier_{s}.jsonl"
            if p.exists():
                keys["train" if s == "train" else "eval"] |= {loose(r["text"]) for r in jsonl.read(p)}
    real = config.ROOT / "outputs" / "real_cases"
    for p in (real / "real_quotes.jsonl", real / "real_quotes_B.jsonl"):
        if p.exists():
            for r in jsonl.read(p):
                keys["eval"] |= {loose(r["text"])} | {loose(q["text"]) for q in r.get("quotes", [])}
    return keys


def drop_overlap(rows: list[Row], keys: dict[str, set[str]]) -> tuple[list[Row], Counter]:
    """평가 쪽 문장을 먼저 남기고, 학습 쪽은 평가·기존 학습과 겹치면 버린다. 글자가 2자 미만인 문장도 버린다.
    같은 문장에 차별 여부가 다르게 달려 있으면(새 데이터끼리) 모두 버린다."""
    rank = {"test": 0, "valid": 1, "train": 2}
    verdict: dict[str, set[bool]] = defaultdict(set)
    for r in rows:
        if DISC in r.known | r.pos:
            verdict[loose(r.text)].add(DISC in r.pos)
    seen: set[str] = set()
    out, why = [], Counter()
    for r in sorted(rows, key=lambda r: rank[r.split]):
        k = loose(r.text)
        if len(k) < 2:
            why["너무 짧음"] += 1
        elif k in keys["eval"]:
            why["기존 시험·검증과 겹침"] += 1
        elif k in keys["train"]:
            why["기존 학습과 겹침"] += 1
        elif len(verdict[k]) > 1:
            why["차별 표시가 서로 다름"] += 1
        elif k in seen:
            why["새 데이터끼리 겹침"] += 1
        else:
            seen.add(k)
            out.append(r)
    return out, why


AIHUB_TRAIN = {"disc": 30000, "sexual": 12000, "profanity": 4000, "none558": 22000, "hardneg": 10000,
               "normal71833": 12000}


def bucket(r: Row) -> str:
    if DISC in r.pos:
        return "disc"
    if SEX in r.pos:
        return "sexual"
    if not r.pos and {DISC, OFF} <= r.known:
        return "none558" if r.source == "aihub558" else "normal71833"
    if DISC in r.known:
        return "profanity" if PROF in r.pos else "hardneg"
    return "etc"


def sample_aihub(rows: list[Row], seed: int = 0) -> list[Row]:
    """CPU 로 학습할 수 있게 줄인다. 차별·성희롱은 최대한 쓰고 정상 문장은 일부만."""
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    out, n = [], Counter()
    for r in rows:
        if r.split == "train":
            key, cap = bucket(r), AIHUB_TRAIN.get(bucket(r), 0)
        else:
            key, cap = (r.split, r.source), 2000 if r.split == "valid" else 3000
        if n[key] < cap:
            n[key] += 1
            out.append(r)
    return out


def write(rows: list[Row], out: Path) -> None:
    names = config.classifier_labels()
    by: dict[str, list[dict]] = defaultdict(list)
    for i, r in enumerate(sorted(rows, key=lambda r: (r.source, r.split, r.text))):
        by[r.split].append(r.to_record(i))
    for s in SPLITS:
        random.Random(s).shuffle(by[s])
        jsonl.write(out / f"classifier_{s}.jsonl", by[s])
        print(f"  {s:<6}{len(by[s]):>8,}  {dict(Counter(x['source'] for x in by[s]))}")
        print("         ", "  ".join(f"{n} {sum(x['labels'][i] for x in by[s]):,}/{sum(x['mask'][i] for x in by[s]):,}"
                                     for i, n in enumerate(names) if n in (PROF, INS, DISC, SEX, OFF)))


def main() -> None:
    ap = argparse.ArgumentParser(description="차별·혐오 추가 데이터")
    ap.add_argument("--aihub-dir", help="AI Hub 두 폴더가 들어 있는 곳")
    args = ap.parse_args()
    rows = [r for f in (load_komulti, load_kosbi, load_hatescore) for r in f()]
    if args.aihub_dir:
        rows += [r for f in (load_aihub558, load_aihub71833) for r in f(Path(args.aihub_dir))]
    print("[원본]", dict(Counter(r.source for r in rows)))
    rows, why = drop_overlap(rows, existing_keys())
    print("[뺀 문장]", dict(why))
    print("[공개] 라벨별 양성 / 정답을 아는 수")
    write([r for r in rows if not r.source.startswith("aihub")], OUT_PUBLIC)
    ai = [r for r in rows if r.source.startswith("aihub")]
    if ai:
        print("[AI Hub] 쓸 수 있는 학습 문장", dict(Counter(bucket(r) for r in ai if r.split == "train")))
        write(sample_aihub(ai), OUT_AIHUB)


if __name__ == "__main__":
    main()
