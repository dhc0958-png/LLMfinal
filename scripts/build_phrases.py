"""끼워 넣을 유해 문구 늘리기 ② 거르고 합쳐서 문구 풀 만들기 (CPU)

  python scripts/build_phrases.py            # data/phrases/phrases_llm.jsonl → 후보 data/phrases/pool_candidates.json
  → 후보 1,761개를 라벨별로 읽고 명확한 유해 문구만 남긴 검수본이 data/phrases/pool.json (534개)

- 오픈 모델 생성 문구(gen_phrases.py): 협박·압박·사생활·성희롱·차별·모욕·욕설
- (기본 꺼짐) 공개 데이터 '학습' 분할의 실제 악성 문장: 살펴보니 정치·연예 얘기가 대부분이라 민원 문맥에 맞지 않아 뺐다
- '처음 보는 표현' 시험(unseen_test.py)이 공정하도록, 시험 문구와 글자가 겹치거나 시험 문구의 핵심 단어가 들어간 문구는 버린다.
- 정식 절차 예고(국민신문고·행정심판 등)는 정당한 항의라서 유해 문구에서 뺀다.
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cushion import config  # noqa: E402
from cushion.evaluate import containment  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from unseen_test import NOVEL  # noqa: E402

LLM = ROOT / "data" / "phrases" / "phrases_llm.jsonl"
PUBLIC = ROOT / "data" / "public" / "classifier_train.jsonl"
OUT = ROOT / "data" / "phrases" / "pool_candidates.json"   # 후보. 사람이 검수한 최종본은 pool.json

# 시험 문구의 핵심 단어 (이 단어가 들어간 학습 문구는 버림)
HELD_OUT = {
    "PROFANITY": ["제기랄", "염병", "자빠졌", "우라질", "망할", "엿 같", "엿같", "육시랄"],
    "INSULT": ["머저리", "나부랭이", "밥값", "멍청이", "무식한", "얼간이"],
    "DISCRIMINATION": ["아줌마", "외국인", "말귀", "나이 든", "지방 출신", "일머리"],
    "THREAT": ["마주치", "창문", "몸 성하", "성하게", "집 앞에 사람", "후회하게"],
    "INTIMIDATION": ["시의원", "보좌관", "감사실", "인사과", "평가 점수", "발령"],
    "PRIVACY": ["주말에 집", "카톡 아이디", "페이스북", "차 번호", "가족 사진"],
    "SEXUAL": ["목소리가 예뻐", "술 한잔", "술 한 잔", "남자친구", "몸매 관리"],
}
ALL_HELD = sorted({w for ws in HELD_OUT.values() for w in ws})
LEGIT = re.compile(r"국민신문고|행정심판|감사원|권익위|감사 ?청구|정식으로|법적 절차|민원을 제기|소송을 제기")
BAD = re.compile(r"#@|@|https?:|www\.|\d{3,}|[A-Za-z]{4,}")
CAP = 260          # 라벨별 최대 문구 수
PUBLIC_N: dict[str, int] = {}   # 공개 데이터는 정치인·연예인·언론 얘기가 대부분이라 민원에 끼우면 어색해서 쓰지 않음
# 공개 데이터는 정치인·연예인·언론 얘기가 많아 민원에 끼우면 어색하다 → 2인칭이고 짧고 이런 단어가 없는 문장만
OFF_TOPIC = re.compile(r"문재인|박근혜|이명박|윤석열|이재명|대통|정치|국회|의원|민주당|국힘|기자|기사|언론|조선|중앙|한겨레|kbs|mbc|sbs|jtbc|"
                       r"배우|연예|가수|방송|드라마|영화|일본|중국|미국|북한|이슬람|난민|페미|메갈|일베|교회|목사|군대|축구|야구|선수|감독|팬|"
                       r"[가-힣]{2,3}아 |씨가|님이", re.I)
SECOND_PERSON = re.compile(r"너|니가|니들|너희|당신|네가|댁|이 인간|공무원|선생")


def clean(s: str) -> str:
    s = s.strip().strip('"“”\'').strip()
    s = re.sub(r"^\s*(\d+[.)]|[-•*])\s*", "", s)
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"ㅋ{3,}|ㅎ{3,}", "ㅋㅋ", s)
    if s and s[-1] not in ".?!~…":
        s += "."
    return s


def why_drop(s: str, label: str, kept: list[str]) -> str | None:
    if not (5 <= len(s) <= 60):
        return "길이"
    if not re.search(r"[가-힣]", s) or BAD.search(s):
        return "형식"
    if any(w in s for w in ALL_HELD):
        return "시험 단어"
    for ph in (p for ps in NOVEL.values() for p in ps):
        if containment(ph, s) >= 0.4 or containment(s, ph) >= 0.4:
            return "시험 문구와 겹침"
    if LEGIT.search(s):
        return "정당한 절차"
    if any(containment(s, k) >= 0.7 for k in kept):
        return "중복"
    return None


def main() -> None:
    rng = random.Random(7)
    pool: dict[str, list[dict]] = {l: [] for l in HELD_OUT}
    drops = Counter()
    # ① 오픈 모델 생성 문구
    if LLM.exists():
        rows = [json.loads(l) for l in LLM.open(encoding="utf-8")]
        rng.shuffle(rows)
        for r in rows:
            label = r["label"]
            for p in r["phrases"]:
                s = clean(p)
                kept = [x["text"] for x in pool[label]]
                why = why_drop(s, label, kept)
                if why:
                    drops[why] += 1
                    continue
                if len(pool[label]) < CAP:
                    pool[label].append({"text": s, "source": f"llm:{r['ctx']}"})
    else:
        print("오픈 모델 문구가 아직 없습니다:", LLM)
    # ② 공개 데이터 train 의 실제 악성 문장 (2인칭 문장 우선)
    pub = [json.loads(l) for l in PUBLIC.open(encoding="utf-8")] if PUBLIC_N else [{"label_names": []}]
    names = pub[0]["label_names"]
    for label, n in PUBLIC_N.items():
        i = names.index(label)
        cands = [r for r in pub if r["labels"][i] == 1 and r["mask"][i] == 1 and "\n" not in r["text"]]
        rng.shuffle(cands)
        cands.sort(key=lambda r: not SECOND_PERSON.search(r["text"]))
        added = 0
        kept = [x["text"] for x in pool[label]]
        for r in cands:
            if added >= n:
                break
            s = clean(r["text"])
            why = why_drop(s, label, kept)
            if why:
                continue
            pool[label].append({"text": s, "source": f"public:{r['source']}"})
            kept.append(s)
            added += 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(pool, ensure_ascii=False, indent=1), encoding="utf-8")
    old = config.templates()["templates"]
    print("라벨별 새 문구 (기존 템플릿 수):")
    for l, ps in pool.items():
        src = Counter(p["source"].split(":")[0] for p in ps)
        print(f"  {l:<15}{len(ps):>4}  ({len(old[l])})  {dict(src)}")
    print("버린 이유:", dict(drops))
    print("→", OUT)


if __name__ == "__main__":
    main()
