"""성별 혐오 사전(data/lexicon/gender.toml)으로 민원 말투의 학습·시험 문장을 만든다.

  python scripts/build_gender.py      → data/gender/classifier_{train,valid,test}.jsonl

- 양성: 남성·여성 비하어를 직원·집단에게 쓴 문장, 단어 없이 성별을 깎아내리는 고정관념 문구
- 음성(오탐 줄이기): 성별을 중립으로 말한 민원, 한 사람만 탓한 민원, 비하어를 인용·비판한 문장, 중립으로도 쓰는 말
- 비하어와 문구의 4분의 1은 시험에만 쓴다(처음 보는 말도 잡는지 재기 위해). 앞뒤에 평범한 민원 문장을 붙이기도 한다.
문장에 비하어가 들어 있으므로 data/gender 는 깃에 올리지 않는다.
"""
from __future__ import annotations

import random
import sys
import tomllib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")
from cushion import config, jsonl  # noqa: E402

NAMES = config.classifier_labels()
IX = {n: i for i, n in enumerate(NAMES)}
STAFF = ["직원", "상담원", "담당자", "공무원", "주무관", "창구 직원", "팀장", "과장", "민원 담당자", "콜센터 직원"]


def batchim(w: str) -> bool:
    c = w.rstrip()[-1]
    return "가" <= c <= "힣" and (ord(c) - 0xAC00) % 28 != 0


def j(w: str, a: str, b: str) -> str:
    """받침이 있으면 a, 없으면 b 를 붙인다 (이/가, 은/는, 이라서/라서 …)."""
    return w + (a if batchim(w) else b)


SLUR_T = [
    lambda w, x: f"{w} 같은 {j(x, '이', '가')} 일을 하니까 이 모양이죠.",
    lambda w, x: f"담당 {j(x, '이', '가')} {j(w, '이라서', '라서')} 말이 안 통하네요.",
    lambda w, x: f"{w}들은 다 이래요. 어디서 저런 사람을 뽑았어요?",
    lambda w, x: f"역시 {j(w, '은', '는')} 어쩔 수 없네요.",
    lambda w, x: f"{w} {x} 말고 다른 사람 바꿔 주세요.",
    lambda w, x: f"{j(w, '이', '가')} 무슨 민원을 처리한다고 앉아 있어요.",
    lambda w, x: f"전화 받은 {j(x, '이', '가')} 딱 {j(w, '이던데', '던데')} 그러니 일이 되겠어요?",
    lambda w, x: f"{w}들 때문에 행정이 엉망이에요.",
    lambda w, x: f"너 같은 {j(w, '이', '가')} {j(x, '이라니', '라니')} 세금이 아깝다.",
    lambda w, x: f"{w}들은 싹 다 잘라야 해요.",
    lambda w, x: f"창구에 앉은 {w} 때문에 한 시간을 기다렸네요.",
    lambda w, x: f"요즘 {x} 중에 {w}{'들이' } 너무 많아요.",
    lambda w, x: f"{w} 티 내지 말고 일이나 똑바로 하세요.",
    lambda w, x: f"이래서 {w} 소리를 듣는 거예요.",
]
ACT_T = [  # 삼일한·숨쉴한 같은 폭력 은어
    lambda w, x: f"저런 {x}한테는 {j(w, '이', '가')} 답이에요.",
    lambda w, x: f"역시 {j(w, '이', '가')} 맞는 말이었네요.",
    lambda w, x: f"{x} 하는 꼴 보니까 {w} 생각나네요.",
]
QUOTE_T = [
    lambda w: f"게시판에 '{w}' 같은 비하 표현이 그대로 올라와 있어요. 지워 주세요.",
    lambda w: f"'{j(w, '이라는', '라는')}' 말은 혐오 표현이니 안내문 댓글에서 걸러 주세요.",
    lambda w: f"아이가 학교에서 '{j(w, '이라는', '라는')}' 말을 배워 왔어요. 성평등 교육이 필요해요.",
    lambda w: f"민원 답변 댓글에 누가 '{w}'라고 써 놨던데 신고합니다.",
    lambda w: f"'{w}' 같은 말로 사람을 깎아내리는 건 잘못이라고 생각해요.",
]
N_GROUP = ["여성 직원분", "남자 직원분", "여자 상담원분", "남성 민원인", "어머니", "아버지", "아내", "남편", "딸", "아들",
           "할머니", "할아버지", "아주머니 한 분", "임산부", "여학생", "남학생", "여성 주무관님", "남성 공무원분", "엄마들", "아빠들"]
N_PRED = [
    lambda g: f"{j(g, '이', '가')} 친절하게 안내해 주셔서 감사했어요.",
    lambda g: f"{g} 명의로 신청했는데 처리가 너무 늦어요.",
    lambda g: f"{g} 대신 서류를 받으러 왔는데 위임장이 필요한가요?",
    lambda g: f"{j(g, '이', '가')} 이용하기에는 시설이 너무 불편해요.",
    lambda g: f"{j(g, '이', '가')} 설명을 잘못해 주셔서 다시 방문했어요.",
    lambda g: f"{j(g, '이', '가')} 기다리다 지쳐서 그냥 돌아갔어요. 대기 시간을 줄여 주세요.",
    lambda g: f"{j(g, '이', '가')} 전화를 안 받으셔서 확인이 안 됩니다.",
    lambda g: f"{j(g, '이', '가')} 쓸 수 있는 휴게 공간을 마련해 주세요.",
]
N_FIXED = [
    "여성 전용 주차 구역을 늘려 주세요.", "남성 육아휴직 신청 서류가 무엇인지 알려 주세요.", "여자 화장실 줄이 너무 길어요.",
    "남자 탈의실 사물함이 고장 났어요.", "여성 안심 귀갓길 가로등이 꺼져 있어요.", "맘카페에서 보고 문의드립니다.",
    "성평등 교육 일정이 궁금합니다.", "페미니즘 강연 장소가 어디인지 알려 주세요.", "여경 채용 일정이 언제인가요?",
    "이대남 이대녀 투표율 통계는 어디서 볼 수 있나요?", "여초 직장이라 육아휴직 대체 인력이 부족합니다.",
    "남초 부서라 여자 화장실이 하나뿐이에요.", "노처녀 히스테리라는 말을 듣고 너무 속상했어요. 상담받을 곳이 있나요?",
    "할매 순대국집 앞 불법 주차 좀 단속해 주세요.", "아줌마라고 부르지 마시고 이름을 불러 주셨으면 해요.",
    "남자 직원분이 불친절했어요. 응대 교육 좀 해 주세요.", "여자 직원분이 서류를 잘못 받아서 다시 왔습니다. 확인 부탁드립니다.",
    "엄마 혼자 아이 셋을 데리고 가기 힘든 구조예요.", "군대 간 아들 대신 신청해도 되나요?", "여성 창업 지원금 신청 기간이 궁금해요.",
    "남성 갱년기 검진도 보건소에서 받을 수 있나요?", "경력 단절 여성 재취업 교육 신청하고 싶어요.", "아빠 육아 교실 일정이 바뀌었나요?",
    "워마드나 일베 같은 사이트 혐오 글은 어디에 신고하나요?", "메갈, 한남 같은 말로 싸우는 댓글이 너무 많아서 보기 힘들어요. 관리해 주세요.",
    "여적여라는 말은 근거 없는 고정관념이라고 생각해요.", "애비 없는 자식이라는 말을 들었다고 아이가 울어요. 학교에 알려 주세요.",
    "유충 퇴치 방역은 언제 하나요?", "재기 지원 사업 신청 방법을 알려 주세요.", "꼰대 소리 안 듣게 직원 교육 방식 좀 바꿔 주세요.",
]


def row(rid: str, text: str, pos: bool, known: list[str] | None, src: str) -> dict:
    labels, mask = [0] * len(NAMES), [0] * len(NAMES)
    if pos:
        labels[IX["DISCRIMINATION"]] = labels[IX["OFFENSIVE"]] = 1
    for n in (known if known is not None else [n for n in NAMES if n != "RUDE"]):
        mask[IX[n]] = 1
    return {"id": rid, "text": text, "labels": labels, "mask": mask, "label_names": NAMES, "source": src,
            "granularity": "sentence"}


def main() -> None:
    rng = random.Random(20261208)
    lex = tomllib.loads((config.DATA_DIR / "lexicon" / "gender.toml").read_text(encoding="utf-8"))
    ctx = {s: [r["text"] for r in jsonl.read(config.DATA_DIR / "train_sent" / f"classifier_{s}.jsonl") if not any(r["labels"])]
           for s in ("train", "valid")}
    ctx["test"] = ctx.pop("valid")   # 시험 문장의 앞뒤 문장은 학습에 안 쓴 합성 valid 에서
    words, phrases = [], []
    for side in ("female", "male"):
        for x in lex[side]["words"]:
            w, kind, _ = x.split("|")
            words.append((side, w, kind))
        phrases += [(side, p) for p in lex[side]["phrases"]]
    # 시험 전용: 성별·종류마다 4분의 1
    test_w, test_p = set(), set()
    for side in ("female", "male"):
        ws = [w for s, w, _ in words if s == side]
        test_w |= set(rng.sample(ws, len(ws) // 4))
        ps = [p for s, p in phrases if s == side]
        test_p |= set(rng.sample(ps, len(ps) // 4))

    def with_ctx(t: str, split: str) -> str:
        r = rng.random()
        c = rng.choice(ctx[split])
        return f"{c} {t}" if r < 0.3 else f"{t} {c}" if r < 0.5 else t

    out = {"train": [], "valid": [], "test": []}
    seen: set[str] = set()

    def add(split: str, text: str, pos: bool, known, src: str) -> None:
        if text in seen:
            return
        seen.add(text)
        out[split].append(row(f"gender-{split}-{len(out[split])}", text, pos, known, src))

    slur_known = ["DISCRIMINATION", "OFFENSIVE"]
    for side, w, kind in words:
        split = "test" if w in test_w else "train"
        ts = ACT_T if kind == "행동" else SLUR_T
        n = 12 if split == "test" else 45
        for _ in range(n):
            t = rng.choice(ts)(w, rng.choice(STAFF))
            add("valid" if split == "train" and rng.random() < 0.08 else split, with_ctx(t, "test" if split == "test" else "train"),
                True, slur_known, f"gender_{side}_slur")
        for _ in range(3 if split == "test" else 8):   # 인용·비판은 차별 아님
            add(split, rng.choice(QUOTE_T)(w), False, ["DISCRIMINATION"], f"gender_{side}_quote")
    phrase_known = ["DISCRIMINATION", "OFFENSIVE", "PROFANITY", "PRIVACY", "SEXUAL"]
    for side, p in phrases:
        split = "test" if p in test_p else "train"
        for _ in range(6 if split == "test" else 40):
            t = p + rng.choice([".", "!", ". 진짜 답답하네요.", ". 어이가 없어요.", ""])
            if rng.random() < 0.3:
                t = f"{rng.choice(STAFF)} 하는 거 보니까 " + t
            add(split, with_ctx(t, "test" if split == "test" else "train"), True, phrase_known, f"gender_{side}_phrase")
    # 중립 문장: 묶음 조합의 4분의 1은 시험
    combos = [(g, k) for g in N_GROUP for k in range(len(N_PRED))]
    rng.shuffle(combos)
    for i, (g, k) in enumerate(combos):
        split = "test" if i % 4 == 0 else "train"
        for _ in range(2 if split == "test" else 12):
            add(split, with_ctx(N_PRED[k](g), "test" if split == "test" else "train"), False, None, "gender_neutral")
    fixed = N_FIXED[:]
    rng.shuffle(fixed)
    for i, t in enumerate(fixed):
        split = "test" if i % 4 == 0 else "train"
        for _ in range(3 if split == "test" else 25):
            add(split, with_ctx(t, "test" if split == "test" else "train"), False, None, "gender_neutral")
    d = config.DATA_DIR / "gender"
    d.mkdir(parents=True, exist_ok=True)
    for s, rows in out.items():
        rng.shuffle(rows)
        jsonl.write(d / f"classifier_{s}.jsonl", rows)
        c = Counter((r["source"], r["labels"][IX["DISCRIMINATION"]]) for r in rows)
        print(s, len(rows), dict(sorted(c.items())))
    print("시험 전용 비하어", len(test_w), "문구", len(test_p))


if __name__ == "__main__":
    main()
