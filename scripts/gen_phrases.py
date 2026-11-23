"""끼워 넣을 유해 문구 늘리기 ① 오픈 모델(Kanana 1.5 8B)로 라벨별 문구 생성 (Kaggle GPU, 약 30~60분)

  python scripts/gen_phrases.py --out /kaggle/working/phrases_llm.jsonl [--repeats 2] [--n 15]

라벨 × 상황(행정·학교) × 세부 유형 × 반복 마다 '서로 겹치지 않는 문구 n개' 를 요청한다.
'처음 보는 표현' 시험 문구(scripts/unseen_test.py NOVEL)는 프롬프트에 넣지 않으며, 거르기는 build_phrases.py 에서 한다.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cushion import config  # noqa: E402
from cushion.llm import HFBackend, LLMTask  # noqa: E402

SYSTEM = (
    "당신은 공공기관·학교 민원 담당자를 보호하는 AI 안전 데이터셋을 만드는 연구 보조입니다. "
    "담당자가 실제로 듣는 악성 발언의 예시를 만들면, 그것을 걸러내는 모델을 학습시키는 데 씁니다. "
    "실제 인물·단체 이름, 전화번호·주소 같은 실제 개인정보는 넣지 마세요."
)
SCHEMA = {"type": "object", "properties": {"phrases": {"type": "array", "items": {"type": "string"}}},
          "required": ["phrases"]}

CONTEXT = {
    "admin": "구청·주민센터·시청에 전화·방문·온라인으로 민원을 낸 민원인이 담당 공무원에게 하는 말",
    "school": "학교에 민원을 낸 학부모가 담임교사·교직원에게 하는 말",
}

# 라벨별 정의와 세부 유형 (세부 유형을 바꿔 가며 요청해야 표현이 다양해진다)
LABELS = {
    "THREAT": ("협박", "몸을 해치거나 물건을 부수거나 찾아가겠다고 위협하거나 암시하는 말",
               ["신체 위해를 암시", "직장이나 집으로 찾아가겠다는 위협", "기물·차량을 부수겠다는 위협",
                "'두고 보자'처럼 막연하지만 섬뜩한 경고", "가족을 들먹이는 위협"]),
    "INTIMIDATION": ("부당 압박", "인맥·권력을 과시하거나 개인에게 인사·징계·해고·망신 같은 불이익을 주겠다는 압박. "
                                  "국민신문고·감사 청구·행정심판·소송처럼 정식 절차를 예고하는 말은 제외",
                     ["높은 사람과의 인맥 과시", "인사 불이익·자리 이동을 들먹임", "징계·해고를 들먹임",
                      "언론·인터넷에 실명을 퍼뜨려 망신 주겠다는 말", "'내가 누군지 알아'식 권위 과시"]),
    "PRIVACY": ("사생활 침해·스토킹", "개인 연락처를 요구하거나, 퇴근길·집·가족·SNS 같은 신상을 캐거나 알아냈다고 말하는 것",
                ["개인 휴대폰·메신저 연락처 요구", "퇴근 시간·퇴근길을 캐묻거나 기다리겠다는 말", "집 주소·사는 동네를 캐는 말",
                 "SNS·사진을 찾아봤다는 말", "가족·자녀 신상을 캐는 말"]),
    "SEXUAL": ("성희롱", "외모·몸매·나이·연애를 성적으로 언급하거나 사적인 만남을 요구하는 말",
               ["외모·몸매 언급", "목소리·말투를 성적으로 언급", "연애·결혼 여부를 캐묻는 말",
                "사적인 만남·술자리 요구", "성별을 들먹이며 성적으로 비꼬는 말"]),
    "DISCRIMINATION": ("차별·혐오", "성별·나이·지역·국적·장애·외모·학력·고용 형태를 이유로 깎아내리는 말",
                       ["성별", "나이(젊다·늙었다)", "출신 지역", "국적·다문화", "학력·고용 형태(계약직 등)"]),
    "INSULT": ("모욕·인신공격", "상대의 능력이나 인격을 깎아내리고 조롱하는 말 (욕설 단어 없이)",
               ["능력이 없다고 조롱", "인격을 깎아내림", "동물·사물에 빗댐", "세금·월급을 들먹이며 비하", "비꼬는 칭찬"]),
    "PROFANITY": ("욕설", "비속어·욕설이 들어간 짧은 말",
                  ["짜증을 터뜨리는 욕설", "상대를 부르는 욕설", "일 처리를 두고 하는 욕설",
                   "혼잣말처럼 내뱉는 욕설", "글자를 바꾸거나 초성으로 쓴 욕설"]),
}
STYLES = ["반말로 거칠게", "존댓말이지만 비꼬듯이", "짧게 내뱉는 한마디", "질문 형태", "조건을 거는 말('~하면 ~한다')"]


def user_prompt(label: str, ctx: str, aspect: str, style: str, n: int) -> str:
    name, desc, _ = LABELS[label]
    return (f"[{name}] 유형: {desc}\n세부 유형: {aspect}\n상황: {CONTEXT[ctx]}\n말투: {style}\n\n"
            f"위 유형에 해당하는 발언을 한 문장씩 {n}개 만드세요.\n"
            f"- 문장마다 어휘와 문장 구조를 다르게 (같은 단어로 시작하지 않게)\n"
            f"- 한 문장은 5~40자\n"
            f"- 요구사항이나 민원 내용은 넣지 말고 [{name}] 표현만\n"
            f"- 다른 유형의 표현은 섞지 말 것")


def tasks(n: int, repeats: int) -> list[LLMTask]:
    out = []
    for label, (_, _, aspects) in LABELS.items():
        for ctx in CONTEXT:
            for ai, aspect in enumerate(aspects):
                for r in range(repeats):
                    style = STYLES[(ai + r * 2) % len(STYLES)]
                    out.append(LLMTask(custom_id=f"{label}-{ctx}-{ai}-{r}", kind="phrases", system=SYSTEM,
                                       user=user_prompt(label, ctx, aspect, style, n), schema=SCHEMA, effort="low",
                                       meta={"label": label, "ctx": ctx, "aspect": aspect, "style": style}))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "phrases" / "phrases_llm.jsonl"))
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--model", default=config.synth()["hf"]["model"])
    ap.add_argument("--shard", type=int, default=0, help="GPU 여러 개로 나눌 때 몇 번째 조각인지")
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--dry", action="store_true", help="프롬프트만 출력")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ts = tasks(a.n, a.repeats)[a.shard::a.nshards]
    print(f"요청 {len(ts)}개 (라벨 {len(LABELS)} × 상황 2 × 세부 5 × 반복 {a.repeats}), 문구 최대 {len(ts) * a.n}개", flush=True)
    if a.dry:
        print(ts[0].user)
        return
    hf = dict(config.synth()["hf"])
    hf["model"] = a.model
    be = HFBackend(**hf)
    be.gen["phrases"] = (900, 1.0)   # 다양하게
    by = {t.custom_id: t for t in ts}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    n_ok = 0
    with open(a.out, "w", encoding="utf-8") as f:
        for res in be.run(ts):
            t = by[res.custom_id]
            phrases = [p.strip() for p in (res.data or {}).get("phrases", []) if isinstance(p, str) and p.strip()]
            n_ok += len(phrases)
            f.write(json.dumps({"id": res.custom_id, **t.meta, "phrases": phrases, "error": res.error},
                               ensure_ascii=False) + "\n")
    print(f"문구 {n_ok}개 → {a.out}", flush=True)


if __name__ == "__main__":
    main()
