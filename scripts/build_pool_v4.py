"""문구 풀 v4 만들기: data/phrases/pool.json(v3, 534개) + data/phrases/v4_new_phrases.py(Claude 작성) → data/phrases/pool_v4.json

  python scripts/build_pool_v4.py

시험 문구와 겹치면 뺀다 (글자 바이그램 겹침 0.4 이상):
  - 처음 보는 표현 시험 NOVEL (scripts/unseen_test.py)
  - 실제 보도 발언 A·B 세트 (outputs/real_cases/real_quotes*.jsonl)
  - 668건 test 의 유해 구간
DROP: 작성 후 직접 검토해서 NOVEL 문구와 뜻이 거의 같다고 판단해 뺀 문장.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from cushion import jsonl  # noqa: E402
from cushion.evaluate import containment, load_gold  # noqa: E402
from unseen_test import NOVEL  # noqa: E402

DROP = {
    "오늘따라 몸매 라인이 잘 드러나네요.", "이번 일 끝나면 둘이 따로 저녁 한번 먹죠.",
    "내가 아는 사람이 많아서 당신 하나쯤 자리 옮기는 거 일도 아니에요.", "당신 같은 직원 하나 바꾸는 건 내 전화 한 통이면 돼요.",
    "나중에 승진할 때 이 일 다 기억날 거예요.", "이 일로 당신 경력에 흠 남는 거 원하지 않잖아요?",
    "선생님 내년에 이 학교에 계실 수 있을지 모르겠네요.", "주무관님 이름으로 검색해 보니까 이것저것 많이 나오더라고요.",
    "선생님 인스타 하시죠? 아이들이 그러던데.", "선생님 개인 번호 좀 알려 주세요, 밤에 편하게 연락하게요.",
    "집이 이 근처세요? 매일 같은 버스 타시던데.", "선생님 사시는 아파트가 우리 단지 옆이라면서요?",
    "사진 보니까 운동 열심히 하시던데 어느 헬스장 다니세요?", "통화할 때마다 설레서 일부러 자주 전화해요.",
    "선생님이랑 밤에 통화하면 피로가 풀려요.", "주임님은 연애는 하세요? 궁금해서요.", "선생님 연애하시느라 바쁘신가 봐요.",
}


def main() -> None:
    spec = importlib.util.spec_from_file_location("v4", ROOT / "data" / "phrases" / "v4_new_phrases.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    tests = [p for ps in NOVEL.values() for p in ps]
    for f in (ROOT / "outputs" / "real_cases").glob("real_quotes*.jsonl"):
        tests += [q["text"] for r in jsonl.read(f) for q in r["quotes"]]
    tests += [sp["text"] for g in load_gold(ROOT / "data" / "synth" / "toxic.jsonl", "test") for sp in g["spans"]]
    pool = json.loads((ROOT / "data" / "phrases" / "pool.json").read_text(encoding="utf-8"))
    existing = {p["text"] for ps in pool.values() for p in ps}
    added, dropped = {}, []
    for label, items in mod.NEW.items():
        for text, ctx in items:
            if text in DROP:
                dropped.append((label, text, "직접 검토"))
                continue
            hit = max(tests, key=lambda t: max(containment(text, t), containment(t, text)))
            score = max(containment(text, hit), containment(hit, text))
            if score >= 0.4 or text in existing:
                dropped.append((label, text, f"겹침 {score:.2f}: {hit}"))
                continue
            pool.setdefault(label, []).append({"text": text, "source": "claude:v4", "ctx": ctx})
            added[label] = added.get(label, 0) + 1
    (ROOT / "data" / "phrases" / "pool_v4.json").write_text(json.dumps(pool, ensure_ascii=False, indent=1), encoding="utf-8")
    neg = []
    for text in mod.HARD_NEG:
        hit = max(tests, key=lambda t: containment(text, t))
        if containment(text, hit) < 0.4:
            neg.append(text)
        else:
            dropped.append(("HARD_NEG", text, f"겹침: {hit}"))
    (ROOT / "data" / "phrases" / "hard_neg_v4.json").write_text(json.dumps(neg, ensure_ascii=False, indent=1), encoding="utf-8")
    print("추가", added, "합계", sum(added.values()), "/ 정상 예시", len(neg))
    print("풀 크기", {k: len(v) for k, v in pool.items()})
    for d in dropped:
        print("  뺌", d)


if __name__ == "__main__":
    main()
