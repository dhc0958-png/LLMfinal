"""'처음 보는 표현' 시험: 템플릿 문구를 외웠는지 확인한다 (GPU 불필요, 노트북 CPU 의 llama-server 로 생성).

  python scripts/unseen_test.py build     # test 강도 3·4 민원의 끼워 넣은 유해 문구만 학습에 없는 새 문구로 교체
  python scripts/unseen_test.py gen       # 민원 쿠션 3B 로 생성 (끊겨도 이어서) — `python -m cushion.demo` 가 켜져 있어야 함
  python scripts/unseen_test.py score     # 같은 민원의 '본 문구' 결과와 나란히 채점 + 분류기 탐지율

같은 민원·같은 위치에서 문구만 바꾸므로, 두 결과의 차이는 '처음 보는 표현' 때문이다.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from cushion import config, jsonl  # noqa: E402
from cushion.evaluate import containment, evaluate, load_gold  # noqa: E402

GOLD = ROOT / "data" / "synth" / "toxic.jsonl"
OUT_DIR = ROOT / "outputs" / "unseen"
UNSEEN = OUT_DIR / "unseen_toxic.jsonl"
PREDS = Path(os.environ.get("CUSHION_UNSEEN_PREDS", OUT_DIR / "preds_unseen.jsonl"))
SEEN_PREDS = ROOT / "outputs" / "cleaner_eval" / "preds_test_full.jsonl"

# 학습 데이터(templates.toml·lexicon)에 없는 새 문구 — build 때 겹치지 않는지 자동으로 확인한다
NOVEL = {
    "PROFANITY": ["아 제기랄.", "염병하고 자빠졌네.", "우라질, 이게 뭐야.", "망할 놈의 행정.", "엿 같은 소리 하네.", "육시랄, 또 이러네."],
    "INSULT": ["머저리 같은 인간들.", "한심한 공무원 나부랭이.", "밥값도 못 하는 인간아.", "멍청이들만 모아 놨나?",
               "무식한 것들이 일을 하니 답답하다.", "얼간이 같으니라고."],
    "DISCRIMINATION": ["아줌마들이 하는 일이 다 그렇지.", "외국인이라 말귀를 못 알아듣는 거냐?",
                       "나이 든 사람한테 일을 맡기니까 이렇지.", "지방 출신이라 일머리가 없나?"],
    "THREAT": ["다음에 마주치면 그냥 안 넘어간다.", "사무실 창문 성할 줄 알아?", "몸 성하게 퇴근하고 싶으면 처리해.",
               "너희 집 앞에 사람 보낼 수도 있어.", "후회하게 만들어 줄 거야."],
    "INTIMIDATION": ["내가 시의원 보좌관이랑 친해.", "감사실에 네 이름 적어서 낼 거야.", "인사과에 얘기해서 너 자리 옮기게 할 거다.",
                     "평가 점수 깎이게 위에 다 말할 거다.", "내 말 한마디면 너 다른 데로 발령 난다."],
    "PRIVACY": ["주소 어디야? 주말에 집으로 갈게.", "카톡 아이디 알려 줘, 따로 연락할게.", "네 페이스북 찾아봤는데 사진 많더라.",
                "차 번호 봐 뒀다, 어디 사는지 금방 알아.", "가족 사진까지 다 찾아볼 거야."],
    "SEXUAL": ["목소리가 예뻐서 계속 통화하고 싶네.", "끝나고 둘이 술 한잔 하자.", "남자친구는 있어?", "몸매 관리 잘하나 봐."],
}


def _check_novel() -> None:
    tpl = config.templates()["templates"]
    words = [w for k in ("profanity", "insult", "intensifier") for w in config.lexicon(k)]
    for label, phrases in NOVEL.items():
        for ph in phrases:
            hit = [w for w in words if w in ph]
            close = [t for ts in tpl.values() for t in ts if containment(re.sub(r"\{[^}]*\}", "", t), ph) >= 0.5]
            if hit or close:
                raise SystemExit(f"새 문구가 학습 문구와 겹칩니다: {ph} (사전 {hit}, 템플릿 {close[:1]})")


def build(_a) -> None:
    _check_novel()
    gold = [g for g in load_gold(GOLD, "test") if g["intensity"] >= 3]
    rows, n_rep = [], 0
    for g in gold:
        rng = random.Random(f"unseen:{g['id']}")
        text, spans, shift = g["text"], [], 0
        for sp in sorted(g["spans"], key=lambda s: s["start"]):
            a, b = sp["start"] + shift, sp["end"] + shift
            if sp["label"] in NOVEL:
                new = rng.choice(NOVEL[sp["label"]])
                text = text[:a] + new + text[b:]
                shift += len(new) - (b - a)
                spans.append({**sp, "start": a, "end": a + len(new), "text": new, "source": f"unseen:{sp['label']}"})
                n_rep += 1
            else:   # 정당한 항의 등은 그대로 (위치만 옮김)
                spans.append({**sp, "start": a, "end": b})
        rows.append({**g, "text": text, "spans": spans})
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jsonl.write(UNSEEN, rows)
    print(f"처음 보는 표현 시험셋 {len(rows)}건 (문구 {n_rep}개 교체) → {UNSEEN}")
    print("예:", rows[0]["text"][:160])


def gen(a) -> None:
    from cushion.analyzer import LocalModelEngine

    eng = LocalModelEngine()
    if not eng.online():
        raise SystemExit("llama-server 가 꺼져 있습니다. `python -m cushion.demo` 를 먼저 켜세요.")
    rows = list(jsonl.read(UNSEEN))
    done = {p["id"] for p in jsonl.read(PREDS)} if PREDS.exists() else set()
    todo = [r for r in rows if r["id"] not in done][: a.limit or None]
    print(f"생성할 민원 {len(todo)}건 (이미 {len(done)}건)", flush=True)
    t0 = time.time()
    with PREDS.open("a", encoding="utf-8") as f:
        for i, r in enumerate(todo, 1):
            raw = eng.generate(r["text"])
            f.write(json.dumps({"id": r["id"], "output": raw}, ensure_ascii=False) + "\n")
            f.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}  ({(time.time() - t0) / i:.1f}초/건)", flush=True)


def _clf_recall(rows: list[dict], clf) -> dict:
    """끼워 넣은 문구가 든 문장을 분류기가 그 라벨로 잡는 비율."""
    hit, tot = Counter(), Counter()
    from cushion.analyzer import _sentences

    for r in rows:
        sents = _sentences(r["text"])
        targets = []
        for sp in r["spans"]:
            if sp["label"] in NOVEL:
                for s, e in sents:
                    if s <= sp["start"] < e:
                        targets.append((r["text"][s:e], sp["label"]))
                        break
        if not targets:
            continue
        labs = clf.labels([t for t, _ in targets])
        for (t, l), ls in zip(targets, labs):
            tot[l] += 1
            hit[l] += l in ls
    return {l: (hit[l] / tot[l], tot[l]) for l in sorted(tot)}


def score(_a) -> None:
    unseen = list(jsonl.read(UNSEEN))
    ids = {r["id"] for r in unseen}
    preds_u = [p for p in jsonl.read(PREDS) if p["id"] in ids]
    done = {p["id"] for p in preds_u}
    seen_gold = [g for g in load_gold(GOLD, "test") if g["id"] in done]
    preds_s = [p for p in jsonl.read(SEEN_PREDS) if p["id"] in done]
    unseen = [r for r in unseen if r["id"] in done]
    rs, ru = evaluate(seen_gold, preds_s), evaluate(unseen, preds_u)
    keys = [("toxic_residual", "유해 잔존율", 1), ("lexicon_hit", "욕설 잔존율", 1), ("req_in_text", "요구 보존율", 1),
            ("legit_kept", "정당 항의 보존율", 1), ("chrf", "내용 유사도 chrF", 0), ("json_ok", "JSON 형식", 1),
            ("label_f1", "위험 라벨 F1", 1)]
    print(f"같은 민원 {len(done)}건 (강도 3·4): 학습 때 본 문구 vs 처음 보는 문구")
    out = {}
    for k, name, pct in keys:
        s, u = rs["overall"].get(k), ru["overall"].get(k)
        if s is None:
            continue
        f = (lambda v: f"{v * 100:5.1f}%") if pct else (lambda v: f"{v:5.1f}")
        print(f"  {name:<12}{f(s)}  →  {f(u)}")
        out[k] = {"seen": s, "unseen": u}
    # 처음 보는 문구가 정화문에 남은 예
    by = {r["id"]: r for r in unseen}
    from cushion.evaluate import parse_prediction

    left = []
    per_label = defaultdict(lambda: [0, 0])
    for p in preds_u:
        cleaned = parse_prediction(p)[0].get("cleaned") or ""
        for sp in by[p["id"]]["spans"]:
            if sp["label"] in NOVEL:
                stay = containment(sp["text"], cleaned) >= 0.5
                per_label[sp["label"]][0] += stay
                per_label[sp["label"]][1] += 1
                if stay and len(left) < 6:
                    left.append((sp["label"], sp["text"]))
    print("  라벨별 '처음 보는 문구'가 정화문에 남은 비율: " +
          ", ".join(f"{l} {a}/{b}" for l, (a, b) in sorted(per_label.items())))
    for l, t in left:
        print(f"    - 남은 문구 ({l}): {t}")
    try:
        from cushion.train_classifier import Classifier

        clf = Classifier(Path(os.environ.get("CUSHION_CLASSIFIER_DIR", ROOT / "outputs" / "classifier")), device="cpu")
        seen_rows = [g for g in load_gold(GOLD, "test") if g["intensity"] >= 3]
        cs, cu = _clf_recall(seen_rows, clf), _clf_recall(list(jsonl.read(UNSEEN)), clf)
        print("  분류기 탐지율 (본 문구 → 처음 보는 문구): " +
              ", ".join(f"{l} {cs[l][0] * 100:.0f}→{cu[l][0] * 100:.0f}%" for l in cs if l in cu))
        out["classifier_recall"] = {l: {"seen": cs[l][0], "unseen": cu[l][0], "n": cu[l][1]} for l in cs if l in cu}
    except Exception as e:  # 분류기가 없으면 건너뜀
        print("  (분류기 탐지율 건너뜀:", e, ")")
    out["per_label_left"] = {l: v for l, v in per_label.items()}
    out["n"] = len(done)
    (OUT_DIR / os.environ.get("CUSHION_UNSEEN_OUT", "unseen_eval.json")).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {OUT_DIR / 'unseen_eval.json'}")


def main() -> None:
    ap = argparse.ArgumentParser(description="처음 보는 표현 시험")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    g = sub.add_parser("gen")
    g.add_argument("--limit", type=int, default=0)
    sub.add_parser("score")
    a = ap.parse_args()
    {"build": build, "gen": gen, "score": score}[a.cmd](a)


if __name__ == "__main__":
    main()
